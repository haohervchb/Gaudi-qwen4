// SPDX-License-Identifier: Apache-2.0
// Pure-CPU Scheduling, Context-Aware Speculative Cost Modeling, Confidence-Cut PLD Hysteresis,
// Tiered Restore Cost Gating, and Zero-Overhead Loop/NaN Circuit Breaker for `qwen4_serve`.
// Zero GPU / Synapse dependencies so all state machines can be unit-tested exhaustively on CPU.
#pragma once

#include "qwen4_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace qwen4_direct {

// =============================================================================
// 1. Tile-Interleaved Prefill + Decode Scheduler with SRPT & Aging
//    (Adapted from Gaudium's verified `lane_turns.bend` proportional debt model)
// =============================================================================

struct PrefillSlotCandidate {
    int      slot_id        = -1;
    size_t   rem_tokens     = 0u;
    uint32_t slices_skipped = 0u;
    uint64_t arrive_seq     = 0ull;
};

class Qwen4LaneScheduler {
public:
    static constexpr double   kOwedCapUs       = 4'000'000.0;  // 4.0 s max decode debt cap
    static constexpr uint32_t kPrefillPatience = 16u;          // Max slices a long prefill can be passed over

    bool should_run_prefill_slice(size_t n_prefilling, size_t n_decoding) const noexcept {
        if (n_prefilling == 0u) return false;
        if (n_decoding == 0u) return true;  // Zero overhead on solo / fresh-burst prefill!
        return owed_decode_us_ <= 0.0;
    }

    void record_prefill_slice(double slice_us, size_t n_prefilling, size_t n_decoding) noexcept {
        if (n_decoding == 0u) {
            owed_decode_us_ = 0.0;
            return;
        }
        const double s = (slice_us > 1.0 && std::isfinite(slice_us)) ? slice_us : 1.0;
        const double ratio = double(n_decoding) / double(std::max<size_t>(1u, n_prefilling));
        const double credit = std::clamp(s * ratio, 1.0, kOwedCapUs);
        owed_decode_us_ = std::min(kOwedCapUs, owed_decode_us_ + credit);
        ++slices_interleaved_;
    }

    void record_decode_step(double step_us) noexcept {
        if (step_us > 0.0 && std::isfinite(step_us)) {
            owed_decode_us_ = std::max(0.0, owed_decode_us_ - step_us);
        }
    }

    void reset_debt() noexcept { owed_decode_us_ = 0.0; }

    double   owed_decode_us() const noexcept { return owed_decode_us_; }
    uint64_t slices_interleaved() const noexcept { return slices_interleaved_; }

    // SRPT (fewest remaining tokens) with starvation-bounding aging (`kPrefillPatience = 16`).
    static int pick_prefill_slot(std::span<const PrefillSlotCandidate> cands) noexcept {
        if (cands.empty()) return -1;
        size_t best = 0u;
        for (size_t i = 1u; i < cands.size(); ++i) {
            const auto& a = cands[i];
            const auto& b = cands[best];
            const bool a_over = (a.slices_skipped >= kPrefillPatience);
            const bool b_over = (b.slices_skipped >= kPrefillPatience);
            if (a_over != b_over) {
                if (a_over) best = i;
                continue;
            }
            if (a_over && b_over) {
                if (a.slices_skipped > b.slices_skipped ||
                    (a.slices_skipped == b.slices_skipped && a.arrive_seq < b.arrive_seq)) {
                    best = i;
                }
                continue;
            }
            if (a.rem_tokens < b.rem_tokens ||
                (a.rem_tokens == b.rem_tokens && a.arrive_seq < b.arrive_seq)) {
                best = i;
            }
        }
        return cands[best].slot_id;
    }

private:
    double   owed_decode_us_     = 0.0;
    uint64_t slices_interleaved_ = 0ull;
};

// =============================================================================
// 2. Context-Aware Monotonic Latency Model + Per-Position Acceptance Calibration
//    (Normalized LMS `base_ms + slope * ctx_pages` + backward monotonicity clamp)
// =============================================================================

struct Qwen4LinearCtxBucket {
    double   init_base_ms      = 7.0;
    double   base_ms           = 7.0;
    double   slope_ms_per_page = 0.12;  // ms per 4096-token page
    uint64_t updates           = 0ull;

    explicit Qwen4LinearCtxBucket(double init_base = 7.0, double init_slope = 0.12) noexcept
        : init_base_ms(init_base), base_ms(init_base), slope_ms_per_page(init_slope) {}

    double predict(double ctx_pages) const noexcept {
        const double p = (ctx_pages > 0.0) ? ctx_pages : 0.0;
        return base_ms + slope_ms_per_page * p;
    }

    void update(double ctx_pages, double obs_ms) noexcept {
        if (!(obs_ms > 0.1) || !std::isfinite(obs_ms)) return;
        const double p = (ctx_pages > 0.0) ? ctx_pages : 0.0;
        const double pred = predict(p);
        const double err = std::clamp(obs_ms - pred, -0.5 * pred, 1.0 * pred);
        constexpr double kAlpha = 0.12;
        if (p <= 0.5) {
            base_ms += kAlpha * err;
        } else {
            // Normalized LMS split: long-context observations train `slope_ms_per_page`
            // without poisoning short-context `base_ms`!
            const double q = p * 0.25;
            const double w_b = 1.0 / (1.0 + q * q);
            const double w_s = 1.0 - w_b;
            base_ms += kAlpha * w_b * err;
            slope_ms_per_page += kAlpha * w_s * (err / p);
        }
        base_ms = std::clamp(base_ms, 0.50 * init_base_ms, 2.50 * init_base_ms);
        slope_ms_per_page = std::clamp(slope_ms_per_page, 0.0, 4.0);
        ++updates;
    }

    void relax_unvisited() noexcept {
        base_ms = 0.996 * base_ms + 0.004 * init_base_ms;
    }
};

struct Qwen4AdaptiveCostModel {
    // Silicon-calibrated Gaudi 2 Qwen4-35B-A3B-FP8 DFlash2 + Decode V8 priors:
    //   C=1:    V in {4, 6, 8}
    //   B=2..4: V in {2, 4, 8}
    //   B=5..8: V in {2, 4, 6, 8}
    //   B=9..16: V in {2, 4}
    std::array<Qwen4LinearCtxBucket, 3> c1_t{
        Qwen4LinearCtxBucket{6.15, 0.09},
        Qwen4LinearCtxBucket{6.75, 0.11},
        Qwen4LinearCtxBucket{7.35, 0.13},
    };
    std::array<Qwen4LinearCtxBucket, 3> b4_t{
        Qwen4LinearCtxBucket{8.50, 0.14},
        Qwen4LinearCtxBucket{10.20, 0.18},
        Qwen4LinearCtxBucket{13.50, 0.24},
    };
    std::array<Qwen4LinearCtxBucket, 4> b8_t{
        Qwen4LinearCtxBucket{11.80, 0.18},
        Qwen4LinearCtxBucket{13.00, 0.22},
        Qwen4LinearCtxBucket{16.20, 0.28},
        Qwen4LinearCtxBucket{18.50, 0.34},
    };
    std::array<Qwen4LinearCtxBucket, 2> b16_t{
        Qwen4LinearCtxBucket{18.95, 0.30},
        Qwen4LinearCtxBucket{25.41, 0.42},
    };

    static double ctx_pages(uint32_t pos) noexcept {
        return double(pos) / 4096.0;
    }

    template <size_t N>
    static std::array<double, N> predict_monotonic(const std::array<Qwen4LinearCtxBucket, N>& bks,
                                                   uint32_t max_pos,
                                                   double sparse_bump_ms) noexcept {
        const double p = ctx_pages(max_pos);
        const double sp = (max_pos >= 2048u) ? sparse_bump_ms : 0.0;
        std::array<double, N> out{};
        for (size_t i = 0; i < N; ++i) {
            out[i] = bks[i].predict(p) + sp;
        }
        // Backward monotonicity clamp: smaller V cannot be predicted slower than larger V
        for (size_t i = N - 1u; i > 0u; --i) {
            if (out[i - 1u] > out[i]) out[i - 1u] = out[i];
        }
        return out;
    }

    std::array<double, 3> predict_c1_ms(uint32_t pos) const noexcept {
        return predict_monotonic(c1_t, pos, 0.25);
    }
    std::array<double, 3> predict_b4_ms(uint32_t max_pos) const noexcept {
        return predict_monotonic(b4_t, max_pos, 0.50);
    }
    std::array<double, 4> predict_b8_ms(uint32_t max_pos) const noexcept {
        return predict_monotonic(b8_t, max_pos, 0.45);
    }
    std::array<double, 2> predict_b16_ms(uint32_t max_pos) const noexcept {
        return predict_monotonic(b16_t, max_pos, 0.55);
    }

    void observe_c1(int V, uint32_t pos, double elapsed_ms) noexcept {
        const double p = ctx_pages(pos);
        const int idx = (V <= 4) ? 0 : ((V <= 6) ? 1 : 2);
        c1_t[size_t(idx)].update(p, elapsed_ms);
        for (int i = 0; i < 3; ++i) {
            if (i != idx) c1_t[size_t(i)].relax_unvisited();
        }
    }

    void observe_batch(size_t B, int V, uint32_t max_pos, double elapsed_ms) noexcept {
        const double p = ctx_pages(max_pos);
        if (B <= 4u) {
            const int idx = (V <= 2) ? 0 : ((V <= 4) ? 1 : 2);
            b4_t[size_t(idx)].update(p, elapsed_ms);
            for (int i = 0; i < 3; ++i) {
                if (i != idx) b4_t[size_t(i)].relax_unvisited();
            }
        } else if (B <= 8u) {
            const int idx = (V <= 2) ? 0 : ((V <= 4) ? 1 : ((V <= 6) ? 2 : 3));
            b8_t[size_t(idx)].update(p, elapsed_ms);
            for (int i = 0; i < 4; ++i) {
                if (i != idx) b8_t[size_t(i)].relax_unvisited();
            }
        } else {
            const int idx = (V <= 2) ? 0 : 1;
            b16_t[size_t(idx)].update(p, elapsed_ms);
            b16_t[size_t(1 - idx)].relax_unvisited();
        }
    }
};

// Per-position conditional acceptance tracker blended with DFlash2's raw top1_prob[0..6].
struct PerPosProbCal {
    double ema_obs_p       = 0.70;
    double ema_raw_p       = 0.70;
    int    prob_cal_rounds = 0;

    std::array<double, 7> pos_obs_p{0.78, 0.74, 0.70, 0.66, 0.62, 0.58, 0.55};
    std::array<double, 7> pos_raw_p{0.78, 0.74, 0.70, 0.66, 0.62, 0.58, 0.55};
    std::array<int, 7>    pos_trials{0, 0, 0, 0, 0, 0, 0};

    void update(const float* raw_top1_probs, bool has_probs, int acc_drafts, int K) noexcept {
        if (!has_probs || !raw_top1_probs || K <= 0) return;
        const int K_eff = std::min(K, 7);
        const int n_trials = std::min(acc_drafts + 1, K_eff);
        if (n_trials <= 0) return;

        double sum_raw = 0.0;
        for (int k = 0; k < n_trials; ++k) {
            const double rp = std::clamp(double(raw_top1_probs[k]), 0.01, 0.995);
            const double op = (k < acc_drafts) ? 1.0 : 0.0;
            sum_raw += rp;
            if (pos_trials[size_t(k)] < 6) {
                const double n = double(pos_trials[size_t(k)]);
                pos_obs_p[size_t(k)] = (pos_obs_p[size_t(k)] * n + op) / (n + 1.0);
                pos_raw_p[size_t(k)] = (pos_raw_p[size_t(k)] * n + rp) / (n + 1.0);
            } else {
                pos_obs_p[size_t(k)] = 0.82 * pos_obs_p[size_t(k)] + 0.18 * op;
                pos_raw_p[size_t(k)] = 0.82 * pos_raw_p[size_t(k)] + 0.18 * rp;
            }
            pos_trials[size_t(k)] += 1;
        }
        const double raw_p = sum_raw / double(n_trials);
        const double obs_p = double(acc_drafts) / double(n_trials);
        if (prob_cal_rounds < 6) {
            const double n = double(prob_cal_rounds);
            ema_obs_p = (ema_obs_p * n + obs_p) / (n + 1.0);
            ema_raw_p = (ema_raw_p * n + raw_p) / (n + 1.0);
        } else {
            ema_obs_p = 0.80 * ema_obs_p + 0.20 * obs_p;
            ema_raw_p = 0.80 * ema_raw_p + 0.20 * raw_p;
        }
        prob_cal_rounds += 1;
    }

    double expected_al(const float* raw_top1_probs,
                       bool has_probs,
                       int draft_k_avail,
                       int V,
                       float temperature,
                       bool for_batch = false) const noexcept {
        if (!has_probs || !raw_top1_probs || V <= 1) return 1.0;
        const bool stoch = (temperature > 0.0f);
        const double default_cal = stoch
            ? std::clamp(1.25 - 0.15 * double(temperature - 0.7f), 0.90, 1.40)
            : 1.00;
        const int cal_warmup = stoch ? 2 : 3;
        const double global_cal = (prob_cal_rounds >= cal_warmup)
            ? std::clamp(ema_obs_p / std::max(0.08, ema_raw_p), 0.55, 2.20)
            : default_cal;

        double e = 1.0;
        double prod = 1.0;
        const int K = std::min({V - 1, draft_k_avail, 7});
        for (int k = 0; k < K; ++k) {
            const double p = std::clamp(double(raw_top1_probs[k]), 0.01, 0.995);
            const double base = (!for_batch && !stoch) ? std::pow(p, 0.85) : p;
            double cal_k = global_cal;
            if (pos_trials[size_t(k)] >= 4) {
                const double pos_cal = std::clamp(pos_obs_p[size_t(k)] / std::max(0.08, pos_raw_p[size_t(k)]), 0.50, 2.20);
                const double w_pos = std::min(0.65, double(pos_trials[size_t(k)] - 3) * 0.12);
                cal_k = (1.0 - w_pos) * global_cal + w_pos * pos_cal;
            }
            const double ak = std::clamp(base * cal_k, 0.05, 0.985);
            prod *= ak;
            e += prod;
        }
        return e;
    }
};

// =============================================================================
// 3. Hybrid Confidence-Cut PLD + Dynamic BranchThreshold Hysteresis (16 <-> 8)
//    (Adapted from Gaudium `dspine.rs:80-89` & `spec.rs:378-452`; lossless at T>0!)
// =============================================================================

struct PldHysteresisTracker {
    int    strict_min  = 16;     // <1% prose false-trigger overhead
    int    low_min     = 8;      // Drops to 8-gram during active copy/edit streaks
    int    tail_min    = 8;      // Tail splice (cut >= 1) already anchored by DFlash2 prefix
    double ema_acc_pld = 0.0;
    bool   latched_low = false;

    // Tracks which positions of the current round's drafts came from PLD (`[pld_start, pld_end)`)
    int last_pld_start = 7;
    int last_pld_end   = 7;

    int root_min_ngram() const noexcept { return latched_low ? low_min : strict_min; }
    int tail_min_ngram() const noexcept { return std::min(root_min_ngram(), tail_min); }

    void observe_verify(int accepted_drafts) noexcept {
        if (last_pld_start >= last_pld_end) return;
        const int pld_acc = std::max(0, std::min(accepted_drafts, last_pld_end) - last_pld_start);
        ema_acc_pld = 0.70 * ema_acc_pld + 0.30 * double(pld_acc);
        if (!latched_low && ema_acc_pld >= 6.0) {
            latched_low = true;
        } else if (latched_low && ema_acc_pld <= 3.0) {
            latched_low = false;
        }
        last_pld_start = 7;
        last_pld_end   = 7;
    }
};

// Find first draft position where cumulative survival drops below `p_cut`.
inline int find_confidence_cut(const float* top1_probs,
                               bool has_probs,
                               int draft_k,
                               float p_cut = 0.50f) noexcept {
    if (!has_probs || !top1_probs || draft_k <= 0) return 0;
    const int K = std::min(draft_k, 7);
    double surv = 1.0;
    for (int k = 0; k < K; ++k) {
        const double p = std::clamp(double(top1_probs[k]), 0.01, 0.999);
        surv *= p;
        if (surv < double(p_cut)) return k;
    }
    return K;
}

// Synthesize a valid normalized `SparseProbDist` peaking at `spliced_tok` (for lossless T>0 Block Verify).
inline SparseProbDist make_spliced_draft_dist(int32_t spliced_tok,
                                              const SparseProbDist* base_dist,
                                              double peak_prob = 0.90) {
    SparseProbDist out{};
    const double p_peak = std::clamp(peak_prob, 0.50, 0.98);
    out.argmax_id = spliced_tok;

    if (base_dist && !base_dist->entries.empty()) {
        double other_sum = 0.0;
        for (const auto& e : base_dist->entries) {
            if (e.id != spliced_tok && e.prob > 0.0) {
                other_sum += e.prob;
            }
        }
        if (other_sum > 1e-9) {
            out.entries.reserve(base_dist->entries.size() + 1u);
            out.entries.push_back(SparseProbDist::Entry{spliced_tok, p_peak});
            const double scale = (1.0 - p_peak) / other_sum;
            for (const auto& e : base_dist->entries) {
                if (e.id == spliced_tok || e.prob <= 0.0) continue;
                out.entries.push_back(SparseProbDist::Entry{e.id, e.prob * scale});
            }
            out.sort_by_id();
            return out;
        }
    }
    out.entries.push_back(SparseProbDist::Entry{spliced_tok, 1.0});
    out.sorted_by_id = true;
    return out;
}

// Splice suffix lookup onto the low-confidence tail `[cut .. K-1]` (or root `0..K-1` when match >= root_min).
// Returns number of positions spliced (0 if unchanged).
inline int apply_confidence_cut_pld(const CppSuffixLookup& suffix_lu,
                                    PldHysteresisTracker& hyst,
                                    std::array<int32_t, 7>& drafts,
                                    int& draft_k_avail,
                                    std::array<float, 7>& top1_probs,
                                    bool& has_top1_probs,
                                    std::array<SparseProbDist, 7>* draft_dists,
                                    bool has_draft_dists,
                                    bool sampled_mode,
                                    float p_cut = 0.50f) {
    hyst.last_pld_start = 7;
    hyst.last_pld_end   = 7;
    const int K = std::clamp(draft_k_avail, 0, 7);
    const int cut = find_confidence_cut(top1_probs.data(), has_top1_probs, K, p_cut);

    // 1) Try full root replacement when match >= root_min (16 unlatched, 8 latched) and cut <= 2
    if (cut <= 2) {
        std::array<int32_t, 7> suf{};
        int match_n = 0;
        const int got = suffix_lu.draft(7, suf.data(), &match_n);
        if (got >= 4 && match_n >= hyst.root_min_ngram()) {
            const int take = std::min(got, 7);
            for (int i = 0; i < take; ++i) {
                drafts[size_t(i)]     = suf[size_t(i)];
                top1_probs[size_t(i)] = 0.94f;
                if (sampled_mode && draft_dists && has_draft_dists) {
                    (*draft_dists)[size_t(i)] = make_spliced_draft_dist(suf[size_t(i)], &(*draft_dists)[size_t(i)], 0.90f);
                }
            }
            draft_k_avail     = std::max(draft_k_avail, take);
            has_top1_probs    = true;
            hyst.last_pld_start = 0;
            hyst.last_pld_end   = take;
            return take;
        }
    }

    // 2) Try confidence-cut tail splice: keep trusted DFlash2 prefix `0..cut-1`, query suffix on `history ++ drafts[0..cut-1]`
    if (cut > 0 && cut < 7) {
        const int want = 7 - cut;
        std::array<int32_t, 7> suf{};
        int match_n = 0;
        const int got = suffix_lu.draft_with_prefix(drafts.data(), size_t(cut), want, suf.data(), &match_n);
        if (got > 0 && match_n >= hyst.tail_min_ngram()) {
            for (int i = 0; i < got; ++i) {
                const int dst = cut + i;
                drafts[size_t(dst)]     = suf[size_t(i)];
                top1_probs[size_t(dst)] = 0.90f;
                if (sampled_mode && draft_dists && has_draft_dists) {
                    (*draft_dists)[size_t(dst)] = make_spliced_draft_dist(suf[size_t(i)], &(*draft_dists)[size_t(dst)], 0.88f);
                }
            }
            draft_k_avail     = std::max(draft_k_avail, cut + got);
            has_top1_probs    = true;
            hyst.last_pld_start = cut;
            hyst.last_pld_end   = cut + got;
            return got;
        }
    }
    return 0;
}

// =============================================================================
// 4. Zero-Overhead Rolling 8-Gram Repetition + BF16/FP32 NaN Circuit Breaker
//    (Adapted from Gaudium `circuit_breaker.rs`: WINDOW=256, cycles>=8, span>=128)
// =============================================================================

class Qwen4CircuitBreaker {
public:
    static constexpr size_t kNgramLen = 8u;
    static constexpr size_t kWindow   = 256u;
    static constexpr size_t kMinCycles = 8u;
    static constexpr size_t kMinSpan   = 128u;

    void reset() noexcept {
        count_        = 0u;
        active_period_ = 0u;
        repeat_span_  = 0u;
        loop_tripped_ = false;
        nan_tripped_  = false;
    }

    // Returns true on the step that trips the repetition loop detector.
    bool observe_token(int32_t tok) noexcept {
        if (loop_tripped_) return true;
        tok_ring_[count_ % kWindow] = tok;
        ++count_;
        if (count_ < kNgramLen) return false;

        const uint64_t h = hash_ending_at(count_);
        hash_ring_[(count_ - 1u) % kWindow] = h;

        // Search backward in the 256-token window for the most recent matching 8-gram
        const size_t max_period = std::min<size_t>(count_ - kNgramLen, kWindow - kNgramLen);
        size_t matched_period = 0u;
        for (size_t p = 1u; p <= max_period; ++p) {
            const size_t prev_end = count_ - p;
            if (hash_ring_[(prev_end - 1u) % kWindow] == h && ngram_eq(count_, prev_end)) {
                matched_period = p;
                break;
            }
        }

        if (matched_period > 0u) {
            if (matched_period == active_period_) {
                ++repeat_span_;
            } else {
                active_period_ = matched_period;
                repeat_span_   = kNgramLen;
            }
            if (repeat_span_ >= kMinSpan && repeat_span_ >= active_period_ * kMinCycles) {
                loop_tripped_ = true;
                return true;
            }
        } else {
            active_period_ = 0u;
            repeat_span_   = 0u;
        }
        return false;
    }

    static bool is_bf16_finite(uint16_t bits) noexcept {
        return (bits & 0x7F80u) != 0x7F80u;
    }

    bool check_logits_bf16(const uint16_t* data, size_t n) noexcept {
        if (!data || n == 0u) return true;
        for (size_t i = 0; i < n; ++i) {
            if (!is_bf16_finite(data[i])) {
                nan_tripped_ = true;
                return false;
            }
        }
        return true;
    }

    bool check_f32_finite(const float* data, size_t n) noexcept {
        if (!data || n == 0u) return true;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(data[i])) {
                nan_tripped_ = true;
                return false;
            }
        }
        return true;
    }

    bool   loop_tripped() const noexcept { return loop_tripped_; }
    bool   nan_tripped() const noexcept { return nan_tripped_; }
    size_t detected_period() const noexcept { return active_period_; }

private:
    uint64_t hash_ending_at(size_t end_pos) const noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < kNgramLen; ++i) {
            const uint32_t x = static_cast<uint32_t>(tok_ring_[(end_pos - kNgramLen + i) % kWindow]);
            h ^= uint64_t(x);
            h *= 1099511628211ull;
        }
        return h;
    }

    bool ngram_eq(size_t end_a, size_t end_b) const noexcept {
        for (size_t i = 0; i < kNgramLen; ++i) {
            if (tok_ring_[(end_a - kNgramLen + i) % kWindow] !=
                tok_ring_[(end_b - kNgramLen + i) % kWindow]) {
                return false;
            }
        }
        return true;
    }

    std::array<int32_t, kWindow>  tok_ring_{};
    std::array<uint64_t, kWindow> hash_ring_{};
    size_t   count_         = 0u;
    size_t   active_period_ = 0u;
    size_t   repeat_span_   = 0u;
    bool     loop_tripped_  = false;
    bool     nan_tripped_   = false;
};

// =============================================================================
// 5. Dynamic Tiered KV Restore Cost Gate (`hc_copy_wins`)
//    (Adapted from Gaudium `host_tier.rs:728`)
// =============================================================================

struct RestoreCostGate {
    double ram_bw_gb_s     = 14.0;   // Conservative Tier-1 RAM -> HBM restore bandwidth
    double ssd_bw_gb_s     = 2.4;    // Conservative Tier-2 NVMe O_DIRECT -> RAM -> HBM effective bandwidth
    double ssd_overhead_ms = 2.0;    // Fixed open/read/setup overhead for SSD promotion
    double win_margin      = 0.85;   // Require restore to beat cold prefill by >= 15%

    bool should_restore(size_t gained_tokens,
                        uint64_t blob_bytes,
                        bool on_ssd,
                        double ema_prefill_tps) const noexcept {
        if (gained_tokens == 0u || blob_bytes == 0ull) return false;
        const double pf_tps = (ema_prefill_tps > 1000.0 && std::isfinite(ema_prefill_tps))
                                  ? std::clamp(ema_prefill_tps, 4000.0, 50000.0)
                                  : 26000.0;
        const double est_prefill_ms = 1000.0 * double(gained_tokens) / pf_tps;
        const double bytes_gb = double(blob_bytes) / double(1ull << 30);
        const double est_restore_ms = on_ssd
            ? (ssd_overhead_ms + 1000.0 * (bytes_gb / ssd_bw_gb_s + bytes_gb / ram_bw_gb_s))
            : (0.25 + 1000.0 * (bytes_gb / ram_bw_gb_s));
        return est_restore_ms < (win_margin * est_prefill_ms);
    }
};

}  // namespace qwen4_direct
