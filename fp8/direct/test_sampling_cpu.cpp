// SPDX-License-Identifier: Apache-2.0
// 100% CPU-only unit test, statistical TV-distance proof & V=248320 latency benchmark
// for `qwen4_sampling.{hpp,cpp}`.
#include "qwen4_sampling.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open " + path);
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Short read on " + path);
    }
    return out;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

double tv_distance(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) s += std::abs(p[i] - q[i]);
    return 0.5 * s;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string golden_dir = (argc > 1)
        ? argv[1]
        : qwen4_direct::fp8_path("reference/golden");

    constexpr int kV = 248320;

    // -------------------------------------------------------------------------
    // 1. Real Qwen4 golden logits (V = 248320) exact argmax + tie-break + NaN
    // -------------------------------------------------------------------------
    const auto q4_logits_f32 = read_bin<float>(golden_dir + "/raw/prefill_last_logits.bin");
    const auto q4_top16_idx  = read_bin<int32_t>(golden_dir + "/raw/prefill_logits_top16_indices.bin");
    const auto q4_top16_val  = read_bin<float>(golden_dir + "/raw/prefill_logits_top16_values.bin");
    require(static_cast<int>(q4_logits_f32.size()) == kV, "prefill_last_logits.size() == 248320");
    require(q4_top16_idx.size() == 16 * 16, "top16_idx size");

    const int32_t expected_top1 = q4_top16_idx[15 * 16 + 0];
    const float expected_max    = q4_top16_val[15 * 16 + 0];

    std::vector<uint16_t> q4_logits_bf16(kV);
    for (int i = 0; i < kV; ++i) q4_logits_bf16[i] = f32_to_bf16_rne(q4_logits_f32[i]);

    float got_max_f32 = 0.0f, got_max_bf16 = 0.0f;
    const int32_t am_f32  = argmax_f32(q4_logits_f32.data(), kV, &got_max_f32);
    const int32_t am_bf16 = argmax_bf16(q4_logits_bf16.data(), kV, &got_max_bf16);
    require(am_f32 == expected_top1, "argmax_f32 matches Qwen4 golden top-1");
    require(am_bf16 == expected_top1, "argmax_bf16 matches Qwen4 golden top-1");
    require(std::abs(got_max_f32 - expected_max) < 1e-4f, "argmax_f32 max value matches golden");

    // Lowest-index tie-breaking including BF16 -0.0 vs +0.0
    {
        std::vector<uint16_t> tie_bf16(256, f32_to_bf16_rne(-2.0f));
        tie_bf16[37] = 0x8000u;  // -0.0
        tie_bf16[91] = 0x0000u;  // +0.0
        require(argmax_bf16(tie_bf16.data(), 256) == 37, "BF16 -0.0/+0.0 lowest-index tie-break");

        std::vector<float> tie_f32(256, -5.0f);
        tie_f32[19] = 3.5f;
        tie_f32[130] = 3.5f;
        require(argmax_f32(tie_f32.data(), 256) == 19, "F32 lowest-index tie-break");
    }
    std::printf("[PASS] Real Qwen4 golden V=248320 argmax (id=%d, val=%.4f) & tie-breaking exact!\n",
                am_f32, got_max_f32);

    // -------------------------------------------------------------------------
    // 2. Stochastic sampling filters: temperature, top_k, min_p, top_p
    // -------------------------------------------------------------------------
    {
        constexpr int M = 10;
        const std::array<float, M> logits = {4.0f, 3.0f, 2.5f, 1.5f, 1.0f, 0.5f, 0.0f, -1.0f, -2.0f, -3.0f};
        std::array<uint16_t, M> logits_b{};
        for (int i = 0; i < M; ++i) logits_b[i] = f32_to_bf16_rne(logits[i]);

        // top_k = 3
        SamplingParams pk;
        pk.temperature = 1.0f;
        pk.top_k = 3;
        pk.seed = 42;
        const auto dk = build_filtered_dist_f32(logits.data(), M, pk);
        require(dk.entries.size() == 3, "top_k=3 keeps exactly 3 entries");
        for (const auto& e : dk.entries) require(e.id < 3, "top_k=3 keeps top 3 ids");

        // min_p = 0.25 -> exp(x - 4.0) >= 0.25 => x >= 4.0 + ln(0.25) = 2.6137 => only ids {0, 1}
        SamplingParams pm;
        pm.temperature = 1.0f;
        pm.min_p = 0.25f;
        pm.seed = 42;
        const auto dm = build_filtered_dist_f32(logits.data(), M, pm);
        require(dm.entries.size() == 2, "min_p=0.25 keeps exactly ids {0, 1}");
        require(dm.prob_of(0) > 0.7 && dm.prob_of(1) > 0.2 && dm.prob_of(2) == 0.0, "min_p support exact");

        // top_p = 0.75 (ids 0,1,2 have raw probs ~0.583, 0.214, 0.130 => cum(0,1)=0.797 >= 0.75)
        SamplingParams pp;
        pp.temperature = 1.0f;
        pp.top_p = 0.75f;
        pp.seed = 42;
        const auto dp = build_filtered_dist_f32(logits.data(), M, pp);
        require(dp.entries.size() == 2, "top_p=0.75 keeps exactly 2 entries");

        // Verify F32 == BF16 exact distribution on BF16-exact logits
        const auto dp_b = build_filtered_dist_bf16(logits_b.data(), M, pp);
        require(dp.entries.size() == dp_b.entries.size(), "F32 vs BF16 dist size parity");
        for (size_t i = 0; i < dp.entries.size(); ++i) {
            require(dp.entries[i].id == dp_b.entries[i].id &&
                    std::abs(dp.entries[i].prob - dp_b.entries[i].prob) < 1e-12,
                    "F32 vs BF16 exact dist parity");
        }

        // Empirical sampling TV check over 100k draws
        SamplingParams ps;
        ps.temperature = 0.8f;
        ps.top_k = 6;
        ps.top_p = 0.95f;
        ps.seed = 1337;
        const auto exact_d = build_filtered_dist_f32(logits.data(), M, ps);
        std::vector<double> p_ref(M, 0.0), p_emp(M, 0.0);
        for (const auto& e : exact_d.entries) p_ref[e.id] = e.prob;
        constexpr int N_TRIALS = 100000;
        for (int t = 0; t < N_TRIALS; ++t) {
            const int32_t tok = sample_token_f32(logits.data(), M, ps, static_cast<uint64_t>(t));
            require(tok >= 0 && tok < M && p_ref[tok] > 0.0, "sampled token in valid support");
            p_emp[tok] += 1.0 / N_TRIALS;
        }
        const double tv = tv_distance(p_emp, p_ref);
        require(tv < 0.005, "sampling empirical TV < 0.005");
        std::printf("[PASS] Sampling filters (temp/top_k/min_p/top_p) + 100k empirical TV=%.5f (< 0.005)!\n", tv);

        // Adversarial single-pass V=248320 checks: global max at very last index (248319) AND all-negative logits!
        {
            std::vector<float> adv_f32(kV, -12.0f);
            adv_f32[10] = -4.0f;
            adv_f32[kV - 3] = 2.0f;
            adv_f32[kV - 2] = 3.5f;
            adv_f32[kV - 1] = 5.0f;  // max at very end!
            std::vector<uint16_t> adv_bf16(kV);
            for (int i = 0; i < kV; ++i) adv_bf16[i] = f32_to_bf16_rne(adv_f32[i]);

            SamplingParams ap;
            ap.temperature = 0.7f;
            ap.top_k = 3;
            ap.top_p = 1.0f;
            auto df = build_filtered_dist_f32(adv_f32.data(), kV, ap);
            auto db = build_filtered_dist_bf16(adv_bf16.data(), kV, ap);
            df.sort_by_id();
            db.sort_by_id();
            require(df.argmax_id == kV - 1 && db.argmax_id == kV - 1, "single-pass late-max argmax exact");
            require(df.entries.size() == 3 && db.entries.size() == 3, "single-pass late-max top_k=3 exact");
            require(df.entries[0].id == kV - 3 && df.entries[1].id == kV - 2 && df.entries[2].id == kV - 1,
                    "single-pass late-max ids exact");
            for (size_t i = 0; i < 3; ++i) {
                require(db.entries[i].id == df.entries[i].id &&
                        std::abs(db.entries[i].prob - df.entries[i].prob) < 1e-12,
                        "single-pass late-max BF16==F32 exact");
            }

            // All-negative V=248320 logits
            std::vector<float> neg_f32(kV, -20.0f);
            neg_f32[500] = -3.0f;
            neg_f32[200000] = -2.0f;
            neg_f32[240000] = -1.5f;
            std::vector<uint16_t> neg_bf16(kV);
            for (int i = 0; i < kV; ++i) neg_bf16[i] = f32_to_bf16_rne(neg_f32[i]);
            auto dnf = build_filtered_dist_f32(neg_f32.data(), kV, ap);
            auto dnb = build_filtered_dist_bf16(neg_bf16.data(), kV, ap);
            dnf.sort_by_id();
            dnb.sort_by_id();
            require(dnf.argmax_id == 240000 && dnb.argmax_id == 240000, "all-negative V=248320 argmax exact");
            require(dnf.entries.size() == 3 && dnb.entries.size() == 3 &&
                    dnf.entries[0].id == 500 && dnf.entries[1].id == 200000 && dnf.entries[2].id == 240000,
                    "all-negative V=248320 top_k=3 exact");
            for (size_t i = 0; i < 3; ++i) {
                require(dnb.entries[i].id == dnf.entries[i].id &&
                        std::abs(dnb.entries[i].prob - dnf.entries[i].prob) < 1e-12,
                        "all-negative V=248320 BF16==F32 exact");
            }
            std::printf("[PASS] Adversarial single-pass V=248320 checks (late-max at 248319 & all-negative) exact!\n");
        }
    }

    // -------------------------------------------------------------------------
    // 3. Presence & Repetition Penalties (exact vs naive reference on V=248320!)
    // -------------------------------------------------------------------------
    {
        // History includes the golden top-1 token (plus duplicates & negative-logit tokens!)
        std::vector<int32_t> hist = {
            expected_top1, expected_top1,  // duplicate -> MUST only penalize once!
            q4_top16_idx[15 * 16 + 1],
            q4_top16_idx[15 * 16 + 2],
            0, 1, 2, 100, 50000, 248319
        };
        SamplingParams pen_p;
        pen_p.temperature = 0.8f;
        pen_p.top_k = 16;
        pen_p.top_p = 0.95f;
        pen_p.presence_penalty = 1.5f;
        pen_p.repetition_penalty = 1.25f;
        pen_p.seed = 999;

        // Naive full-vocab reference
        std::vector<float> ref_logits = q4_logits_f32;
        std::vector<uint8_t> seen(kV, 0);
        for (int32_t id : hist) {
            if (!seen[id]) {
                seen[id] = 1;
                float v = ref_logits[id];
                v = (v > 0.0f) ? (v / pen_p.repetition_penalty) : (v * pen_p.repetition_penalty);
                v -= pen_p.presence_penalty;
                ref_logits[id] = v;
            }
        }
        SamplingParams no_pen = pen_p;
        no_pen.presence_penalty = 0.0f;
        no_pen.repetition_penalty = 1.0f;

        // Check greedy with penalties (top-1 was penalized down!)
        SamplingParams greedy_pen = pen_p;
        greedy_pen.temperature = 0.0f;
        const int32_t g_fast = sample_token_f32(q4_logits_f32.data(), kV, greedy_pen, 0, hist);
        const int32_t g_ref  = argmax_f32(ref_logits.data(), kV);
        require(g_fast == g_ref, "Greedy penalty argmax matches naive full-vocab reference");
        require(g_fast != expected_top1, "Penalty actually demoted golden top-1 token");

        // Check stochastic distribution exact parity
        auto d_fast = build_filtered_dist_f32(q4_logits_f32.data(), kV, pen_p, hist);
        auto d_ref  = build_filtered_dist_f32(ref_logits.data(), kV, no_pen);
        d_fast.sort_by_id();
        d_ref.sort_by_id();
        require(d_fast.entries.size() == d_ref.entries.size(), "Penalty dist size matches naive ref");
        for (size_t i = 0; i < d_fast.entries.size(); ++i) {
            require(d_fast.entries[i].id == d_ref.entries[i].id &&
                    std::abs(d_fast.entries[i].prob - d_ref.entries[i].prob) < 1e-12,
                    "Penalty dist exact match vs naive full-vocab ref");
        }

        // Also check BF16 penalty parity vs naive BF16->F32 penalized reference
        std::vector<float> ref_bf16_pen(kV);
        for (int i = 0; i < kV; ++i) {
            float v = bf16_to_f32(q4_logits_bf16[i]);
            if (seen[i]) {
                v = (v > 0.0f) ? (v / pen_p.repetition_penalty) : (v * pen_p.repetition_penalty);
                v -= pen_p.presence_penalty;
            }
            ref_bf16_pen[i] = v;
        }
        auto d_bf_fast = build_filtered_dist_bf16(q4_logits_bf16.data(), kV, pen_p, hist);
        auto d_bf_ref  = build_filtered_dist_f32(ref_bf16_pen.data(), kV, no_pen);
        d_bf_fast.sort_by_id();
        d_bf_ref.sort_by_id();
        require(d_bf_fast.entries.size() == d_bf_ref.entries.size(), "BF16 penalty dist size exact");
        for (size_t i = 0; i < d_bf_fast.entries.size(); ++i) {
            require(d_bf_fast.entries[i].id == d_bf_ref.entries[i].id &&
                    std::abs(d_bf_fast.entries[i].prob - d_bf_ref.entries[i].prob) < 1e-12,
                    "BF16 penalty dist exact match");
        }
        std::printf("[PASS] Zero-copy presence+repetition penalties on V=248320 (F32 & BF16 exact vs naive ref; top1 %d -> %d)!\n",
                    expected_top1, g_fast);
    }

    // -------------------------------------------------------------------------
    // 4. Exact Lossless Speculative Verification (Greedy + 100k-trial TV Proof!)
    // -------------------------------------------------------------------------
    {
        // 4A. Greedy fast-path
        const int32_t draft[4]  = {10, 20, 30, 40};
        const int32_t tgt_0[5]  = {99, 20, 30, 40, 50};
        const int32_t tgt_2[5]  = {10, 20, 77, 40, 50};
        const int32_t tgt_4[5]  = {10, 20, 30, 40, 88};

        auto r0 = verify_speculative_greedy(draft, 4, tgt_0);
        require(r0.accepted_count == 0 && r0.bonus_token == 99 && r0.emitted == std::vector<int32_t>({99}), "greedy acc=0");
        auto r2 = verify_speculative_greedy(draft, 4, tgt_2);
        require(r2.accepted_count == 2 && r2.bonus_token == 77 && r2.emitted == std::vector<int32_t>({10, 20, 77}), "greedy acc=2");
        auto r4 = verify_speculative_greedy(draft, 4, tgt_4);
        require(r4.accepted_count == 4 && r4.bonus_token == 88 && r4.emitted == std::vector<int32_t>({10, 20, 30, 40, 88}), "greedy acc=4");

        // 4B. Stochastic draft q != p: 100,000 trials -> prove exact marginal == p (TV < 0.005!)
        constexpr int M = 8;
        const std::array<float, M> p_logits = {2.2f, 1.9f, 1.4f, 0.8f, 0.3f, -0.2f, -0.9f, -1.5f};
        const std::array<float, M> q_logits = {1.3f, 2.5f, 0.4f, 1.7f, -0.5f, 0.9f, -0.2f, -1.0f};
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.seed = 2026;
        const SparseProbDist p_dist = build_filtered_dist_f32(p_logits.data(), M, sp);
        SparseProbDist q_dist = build_filtered_dist_f32(q_logits.data(), M, sp);
        q_dist.sort_by_id();

        std::vector<double> p_true(M, 0.0);
        for (const auto& e : p_dist.entries) p_true[e.id] = e.prob;

        // Build 2-row target logits [p_logits, p_logits] (K = 1)
        std::vector<float> tgt_rows(2 * M);
        std::copy(p_logits.begin(), p_logits.end(), tgt_rows.begin());
        std::copy(p_logits.begin(), p_logits.end(), tgt_rows.begin() + M);

        constexpr int N_TRIALS = 100000;
        std::vector<double> emp_stoch(M, 0.0);
        int acc_stoch = 0;
        for (int t = 0; t < N_TRIALS; ++t) {
            const double u_draft = deterministic_uniform01(777777ull, static_cast<uint64_t>(t), 0x1234ull);
            const int32_t d_tok = q_dist.sample(u_draft);
            const auto vr = verify_speculative_chain(&d_tok, 1, tgt_rows.data(), M, sp,
                                                     static_cast<uint64_t>(t) * 4ull, &q_dist);
            require(!vr.emitted.empty(), "emitted non-empty");
            emp_stoch[vr.emitted[0]] += 1.0 / N_TRIALS;
            acc_stoch += vr.accepted_count;
        }
        const double tv_stoch = tv_distance(emp_stoch, p_true);
        // Theoretical expected acceptance rate = sum_x min(p(x), q(x))
        double exp_acc = 0.0;
        for (int x = 0; x < M; ++x) exp_acc += std::min(p_true[x], q_dist.prob_of(x));
        const double emp_acc = static_cast<double>(acc_stoch) / N_TRIALS;
        require(tv_stoch < 0.005, "Stochastic draft speculative verify TV < 0.005");
        require(std::abs(emp_acc - exp_acc) < 0.005, "Stochastic acceptance rate matches sum min(p,q)");

        // 4C. Deterministic point-mass draft q(d)=1 (DFlash2 / suffix lookup): 100,000 trials!
        std::vector<double> emp_det(M, 0.0);
        int acc_det = 0;
        const int32_t fixed_draft = 1;  // deliberately NOT the argmax (id 0)!
        for (int t = 0; t < N_TRIALS; ++t) {
            const auto vr = verify_speculative_chain(&fixed_draft, 1, tgt_rows.data(), M, sp,
                                                     static_cast<uint64_t>(t) * 4ull, nullptr);
            emp_det[vr.emitted[0]] += 1.0 / N_TRIALS;
            acc_det += vr.accepted_count;
        }
        const double tv_det = tv_distance(emp_det, p_true);
        const double emp_acc_det = static_cast<double>(acc_det) / N_TRIALS;
        require(tv_det < 0.005, "Deterministic draft speculative verify TV < 0.005");
        require(std::abs(emp_acc_det - p_true[fixed_draft]) < 0.005, "Deterministic acceptance rate matches p(d)");

        // 4D. Multi-step chain K=3 joint verification (token 0 ~ p0 AND token 1 | acc0 ~ p1)
        const std::array<float, M> p1_logits = {0.5f, 2.4f, 1.8f, 1.1f, 0.2f, -0.3f, -1.0f, -1.2f};
        const SparseProbDist p1_dist = build_filtered_dist_f32(p1_logits.data(), M, sp);
        std::vector<double> p1_true(M, 0.0);
        for (const auto& e : p1_dist.entries) p1_true[e.id] = e.prob;

        std::array<SparseProbDist, 4> t_chain = {p_dist, p1_dist, p_dist, p1_dist};
        std::array<SparseProbDist, 3> q_chain = {q_dist, q_dist, q_dist};
        std::vector<double> emp_step1(M, 0.0);
        int step1_cnt = 0;
        for (int t = 0; t < N_TRIALS; ++t) {
            int32_t d3[3] = {
                q_dist.sample(deterministic_uniform01(111ull, static_cast<uint64_t>(t), 1)),
                q_dist.sample(deterministic_uniform01(111ull, static_cast<uint64_t>(t), 2)),
                q_dist.sample(deterministic_uniform01(111ull, static_cast<uint64_t>(t), 3)),
            };
            const auto vr = verify_speculative_chain_dists(d3, 3, t_chain.data(), q_chain.data(),
                                                           2026ull, static_cast<uint64_t>(t) * 8ull);
            if (vr.accepted_count >= 1) {
                // Emitted[1] MUST have exact marginal p1_true!
                emp_step1[vr.emitted[1]] += 1.0;
                ++step1_cnt;
            }
        }
        for (double& v : emp_step1) v /= static_cast<double>(step1_cnt);
        const double tv_step1 = tv_distance(emp_step1, p1_true);
        require(tv_step1 < 0.005, "Multi-step chain step-1 marginal TV < 0.005");

        std::printf("[PASS] Lossless speculative verify (100k trials):\n");
        std::printf("       stochastic q!=p : TV=%.5f (<0.005), acc=%.4f (exact=%.4f)\n", tv_stoch, emp_acc, exp_acc);
        std::printf("       det point-mass  : TV=%.5f (<0.005), acc=%.4f (exact=%.4f)\n", tv_det, emp_acc_det, p_true[fixed_draft]);
        std::printf("       chain K=3 step1 : TV=%.5f (<0.005, n=%d)\n", tv_step1, step1_cnt);
    }

    // -------------------------------------------------------------------------
    // 5. CppSuffixLookup tests (longest match, recency, rollback)
    // -------------------------------------------------------------------------
    {
        CppSuffixLookup suf(/*min_ngram=*/2, /*max_ngram=*/6, /*table_bits=*/14);
        const std::vector<int32_t> doc = {
            10, 20, 30, 40, 50, 60, 70, 80,   // first occurrence of [10,20,30] -> [40,50,60,70,80]
            1, 2, 3,
            10, 20, 30, 99, 98, 97,           // more recent occurrence of [10,20,30] -> [99,98,97]
            4, 5, 6,
            10, 20, 30                        // current suffix -> should draft [99,98,97,4,5,6] (recency!)
        };
        suf.append(doc.data(), doc.size());
        int32_t out[6] = {};
        int matched_n = 0;
        int got = suf.draft(6, out, &matched_n);
        require(matched_n == 3 && got == 6, "suffix lookup matched n=3, len=6");
        const int32_t exp1[6] = {99, 98, 97, 4, 5, 6};
        for (int i = 0; i < 6; ++i) require(out[i] == exp1[i], "recency match continuation exact");

        // Append 40 -> now suffix [10,20,30,40] uniquely matches the FIRST occurrence -> [50,60,70,80]!
        suf.append(40);
        got = suf.draft(4, out, &matched_n);
        require(matched_n == 4 && got == 4, "longer n=4 suffix overrides shorter recent n=3");
        const int32_t exp2[4] = {50, 60, 70, 80};
        for (int i = 0; i < 4; ++i) require(out[i] == exp2[i], "longer match continuation exact");

        // Truncate back 1 token -> restores n=3 recency match
        suf.truncate(doc.size());
        got = suf.draft(3, out, &matched_n);
        require(matched_n == 3 && got == 3 && out[0] == 99 && out[1] == 98 && out[2] == 97,
                "truncate rollback exact");

        std::printf("[PASS] CppSuffixLookup: recency bias, longest-ngram priority, and truncate rollback exact!\n");
    }

    // -------------------------------------------------------------------------
    // 5B. Sun et al. (2024) Exact Lossless Block Verification Proof + Top-64 Parity
    // -------------------------------------------------------------------------
    {
        constexpr int V4 = 4;
        constexpr int K3 = 3;
        const double P[V4][V4] = {
            {0.55, 0.25, 0.15, 0.05},
            {0.10, 0.50, 0.30, 0.10},
            {0.20, 0.15, 0.45, 0.20},
            {0.35, 0.30, 0.20, 0.15},
        };
        const double Q[V4][V4] = {
            {0.30, 0.45, 0.15, 0.10},
            {0.25, 0.25, 0.35, 0.15},
            {0.10, 0.35, 0.25, 0.30},
            {0.20, 0.40, 0.30, 0.10},
        };
        auto mk = [&](const double row[V4]) {
            SparseProbDist d;
            for (int v = 0; v < V4; ++v) d.entries.push_back({v, row[v]});
            d.argmax_id = static_cast<int32_t>(std::max_element(row, row + V4) - row);
            d.sort_by_id();
            return d;
        };

        constexpr int N_MC = 400000;
        std::vector<double> cnt_blk(V4 * V4 * V4, 0.0), cnt_tok(V4 * V4 * V4, 0.0), exact_p(V4 * V4 * V4, 0.0);
        for (int a = 0; a < V4; ++a)
            for (int b = 0; b < V4; ++b)
                for (int c = 0; c < V4; ++c)
                    exact_p[static_cast<size_t>((a * V4 + b) * V4 + c)] = P[0][a] * P[a][b] * P[b][c];

        double al_blk = 0.0, al_tok = 0.0;
        for (int trial = 0; trial < N_MC; ++trial) {
            auto sim = [&](bool use_block, double& al_sum, std::vector<double>& cnt) {
                std::vector<int> seq;
                seq.reserve(K3 + 1);
                int prev = 0;
                uint64_t step = 0;
                while (static_cast<int>(seq.size()) < K3) {
                    std::array<int32_t, K3> drafts{};
                    std::array<SparseProbDist, K3> qd{};
                    std::array<SparseProbDist, K3 + 1> pd{};
                    int cur = prev;
                    for (int i = 0; i < K3; ++i) {
                        qd[static_cast<size_t>(i)] = mk(Q[cur]);
                        pd[static_cast<size_t>(i)] = mk(P[cur]);
                        const double u = deterministic_uniform01(
                            1234567ull + static_cast<uint64_t>(trial) * 97ull,
                            step * 13ull + static_cast<uint64_t>(i), 11ull);
                        drafts[static_cast<size_t>(i)] = qd[static_cast<size_t>(i)].sample(u);
                        cur = drafts[static_cast<size_t>(i)];
                    }
                    pd[K3] = mk(P[cur]);
                    SpecVerifyOutput vo = use_block
                        ? verify_speculative_block_dists(drafts.data(), K3, pd.data(), qd.data(),
                                                         9876543ull + static_cast<uint64_t>(trial) * 31ull, step * 7ull)
                        : verify_speculative_chain_dists(drafts.data(), K3, pd.data(), qd.data(),
                                                         9876543ull + static_cast<uint64_t>(trial) * 31ull, step * 7ull);
                    if (step == 0) al_sum += static_cast<double>(vo.accepted_count + 1);
                    for (int32_t tok : vo.emitted) {
                        if (static_cast<int>(seq.size()) < K3) {
                            seq.push_back(tok);
                            prev = tok;
                        }
                    }
                    ++step;
                }
                cnt[static_cast<size_t>((seq[0] * V4 + seq[1]) * V4 + seq[2])] += 1.0 / N_MC;
            };
            sim(true, al_blk, cnt_blk);
            sim(false, al_tok, cnt_tok);
        }
        const double tv_blk = tv_distance(cnt_blk, exact_p);
        const double tv_tok = tv_distance(cnt_tok, exact_p);
        require(tv_blk < 0.005, "Block Verification 400k 3-tok joint TV < 0.005");
        require(al_blk > al_tok * 1.05, "Block Verification E[AL] strictly > Token-by-Token E[AL]");
        std::printf("[PASS] Sun et al. Block Verification 400k MC lossless proof: TV=%.5f (<0.005), AL=%.4f vs Token=%.4f (+%.2f%%)!\n",
                    tv_blk, al_blk / N_MC, al_tok / N_MC, 100.0 * (al_blk - al_tok) / al_tok);
        (void)tv_tok;

        // Exact bit-parity check: verify_speculative_block_bf16 vs verify_speculative_block_topk (K_top=64)
        std::vector<std::pair<float, int32_t>> sorted_q4(kV);
        for (int i = 0; i < kV; ++i) sorted_q4[static_cast<size_t>(i)] = {bf16_to_f32(q4_logits_bf16[i]), i};
        std::partial_sort(sorted_q4.begin(), sorted_q4.begin() + 64, sorted_q4.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        std::vector<uint16_t> rows8_bf16(8 * kV);
        std::vector<int32_t>  rows8_ids(8 * 64);
        std::vector<float>    rows8_vals(8 * 64);
        for (int r = 0; r < 8; ++r) {
            std::copy(q4_logits_bf16.begin(), q4_logits_bf16.end(), rows8_bf16.begin() + r * kV);
            for (int k = 0; k < 64; ++k) {
                rows8_ids[static_cast<size_t>(r * 64 + k)]  = sorted_q4[static_cast<size_t>(k)].second;
                rows8_vals[static_cast<size_t>(r * 64 + k)] = sorted_q4[static_cast<size_t>(k)].first;
            }
        }
        SamplingParams sp_bv{};
        sp_bv.temperature = 1.0f;
        sp_bv.top_p = 0.95f;
        sp_bv.top_k = 20;
        sp_bv.seed = 777;
        const int32_t d7[7] = {
            sorted_q4[0].second, sorted_q4[1].second, sorted_q4[0].second,
            sorted_q4[2].second, sorted_q4[0].second, sorted_q4[3].second, sorted_q4[0].second
        };
        std::array<SparseProbDist, 7> q7{};
        for (int i = 0; i < 7; ++i) {
            q7[static_cast<size_t>(i)] = build_filtered_dist_topk(rows8_ids.data(), rows8_vals.data(), 16, sp_bv);
        }
        for (uint64_t pos = 0; pos < 50; ++pos) {
            const auto r_full = verify_speculative_block_bf16(d7, 7, rows8_bf16.data(), kV, sp_bv, pos, q7.data());
            const auto r_topk = verify_speculative_block_topk(d7, 7, rows8_ids.data(), rows8_vals.data(), 64, sp_bv, pos, q7.data());
            require(r_full.accepted_count == r_topk.accepted_count &&
                    r_full.bonus_token == r_topk.bonus_token &&
                    r_full.emitted == r_topk.emitted,
                    "verify_speculative_block_topk matches full-vocab verify_speculative_block_bf16 bit-for-bit");
        }
        std::printf("[PASS] verify_speculative_block_topk (K_top=64) == verify_speculative_block_bf16 (V=248320) 50/50 bit-exact!\n");
    }

    // -------------------------------------------------------------------------
    // 6. Latency Benchmarks over V = 248,320 (real Qwen4 logits!)
    // -------------------------------------------------------------------------
    std::printf("\n[BENCH] V = %d (real Qwen4 prefill_last_logits) latency:\n", kV);
    auto run_bench = [](const char* label, auto&& fn, int warmup = 200, int iters = 2000) {
        volatile int32_t sink = 0;
        for (int i = 0; i < warmup; ++i) sink = fn(i);
        std::vector<double> us(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            sink = fn(i);
            const auto t1 = std::chrono::steady_clock::now();
            us[static_cast<size_t>(i)] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        (void)sink;
        std::sort(us.begin(), us.end());
        const double p50 = us[us.size() / 2];
        const double p95 = us[(us.size() * 95) / 100];
        const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
        std::printf("  %-44s | median=%6.2f us | mean=%6.2f us | p95=%6.2f us\n", label, p50, mean, p95);
    };

    SamplingParams p_greedy;
    p_greedy.temperature = 0.0f;

    SamplingParams p_topkp;
    p_topkp.temperature = 0.7f;
    p_topkp.top_k = 20;
    p_topkp.top_p = 0.9f;
    p_topkp.seed = 42;

    SamplingParams p_minp;
    p_minp.temperature = 0.7f;
    p_minp.min_p = 0.05f;
    p_minp.top_p = 0.95f;
    p_minp.seed = 42;

    SamplingParams p_pen = p_topkp;
    p_pen.presence_penalty = 0.5f;
    p_pen.repetition_penalty = 1.1f;
    std::vector<int32_t> hist256(256);
    for (int i = 0; i < 256; ++i) hist256[i] = (i * 971 + 13) % kV;
    hist256[0] = expected_top1;

    run_bench("argmax_bf16 (greedy)", [&](int) { return argmax_bf16(q4_logits_bf16.data(), kV); });
    run_bench("argmax_f32  (greedy)", [&](int) { return argmax_f32(q4_logits_f32.data(), kV); });
    run_bench("sample_token_bf16 (T=0.7, k=20, p=0.9)", [&](int i) {
        return sample_token_bf16(q4_logits_bf16.data(), kV, p_topkp, static_cast<uint64_t>(i));
    });
    run_bench("sample_token_bf16 (T=0.7, min_p=0.05)", [&](int i) {
        return sample_token_bf16(q4_logits_bf16.data(), kV, p_minp, static_cast<uint64_t>(i));
    });
    run_bench("sample_token_bf16 (T=0.7 + 256-tok pen)", [&](int i) {
        return sample_token_bf16(q4_logits_bf16.data(), kV, p_pen, static_cast<uint64_t>(i), hist256);
    });
    run_bench("sample_token_f32  (T=0.7, k=20, p=0.9)", [&](int i) {
        return sample_token_f32(q4_logits_f32.data(), kV, p_topkp, static_cast<uint64_t>(i));
    });
    run_bench("sample_token_f32  (T=0.7, min_p=0.05)", [&](int i) {
        return sample_token_f32(q4_logits_f32.data(), kV, p_minp, static_cast<uint64_t>(i));
    });
    run_bench("sample_token_f32  (T=0.7 + 256-tok pen)", [&](int i) {
        return sample_token_f32(q4_logits_f32.data(), kV, p_pen, static_cast<uint64_t>(i), hist256);
    });

    // Benchmark speculative verify (K=8, 9 rows of BF16 logits)
    std::vector<uint16_t> rows9(9 * kV);
    for (int r = 0; r < 9; ++r) std::copy(q4_logits_bf16.begin(), q4_logits_bf16.end(), rows9.begin() + r * kV);
    const int32_t d8_all_match[8] = {
        expected_top1, expected_top1, expected_top1, expected_top1,
        expected_top1, expected_top1, expected_top1, expected_top1
    };
    run_bench("verify_chain_bf16 (K=8, greedy all-hit)", [&](int i) {
        auto r = verify_speculative_chain_bf16(d8_all_match, 8, rows9.data(), kV, p_greedy, static_cast<uint64_t>(i));
        return r.bonus_token;
    }, 50, 400);
    run_bench("verify_chain_bf16 (K=8, stoch det-draft)", [&](int i) {
        auto r = verify_speculative_chain_bf16(d8_all_match, 8, rows9.data(), kV, p_topkp, static_cast<uint64_t>(i));
        return r.bonus_token;
    }, 50, 400);

    // Benchmark CppSuffixLookup::draft(8) on a 4096-token document
    CppSuffixLookup bench_suf(2, 6, 16);
    std::vector<int32_t> doc4k(4096);
    for (int i = 0; i < 4096; ++i) doc4k[i] = (i * 131 + 7) % 50000;
    // Plant a match near the end
    for (int j = 0; j < 6; ++j) doc4k[4090 + j] = doc4k[1000 + j];
    bench_suf.append(doc4k.data(), doc4k.size());
    int32_t draft_buf[8];
    run_bench("CppSuffixLookup::draft(8) on 4K context", [&](int) {
        return bench_suf.draft(8, draft_buf);
    }, 500, 10000);

    std::printf("\n[ALL SAMPLING & SPECULATIVE VERIFY TESTS PASSED]\n");
    return 0;
}
