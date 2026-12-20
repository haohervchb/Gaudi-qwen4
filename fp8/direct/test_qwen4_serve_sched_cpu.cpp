// SPDX-License-Identifier: Apache-2.0
// Pure-CPU Unit Tests for `qwen4_serve_sched.hpp` & `CppSuffixLookup::draft_with_prefix`:
//   1. Qwen4LaneScheduler: solo zero-overhead, proportional owed decode credit, cap, SRPT + patience=16 aging
//   2. Qwen4AdaptiveCostModel: normalized LMS long-ctx non-poisoning, backward monotonicity, per-pos ProbCal
//   3. Confidence-Cut PLD + BranchThreshold hysteresis (16 -> 8 -> 16) + lossless T>0 SparseProbDist
//   4. Qwen4CircuitBreaker: 8-cycle/128-tok loop trip, zero false positives on quotes/code, BF16/FP32 NaN detection
//   5. RestoreCostGate (`hc_copy_wins`): RAM always wins, large SSD wins, tiny SSD loses to fast prefill
#include "qwen4_serve_sched.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

using namespace qwen4_direct;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void test_lane_scheduler() {
    Qwen4LaneScheduler sched;

    // 1. Solo prefill (`n_decoding == 0`): runs uninterrupted with 0 debt
    CHECK(sched.should_run_prefill_slice(1, 0));
    sched.record_prefill_slice(120'000.0, 1, 0);
    CHECK(sched.owed_decode_us() == 0.0);
    CHECK(sched.should_run_prefill_slice(1, 0));

    // 2. Mixed: 1 prefilling + 7 decoding -> 100 ms prefill credits 700 ms decode!
    CHECK(sched.should_run_prefill_slice(1, 7));
    sched.record_prefill_slice(100'000.0, 1, 7);
    CHECK(std::fabs(sched.owed_decode_us() - 700'000.0) < 1e-3);
    CHECK(!sched.should_run_prefill_slice(1, 7));

    // Drain 700 ms over 50 decode steps (14 ms each)
    for (int i = 0; i < 49; ++i) {
        sched.record_decode_step(14'000.0);
        CHECK(!sched.should_run_prefill_slice(1, 7));
    }
    sched.record_decode_step(14'000.0);
    CHECK(sched.owed_decode_us() == 0.0);
    CHECK(sched.should_run_prefill_slice(1, 7));

    // 3. Debt cap at 4.0 s
    sched.record_prefill_slice(10'000'000.0, 1, 8);
    CHECK(sched.owed_decode_us() == Qwen4LaneScheduler::kOwedCapUs);
    sched.reset_debt();

    // 4. SRPT picks shortest remaining prompt first, tie-break by arrive_seq
    std::vector<PrefillSlotCandidate> cands = {
        {0, 65536, 0, 1},
        {1, 1024,  0, 2},
        {2, 1024,  0, 3},
        {3, 4096,  0, 4},
    };
    CHECK(Qwen4LaneScheduler::pick_prefill_slot(cands) == 1);

    // 5. Aging: once slot 0 has been passed over >= 16 times, it preempts short arrivals!
    cands[0].slices_skipped = Qwen4LaneScheduler::kPrefillPatience;
    CHECK(Qwen4LaneScheduler::pick_prefill_slot(cands) == 0);

    // Among two overdue slots, highest `slices_skipped` wins (tie-break arrive_seq)
    cands[3].slices_skipped = Qwen4LaneScheduler::kPrefillPatience + 2;
    CHECK(Qwen4LaneScheduler::pick_prefill_slot(cands) == 3);

    std::printf("[PASS] test_lane_scheduler\n");
}

static void test_adaptive_cost_model() {
    Qwen4AdaptiveCostModel cm;

    // 1. Long-context (130K = 32 pages) observations must NOT poison short-context base_ms!
    const double base0 = cm.c1_t[2].base_ms;
    for (int i = 0; i < 40; ++i) {
        cm.observe_c1(/*V=*/8, /*pos=*/131072u, /*elapsed_ms=*/18.0);
    }
    const auto p_short = cm.predict_c1_ms(512u);
    const auto p_long  = cm.predict_c1_ms(131072u);
    CHECK(std::fabs(cm.c1_t[2].base_ms - base0) < 0.25);  // short-ctx unpoisoned!
    CHECK(p_long[2] > 15.0 && p_long[2] < 20.0);          // long-ctx tracked accurately!
    CHECK(p_short[0] <= p_short[1] && p_short[1] <= p_short[2]);
    CHECK(p_long[0]  <= p_long[1]  && p_long[1]  <= p_long[2]);

    // 2. Monotonicity clamp even if a smaller V temporarily observes a higher outlier spike
    cm.b8_t[0].base_ms = 22.0;  // V=2 artificially higher than V=4 (13.0)
    const auto pb8 = cm.predict_b8_ms(1024u);
    CHECK(pb8[0] <= pb8[1] && pb8[1] <= pb8[2] && pb8[2] <= pb8[3]);

    // 3. Per-position acceptance calibration learns decaying tail vs strong prefix
    PerPosProbCal cal;
    const std::array<float, 7> raw_p = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    // Simulate: pos 0..1 always accepted, pos 2 always rejected (true AL = 3.0 despite high raw_p!)
    for (int r = 0; r < 20; ++r) {
        cal.update(raw_p.data(), true, /*acc_drafts=*/2, /*K=*/7);
    }
    const double e4 = cal.expected_al(raw_p.data(), true, 7, 4, 0.0f, true);
    const double e8 = cal.expected_al(raw_p.data(), true, 7, 8, 0.0f, true);
    // Position 2 learned near-zero conditional acceptance -> V=8 gains almost nothing over V=4!
    CHECK(e4 > 2.2 && e4 < 3.6);
    CHECK((e8 - e4) < 0.85);

    std::printf("[PASS] test_adaptive_cost_model (p_short=%.2f, p_long=%.2f, e4=%.2f, e8=%.2f)\n",
                p_short[2], p_long[2], e4, e8);
}

static void test_confidence_cut_pld_and_hysteresis() {
    // Build a 16-gram + continuation sequence in CppSuffixLookup(4, 16, 16)
    CppSuffixLookup lu(4, 16, 16);
    std::vector<int32_t> pattern(30);
    for (int i = 0; i < 30; ++i) pattern[size_t(i)] = 1000 + i;
    lu.append(pattern.data(), pattern.size());
    // Filler noise
    for (int i = 0; i < 40; ++i) lu.append(5000 + i);
    // Now append only the first 6 tokens of `pattern` to history, while DFlash2 proposes tokens 6,7 confidently
    // and hallucinates tokens 8..12 with low confidence!
    lu.append(pattern.data(), 6);

    // 1. Direct `draft_with_prefix` with 2-token DFlash2 prefix [1006, 1007] matches 8-gram [1000..1007]
    //    and proposes exact continuation [1008, 1009, 1010, 1011, 1012]!
    const int32_t df_pref[2] = {1006, 1007};
    int32_t out_suf[5] = {};
    int match_n = 0;
    const int got = lu.draft_with_prefix(df_pref, 2, 5, out_suf, &match_n);
    CHECK(got == 5);
    CHECK(match_n == 8);
    for (int i = 0; i < 5; ++i) CHECK(out_suf[i] == 1008 + i);

    // 2. Confidence-cut splicing preserves DFlash2's 2 confident tokens and splices tail [2..6]
    PldHysteresisTracker hyst;
    CHECK(hyst.root_min_ngram() == 16);
    CHECK(!hyst.latched_low);

    std::array<int32_t, 7> drafts = {1006, 1007, 9991, 9992, 9993, 9994, 9995};
    std::array<float, 7>   probs  = {0.92f, 0.88f, 0.30f, 0.25f, 0.20f, 0.20f, 0.20f};
    std::array<SparseProbDist, 7> dists{};
    for (int i = 0; i < 7; ++i) {
        dists[size_t(i)].entries = {
            SparseProbDist::Entry{drafts[size_t(i)], 0.70},
            SparseProbDist::Entry{8880 + i, 0.30},
        };
        dists[size_t(i)].argmax_id = drafts[size_t(i)];
        dists[size_t(i)].sort_by_id();
    }
    int k_avail = 7;
    bool has_p = true;
    const int spliced = apply_confidence_cut_pld(
        lu, hyst, drafts, k_avail, probs, has_p, &dists, /*has_draft_dists=*/true, /*sampled_mode=*/true, 0.50f);
    CHECK(spliced == 5);
    CHECK(drafts[0] == 1006 && drafts[1] == 1007);  // trusted prefix preserved!
    for (int i = 0; i < 5; ++i) {
        CHECK(drafts[size_t(2 + i)] == 1008 + i);
        // Verify valid normalized SparseProbDist at every spliced position (lossless T>0!)
        const auto& d = dists[size_t(2 + i)];
        CHECK(d.argmax_id == 1008 + i);
        CHECK(std::fabs(d.prob_of(1008 + i) - 0.88) < 1e-6);
        double sum = 0.0;
        for (const auto& e : d.entries) {
            CHECK(e.prob > 0.0);
            sum += e.prob;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-6);
    }

    // 3. Hysteresis latch: sustained accepted lookup tokens drop root_min 16 -> 8, misses return 8 -> 16
    for (int r = 0; r < 10; ++r) {
        hyst.last_pld_start = 0;
        hyst.last_pld_end   = 7;
        hyst.observe_verify(7);
    }
    CHECK(hyst.latched_low);
    CHECK(hyst.root_min_ngram() == 8);

    for (int r = 0; r < 10; ++r) {
        hyst.last_pld_start = 0;
        hyst.last_pld_end   = 7;
        hyst.observe_verify(0);
    }
    CHECK(!hyst.latched_low);
    CHECK(hyst.root_min_ngram() == 16);

    // 4. Verify 16-gram exact root match works cleanly (5-bit hash tag test!)
    CppSuffixLookup lu16(4, 16, 16);
    lu16.append(pattern.data(), pattern.size());
    for (int i = 0; i < 50; ++i) lu16.append(7000 + i);
    lu16.append(pattern.data(), 16);
    int32_t out7[7] = {};
    int m16 = 0;
    const int g16 = lu16.draft(7, out7, &m16);
    CHECK(g16 == 7 && m16 == 16);
    for (int i = 0; i < 7; ++i) CHECK(out7[i] == 1016 + i);

    std::printf("[PASS] test_confidence_cut_pld_and_hysteresis\n");
}

static void test_circuit_breaker() {
    Qwen4CircuitBreaker cb;

    // 1. Normal diverse text + single 64-token quoted copy must NOT trip
    for (int i = 0; i < 300; ++i) CHECK(!cb.observe_token(100 + i));
    // Repeat tokens [100..163] ONCE -> 1 repeat cycle, must NOT trip!
    for (int i = 0; i < 64; ++i) CHECK(!cb.observe_token(100 + i));
    CHECK(!cb.loop_tripped());

    // 2. Period-12 degenerate repetition loop MUST trip around >= 128 tokens (>= 8 cycles)
    cb.reset();
    bool tripped = false;
    int trip_at = -1;
    for (int i = 0; i < 200; ++i) {
        if (cb.observe_token(2000 + (i % 12))) {
            tripped = true;
            trip_at = i;
            break;
        }
    }
    CHECK(tripped);
    CHECK(cb.detected_period() == 12u);
    CHECK(trip_at >= 120 && trip_at <= 160);

    // 3. BF16 & FP32 NaN/Inf detection
    cb.reset();
    const uint16_t ok_bf16[4]  = {0x3F80u, 0xBF80u, 0x0000u, 0x7F7Fu};
    const uint16_t nan_bf16[4] = {0x3F80u, 0x7FC0u, 0x0000u, 0x3F80u};
    const uint16_t inf_bf16[2] = {0x3F80u, 0xFF80u};
    CHECK(cb.check_logits_bf16(ok_bf16, 4));
    CHECK(!cb.nan_tripped());
    CHECK(!cb.check_logits_bf16(nan_bf16, 4));
    CHECK(cb.nan_tripped());
    cb.reset();
    CHECK(!cb.check_logits_bf16(inf_bf16, 2));
    CHECK(cb.nan_tripped());

    cb.reset();
    const float ok_f32[3] = {-1.0f, 0.0f, 42.5f};
    const float bad_f32[3] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
    CHECK(cb.check_f32_finite(ok_f32, 3));
    CHECK(!cb.check_f32_finite(bad_f32, 3));
    CHECK(cb.nan_tripped());

    std::printf("[PASS] test_circuit_breaker (period=12 tripped at tok %d)\n", trip_at);
}

static void test_restore_cost_gate() {
    RestoreCostGate gate;
    // Tier-1 RAM: 16K prefix (~180 MiB) takes ~13 ms vs ~615 ms prefill -> MUST restore
    CHECK(gate.should_restore(16384u, 180ull << 20, /*on_ssd=*/false, 26000.0));
    // Tier-2 SSD: 64K prefix (~700 MiB) takes ~340 ms vs ~2460 ms prefill -> MUST restore
    CHECK(gate.should_restore(65536u, 700ull << 20, /*on_ssd=*/true, 26000.0));
    // Tier-2 SSD: tiny 512-tok gain (~120 MiB blob with GDN+DF2 state) takes ~60 ms vs ~14 ms V7 prefill -> MUST skip!
    CHECK(!gate.should_restore(512u, 120ull << 20, /*on_ssd=*/true, 36000.0));

    std::printf("[PASS] test_restore_cost_gate\n");
}

int main() {
    test_lane_scheduler();
    test_adaptive_cost_model();
    test_confidence_cut_pld_and_hysteresis();
    test_circuit_breaker();
    test_restore_cost_gate();
    std::printf("ALL qwen4_serve_sched CPU TESTS PASSED!\n");
    return 0;
}
