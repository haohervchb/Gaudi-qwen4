// =============================================================================
// test_batch_decode.cpp — Silicon Unit Parity & Throughput Certification for:
//   1. Dynamic Binary-Buddy 2M-Token HBM QSA KV Pool (16x64K .. 2x1M live grow)
//   2. 16-Slot Per-Slot DFlash2 SWA-2048 KV Isolation
//   3. Batched Multi-Slot Target Decode (B=2..16, T_slot in {1,4,8}, Dense+Sparse)
//   4. Batched Speculative Rollback/Commit (mixed full+partial acceptance)
//   5. Batched GPU Top-64 Stochastic Mode with Per-Lane Distinct Penalty Bitsets
//   6. Silicon B=4 / B=8 / B=16 Throughput Sweep (K=0 vs K=3 vs K=7)
// =============================================================================

#include "qwen4_model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwen4_direct;

inline double now_ms() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// 8 diverse real Qwen4 prompts (different topics, lengths, & entropy regimes)
const std::vector<std::vector<int32_t>> kPrompts8 = {
    // 0: Geography / factual (exact golden Prompt A)
    {760, 6511, 314, 9338, 369, 11751, 11, 321, 279, 6511, 314, 6124, 369, 25358, 13, 561},
    // 1: Code (Python function prompt B)
    {623, 12654, 11, 264, 29812, 709, 310, 12204, 279, 53277, 76938, 1324, 369, 5158, 430, 25, 271, 727, 15336, 1393},
    // 2: Math word problem (Prompt C)
    {14162, 25, 357, 3436, 682, 220, 17, 19, 39332, 321, 47866, 220, 22, 14273, 314,
     220, 16, 17, 39332, 1754, 13, 1368, 781, 4410, 220, 18, 20, 39332, 11, 1204,
     1599, 39332, 513, 2047, 30, 6558, 579, 11290, 2923, 539, 2923, 13, 198, 15666, 25},
    // 3: Repeated structured pattern (high DFlash2 hit rate)
    {760, 6511, 314, 9338, 369, 11751, 13, 198, 760, 6511, 314, 6124, 369, 25358, 13, 198,
     760, 6511, 314, 9564, 369, 19241, 13, 198, 760, 6511, 314},
    // 4: Code + math mix
    {623, 12654, 11, 14162, 25, 220, 17, 19, 11, 220, 18, 20, 13, 198, 727, 15336, 1393, 25, 198},
    // 5: Longer factual preamble (64 toks)
    {760, 6511, 314, 9338, 369, 11751, 11, 321, 279, 6511, 314, 6124, 369, 25358, 13, 198,
     760, 6511, 314, 9564, 369, 19241, 11, 321, 279, 6511, 314, 9338, 369, 11751, 13, 198,
     14162, 25, 357, 3436, 682, 220, 17, 19, 39332, 13, 198, 6558, 579, 11290, 2923, 539, 2923, 13, 198, 15666, 25},
    // 6: Short open prompt
    {6558, 579, 11290, 2923, 539, 2923, 13, 198, 760, 6511, 314},
    // 7: Variation of Prompt B
    {623, 12654, 11, 264, 29812, 709, 310, 12204, 279, 53277, 1324, 369, 5158, 430, 25, 198, 727, 15336},
};

const std::vector<int32_t> kPromptAGolden9 = {
    6511, 314, 9564, 369, 19241, 11, 321, 279, 6511
};

std::vector<int32_t> make_prompt_of_len(size_t base_idx, size_t target_len) {
    const auto& tail = kPrompts8[base_idx % kPrompts8.size()];
    if (target_len <= tail.size()) return tail;
    std::vector<int32_t> out;
    out.reserve(target_len);
    const auto& fill = kPrompts8[(base_idx + 2) % kPrompts8.size()];
    while (out.size() + tail.size() < target_len) {
        for (int32_t tok : fill) {
            if (out.size() + tail.size() >= target_len) break;
            out.push_back(tok);
        }
    }
    out.insert(out.end(), tail.begin(), tail.end());
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 2;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module-id") == 0 && i + 1 < argc) {
            module_id = std::atoi(argv[++i]);
        }
    }
    if (const char* ev = std::getenv("QWEN4_MODULE_ID"); ev && ev[0]) {
        module_id = std::atoi(ev);
    }

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("================================================================================\n");
    std::printf(" Qwen4 Batched Multi-Slot Decode + Dynamic Binary-Buddy 1M Pool Certification\n");
    std::printf(" Target Gaudi2 module_id = %d | max_slots = 16 | kv_cap = 1,048,576 (2M pool)\n", module_id);
    std::printf("================================================================================\n\n");

    Qwen4EngineConfig cfg{};
    cfg.module_id       = module_id;
    cfg.kv_cap          = 1048576u;
    cfg.kv_pool_tokens  = 2097152u;
    cfg.max_slots       = 16;
    cfg.weight_mode     = Qwen4WeightMode::DenseFp8Core(/*lm_head_fp8=*/true);
    cfg.enable_dflash2  = true;
    cfg.allocate_mtp_kv = false;
    cfg.ple_threads     = 16;
    cfg.verbose         = true;

    Qwen4ModelEngine engine;
    const double t_init0 = now_ms();
    engine.init(cfg);
    const double init_s = (now_ms() - t_init0) / 1000.0;
    std::printf("\n[INIT] Complete in %.2f s | total_hbm=%.2f GiB | dynamic_pool=%d | total_units=%u | free_units=%u\n\n",
                init_s, engine.total_hbm_gib(), int(engine.dynamic_kv_pool_active()),
                engine.kv_pool_total_units(), engine.kv_pool_free_units());

    bool all_pass = true;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("  [FAIL] %s\n", msg);
            all_pass = false;
        } else {
            std::printf("  [PASS] %s\n", msg);
        }
    };

    const uint32_t exp_total_units = engine.fp8_kv_active() ? 48u : 32u;
    const uint32_t exp_free_init   = exp_total_units - 16u;
    check(engine.dynamic_kv_pool_active(), "Dynamic Binary-Buddy QSA KV Pool auto-activated");
    check(engine.kv_pool_total_units() == exp_total_units,
          engine.fp8_kv_active() ? "Buddy pool total units == 48 (3,145,728 tokens, FP8 KV)"
                                 : "Buddy pool total units == 32 (2,097,152 tokens, BF16 KV)");
    check(engine.kv_pool_free_units() == exp_free_init,
          "Buddy pool leaves expected free units (contiguous 1M block ready!)");
    check(engine.dflash2() != nullptr && engine.dflash2()->max_slots() == 16u, "16-slot per-slot DFlash2 KV active");

    // =========================================================================
    // TEST 1: Dynamic Binary-Buddy Live Growth (64K -> 1M & 64K -> 128K -> 1M)
    // =========================================================================
    std::printf("\n--- [TEST 1] Dynamic Binary-Buddy Live HBM Growth (64K -> 1M & 64K -> 128K) ---\n");
    {
        // First capture unmigrated 9-token baseline on slot 1 at 64K so migration parity is exact under both BF16 & FP8 KV!
        engine.reset_slot(1);
        PrefillResult pf_ref{};
        engine.prefill(1, kPrompts8[0].data(), int(kPrompts8[0].size()), false, &pf_ref, false);
        std::vector<int32_t> ref9 = {pf_ref.next_token_argmax};
        for (int s = 1; s < 9; ++s) {
            StepResult sr{};
            const int32_t tok = ref9.back();
            engine.decode_verify_step(1, &tok, 1, true, false, &sr, false);
            ref9.push_back(sr.argmax_ids[0]);
        }

        engine.reset_slot(0);
        check(engine.slot(0).kv_cap == 65536u, "Slot 0 starts at 64K buddy unit");
        PrefillResult pf{};
        engine.prefill(0, kPrompts8[0].data(), int(kPrompts8[0].size()), true, &pf, false);
        check(pf.next_token_argmax == kPromptAGolden9[0], "Prefill Prompt A first token == 6511");

        // 1a. Grow directly 64K -> 1,048,576 (1M) mid-generation using a pristine 16-unit buddy block!
        const double tm0 = now_ms();
        const bool g1m = engine.ensure_slot_kv_cap(0, 1048576u);
        const double tm1 = now_ms();
        check(g1m && engine.slot(0).kv_cap == 1048576u && engine.kv_pool_free_units() == (exp_free_init - 15u),
              "Live 64K -> 1M growth succeeded mid-decode!");
        std::printf("    64K -> 1M live D2D growth time  = %.2f ms\n", tm1 - tm0);

        std::vector<int32_t> got9 = {pf.next_token_argmax};
        int32_t cur = pf.next_token_argmax;
        for (int s = 1; s < 9; ++s) {
            StepResult sr{};
            engine.decode_verify_step(0, &cur, 1, true, false, &sr, false);
            cur = sr.argmax_ids[0];
            got9.push_back(cur);
        }
        check(got9 == ref9, "9/9 Prompt A tokens bit-exact after live 64K -> 1M HBM migration!");

        // Release slot 0 -> restores 16 units, re-acquire 64K -> back to exp_free_init free units
        engine.release_slot_kv_block(0);
        check(!engine.has_slot_kv_block(0) && engine.kv_pool_free_units() == (exp_free_init + 1u),
              "release_slot_kv_block(0) returned 16 units cleanly");
        check(engine.ensure_slot_kv_cap(0, 65536u) && engine.slot(0).kv_cap == 65536u &&
              engine.kv_pool_free_units() == exp_free_init,
              "Re-acquired 64K unit cleanly");

        // 1b. Also verify 64K -> 128K live growth + release restores exact exp_free_init free units!
        engine.reset_slot(0);
        PrefillResult pf2{};
        engine.prefill(0, kPrompts8[0].data(), int(kPrompts8[0].size()), false, &pf2, false);
        const double tg0 = now_ms();
        const bool g128 = engine.ensure_slot_kv_cap(0, 131072u);
        const double tg1 = now_ms();
        check(g128 && engine.slot(0).kv_cap == 131072u && engine.kv_pool_free_units() == (exp_free_init - 1u),
              "Live 64K -> 128K growth succeeded cleanly");
        std::printf("    64K -> 128K live D2D growth time = %.2f ms\n", tg1 - tg0);
        engine.release_slot_kv_block(0);
        check(engine.ensure_slot_kv_cap(0, 65536u) && engine.kv_pool_free_units() == exp_free_init,
              "Coalesced 128K release back into buddy arena cleanly");
    }

    // =========================================================================
    // TEST 2: Bit-Exact Batched T_slot=1 Parity vs Single-Slot (Dense B=8 & Sparse Mixed B=8)
    // =========================================================================
    std::printf("\n--- [TEST 2] Bit-Exact Batched T_slot=1 Parity (Dense B=8 & Mixed Dense+Sparse B=8) ---\n");
    std::array<std::vector<int32_t>, 8> ref_dense_32{};
    {
        // Reference single-slot greedy decode for 32 tokens on all 8 prompts (reused in Test 3!)
        for (int bi = 0; bi < 8; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, kPrompts8[bi].data(), int(kPrompts8[bi].size()), false, &pf, false);
            int32_t cur = pf.next_token_argmax;
            ref_dense_32[bi].push_back(cur);
            for (int s = 1; s < 32; ++s) {
                StepResult sr{};
                engine.decode_verify_step(bi, &cur, 1, true, false, &sr, false);
                cur = sr.argmax_ids[0];
                ref_dense_32[bi].push_back(cur);
            }
        }

        // Now re-prefill slots 0..7 and run batched B=8 T_slot=1 for 31 steps
        std::array<int32_t, 8> cur_toks{};
        std::array<std::vector<int32_t>, 8> got_dense{};
        for (int bi = 0; bi < 8; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, kPrompts8[bi].data(), int(kPrompts8[bi].size()), false, &pf, false);
            cur_toks[bi] = pf.next_token_argmax;
            got_dense[bi].push_back(cur_toks[bi]);
        }
        int mismatches = 0;
        for (int s = 1; s < 32; ++s) {
            std::array<BatchDecodeSlotReq, 8> reqs{};
            for (int bi = 0; bi < 8; ++bi) {
                reqs[bi].slot_id = bi;
                reqs[bi].tokens  = &cur_toks[bi];
                reqs[bi].T       = 1;
                reqs[bi].commit_all = true;
            }
            std::vector<StepResult> outs;
            engine.decode_batch_step(reqs, outs);
            for (int bi = 0; bi < 8; ++bi) {
                cur_toks[bi] = outs[bi].argmax_ids[0];
                got_dense[bi].push_back(cur_toks[bi]);
                if (cur_toks[bi] != ref_dense_32[bi][s]) {
                    if (mismatches < 5) {
                        std::printf("    [DIFF] dense lane=%d step=%d got=%d ref=%d\n",
                                    bi, s, cur_toks[bi], ref_dense_32[bi][s]);
                    }
                    ++mismatches;
                }
            }
        }
        std::printf("    Dense B=8 T_slot=1 parity: %d/248 mismatches\n", mismatches);
        check(mismatches == 0, "Batched B=8 T_slot=1 Dense matches single-slot 248/248 bit-exact!");
    }

    // Mixed Dense + Sparse B=8 (slots 0..3 at pos=3072 -> sparse_w=4096, slots 4..7 at pos=300 -> dense split-K)
    {
        std::array<std::vector<int32_t>, 8> prompts_mix;
        std::array<std::vector<int32_t>, 8> ref_mix;
        for (int bi = 0; bi < 8; ++bi) {
            prompts_mix[bi] = (bi < 4) ? make_prompt_of_len(bi, 3072u) : make_prompt_of_len(bi, 300u);
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, prompts_mix[bi].data(), int(prompts_mix[bi].size()), false, &pf, false);
            int32_t cur = pf.next_token_argmax;
            ref_mix[bi].push_back(cur);
            for (int s = 1; s < 8; ++s) {
                StepResult sr{};
                engine.decode_verify_step(bi, &cur, 1, true, false, &sr, false);
                cur = sr.argmax_ids[0];
                ref_mix[bi].push_back(cur);
            }
        }

        std::array<int32_t, 8> cur_toks{};
        int mismatches = 0;
        for (int bi = 0; bi < 8; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, prompts_mix[bi].data(), int(prompts_mix[bi].size()), false, &pf, false);
            cur_toks[bi] = pf.next_token_argmax;
        }
        for (int s = 1; s < 8; ++s) {
            std::array<BatchDecodeSlotReq, 8> reqs{};
            for (int bi = 0; bi < 8; ++bi) {
                reqs[bi].slot_id = bi;
                reqs[bi].tokens  = &cur_toks[bi];
                reqs[bi].T       = 1;
                reqs[bi].commit_all = true;
            }
            std::vector<StepResult> outs;
            engine.decode_batch_step(reqs, outs);
            for (int bi = 0; bi < 8; ++bi) {
                cur_toks[bi] = outs[bi].argmax_ids[0];
                if (cur_toks[bi] != ref_mix[bi][s]) {
                    if (mismatches < 5) {
                        std::printf("    [DIFF] sparse-mix lane=%d step=%d got=%d ref=%d\n",
                                    bi, s, cur_toks[bi], ref_mix[bi][s]);
                    }
                    ++mismatches;
                }
            }
        }
        std::printf("    Mixed Dense+Sparse (pos=3072 + short) B=8 T_slot=1 parity: %d/56 mismatches\n", mismatches);
        check(mismatches == 0, "Batched B=8 Mixed Dense+Sparse (sparse_w=4096) matches single-slot 56/56 bit-exact!");
    }

    // =========================================================================
    // TEST 3: Batched Speculative Verify + commit_speculative_batch + 16-Slot DFlash2
    //         Tested for BOTH T_slot = 4 (K=3) AND T_slot = 8 (K=7) at B = 8!
    // =========================================================================
    std::printf("\n--- [TEST 3] Batched Speculative Verify + Per-Slot DFlash2 (B=8, T_slot=4 & T_slot=8) ---\n");
    for (int T_slot : {4, 8}) {
        const int K_draft = T_slot - 1;
        std::array<int32_t, 8> anchor{};
        std::array<std::array<int32_t, 7>, 8> drafts{};
        std::array<std::vector<int32_t>, 8> gen{};
        bool df_ctx_ok = true;

        for (int bi = 0; bi < 8; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, kPrompts8[bi].data(), int(kPrompts8[bi].size()), /*capture_dflash_taps=*/true, &pf, false);
            anchor[bi] = pf.next_token_argmax;
            gen[bi].push_back(anchor[bi]);
            if (engine.dflash2()->ctx_len(bi) != uint32_t(kPrompts8[bi].size())) {
                df_ctx_ok = false;
            }
            (void)engine.dflash2_update_and_draft_lane(bi, 0, 0, anchor[bi], drafts[bi].data(), engine.slot(bi).pos);
        }
        check(df_ctx_ok, T_slot == 4 ? "Per-slot DFlash2 ctx_len isolated across all 8 slots (T_slot=4)"
                                     : "Per-slot DFlash2 ctx_len isolated across all 8 slots (T_slot=8)");

        int full_commits = 0, partial_commits = 0, total_rounds = 0;
        while (true) {
            bool all_done = true;
            for (int bi = 0; bi < 8; ++bi) {
                if (gen[bi].size() < 32u) all_done = false;
            }
            if (all_done) break;

            std::array<std::array<int32_t, 8>, 8> ver_toks{};
            std::array<BatchDecodeSlotReq, 8> reqs{};
            std::array<uint32_t, 8> old_pos{};
            for (int bi = 0; bi < 8; ++bi) {
                old_pos[bi] = engine.slot(bi).pos;
                ver_toks[bi][0] = anchor[bi];
                for (int k = 0; k < K_draft; ++k) ver_toks[bi][k + 1] = drafts[bi][k];
                reqs[bi].slot_id = bi;
                reqs[bi].tokens  = ver_toks[bi].data();
                reqs[bi].T       = T_slot;
                reqs[bi].commit_all = false;
                reqs[bi].capture_dflash_taps = true;
            }
            std::vector<StepResult> outs;
            engine.decode_batch_step(reqs, outs);

            std::array<int, 8> sids{};
            std::array<int, 8> accepts{};
            std::array<int32_t, 8> bonus{};
            for (int bi = 0; bi < 8; ++bi) {
                sids[bi] = bi;
                int acc = 0;
                for (int k = 0; k < K_draft; ++k) {
                    if (outs[bi].argmax_ids[k] == drafts[bi][k]) ++acc;
                    else break;
                }
                accepts[bi] = acc + 1;
                bonus[bi]   = outs[bi].argmax_ids[acc];
                if (accepts[bi] == T_slot) ++full_commits;
                else ++partial_commits;

                for (int k = 0; k < acc; ++k) {
                    if (gen[bi].size() < 32u) gen[bi].push_back(drafts[bi][k]);
                }
                if (gen[bi].size() < 32u) gen[bi].push_back(bonus[bi]);
            }

            (void)engine.commit_speculative_batch(sids, accepts, T_slot);

            for (int bi = 0; bi < 8; ++bi) {
                anchor[bi] = bonus[bi];
                (void)engine.dflash2_update_and_draft_lane(bi, bi * T_slot, accepts[bi], anchor[bi],
                                                           drafts[bi].data(), old_pos[bi]);
            }
            ++total_rounds;
        }

        int mismatches = 0;
        for (int bi = 0; bi < 8; ++bi) {
            for (size_t t = 0; t < 32u; ++t) {
                if (gen[bi][t] != ref_dense_32[bi][t]) {
                    if (mismatches < 5) {
                        std::printf("    [DIFF] spec T_slot=%d lane=%d tok=%zu got=%d ref=%d\n",
                                    T_slot, bi, t, gen[bi][t], ref_dense_32[bi][t]);
                    }
                    ++mismatches;
                }
            }
        }
        std::printf("    Spec B=8 T_slot=%d (K=%d): rounds=%d full_commits=%d partial_commits=%d mismatches=%d/256\n",
                    T_slot, K_draft, total_rounds, full_commits, partial_commits, mismatches);
        check(mismatches == 0 && full_commits > 0 && partial_commits > 0,
              T_slot == 4 ? "Batched Spec B=8 T_slot=4 (K=3) matches non-spec 256/256 bit-exact (mixed full+partial)!"
                          : "Batched Spec B=8 T_slot=8 (K=7) matches non-spec 256/256 bit-exact (mixed full+partial)!");
    }

    // =========================================================================
    // TEST 4: Batched GPU Top-64 Stochastic Mode with Per-Lane Distinct Penalties
    // =========================================================================
    std::printf("\n--- [TEST 4] Batched GPU Top-64 Parity with Per-Lane Distinct Penalty Bitsets (B=4, T_slot=4) ---\n");
    {
        std::array<SamplingParams, 4> sps{};
        sps[0].temperature = 0.7f; sps[0].top_k = 20; sps[0].presence_penalty = 0.0f; sps[0].repetition_penalty = 1.0f;
        sps[1].temperature = 0.8f; sps[1].top_k = 32; sps[1].presence_penalty = 1.5f; sps[1].repetition_penalty = 1.0f;
        sps[2].temperature = 0.6f; sps[2].top_k = 40; sps[2].presence_penalty = 0.0f; sps[2].repetition_penalty = 1.35f;
        sps[3].temperature = 0.9f; sps[3].top_k = 50; sps[3].presence_penalty = 0.9f; sps[3].repetition_penalty = 1.2f;

        std::array<std::vector<int32_t>, 4> pen_toks = {{
            {},
            {6511, 314, 9564, 369, 19241},
            {220, 17, 19, 39332, 321, 13},
            {760, 6511, 314, 9338, 11751, 25358},
        }};
        std::array<std::array<int32_t, 4>, 4> in_toks = {{
            {6511, 314, 9564, 369},
            {727, 15336, 1393, 25},
            {220, 17, 19, 13},
            {9564, 369, 19241, 11},
        }};

        // Reference single-slot decode_verify_step_topk64
        std::array<StepResult, 4> ref_tk{};
        for (int bi = 0; bi < 4; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, kPrompts8[bi].data(), int(kPrompts8[bi].size()), false, &pf, false);
            engine.topk64_reset_presence(bi);
            if (!pen_toks[bi].empty()) engine.topk64_add_presence(bi, pen_toks[bi]);
            engine.decode_verify_step_topk64(bi, in_toks[bi].data(), 4, /*commit_all=*/false, false, sps[bi], &ref_tk[bi]);
            (void)engine.commit_speculative(bi, 1, 4);
        }

        // Batched decode_batch_step with use_topk64=true
        std::array<BatchDecodeSlotReq, 4> reqs{};
        for (int bi = 0; bi < 4; ++bi) {
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, kPrompts8[bi].data(), int(kPrompts8[bi].size()), false, &pf, false);
            engine.topk64_reset_presence(bi);
            if (!pen_toks[bi].empty()) engine.topk64_add_presence(bi, pen_toks[bi]);
            reqs[bi].slot_id    = bi;
            reqs[bi].tokens     = in_toks[bi].data();
            reqs[bi].T          = 4;
            reqs[bi].commit_all = false;
            reqs[bi].use_topk64 = true;
            reqs[bi].sp         = sps[bi];
        }
        std::vector<StepResult> got_tk;
        engine.decode_batch_step(reqs, got_tk);
        const std::array<int, 4> sids = {0, 1, 2, 3};
        const std::array<int, 4> accs = {1, 2, 3, 4};
        (void)engine.commit_speculative_batch(sids, accs, 4);

        int id_diffs = 0;
        float max_vdiff = 0.0f;
        for (int bi = 0; bi < 4; ++bi) {
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 64; ++k) {
                    if (got_tk[bi].topk64.ids[r][k] != ref_tk[bi].topk64.ids[r][k]) ++id_diffs;
                    const float vd = std::fabs(got_tk[bi].topk64.vals[r][k] - ref_tk[bi].topk64.vals[r][k]);
                    if (vd > max_vdiff) max_vdiff = vd;
                }
            }
        }
        std::printf("    Batched GPU Top-64 (4 lanes x 4 rows x 64): id_diffs=%d/1024 max_val_diff=%.6f\n",
                    id_diffs, max_vdiff);
        check(id_diffs == 0 && max_vdiff < 1e-4f, "Batched GPU Top-64 per-lane distinct penalties bit-exact!");
    }

    // =========================================================================
    // TEST 4b: Bit-Exact Batched DFlash2 (`batch_update_and_draft`, B=8) vs Serial!
    // =========================================================================
    std::printf("\n--- [TEST 4b] Bit-Exact Batched DFlash2 (B=8) vs Serial Per-Lane DFlash2 ---\n");
    check(engine.dflash2()->batch_ready(), "Batched DFlash2 (R=16/32/64) auto-enabled");
    const std::array<std::pair<const char*, uint32_t>, 3> df_cases = {{
        {"Direct (pos<=24)",      20u},
        {"MME-SWA W=512 (pos=300)", 300u},
        {"MME-SWA W=2048 (pos=2100)", 2100u},
    }};
    for (const auto& [label, plen] : df_cases) {
        std::array<std::vector<int32_t>, 8> pr;
        std::array<int32_t, 8> anc{};
        std::array<std::array<int32_t, 4>, 8> vtb{};
        std::array<BatchDecodeSlotReq, 8> dreqs{};
        std::array<uint32_t, 8> opb{};
        std::array<int, 8> sids{}, accs{};
        for (int bi = 0; bi < 8; ++bi) {
            if (plen <= 24u) {
                const auto& base_p = kPrompts8[bi];
                pr[bi].assign(base_p.begin(), base_p.begin() + std::min<size_t>(base_p.size(), 16u + size_t(bi % 5)));
            } else {
                pr[bi] = make_prompt_of_len(bi, plen);
            }
            engine.reset_slot(bi);
            PrefillResult pf{};
            engine.prefill(bi, pr[bi].data(), int(pr[bi].size()), true, &pf, false);
            anc[bi] = pf.next_token_argmax;
            opb[bi] = engine.slot(bi).pos;
            vtb[bi] = {anc[bi], 314, 9564, 369};
            dreqs[bi].slot_id = bi; dreqs[bi].tokens = vtb[bi].data();
            dreqs[bi].T = 4; dreqs[bi].commit_all = false; dreqs[bi].capture_dflash_taps = true;
            sids[bi] = bi;
            accs[bi] = (bi % 4) + 1;  // varied acceptance 1..4 across lanes!
        }
        std::vector<StepResult> douts;
        engine.decode_batch_step(dreqs, douts);
        (void)engine.commit_speculative_batch(sids, accs, 4);

        // 1. Batched DFlash2 (context update + 5L + lm_head + topk16 in ONE hardware chain!)
        std::array<BatchDFlash2LaneReq, 8> bdf{};
        for (int bi = 0; bi < 8; ++bi) {
            bdf[bi].slot_id       = bi;
            bdf[bi].lane_row_off  = bi * 4;
            bdf[bi].n_accepted    = accs[bi];
            bdf[bi].anchor_token  = douts[bi].argmax_ids[accs[bi] - 1];
            bdf[bi].ctx_start_pos = opb[bi];
        }
        std::vector<DFlash2BatchLaneOut> bdf_outs;
        const double df_us = engine.dflash2_update_and_draft_batch(bdf, bdf_outs);

        // 2. Serial per-lane DFlash2 on IDENTICAL target taps (top-of-SRAM tap_u untouched!) & anchor tokens
        std::array<std::array<int32_t, 7>, 8> ref_d{};
        for (int bi = 0; bi < 8; ++bi) {
            engine.dflash2()->rollback_kv(uint32_t(bi), opb[bi]);
            (void)engine.dflash2_update_and_draft_lane(bi, bi * 4, accs[bi], bdf[bi].anchor_token,
                                                       ref_d[bi].data(), opb[bi]);
        }

        int diffs = 0;
        for (int bi = 0; bi < 8; ++bi) {
            for (int k = 0; k < 7; ++k) {
                if (bdf_outs[bi].draft_ids[k] != ref_d[bi][k]) {
                    if (diffs < 6) {
                        std::printf("    [DIFF] %s lane=%d k=%d got=%d ref=%d\n",
                                    label, bi, k, bdf_outs[bi].draft_ids[k], ref_d[bi][k]);
                    }
                    ++diffs;
                }
            }
        }
        std::printf("    Batched DFlash2 %-26s (B=8, acc=1..4): diffs=%d/56 (first-call=%.2f ms)\n",
                    label, diffs, df_us * 1e-3);
        check(diffs == 0, label);
    }

    // =========================================================================
    // TEST 5: Silicon Throughput Sweep (B=4, B=8, B=16 x K=0, K=1, K=3, K=7 w/ Batched DFlash2!)
    // =========================================================================
    std::printf("\n--- [TEST 5] Silicon Throughput Sweep (128 tokens/slot steady-state, Batched DFlash2) ---\n");
    std::printf("%-18s | %8s | %8s | %8s | %8s | %7s | %11s | %10s\n",
                "Config", "Step ms", "Cmt ms", "DF ms", "Rnd ms", "Mean AL", "Agg tok/s", "Per-Str t/s");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    struct BenchCfg { int B; int T_slot; const char* label; };
    const std::vector<BenchCfg> cfgs = {
        {4,  1, "B=4  NonSpec(K=0)"},
        {4,  4, "B=4  DFlash2(K=3)"},
        {4,  8, "B=4  DFlash2(K=7)"},
        {8,  1, "B=8  NonSpec(K=0)"},
        {8,  2, "B=8  DFlash2(K=1)"},
        {8,  4, "B=8  DFlash2(K=3)"},
        {8,  8, "B=8  DFlash2(K=7)"},
        {16, 1, "B=16 NonSpec(K=0)"},
        {16, 2, "B=16 DFlash2(K=1)"},
        {16, 4, "B=16 DFlash2(K=3)"},
    };

    for (const auto& bc : cfgs) {
        const int B = bc.B;
        const int T_slot = bc.T_slot;
        const int K_draft = T_slot - 1;
        const bool is_spec = (T_slot > 1);

        std::vector<int32_t> anchor(B);
        std::vector<std::array<int32_t, 7>> drafts(B);
        for (int bi = 0; bi < B; ++bi) {
            engine.reset_slot(bi);
            const auto& pr = kPrompts8[bi % kPrompts8.size()];
            PrefillResult pf{};
            engine.prefill(bi, pr.data(), int(pr.size()), is_spec, &pf, false);
            anchor[bi] = pf.next_token_argmax;
            if (is_spec) {
                (void)engine.dflash2_update_and_draft_lane(bi, 0, 0, anchor[bi], drafts[bi].data(), engine.slot(bi).pos);
            }
        }

        // 2 warmup rounds to compile/cache plans
        auto run_round = [&](double& t_step, double& t_cmt, double& t_df, int& tot_emitted) {
            std::vector<std::array<int32_t, 8>> ver_toks(B);
            std::vector<BatchDecodeSlotReq> reqs(B);
            std::vector<uint32_t> old_pos(B);
            for (int bi = 0; bi < B; ++bi) {
                old_pos[bi] = engine.slot(bi).pos;
                ver_toks[bi][0] = anchor[bi];
                for (int k = 0; k < K_draft; ++k) ver_toks[bi][k + 1] = drafts[bi][k];
                reqs[bi].slot_id = bi;
                reqs[bi].tokens  = ver_toks[bi].data();
                reqs[bi].T       = T_slot;
                reqs[bi].commit_all = !is_spec;
                reqs[bi].capture_dflash_taps = is_spec;
            }
            const double t0 = now_ms();
            std::vector<StepResult> outs;
            engine.decode_batch_step(reqs, outs);
            const double t1 = now_ms();
            t_step += (t1 - t0);

            if (!is_spec) {
                for (int bi = 0; bi < B; ++bi) anchor[bi] = outs[bi].argmax_ids[0];
                tot_emitted += B;
            } else {
                std::vector<int> sids(B), accs(B);
                std::vector<int32_t> bonus(B);
                for (int bi = 0; bi < B; ++bi) {
                    sids[bi] = bi;
                    int acc = 0;
                    for (int k = 0; k < K_draft; ++k) {
                        if (outs[bi].argmax_ids[k] == drafts[bi][k]) ++acc;
                        else break;
                    }
                    accs[bi]  = acc + 1;
                    bonus[bi] = outs[bi].argmax_ids[acc];
                    tot_emitted += accs[bi];
                }
                const double tc0 = now_ms();
                (void)engine.commit_speculative_batch(sids, accs, T_slot);
                const double tc1 = now_ms();
                t_cmt += (tc1 - tc0);

                const double td0 = now_ms();
                std::vector<BatchDFlash2LaneReq> bdf(B);
                for (int bi = 0; bi < B; ++bi) {
                    anchor[bi] = bonus[bi];
                    bdf[bi].slot_id       = bi;
                    bdf[bi].lane_row_off  = bi * T_slot;
                    bdf[bi].n_accepted    = accs[bi];
                    bdf[bi].anchor_token  = anchor[bi];
                    bdf[bi].ctx_start_pos = old_pos[bi];
                }
                std::vector<DFlash2BatchLaneOut> bdf_outs;
                (void)engine.dflash2_update_and_draft_batch(bdf, bdf_outs);
                for (int bi = 0; bi < B; ++bi) drafts[bi] = bdf_outs[bi].draft_ids;
                const double td1 = now_ms();
                t_df += (td1 - td0);
            }
        };

        double w_s = 0, w_c = 0, w_d = 0; int w_e = 0;
        for (int w = 0; w < 2; ++w) run_round(w_s, w_c, w_d, w_e);

        const int target_toks = B * 128;
        double sum_step = 0.0, sum_cmt = 0.0, sum_df = 0.0;
        int tot_emitted = 0, rounds = 0;
        const double tb0 = now_ms();
        while (tot_emitted < target_toks) {
            run_round(sum_step, sum_cmt, sum_df, tot_emitted);
            ++rounds;
        }
        const double wall_ms = now_ms() - tb0;
        const double mean_al = double(tot_emitted) / double(rounds * B);
        const double agg_tps = 1000.0 * double(tot_emitted) / wall_ms;
        const double per_tps = agg_tps / double(B);
        std::printf("%-18s | %8.2f | %8.2f | %8.2f | %8.2f | %7.2f | %11.1f | %10.1f\n",
                    bc.label, sum_step / rounds, sum_cmt / rounds, sum_df / rounds,
                    wall_ms / rounds, mean_al, agg_tps, per_tps);
    }

    std::printf("\n================================================================================\n");
    std::printf(" OVERALL BATCHED DECODE & BUDDY POOL CERTIFICATION: %s\n", all_pass ? "ALL PASS" : "FAILED");
    std::printf("================================================================================\n");
    return all_pass ? 0 : 1;
}
