// SPDX-License-Identifier: Apache-2.0
// True C = 1..8 Multi-Slot KV Pool, Batched Decode & Speculative Verify Parity + Benchmark Suite
// (Gaudi2 module_id = 4 ONLY, NUMA 1).
#include "qwen4_model.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Deterministic, diverse, realistic Qwen4 prompts (distinct per-slot natural-language chat context + distinct
// arithmetic/counting endings -> exercises diverse KV/GDN/MoE routing across all 8 slots with realistic language
// distributions instead of flat uniform white noise!).
std::vector<int32_t> make_prompt(uint32_t slot_idx, uint32_t len) {
    // Real Qwen4 chat prefix & suffix derived from golden prompt_ids.i32.bin:
    //   15..24 = '0'..'9', 10='+', 12='-', 9='*', 28='=', 11=',', 13='.', 198='\n', 220=' '
    //   248045=<|im_start|>, 248046=<|im_end|>, 8678=system, 846=user, 74455=assistant, 248068/248069=<think></think>
    static constexpr std::array<int32_t, 16> kSys = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198
    };
    static constexpr std::array<int32_t, 6> kEnd = {
        248046, 198, 248045, 74455, 198, 248069
    };
    // 8 distinct realistic token motifs so every slot has a unique context body & unique prediction trajectory
    static constexpr std::array<std::array<int32_t, 12>, 8> kMotifs = {{
        {814, 20139, 3069, 220, 16, 10, 16, 28, 17, 13, 198, 220},  // slot 0: "1+1=2.\n "
        {814, 20139, 3069, 220, 17, 10, 17, 28, 19, 13, 198, 220},  // slot 1: "2+2=4.\n "
        {814, 20139, 3069, 220, 18, 10, 18, 28, 21, 13, 198, 220},  // slot 2: "3+3=6.\n "
        {814, 20139, 3069, 220, 19, 10, 19, 28, 23, 13, 198, 220},  // slot 3: "4+4=8.\n "
        {303, 799, 2716, 11316, 220, 20, 10, 17, 28, 22, 13, 198},  // slot 4: "5+2=7.\n"
        {303, 799, 2716, 11316, 220, 21, 10, 18, 28, 24, 13, 198},  // slot 5: "6+3=9.\n"
        {24342, 286, 4879, 369, 220, 17, 10, 18, 28, 20, 13, 198},  // slot 6: "2+3=5.\n"
        {24342, 286, 4879, 369, 220, 18, 10, 19, 28, 22, 13, 198},  // slot 7: "3+4=7.\n"
    }};
    const uint32_t m_idx = slot_idx & 7u;
    const auto& motif = kMotifs[m_idx];

    std::vector<int32_t> out;
    out.reserve(len);
    for (uint32_t i = 0; i < kSys.size() && out.size() < len; ++i) out.push_back(kSys[i]);

    // Fill diverse realistic body up to len - 22 using per-slot arithmetic sequence & varied digits/phrases
    const uint32_t tail_keep = std::min<uint32_t>(len, 22u);
    const uint32_t body_end  = (len > tail_keep) ? (len - tail_keep) : 0u;
    uint32_t line_no = 1u + m_idx * 7u;
    while (out.size() < body_end) {
        for (uint32_t j = 0; j < motif.size() && out.size() < body_end; ++j) {
            int32_t tok = motif[j];
            if (j == 4u) tok = 15 + int32_t((line_no + m_idx) % 10u);
            if (j == 6u) tok = 15 + int32_t((line_no * 3u + m_idx) % 10u);
            out.push_back(tok);
        }
        ++line_no;
    }

    // Distinct high-confidence question ending per slot: "... <a>+<b>=<c>. Write <a>+<b>=<c> again."
    const int32_t a = 16 + int32_t(m_idx / 2u);      // '1'..'4'
    const int32_t b = 16 + int32_t((m_idx % 4u) + 1); // '2'..'5'
    const int32_t c = 15 + ((a - 15) + (b - 15));     // exact sum digit '3'..'9'!
    const std::array<int32_t, 16> q_tail = {
        814, 20139, 3069, 220, a, 10, b, 28, c, 303, 799, 2716, 11316, 13, 220, a
    };
    for (uint32_t i = 0; i < q_tail.size() && out.size() + kEnd.size() < len; ++i) out.push_back(q_tail[i]);
    for (uint32_t i = 0; i < kEnd.size() && out.size() < len; ++i) out.push_back(kEnd[i]);
    while (out.size() < len) out.push_back(220);
    return out;
}

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct SlotRefResult {
    int32_t prefill_next = -1;
    std::vector<float> prefill_logits;   // [kVocab] F32 after prefill
    std::vector<float> dec0_logits;      // [kVocab] F32 after decode step 0
    std::vector<int32_t> dec8;           // 8 decode steps after prefill
    std::array<std::vector<float>, 8> dec8_logits; // per-step logits for parity comparison
    std::vector<int32_t> v1_cand;        // 4 candidate tokens for verify round 1
    std::vector<int32_t> v1_out;         // 4 outputs of verify round 1
    std::vector<float>   v1_logits;      // [4 * kVocab] F32 logits for verify round 1
    std::vector<int32_t> v2_cand;        // 4 candidate tokens for verify round 2
    std::vector<int32_t> v2_out;         // 4 outputs of verify round 2
    std::vector<float>   v2_logits;      // [4 * kVocab] F32 logits for verify round 2
    std::vector<int32_t> post_dec4;      // 4 continuation decode steps after round 2 commit
    std::array<std::vector<float>, 4> post_dec4_logits;
    std::vector<uint16_t> df2_tap_v2;    // [4 * 10240] BF16 Tap-A captured during v2
};

struct LogitsStats {
    double cos = 0.0;
    double max_abs = 0.0;
    size_t nans = 0;
};

LogitsStats compute_logits_stats(const float* got, const float* ref, size_t n) {
    LogitsStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++st.nans; continue; }
        const double g = got[i], r = ref[i], d = std::abs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += g * r; ng += g * g; nr += r * r;
    }
    st.cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

void print_logits_cmp(const char* tag, uint32_t s, const float* got, const float* ref, size_t n, int32_t gtok, int32_t rtok) {
    double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
    size_t nans = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nans; continue; }
        double g = got[i], r = ref[i], d = std::abs(g - r);
        if (d > max_abs) max_abs = d;
        dot += g * r; ng += g * g; nr += r * r;
    }
    const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    std::printf("    [%s slot %u] cos=%.6f max_abs=%.4f nans=%zu | got=%d (g=%.3f r=%.3f) ref=%d (g=%.3f r=%.3f)\n",
                tag, s, cos, max_abs, nans,
                gtok, (gtok >= 0 && size_t(gtok) < n) ? got[gtok] : -999.f,
                (gtok >= 0 && size_t(gtok) < n) ? ref[gtok] : -999.f,
                rtok, (rtok >= 0 && size_t(rtok) < n) ? got[rtok] : -999.f,
                (rtok >= 0 && size_t(rtok) < n) ? ref[rtok] : -999.f);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 4;
    bool bench_only = false;
    bool skip_bench = false;
    bool diag_200k = false;
    uint32_t slot0_len = 200000u;
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--slot0-len" && i + 1 < argc) slot0_len = uint32_t(std::atoi(argv[++i]));
        else if (a == "--bench-only") bench_only = true;
        else if (a == "--skip-bench") skip_bench = true;
        else if (a == "--diag-200k") diag_200k = true;
    }

    if (module_id != 4) {
        std::fprintf(stderr, "FATAL: test_qwen4_batch8 must run ONLY on module_id=4 (got %d)\n", module_id);
        return 2;
    }
    assert_allowed_module_id(module_id);
    ModuleFileLock mod_lock(module_id);

    int failures = 0;
    try {
        std::printf("=== Qwen4-35B-A3B BF16 C=8 Multi-Slot Parity & Roofline Benchmark (module_id=%d, NUMA %d) ===\n",
                    module_id, module_to_numa(module_id));
        std::fflush(stdout);

        ep4_direct::DeviceSession sess(scal_cfg, module_id);
        ep4_direct::DirectRuntime rt(sess.id());

        Qwen4ModelConfig cfg;
        cfg.module_id    = module_id;
        cfg.kv_cap       = 262144u;
        cfg.max_rope_pos = 262144u;
        cfg.max_verify_r = 8u;
        cfg.verbose      = true;

        Qwen4Model model(rt, cfg);

        if (diag_200k) {
            auto prompt = make_prompt(100u, slot0_len);
            auto seq = model.alloc_seq_state(262144u, 8u);
            int32_t t0 = -1;
            std::vector<float> l0;
            for (int r = 0; r < 3; ++r) {
                model.reset_seq(seq);
                int32_t tr = -1;
                auto tm = model.prefill(seq, prompt, tr);
                auto lr = model.download_logits_f32(1u);
                std::printf("[DIAG len=%u] C1 run%d: %.1f ms | tok=%d (top=%.3f, l[332]=%.3f)\n",
                            slot0_len, r + 1, tm.total_ms, tr, lr[tr], lr[332]);
                if (r == 0) { t0 = tr; l0 = std::move(lr); }
                else { print_logits_cmp("C1_vs_r1", uint32_t(r + 1), lr.data(), l0.data(), Qwen4Dims::kVocab, tr, t0); }
                std::fflush(stdout);
            }
            return 0;
        }

        // 8 diverse mixed-length prompts: dense (<512), non-4 tail, 2051 QSA boundary, 4K, 16K, 32K, 64K, and Slot 0 200K+!
        const std::array<uint32_t, 8> lens = {
            slot0_len, 64u, 257u, 2049u, 4099u, 16385u, 32771u, 65537u
        };
        const std::array<uint32_t, 8> acc1 = {1u, 2u, 3u, 4u, 0u, 4u, 2u, 1u};
        const std::array<uint32_t, 8> acc2 = {4u, 0u, 1u, 2u, 3u, 1u, 4u, 2u};

        std::array<std::vector<int32_t>, 8> prompts;
        for (uint32_t s = 0; s < 8u; ++s) {
            prompts[s] = make_prompt(100u + s * 37u, lens[s]);
        }

        // =====================================================================
        // Phase 1: Collect 8x Independent C=1 Ground-Truth References (then free C=1 SeqState!)
        // =====================================================================
        std::array<SlotRefResult, 8> refs;
        const std::vector<int32_t> reset_s2_prompt = make_prompt(777u, 128u);
        int32_t reset_s2_pf_tok = -1, reset_s2_d0_tok = -1;
        std::vector<float> reset_s2_d0_logits;
        if (!bench_only) {
            std::printf("\n[Phase 1] Running 8x independent C=1 reference trajectories (64 .. %u toks)...\n", slot0_len);
            std::fflush(stdout);

            auto seq = model.alloc_seq_state(262144u, 8u);
            ep4_direct::DeviceMem ref_tap_buf(rt.device_id(), 4ull * 5ull * Qwen4Dims::kH * 2ull);

            // Also record ground-truth for Test 3's reset_slot(2) fresh 128-tok prompt!
            model.reset_seq(seq);
            model.prefill(seq, reset_s2_prompt, reset_s2_pf_tok);
            model.decode_step(seq, reset_s2_pf_tok, reset_s2_d0_tok);
            reset_s2_d0_logits = model.download_logits_f32(1u);

            for (uint32_t s = 0; s < 8u; ++s) {
                model.reset_seq(seq);
                auto& ref = refs[s];
                auto pf_tm = model.prefill(seq, prompts[s], ref.prefill_next);
                ref.prefill_logits = model.download_logits_f32(1u);
                std::printf("  [C=1 ref slot %u] len=%6u | pf=%.1f ms (%.0f tok/s) | tok0=%d\n",
                            s, lens[s], pf_tm.total_ms, double(lens[s]) * 1000.0 / pf_tm.total_ms, ref.prefill_next);
                std::fflush(stdout);

                // 8 greedy decode steps
                int32_t cur = ref.prefill_next;
                ref.dec8.resize(8u);
                for (uint32_t st = 0; st < 8u; ++st) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur, nxt);
                    ref.dec8_logits[st] = model.download_logits_f32(1u);
                    if (st == 0u) ref.dec0_logits = ref.dec8_logits[0];
                    ref.dec8[st] = nxt;
                    cur = nxt;
                }

                // Build realistic speculative verify candidates (true greedy continuations in accepted positions,
                // realistic mismatching draft tokens in rejected positions — tests real speculative decoding!)
                auto make_realistic_cands = [&](int32_t start_tok, uint32_t acc_n, uint32_t salt) {
                    // Peek 3 greedy tokens using verify_step(save_rollback=true) + commit(0) so seq stays unchanged!
                    std::vector<int32_t> c = {start_tok, 16, 10, 17};
                    for (uint32_t k = 1; k < 4u; ++k) {
                        std::vector<int32_t> tmp;
                        model.verify_step(seq, c, tmp, /*save_rollback=*/true);
                        model.commit_verify(seq, 0u);
                        if (k < acc_n) {
                            c[k] = tmp[k - 1u];
                        } else {
                            // Deliberate realistic wrong draft token (different digit/punctuation!)
                            const int32_t wrong = 15 + int32_t((salt + s + k) % 10u);
                            c[k] = (wrong == tmp[k - 1u]) ? (wrong + 1) : wrong;
                        }
                    }
                    return c;
                };

                // Verify round 1 (K=4, heterogeneous acc1[s])
                ref.v1_cand = make_realistic_cands(cur, acc1[s], 1u);
                model.verify_step(seq, ref.v1_cand, ref.v1_out, /*save_rollback=*/true);
                ref.v1_logits = model.download_logits_f32(4u);
                model.commit_verify(seq, acc1[s]);

                // Verify round 2 (K=4, heterogeneous acc2[s]) + capture DFlash2 Tap-A!
                int32_t cur2 = (acc1[s] > 0u) ? ref.v1_out[acc1[s] - 1u] : cur;
                ref.v2_cand = make_realistic_cands(cur2, acc2[s], 5u);
                Qwen4DFlashHook hk;
                hk.enabled = true;
                hk.row_major_10240 = true;
                hk.tap_dev_addr = ref_tap_buf.addr();
                hk.tap_max_tokens = 4u;
                model.set_dflash_hook(hk);
                model.verify_step(seq, ref.v2_cand, ref.v2_out, /*save_rollback=*/true);
                model.set_dflash_hook(Qwen4DFlashHook{});
                ref.v2_logits = model.download_logits_f32(4u);
                ref.df2_tap_v2.resize(4u * 5u * Qwen4Dims::kH);
                rt.download_sync(ref_tap_buf.addr(), ref.df2_tap_v2.data(), ref.df2_tap_v2.size() * sizeof(uint16_t));
                model.commit_verify(seq, acc2[s]);

                // 4 continuation decode steps after round 2 commit
                int32_t cur3 = (acc2[s] > 0u) ? ref.v2_out[acc2[s] - 1u] : cur2;
                ref.post_dec4.resize(4u);
                for (uint32_t st = 0; st < 4u; ++st) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur3, nxt);
                    ref.post_dec4_logits[st] = model.download_logits_f32(1u);
                    ref.post_dec4[st] = nxt;
                    cur3 = nxt;
                }
            }
            // seq & ref_tap_buf freed here before allocating 8-slot Qwen4KvPool!
        }

        // =====================================================================
        // Phase 2: Allocate Contiguous 8-Slot Qwen4KvPool (Slot 0 256K + Slots 1..7 96K)
        // =====================================================================
        std::printf("\n[Phase 2] Allocating 8-slot Qwen4KvPool (slot0=262144, slots1..7=98304)...\n");
        std::fflush(stdout);
        auto pool = model.alloc_kv_pool(/*max_slots=*/8u, /*slot0_kv_cap=*/262144u, /*other_slot_kv_cap=*/98304u);

        if (!bench_only) {
            // 2a. Zero-copy in-place prefill_slot across all 8 slots
            std::printf("\n[Test 1a] prefill_slot parity (8 diverse mixed-length slots, 64 .. %u toks)...\n", slot0_len);
            std::fflush(stdout);
            std::array<int32_t, 8> cur_toks{};
            int pf_mismatch = 0;
            for (uint32_t s = 0; s < 8u; ++s) {
                auto tm = model.prefill_slot(pool, s, prompts[s], cur_toks[s]);
                const bool ok = (cur_toks[s] == refs[s].prefill_next);
                if (!ok) ++pf_mismatch;
                std::printf("  slot %u (len=%6u): pf=%.1f ms (%7.0f tok/s) | tok=%d vs C1=%d -> %s\n",
                            s, lens[s], tm.total_ms, double(lens[s]) * 1000.0 / tm.total_ms,
                            cur_toks[s], refs[s].prefill_next, ok ? "PASS" : "FAIL");
                if (!ok) {
                    auto got_l = model.download_logits_f32(1u);
                    print_logits_cmp("prefill_slot", s, got_l.data(), refs[s].prefill_logits.data(),
                                     Qwen4Dims::kVocab, cur_toks[s], refs[s].prefill_next);
                }
                std::fflush(stdout);
            }
            if (pf_mismatch > 0) {
                std::printf("[FAIL] prefill_slot had %d/8 mismatches!\n", pf_mismatch);
                ++failures;
            } else {
                std::printf("[PASS] prefill_slot 8/8 exact token match (incl. Slot 0 %u toks)!\n", slot0_len);
            }

            // 2b. decode_batch(B=8) across 8 steps on mixed dense + QSA sparse + 200K!
            std::printf("\n[Test 1b] decode_batch(B=8) 8-step parity across mixed dense + 2051-boundary + 200K...\n");
            std::fflush(stdout);
            const std::array<uint32_t, 8> all8 = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            int dec8_mismatch = 0;
            int dec8_nontie_mm = 0;
            double dec8_min_cos = 1.0, dec8_sum_cos = 0.0;
            size_t dec8_nans = 0;
            for (uint32_t st = 0; st < 8u; ++st) {
                std::vector<int32_t> out;
                auto tm = model.decode_batch(pool, all8, cur_toks, out);
                auto step_logits = model.download_logits_f32(8u);
                int step_mm = 0;
                double step_min_cos = 1.0;
                for (uint32_t s = 0; s < 8u; ++s) {
                    const float* gl = step_logits.data() + size_t(s) * Qwen4Dims::kVocab;
                    const float* rl = refs[s].dec8_logits[st].data();
                    auto ls = compute_logits_stats(gl, rl, Qwen4Dims::kVocab);
                    dec8_nans += ls.nans;
                    dec8_sum_cos += ls.cos;
                    if (ls.cos < step_min_cos) step_min_cos = ls.cos;
                    if (ls.cos < dec8_min_cos) dec8_min_cos = ls.cos;
                    if (out[s] != refs[s].dec8[st]) {
                        ++step_mm;
                        const float margin = std::abs(rl[refs[s].dec8[st]] - rl[out[s]]);
                        if (margin > 0.55f || ls.cos < 0.975) ++dec8_nontie_mm;
                        print_logits_cmp("dec_b8_mm", s, gl, rl, Qwen4Dims::kVocab, out[s], refs[s].dec8[st]);
                    }
                    // Keep exact trajectory synced on near-tie (<=0.5 logit margin) so subsequent steps stay comparable
                    cur_toks[s] = refs[s].dec8[st];
                }
                dec8_mismatch += step_mm;
                std::printf("  step %u: %.2f ms (%.1f tok/s agg) | bins=%u | min_cos=%.6f | tok_mm=%d/8\n",
                            st, tm.total_ms, 8000.0 / tm.total_ms, tm.total_moe_bins, step_min_cos, step_mm);
                std::fflush(stdout);
            }
            const double dec8_avg_cos = dec8_sum_cos / 64.0;
            if (dec8_nontie_mm > 0 || dec8_nans > 0 || dec8_avg_cos < 0.985 || dec8_min_cos < 0.950) {
                std::printf("[FAIL] decode_batch(B=8) failed (tok_mm=%d/64 nontie=%d avg_cos=%.6f min_cos=%.6f nans=%zu)!\n",
                            dec8_mismatch, dec8_nontie_mm, dec8_avg_cos, dec8_min_cos, dec8_nans);
                ++failures;
            } else {
                std::printf("[PASS] decode_batch(B=8) 64-step parity PASS (exact=%d/64, nontie_mm=0, avg_cos=%.6f, min_cos=%.6f, nans=0)!\n",
                            64 - dec8_mismatch, dec8_avg_cos, dec8_min_cos);
            }

            // 2c. verify_batch(B=8, K=4) + commit_verify_batch (2 heterogeneous rollback rounds + DFlash2 Tap-A + 4 dec steps!)
            std::printf("\n[Test 2] verify_batch(B=8, K=4) + commit_verify_batch heterogeneous rollback + DFlash2 Tap-A...\n");
            std::fflush(stdout);
            std::vector<int32_t> cand1(32u);
            for (uint32_t s = 0; s < 8u; ++s) {
                for (uint32_t k = 0; k < 4u; ++k) cand1[s * 4u + k] = refs[s].v1_cand[k];
            }
            std::vector<int32_t> v1_out;
            auto v1_tm = model.verify_batch(pool, all8, 4u, cand1, v1_out, /*save_rollback=*/true);
            auto v1_got_l = model.download_logits_f32(32u);
            int v1_acc_tot = 0, v1_acc_mm = 0, v1_acc_nontie = 0, v1_all_mm = 0;
            double v1_min_acc_cos = 1.0, v1_sum_acc_cos = 0.0, v1_min_all_cos = 1.0;
            size_t v1_nans = 0;
            for (uint32_t s = 0; s < 8u; ++s) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const float* gl = v1_got_l.data() + size_t(s * 4u + k) * Qwen4Dims::kVocab;
                    const float* rl = refs[s].v1_logits.data() + size_t(k) * Qwen4Dims::kVocab;
                    auto ls = compute_logits_stats(gl, rl, Qwen4Dims::kVocab);
                    v1_nans += ls.nans;
                    if (ls.cos < v1_min_all_cos) v1_min_all_cos = ls.cos;
                    const bool is_acc = (k < acc1[s]);
                    if (is_acc) {
                        ++v1_acc_tot;
                        v1_sum_acc_cos += ls.cos;
                        if (ls.cos < v1_min_acc_cos) v1_min_acc_cos = ls.cos;
                    }
                    if (v1_out[s * 4u + k] != refs[s].v1_out[k]) {
                        ++v1_all_mm;
                        if (is_acc) {
                            ++v1_acc_mm;
                            const float margin = std::abs(rl[refs[s].v1_out[k]] - rl[v1_out[s * 4u + k]]);
                            if (margin > 0.55f || ls.cos < 0.975) ++v1_acc_nontie;
                        }
                        print_logits_cmp(is_acc ? "v1_ACC_mm" : "v1_rej_mm", s * 10u + k,
                                         gl, rl, Qwen4Dims::kVocab, v1_out[s * 4u + k], refs[s].v1_out[k]);
                    }
                }
            }
            const double v1_avg_acc_cos = (v1_acc_tot > 0) ? (v1_sum_acc_cos / double(v1_acc_tot)) : 1.0;
            const auto t_c1 = std::chrono::steady_clock::now();
            model.commit_verify_batch(pool, all8, acc1);
            const double c1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c1).count();
            std::printf("  verify round 1 (R=32): %.2f ms (commit=%.3f ms) | bins=%u | acc_mm=%d/%d(nontie=%d) all_mm=%d/32 | avg_acc_cos=%.6f min_acc_cos=%.6f min_all_cos=%.6f nans=%zu\n",
                        v1_tm.total_ms, c1_ms, v1_tm.total_moe_bins, v1_acc_mm, v1_acc_tot, v1_acc_nontie, v1_all_mm,
                        v1_avg_acc_cos, v1_min_acc_cos, v1_min_all_cos, v1_nans);
            std::fflush(stdout);
            if (v1_acc_nontie > 0 || v1_nans > 0 || v1_avg_acc_cos < 0.985 || v1_min_acc_cos < 0.950 || v1_min_all_cos < 0.900) {
                std::printf("[FAIL] verify round 1 failed!\n");
                ++failures;
            }

            // Round 2 with DFlash2 Tap-A hook enabled!
            ep4_direct::DeviceMem b8_tap_buf(rt.device_id(), 32ull * 5ull * Qwen4Dims::kH * 2ull);
            Qwen4DFlashHook b8_hk;
            b8_hk.enabled = true;
            b8_hk.row_major_10240 = true;
            b8_hk.tap_dev_addr = b8_tap_buf.addr();
            b8_hk.tap_max_tokens = 32u;
            model.set_dflash_hook(b8_hk);

            std::vector<int32_t> cand2(32u);
            for (uint32_t s = 0; s < 8u; ++s) {
                for (uint32_t k = 0; k < 4u; ++k) cand2[s * 4u + k] = refs[s].v2_cand[k];
            }
            std::vector<int32_t> v2_out;
            auto v2_tm = model.verify_batch(pool, all8, 4u, cand2, v2_out, /*save_rollback=*/true);
            model.set_dflash_hook(Qwen4DFlashHook{});
            auto v2_got_l = model.download_logits_f32(32u);

            int v2_acc_tot = 0, v2_acc_mm = 0, v2_acc_nontie = 0, v2_all_mm = 0;
            double v2_min_acc_cos = 1.0, v2_sum_acc_cos = 0.0, v2_min_all_cos = 1.0;
            size_t v2_nans = 0;
            for (uint32_t s = 0; s < 8u; ++s) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    const float* gl = v2_got_l.data() + size_t(s * 4u + k) * Qwen4Dims::kVocab;
                    const float* rl = refs[s].v2_logits.data() + size_t(k) * Qwen4Dims::kVocab;
                    auto ls = compute_logits_stats(gl, rl, Qwen4Dims::kVocab);
                    v2_nans += ls.nans;
                    if (ls.cos < v2_min_all_cos) v2_min_all_cos = ls.cos;
                    const bool is_acc = (k < acc2[s]);
                    if (is_acc) {
                        ++v2_acc_tot;
                        v2_sum_acc_cos += ls.cos;
                        if (ls.cos < v2_min_acc_cos) v2_min_acc_cos = ls.cos;
                    }
                    if (v2_out[s * 4u + k] != refs[s].v2_out[k]) {
                        ++v2_all_mm;
                        if (is_acc) {
                            ++v2_acc_mm;
                            const float margin = std::abs(rl[refs[s].v2_out[k]] - rl[v2_out[s * 4u + k]]);
                            if (margin > 0.55f || ls.cos < 0.975) ++v2_acc_nontie;
                        }
                        print_logits_cmp(is_acc ? "v2_ACC_mm" : "v2_rej_mm", s * 10u + k,
                                         gl, rl, Qwen4Dims::kVocab, v2_out[s * 4u + k], refs[s].v2_out[k]);
                    }
                }
            }
            const double v2_avg_acc_cos = (v2_acc_tot > 0) ? (v2_sum_acc_cos / double(v2_acc_tot)) : 1.0;

            // Check DFlash2 Tap-A cosine similarity across all 8 slots (both accepted tokens & full K=4)!
            std::vector<uint16_t> b8_tap(32u * 5u * Qwen4Dims::kH);
            rt.download_sync(b8_tap_buf.addr(), b8_tap.data(), b8_tap.size() * sizeof(uint16_t));
            double min_acc_tap_cos = 1.0, sum_acc_tap_cos = 0.0, min_all_tap_cos = 1.0, sum_tap_cos = 0.0;
            size_t tap_nans = 0;
            for (uint32_t s = 0; s < 8u; ++s) {
                constexpr size_t kTokElem = 5u * Qwen4Dims::kH;
                const uint16_t* a = b8_tap.data() + size_t(s) * 4u * kTokElem;
                const uint16_t* b = refs[s].df2_tap_v2.data();
                auto calc_cos = [&](uint32_t k_cnt) {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0; i < size_t(k_cnt) * kTokElem; ++i) {
                        const double va = double(bf16_to_f32(a[i]));
                        const double vb = double(bf16_to_f32(b[i]));
                        if (!std::isfinite(va) || !std::isfinite(vb)) { ++tap_nans; continue; }
                        dot += va * vb; na += va * va; nb += vb * vb;
                    }
                    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
                };
                const uint32_t k_acc = std::max<uint32_t>(1u, acc2[s]);
                const double c_acc = calc_cos(k_acc);
                const double c_all = calc_cos(4u);
                std::printf("    [DF2 TapA slot %u (acc=%u)] acc_cos=%.6f all4_cos=%.6f\n", s, acc2[s], c_acc, c_all);
                if (c_acc < min_acc_tap_cos) min_acc_tap_cos = c_acc;
                sum_acc_tap_cos += c_acc;
                if (c_all < min_all_tap_cos) min_all_tap_cos = c_all;
                sum_tap_cos += c_all;
            }
            const double avg_acc_tap_cos = sum_acc_tap_cos / 8.0;
            const auto t_c2 = std::chrono::steady_clock::now();
            model.commit_verify_batch(pool, all8, acc2);
            const double c2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c2).count();
            std::printf("  verify round 2 (R=32 + DF2 TapA): %.2f ms (commit=%.3f ms) | acc_mm=%d/%d(nontie=%d) all_mm=%d/32 | avg_acc_cos=%.6f | TapA avg_acc=%.6f min_acc=%.6f min_all=%.6f nans=%zu\n",
                        v2_tm.total_ms, c2_ms, v2_acc_mm, v2_acc_tot, v2_acc_nontie, v2_all_mm, v2_avg_acc_cos,
                        avg_acc_tap_cos, min_acc_tap_cos, min_all_tap_cos, tap_nans);
            std::fflush(stdout);
            if (v2_acc_nontie > 0 || v2_nans > 0 || v2_avg_acc_cos < 0.985 || v2_min_acc_cos < 0.950 ||
                tap_nans > 0 || avg_acc_tap_cos < 0.985 || min_acc_tap_cos < 0.970 || min_all_tap_cos < 0.940) {
                std::printf("[FAIL] verify round 2 or DFlash2 Tap-A failed!\n");
                ++failures;
            }

            // 4 continuation decode steps (tests pending_gdn_a commit inside decode_batch -> gdn_mode 1 -> 0!)
            std::array<int32_t, 8> cur3{};
            for (uint32_t s = 0; s < 8u; ++s) {
                cur3[s] = (acc2[s] > 0u) ? refs[s].v2_out[acc2[s] - 1u] : refs[s].v2_cand[0];
            }
            int post_mm = 0, post_nontie = 0;
            double post_min_cos = 1.0, post_sum_cos = 0.0;
            size_t post_nans = 0;
            for (uint32_t st = 0; st < 4u; ++st) {
                std::vector<int32_t> out;
                (void)model.decode_batch(pool, all8, cur3, out);
                auto plog = model.download_logits_f32(8u);
                for (uint32_t s = 0; s < 8u; ++s) {
                    const float* gl = plog.data() + size_t(s) * Qwen4Dims::kVocab;
                    const float* rl = refs[s].post_dec4_logits[st].data();
                    auto ls = compute_logits_stats(gl, rl, Qwen4Dims::kVocab);
                    post_nans += ls.nans;
                    post_sum_cos += ls.cos;
                    if (ls.cos < post_min_cos) post_min_cos = ls.cos;
                    if (out[s] != refs[s].post_dec4[st]) {
                        ++post_mm;
                        const float margin = std::abs(rl[refs[s].post_dec4[st]] - rl[out[s]]);
                        if (margin > 0.55f || ls.cos < 0.975) ++post_nontie;
                        print_logits_cmp("post_dec_mm", s * 10u + st, gl, rl, Qwen4Dims::kVocab, out[s], refs[s].post_dec4[st]);
                    }
                    cur3[s] = refs[s].post_dec4[st];
                }
            }
            const double post_avg_cos = post_sum_cos / 32.0;
            if (post_nontie > 0 || post_nans > 0 || post_avg_cos < 0.980 || post_min_cos < 0.900) {
                std::printf("[FAIL] post-rollback continuation failed (mm=%d/32 nontie=%d avg_cos=%.6f min_cos=%.6f nans=%zu)!\n",
                            post_mm, post_nontie, post_avg_cos, post_min_cos, post_nans);
                ++failures;
            } else {
                std::printf("[PASS] 2-round heterogeneous rollback + DFlash2 Tap-A + 4-step continuation PASS (exact=%d/32, nontie=0, avg_cos=%.6f, min_cos=%.6f)!\n",
                            32 - post_mm, post_avg_cos, post_min_cos);
            }

            // 2d. Odd sub-batch sizes (B=2, 3, 5, 7 + verify B=3 K=4) & reset_slot isolation check!
            std::printf("\n[Test 3] Odd sub-batch sizes (B=2,3,5,7 + B=3 K=4) + reset_slot(2) isolation check...\n");
            std::fflush(stdout);
            model.reset_slot(pool, 2u);
            int32_t s2_tok = -1;
            model.prefill_slot(pool, 2u, reset_s2_prompt, s2_tok);
            {
                std::array<uint32_t, 3> sub3 = {0u, 2u, 5u};
                std::array<int32_t, 3>  t3   = {cur3[0], s2_tok, cur3[5]};
                std::vector<int32_t> o3;
                auto tm3 = model.decode_batch(pool, sub3, t3, o3);
                auto l3 = model.download_logits_f32(4u);
                auto ls2 = compute_logits_stats(l3.data() + Qwen4Dims::kVocab, reset_s2_d0_logits.data(), Qwen4Dims::kVocab);
                const bool s2_ok = (s2_tok == reset_s2_pf_tok && ls2.cos >= 0.990 && ls2.nans == 0);
                if (!s2_ok) {
                    std::printf("  [FAIL] reset_slot(2) mismatch: pf=%d(ref=%d) dec0=%d(ref=%d) cos=%.6f nans=%zu\n",
                                s2_tok, reset_s2_pf_tok, o3[1], reset_s2_d0_tok, ls2.cos, ls2.nans);
                    ++failures;
                }
                std::array<uint32_t, 5> sub5 = {0u, 1u, 3u, 6u, 7u};
                std::array<int32_t, 5>  t5   = {o3[0], cur3[1], cur3[3], cur3[6], cur3[7]};
                std::vector<int32_t> o5;
                auto tm5 = model.decode_batch(pool, sub5, t5, o5);
                std::array<uint32_t, 7> sub7 = {0u, 1u, 2u, 3u, 4u, 6u, 7u};
                std::array<int32_t, 7>  t7   = {o5[0], o5[1], o3[1], o5[2], cur3[4], o5[3], o5[4]};
                std::vector<int32_t> o7;
                auto tm7 = model.decode_batch(pool, sub7, t7, o7);
                // Verify odd B=3, K=4 (R=12 single-wave!) + heterogeneous rollback
                std::vector<int32_t> c3(12, 16), vo3;
                c3[0] = o7[0]; c3[4] = o7[2]; c3[8] = o3[2];
                auto tmv3 = model.verify_batch(pool, sub3, 4u, c3, vo3, true);
                std::array<uint32_t, 3> a3 = {2u, 0u, 3u};
                model.commit_verify_batch(pool, sub3, a3);
                std::printf("  [%s] reset_slot(2) cos=%.6f (tok=%d ref=%d) | B=3 %.2f ms, B=5 %.2f ms, B=7 %.2f ms, ver(B=3,K=4) %.2f ms\n",
                            s2_ok ? "PASS" : "FAIL", ls2.cos, o3[1], reset_s2_d0_tok,
                            tm3.total_ms, tm5.total_ms, tm7.total_ms, tmv3.total_ms);
            }
        }

        // =====================================================================
        // Phase 3: Roofline Benchmarks on Card 4 (Short, 32K, Mixed 64..200K!)
        // =====================================================================
        if (!skip_bench) {
            std::printf("\n[Phase 3] Roofline Benchmarks on Card 4 (decode_batch B=2,4,8 & verify_batch B=2,4,8 K=4)...\n");
            std::fflush(stdout);

            auto run_bench_regime = [&](const char* label, const std::array<uint32_t, 8>& rlens) {
                std::printf("\n--- Regime: %s ---\n", label);
                std::fflush(stdout);
                std::array<int32_t, 8> seed_toks{};
                for (uint32_t s = 0; s < 8u; ++s) {
                    model.reset_slot(pool, s);
                    model.prefill_slot(pool, s, make_prompt(500u + s * 11u, rlens[s]), seed_toks[s]);
                }

                // Benchmark decode_batch for B in {2, 4, 8}
                for (uint32_t B : {2u, 4u, 8u}) {
                    std::vector<uint32_t> slots(B);
                    std::vector<int32_t>  toks(B);
                    for (uint32_t i = 0; i < B; ++i) { slots[i] = i; toks[i] = seed_toks[i]; }
                    std::vector<int32_t> out;
                    for (int w = 0; w < 3; ++w) {
                        model.decode_batch(pool, slots, toks, out);
                        toks = out;
                    }
                    std::vector<double> dts;
                    uint64_t sum_bins = 0;
                    constexpr int kIters = 20;
                    for (int it = 0; it < kIters; ++it) {
                        auto tm = model.decode_batch(pool, slots, toks, out);
                        dts.push_back(tm.total_ms);
                        sum_bins += tm.total_moe_bins;
                        toks = out;
                    }
                    const double med = median_ms(dts);
                    const double agg = double(B) * 1000.0 / med;
                    std::printf("  decode_batch(B=%u, K=1): med=%6.2f ms | agg=%6.1f tok/s | per-stream=%5.1f tok/s | avg_bins=%u\n",
                                B, med, agg, agg / double(B), uint32_t(sum_bins / kIters));
                    std::fflush(stdout);
                }

                // Benchmark verify_batch(K=4) + commit_verify_batch for B in {2, 4, 8}
                for (uint32_t B : {2u, 4u, 8u}) {
                    std::vector<uint32_t> slots(B);
                    std::vector<int32_t>  cands(B * 4u);
                    std::vector<uint32_t> acc(B, 3u);
                    for (uint32_t i = 0; i < B; ++i) {
                        slots[i] = i;
                        for (uint32_t k = 0; k < 4u; ++k) cands[i * 4u + k] = int32_t(1000 + i * 10 + k);
                    }
                    std::vector<int32_t> out;
                    for (int w = 0; w < 3; ++w) {
                        model.verify_batch(pool, slots, 4u, cands, out, true);
                        model.commit_verify_batch(pool, slots, acc);
                    }
                    std::vector<double> dts, cts;
                    uint64_t sum_bins = 0;
                    constexpr int kIters = 20;
                    for (int it = 0; it < kIters; ++it) {
                        auto tm = model.verify_batch(pool, slots, 4u, cands, out, true);
                        const auto tc0 = std::chrono::steady_clock::now();
                        model.commit_verify_batch(pool, slots, acc);
                        const double cm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                        dts.push_back(tm.total_ms);
                        cts.push_back(cm);
                        sum_bins += tm.total_moe_bins;
                    }
                    const double med = median_ms(dts);
                    const double cmed = median_ms(cts);
                    const double tot = med + cmed;
                    const double agg_tau3 = double(B) * 3.0 * 1000.0 / tot;
                    const double agg_tau4 = double(B) * 4.0 * 1000.0 / tot;
                    std::printf("  verify_batch(B=%u, K=4, R=%2u): med=%6.2f ms + commit=%.3f ms | avg_bins=%4u | tau=3.0: %6.1f tok/s (%.1f/s) | tau=4.0: %6.1f tok/s\n",
                                B, B * 4u, med, cmed, uint32_t(sum_bins / kIters),
                                agg_tau3, agg_tau3 / double(B), agg_tau4);
                    std::fflush(stdout);
                }
            };

            run_bench_regime("Short (all 64 toks, dense)", {64u, 64u, 64u, 64u, 64u, 64u, 64u, 64u});
            run_bench_regime("32K (all 32,768 toks, QSA sparse)", {32768u, 32768u, 32768u, 32768u, 32768u, 32768u, 32768u, 32768u});
            run_bench_regime("Mixed 64..96K + Slot0 131K/200K", {slot0_len, 64u, 512u, 4096u, 16384u, 32768u, 65536u, 90000u});
        }

        std::printf("\n=== SUMMARY: %s (failures=%d) ===\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
        std::fflush(stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
