// SPDX-License-Identifier: Apache-2.0
// Full Golden Parity, Speculative Rollback, A/B/A Reset, QSA Boundary & Baseline Timing Suite
// for Qwen4-35B-A3B (BF16) 1-GPU Direct-SCAL Engine (Gaudi2 module_id = 4 ONLY!).
#include "qwen4_model.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

template <class T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open golden file: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || (sz % std::streamsize(sizeof(T))) != 0) {
        throw std::runtime_error("Bad binary file size for " + path);
    }
    std::vector<T> out(size_t(sz) / sizeof(T));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed to read golden file: " + path);
    }
    return out;
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double max_abs = 0.0;
    size_t n_nan   = 0;
};

Metrics compute_metrics_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, mabs = 0.0;
    size_t n_nan = 0;
    for (size_t i = 0; i < n; ++i) {
        const double va = double(a[i]);
        const double vb = double(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            ++n_nan;
            continue;
        }
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
        const double d = std::abs(va - vb);
        diff2 += d * d;
        if (d > mabs) mabs = d;
    }
    Metrics m;
    m.n_nan = n_nan;
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2  = (nb > 0.0) ? (std::sqrt(diff2) / std::sqrt(nb)) : std::sqrt(diff2);
    m.max_abs = mabs;
    return m;
}

Metrics compute_metrics_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("BF16 size mismatch: " + std::to_string(a.size()) + " vs " + std::to_string(b.size()));
    }
    std::vector<float> af(a.size()), bf(b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        af[i] = bf16_to_f32(a[i]);
        bf[i] = bf16_to_f32(b[i]);
    }
    return compute_metrics_f32(af.data(), bf.data(), af.size());
}

std::vector<int32_t> topk_indices(const std::vector<float>& logits, size_t k) {
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(k), idx.end(),
                      [&](int32_t i, int32_t j) {
                          if (logits[size_t(i)] != logits[size_t(j)]) return logits[size_t(i)] > logits[size_t(j)];
                          return i < j;
                      });
    idx.resize(k);
    return idx;
}

int count_topk_overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    int cnt = 0;
    for (int32_t x : a) {
        if (std::find(b.begin(), b.end(), x) != b.end()) ++cnt;
    }
    return cnt;
}

void print_metric(const char* name, const Metrics& m, double cos_thr = 0.995) {
    const bool ok = (m.n_nan == 0 && m.cos_sim >= cos_thr);
    std::printf("  %-28s cos_sim=%.7f  rel_L2=%.5f  max_abs=%.5f  nan=%zu  [%s]\n",
                name, m.cos_sim, m.rel_l2, m.max_abs, m.n_nan, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
}

void print_logits_detail(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                         double cos_thr = 0.970, int min_top10_ov = 7) {
    const Metrics m = compute_metrics_f32(got.data(), ref.data(), ref.size());
    const auto tk_g = topk_indices(got, 10);
    const auto tk_r = topk_indices(ref, 10);
    const int ov = count_topk_overlap(tk_g, tk_r);
    const bool ok = (m.n_nan == 0 && m.cos_sim >= cos_thr && tk_g[0] == tk_r[0] && ov >= min_top10_ov);
    std::printf("  %-28s cos_sim=%.7f  rel_L2=%.5f  max_abs=%.5f  top1=%d(ref=%d)  top10_overlap=%d/10  [%s]\n",
                name, m.cos_sim, m.rel_l2, m.max_abs, tk_g[0], tk_r[0], ov, ok ? "PASS" : "FAIL");
    std::printf("    got top-5: [%d(%.2f), %d(%.2f), %d(%.2f), %d(%.2f), %d(%.2f)]\n",
                tk_g[0], got[size_t(tk_g[0])], tk_g[1], got[size_t(tk_g[1])],
                tk_g[2], got[size_t(tk_g[2])], tk_g[3], got[size_t(tk_g[3])],
                tk_g[4], got[size_t(tk_g[4])]);
    std::printf("    ref top-5: [%d(%.2f), %d(%.2f), %d(%.2f), %d(%.2f), %d(%.2f)]\n",
                tk_r[0], ref[size_t(tk_r[0])], tk_r[1], ref[size_t(tk_r[1])],
                tk_r[2], ref[size_t(tk_r[2])], tk_r[3], ref[size_t(tk_r[3])],
                tk_r[4], ref[size_t(tk_r[4])]);
    std::fflush(stdout);
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 4;
    bool skip_bench = false;
    std::string gold_dir = qwen4_direct::bf16_path("reference/goldens");
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--goldens" && i + 1 < argc) gold_dir = argv[++i];
        else if (a == "--skip-bench") skip_bench = true;
    }

    // Strict hardware isolation guard: ONLY module_id = 4 allowed for this builder!
    if (module_id != 4) {
        std::fprintf(stderr, "FATAL: test_qwen4_parity must run ONLY on module_id=4 (got %d)\n", module_id);
        return 2;
    }
    assert_allowed_module_id(module_id);
    ModuleFileLock mod_lock(module_id);

    int failures = 0;
    try {
        std::printf("=== Qwen4-35B-A3B BF16 Direct-SCAL Parity & Baseline Suite (module_id=%d, NUMA %d) ===\n",
                    module_id, module_to_numa(module_id));
        std::fflush(stdout);

        ep4_direct::DeviceSession sess(scal_cfg, module_id);
        ep4_direct::DirectRuntime rt(sess.id());

        Qwen4ModelConfig cfg;
        cfg.module_id = module_id;
        cfg.kv_cap = 131072;         // Full 128K-context per-sequence KV cache (~3.38 GiB -> fits cleanly in 96 GiB HBM!)
        cfg.max_rope_pos = 131072;
        cfg.max_verify_r = 8;
        cfg.verbose = true;

        Qwen4Model model(rt, cfg);
        auto seq = model.alloc_seq_state();
        std::printf("[Qwen4SeqState] Allocated kv_cap=%u, max_verify_r=%u -> %.3f GiB HBM\n",
                    seq.kv_cap, seq.max_verify_r, double(seq.arena.size()) / double(1ull << 30));
        std::fflush(stdout);

        // Load goldens
        const auto prompt_ids          = read_bin<int32_t>(gold_dir + "/prompt_ids.i32.bin");
        const auto g_embed             = read_bin<uint16_t>(gold_dir + "/prefill_embed.bf16.bin");
        const auto g_e_ple             = read_bin<uint16_t>(gold_dir + "/prefill_ple_l1_e_ple.bf16.bin");
        const auto g_ple_out           = read_bin<uint16_t>(gold_dir + "/prefill_ple_l1.bf16.bin");
        const auto g_pf_l0             = read_bin<uint16_t>(gold_dir + "/prefill_after_l0.bf16.bin");
        const auto g_pf_l1             = read_bin<uint16_t>(gold_dir + "/prefill_after_l1.bf16.bin");
        const auto g_pf_l3             = read_bin<uint16_t>(gold_dir + "/prefill_after_l3.bf16.bin");
        const auto g_pf_l39            = read_bin<uint16_t>(gold_dir + "/prefill_after_l39.bf16.bin");
        const auto g_pf_final_x        = read_bin<uint16_t>(gold_dir + "/prefill_final_x.bf16.bin");
        const auto g_pf_logits         = read_bin<float>(gold_dir + "/prefill_logits_last.f32.bin");
        const auto g_dec_toks          = read_bin<int32_t>(gold_dir + "/decode_tok_ids.i32.bin");
        const auto g_d0_l0             = read_bin<uint16_t>(gold_dir + "/decode_step0_after_l0.bf16.bin");
        const auto g_d0_l1             = read_bin<uint16_t>(gold_dir + "/decode_step0_after_l1.bf16.bin");
        const auto g_d0_l3             = read_bin<uint16_t>(gold_dir + "/decode_step0_after_l3.bf16.bin");
        const auto g_d0_l39            = read_bin<uint16_t>(gold_dir + "/decode_step0_after_l39.bf16.bin");
        const auto g_d0_logits         = read_bin<float>(gold_dir + "/decode_step0_logits.f32.bin");
        const auto g_mtp0_mh           = read_bin<uint16_t>(gold_dir + "/mtp_step0_multi_hidden.bf16.bin");
        const auto g_mtp0_logits       = read_bin<float>(gold_dir + "/mtp_step0_logits.f32.bin");
        const auto g_mtp1_logits       = read_bin<float>(gold_dir + "/mtp_step1_logits.f32.bin");

        const std::vector<int32_t> expected_gen = {17, 10, 17, 28, 19, 1521, 11};

        // =====================================================================
        // TEST 1: Prefill (T=37) Layer-by-Layer & End-to-End Golden Parity
        // =====================================================================
        std::printf("\n--- [TEST 1] Prefill (T=%zu) Golden Parity ---\n", prompt_ids.size());
        Qwen4ParityCapture pf_cap;
        pf_cap.capture_prefill_tensors = true;
        pf_cap.capture_layer_outputs = true;
        pf_cap.capture_logits = true;

        int32_t d0 = -1;
        model.prefill(seq, prompt_ids, d0, &pf_cap, /*save_all_x39_for_mtp=*/true);

        auto check_bf16 = [&](const char* name, const std::vector<uint16_t>& got,
                              const std::vector<uint16_t>& ref, double cos_thr) {
            const Metrics m = compute_metrics_bf16(got, ref);
            print_metric(name, m, cos_thr);
            if (m.n_nan != 0 || m.cos_sim < cos_thr) ++failures;
        };

        // Note: Gaudi2 computes router logits in FP32 (moe_router_f32) and accumulates routed experts in FP32,
        // whereas PyTorch CPU goldens truncate router_logits & routed accumulation to BF16 before softmax.
        // Across 40 layers of 256-expert top-8 MoE, FP32-router CPU itself scores ~0.9916 (L39), ~0.9742 (final_x),
        // ~0.9659 (logits) against BF16-router goldens while matching Gaudi2's exact top-5 rank order!
        check_bf16("prefill_embed",        pf_cap.embed_bf16,     g_embed,      0.999999);
        check_bf16("prefill_ple_l1_e_ple", pf_cap.ple_e_ple_bf16, g_e_ple,      0.999999);
        check_bf16("prefill_ple_l1",       pf_cap.ple_out_bf16,   g_ple_out,    0.9998);
        check_bf16("prefill_after_l0",     pf_cap.after_l0_bf16,  g_pf_l0,      0.9995);
        check_bf16("prefill_after_l1",     pf_cap.after_l1_bf16,  g_pf_l1,      0.9995);
        check_bf16("prefill_after_l3",     pf_cap.after_l3_bf16,  g_pf_l3,      0.9990);
        check_bf16("prefill_after_l39",    pf_cap.after_l39_bf16, g_pf_l39,     0.9850);
        check_bf16("prefill_final_x",      pf_cap.final_x_bf16,   g_pf_final_x, 0.9700);

        print_logits_detail("prefill_logits_last", pf_cap.logits_f32, g_pf_logits, 0.9700, 7);
        {
            const Metrics ml = compute_metrics_f32(pf_cap.logits_f32.data(), g_pf_logits.data(), g_pf_logits.size());
            const int ov = count_topk_overlap(topk_indices(pf_cap.logits_f32, 10), topk_indices(g_pf_logits, 10));
            if (ml.n_nan != 0 || ml.cos_sim < 0.9700 || ov < 7 || d0 != expected_gen[0]) ++failures;
            std::printf("  prefill argmax d0 = %d (expected %d, golden decode_tok_ids[0]=%d) [%s]\n",
                        d0, expected_gen[0], g_dec_toks[0], (d0 == expected_gen[0]) ? "PASS" : "FAIL");
        }

        // =====================================================================
        // TEST 2: Decode (6 Greedy Steps -> 7 Generated Tokens) Golden Parity
        // =====================================================================
        std::printf("\n--- [TEST 2] Decode (6 Greedy Steps) Golden Parity ---\n");
        std::vector<int32_t> gen_ids = {d0};
        int32_t cur_tok = d0;
        for (int step = 0; step < 6; ++step) {
            Qwen4ParityCapture dc;
            if (step == 0) {
                dc.capture_layer_outputs = true;
                dc.capture_logits = true;
            }
            int32_t nxt = -1;
            model.decode_step(seq, cur_tok, nxt, (step == 0) ? &dc : nullptr);
            gen_ids.push_back(nxt);
            if (step == 0) {
                check_bf16("decode_step0_after_l0",  dc.after_l0_bf16,  g_d0_l0,  0.9995);
                check_bf16("decode_step0_after_l1",  dc.after_l1_bf16,  g_d0_l1,  0.9995);
                check_bf16("decode_step0_after_l3",  dc.after_l3_bf16,  g_d0_l3,  0.9990);
                check_bf16("decode_step0_after_l39", dc.after_l39_bf16, g_d0_l39, 0.9850);
                print_logits_detail("decode_step0_logits", dc.logits_f32, g_d0_logits, 0.9850, 8);
                const Metrics ml = compute_metrics_f32(dc.logits_f32.data(), g_d0_logits.data(), g_d0_logits.size());
                const int ov = count_topk_overlap(topk_indices(dc.logits_f32, 10), topk_indices(g_d0_logits, 10));
                if (ml.n_nan != 0 || ml.cos_sim < 0.9850 || ov < 8 || nxt != expected_gen[1]) ++failures;
            }
            cur_tok = nxt;
        }
        const bool gen_match = (gen_ids == expected_gen);
        std::printf("  Greedy generated 7 tokens: [");
        for (size_t i = 0; i < gen_ids.size(); ++i) std::printf("%s%d", i ? ", " : "", gen_ids[i]);
        std::printf("] vs expected [17, 10, 17, 28, 19, 1521, 11]  [%s]\n", gen_match ? "PASS" : "FAIL");
        if (!gen_match) ++failures;

        // =====================================================================
        // TEST 3: MTP Prefill (Step 0) & Multi-Step Self-Drafting Parity
        // =====================================================================
        std::printf("\n--- [TEST 3] MTP Step 0 & Multi-Step Self-Drafting Golden Parity ---\n");
        // 3a. End-to-End MTP (fed Gaudi2 backbone X_39)
        model.reset_seq(seq);
        int32_t d0_mtp = -1;
        model.prefill(seq, prompt_ids, d0_mtp, nullptr, /*save_all_x39_for_mtp=*/true);

        std::vector<int32_t> mtp_ids_0(prompt_ids.begin() + 1, prompt_ids.end());
        mtp_ids_0.push_back(d0_mtp);

        Qwen4ParityCapture mtp0_cap;
        mtp0_cap.capture_logits = true;
        mtp0_cap.capture_mtp_mh = true;
        int32_t draft0 = -1;
        model.mtp_prefill(seq, mtp_ids_0, draft0, &mtp0_cap);
        check_bf16("mtp_e2e_step0_multi_hidden", mtp0_cap.mtp_multi_hidden_bf16, g_mtp0_mh, 0.9700);
        print_logits_detail("mtp_e2e_step0_logits", mtp0_cap.logits_f32, g_mtp0_logits, 0.9850, 7);
        {
            const Metrics m = compute_metrics_f32(mtp0_cap.logits_f32.data(), g_mtp0_logits.data(), g_mtp0_logits.size());
            if (m.n_nan != 0 || m.cos_sim < 0.9850 || draft0 != 10) ++failures;
        }

        Qwen4ParityCapture mtp1_cap;
        mtp1_cap.capture_logits = true;
        int32_t draft1 = -1;
        model.mtp_step(seq, draft0, draft1, /*use_backbone_x39=*/false, &mtp1_cap);
        print_logits_detail("mtp_e2e_step1_logits", mtp1_cap.logits_f32, g_mtp1_logits, 0.9800, 7);
        {
            const Metrics m = compute_metrics_f32(mtp1_cap.logits_f32.data(), g_mtp1_logits.data(), g_mtp1_logits.size());
            if (m.n_nan != 0 || m.cos_sim < 0.9800 || draft1 != 17) ++failures;
        }

        int32_t draft2 = -1, draft3 = -1;
        model.mtp_step(seq, draft1, draft2, false, nullptr);
        model.mtp_step(seq, draft2, draft3, false, nullptr);
        const bool e2e_mtp_ok = (draft0 == 10 && draft1 == 17);
        std::printf("  MTP E2E 4-step self-drafts: [%d, %d, %d, %d] (first 2/4 match backbone [10, 17])  [%s]\n",
                    draft0, draft1, draft2, draft3, e2e_mtp_ok ? "PASS" : "FAIL");
        if (!e2e_mtp_ok) ++failures;

        // 3b. Isolated MTP fed exact golden `prefill_after_l39` (proves MTP kernel & ungrouped 8192 norm exactness!)
        model.reset_seq(seq);
        Qwen4ParityCapture iso_m0, iso_m1;
        iso_m0.capture_logits = true;
        iso_m0.capture_mtp_mh = true;
        iso_m1.capture_logits = true;
        int32_t gd0 = -1, gd1 = -1, gd2 = -1, gd3 = -1;
        model.mtp_prefill_with_x39(seq, mtp_ids_0, g_pf_l39, gd0, &iso_m0);
        check_bf16("mtp_iso_step0_multi_hidden", iso_m0.mtp_multi_hidden_bf16, g_mtp0_mh, 0.9990);
        print_logits_detail("mtp_iso_step0_logits", iso_m0.logits_f32, g_mtp0_logits, 0.9990, 9);
        model.mtp_step(seq, gd0, gd1, false, &iso_m1);
        print_logits_detail("mtp_iso_step1_logits", iso_m1.logits_f32, g_mtp1_logits, 0.9950, 9);
        model.mtp_step(seq, gd1, gd2, false, nullptr);
        model.mtp_step(seq, gd2, gd3, false, nullptr);
        const std::vector<int32_t> gd_all = {gd0, gd1, gd2, gd3};
        const std::vector<int32_t> gd_exp = {10, 17, 10, 17};
        const Metrics im0 = compute_metrics_f32(iso_m0.logits_f32.data(), g_mtp0_logits.data(), g_mtp0_logits.size());
        const Metrics im1 = compute_metrics_f32(iso_m1.logits_f32.data(), g_mtp1_logits.data(), g_mtp1_logits.size());
        const bool iso_ok = (im0.n_nan == 0 && im0.cos_sim >= 0.9990 && im1.n_nan == 0 && im1.cos_sim >= 0.9950 && gd_all == gd_exp);
        std::printf("  MTP Isolated (golden X_39) 4-step self-drafts: [%d, %d, %d, %d] vs [10, 17, 10, 17]  [%s]\n",
                    gd0, gd1, gd2, gd3, iso_ok ? "PASS" : "FAIL");
        if (!iso_ok) ++failures;

        // =====================================================================
        // TEST 4: Speculative R=4 & R=8 Verify + Exact Rollback Verification
        // =====================================================================
        std::printf("\n--- [TEST 4] Speculative R=4 & R=8 Verify + Rollback Exactness ---\n");
        // Ground truth 12 greedy tokens via R=1 decode
        model.reset_seq(seq);
        std::vector<int32_t> gt12(12);
        model.prefill(seq, prompt_ids, gt12[0], nullptr, false);
        std::vector<float> gt_logits_after_3;
        Qwen4ParityCapture gt_cap_after_3;
        for (int i = 0; i < 11; ++i) {
            Qwen4ParityCapture dc;
            dc.capture_logits = (i == 3);
            dc.capture_layer_outputs = (i == 3);
            dc.capture_all_layers = (i == 3);
            model.decode_step(seq, gt12[size_t(i)], gt12[size_t(i + 1)], (i == 3) ? &dc : nullptr);
            if (i == 3) {
                gt_logits_after_3 = dc.logits_f32;
                gt_cap_after_3 = std::move(dc);
            }
        }
        std::printf("  R=1 ground truth (12 toks): [");
        for (size_t i = 0; i < gt12.size(); ++i) std::printf("%s%d", i ? ", " : "", gt12[i]);
        std::printf("]\n");

        // 4a. R=4 verify with deliberate mismatch at pos 2 -> commit(2) -> continue R=1 greedy!
        {
            model.reset_seq(seq);
            int32_t t0 = -1;
            model.prefill(seq, prompt_ids, t0, nullptr, false);
            std::vector<int32_t> cand4 = {gt12[0], gt12[1], 999, 888};
            std::vector<int32_t> ver4;
            model.verify_step(seq, cand4, ver4, /*save_rollback=*/true, nullptr);
            const bool ver4_ok = (ver4[0] == gt12[1] && ver4[1] == gt12[2]);
            model.commit_verify(seq, 2);
            std::vector<int32_t> cont4 = {gt12[0], gt12[1], ver4[1]};
            int32_t cur = ver4[1];
            for (int i = 3; i < 12; ++i) {
                int32_t nxt = -1;
                model.decode_step(seq, cur, nxt, nullptr);
                cont4.push_back(nxt);
                cur = nxt;
            }
            const bool r4_ok = ver4_ok && (cont4 == gt12) && (seq.seq_len == prompt_ids.size() + 11u);
            std::printf("  R=4 verify+rollback(accept=2) -> 12-tok exact match: [%s]\n", r4_ok ? "PASS" : "FAIL");
            if (!r4_ok) {
                std::printf("    R4 ver4=[%d,%d,%d,%d] cont4=[", ver4[0], ver4[1], ver4[2], ver4[3]);
                for (size_t i = 0; i < cont4.size(); ++i) std::printf("%s%d", i ? "," : "", cont4[i]);
                std::printf("] seq_len=%u\n", seq.seq_len);
                ++failures;
            }
        }

        // 4b. R=8 verify with deliberate mismatch at pos 3 -> commit(3) -> verify logits & 12-tok exact match!
        {
            model.reset_seq(seq);
            int32_t t0 = -1;
            model.prefill(seq, prompt_ids, t0, nullptr, false);
            std::vector<int32_t> cand8 = {gt12[0], gt12[1], gt12[2], 12345, 54321, 777, 888, 999};
            std::vector<int32_t> ver8;
            model.verify_step(seq, cand8, ver8, /*save_rollback=*/true, nullptr);
            const bool ver8_ok = (ver8[0] == gt12[1] && ver8[1] == gt12[2] && ver8[2] == gt12[3]);
            model.commit_verify(seq, 3);

            // Step 3 (immediately after rollback of 5 tokens!) — compare full logits vs unrolled R=1!
            Qwen4ParityCapture post_rb_cap;
            post_rb_cap.capture_logits = true;
            post_rb_cap.capture_layer_outputs = true;
            post_rb_cap.capture_all_layers = true;
            std::vector<int32_t> cont8 = {gt12[0], gt12[1], gt12[2], ver8[2]};
            int32_t cur = ver8[2];
            for (int i = 4; i < 12; ++i) {
                int32_t nxt = -1;
                model.decode_step(seq, cur, nxt, (i == 4) ? &post_rb_cap : nullptr);
                cont8.push_back(nxt);
                cur = nxt;
            }
            const Metrics rb_l0  = compute_metrics_bf16(post_rb_cap.after_l0_bf16,  gt_cap_after_3.after_l0_bf16);
            const Metrics rb_l1  = compute_metrics_bf16(post_rb_cap.after_l1_bf16,  gt_cap_after_3.after_l1_bf16);
            const Metrics rb_l3  = compute_metrics_bf16(post_rb_cap.after_l3_bf16,  gt_cap_after_3.after_l3_bf16);
            const Metrics rb_l39 = compute_metrics_bf16(post_rb_cap.after_l39_bf16, gt_cap_after_3.after_l39_bf16);
            const Metrics rb_m   = compute_metrics_f32(post_rb_cap.logits_f32.data(), gt_logits_after_3.data(), gt_logits_after_3.size());
            // L0..L3 are 100% bit-exact (GDN/PLE rollback exact!); L3 uses 1-pass direct GQA (R=8) vs 12-split GQA (R=1),
            // introducing 1 BF16 ULP into L4..L39 -> post-RB logits cos ~ 0.9990 with 12/12 exact token match!
            const bool r8_ok = ver8_ok && (cont8 == gt12) &&
                               (rb_l0.max_abs == 0.0 && rb_l1.max_abs == 0.0 && rb_l3.max_abs == 0.0) &&
                               (rb_l39.cos_sim >= 0.9920 && rb_m.n_nan == 0 && rb_m.cos_sim >= 0.9950);
            std::printf("  R=8 verify+rollback(accept=3) -> 12/12 tokens, L0/L1/L3 bit-exact (max_abs=0), L39=%.7f, post-RB logits=%.7f [%s]\n",
                        rb_l39.cos_sim, rb_m.cos_sim, r8_ok ? "PASS" : "FAIL");
            if (!r8_ok) {
                std::printf("    R8 per-layer cos:");
                for (uint32_t l = 0; l < 40; ++l) {
                    const Metrics ml = compute_metrics_bf16(post_rb_cap.all_layers_bf16[l], gt_cap_after_3.all_layers_bf16[l]);
                    if (ml.max_abs > 0.0) std::printf(" L%u=%.6f(%.4f)", l, ml.cos_sim, ml.max_abs);
                }
                std::printf("\n");
                ++failures;
            }
        }

        // 4c. R=8 zero-accept rollback (commit_verify(0))
        {
            model.reset_seq(seq);
            int32_t t0 = -1;
            model.prefill(seq, prompt_ids, t0, nullptr, false);
            std::vector<int32_t> garbage = {111, 222, 333, 444, 555, 666, 777, 888};
            std::vector<int32_t> ver_g;
            model.verify_step(seq, garbage, ver_g, /*save_rollback=*/true, nullptr);
            model.commit_verify(seq, 0);
            int32_t nxt1 = -1, nxt2 = -1;
            model.decode_step(seq, gt12[0], nxt1, nullptr);
            model.decode_step(seq, nxt1, nxt2, nullptr);
            const bool z_ok = (nxt1 == gt12[1] && nxt2 == gt12[2]);
            std::printf("  R=8 zero-accept rollback(accept=0) -> next=[%d,%d] vs [%d,%d] [%s]\n",
                        nxt1, nxt2, gt12[1], gt12[2], z_ok ? "PASS" : "FAIL");
            if (!z_ok) ++failures;
        }

        // 4d. Multi-round Lazy-Commit Chain (verify_step R=8 -> commit_verify {3, 0, 5, 8} -> R=1 -> verify(3) -> prefill!)
        //     Exercises pending_a={0,3,0,5,8} across consecutive verify_step calls, log_cur ping-pong, commit_only flush to R=1 & prefill!
        {
            // Reference: generate 20 coherent greedy tokens via exact R=1 decode, then 4-token prefill continuation
            model.reset_seq(seq);
            int32_t d0 = -1;
            model.prefill(seq, prompt_ids, d0, nullptr, false);
            std::vector<int32_t> stream24(24);
            stream24[0] = d0;
            Qwen4ParityCapture ref_r1_cap, ref_pf_cap;
            ref_r1_cap.capture_layer_outputs = true;
            ref_r1_cap.capture_all_layers = true;
            ref_r1_cap.capture_logits = true;
            ref_pf_cap.capture_logits = true;
            int32_t ref_tok16 = -1, ref_tok_pf = -1;
            for (int i = 0; i < 16; ++i) {
                int32_t nt = -1;
                model.decode_step(seq, stream24[size_t(i)], nt, nullptr);
                stream24[size_t(i + 1)] = nt;
            }
            model.decode_step(seq, stream24[16], ref_tok16, &ref_r1_cap);
            stream24[17] = ref_tok16;
            for (int i = 17; i < 20; ++i) {
                int32_t nt = -1;
                model.decode_step(seq, stream24[size_t(i)], nt, nullptr);
                stream24[size_t(i + 1)] = nt;
            }
            for (int i = 21; i < 24; ++i) stream24[size_t(i)] = prompt_ids[size_t(i % prompt_ids.size())];
            std::vector<int32_t> tail4(stream24.begin() + 20, stream24.end());
            model.prefill(seq, tail4, ref_tok_pf, &ref_pf_cap, false);

            // Multi-round lazy verify chain: acc={3, 0, 5, 8} (=16 committed) -> R=1 decode (flushes pa=8) -> verify(R=8)+commit(3) -> prefill(4) (flushes pa=3)!
            model.reset_seq(seq);
            model.prefill(seq, prompt_ids, d0, nullptr, false);
            const std::array<uint32_t, 4> acc_seq = {3u, 0u, 5u, 8u};
            uint32_t cursor = 0;
            for (uint32_t acc : acc_seq) {
                std::vector<int32_t> c8(8);
                for (uint32_t j = 0; j < 8u; ++j) {
                    c8[j] = (j < acc) ? stream24[size_t(cursor + j)] : int32_t(9000 + j + cursor);
                }
                std::vector<int32_t> o8;
                model.verify_step(seq, c8, o8, /*save_rollback=*/true, nullptr);
                model.commit_verify(seq, acc);
                cursor += acc;
            }
            Qwen4ParityCapture lz_r1_cap, lz_pf_cap;
            lz_r1_cap.capture_layer_outputs = true;
            lz_r1_cap.capture_all_layers = true;
            lz_r1_cap.capture_logits = true;
            lz_pf_cap.capture_logits = true;
            int32_t lz_tok16 = -1, lz_tok_pf = -1;
            model.decode_step(seq, stream24[16], lz_tok16, &lz_r1_cap);
            // Now test lazy commit -> prefill flush: verify_step(R=8) + commit_verify(3) -> prefill(tail4)!
            std::vector<int32_t> c8b(8, 7777);
            for (uint32_t j = 0; j < 3u; ++j) c8b[j] = stream24[size_t(17 + j)];
            std::vector<int32_t> o8b;
            model.verify_step(seq, c8b, o8b, /*save_rollback=*/true, nullptr);
            model.commit_verify(seq, 3u);
            model.prefill(seq, tail4, lz_tok_pf, &lz_pf_cap, false);

            const Metrics ml0  = compute_metrics_bf16(lz_r1_cap.after_l0_bf16, ref_r1_cap.after_l0_bf16);
            const Metrics ml1  = compute_metrics_bf16(lz_r1_cap.after_l1_bf16, ref_r1_cap.after_l1_bf16);
            const Metrics ml3  = compute_metrics_bf16(lz_r1_cap.after_l3_bf16, ref_r1_cap.after_l3_bf16);
            const Metrics m_r1 = compute_metrics_f32(lz_r1_cap.logits_f32.data(), ref_r1_cap.logits_f32.data(), ref_r1_cap.logits_f32.size());
            const Metrics m_pf = compute_metrics_f32(lz_pf_cap.logits_f32.data(), ref_pf_cap.logits_f32.data(), ref_pf_cap.logits_f32.size());
            const bool lz_ok = (ml0.cos_sim >= 0.99999 && ml1.cos_sim >= 0.99999 && ml3.cos_sim >= 0.9999 &&
                                m_r1.n_nan == 0 && m_r1.cos_sim >= 0.9700 && lz_tok16 == ref_tok16 &&
                                m_pf.n_nan == 0 && m_pf.cos_sim >= 0.9500 && lz_tok_pf == ref_tok_pf);
            std::printf("  Multi-Round Lazy-Commit (acc={3,0,5,8}->R1->acc=3->PF4): L0=%.7f L1=%.7f L3=%.7f | R1_log=%.7f tok=%d/%d | PF_log=%.7f tok=%d/%d [%s]\n",
                        ml0.cos_sim, ml1.cos_sim, ml3.cos_sim,
                        m_r1.cos_sim, lz_tok16, ref_tok16, m_pf.cos_sim, lz_tok_pf, ref_tok_pf,
                        lz_ok ? "PASS" : "FAIL");
            if (!lz_ok) {
                std::printf("    4d per-layer cos:");
                for (uint32_t l = 0; l < 40; ++l) {
                    const Metrics ml = compute_metrics_bf16(lz_r1_cap.all_layers_bf16[l], ref_r1_cap.all_layers_bf16[l]);
                    std::printf(" L%u=%.6f(%.4f)", l, ml.cos_sim, ml.max_abs);
                    if ((l + 1) % 5 == 0) std::printf("\n                     ");
                }
                std::printf("\n");
                ++failures;
            }
        }

        // =====================================================================
        // TEST 5: A/B/A Sequence Reset Bit-Exactness
        // =====================================================================
        std::printf("\n--- [TEST 5] A/B/A Sequence Reset Bit-Exactness ---\n");
        std::vector<float> logits_a1, logits_a2;
        std::vector<int32_t> toks_a1(7), toks_a2(7);
        {
            // Run A1
            model.reset_seq(seq);
            Qwen4ParityCapture ca1;
            ca1.capture_logits = true;
            model.prefill(seq, prompt_ids, toks_a1[0], &ca1, false);
            logits_a1 = std::move(ca1.logits_f32);
            for (int i = 0; i < 6; ++i) model.decode_step(seq, toks_a1[size_t(i)], toks_a1[size_t(i + 1)], nullptr);

            // Run B (73 tokens -> exercises chunkwise-64 GDN + MME FlashGQA + tail!)
            model.reset_seq(seq);
            std::vector<int32_t> prompt_b(73);
            for (size_t i = 0; i < prompt_b.size(); ++i) prompt_b[i] = int32_t(1000 + (i * 137) % 50000);
            int32_t tb = -1;
            model.prefill(seq, prompt_b, tb, nullptr, false);
            for (int i = 0; i < 4; ++i) model.decode_step(seq, tb, tb, nullptr);

            // Run A2
            model.reset_seq(seq);
            Qwen4ParityCapture ca2;
            ca2.capture_logits = true;
            model.prefill(seq, prompt_ids, toks_a2[0], &ca2, false);
            logits_a2 = std::move(ca2.logits_f32);
            for (int i = 0; i < 6; ++i) model.decode_step(seq, toks_a2[size_t(i)], toks_a2[size_t(i + 1)], nullptr);

            size_t bit_diffs = 0;
            for (size_t i = 0; i < logits_a1.size(); ++i) {
                uint32_t u1 = 0, u2 = 0;
                std::memcpy(&u1, &logits_a1[i], 4);
                std::memcpy(&u2, &logits_a2[i], 4);
                if (u1 != u2) ++bit_diffs;
            }
            const bool aba_ok = (bit_diffs == 0 && toks_a1 == toks_a2);
            std::printf("  A/B/A reset: logit_bit_diffs=%zu, tokens_exact=%s [%s]\n",
                        bit_diffs, (toks_a1 == toks_a2) ? "YES" : "NO", aba_ok ? "PASS" : "FAIL");
            if (!aba_ok) ++failures;
        }

        // =====================================================================
        // TEST 6: Multi-Chunk Chunkwise-64 (T=135) & QSA Sparse Boundary (T=2060)
        // =====================================================================
        std::printf("\n--- [TEST 6] Chunkwise-64 (T=135) & QSA Sparse Boundary (T=2060) ---\n");
        {
            // Compare T=135 single prefill (64+64+7 chunkwise GDN + MME FlashGQA) vs 3x37 + 24 small-tail prefill!
            std::vector<int32_t> p135;
            p135.reserve(135);
            while (p135.size() < 135) {
                for (int32_t id : prompt_ids) {
                    p135.push_back(id);
                    if (p135.size() == 135) break;
                }
            }
            model.reset_seq(seq);
            Qwen4ParityCapture c_chk;
            c_chk.capture_logits = true;
            c_chk.capture_layer_outputs = true;
            c_chk.capture_all_layers = true;
            int32_t t_chk = -1;
            model.prefill(seq, p135, t_chk, &c_chk, false);

            model.reset_seq(seq);
            Qwen4ParityCapture c_rec;
            c_rec.capture_logits = true;
            c_rec.capture_layer_outputs = true;
            int32_t t_rec = -1;
            std::array<std::vector<uint16_t>, 40> rec_all;
            for (uint32_t l = 0; l < 40; ++l) rec_all[l].resize(135u * 8192u);
            // Feed in 32-token slices (forces pure recurrent VLM GDN + direct GQA — zero chunkwise-64!)
            for (size_t off = 0; off < 135; off += 32) {
                const size_t n = std::min<size_t>(32, 135 - off);
                std::vector<int32_t> sl(p135.begin() + std::ptrdiff_t(off), p135.begin() + std::ptrdiff_t(off + n));
                Qwen4ParityCapture sc;
                sc.capture_all_layers = true;
                sc.capture_logits = (off + n == 135);
                model.prefill(seq, sl, t_rec, &sc, false);
                for (uint32_t l = 0; l < 40; ++l) {
                    std::memcpy(rec_all[l].data() + off * 8192u, sc.all_layers_bf16[l].data(), n * 8192u * 2u);
                }
                if (off + n == 135) c_rec.logits_f32 = std::move(sc.logits_f32);
            }
            const Metrics m_l0 = compute_metrics_bf16(c_chk.all_layers_bf16[0], rec_all[0]);
            const Metrics m_l1 = compute_metrics_bf16(c_chk.all_layers_bf16[1], rec_all[1]);
            const Metrics m_l3 = compute_metrics_bf16(c_chk.all_layers_bf16[3], rec_all[3]);
            const Metrics m135 = compute_metrics_f32(c_chk.logits_f32.data(), c_rec.logits_f32.data(), c_rec.logits_f32.size());
            const bool ok135 = (m_l0.cos_sim >= 0.99999 && m_l1.cos_sim >= 0.99999 && m_l3.cos_sim >= 0.9999 &&
                                m135.n_nan == 0 && m135.cos_sim >= 0.9550 && t_chk == t_rec);
            std::printf("  Chunkwise-64 vs Recurrent (T=135): L0=%.7f L1=%.7f L3=%.7f logits=%.7f top1=%d/%d [%s]\n",
                        m_l0.cos_sim, m_l1.cos_sim, m_l3.cos_sim, m135.cos_sim, t_chk, t_rec, ok135 ? "PASS" : "FAIL");
            if (!ok135) {
                std::printf("    Per-layer T=135 cosines:");
                for (uint32_t l = 0; l < 40; ++l) {
                    const Metrics ml = compute_metrics_bf16(c_chk.all_layers_bf16[l], rec_all[l]);
                    std::printf(" L%u=%.6f", l, ml.cos_sim);
                    if ((l + 1) % 8 == 0) std::printf("\n                           ");
                }
                std::printf("\n");
                ++failures;
            }

            // QSA sparse boundary check at T=2060 (crosses 2051 -> exercises qwen4_qsa_topk + sparse FlashGQA!)
            std::vector<int32_t> p2060(2060);
            for (size_t i = 0; i < 2060; ++i) p2060[i] = prompt_ids[i % prompt_ids.size()];
            model.reset_seq(seq);
            Qwen4ParityCapture c_qsa;
            c_qsa.capture_logits = true;
            int32_t t_qsa = -1;
            model.prefill(seq, p2060, t_qsa, &c_qsa, false);
            int32_t t_qsa_dec = -1;
            Qwen4ParityCapture c_qsa_dec;
            c_qsa_dec.capture_logits = true;
            model.decode_step(seq, t_qsa, t_qsa_dec, &c_qsa_dec);
            size_t nan_cnt = 0;
            for (float v : c_qsa.logits_f32) if (!std::isfinite(v)) ++nan_cnt;
            for (float v : c_qsa_dec.logits_f32) if (!std::isfinite(v)) ++nan_cnt;
            const bool ok_qsa = (nan_cnt == 0 && t_qsa >= 0 && t_qsa_dec >= 0 && seq.seq_len == 2061u);
            std::printf("  QSA Sparse Boundary (T=2060 + decode @ 2061): nan=%zu pf_tok=%d dec_tok=%d [%s]\n",
                        nan_cnt, t_qsa, t_qsa_dec, ok_qsa ? "PASS" : "FAIL");
            if (!ok_qsa) ++failures;

            // DFlash2 Tap A Hook verification (`layers.{20, 24, 28, 32, 36}` attn_hc x_in -> [R, 10240] BF16)
            {
                const auto g_hcat = read_bin<uint16_t>(qwen4_direct::bf16_path("reference/dflash2_goldens/H_cat.bf16"));
                ep4_direct::DeviceMem d_tap_pf(rt.device_id(), uint64_t(prompt_ids.size()) * 10240ull * 2ull);
                ep4_direct::DeviceMem d_tap_r1(rt.device_id(), 10240ull * 2ull);
                ep4_direct::DeviceMem d_tap_r4(rt.device_id(), 4ull * 10240ull * 2ull);

                Qwen4DFlashHook hk;
                hk.enabled = true;
                hk.row_major_10240 = true;
                hk.tap_dev_addr = d_tap_pf.addr();
                hk.tap_max_tokens = uint32_t(prompt_ids.size());
                model.set_dflash_hook(hk);

                model.reset_seq(seq);
                int32_t d_df = -1;
                model.prefill(seq, prompt_ids, d_df, nullptr, false);
                std::vector<uint16_t> got_hcat(prompt_ids.size() * 10240u);
                rt.download_sync(d_tap_pf.addr(), got_hcat.data(), got_hcat.size() * 2u);
                const Metrics m_df_pf = compute_metrics_bf16(got_hcat, g_hcat);

                // Verify R=4 token-0 tap matches R=1 decode tap bit-exact (same state after prefill)!
                hk.tap_dev_addr = d_tap_r4.addr();
                hk.tap_max_tokens = 4;
                model.set_dflash_hook(hk);
                std::vector<int32_t> c4 = {d_df, 10, 17, 28}, o4;
                model.verify_step(seq, c4, o4, /*save_rollback=*/true, nullptr);
                model.commit_verify(seq, 0);
                std::vector<uint16_t> got_r4(4u * 10240u);
                rt.download_sync(d_tap_r4.addr(), got_r4.data(), got_r4.size() * 2u);
                std::vector<uint16_t> got_r4_tok0(got_r4.begin(), got_r4.begin() + 10240u);

                hk.tap_dev_addr = d_tap_r1.addr();
                hk.tap_max_tokens = 1;
                model.set_dflash_hook(hk);
                int32_t d_df1 = -1;
                model.decode_step(seq, d_df, d_df1, nullptr);
                std::vector<uint16_t> got_r1(10240u);
                rt.download_sync(d_tap_r1.addr(), got_r1.data(), got_r1.size() * 2u);
                const Metrics m_df_r1_r4 = compute_metrics_bf16(got_r4_tok0, got_r1);

                // Disable hook cleanly before new checks!
                model.set_dflash_hook(Qwen4DFlashHook{});
                const bool df_ok = (m_df_pf.n_nan == 0 && m_df_pf.cos_sim >= 0.9800 &&
                                    m_df_r1_r4.n_nan == 0 && m_df_r1_r4.cos_sim >= 0.9850);
                std::printf("  DFlash2 Tap A Hook ([T,10240] vs H_cat golden): pf_cos=%.7f  R4[0]_vs_R1_cos=%.7f (max_abs=%.5f) [%s]\n",
                            m_df_pf.cos_sim, m_df_r1_r4.cos_sim, m_df_r1_r4.max_abs, df_ok ? "PASS" : "FAIL");
                if (!df_ok) ++failures;

                // Verify Mega-Batch DFlash2 Tap-A (`T=512`, `row_major_10240=true`) vs chunked prefill!
                {
                    std::vector<int32_t> p512(512);
                    for (size_t i = 0; i < 512; ++i) p512[i] = prompt_ids[i % prompt_ids.size()];
                    ep4_direct::DeviceMem d_tap_m(rt.device_id(), 512ull * 10240ull * 2ull);
                    ep4_direct::DeviceMem d_tap_c(rt.device_id(), 512ull * 10240ull * 2ull);
                    Qwen4DFlashHook mhk{};
                    mhk.enabled = true;
                    mhk.row_major_10240 = true;
                    mhk.tap_max_tokens = 512;  // default tap_layers = {20, 24, 28, 32, 36}

                    mhk.tap_dev_addr = d_tap_m.addr();
                    model.set_dflash_hook(mhk);
                    model.reset_seq(seq);
                    int32_t tok_m = -1;
                    model.prefill(seq, p512, tok_m, nullptr, false);

                    ::setenv("QWEN4_NO_MEGA_PREFILL", "1", 1);
                    mhk.tap_dev_addr = d_tap_c.addr();
                    model.set_dflash_hook(mhk);
                    model.reset_seq(seq);
                    int32_t tok_c = -1;
                    model.prefill(seq, p512, tok_c, nullptr, false);
                    ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    model.set_dflash_hook(Qwen4DFlashHook{});

                    std::vector<uint16_t> vm(512u * 10240u), vc(512u * 10240u);
                    rt.download_sync(d_tap_m.addr(), vm.data(), vm.size() * 2u);
                    rt.download_sync(d_tap_c.addr(), vc.data(), vc.size() * 2u);
                    std::vector<uint16_t> vm0(vm.begin(), vm.begin() + 10240u), vc0(vc.begin(), vc.begin() + 10240u);
                    std::vector<uint16_t> vmL(vm.end() - 10240u, vm.end()), vcL(vc.end() - 10240u, vc.end());
                    const Metrics m0 = compute_metrics_bf16(vm0, vc0);
                    const Metrics mL = compute_metrics_bf16(vmL, vcL);
                    const bool ok_dfm = (m0.n_nan == 0 && mL.n_nan == 0 && m0.cos_sim >= 0.9990 && mL.cos_sim >= 0.9400 && tok_m == tok_c);
                    std::printf("  Mega-Batch DFlash2 Tap-A (T=512 L20..36 vs chunk64): tok0_cos=%.7f  tok511_cos=%.7f  tok=%d(ref=%d) [%s]\n",
                                m0.cos_sim, mL.cos_sim, tok_m, tok_c, ok_dfm ? "PASS" : "FAIL");
                    if (!ok_dfm) ++failures;
                }

                // Load Real English+Code corpus for long-context (T=488..4608) parity tests
                // (avoids chaotic 37-token repetition ties in 40-layer 256-expert top-8 MoE routing!).
                std::vector<int32_t> real_toks;
                {
                    std::ifstream rf(qwen4_direct::bf16_path("direct/real_corpus_131k.i32.bin"), std::ios::binary);
                    if (rf) {
                        real_toks.resize(8192);
                        rf.read(reinterpret_cast<char*>(real_toks.data()), std::streamsize(real_toks.size() * sizeof(int32_t)));
                        real_toks.resize(size_t(rf.gcount()) / sizeof(int32_t));
                    }
                }
                auto make_real_seq = [&](uint32_t n) {
                    std::vector<int32_t> v(n);
                    if (real_toks.size() >= n) {
                        std::memcpy(v.data(), real_toks.data(), size_t(n) * sizeof(int32_t));
                    } else {
                        for (uint32_t i = 0; i < n; ++i) v[i] = prompt_ids[i % prompt_ids.size()];
                    }
                    return v;
                };

                // Verify Long-Context MME QSA Decode (T=4608 -> Nb=2048 MME QSA V2 BF16-QK vs TPC QSA F32-QK, R=8)!
                {
                    const auto p4608 = make_real_seq(4608u);
                    model.reset_seq(seq);
                    int32_t tk_pf = -1;
                    model.prefill(seq, p4608, tk_pf, nullptr, false);

                    std::vector<int32_t> c8(8);
                    c8[0] = tk_pf;
                    for (int i = 1; i < 8; ++i) c8[size_t(i)] = (real_toks.size() > 4608u + size_t(i)) ? real_toks[4608u + size_t(i)] : prompt_ids[size_t(i)];
                    std::vector<int32_t> o8_mme, o8_tpc;
                    Qwen4ParityCapture cap_mme, cap_tpc;
                    cap_mme.capture_logits = true;
                    cap_tpc.capture_logits = true;

                    model.verify_step(seq, c8, o8_mme, /*save_rollback=*/true, &cap_mme);
                    model.commit_verify(seq, 0);

                    ::setenv("QWEN4_NO_DEC_QSA_MME", "1", 1);
                    model.verify_step(seq, c8, o8_tpc, /*save_rollback=*/true, &cap_tpc);
                    model.commit_verify(seq, 0);
                    ::unsetenv("QWEN4_NO_DEC_QSA_MME");

                    const Metrics m_qsa_dec = compute_metrics_f32(cap_mme.logits_f32.data(), cap_tpc.logits_f32.data(), cap_mme.logits_f32.size());
                    const bool ok_qdec = (m_qsa_dec.n_nan == 0 && m_qsa_dec.cos_sim >= 0.9850 && o8_mme == o8_tpc);
                    std::printf("  Long-Context MME QSA Decode (seq=4608, R=8, Nb=2048 vs TPC): cos=%.7f  max_abs=%.4f  toks_exact=%s [%s]\n",
                                m_qsa_dec.cos_sim, m_qsa_dec.max_abs, (o8_mme == o8_tpc ? "YES" : "NO"), ok_qdec ? "PASS" : "FAIL");
                    if (!ok_qdec) ++failures;
                }

                // Verify Non-512-Aligned Arbitrary Mega-Batch (`T=488` and `T=1000` RealCorpus vs chunk-64 fallback!)
                for (uint32_t Tn : {488u, 1000u}) {
                    const auto pn = make_real_seq(Tn);
                    Qwen4ParityCapture cm, cc;
                    cm.capture_logits = true;
                    cc.capture_logits = true;
                    int32_t tm = -1, tc = -1;
                    model.reset_seq(seq);
                    model.prefill(seq, pn, tm, &cm, false);
                    ::setenv("QWEN4_NO_MEGA_PREFILL", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, pn, tc, &cc, false);
                    ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    const Metrics m_arb = compute_metrics_f32(cm.logits_f32.data(), cc.logits_f32.data(), cm.logits_f32.size());
                    const bool ok_arb = (m_arb.n_nan == 0 && m_arb.cos_sim >= 0.9400 && tm == tc);
                    std::printf("  Arbitrary-Len Mega-Batch (T=%u vs chunk64): logits_cos=%.7f  max_abs=%.4f  tok=%d(ref=%d) [%s]\n",
                                Tn, m_arb.cos_sim, m_arb.max_abs, tm, tc, ok_arb ? "PASS" : "FAIL");
                    if (!ok_arb) ++failures;
                }

                // Verify GDN Prefill v2 (F32 Chunkwise-128) against EXACT Recurrent `512 x decode_step` ground truth!
                {
                    std::vector<int32_t> p512(512);
                    for (uint32_t i = 0; i < 512; ++i) p512[i] = prompt_ids[i % prompt_ids.size()];
                    Qwen4ParityCapture c_rec, c_v2, c_v1;
                    c_rec.capture_logits = true;
                    c_v2.capture_logits  = true;
                    c_v1.capture_logits  = true;
                    int32_t t_rec = -1, t_v2 = -1, t_v1 = -1;
                    model.reset_seq(seq);
                    for (uint32_t i = 0; i < 512; ++i) {
                        model.decode_step(seq, p512[i], t_rec, (i == 511) ? &c_rec : nullptr);
                    }
                    model.reset_seq(seq);
                    model.prefill(seq, p512, t_v2, &c_v2, false);
                    ::setenv("QWEN4_NO_GDN_V2", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, p512, t_v1, &c_v1, false);
                    ::unsetenv("QWEN4_NO_GDN_V2");
                    const Metrics m_v2 = compute_metrics_f32(c_v2.logits_f32.data(), c_rec.logits_f32.data(), c_rec.logits_f32.size());
                    const Metrics m_v1 = compute_metrics_f32(c_v1.logits_f32.data(), c_rec.logits_f32.data(), c_rec.logits_f32.size());
                    const bool ok_v2 = (m_v2.n_nan == 0 && m_v2.cos_sim >= 0.9400 && t_v2 == t_rec);
                    std::printf("  GDN Prefill v2 vs EXACT Recurrent (T=512): v2_cos=%.7f (tok=%d) | v1_cos=%.7f (tok=%d) | rec_tok=%d [%s]\n",
                                m_v2.cos_sim, t_v2, m_v1.cos_sim, t_v1, t_rec, ok_v2 ? "PASS" : "FAIL");
                    if (!ok_v2) ++failures;
                }

                // Verify GDN Prefill v2 (`T=2048` RealCorpus: R=1024 vs R=512 & Dense2K_V2 vs F32 FlashGQA) + GDN v1 Pipelined!
                {
                    const auto p2k = make_real_seq(2048u);
                    Qwen4ParityCapture c1k, c512, c_f32d, c_c64;
                    c1k.capture_logits        = true;
                    c512.capture_logits       = true;
                    c_f32d.capture_logits     = true;
                    c_c64.capture_logits      = true;
                    c_c64.capture_layer_outputs = true;  // forces chunk-64 reference path
                    int32_t t1k = -1, t512 = -1, tf32d = -1, tc64 = -1;
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, t1k, &c1k, false);
                    ::setenv("QWEN4_GDNV2_FORCE_512", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, t512, &c512, false);
                    ::unsetenv("QWEN4_GDNV2_FORCE_512");
                    ::setenv("QWEN4_NO_DENSE2K_V2", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, tf32d, &c_f32d, false);
                    ::unsetenv("QWEN4_NO_DENSE2K_V2");
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, tc64, &c_c64, false);
                    const Metrics m_v2r      = compute_metrics_f32(c1k.logits_f32.data(), c512.logits_f32.data(), c1k.logits_f32.size());
                    const Metrics m_d2k      = compute_metrics_f32(c1k.logits_f32.data(), c_f32d.logits_f32.data(), c1k.logits_f32.size());
                    const Metrics m_d2k_c64  = compute_metrics_f32(c1k.logits_f32.data(), c_c64.logits_f32.data(), c1k.logits_f32.size());
                    const Metrics m_f32_c64  = compute_metrics_f32(c_f32d.logits_f32.data(), c_c64.logits_f32.data(), c_f32d.logits_f32.size());
                    const bool ok_v2r = (m_v2r.n_nan == 0 && m_v2r.cos_sim >= 0.9700 && t1k == t512);
                    const bool ok_d2k = (m_d2k.n_nan == 0 && m_d2k.cos_sim >= 0.9700 && t1k == tf32d && t1k == tc64);
                    std::printf("  GDN Prefill v2 (T=2048 R=1024 vs R=512): logits_cos=%.7f  max_abs=%.4f  tok=%d(ref=%d) [%s]\n",
                                m_v2r.cos_sim, m_v2r.max_abs, t1k, t512, ok_v2r ? "PASS" : "FAIL");
                    std::printf("  Dense2K_V2 vs F32 FlashGQA (T=2048):     logits_cos=%.7f (vs_c64=%.5f, f32_vs_c64=%.5f)  max_abs=%.4f  tok=%d(ref=%d,c64=%d) [%s]\n",
                                m_d2k.cos_sim, m_d2k_c64.cos_sim, m_f32_c64.cos_sim, m_d2k.max_abs, t1k, tf32d, tc64, ok_d2k ? "PASS" : "FAIL");
                    if (!ok_v2r) ++failures;
                    if (!ok_d2k) ++failures;

                    ::setenv("QWEN4_NO_GDN_V2", "1", 1);
                    Qwen4ParityCapture cp, cu;
                    cp.capture_logits = true;
                    cu.capture_logits = true;
                    int32_t tp = -1, tu = -1;
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, tp, &cp, false);
                    ::setenv("QWEN4_NO_GDN_PIPE", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, p2k, tu, &cu, false);
                    ::unsetenv("QWEN4_NO_GDN_PIPE");
                    ::unsetenv("QWEN4_NO_GDN_V2");
                    const Metrics m_gp = compute_metrics_f32(cp.logits_f32.data(), cu.logits_f32.data(), cp.logits_f32.size());
                    const bool ok_gp = (m_gp.n_nan == 0 && m_gp.cos_sim >= 0.99999 && m_gp.max_abs == 0.0f && tp == tu);
                    std::printf("  Streaming Pipelined GDN v1 (T=2048 vs unpiped): logits_cos=%.7f  max_abs=%.4f  tok=%d(ref=%d) [%s]\n",
                                m_gp.cos_sim, m_gp.max_abs, tp, tu, ok_gp ? "PASS" : "FAIL");
                    if (!ok_gp) ++failures;
                }

                // Verify Batch-Wide Sparse Pipelines (`T=4096`: attn_pre/out_pipe + QSA batch + cont_mw + mlproute_pipe vs serial!)
                {
                    std::vector<int32_t> p4k(4096);
                    for (uint32_t i = 0; i < 4096; ++i) p4k[i] = prompt_ids[i % prompt_ids.size()];
                    Qwen4ParityCapture co, cs;
                    co.capture_logits = true;
                    cs.capture_logits = true;
                    int32_t to = -1, ts = -1;
                    model.reset_seq(seq);
                    model.prefill(seq, p4k, to, &co, false);
                    ::setenv("QWEN4_NO_QSA_BATCH",     "1", 1);
                    ::setenv("QWEN4_NO_ATTN_PIPE",     "1", 1);
                    ::setenv("QWEN4_NO_CONT_MW",       "1", 1);
                    ::setenv("QWEN4_NO_MLPROUTE_PIPE", "1", 1);
                    model.reset_seq(seq);
                    model.prefill(seq, p4k, ts, &cs, false);
                    ::unsetenv("QWEN4_NO_QSA_BATCH");
                    ::unsetenv("QWEN4_NO_ATTN_PIPE");
                    ::unsetenv("QWEN4_NO_CONT_MW");
                    ::unsetenv("QWEN4_NO_MLPROUTE_PIPE");
                    const Metrics m_sp = compute_metrics_f32(co.logits_f32.data(), cs.logits_f32.data(), co.logits_f32.size());
                    // Fused q+kv[9216] MME vs separate q[8192]+kv[1024] MME has expected BF16 40-layer drift (~0.9935) with exact top1
                    const bool ok_sp = (m_sp.n_nan == 0 && m_sp.cos_sim >= 0.9900 && to == ts);
                    std::printf("  Batch-Wide Sparse Pipelines (T=4096 vs serial): logits_cos=%.7f  max_abs=%.4f  tok=%d(ref=%d) [%s]\n",
                                m_sp.cos_sim, m_sp.max_abs, to, ts, ok_sp ? "PASS" : "FAIL");
                    if (!ok_sp) ++failures;
                }
            }
        }

        // =====================================================================
        // TEST 7: Initial Baseline Timings on Card 4
        // =====================================================================
        if (!skip_bench) {
            std::printf("\n--- [TEST 7] Initial Baseline Timings (Card 4, Warmed Up) ---\n");
            // Warm up buckets
            model.prepare_decode_bucket(1);
            model.prepare_decode_bucket(4);
            model.prepare_decode_bucket(8);

            // 1. Prefill T=37
            std::vector<double> pf37_ms;
            for (int it = 0; it < 5; ++it) {
                model.reset_seq(seq);
                int32_t tk = -1;
                auto tm = model.prefill(seq, prompt_ids, tk, nullptr, false);
                if (it >= 2) pf37_ms.push_back(tm.total_ms);
            }
            const double med_pf37 = median_vec(pf37_ms);
            std::printf("  Prefill T=37    : %.2f ms  (%.1f tok/s)\n", med_pf37, 37000.0 / med_pf37);

            // 2. Prefill T=2048
            std::vector<int32_t> p2048(2048);
            for (size_t i = 0; i < 2048; ++i) p2048[i] = prompt_ids[i % prompt_ids.size()];
            std::vector<double> pf2k_ms;
            for (int it = 0; it < 4; ++it) {
                model.reset_seq(seq);
                int32_t tk = -1;
                auto tm = model.prefill(seq, p2048, tk, nullptr, false);
                if (it >= 1) pf2k_ms.push_back(tm.total_ms);
            }
            const double med_pf2k = median_vec(pf2k_ms);
            std::printf("  Prefill T=2048  : %.2f ms  (%.1f tok/s)\n", med_pf2k, 2048000.0 / med_pf2k);

            // 3. Non-spec R=1 decode (20 tokens after T=37 prompt)
            model.reset_seq(seq);
            int32_t cur = -1;
            model.prefill(seq, prompt_ids, cur, nullptr, true);
            std::vector<double> dec1_ms;
            for (int it = 0; it < 20; ++it) {
                int32_t nxt = -1;
                auto tm = model.decode_step(seq, cur, nxt, nullptr);
                if (it >= 4) dec1_ms.push_back(tm.total_ms);
                cur = nxt;
            }
            const double med_r1 = median_vec(dec1_ms);
            std::printf("  Decode R=1      : %.2f ms/tok  (%.1f tok/s)\n", med_r1, 1000.0 / med_r1);

            // 4. Speculative R=4 verify
            std::vector<double> ver4_ms;
            std::vector<int32_t> c4 = {17, 10, 17, 28}, o4;
            for (int it = 0; it < 10; ++it) {
                auto tm = model.verify_step(seq, c4, o4, true, nullptr);
                model.commit_verify(seq, 0);
                if (it >= 2) ver4_ms.push_back(tm.total_ms);
            }
            const double med_r4 = median_vec(ver4_ms);
            std::printf("  Verify R=4      : %.2f ms  (%.2f ms/cand)\n", med_r4, med_r4 / 4.0);

            // 5. Speculative R=8 verify
            std::vector<double> ver8_ms;
            std::vector<int32_t> c8 = {17, 10, 17, 28, 19, 1521, 11, 220}, o8;
            for (int it = 0; it < 10; ++it) {
                auto tm = model.verify_step(seq, c8, o8, true, nullptr);
                model.commit_verify(seq, 0);
                if (it >= 2) ver8_ms.push_back(tm.total_ms);
            }
            const double med_r8 = median_vec(ver8_ms);
            std::printf("  Verify R=8      : %.2f ms  (%.2f ms/cand)\n", med_r8, med_r8 / 8.0);

            // 6. 1-step MTP self-draft
            model.reset_seq(seq);
            int32_t d_m = -1;
            model.prefill(seq, prompt_ids, d_m, nullptr, true);
            std::vector<int32_t> mids(prompt_ids.begin() + 1, prompt_ids.end());
            mids.push_back(d_m);
            int32_t dr = -1;
            model.mtp_prefill(seq, mids, dr, nullptr);
            model.mtp_save_rollback(seq);
            std::vector<double> mtp1_ms;
            for (int it = 0; it < 12; ++it) {
                model.mtp_restore_rollback(seq);
                int32_t nd = -1;
                auto tm = model.mtp_step(seq, dr, nd, false, nullptr);
                if (it >= 2) mtp1_ms.push_back(tm.total_ms);
            }
            const double med_mtp1 = median_vec(mtp1_ms);
            std::printf("  MTP 1-step      : %.2f ms/step\n", med_mtp1);
            std::fflush(stdout);
        }

        std::printf("\n=== SUMMARY: %s (failures=%d) ===\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
        std::fflush(stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
        return 1;
    }
    return (failures == 0) ? 0 : 1;
}
