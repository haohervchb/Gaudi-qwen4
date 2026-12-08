// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Qwen4-35B-A3B DFlash2 Hardware Parity & Latency Benchmark on Gaudi2 Card 6 (module_id=6, NUMA 1).
#include "dflash2_drafter.hpp"
#include "qwen4_paths.hpp"
#include "direct_runtime.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

constexpr int kModuleId = 6;  // STRICTLY Card 6 (0000:b3:00.0, NUMA 1)!
const std::string kScalCfg   = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kQwen4Pack = qwen4_direct::pack_path("qwen4_bf16.ep4w");
const std::string kGoldenDir = qwen4_direct::bf16_path("reference/dflash2_goldens");

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open golden file: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || (size_t(sz) % sizeof(T)) != 0) {
        throw std::runtime_error("Bad file size for " + path);
    }
    ifs.seekg(0);
    std::vector<T> out(size_t(sz) / sizeof(T));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Short read on " + path);
    }
    return out;
}

struct DiffMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
};

DiffMetrics compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare_bf16 size mismatch");
    double max_a = 0.0, sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = bf16_to_f32(got[i]);
        const double r = bf16_to_f32(ref[i]);
        const double d = std::abs(g - r);
        if (d > max_a) max_a = d;
        sq_err += (g - r) * (g - r);
        sq_ref += r * r;
        sq_got += g * g;
        dot += g * r;
    }
    DiffMetrics m;
    m.max_abs = max_a;
    m.rel_l2 = std::sqrt(sq_err) / std::max(std::sqrt(sq_ref), 1e-12);
    m.cos_sim = dot / std::max(std::sqrt(sq_got * sq_ref), 1e-12);
    return m;
}

DiffMetrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare_f32 size mismatch");
    double max_a = 0.0, sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i];
        const double r = ref[i];
        const double d = std::abs(g - r);
        if (d > max_a) max_a = d;
        sq_err += (g - r) * (g - r);
        sq_ref += r * r;
        sq_got += g * g;
        dot += g * r;
    }
    DiffMetrics m;
    m.max_abs = max_a;
    m.rel_l2 = std::sqrt(sq_err) / std::max(std::sqrt(sq_ref), 1e-12);
    m.cos_sim = dot / std::max(std::sqrt(sq_got * sq_ref), 1e-12);
    return m;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, size_t(std::floor(p * double(v.size() - 1))));
    return v[idx];
}

}  // namespace

int main(int argc, char** argv) {
    bool do_profile = false;
    bool use_host_code = true;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--profile") do_profile = true;
        if (std::string(argv[i]) == "--hbm-ecb") use_host_code = false;
        if (std::string(argv[i]) == "--host-code") use_host_code = true;
    }
    try {
        // ---- Strict Hardware Isolation Guard: ONLY Card 6 (NUMA 1)! ----
        assert_allowed_module_id(kModuleId);
        ModuleFileLock mod_lock(kModuleId);
        std::printf("=== DFlash2 Direct-SCAL Hardware Parity & Speed Test (Gaudi2 module_id=%d, NUMA %d) ===\n",
                    kModuleId, module_to_numa(kModuleId));
        std::fflush(stdout);

        DeviceSession session(kScalCfg, kModuleId);
        DirectRuntime rt(session.id());

        // ---- Borrow Qwen4's lm_head (HBM) and embed_tokens (host mmap, 0 HBM) ----
        Ep4wLoader q4_pack(kQwen4Pack, false);
        const auto* lm_e = q4_pack.find_entry("lm_head");
        const auto* emb_e = q4_pack.find_entry("embed_tokens");
        if (!lm_e || !emb_e) throw std::runtime_error("Missing lm_head or embed_tokens in qwen4_bf16.ep4w");
        const uint16_t* embed_host = static_cast<const uint16_t*>(q4_pack.host_ptr("embed_tokens"));

        DeviceMem lm_head_hbm(session.id(), lm_e->nbytes);
        {
            const auto t0 = std::chrono::steady_clock::now();
            constexpr uint64_t kChunk = 64ull * 1024ull * 1024ull;
            HostMem stg(session.id(), std::min(kChunk, lm_e->nbytes));
            const uint8_t* src = static_cast<const uint8_t*>(q4_pack.host_ptr("lm_head"));
            for (uint64_t off = 0; off < lm_e->nbytes; off += kChunk) {
                const uint64_t n = std::min(kChunk, lm_e->nbytes - off);
                std::memcpy(stg.data(), src + off, n);
                rt.upload_pinned_sync(stg, lm_head_hbm.addr() + off, n);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[SETUP] Uploaded shared lm_head (%.2f MiB) in %.1f ms (embed_tokens on host mmap, 0 HBM)\n",
                        double(lm_e->nbytes) / (1024.0 * 1024.0), ms);
        }

        // ---- Init DFlash2Drafter ----
        DFlash2Drafter drafter;
        DFlash2InitOpts opts;
        opts.use_host_code = use_host_code;
        drafter.init(rt, lm_head_hbm.addr(), embed_host, opts);
        std::printf("[SETUP] ECB mode: %s\n", drafter.draft_plan_is_host_code() ? "host_code (PCIe)" : "HBM-ECB + pin_shadow()");

        // =====================================================================
        // PART 1: Full Golden Parity Verification against CPU Reference
        // =====================================================================
        std::printf("\n--- [PART 1] Hardware Parity vs CPU Reference Goldens (L=37, Tap A) ---\n");
        const auto g_h_cat     = read_bin<uint16_t>(kGoldenDir + "/H_cat.bf16");
        const auto g_c_ctx     = read_bin<uint16_t>(kGoldenDir + "/C_ctx.bf16");
        const auto g_l0_ctx_k  = read_bin<uint16_t>(kGoldenDir + "/l0_ctx_k.bf16");
        const auto g_l0_ctx_v  = read_bin<uint16_t>(kGoldenDir + "/l0_ctx_v.bf16");
        const auto g_blk_ids   = read_bin<int32_t>(kGoldenDir + "/anchor_and_mask.i32");
        const auto g_h_final7  = read_bin<uint16_t>(kGoldenDir + "/h_final7.bf16");
        const auto g_top16_v   = read_bin<float>(kGoldenDir + "/top16_vals.f32");
        const auto g_top16_i   = read_bin<int32_t>(kGoldenDir + "/top16_idx.i32");
        const auto g_z_proj    = read_bin<uint16_t>(kGoldenDir + "/z_proj.bf16");
        const auto g_draft7    = read_bin<int32_t>(kGoldenDir + "/draft_toks.i32");

        const int L = int(g_h_cat.size() / DFlash2Dims::kTapCatH);
        const int32_t anchor_tok = g_blk_ids[0];
        std::printf("  Golden prompt L=%d, anchor_tok=%d\n", L, anchor_tok);

        DeviceMem h_cat_hbm(session.id(), g_h_cat.size() * sizeof(uint16_t));
        rt.upload_sync(g_h_cat.data(), h_cat_hbm.addr(), g_h_cat.size() * sizeof(uint16_t));

        // Ingest in 2 explicit chunks (32 + 5 = 37) so we can verify ALL 37 rows of C_ctx!
        std::vector<uint16_t> dev_c_ctx(size_t(L) * DFlash2Dims::kH);
        const double ing1_ms = drafter.ingest_context(h_cat_hbm.addr(), 0, 32);
        rt.download_sync(drafter.ctx_c_norm_addr(), dev_c_ctx.data(), 32ull * DFlash2Dims::kH * 2ull);
        const double ing2_ms = drafter.ingest_context(
            h_cat_hbm.addr() + 32ull * DFlash2Dims::kTapCatH * 2ull, 32, L - 32);
        rt.download_sync(drafter.ctx_c_norm_addr(),
                         dev_c_ctx.data() + 32ull * DFlash2Dims::kH,
                         uint64_t(L - 32) * DFlash2Dims::kH * 2ull);

        const auto m_c_ctx = compare_bf16(dev_c_ctx, g_c_ctx);
        std::printf("  [CHECK] C_ctx [37, 2048]     : max_abs=%.4e  rel_L2=%.4e  cos=%.6f  (ingest=%.3f+%.3f ms)\n",
                    m_c_ctx.max_abs, m_c_ctx.rel_l2, m_c_ctx.cos_sim, ing1_ms, ing2_ms);

        // Verify Layer-0 context K and V in ring KV cache (layout [Hkv=2, kv_cap, D=128] -> compare against [L, 2, 128])
        {
            const uint32_t cap = drafter.kv_cap();
            std::vector<uint16_t> k_raw(2ull * cap * 128), v_raw(2ull * cap * 128);
            rt.download_sync(drafter.k_cache_addr(0), k_raw.data(), k_raw.size() * 2ull);
            rt.download_sync(drafter.v_cache_addr(0), v_raw.data(), v_raw.size() * 2ull);
            std::vector<uint16_t> k_dev(size_t(L) * 2 * 128), v_dev(size_t(L) * 2 * 128);
            for (int t = 0; t < L; ++t) {
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(&k_dev[(size_t(t) * 2 + h) * 128], &k_raw[(size_t(h) * cap + t) * 128], 256);
                    std::memcpy(&v_dev[(size_t(t) * 2 + h) * 128], &v_raw[(size_t(h) * cap + t) * 128], 256);
                }
            }
            const auto mk = compare_bf16(k_dev, g_l0_ctx_k);
            const auto mv = compare_bf16(v_dev, g_l0_ctx_v);
            std::printf("  [CHECK] l0_ctx_k [37,2,128]  : max_abs=%.4e  rel_L2=%.4e  cos=%.6f\n",
                        mk.max_abs, mk.rel_l2, mk.cos_sim);
            std::printf("  [CHECK] l0_ctx_v [37,2,128]  : max_abs=%.4e  rel_L2=%.4e  cos=%.6f\n",
                        mv.max_abs, mv.rel_l2, mv.cos_sim);
        }

        // Run draft_block with BOTH ForceDirect (1-pass) and ForceSplit (24-TPC Split-KV), plus fused ingest_and_draft!
        auto verify_golden_mode = [&](const char* label, DFlash2AttnMode mode, bool via_fused_ingest) -> int {
            drafter.set_attn_mode(mode);
            int32_t dev_draft7[7] = {};
            DFlash2DraftStats st{};
            if (via_fused_ingest) {
                drafter.ingest_and_draft(h_cat_hbm.addr() + 32ull * DFlash2Dims::kTapCatH * 2ull,
                                         32, L - 32, anchor_tok, dev_draft7, 0.0f, 1.0f, nullptr, &st);
            } else {
                drafter.draft_block(anchor_tok, L, dev_draft7, 0.0f, 1.0f, nullptr, &st);
            }

            std::vector<uint16_t> dev_h_final7(7ull * DFlash2Dims::kH);
            rt.download_sync(drafter.h_final7_addr(), dev_h_final7.data(), dev_h_final7.size() * 2ull);
            const auto m_h7 = compare_bf16(dev_h_final7, g_h_final7);

            std::vector<uint16_t> dev_z(drafter.host_z_proj(), drafter.host_z_proj() + 7 * 256);
            const auto m_z = compare_bf16(dev_z, g_z_proj);

            std::vector<float> dev_t16v(drafter.host_top16_vals(), drafter.host_top16_vals() + 7 * 16);
            std::vector<int32_t> dev_t16i(drafter.host_top16_idx(), drafter.host_top16_idx() + 7 * 16);
            const auto m_t16v = compare_f32(dev_t16v, g_top16_v);

            int top1_exact = 0, top16_exact_slot = 0, top16_set_overlap = 0;
            for (int e = 0; e < 7; ++e) {
                if (dev_t16i[e * 16] == g_top16_i[e * 16]) ++top1_exact;
                std::unordered_set<int32_t> gset;
                for (int k = 0; k < 16; ++k) {
                    gset.insert(g_top16_i[e * 16 + k]);
                    if (dev_t16i[e * 16 + k] == g_top16_i[e * 16 + k]) ++top16_exact_slot;
                }
                for (int k = 0; k < 16; ++k) {
                    if (gset.count(dev_t16i[e * 16 + k])) ++top16_set_overlap;
                }
            }
            int draft_exact = 0;
            for (int e = 0; e < 7; ++e) {
                if (dev_draft7[e] == g_draft7[e]) ++draft_exact;
            }

            std::printf("  [CHECK %-16s] h7_cos=%.6f(rel=%.2e)  z_cos=%.6f(rel=%.2e)  t16v_cos=%.6f  top1=%d/7  draft=%d/7  (tot=%.3f ms, dev=%.3f, dl=%.1fus, sel=%.1fus)\n",
                        label, m_h7.cos_sim, m_h7.rel_l2, m_z.cos_sim, m_z.rel_l2, m_t16v.cos_sim,
                        top1_exact, draft_exact, st.total_ms, st.device_ms, st.download_us, st.selector_us);
            if (!via_fused_ingest && mode == DFlash2AttnMode::ForceDirect) {
                std::printf("          top16_i: exact_slot=%d/112  set_overlap=%d/112\n", top16_exact_slot, top16_set_overlap);
                std::printf("          GPU = [%d, %d, %d, %d, %d, %d, %d]\n",
                            dev_draft7[0], dev_draft7[1], dev_draft7[2], dev_draft7[3],
                            dev_draft7[4], dev_draft7[5], dev_draft7[6]);
                std::printf("          CPU = [%d, %d, %d, %d, %d, %d, %d]\n",
                            g_draft7[0], g_draft7[1], g_draft7[2], g_draft7[3],
                            g_draft7[4], g_draft7[5], g_draft7[6]);
            }
            if (m_h7.rel_l2 > 0.02 || m_z.rel_l2 > 0.02 || draft_exact != 7) {
                std::fprintf(stderr, "PARITY FAILURE (%s): h7_rel=%.4e z_rel=%.4e draft=%d/7\n",
                             label, m_h7.rel_l2, m_z.rel_l2, draft_exact);
                return 2;
            }
            return 0;
        };

        if (m_c_ctx.rel_l2 > 0.01) {
            std::fprintf(stderr, "PARITY FAILURE: C_ctx_rel=%.4e\n", m_c_ctx.rel_l2);
            return 2;
        }
        if (verify_golden_mode("1-plan Direct",   DFlash2AttnMode::ForceDirect, false) != 0) return 2;
        if (verify_golden_mode("1-plan Split-KV", DFlash2AttnMode::ForceSplit,  false) != 0) return 2;
        if (verify_golden_mode("1-plan MME-Q8",   DFlash2AttnMode::ForceMme,    false) != 0) return 2;
        if (verify_golden_mode("Fused ing+draft", DFlash2AttnMode::ForceDirect, true)  != 0) return 2;
        drafter.set_attn_mode(DFlash2AttnMode::Auto);

        // Sanity-test temperature sampling mode (T=1.0, top_p=0.95)
        {
            int32_t samp7[7] = {};
            uint64_t rng = 42ull;
            drafter.draft_block(anchor_tok, L, samp7, 1.0f, 0.95f, &rng);
            int valid_in_top16 = 0;
            for (int e = 0; e < 7; ++e) {
                for (int k = 0; k < 16; ++k) {
                    if (samp7[e] == drafter.host_top16_idx()[e * 16 + k]) { ++valid_in_top16; break; }
                }
            }
            std::printf("  [CHECK] T=1.0 top_p=0.95     : %d/7 sampled within top-16 -> [%d,%d,%d,%d,%d,%d,%d]\n",
                        valid_in_top16, samp7[0], samp7[1], samp7[2], samp7[3], samp7[4], samp7[5], samp7[6]);
            if (valid_in_top16 != 7) throw std::runtime_error("Sampling produced token outside top-16!");
        }
        std::printf("  >>> GOLDEN PARITY VERDICT: PASS (7/7 EXACT DRAFT TOKENS across Direct, Split-KV & Fused ingest_and_draft!) <<<\n");

        // =====================================================================
        // PART 2: Long-Context Split-KV vs Direct Parity + Steady-State Benchmark
        // =====================================================================
        std::printf("\n--- [PART 2] Long-Context Split-KV Parity & Steady-State Latency Benchmark (Card 6, NUMA 1) ---\n");
        constexpr int kMaxBenchCtx = 2048;
        DeviceMem bench_h_cat(session.id(), uint64_t(kMaxBenchCtx) * DFlash2Dims::kTapCatH * 2ull);
        {
            // Fill synthetic H_cat by repeating golden H_cat rows (realistic distribution!)
            std::vector<uint16_t> synth(size_t(kMaxBenchCtx) * DFlash2Dims::kTapCatH);
            for (int r = 0; r < kMaxBenchCtx; ++r) {
                const int src_r = r % L;
                std::memcpy(&synth[size_t(r) * DFlash2Dims::kTapCatH],
                            &g_h_cat[size_t(src_r) * DFlash2Dims::kTapCatH],
                            DFlash2Dims::kTapCatH * sizeof(uint16_t));
            }
            rt.upload_sync(synth.data(), bench_h_cat.addr(), synth.size() * 2ull);
        }

        // Verify Split-KV AND MME-Q8 match Direct at ctx=512, 2048, 4100 (ring wrap), 202048 (pos=200K!), and 262144 (256K!)
        struct CtxCheck { int pos_start; int n_ing; int draft_pos; };
        const std::vector<CtxCheck> ctx_checks = {
            {0,      512,  512},
            {0,      2048, 2048},
            {0,      4100, 4100},
            {200000, 2048, 202048},
            {260096, 2048, 262144},
        };
        for (const auto& cc : ctx_checks) {
            drafter.reset();
            double ing_ms = 0.0;
            for (int off = 0; off < cc.n_ing; off += kMaxBenchCtx) {
                int chunk = std::min(kMaxBenchCtx, cc.n_ing - off);
                ing_ms += drafter.ingest_context(bench_h_cat.addr(), cc.pos_start + off, chunk);
            }
            const int ctx = cc.draft_pos;

            int32_t d_dir[7] = {}, d_sp[7] = {}, d_mme[7] = {};
            std::vector<uint16_t> h_dir(7ull * DFlash2Dims::kH), h_sp(7ull * DFlash2Dims::kH), h_mme(7ull * DFlash2Dims::kH);

            drafter.set_attn_mode(DFlash2AttnMode::ForceDirect);
            drafter.draft_block(anchor_tok, ctx, d_dir);
            rt.download_sync(drafter.h_final7_addr(), h_dir.data(), h_dir.size() * 2ull);
            std::vector<uint16_t> z_dir(drafter.host_z_proj(), drafter.host_z_proj() + 7 * 256);
            std::vector<float> v_dir(drafter.host_top16_vals(), drafter.host_top16_vals() + 7 * 16);

            drafter.set_attn_mode(DFlash2AttnMode::ForceSplit);
            drafter.draft_block(anchor_tok, ctx, d_sp);
            rt.download_sync(drafter.h_final7_addr(), h_sp.data(), h_sp.size() * 2ull);
            std::vector<uint16_t> z_sp(drafter.host_z_proj(), drafter.host_z_proj() + 7 * 256);
            std::vector<float> v_sp(drafter.host_top16_vals(), drafter.host_top16_vals() + 7 * 16);

            drafter.set_attn_mode(DFlash2AttnMode::ForceMme);
            drafter.draft_block(anchor_tok, ctx, d_mme);
            rt.download_sync(drafter.h_final7_addr(), h_mme.data(), h_mme.size() * 2ull);
            std::vector<uint16_t> z_mme(drafter.host_z_proj(), drafter.host_z_proj() + 7 * 256);
            std::vector<float> v_mme(drafter.host_top16_vals(), drafter.host_top16_vals() + 7 * 16);

            const auto mh = compare_bf16(h_sp, h_dir);
            const auto mz = compare_bf16(z_sp, z_dir);
            const auto mv = compare_f32(v_sp, v_dir);
            int tok_eq = 0;
            for (int e = 0; e < 7; ++e) if (d_sp[e] == d_dir[e]) ++tok_eq;
            std::printf("  [SPLIT vs DIRECT pos=%-6d] h7_cos=%.6f(rel=%.2e)  z_cos=%.6f  t16v_cos=%.6f  toks=%d/7  (ing=%.3f ms)\n",
                        ctx, mh.cos_sim, mh.rel_l2, mz.cos_sim, mv.cos_sim, tok_eq, ing_ms);

            const auto mh_m = compare_bf16(h_mme, h_dir);
            const auto mz_m = compare_bf16(z_mme, z_dir);
            const auto mv_m = compare_f32(v_mme, v_dir);
            int tok_eq_m = 0;
            for (int e = 0; e < 7; ++e) if (d_mme[e] == d_dir[e]) ++tok_eq_m;
            std::printf("  [MME   vs DIRECT pos=%-6d] h7_cos=%.6f(rel=%.2e)  z_cos=%.6f  t16v_cos=%.6f  toks=%d/7\n",
                        ctx, mh_m.cos_sim, mh_m.rel_l2, mz_m.cos_sim, mv_m.cos_sim, tok_eq_m);

            if (mh.rel_l2 > 0.015 || (cc.n_ing <= 2048 && tok_eq < 7) || mh_m.rel_l2 > 0.01 || tok_eq_m < 7) {
                std::fprintf(stderr, "LONG-CTX PARITY FAILURE at pos=%d: sp_rel=%.4e(%d/7) mme_rel=%.4e(%d/7)\n",
                             ctx, mh.rel_l2, tok_eq, mh_m.rel_l2, tok_eq_m);
                return 2;
            }
        }
        // Benchmark ingest_context(2048) & ingest_context(2000) steady-state!
        for (int n_ing : {512, 1024, 2000, 2048}) {
            for (int w = 0; w < 3; ++w) (void)drafter.ingest_context(bench_h_cat.addr(), 200000, n_ing);
            std::vector<double> iv;
            for (int it = 0; it < 20; ++it) iv.push_back(drafter.ingest_context(bench_h_cat.addr(), 200000, n_ing));
            std::printf("  [INGEST BENCH pos=200000 n=%-4d] med=%.3f ms\n", n_ing, percentile(iv, 0.5));
        }
        drafter.set_attn_mode(DFlash2AttnMode::Auto);

        constexpr int kWarmup = 10;
        constexpr int kIters = 50;
        std::printf("\n  %-6s | %-10s | %-10s | %-10s | %-36s | %-28s\n",
                    "ctx", "Direct", "Split", "MME-Q8", "Auto draft_block ONLY (7 toks)",
                    "Fused ingest_and_draft(5)");
        std::printf("  -------+------------+------------+------------+--------------------------------------+-----------------------------\n");

        for (int ctx : {64, 128, 256, 512, 1024, 2048}) {
            drafter.reset();
            (void)drafter.ingest_context(bench_h_cat.addr(), 0, ctx);
            int32_t tmp7[7] = {};

            auto bench_mode_med = [&](DFlash2AttnMode m) -> double {
                drafter.set_attn_mode(m);
                for (int i = 0; i < 5; ++i) (void)drafter.draft_block(anchor_tok, ctx, tmp7);
                std::vector<double> v;
                v.reserve(30);
                for (int i = 0; i < 30; ++i) v.push_back(drafter.draft_block(anchor_tok, ctx, tmp7));
                return percentile(v, 0.5);
            };
            const double med_dir = bench_mode_med(DFlash2AttnMode::ForceDirect);
            const double med_sp  = bench_mode_med(DFlash2AttnMode::ForceSplit);
            const double med_mme = bench_mode_med(DFlash2AttnMode::ForceMme);

            // Auto mode steady-state draft_block ONLY
            drafter.set_attn_mode(DFlash2AttnMode::Auto);
            for (int i = 0; i < kWarmup; ++i) (void)drafter.draft_block(anchor_tok, ctx, tmp7);
            std::vector<double> d_tot, d_dev, d_sel;
            d_tot.reserve(kIters); d_dev.reserve(kIters); d_sel.reserve(kIters);
            bool used_sp = false;
            for (int i = 0; i < kIters; ++i) {
                DFlash2DraftStats ds{};
                drafter.draft_block(anchor_tok, ctx, tmp7, 0.0f, 1.0f, nullptr, &ds);
                d_tot.push_back(ds.total_ms);
                d_dev.push_back(ds.device_ms);
                d_sel.push_back(ds.selector_us);
                used_sp = ds.used_split;
            }

            // Steady-state speculative step: FUSED ingest_and_draft(5) in ONE single run_chain!
            std::vector<double> inc_tot, inc_dev;
            inc_tot.reserve(kIters); inc_dev.reserve(kIters);
            for (int i = 0; i < kWarmup; ++i) {
                (void)drafter.ingest_and_draft(bench_h_cat.addr(), ctx - 5, 5, anchor_tok, tmp7);
            }
            for (int i = 0; i < kIters; ++i) {
                DFlash2DraftStats ds{};
                drafter.ingest_and_draft(bench_h_cat.addr(), ctx - 5, 5, anchor_tok, tmp7, 0.0f, 1.0f, nullptr, &ds);
                inc_tot.push_back(ds.total_ms);
                inc_dev.push_back(ds.device_ms);
            }

            std::printf(
                "  %-6d | %7.3f ms | %7.3f ms | %7.3f ms | med=%.3f ms [%s] (dev=%.3f,sel=%.1fus) | "
                "med=%.3f ms (dev=%.3f)\n",
                ctx, med_dir, med_sp, med_mme,
                percentile(d_tot, 0.5), used_sp ? "MME" : "DIR", percentile(d_dev, 0.5), percentile(d_sel, 0.5),
                percentile(inc_tot, 0.5), percentile(inc_dev, 0.5));
            std::fflush(stdout);
        }

        session.synchronize();

        // =====================================================================
        // PART 3 (optional --profile): Exact On-Device Per-Op Breakdown (10x chain / 10)
        // =====================================================================
        if (do_profile) {
            std::printf("\n--- [PART 3] Exact On-Device Per-Op Breakdown (10x back-to-back in 1 DirectPlan) ---\n");
            Ep4wLoader df2_pack(qwen4_direct::pack_path("qwen4_dflash2_bf16.ep4w"), false);
            const std::string kd = qwen4_direct::bf16_path("kernels/build");
            const std::string md = qwen4_direct::bf16_path("direct/mme_descs_df2");

            // Use drafter's existing SRAM & KV cache + dummy HBM weights via a small scratch HBM for MMEs
            // Better: measure directly using real loaded MME templates & TPC ELFs on real memory regions!
            const uint64_t sram = rt.sram_base() + kScalReserveBytes;
            auto f32b = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; };
            auto mkt = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1 = 1, uint32_t d2 = 1, uint32_t d3 = 1) {
                DirectTpcTensor t{};
                t.addr = a; t.dtype = dt;
                t.dims = (d3 > 1) ? 4u : ((d2 > 1) ? 3u : 2u);
                t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; t.sizes[4] = 1;
                return t;
            };

            auto bench_10x = [&](const char* label, auto add_once_fn) -> double {
                DirectPlan pl(rt);
                pl.set_host_code(true);
                int prev_sob = -1;
                uint32_t prev_tgt = 0;
                uint32_t sob_acc[2] = {0, 0};
                for (int r = 0; r < 10; ++r) {
                    const int sig = (r == 9) ? -1 : (r & 1);
                    const uint32_t cr = add_once_fn(pl, prev_sob, prev_tgt, sig);
                    if (sig >= 0) {
                        sob_acc[sig] += cr;
                        prev_tgt = sob_acc[sig];
                    }
                    prev_sob = sig;
                }
                pl.prepare();
                for (int w = 0; w < 5; ++w) (void)pl.run();
                std::vector<double> us;
                for (int it = 0; it < 20; ++it) us.push_back(pl.run() / 10.0);
                const double med = percentile(us, 0.5);
                std::printf("  %-32s : %7.2f us / op\n", label, med);
                std::fflush(stdout);
                return med;
            };

            // Measure MME weights from a 64 MiB HBM region (real HBM bandwidth!)
            DeviceMem dummy_w(session.id(), 64ull * 1024ull * 1024ull);
            const uint64_t w0 = dummy_w.addr();
            const uint64_t b0 = sram;
            const uint64_t b1 = sram + 256ull * 1024ull;
            const uint64_t b2 = sram + 512ull * 1024ull;
            const uint64_t b3 = sram + 4ull * 1024ull * 1024ull;

            auto m_kp   = MmeTemplate::load_dir(md + "/kp_R8");
            auto m_qo   = MmeTemplate::load_dir(md + "/qo_R8");
            auto m_gu   = MmeTemplate::load_dir(md + "/gate_up_R8");
            auto m_dn   = MmeTemplate::load_dir(md + "/down_R8");
            auto m_hp   = MmeTemplate::load_dir(md + "/sel_hp_R7");
            auto m_lmf  = MmeTemplate::load_dir(md + "/lm_head_full_R7");
            auto m_lms4 = MmeTemplate::load_dir(md + "/lm_head_s4_R7");

            const uint64_t isa_rn   = rt.load_tpc_elf(kd + "/df2_rmsnorm_1c.o");
            const uint64_t isa_cv   = rt.load_tpc_elf(kd + "/df2_grouped_conv.o");
            const uint64_t isa_qk   = rt.load_tpc_elf(kd + "/df2_qknorm_neox128_kv.o");
            const uint64_t isa_gqa  = rt.load_tpc_elf(kd + "/df2_flash_gqa_d128.o");
            const uint64_t isa_sw   = rt.load_tpc_elf(kd + "/df2_swiglu_6144.o");
            const uint64_t isa_tk   = rt.load_tpc_elf(kd + "/df2_vocab_top16.o");
            const uint64_t isa_cfn  = rt.load_tpc_elf(kd + "/df2_conv_fin_res_norm.o");
            const uint64_t isa_gsp  = rt.load_tpc_elf(kd + "/df2_flash_gqa_split.o");
            const uint64_t isa_gmg  = rt.load_tpc_elf(kd + "/df2_flash_gqa_merge.o");
            const uint64_t isa_kp0  = rt.load_tpc_elf(kd + "/df2_kp_conv_s0.o");
            const uint64_t isa_kp1  = rt.load_tpc_elf(kd + "/df2_kp_s1.o");
            const uint64_t isa_qkm  = rt.load_tpc_elf(kd + "/df2_qknorm_mme16.o");
            const uint64_t isa_msm  = rt.load_tpc_elf(kd + "/df2_mme_softmax_d128.o");
            const uint64_t isa_mfn  = rt.load_tpc_elf(kd + "/df2_mme_finalize_d128.o");

            auto add_mme_op = [&](const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c) {
                return [&, a, b, c](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                    pl.add_mme(tmpl, a, b, c, 0ull, ws, wt, ss);
                    return tmpl.signal_count;
                };
            };

            const double t_rn = bench_10x("TPC df2_rmsnorm_1c (R=8, res=1)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 5> ts = {mkt(b0,DType::BF16,2048,8), mkt(b1,DType::BF16,2048,8), mkt(w0,DType::F32,2048,1), mkt(b2,DType::BF16,2048,8), mkt(b0,DType::BF16,2048,8)};
                std::array<uint32_t, 2> s = {f32b(1e-6f), 1u};
                pl.add_tpc(isa_rn, ts, s, 8, 8, ws, wt, ss, 0xf, {}, {}, 0);
                return 8u;
            });
            const double t_cfn = bench_10x("TPC df2_conv_fin_res_norm (8 TPC)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 7> ts = {
                    mkt(b0,DType::BF16,2048,8), mkt(w0,DType::F32,2048,2,2), mkt(b1,DType::BF16,512,8),
                    mkt(b1+65536,DType::BF16,2048,8), mkt(w0+65536,DType::F32,2048,1),
                    mkt(b2,DType::BF16,2048,8), mkt(b2+65536,DType::BF16,2048,8)};
                std::array<uint32_t, 1> s = {f32b(1e-6f)};
                pl.add_tpc(isa_cfn, ts, s, 8, 8, ws, wt, ss, 0xf, {}, {}, 0);
                return 8u;
            });
            const double t_kp = bench_10x("MME kp_R8 / kv_proj_R8 [8,2048->512]", add_mme_op(m_kp, b0, w0, b1));
            const double t_cv = bench_10x("TPC df2_grouped_conv (16 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b0,DType::BF16,2048,8), mkt(w0,DType::F32,2048,2,2), mkt(b1,DType::BF16,512,8), mkt(b2,DType::BF16,2048,8)};
                std::array<uint32_t, 1> s = {0u};
                pl.add_tpc(isa_cv, ts, s, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            const double t_qo = bench_10x("MME qo_R8 [8,2048->2048]", add_mme_op(m_qo, b0, w0, b1));
            const double t_qk = bench_10x("TPC df2_qknorm_neox128_kv (R=8)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 9> ts = {
                    mkt(b0,DType::BF16,2048,8), mkt(b1,DType::BF16,512,8), mkt(w0,DType::F32,128,1), mkt(w0,DType::F32,128,1),
                    mkt(w0,DType::F32,64,65536), mkt(w0,DType::F32,64,65536),
                    mkt(b2,DType::BF16,128,16,8), mkt(drafter.k_cache_addr(0),DType::BF16,128,4096,2), mkt(drafter.v_cache_addr(0),DType::BF16,128,4096,2)};
                std::array<uint32_t, 4> s = {f32b(1e-6f), 64u, 4095u, 1u};
                pl.add_tpc(isa_qk, ts, s, 8, 8, ws, wt, ss, 0xf, {}, {}, 0);
                return 8u;
            });
            double t_gqa64 = 0, t_gqa512 = 0, t_gqa2048 = 0;
            for (int c : {64, 512, 2048}) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "TPC df2_flash_gqa_d128 (ctx=%d)", c);
                double v = bench_10x(lbl, [&, c](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                    std::array<DirectTpcTensor, 4> ts = {
                        mkt(b2,DType::BF16,128,16,8), mkt(drafter.k_cache_addr(0),DType::BF16,128,4096,2),
                        mkt(drafter.v_cache_addr(0),DType::BF16,128,4096,2), mkt(b0,DType::BF16,2048,8)};
                    std::array<uint32_t, 4> s = {f32b(DFlash2Dims::kAttnScale), uint32_t(c), 4095u, 2048u};
                    pl.add_tpc(isa_gqa, ts, s, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                    return 16u;
                });
                if (c == 64) t_gqa64 = v; else if (c == 512) t_gqa512 = v; else t_gqa2048 = v;
            }
            const uint64_t b_po = sram + 1024ull * 1024ull;
            const uint64_t b_pm = b_po + 512ull * 1024ull;
            const uint64_t b_pl = b_pm + 16ull * 1024ull;
            double t_gsp64 = 0, t_gsp512 = 0, t_gsp2048 = 0;
            for (int c : {64, 512, 2048}) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "TPC df2_flash_gqa_split (ctx=%d)", c);
                double v = bench_10x(lbl, [&, c](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                    std::array<DirectTpcTensor, 6> ts = {
                        mkt(b2,DType::BF16,128,16,8), mkt(drafter.k_cache_addr(0),DType::BF16,128,4096,2),
                        mkt(drafter.v_cache_addr(0),DType::BF16,128,4096,2),
                        mkt(b_po,DType::F32,128,6,16,8), mkt(b_pm,DType::F32,6,16,8), mkt(b_pl,DType::F32,6,16,8)};
                    std::array<uint32_t, 4> s = {f32b(DFlash2Dims::kAttnScale), uint32_t(c), 4095u, 2048u};
                    pl.add_tpc(isa_gsp, ts, s, 24, 24, ws, wt, ss, 0xf, {}, {}, 0);
                    return 24u;
                });
                if (c == 64) t_gsp64 = v; else if (c == 512) t_gsp512 = v; else t_gsp2048 = v;
            }
            const double t_gmg = bench_10x("TPC df2_flash_gqa_merge (16 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {
                    mkt(b_po,DType::F32,128,6,16,8), mkt(b_pm,DType::F32,6,16,8), mkt(b_pl,DType::F32,6,16,8),
                    mkt(b0,DType::BF16,2048,8)};
                std::array<uint32_t, 1> s = {6u};
                pl.add_tpc(isa_gmg, ts, s, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            const double t_gu = bench_10x("MME gate_up_R8 [8,2048->12288]", add_mme_op(m_gu, b0, w0, b1));
            const double t_sw = bench_10x("TPC df2_swiglu_6144 (24 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 2> ts = {mkt(b1,DType::BF16,12288,8), mkt(b0,DType::BF16,6144,8)};
                std::array<uint32_t, 1> s = {3u};
                pl.add_tpc(isa_sw, ts, s, 24, 24, ws, wt, ss, 0xf, {}, {}, 0);
                return 24u;
            });
            const double t_dn  = bench_10x("MME down_R8 [8,6144->2048]", add_mme_op(m_dn, b0, w0, b1));
            const double t_lmf = bench_10x("MME lm_head_full_R7 [7,2048->248320]", add_mme_op(m_lmf, b0, lm_head_hbm.addr(), b3));
            const double t_lms = bench_10x("MME lm_head_s4_R7 [7,2048->62080]", add_mme_op(m_lms4, b0, lm_head_hbm.addr(), b3));
            const double t_hp  = bench_10x("MME sel_hp_R7 [7,2048->256]", add_mme_op(m_hp, b0, w0, b1));
            const double t_tk0_s4 = bench_10x("TPC df2_vocab_top16 S0 (62k, 21TPC)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b3,DType::BF16,62080,7), mkt(b1,DType::I32,16,12,7), mkt(b0,DType::F32,16,12,7), mkt(b1,DType::I32,16,12,7)};
                std::array<uint32_t, 4> s = {0u, 3u, 0u, 0u};
                pl.add_tpc(isa_tk, ts, s, 21, 21, ws, wt, ss, 0xf, {}, {}, 0);
                return 21u;
            });
            const double t_tk1 = bench_10x("TPC df2_vocab_top16 Stage1 (7 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b0,DType::F32,192,7), mkt(b1,DType::I32,192,7), mkt(b2,DType::F32,16,7), mkt(b2+1024,DType::I32,16,7)};
                std::array<uint32_t, 4> s = {1u, 12u, 0u, 0u};
                pl.add_tpc(isa_tk, ts, s, 7, 7, ws, wt, ss, 0xf, {}, {}, 0);
                return 7u;
            });
            const double t_kp0 = bench_10x("TPC df2_kp_conv_s0 (16 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b0,DType::BF16,2048,8), mkt(w0,DType::BF16,2048,512), mkt(w0+2097152,DType::F32,2048,2,2), mkt(b2,DType::BF16,2048,8)};
                pl.add_tpc(isa_kp0, ts, {}, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            const double t_kp1 = bench_10x("TPC df2_kp_s1 (16 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 3> ts = {mkt(b0,DType::BF16,2048,8), mkt(w0,DType::BF16,2048,512), mkt(b1,DType::BF16,512,8)};
                pl.add_tpc(isa_kp1, ts, {}, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            const double t_qkm = bench_10x("TPC df2_qknorm_mme16 (16 TPCs)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 11> ts = {
                    mkt(b0,DType::BF16,2048,8), mkt(b1,DType::BF16,512,8), mkt(w0,DType::F32,128,1), mkt(w0,DType::F32,128,1),
                    mkt(w0,DType::F32,64,65536), mkt(w0,DType::F32,64,65536),
                    mkt(b2,DType::BF16,128,8,8,2), mkt(drafter.k_cache_addr(0),DType::BF16,128,4096,2), mkt(drafter.v_cache_addr(0),DType::BF16,128,4096,2),
                    mkt(b3,DType::BF16,128,2176,2), mkt(b3+1114112,DType::BF16,128,2176,2)};
                std::array<uint32_t, 3> s = {f32b(1e-6f), 2048u, 4095u};
                pl.add_tpc(isa_qkm, ts, s, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            const double t_tk0_a1 = bench_10x("TPC df2_vocab_top16 S0 (33k, 21TPC)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b3,DType::BF16,33280,7), mkt(b1,DType::I32,16,13,7), mkt(b0,DType::F32,16,13,7), mkt(b1,DType::I32,16,13,7)};
                std::array<uint32_t, 4> s = {0u, 3u, 0u, 0u};
                pl.add_tpc(isa_tk, ts, s, 21, 21, ws, wt, ss, 0xf, {}, {}, 0);
                return 21u;
            });
            const double t_msm2176 = bench_10x("TPC df2_mme_softmax K=2176 (24TPC)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 4> ts = {mkt(b3,DType::F32,2176,64,2), mkt(b3+1114112,DType::BF16,2176,64,2), mkt(b0,DType::F32,1,64,2), mkt(b1,DType::F32,1,64,2)};
                std::array<uint32_t, 3> s = {f32b(DFlash2Dims::kAttnScale), 2048u, 2048u};
                pl.add_tpc(isa_msm, ts, s, 64, 24, ws, wt, ss, 0xf, {}, {}, 0);
                return 24u;
            });
            (void)t_tk0_a1;
            const double t_mfn2176 = bench_10x("TPC df2_mme_finalize K=2176 (0tail)", [&](DirectPlan& pl, int ws, uint32_t wt, int ss) -> uint32_t {
                std::array<DirectTpcTensor, 7> ts = {
                    mkt(b0,DType::F32,128,64,2), mkt(b1,DType::F32,1,64,2), mkt(b1+1024,DType::F32,1,64,2),
                    mkt(b2,DType::BF16,128,16,8), mkt(drafter.k_cache_addr(0),DType::BF16,128,4096,2), mkt(drafter.v_cache_addr(0),DType::BF16,128,4096,2),
                    mkt(b2+65536,DType::BF16,2048,8)};
                std::array<uint32_t, 5> s = {f32b(DFlash2Dims::kAttnScale), 2048u, 4095u, 2048u, 2176u};
                pl.add_tpc(isa_mfn, ts, s, 16, 16, ws, wt, ss, 0xf, {}, {}, 0);
                return 16u;
            });
            (void)t_rn; (void)t_lmf; (void)t_hp; (void)t_gsp64; (void)t_kp0; (void)t_kp1; (void)t_qkm; (void)t_msm2176; (void)t_mfn2176;

            const double layer_fixed = 2*t_cfn + 3*t_kp + 2*t_cv + 2*t_qo + t_qk + t_gu + t_sw + t_dn;
            const double head_ov = 4*t_lms + t_tk0_s4 + t_tk1;
            std::printf("  OPT SUM ESTIMATE: 5*(fixed=%.1f us + attn) + overlapped_head=%.1f us:\n", layer_fixed, head_ov);
            std::printf("    ctx=64  (Direct): 5*(%.1f+%.1f)+%.1f = %.3f ms\n", layer_fixed, t_gqa64, head_ov, (5*(layer_fixed+t_gqa64)+head_ov)/1000.0);
            std::printf("    ctx=512 (Split) : 5*(%.1f+%.1f+%.1f)+%.1f = %.3f ms  (vs old direct gqa=%.1f us/layer)\n",
                        layer_fixed, t_gsp512, t_gmg, head_ov, (5*(layer_fixed+t_gsp512+t_gmg)+head_ov)/1000.0, t_gqa512);
            std::printf("    ctx=2048(Split) : 5*(%.1f+%.1f+%.1f)+%.1f = %.3f ms  (vs old direct gqa=%.1f us/layer!)\n",
                        layer_fixed, t_gsp2048, t_gmg, head_ov, (5*(layer_fixed+t_gsp2048+t_gmg)+head_ov)/1000.0, t_gqa2048);
        }

        std::printf("\n[DONE] Clean exit on Card 6.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
