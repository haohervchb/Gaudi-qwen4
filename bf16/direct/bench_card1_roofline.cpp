// SPDX-License-Identifier: Apache-2.0
// Card 1 (module_id = 1, NUMA 0 ONLY!) Live-Silicon Roofline Diagnosis & Parity Benchmark Suite:
//   - Mission 1: Outer-Product Pure-TPC 2-Dispatch Fused HC (qwen4_hc_dec_s1.o + qwen4_hc_dec_s2.o, MME transB=0 native!)
//                vs Old 5/6-Stage TPC<->MME HC (exact CPU FP64 parity + 1-plan cold-HBM 16-layer merged timing for R={1,4,8}!)
//   - Mission 2A: Outer-Product Zero-Host-Sync Pure-TPC Deduplicated MoE (qwen4_vmoe_bf16_up.o + qwen4_vmoe_bf16_dn.o,
//                 MME transB=0 native!) vs add_mme_pair vs add_mme vs 2-bank MME||TPC (1-plan cold-HBM for R=1 & R=8!)
//   - Mission 2B: Dense Projections (GDN qkv+z+ab vs fused 12352, Attn Q+KV+Idx vs fused 9856, out_proj, lm_head roofline!)
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

constexpr int kTargetModuleId = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kKernelDir = qwen4_direct::bf16_path("kernels/build");
const std::string kMmeDescDir = qwen4_direct::bf16_path("direct/mme_descs");
const std::string kFusedMmeDir = qwen4_direct::bf16_path("direct/mme_descs_fused");

uint32_t f32_bits(float v) noexcept { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
float bits_f32(uint32_t u) noexcept { float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = f32_bits(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
float bf16_to_f32(uint16_t h) noexcept { return bits_f32(uint32_t(h) << 16); }
double sigmoid64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

struct ErrMetrics { double max_abs = 0.0; double rel_l2 = 0.0; size_t nan_inf = 0; };

ErrMetrics compare_f32(const float* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) { ++m.nan_inf; continue; }
        double d = std::abs(double(got[i]) - ref[i]);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d;
        sr += ref[i] * ref[i];
    }
    m.rel_l2 = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
    return m;
}

ErrMetrics compare_bf16(const uint16_t* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float fv = bf16_to_f32(got[i]);
        if (!std::isfinite(fv)) { ++m.nan_inf; continue; }
        double d = std::abs(double(fv) - ref[i]);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d;
        sr += ref[i] * ref[i];
    }
    m.rel_l2 = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
    return m;
}

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
}
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
}
uint32_t tpc_sigs(uint32_t grid, uint32_t tpcs = 24) { return std::min(grid, tpcs); }

struct Bump {
    uint64_t base = 0, cur = 0, end = 0;
    Bump(uint64_t b, uint64_t sz) : base(b), cur(b), end(b + sz) {}
    uint64_t mark() const { return cur; }
    void reset(uint64_t m) { cur = m; }
    uint64_t alloc(uint64_t bytes, uint64_t align = 256) {
        uint64_t a = (cur + align - 1) & ~(align - 1);
        if (a + bytes > end) throw std::runtime_error("HBM Bump OOM");
        cur = a + bytes;
        return a;
    }
};

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
    return v;
}
std::vector<float> rand_f32(std::mt19937& rng, size_t n, float lo = 0.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Transpose [rows, cols] -> [cols, rows] (so dim0 = rows = N contiguous for MME transB=0!)
std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& src, size_t rows, size_t cols) {
    std::vector<uint16_t> dst(rows * cols);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            dst[c * rows + r] = src[r * cols + c];
    return dst;
}

double bench_plan_us(DirectPlan& pl, int warmup = 5, int iters = 25) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// ============================================================================
// MISSION 1: Outer-Product Pure-TPC 2-Dispatch Fused HC vs Old 5/6-Stage HC
// ============================================================================
bool run_mission1_hc(DirectRuntime& rt, Bump& hbm, std::mt19937& rng) {
    std::printf("\n==========================================================================================\n");
    std::printf("MISSION 1: Outer-Product Pure-TPC 2-Dispatch Fused HC (s1+s2, transB=0) vs Old 5/6-Stage HC\n");
    std::printf("==========================================================================================\n");

    const uint64_t isa_s1     = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_hc_dec_s1.o");
    const uint64_t isa_s2     = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_hc_dec_s2.o");
    const uint64_t isa_hc_ne  = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_hc_norm_elem.o");
    const uint64_t isa_hc_col = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_hc_collapse.o");
    const uint32_t eps_u      = f32_bits(1e-6f);
    const uint64_t m0         = hbm.mark();
    const uint64_t d_dummy    = hbm.alloc(4096);

    bool all_ok = true;

    // 1A. Exact CPU FP64 parity for R in {1, 4, 8} x (do_res in {0, 1}) x (do_alpha in {1, 0})
    std::printf("--- 1A. CPU FP64 Parity Verification (Outer-Product qwen4_hc_dec_s1.o + qwen4_hc_dec_s2.o) ---\n");
    for (uint32_t R : {1u, 4u, 8u}) {
        for (int do_res : {0, 1}) {
            for (int do_alpha : {1, 0}) {
                const uint64_t mk = hbm.mark();

                auto h_X    = rand_bf16(rng, size_t(R) * kHcH, -1.0f, 1.0f);
                auto h_bo   = rand_bf16(rng, size_t(R) * kH,   -0.5f, 0.5f);
                auto h_ap   = rand_f32(rng,  size_t(R) * 4,     0.2f, 1.8f);
                auto h_weff = rand_f32(rng,  kHcH,              0.5f, 1.5f);
                auto h_wd   = rand_bf16(rng, size_t(kHcLowrank) * kHcH, -0.05f, 0.05f);  // [256, 8192]
                auto h_wu   = rand_bf16(rng, size_t(kHcH) * kHcLowrank, -0.15f, 0.15f);  // [8192, 256]
                auto h_wi   = rand_bf16(rng, size_t(4) * kHcH,          -0.05f, 0.05f);  // [4, 8192]
                auto h_wd_T = transpose_bf16(h_wd, kHcLowrank, kHcH);                    // dim0=256, dim1=8192 (transB=0!)
                auto h_wu_T = transpose_bf16(h_wu, kHcH, kHcLowrank);                    // dim0=8192, dim1=256 (transB=0!)

                std::vector<double> ref_X(size_t(R) * kHcH), ref_Xhat(size_t(R) * kHcH);
                std::vector<double> ref_U(size_t(R) * kHcLowrank), ref_xin(size_t(R) * kH), ref_alpha(size_t(R) * 4);
                std::vector<float> x_post(size_t(R) * kHcH), xh_bf(size_t(R) * kHcH), u_bf(size_t(R) * kHcLowrank);

                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        double ss = 0.0;
                        for (uint32_t d = 0; d < kH; ++d) {
                            size_t idx = size_t(r) * kHcH + c * kH + d;
                            double xv = bf16_to_f32(h_X[idx]);
                            if (do_res) xv += double(h_ap[r * 4 + c]) * double(bf16_to_f32(h_bo[r * kH + d]));
                            uint16_t x_q = f32_to_bf16(float(xv));
                            ref_X[idx] = bf16_to_f32(x_q);
                            x_post[idx] = bf16_to_f32(x_q);
                            ss += double(x_post[idx]) * double(x_post[idx]);
                        }
                        double rrms = 1.0 / std::sqrt(ss / double(kH) + 1e-6);
                        for (uint32_t d = 0; d < kH; ++d) {
                            size_t idx = size_t(r) * kHcH + c * kH + d;
                            double y = double(x_post[idx]) * rrms * double(h_weff[c * kH + d]);
                            ref_Xhat[idx] = y;
                            xh_bf[idx] = bf16_to_f32(f32_to_bf16(float(y)));
                        }
                    }
                    for (uint32_t j = 0; j < kHcLowrank; ++j) {
                        double dot = 0.0;
                        for (uint32_t k = 0; k < kHcH; ++k)
                            dot += double(xh_bf[r * kHcH + k]) * double(bf16_to_f32(h_wd[size_t(j) * kHcH + k]));
                        double z = 0.25 * dot;
                        double u = z * sigmoid64(z);
                        ref_U[r * kHcLowrank + j] = u;
                        u_bf[r * kHcLowrank + j] = bf16_to_f32(f32_to_bf16(float(u)));
                    }
                    if (do_alpha) {
                        for (uint32_t c = 0; c < 4; ++c) {
                            double dot = 0.0;
                            for (uint32_t k = 0; k < kHcH; ++k)
                                dot += double(xh_bf[r * kHcH + k]) * double(bf16_to_f32(h_wi[size_t(c) * kHcH + k]));
                            ref_alpha[r * 4 + c] = 2.0 * sigmoid64(0.25 * dot);
                        }
                    }
                    for (uint32_t ch = 0; ch < kH; ++ch) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c < 4; ++c) {
                            double dot = 0.0;
                            size_t row = size_t(c) * kH + ch;
                            for (uint32_t k = 0; k < kHcLowrank; ++k)
                                dot += double(u_bf[r * kHcLowrank + k]) * double(bf16_to_f32(h_wu[row * kHcLowrank + k]));
                            acc += sigmoid64(dot) * double(xh_bf[r * kHcH + row]);
                        }
                        ref_xin[r * kH + ch] = 0.25 * acc;
                    }
                }

                const uint64_t d_weff = hbm.alloc(h_weff.size() * 4);
                const uint64_t d_wdT  = hbm.alloc(h_wd_T.size() * 2);
                const uint64_t d_wuT  = hbm.alloc(h_wu_T.size() * 2);
                const uint64_t d_wi   = hbm.alloc(h_wi.size() * 2);
                rt.upload_sync(h_weff.data(), d_weff, h_weff.size() * 4);
                rt.upload_sync(h_wd_T.data(), d_wdT,  h_wd_T.size() * 2);
                rt.upload_sync(h_wu_T.data(), d_wuT,  h_wu_T.size() * 2);
                rt.upload_sync(h_wi.data(),   d_wi,   h_wi.size() * 2);

                SramBump sb(rt.sram_base());
                const uint64_t s_X      = sb.alloc("X",      h_X.size() * 2);
                const uint64_t s_bo     = sb.alloc("bo",     h_bo.size() * 2);
                const uint64_t s_ap     = sb.alloc("ap",     h_ap.size() * 4);
                const uint64_t s_Xhat   = sb.alloc("Xhat",   h_X.size() * 2);
                const uint64_t s_Upart  = sb.alloc("Upart",  size_t(R) * 24 * 320 * 4);
                const uint64_t s_U      = sb.alloc("U",      size_t(R) * kHcLowrank * 2);
                const uint64_t s_alpha  = sb.alloc("alpha",  size_t(R) * 4 * 4);
                const uint64_t s_xin    = sb.alloc("xin",    size_t(R) * kH * 2);
                sb.assert_fits();
                rt.upload_sync(h_X.data(),  s_X,  h_X.size() * 2);
                rt.upload_sync(h_bo.data(), s_bo, h_bo.size() * 2);
                rt.upload_sync(h_ap.data(), s_ap, h_ap.size() * 4);

                DirectPlan pl(rt);
                const uint32_t fl = uint32_t(do_alpha) | (uint32_t(do_res) << 1);
                std::array<DirectTpcTensor, 8> ts1 = {
                    t2(s_X, DType::BF16, kHcH, R),
                    t1(d_weff, DType::F32, kHcH),
                    t2(d_wdT, DType::BF16, kHcLowrank, kHcH),
                    t2(d_wi, DType::BF16, kHcH, 4),
                    t2(s_bo, DType::BF16, kH, R),
                    t2(s_ap, DType::F32, 4, R),
                    t2(s_Xhat, DType::BF16, kHcH, R),
                    t2(s_Upart, DType::F32, 320, 24u * R),
                };
                std::array<uint32_t, 3> sr1 = {eps_u, R, fl};
                pl.add_tpc(isa_s1, ts1, sr1, 24, 24, -1, 0u, 0);

                std::array<DirectTpcTensor, 9> ts2 = {
                    t2(s_Upart, DType::F32, 320, 24u * R),
                    t2(d_wuT, DType::BF16, kHcH, kHcLowrank),
                    t2(s_Xhat, DType::BF16, kHcH, R),
                    t2(s_xin, DType::BF16, kH, R),
                    t2(s_U, DType::BF16, kHcLowrank, R),
                    t2(s_alpha, DType::F32, 4, R),
                    t2(s_bo, DType::BF16, kH, R),
                    t2(s_ap, DType::F32, 4, R),
                    t2(s_X, DType::BF16, kHcH, R),
                };
                std::array<uint32_t, 2> sr2 = {R, fl};
                pl.add_tpc(isa_s2, ts2, sr2, 16, 16, 0, 24u, -1);
                pl.prepare();
                pl.run();

                std::vector<uint16_t> got_X(h_X.size()), got_Xhat(h_X.size()), got_U(size_t(R) * kHcLowrank), got_xin(size_t(R) * kH);
                std::vector<float> got_alpha(size_t(R) * 4, 0.0f);
                rt.download_sync(s_X,     got_X.data(),     got_X.size() * 2);
                rt.download_sync(s_Xhat,  got_Xhat.data(),  got_Xhat.size() * 2);
                rt.download_sync(s_U,     got_U.data(),     got_U.size() * 2);
                rt.download_sync(s_xin,   got_xin.data(),   got_xin.size() * 2);
                if (do_alpha) rt.download_sync(s_alpha, got_alpha.data(), got_alpha.size() * 4);

                auto e_X   = compare_bf16(got_X.data(),    ref_X.data(),    ref_X.size());
                auto e_Xh  = compare_bf16(got_Xhat.data(), ref_Xhat.data(), ref_Xhat.size());
                auto e_U   = compare_bf16(got_U.data(),    ref_U.data(),    ref_U.size());
                auto e_xin = compare_bf16(got_xin.data(),  ref_xin.data(),  ref_xin.size());
                auto e_al  = do_alpha ? compare_f32(got_alpha.data(), ref_alpha.data(), ref_alpha.size()) : ErrMetrics{};
                const bool ok = (e_X.nan_inf == 0 && e_Xh.nan_inf == 0 && e_U.nan_inf == 0 && e_xin.nan_inf == 0 && e_al.nan_inf == 0 &&
                                 e_X.rel_l2 < 2.5e-3 && e_Xh.rel_l2 < 2.5e-3 && e_U.rel_l2 < 3.5e-3 && e_xin.rel_l2 < 3.5e-3 &&
                                 (!do_alpha || e_al.rel_l2 < 1e-4));
                if (!ok) all_ok = false;
                std::printf("  [%s] HC_outer R=%u res=%d a=%d | X=%.2e Xhat=%.2e U=%.2e xin=%.2e alpha=%.2e\n",
                            ok ? "PASS" : "FAIL", R, do_res, do_alpha, e_X.rel_l2, e_Xh.rel_l2, e_U.rel_l2, e_xin.rel_l2, e_al.rel_l2);
                if (!ok && do_res == 0 && do_alpha == 1) {
                    int printed = 0;
                    for (size_t i = 0; i < ref_xin.size() && printed < 8; ++i) {
                        double g = bf16_to_f32(got_xin[i]);
                        if (std::abs(g - ref_xin[i]) > 0.01) {
                            std::printf("      mismatch ch=%zu got=%.5f ref=%.5f\n", i, g, ref_xin[i]);
                            ++printed;
                        }
                    }
                }
                hbm.reset(mk);
            }
        }
    }

    // 1B. Cold-HBM 1-Plan True Merged-Layer Device-Time Benchmark (16 distinct layers = 129 MiB cold HBM in ONE DirectPlan!)
    std::printf("\n--- 1B. Cold-HBM 1-Plan True Merged-Layer Device Time (16 distinct layers = 129 MiB HBM, ZERO run_chain overhead!) ---\n");
    constexpr int kNL = 16;
    std::vector<uint64_t> w_weff(kNL), w_wd(kNL), w_wu(kNL), w_wi(kNL);
    auto init_f  = rand_f32(rng, kHcH, 0.8f, 1.2f);
    auto init_wd = rand_bf16(rng, size_t(kHcLowrank) * kHcH, -0.02f, 0.02f);
    auto init_wu = rand_bf16(rng, size_t(kHcH) * kHcLowrank, -0.05f, 0.05f);
    auto init_wi = rand_bf16(rng, size_t(4) * kHcH, -0.02f, 0.02f);
    for (int l = 0; l < kNL; ++l) {
        w_weff[l] = hbm.alloc(kHcH * 4ull);
        w_wd[l]   = hbm.alloc(size_t(kHcLowrank) * kHcH * 2ull);
        w_wu[l]   = hbm.alloc(size_t(kHcH) * kHcLowrank * 2ull);
        w_wi[l]   = hbm.alloc(size_t(4) * kHcH * 2ull);
        rt.upload_sync(init_f.data(),  w_weff[l], kHcH * 4ull);
        rt.upload_sync(init_wd.data(), w_wd[l],   size_t(kHcLowrank) * kHcH * 2ull);
        rt.upload_sync(init_wu.data(), w_wu[l],   size_t(kHcH) * kHcLowrank * 2ull);
        rt.upload_sync(init_wi.data(), w_wi[l],   size_t(4) * kHcH * 2ull);
    }

    for (uint32_t R : {1u, 4u, 8u}) {
        const auto m_hcd = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_down_bf16_R" + std::to_string(R));
        const auto m_hcu = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_up_bf16_R"   + std::to_string(R));
        SramBump sb(rt.sram_base());
        const uint64_t s_X      = sb.alloc("X",     size_t(R) * kHcH * 2);
        const uint64_t s_bo     = sb.alloc("bo",    size_t(R) * kH * 2);
        const uint64_t s_ap     = sb.alloc("ap",    size_t(R) * 4 * 4);
        const uint64_t s_Xhat   = sb.alloc("Xhat",  size_t(R) * kHcH * 2);
        const uint64_t s_down   = sb.alloc("down",  size_t(R) * kHcLowrank * 2);
        const uint64_t s_U      = sb.alloc("U",     size_t(R) * kHcLowrank * 2);
        const uint64_t s_Upart  = sb.alloc("Upart", size_t(R) * 24 * 320 * 4);
        const uint64_t s_up     = sb.alloc("up",    size_t(R) * kHcH * 2);
        const uint64_t s_xin    = sb.alloc("xin",   size_t(R) * kH * 2);
        const uint64_t s_alpha  = sb.alloc("alpha", size_t(R) * 4 * 4);
        sb.assert_fits();

        const double bytes_hc = double(size_t(kHcLowrank) * kHcH * 2 + size_t(kHcH) * kHcLowrank * 2 + size_t(4) * kHcH * 2 + kHcH * 4);

        // (a) Old 5-stage (or 6-stage +res_inject) in ONE single DirectPlan
        auto bench_old_1plan = [&](bool with_res) {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int l = 0; l < kNL; ++l) {
                const bool last = (l == kNL - 1);
                if (with_res) {
                    const int s_r = sob++;
                    std::array<DirectTpcTensor, 6> ti = {
                        t2(s_X, DType::BF16, kHcH, R), t2(s_bo, DType::BF16, kH, R),
                        t2(s_ap, DType::F32, 4, R), t1(d_dummy, DType::F32, 64),
                        t2(s_X, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64),
                    };
                    std::array<uint32_t, 2> si = {eps_u, 3u};
                    pl.add_tpc(isa_hc_ne, ti, si, 4u * R, 24, prev_sob, prev_tgt, s_r);
                    prev_sob = s_r; prev_tgt = tpc_sigs(4u * R, 24);
                }
                const int s_n = sob++, s_d = sob++, s_s = sob++, s_u = sob++;
                const int s_c = last ? -1 : sob++;
                std::array<DirectTpcTensor, 6> tn = {
                    t2(s_X, DType::BF16, kHcH, R), t1(w_weff[l], DType::F32, kHcH),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t2(s_Xhat, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64),
                };
                std::array<uint32_t, 2> sn = {eps_u, 0u};
                pl.add_tpc(isa_hc_ne, tn, sn, 4u * R, 24, prev_sob, prev_tgt, s_n);
                pl.add_mme(m_hcd, s_Xhat, w_wd[l], s_down, 0, s_n, tpc_sigs(4u * R, 24), s_d);
                std::array<DirectTpcTensor, 6> ts = {
                    t2(s_down, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t2(s_U, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64),
                };
                std::array<uint32_t, 2> ss = {eps_u, 1u};
                pl.add_tpc(isa_hc_ne, ts, ss, R, 24, s_d, m_hcd.signal_count, s_s);
                pl.add_mme(m_hcu, s_U, w_wu[l], s_up, 0, s_s, tpc_sigs(R, 24), s_u);
                std::array<DirectTpcTensor, 6> tc = {
                    t2(s_Xhat, DType::BF16, kHcH, R), t2(s_up, DType::BF16, kHcH, R),
                    t2(w_wi[l], DType::BF16, kHcH, 4), t1(d_dummy, DType::F32, 64),
                    t2(s_xin, DType::BF16, kH, R), t2(s_alpha, DType::F32, 4, R),
                };
                std::array<uint32_t, 2> sc = {eps_u, 2u | 8u};
                pl.add_tpc(isa_hc_col, tc, sc, R, 24, s_u, m_hcu.signal_count, s_c);
                prev_sob = s_c; prev_tgt = tpc_sigs(R, 24);
            }
            pl.prepare();
            return bench_plan_us(pl) / double(kNL);
        };

        // (b) NEW Pure-VPU Outer-Product 2-Dispatch Pure-TPC HC (s1 + s2) in ONE single DirectPlan (SRAM activations!)
        auto bench_new_1plan = [&](bool with_res, int only_stage = 0) {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            const uint32_t fl = 1u | (with_res ? 2u : 0u);
            for (int l = 0; l < kNL; ++l) {
                const bool last = (l == kNL - 1);
                if (only_stage == 0 || only_stage == 1) {
                    const int s1 = (only_stage == 1 && last) ? -1 : sob++;
                    std::array<DirectTpcTensor, 8> ts1 = {
                        t2(s_X, DType::BF16, kHcH, R), t1(w_weff[l], DType::F32, kHcH),
                        t2(w_wd[l], DType::BF16, kHcLowrank, kHcH), t2(w_wi[l], DType::BF16, kHcH, 4),
                        t2(s_bo, DType::BF16, kH, R), t2(s_ap, DType::F32, 4, R),
                        t2(s_Xhat, DType::BF16, kHcH, R), t2(s_Upart, DType::F32, 320, 24u * R),
                    };
                    std::array<uint32_t, 3> sr1 = {eps_u, R, fl};
                    pl.add_tpc(isa_s1, ts1, sr1, 24, 24, prev_sob, prev_tgt, s1);
                    prev_sob = s1; prev_tgt = 24u;
                }
                if (only_stage == 0 || only_stage == 2) {
                    const int s2 = last ? -1 : sob++;
                    std::array<DirectTpcTensor, 9> ts2 = {
                        t2(s_Upart, DType::F32, 320, 24u * R), t2(w_wu[l], DType::BF16, kHcH, kHcLowrank),
                        t2(s_Xhat, DType::BF16, kHcH, R), t2(s_xin, DType::BF16, kH, R),
                        t2(s_U, DType::BF16, kHcLowrank, R), t2(s_alpha, DType::F32, 4, R),
                        t2(s_bo, DType::BF16, kH, R), t2(s_ap, DType::F32, 4, R),
                        t2(s_X, DType::BF16, kHcH, R),
                    };
                    std::array<uint32_t, 2> sr2 = {R, fl};
                    pl.add_tpc(isa_s2, ts2, sr2, 16, 16, prev_sob, prev_tgt, s2);
                    prev_sob = s2; prev_tgt = 16u;
                }
            }
            pl.prepare();
            return bench_plan_us(pl) / double(kNL);
        };

        const double old_5  = bench_old_1plan(false);
        const double old_6  = bench_old_1plan(true);
        const double new_2  = bench_new_1plan(false, 0);
        const double new_2r = bench_new_1plan(true,  0);
        const double stg1   = bench_new_1plan(false, 1);
        const double stg2   = bench_new_1plan(false, 2);
        std::printf("  R=%u | Old 5-stg (1-plan): %6.2f us (%4.0f GB/s, 80HC=%4.2fms) | Old 6-stg(+inj): %6.2f us (80HC=%4.2fms)\n",
                    R, old_5, bytes_hc / (old_5 * 1e3), old_5 * 0.08, old_6, old_6 * 0.08);
        std::printf("      | NEW VPU-Outer 2-d : %6.2f us (%4.0f GB/s, %.2fx, 80HC=%4.2fms) [s1=%5.2f + s2=%5.2f] | +inj: %6.2f us (%.2fx, 80HC=%4.2fms)\n",
                    new_2, bytes_hc / (new_2 * 1e3), old_5 / new_2, new_2 * 0.08, stg1, stg2,
                    new_2r, old_6 / new_2r, new_2r * 0.08);
    }

    hbm.reset(m0);
    return all_ok;
}

// ============================================================================
// MISSION 2A: Outer-Product Zero-Host-Sync Pure-TPC MoE vs MME Strategies
// ============================================================================
bool run_mission2_moe(DirectRuntime& rt, Bump& hbm, std::mt19937& rng) {
    std::printf("\n==========================================================================================\n");
    std::printf("MISSION 2A: Outer-Product Zero-Host-Sync Pure-TPC MoE (transB=0) vs MME MoE (Cold HBM!)\n");
    std::printf("==========================================================================================\n");

    const uint64_t isa_up      = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_vmoe_bf16_up.o");
    const uint64_t isa_dn      = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_vmoe_bf16_dn.o");
    const uint64_t isa_moe_ex  = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_moe_exec.o");
    const uint64_t isa_moe_bat = rt.load_tpc_elf(std::string(kKernelDir) + "/qwen4_moe_batched.o");
    const uint64_t m0          = hbm.mark();
    const uint64_t d_dummy     = hbm.alloc(4096);

    bool all_ok = true;

    constexpr int kMoeLayers = 2;
    const uint64_t gu_layer_bytes = uint64_t(kNumExperts) * kMoeGateUp * kH * 2ull;  // 1.0 GiB
    const uint64_t dn_layer_bytes = uint64_t(kNumExperts) * kH * kMoeI * 2ull;       // 0.5 GiB
    const uint64_t sh_gu_bytes    = uint64_t(Qwen4Dims::kSharedGateUp) * kH * 2ull;  // 4 MiB
    const uint64_t sh_dn_bytes    = uint64_t(kH) * kSharedI * 2ull;                  // 2 MiB
    std::array<uint64_t, kMoeLayers> d_gu{}, d_dn{}, d_sh_gu{}, d_sh_dn{}, d_sh_g{};
    for (int l = 0; l < kMoeLayers; ++l) {
        d_gu[l]    = hbm.alloc(gu_layer_bytes);
        d_dn[l]    = hbm.alloc(dn_layer_bytes);
        d_sh_gu[l] = hbm.alloc(sh_gu_bytes);
        d_sh_dn[l] = hbm.alloc(sh_dn_bytes);
        d_sh_g[l]  = hbm.alloc(kH * 2ull);
    }

    // 2A-1: Exact CPU FP64 Parity for R in {1, 4, 8} across BOTH sub=0 (direct 16-TPC) AND sub=1+2 (split-K 24-TPC + reduce)!
    std::printf("--- 2A-1. CPU FP64 Parity Verification (Outer-Product qwen4_vmoe_bf16_up.o + qwen4_vmoe_bf16_dn.o) ---\n");
    for (uint32_t R : {1u, 4u, 8u}) {
        std::vector<int32_t> h_tidx(size_t(R) * 8);
        std::vector<float>   h_tw(size_t(R) * 8);
        std::vector<int32_t> active_pool;
        for (int i = 0; i < 30; ++i) active_pool.push_back((i * 7 + 5) % 256);
        for (uint32_t r = 0; r < R; ++r) {
            float sum_w = 0.0f;
            for (int k = 0; k < 8; ++k) {
                int eid = (R == 1u) ? active_pool[k] : active_pool[(r * 3 + k * 4 + (k < 2 ? 0 : r)) % 30];
                while (std::find(h_tidx.begin() + r * 8, h_tidx.begin() + r * 8 + k, eid) != h_tidx.begin() + r * 8 + k)
                    eid = active_pool[(eid + 1) % 30];
                h_tidx[r * 8 + k] = eid;
                h_tw[r * 8 + k] = 0.05f + 0.03f * float((r + k) % 7 + 1);
                sum_w += h_tw[r * 8 + k];
            }
            for (int k = 0; k < 8; ++k) h_tw[r * 8 + k] /= sum_w;
        }
        std::vector<int32_t> uniq_eids;
        for (int32_t e : h_tidx)
            if (std::find(uniq_eids.begin(), uniq_eids.end(), e) == uniq_eids.end()) uniq_eids.push_back(e);

        auto h_x     = rand_bf16(rng, size_t(R) * kH, -0.5f, 0.5f);
        auto h_X     = rand_bf16(rng, size_t(R) * kHcH, -1.0f, 1.0f);
        auto h_al    = rand_f32(rng,  size_t(R) * 4, 0.3f, 1.7f);
        auto h_shgu  = rand_bf16(rng, size_t(Qwen4Dims::kSharedGateUp) * kH, -0.04f, 0.04f);
        auto h_shdn  = rand_bf16(rng, size_t(kH) * kSharedI, -0.06f, 0.06f);
        auto h_shg   = rand_bf16(rng, kH, -0.05f, 0.05f);
        auto h_shguT = transpose_bf16(h_shgu, Qwen4Dims::kSharedGateUp, kH);  // dim0=1024, dim1=2048
        auto h_shdnT = transpose_bf16(h_shdn, kH, kSharedI);                  // dim0=2048, dim1=512
        rt.upload_sync(h_shguT.data(), d_sh_gu[0], sh_gu_bytes);
        rt.upload_sync(h_shdnT.data(), d_sh_dn[0], sh_dn_bytes);
        rt.upload_sync(h_shg.data(),   d_sh_g[0],  kH * 2ull);

        std::vector<std::vector<uint16_t>> exp_gu(uniq_eids.size()), exp_dn(uniq_eids.size());
        for (size_t u = 0; u < uniq_eids.size(); ++u) {
            exp_gu[u] = rand_bf16(rng, size_t(kMoeGateUp) * kH, -0.04f, 0.04f);
            exp_dn[u] = rand_bf16(rng, size_t(kH) * kMoeI,      -0.06f, 0.06f);
            auto guT  = transpose_bf16(exp_gu[u], kMoeGateUp, kH);  // dim0=1024, dim1=2048
            auto dnT  = transpose_bf16(exp_dn[u], kH, kMoeI);       // dim0=2048, dim1=512
            rt.upload_sync(guT.data(), d_gu[0] + uint64_t(uniq_eids[u]) * kMoeGateUp * kH * 2ull, guT.size() * 2);
            rt.upload_sync(dnT.data(), d_dn[0] + uint64_t(uniq_eids[u]) * kH * kMoeI * 2ull,      dnT.size() * 2);
        }

        // Exact CPU FP64 Reference (routed + shared + inline hc_res_inject!)
        std::vector<double> ref_bo(size_t(R) * kH, 0.0), ref_X(size_t(R) * kHcH, 0.0);
        for (uint32_t r = 0; r < R; ++r) {
            for (int k = 0; k < 8; ++k) {
                int eid = h_tidx[r * 8 + k];
                size_t u = size_t(std::find(uniq_eids.begin(), uniq_eids.end(), eid) - uniq_eids.begin());
                std::vector<float> hv(kMoeI);
                for (uint32_t i = 0; i < kMoeI; ++i) {
                    double dg = 0.0, du = 0.0;
                    for (uint32_t c = 0; c < kH; ++c) {
                        double xv = bf16_to_f32(h_x[r * kH + c]);
                        dg += xv * bf16_to_f32(exp_gu[u][size_t(i) * kH + c]);
                        du += xv * bf16_to_f32(exp_gu[u][size_t(i + kMoeI) * kH + c]);
                    }
                    hv[i] = bf16_to_f32(f32_to_bf16(float((dg * sigmoid64(dg)) * du)));
                }
                for (uint32_t d = 0; d < kH; ++d) {
                    double dd = 0.0;
                    for (uint32_t i = 0; i < kMoeI; ++i)
                        dd += double(hv[i]) * bf16_to_f32(exp_dn[u][size_t(d) * kMoeI + i]);
                    ref_bo[r * kH + d] += double(h_tw[r * 8 + k]) * dd;
                }
            }
            double sg_dot = 0.0;
            for (uint32_t c = 0; c < kH; ++c)
                sg_dot += double(bf16_to_f32(h_x[r * kH + c])) * double(bf16_to_f32(h_shg[c]));
            double sg = sigmoid64(sg_dot);
            std::vector<float> shv(kSharedI);
            for (uint32_t i = 0; i < kSharedI; ++i) {
                double dg = 0.0, du = 0.0;
                for (uint32_t c = 0; c < kH; ++c) {
                    double xv = bf16_to_f32(h_x[r * kH + c]);
                    dg += xv * bf16_to_f32(h_shgu[size_t(i) * kH + c]);
                    du += xv * bf16_to_f32(h_shgu[size_t(i + kSharedI) * kH + c]);
                }
                shv[i] = bf16_to_f32(f32_to_bf16(float((dg * sigmoid64(dg)) * du)));
            }
            for (uint32_t d = 0; d < kH; ++d) {
                double dd = 0.0;
                for (uint32_t i = 0; i < kSharedI; ++i)
                    dd += double(shv[i]) * bf16_to_f32(h_shdn[size_t(d) * kSharedI + i]);
                ref_bo[r * kH + d] += sg * dd;
            }
            for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t d = 0; d < kH; ++d) {
                    double bo_q = bf16_to_f32(f32_to_bf16(float(ref_bo[r * kH + d])));
                    size_t idx = size_t(r) * kHcH + c * kH + d;
                    ref_X[idx] = double(bf16_to_f32(h_X[idx])) + double(h_al[r * 4 + c]) * bo_q;
                }
            }
        }

        for (int use_splitk : {0, 1}) {
            SramBump sb(rt.sram_base());
            const uint64_t s_x     = sb.alloc("x",     h_x.size() * 2);
            const uint64_t s_tidx  = sb.alloc("tidx",  h_tidx.size() * 4);
            const uint64_t s_tw    = sb.alloc("tw",    h_tw.size() * 4);
            const uint64_t s_h     = sb.alloc("h",     size_t(R) * 9 * kMoeI * 2);
            const uint64_t s_part  = sb.alloc("part",  size_t(R) * 6 * kH * 4);
            const uint64_t s_bo    = sb.alloc("bo",    size_t(R) * kH * 2);
            const uint64_t s_X     = sb.alloc("X",     h_X.size() * 2);
            const uint64_t s_al    = sb.alloc("al",    h_al.size() * 4);
            sb.assert_fits();
            rt.upload_sync(h_x.data(),    s_x,    h_x.size() * 2);
            rt.upload_sync(h_tidx.data(), s_tidx, h_tidx.size() * 4);
            rt.upload_sync(h_tw.data(),   s_tw,   h_tw.size() * 4);
            rt.upload_sync(h_X.data(),    s_X,    h_X.size() * 2);
            rt.upload_sync(h_al.data(),   s_al,   h_al.size() * 4);

            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 7> tup = {
                t2(s_x, DType::BF16, kH, R),
                t3(d_gu[0], DType::BF16, kMoeGateUp, kH, kNumExperts),
                t2(s_tidx, DType::I32, 8, R),
                t2(s_tw, DType::F32, 8, R),
                t2(d_sh_gu[0], DType::BF16, Qwen4Dims::kSharedGateUp, kH),
                t1(d_sh_g[0], DType::BF16, kH),
                t2(s_h, DType::BF16, kMoeI, 9u * R),
            };
            std::array<uint32_t, 2> sup = {R, 1u};  // do_shared=1
            pl.add_tpc(isa_up, tup, sup, 24, 24, -1, 0, 0);

            std::array<DirectTpcTensor, 8> tdn = {
                t2(s_h, DType::BF16, kMoeI, 9u * R),
                t3(d_dn[0], DType::BF16, kH, kMoeI, kNumExperts),
                t2(s_tidx, DType::I32, 8, R),
                t2(d_sh_dn[0], DType::BF16, kH, kSharedI),
                t2(s_part, DType::F32, kH, 6u * R),
                t2(s_bo, DType::BF16, kH, R),
                t2(s_X, DType::BF16, kHcH, R),
                t2(s_al, DType::F32, 4, R),
            };
            if (!use_splitk) {
                std::array<uint32_t, 2> sdn0 = {R, 1u | 4u | (0u << 4)};  // sub=0 direct 16-TPC
                pl.add_tpc(isa_dn, tdn, sdn0, 16, 16, 0, 24, -1);
            } else {
                std::array<uint32_t, 2> sdn1 = {R, 1u | (1u << 4)};       // sub=1 split-K 24-TPC
                std::array<uint32_t, 2> sdn2 = {R, 4u | (2u << 4)};       // sub=2 reduce 16-TPC + res_inject
                pl.add_tpc(isa_dn, tdn, sdn1, 24, 24, 0, 24, 1);
                pl.add_tpc(isa_dn, tdn, sdn2, 16, 16, 1, 24, -1);
            }
            pl.prepare();
            pl.run();

            std::vector<uint16_t> got_bo(size_t(R) * kH), got_X(size_t(R) * kHcH);
            rt.download_sync(s_bo, got_bo.data(), got_bo.size() * 2);
            rt.download_sync(s_X,  got_X.data(),  got_X.size() * 2);
            auto e_bo = compare_bf16(got_bo.data(), ref_bo.data(), ref_bo.size());
            auto e_X  = compare_bf16(got_X.data(),  ref_X.data(),  ref_X.size());
            const bool ok = (e_bo.nan_inf == 0 && e_X.nan_inf == 0 && e_bo.rel_l2 < 3.5e-3 && e_X.rel_l2 < 2.5e-3);
            if (!ok) all_ok = false;
            std::printf("  [%s] VMOE_outer R=%u (%s, uniq=%2zu, +sh+inj) | bo_relL2=%.2e (max=%.2e) X_relL2=%.2e\n",
                        ok ? "PASS" : "FAIL", R, use_splitk ? "sub=1+2" : "sub=0  ",
                        uniq_eids.size(), e_bo.rel_l2, e_bo.max_abs, e_X.rel_l2);
        }
    }

    // 2A-2: R=1 Cold-HBM 1-Plan Merged-Layer Comparison (8 distinct layers = 384 MiB cold HBM in ONE DirectPlan!)
    std::printf("\n--- 2A-2. R=1 MoE Cold-HBM 1-Plan Merged Comparison (8 experts = 48 MiB routed / 54 MiB +shared) ---\n");
    {
        constexpr int kChain = 8;
        const auto m_gu1 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x1024_bf16_R1");
        const auto m_dn1 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_512x2048_bf16_R1");

        SramBump sb(rt.sram_base());
        const uint64_t s_x     = sb.alloc("x",     kH * 2);
        const uint64_t s_tw    = sb.alloc("tw",    8 * 4);
        const uint64_t s_gu    = sb.alloc("gu",    8 * kMoeGateUp * 2);
        const uint64_t s_h     = sb.alloc("h",     9 * kMoeI * 2);
        const uint64_t s_part  = sb.alloc("part",  6 * kH * 4);
        const uint64_t s_dn    = sb.alloc("dn",    8 * kH * 2);
        const uint64_t s_shdn  = sb.alloc("shdn",  kH * 2);
        const uint64_t s_bo    = sb.alloc("bo",    kH * 2);
        const uint64_t s_X     = sb.alloc("X",     kHcH * 2);
        const uint64_t s_al    = sb.alloc("al",    4 * 4);
        sb.assert_fits();

        std::array<std::array<int32_t, 8>, kChain> eids{};
        std::vector<uint64_t> d_tidx_step(kChain);
        for (int c = 0; c < kChain; ++c) {
            for (int k = 0; k < 8; ++k) eids[c][k] = (c * 8 + k) % 256;
            d_tidx_step[c] = hbm.alloc(64);
            rt.upload_sync(eids[c].data(), d_tidx_step[c], 32);
        }

        auto bench_r1_mme = [&](int mode) {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int c = 0; c < kChain; ++c) {
                const bool last = (c == kChain - 1);
                int l = c & 1;
                auto eg = [&](int k) { return d_gu[l] + uint64_t(eids[c][k]) * kMoeGateUp * kH * 2ull; };
                auto ed = [&](int k) { return d_dn[l] + uint64_t(eids[c][k]) * kH * kMoeI * 2ull; };
                auto sg = [&](int k) { return s_gu + uint64_t(k) * kMoeGateUp * 2ull; };
                auto sh = [&](int k) { return s_h  + uint64_t(k) * kMoeI * 2ull; };
                auto sd = [&](int k) { return s_dn + uint64_t(k) * kH * 2ull; };
                if (mode == 0) {
                    int s0 = sob++, s1 = sob++, s2 = sob++, s3 = last ? -1 : sob++;
                    for (int p = 0; p < 4; ++p)
                        pl.add_mme_pair(m_gu1, s_x, eg(2*p), sg(2*p), s_x, eg(2*p+1), sg(2*p+1),
                                        p == 0 ? prev_sob : -1, p == 0 ? prev_tgt : 0u, s0);
                    std::array<DirectTpcTensor, 8> tw = {
                        t2(s_gu, DType::BF16, kMoeGateUp, 8), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(s_h, DType::BF16, kMoeI, 8),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl.add_tpc(isa_moe_ex, tw, sw, 8, 24, s0, 8u * m_gu1.signal_count, s1);
                    for (int p = 0; p < 4; ++p)
                        pl.add_mme_pair(m_dn1, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s1 : -1, p == 0 ? 8u : 0u, s2);
                    std::array<DirectTpcTensor, 8> t7 = {
                        t2(s_dn, DType::BF16, kH, 8), t2(s_tw, DType::F32, 8, 1),
                        t2(s_x, DType::BF16, kH, 1), t1(d_sh_g[l], DType::BF16, kH),
                        t2(s_shdn, DType::BF16, kH, 1), t2(s_bo, DType::BF16, kH, 1),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> s7 = {0, 0, 0, 7};
                    pl.add_tpc(isa_moe_bat, t7, s7, 16, 24, s2, 8u * m_dn1.signal_count, s3);
                    prev_sob = s3; prev_tgt = 16u;
                } else {
                    int s_guA = sob++, s_guB = sob++, s_swA = sob++, s_swB = sob++, s_dnA = sob++, s_dnB = sob++, s_end = last ? -1 : sob++;
                    for (int p = 0; p < 2; ++p)
                        pl.add_mme_pair(m_gu1, s_x, eg(2*p), sg(2*p), s_x, eg(2*p+1), sg(2*p+1),
                                        p == 0 ? prev_sob : -1, p == 0 ? prev_tgt : 0u, s_guA);
                    for (int p = 2; p < 4; ++p)
                        pl.add_mme_pair(m_gu1, s_x, eg(2*p), sg(2*p), s_x, eg(2*p+1), sg(2*p+1), -1, 0, s_guB);
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(sg(0), DType::BF16, kMoeGateUp, 4), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(sh(0), DType::BF16, kMoeI, 4),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<DirectTpcTensor, 8> twB = {
                        t2(sg(4), DType::BF16, kMoeGateUp, 4), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(sh(4), DType::BF16, kMoeI, 4),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl.add_tpc(isa_moe_ex, twA, sw, 4, 24, s_guA, 4u * m_gu1.signal_count, s_swA);
                    pl.add_tpc(isa_moe_ex, twB, sw, 4, 24, s_guB, 4u * m_gu1.signal_count, s_swB);
                    for (int p = 0; p < 2; ++p)
                        pl.add_mme_pair(m_dn1, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s_swA : -1, p == 0 ? 4u : 0u, s_dnA);
                    for (int p = 2; p < 4; ++p)
                        pl.add_mme_pair(m_dn1, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 2 ? s_swB : -1, p == 2 ? 4u : 0u, s_dnB);
                    std::array<DirectTpcTensor, 8> t7 = {
                        t2(s_dn, DType::BF16, kH, 8), t2(s_tw, DType::F32, 8, 1),
                        t2(s_x, DType::BF16, kH, 1), t1(d_sh_g[l], DType::BF16, kH),
                        t2(s_shdn, DType::BF16, kH, 1), t2(s_bo, DType::BF16, kH, 1),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> s7 = {0, 0, 0, 7};
                    pl.add_tpc(isa_moe_bat, t7, s7, 16, 24, s_dnB, 4u * m_dn1.signal_count, s_end);
                    prev_sob = s_end; prev_tgt = 16u;
                }
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 15) / double(kChain);
        };

        auto bench_r1_tpc = [&](bool do_shared, bool do_res, bool use_splitk, int only_part = 0) {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int c = 0; c < kChain; ++c) {
                const bool last = (c == kChain - 1);
                int l = c & 1;
                if (only_part == 0 || only_part == 1) {
                    const int s_up = (only_part == 1 && last) ? -1 : sob++;
                    std::array<DirectTpcTensor, 7> tup = {
                        t2(s_x, DType::BF16, kH, 1),
                        t3(d_gu[l], DType::BF16, kMoeGateUp, kH, kNumExperts),
                        t2(d_tidx_step[c], DType::I32, 8, 1),
                        t2(s_tw, DType::F32, 8, 1),
                        t2(d_sh_gu[l], DType::BF16, Qwen4Dims::kSharedGateUp, kH),
                        t1(d_sh_g[l], DType::BF16, kH),
                        t2(s_h, DType::BF16, kMoeI, 9),
                    };
                    std::array<uint32_t, 2> sup = {1u, do_shared ? 1u : 0u};
                    pl.add_tpc(isa_up, tup, sup, 24, 24, prev_sob, prev_tgt, s_up);
                    prev_sob = s_up; prev_tgt = 24u;
                }
                if (only_part == 0 || only_part == 2) {
                    std::array<DirectTpcTensor, 8> tdn = {
                        t2(s_h, DType::BF16, kMoeI, 9),
                        t3(d_dn[l], DType::BF16, kH, kMoeI, kNumExperts),
                        t2(d_tidx_step[c], DType::I32, 8, 1),
                        t2(d_sh_dn[l], DType::BF16, kH, kSharedI),
                        t2(s_part, DType::F32, kH, 6),
                        t2(s_bo, DType::BF16, kH, 1),
                        t2(s_X, DType::BF16, kHcH, 1),
                        t2(s_al, DType::F32, 4, 1),
                    };
                    if (!use_splitk) {
                        const int s_dn = last ? -1 : sob++;
                        std::array<uint32_t, 2> sdn0 = {1u, (do_shared ? 1u : 0u) | (do_res ? 4u : 0u) | (0u << 4)};
                        pl.add_tpc(isa_dn, tdn, sdn0, 16, 16, prev_sob, prev_tgt, s_dn);
                        prev_sob = s_dn; prev_tgt = 16u;
                    } else {
                        const int s_d1 = sob++, s_d2 = last ? -1 : sob++;
                        std::array<uint32_t, 2> sdn1 = {1u, (do_shared ? 1u : 0u) | (1u << 4)};
                        std::array<uint32_t, 2> sdn2 = {1u, (do_res ? 4u : 0u) | (2u << 4)};
                        pl.add_tpc(isa_dn, tdn, sdn1, 24, 24, prev_sob, prev_tgt, s_d1);
                        pl.add_tpc(isa_dn, tdn, sdn2, 16, 16, s_d1, 24u, s_d2);
                        prev_sob = s_d2; prev_tgt = 16u;
                    }
                }
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 15) / double(kChain);
        };

        const double t_pair   = bench_r1_mme(0);
        const double t_inter  = bench_r1_mme(1);
        const double t_tpc48  = bench_r1_tpc(false, false, false, 0);
        const double t_tpc54  = bench_r1_tpc(true,  false, false, 0);
        const double t_tpc54r = bench_r1_tpc(true,  true,  false, 0);
        const double t_up54   = bench_r1_tpc(true,  false, false, 1);
        const double t_dn54   = bench_r1_tpc(true,  false, false, 2);
        const double t_sk54   = bench_r1_tpc(true,  false, true,  0);
        const double mb48 = 48.0 * 1024.0 * 1024.0;
        const double mb54 = 54.0 * 1024.0 * 1024.0;
        std::printf("  (a) MME add_mme_pair (48MiB, 1-plan)      : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (+40 host syncs!)\n", t_pair,   mb48/(t_pair*1e3),   t_pair*0.04);
        std::printf("  (b) MME 2-bank MME||TPC (48MiB, 1-plan)   : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (+40 host syncs!)\n", t_inter,  mb48/(t_inter*1e3),  t_inter*0.04);
        std::printf("  (c1) VPU-OUTER sub=0 routed (48MiB, 2-dsp): %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (ZERO host syncs!)\n", t_tpc48,  mb48/(t_tpc48*1e3),  t_tpc48*0.04);
        std::printf("  (c2) VPU-OUTER sub=0 +sh    (54MiB, 2-dsp): %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms [up=%5.2f + dn=%5.2f] (ZERO sync!)\n", t_tpc54,  mb54/(t_tpc54*1e3),  t_tpc54*0.04, t_up54, t_dn54);
        std::printf("  (c3) VPU-OUTER sub=0 +sh+inj (54MiB)      : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (ZERO host syncs!)\n", t_tpc54r, mb54/(t_tpc54r*1e3), t_tpc54r*0.04);
        std::printf("  (c4) VPU-OUTER sub=1+2 +sh  (54MiB, 3-dsp): %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (ZERO host syncs!)\n", t_sk54,   mb54/(t_sk54*1e3),   t_sk54*0.04);
    }

    // 2A-3: R=8 Cold-HBM 1-Plan Merged-Layer Comparison (4 distinct 30-expert layers = 720 MiB cold HBM in ONE DirectPlan!)
    std::printf("\n--- 2A-3. R=8 MoE Cold-HBM 1-Plan Merged Comparison (30 unique experts = 180 MiB routed / 186 MiB +shared) ---\n");
    {
        constexpr int kChain = 4;
        constexpr int K = 30;
        SramBump sb(rt.sram_base());
        const uint64_t s_x    = sb.alloc("x",    8 * kH * 2);
        const uint64_t s_xt   = sb.alloc("xt",   K * 8 * kH * 2);
        const uint64_t s_gu   = sb.alloc("gu",   K * 8 * kMoeGateUp * 2);
        const uint64_t s_h    = sb.alloc("h",    K * 8 * kMoeI * 2);
        const uint64_t s_part = sb.alloc("part", 8 * 6 * kH * 4);
        const uint64_t s_dn   = sb.alloc("dn",   K * 8 * kH * 2);
        const uint64_t s_tw   = sb.alloc("tw",   64 * 4);
        const uint64_t s_bo   = sb.alloc("bo",   8 * kH * 2);
        const uint64_t s_X    = sb.alloc("X",    8 * kHcH * 2);
        const uint64_t s_al   = sb.alloc("al",   8 * 4 * 4);
        sb.assert_fits();

        std::vector<uint64_t> d_tidx_step(kChain);
        std::array<std::array<int32_t, K>, kChain> uniq_e{};
        for (int c = 0; c < kChain; ++c) {
            std::array<int32_t, 64> tidx{};
            for (int i = 0; i < K; ++i) uniq_e[c][i] = (c * 30 + i * 3 + 1) % 256;
            for (int r = 0; r < 8; ++r) {
                for (int k = 0; k < 8; ++k) {
                    int idx = (r * 8 + k < K) ? (r * 8 + k) : ((r * 3 + k * 5) % K);
                    int e = uniq_e[c][idx];
                    while (std::find(tidx.begin() + r * 8, tidx.begin() + r * 8 + k, e) != tidx.begin() + r * 8 + k) {
                        idx = (idx + 1) % K; e = uniq_e[c][idx];
                    }
                    tidx[r * 8 + k] = e;
                }
            }
            d_tidx_step[c] = hbm.alloc(256);
            rt.upload_sync(tidx.data(), d_tidx_step[c], 256);
        }

        auto bench_r8_mme = [&](uint32_t cap, int mode) {
            const auto m_gu = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x1024_bf16_R" + std::to_string(cap));
            const auto m_dn = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_512x2048_bf16_R"  + std::to_string(cap));
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int c = 0; c < kChain; ++c) {
                const bool last = (c == kChain - 1);
                int l = c & 1;
                auto eg = [&](int i) { return d_gu[l] + uint64_t(uniq_e[c][i]) * kMoeGateUp * kH * 2ull; };
                auto ed = [&](int i) { return d_dn[l] + uint64_t(uniq_e[c][i]) * kH * kMoeI * 2ull; };
                auto xt = [&](int i) { return s_xt + uint64_t(i) * cap * kH * 2ull; };
                auto sg = [&](int i) { return s_gu + uint64_t(i) * cap * kMoeGateUp * 2ull; };
                auto sh = [&](int i) { return s_h  + uint64_t(i) * cap * kMoeI * 2ull; };
                auto sd = [&](int i) { return s_dn + uint64_t(i) * cap * kH * 2ull; };
                if (mode == 0) {
                    int s0 = sob++, s1 = sob++, s2 = last ? -1 : sob++;
                    for (int p = 0; p < K / 2; ++p)
                        pl.add_mme_pair(m_gu, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                        p == 0 ? prev_sob : -1, p == 0 ? prev_tgt : 0u, s0);
                    std::array<DirectTpcTensor, 8> tw = {
                        t2(s_gu, DType::BF16, kMoeGateUp, uint32_t(K) * cap), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(s_h, DType::BF16, kMoeI, uint32_t(K) * cap),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl.add_tpc(isa_moe_ex, tw, sw, uint32_t(K) * cap, 24, s0, uint32_t(K) * m_gu.signal_count, s1);
                    for (int p = 0; p < K / 2; ++p)
                        pl.add_mme_pair(m_dn, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s1 : -1, p == 0 ? tpc_sigs(uint32_t(K) * cap, 24) : 0u, s2);
                    prev_sob = s2; prev_tgt = uint32_t(K) * m_dn.signal_count;
                } else {
                    int s_guA = sob++, s_guB = sob++, s_swA = sob++, s_swB = sob++, s_end = last ? -1 : sob++;
                    for (int p = 0; p < 7; ++p)
                        pl.add_mme_pair(m_gu, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                        p == 0 ? prev_sob : -1, p == 0 ? prev_tgt : 0u, s_guA);
                    for (int p = 7; p < 15; ++p)
                        pl.add_mme_pair(m_gu, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1), -1, 0, s_guB);
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(sg(0), DType::BF16, kMoeGateUp, 14u * cap), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(sh(0), DType::BF16, kMoeI, 14u * cap),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<DirectTpcTensor, 8> twB = {
                        t2(sg(14), DType::BF16, kMoeGateUp, 16u * cap), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                        t1(d_dummy, DType::F32, 64), t2(sh(14), DType::BF16, kMoeI, 16u * cap),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                    };
                    std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl.add_tpc(isa_moe_ex, twA, sw, 14u * cap, 24, s_guA, 14u * m_gu.signal_count, s_swA);
                    pl.add_tpc(isa_moe_ex, twB, sw, 16u * cap, 24, s_guB, 16u * m_gu.signal_count, s_swB);
                    for (int p = 0; p < 7; ++p)
                        pl.add_mme_pair(m_dn, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s_swA : -1, p == 0 ? tpc_sigs(14u * cap, 24) : 0u, s_end);
                    for (int p = 7; p < 15; ++p)
                        pl.add_mme_pair(m_dn, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 7 ? s_swB : -1, p == 7 ? tpc_sigs(16u * cap, 24) : 0u, s_end);
                    prev_sob = s_end; prev_tgt = uint32_t(K) * m_dn.signal_count;
                }
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 12) / double(kChain);
        };

        auto bench_r8_tpc = [&](bool do_shared, bool do_res, int only_part = 0) {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int c = 0; c < kChain; ++c) {
                const bool last = (c == kChain - 1);
                int l = c & 1;
                if (only_part == 0 || only_part == 1) {
                    const int s_up = (only_part == 1 && last) ? -1 : sob++;
                    std::array<DirectTpcTensor, 7> tup = {
                        t2(s_x, DType::BF16, kH, 8),
                        t3(d_gu[l], DType::BF16, kMoeGateUp, kH, kNumExperts),
                        t2(d_tidx_step[c], DType::I32, 8, 8),
                        t2(s_tw, DType::F32, 8, 8),
                        t2(d_sh_gu[l], DType::BF16, Qwen4Dims::kSharedGateUp, kH),
                        t1(d_sh_g[l], DType::BF16, kH),
                        t2(s_h, DType::BF16, kMoeI, 72),
                    };
                    std::array<uint32_t, 2> sup = {8u, do_shared ? 1u : 0u};
                    pl.add_tpc(isa_up, tup, sup, 24, 24, prev_sob, prev_tgt, s_up);
                    prev_sob = s_up; prev_tgt = 24u;
                }
                std::array<DirectTpcTensor, 8> tdn = {
                    t2(s_h, DType::BF16, kMoeI, 72),
                    t3(d_dn[l], DType::BF16, kH, kMoeI, kNumExperts),
                    t2(d_tidx_step[c], DType::I32, 8, 8),
                    t2(d_sh_dn[l], DType::BF16, kH, kSharedI),
                    t2(s_part, DType::F32, kH, 48),
                    t2(s_bo, DType::BF16, kH, 8),
                    t2(s_X, DType::BF16, kHcH, 8),
                    t2(s_al, DType::F32, 4, 8),
                };
                if (only_part == 0 || only_part == 2) {
                    const int s_d1 = (only_part == 2 && last) ? -1 : sob++;
                    std::array<uint32_t, 2> sdn1 = {8u, (do_shared ? 1u : 0u) | (1u << 4)};
                    pl.add_tpc(isa_dn, tdn, sdn1, 24, 24, prev_sob, prev_tgt, s_d1);
                    prev_sob = s_d1; prev_tgt = 24u;
                }
                if (only_part == 0 || only_part == 3) {
                    const int s_d2 = last ? -1 : sob++;
                    std::array<uint32_t, 2> sdn2 = {8u, (do_res ? 4u : 0u) | (2u << 4)};
                    pl.add_tpc(isa_dn, tdn, sdn2, 16, 16, prev_sob, prev_tgt, s_d2);
                    prev_sob = s_d2; prev_tgt = 16u;
                }
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 12) / double(kChain);
        };

        const double mb180 = 180.0 * 1024.0 * 1024.0;
        const double mb186 = 186.0 * 1024.0 * 1024.0;
        double t_mme_p8 = bench_r8_mme(8, 0);
        double t_mme_i8 = bench_r8_mme(8, 1);
        double t_v180   = bench_r8_tpc(false, false, 0);
        double t_v186   = bench_r8_tpc(true,  false, 0);
        double t_v186r  = bench_r8_tpc(true,  true,  0);
        double t_up186  = bench_r8_tpc(true,  false, 1);
        double t_dn186  = bench_r8_tpc(true,  false, 2);
        double t_rd186  = bench_r8_tpc(true,  true,  3);
        std::printf("  (a) MME K=30 cap=8 pair (180MiB, 1-plan)  : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (+gather/scatter/sync!)\n", t_mme_p8, mb180/(t_mme_p8*1e3), t_mme_p8*0.04);
        std::printf("  (b) MME K=30 cap=8 2-bank (180MiB, 1-plan): %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (+gather/scatter/sync!)\n", t_mme_i8, mb180/(t_mme_i8*1e3), t_mme_i8*0.04);
        std::printf("  (c1) VPU-OUTER routed (180MiB, 3-dsp)     : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (ZERO host syncs!)\n", t_v180,  mb180/(t_v180*1e3),  t_v180*0.04);
        std::printf("  (c2) VPU-OUTER +sh    (186MiB, 3-dsp)     : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms [up=%5.2f + dn1=%5.2f + rd=%4.2f]\n",
                    t_v186, mb186/(t_v186*1e3), t_v186*0.04, t_up186, t_dn186, t_rd186);
        std::printf("  (c3) VPU-OUTER +sh+inj (186MiB, 3-dsp)    : %6.2f us/L (%4.0f GB/s) | 40L = %4.2f ms (ZERO host syncs!)\n", t_v186r, mb186/(t_v186r*1e3), t_v186r*0.04);
    }

    hbm.reset(m0);
    return all_ok;
}

// ============================================================================
// MISSION 2B: Dense MME Roofline (1-Plan Cold HBM sanity verification)
// ============================================================================
void run_mission2_dense(DirectRuntime& rt, Bump& hbm) {
    std::printf("\n==========================================================================================\n");
    std::printf("MISSION 2B: Dense MME Roofline Diagnosis (1-Plan Cold HBM: Separate vs Fused + lm_head)\n");
    std::printf("==========================================================================================\n");

    const uint64_t m0 = hbm.mark();
    constexpr int kNL = 4;
    std::array<uint64_t, kNL> w_qkv{}, w_z{}, w_ab{}, w_fused_gdn{}, w_q{}, w_kv{}, w_idx{}, w_fused_attn{};
    for (int l = 0; l < kNL; ++l) {
        w_qkv[l]        = hbm.alloc(8192ull  * 2048ull * 2ull);
        w_z[l]          = hbm.alloc(4096ull  * 2048ull * 2ull);
        w_ab[l]         = hbm.alloc(64ull    * 2048ull * 2ull);
        w_fused_gdn[l]  = hbm.alloc(12352ull * 2048ull * 2ull);
        w_q[l]          = hbm.alloc(8192ull  * 2048ull * 2ull);
        w_kv[l]         = hbm.alloc(1024ull  * 2048ull * 2ull);
        w_idx[l]        = hbm.alloc(640ull   * 2048ull * 2ull);
        w_fused_attn[l] = hbm.alloc(9856ull  * 2048ull * 2ull);
    }
    const uint64_t d_lmw = hbm.alloc(uint64_t(kVocab) * kH * 2ull);
    const uint64_t d_lmo = hbm.alloc(8ull * kVocab * 2ull);

    for (uint32_t R : {1u, 8u}) {
        const std::string rs = "_R" + std::to_string(R);
        const auto m_lm  = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/lm_head_full_bf16" + rs);
        const auto m_8k  = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x8192_bf16" + rs);
        const auto m_4k  = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x4096_bf16" + rs);
        const auto m_1k  = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x1024_bf16" + rs);
        const auto m_640 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x640_bf16"  + rs);
        const auto m_ab  = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gdn_ab_f32"          + rs);
        const auto m_o   = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_4096x2048_bf16" + rs);

        SramBump sb(rt.sram_base());
        const uint64_t s_x  = sb.alloc("x",  size_t(R) * 4096 * 2);
        const uint64_t s_o1 = sb.alloc("o1", size_t(R) * 12352 * 2);
        const uint64_t s_o2 = sb.alloc("o2", size_t(R) * 4096 * 2);
        const uint64_t s_o3 = sb.alloc("o3", size_t(R) * 640 * 4);
        sb.assert_fits();

        {
            DirectPlan pl(rt);
            pl.add_mme(m_lm, s_x, d_lmw, d_lmo, 0, -1, 0, 0);
            pl.add_mme(m_lm, s_x, d_lmw, d_lmo, 0, 0, m_lm.signal_count, -1);
            pl.prepare();
            double us = bench_plan_us(pl, 2, 10) / 2.0;
            double b  = double(uint64_t(kVocab) * kH * 2ull);
            std::printf("  R=%u | lm_head [248320, 2048] (970 MiB)     : %6.2f us (%4.0f GB/s) [ROOFLINE]\n", R, us, b/(us*1e3));
        }
        {
            DirectPlan pl_s(rt);
            for (int l = 0; l < kNL; ++l) {
                pl_s.add_mme(m_8k, s_x, w_qkv[l], s_o1, 0, -1, 0, -1);
                pl_s.add_mme(m_4k, s_x, w_z[l],   s_o2, 0, -1, 0, -1);
                pl_s.add_mme(m_ab, s_x, w_ab[l],  s_o3, 0, -1, 0, -1);
            }
            pl_s.prepare();
            double us_sep = bench_plan_us(pl_s, 4, 20) / double(kNL);
            double b_gdn  = double(12352ull * 2048ull * 2ull);
            std::printf("  R=%u | GDN 3-sep (8K+4K+64, 48.25 MiB)    : %6.2f us (%4.0f GB/s) | 30L = %4.2f ms\n", R, us_sep, b_gdn/(us_sep*1e3), us_sep*0.03);

            const std::string fg_dir = std::string(kFusedMmeDir) + "/gemm_2048x12352_bf16" + rs;
            if (fs::is_directory(fg_dir)) {
                const auto m_fg = MmeTemplate::load_dir(fg_dir);
                DirectPlan pl_f(rt);
                for (int l = 0; l < kNL; ++l) pl_f.add_mme(m_fg, s_x, w_fused_gdn[l], s_o1, 0, -1, 0, -1);
                pl_f.prepare();
                double us_fus = bench_plan_us(pl_f, 4, 20) / double(kNL);
                std::printf("  R=%u | GDN 1-FUSED [12352,2048] (48.25MiB): %6.2f us (%4.0f GB/s) | 30L = %4.2f ms (%.2fx)\n",
                            R, us_fus, b_gdn/(us_fus*1e3), us_fus*0.03, us_sep/us_fus);
            }
        }
        {
            DirectPlan pl_s(rt);
            for (int l = 0; l < kNL; ++l) {
                pl_s.add_mme(m_8k,  s_x, w_q[l],   s_o1, 0, -1, 0, -1);
                pl_s.add_mme(m_1k,  s_x, w_kv[l],  s_o2, 0, -1, 0, -1);
                pl_s.add_mme(m_640, s_x, w_idx[l], s_o3, 0, -1, 0, -1);
            }
            pl_s.prepare();
            double us_sep = bench_plan_us(pl_s, 4, 20) / double(kNL);
            double b_attn = double(9856ull * 2048ull * 2ull);
            std::printf("  R=%u | Attn 3-sep (8K+1K+640, 38.5 MiB)   : %6.2f us (%4.0f GB/s) | 10L = %4.2f ms\n", R, us_sep, b_attn/(us_sep*1e3), us_sep*0.01);

            const std::string fa_dir = std::string(kFusedMmeDir) + "/gemm_2048x9856_bf16" + rs;
            if (fs::is_directory(fa_dir)) {
                const auto m_fa = MmeTemplate::load_dir(fa_dir);
                DirectPlan pl_f(rt);
                for (int l = 0; l < kNL; ++l) pl_f.add_mme(m_fa, s_x, w_fused_attn[l], s_o1, 0, -1, 0, -1);
                pl_f.prepare();
                double us_fus = bench_plan_us(pl_f, 4, 20) / double(kNL);
                std::printf("  R=%u | Attn 1-FUSED [9856,2048] (38.5MiB) : %6.2f us (%4.0f GB/s) | 10L = %4.2f ms (%.2fx)\n",
                            R, us_fus, b_attn/(us_fus*1e3), us_fus*0.01, us_sep/us_fus);
            }
        }
        {
            DirectPlan pl_o(rt);
            for (int l = 0; l < kNL; ++l) pl_o.add_mme(m_o, s_x, w_z[l], s_o2, 0, -1, 0, -1);
            pl_o.prepare();
            double us = bench_plan_us(pl_o, 4, 20) / double(kNL);
            double b  = double(4096ull * 2048ull * 2ull);
            std::printf("  R=%u | out_proj [2048, 4096] (16 MiB)     : %6.2f us (%4.0f GB/s) | 40L = %4.2f ms\n", R, us, b/(us*1e3), us*0.04);
        }
    }

    hbm.reset(m0);
}

}  // namespace

int main() {
    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock lock(kTargetModuleId);

    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    std::printf("=== Qwen4-35B-A3B Card 1 War-Room Outer-Product Roofline & Parity Suite (module_id=%d, sob_count=%u) ===\n",
                kTargetModuleId, rt.sob_count());

    DeviceMem arena_mem(sess.id(), 5ull * 1024ull * 1024ull * 1024ull);
    Bump hbm(arena_mem.addr(), arena_mem.size());
    std::mt19937 rng(42);

    const bool ok1 = run_mission1_hc(rt, hbm, rng);
    const bool ok2 = run_mission2_moe(rt, hbm, rng);
    run_mission2_dense(rt, hbm);

    std::printf("\n==========================================================================================\n");
    std::printf("OVERALL PARITY: Mission 1 (Outer HC)=%s | Mission 2A (Outer VMOE)=%s\n", ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL");
    std::printf("==========================================================================================\n");
    return (ok1 && ok2) ? 0 : 1;
}
