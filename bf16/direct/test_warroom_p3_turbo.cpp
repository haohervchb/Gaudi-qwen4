// SPDX-License-Identifier: Apache-2.0
// Card 1 (`module_id = 1`, NUMA 0) Strict FP64 Parity + Cold-HBM Before/After Benchmark
// for Warroom Strike A (`kernels/build_warroom_p3_turbo/*.o`, ALL 6 Drop-In ELFs!).
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;

static inline uint16_t f2b(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return uint16_t(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static inline float b2f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}
static DirectTpcTensor t1(uint64_t a, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
}
static DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
}
struct ErrStats { double cos, rel_l2, max_abs; int nans; };
static ErrStats cmp_bf16(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    double dot = 0, ng = 0, nr = 0, e2 = 0, ma = 0; int nans = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = b2f(got[i]), r = ref[i];
        if (!std::isfinite(g)) { ++nans; continue; }
        dot += g * r; ng += g * g; nr += r * r;
        double d = std::fabs(g - r); e2 += d * d; if (d > ma) ma = d;
    }
    return {dot / (std::sqrt(ng * nr) + 1e-30), std::sqrt(e2 / (nr + 1e-30)), ma, nans};
}
static ErrStats cmp_f32(const std::vector<float>& got, const std::vector<double>& ref) {
    double dot = 0, ng = 0, nr = 0, e2 = 0, ma = 0; int nans = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = got[i], r = ref[i];
        if (!std::isfinite(g)) { ++nans; continue; }
        dot += g * r; ng += g * g; nr += r * r;
        double d = std::fabs(g - r); e2 += d * d; if (d > ma) ma = d;
    }
    return {dot / (std::sqrt(ng * nr) + 1e-30), std::sqrt(e2 / (nr + 1e-30)), ma, nans};
}
static double median_us(DirectPlan& pl, int warm = 5, int iters = 25) {
    for (int i = 0; i < warm; ++i) pl.run();
    std::vector<double> ts(iters);
    for (int i = 0; i < iters; ++i) ts[i] = pl.run();
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}
static double cold_median_us(std::vector<std::unique_ptr<DirectPlan>>& pls, int warm = 6, int iters = 24) {
    for (int i = 0; i < warm; ++i) pls[i % pls.size()]->run();
    std::vector<double> ts(iters);
    for (int i = 0; i < iters; ++i) ts[i] = pls[i % pls.size()]->run();
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

int main() {
    DeviceSession sess(qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json"), 1, false);
    DirectRuntime rt(sess.id());
    const uint64_t sram = rt.sram_base();
    const std::string dd = qwen4_direct::bf16_path("direct/mme_descs/");
    const std::string k_new = qwen4_direct::bf16_path("kernels/build_warroom_p3_turbo/");

    // Baseline ELFs
    uint64_t b_fuse_pf = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_warroom_p3/qwen4_hc_fuse_pf_v2.o"));
    uint64_t b_hc_norm = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_turbo_v2/qwen4_hc_norm_elem.o"));
    uint64_t b_hc_col  = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_turbo_v2/qwen4_hc_collapse.o"));
    uint64_t b_route   = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_turbo_v2/qwen4_moe_route.o"));
    uint64_t b_exec    = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_turbo_v2/qwen4_moe_exec.o"));
    uint64_t b_fin     = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build_moe_turbo/qwen4_moe_batched.o"));

    // New Warroom P3 Turbo ELFs
    uint64_t n_fuse_pf = rt.load_tpc_elf(k_new + "qwen4_hc_fuse_pf_v3.o");
    uint64_t n_hc_norm = rt.load_tpc_elf(k_new + "qwen4_hc_norm_elem.o");
    uint64_t n_hc_col  = rt.load_tpc_elf(k_new + "qwen4_hc_collapse.o");
    uint64_t n_route   = rt.load_tpc_elf(k_new + "qwen4_moe_route.o");
    uint64_t n_exec    = rt.load_tpc_elf(k_new + "qwen4_moe_exec.o");
    uint64_t n_fin     = rt.load_tpc_elf(k_new + "qwen4_moe_batched.o");

    float eps_f = 1e-6f; uint32_t eps_u = 0; std::memcpy(&eps_u, &eps_f, 4);
    int fails = 0;
    auto check_bf = [&](const char* nm, const ErrStats& e, double min_cos, double max_rel) {
        bool ok = (e.nans == 0 && e.cos >= min_cos && e.rel_l2 <= max_rel);
        if (!ok) ++fails;
        printf("  [%s] %-42s cos=%.7f  rel_L2=%.3e  max_abs=%.3e  NaN=%d\n",
               ok ? "PASS" : "FAIL", nm, e.cos, e.rel_l2, e.max_abs, e.nans);
    };

    printf("==================================================================================\n");
    printf("PART 1: STRICT FP64 CPU PARITY FOR ALL 6 WARROOM P3 TURBO ELFS (CARD 1)\n");
    printf("==================================================================================\n");
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::normal_distribution<float> nd2(0.0f, 2.5f);
    DeviceMem d_dum(sess.id(), 65536ull);

    // 1. qwen4_hc_fuse_pf_v3.o Sub 0 (unaligned R=131 -> tests aligned 4-stream + leading/trailing tails!) & Sub 1
    {
        const uint32_t R = 131u;
        std::vector<uint16_t> h_X(R * 8192), h_y(R * 2048), h_Xnew(R * 8192), h_Xhat(R * 8192);
        std::vector<float> h_alpha(R * 4), h_w(8192);
        for (auto& v : h_X) v = f2b(nd(rng));
        for (auto& v : h_y) v = f2b(nd(rng));
        for (auto& v : h_alpha) v = 0.5f + 0.5f * std::tanh(nd(rng));
        for (auto& v : h_w) v = 0.7f + 0.3f * std::tanh(nd(rng));

        std::vector<double> ref_Xnew(R * 8192), ref_Xhat(R * 8192);
        for (uint32_t r = 0; r < R; ++r) {
            for (int c = 0; c < 4; ++c) {
                double a = h_alpha[r * 4 + c];
                double sq = 0.0;
                for (int d = 0; d < 2048; ++d) {
                    double xv = b2f(h_X[r * 8192 + c * 2048 + d]) + a * b2f(h_y[r * 2048 + d]);
                    double xbf = b2f(f2b(float(xv)));
                    ref_Xnew[r * 8192 + c * 2048 + d] = xbf;
                    sq += xbf * xbf;
                }
                double rr = 1.0 / std::sqrt(sq / 2048.0 + 1e-6);
                for (int d = 0; d < 2048; ++d) {
                    ref_Xhat[r * 8192 + c * 2048 + d] = ref_Xnew[r * 8192 + c * 2048 + d] * rr * h_w[c * 2048 + d];
                }
            }
        }
        DeviceMem dX(sess.id(), h_X.size() * 2), dy(sess.id(), h_y.size() * 2),
                  da(sess.id(), h_alpha.size() * 4), dw(sess.id(), h_w.size() * 4),
                  dXn(sess.id(), h_X.size() * 2), dXh(sess.id(), h_X.size() * 2);
        rt.upload_sync(h_X.data(), dX.addr(), h_X.size() * 2);
        rt.upload_sync(h_y.data(), dy.addr(), h_y.size() * 2);
        rt.upload_sync(h_alpha.data(), da.addr(), h_alpha.size() * 4);
        rt.upload_sync(h_w.data(), dw.addr(), h_w.size() * 4);

        DirectPlan pl(rt); pl.set_host_code(false);
        std::array<DirectTpcTensor, 6> ts = {
            t2(dX.addr(), DType::BF16, 8192, R), t2(dy.addr(), DType::BF16, 2048, R),
            t2(da.addr(), DType::F32, 4, R), t1(dw.addr(), DType::F32, 8192),
            t2(dXn.addr(), DType::BF16, 8192, R), t2(dXh.addr(), DType::BF16, 8192, R)};
        pl.add_tpc(n_fuse_pf, ts, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24);
        pl.prepare(); pl.run();
        rt.download_sync(dXn.addr(), h_Xnew.data(), h_Xnew.size() * 2);
        rt.download_sync(dXh.addr(), h_Xhat.data(), h_Xhat.size() * 2);
        check_bf("hc_fuse_pf_v3 Sub0 X_new (R=131 exact)", cmp_bf16(h_Xnew, ref_Xnew), 0.999999, 1e-4);
        check_bf("hc_fuse_pf_v3 Sub0 X_hat (R=131)",       cmp_bf16(h_Xhat, ref_Xhat), 0.999990, 5e-3);

        // Sub 1 (`hc_collapse_precomp`, alpha_src=1)
        std::vector<uint16_t> h_up(R * 8192), h_xin(R * 2048);
        std::vector<float> h_rawinj(R * 4), h_aout(R * 4);
        for (auto& v : h_up) v = f2b(nd2(rng));
        for (auto& v : h_rawinj) v = nd2(rng);
        std::vector<double> ref_xin(R * 2048), ref_aout(R * 4);
        for (uint32_t r = 0; r < R; ++r) {
            for (int c = 0; c < 4; ++c) ref_aout[r * 4 + c] = 2.0 / (1.0 + std::exp(-0.25 * h_rawinj[r * 4 + c]));
            for (int d = 0; d < 2048; ++d) {
                double acc = 0.0;
                for (int c = 0; c < 4; ++c) {
                    double u = b2f(h_up[r * 8192 + c * 2048 + d]);
                    double x = b2f(h_Xhat[r * 8192 + c * 2048 + d]);
                    acc += (1.0 / (1.0 + std::exp(-u))) * x;
                }
                ref_xin[r * 2048 + d] = 0.25 * acc;
            }
        }
        DeviceMem dup(sess.id(), h_up.size() * 2), drin(sess.id(), h_rawinj.size() * 4),
                  dxo(sess.id(), h_xin.size() * 2), dao(sess.id(), h_aout.size() * 4);
        rt.upload_sync(h_up.data(), dup.addr(), h_up.size() * 2);
        rt.upload_sync(h_rawinj.data(), drin.addr(), h_rawinj.size() * 4);
        DirectPlan pl1(rt); pl1.set_host_code(false);
        std::array<DirectTpcTensor, 6> ts1 = {
            t2(dXh.addr(), DType::BF16, 8192, R), t2(dup.addr(), DType::BF16, 8192, R),
            t2(drin.addr(), DType::F32, 4, R), t1(d_dum.addr(), DType::F32, 64),
            t2(dxo.addr(), DType::BF16, 2048, R), t2(dao.addr(), DType::F32, 4, R)};
        pl1.add_tpc(n_fuse_pf, ts1, std::array<uint32_t, 2>{eps_u, 1u | (1u << 2)}, 16u * R, 24);
        pl1.prepare(); pl1.run();
        rt.download_sync(dxo.addr(), h_xin.data(), h_xin.size() * 2);
        rt.download_sync(dao.addr(), h_aout.data(), h_aout.size() * 4);
        check_bf("hc_fuse_pf_v3 Sub1 x_in (R=131)", cmp_bf16(h_xin, ref_xin), 0.999990, 5e-3);
        check_bf("hc_fuse_pf_v3 Sub1 alpha (F32)",  cmp_f32(h_aout, ref_aout), 0.999999, 1e-5);

        // 2. qwen4_hc_collapse.o Mode 2 (flags=26 precomp_alpha AND flags=10 inline W_inj!)
        DirectPlan pl2(rt); pl2.set_host_code(false);
        pl2.add_tpc(n_hc_col, ts1, std::array<uint32_t, 2>{eps_u, 2u | 8u | 16u}, R, 24);
        pl2.prepare(); pl2.run();
        rt.download_sync(dxo.addr(), h_xin.data(), h_xin.size() * 2);
        rt.download_sync(dao.addr(), h_aout.data(), h_aout.size() * 4);
        check_bf("hc_collapse Mode2 flags=26 x_in",  cmp_bf16(h_xin, ref_xin), 0.999990, 5e-3);
        check_bf("hc_collapse Mode2 flags=26 alpha", cmp_f32(h_aout, ref_aout), 0.999999, 1e-5);

        std::vector<uint16_t> h_winj(8192 * 4);
        for (auto& v : h_winj) v = f2b(0.02f * nd(rng));
        std::vector<double> ref_a10(R * 4);
        for (uint32_t r = 0; r < R; ++r) {
            for (int c = 0; c < 4; ++c) {
                double dot = 0.0;
                for (int k = 0; k < 8192; ++k) dot += double(b2f(h_Xhat[r * 8192 + k])) * double(b2f(h_winj[c * 8192 + k]));
                ref_a10[r * 4 + c] = 2.0 / (1.0 + std::exp(-0.25 * dot));
            }
        }
        DeviceMem dwi(sess.id(), h_winj.size() * 2);
        rt.upload_sync(h_winj.data(), dwi.addr(), h_winj.size() * 2);
        DirectPlan pl3(rt); pl3.set_host_code(false);
        ts1[2] = t2(dwi.addr(), DType::BF16, 8192, 4);
        pl3.add_tpc(n_hc_col, ts1, std::array<uint32_t, 2>{eps_u, 2u | 8u}, R, 24);
        pl3.prepare(); pl3.run();
        rt.download_sync(dao.addr(), h_aout.data(), h_aout.size() * 4);
        check_bf("hc_collapse Mode2 flags=10 inline alpha", cmp_f32(h_aout, ref_a10), 0.999999, 5e-4);

        // 3. qwen4_hc_norm_elem.o Mode 0 (norm), Mode 1 (silu_div4), Mode 3 (res_inject)
        std::vector<double> ref_m0(R * 8192);
        for (uint32_t r = 0; r < R; ++r)
            for (int c = 0; c < 4; ++c) {
                double sq = 0.0;
                for (int d = 0; d < 2048; ++d) { double v = b2f(h_X[r * 8192 + c * 2048 + d]); sq += v * v; }
                double rr = 1.0 / std::sqrt(sq / 2048.0 + 1e-6);
                for (int d = 0; d < 2048; ++d) ref_m0[r * 8192 + c * 2048 + d] = b2f(h_X[r * 8192 + c * 2048 + d]) * rr * h_w[c * 2048 + d];
            }
        DirectPlan pl_m0(rt); pl_m0.set_host_code(false);
        std::array<DirectTpcTensor, 6> tm0 = {
            t2(dX.addr(), DType::BF16, 8192, R), t1(dw.addr(), DType::F32, 8192),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
            t2(dXh.addr(), DType::BF16, 8192, R), t1(d_dum.addr(), DType::F32, 64)};
        pl_m0.add_tpc(n_hc_norm, tm0, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24);
        pl_m0.prepare(); pl_m0.run();
        rt.download_sync(dXh.addr(), h_Xhat.data(), h_Xhat.size() * 2);
        check_bf("hc_norm_elem Mode0 RMSNorm (R=131)", cmp_bf16(h_Xhat, ref_m0), 0.999990, 5e-3);

        // Mode 1: hc_silu_div4 [256, R]
        std::vector<uint16_t> h_s1i(R * 256), h_s1o(R * 256);
        std::vector<double> ref_s1(R * 256);
        for (size_t i = 0; i < h_s1i.size(); ++i) {
            float x = b2f(f2b(4.0f * nd2(rng)));
            h_s1i[i] = f2b(x);
            double z = 0.25 * x;
            ref_s1[i] = z / (1.0 + std::exp(-z));
        }
        DeviceMem ds1i(sess.id(), h_s1i.size() * 2), ds1o(sess.id(), h_s1o.size() * 2);
        rt.upload_sync(h_s1i.data(), ds1i.addr(), h_s1i.size() * 2);
        DirectPlan pl_m1(rt); pl_m1.set_host_code(false);
        std::array<DirectTpcTensor, 6> tm1 = {
            t2(ds1i.addr(), DType::BF16, 256, R), t1(d_dum.addr(), DType::F32, 64),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
            t2(ds1o.addr(), DType::BF16, 256, R), t1(d_dum.addr(), DType::F32, 64)};
        pl_m1.add_tpc(n_hc_norm, tm1, std::array<uint32_t, 2>{eps_u, 1u}, R, 24);
        pl_m1.prepare(); pl_m1.run();
        rt.download_sync(ds1o.addr(), h_s1o.data(), h_s1o.size() * 2);
        check_bf("hc_norm_elem Mode1 SiLU(0.25*x) (R=131)", cmp_bf16(h_s1o, ref_s1), 0.999990, 5e-3);

        // Mode 3: hc_res_inject
        DirectPlan pl_m3(rt); pl_m3.set_host_code(false);
        std::array<DirectTpcTensor, 6> tm3 = {
            t2(dX.addr(), DType::BF16, 8192, R), t2(dy.addr(), DType::BF16, 2048, R),
            t2(da.addr(), DType::F32, 4, R), t1(d_dum.addr(), DType::F32, 64),
            t2(dXn.addr(), DType::BF16, 8192, R), t1(d_dum.addr(), DType::F32, 64)};
        pl_m3.add_tpc(n_hc_norm, tm3, std::array<uint32_t, 2>{eps_u, 3u}, 4u * R, 24);
        pl_m3.prepare(); pl_m3.run();
        rt.download_sync(dXn.addr(), h_Xnew.data(), h_Xnew.size() * 2);
        check_bf("hc_norm_elem Mode3 res_inject (exact)", cmp_bf16(h_Xnew, ref_Xnew), 0.999999, 1e-4);
    }

    // 4. qwen4_moe_route.o (Sub 0 FP32, Sub 0 BF16 [256, R], Sub 0 FUSED BF16 [1280, R], Sub 2 R=1)
    {
        const uint32_t R = 259u;
        std::vector<float> h_lf32(R * 256);
        std::vector<uint16_t> h_lbf16(R * 256), h_lfused(R * 1280);
        for (uint32_t r = 0; r < R; ++r) {
            for (int e = 0; e < 256; ++e) {
                float v = nd2(rng);
                h_lf32[r * 256 + e] = v;
                uint16_t b = f2b(v);
                h_lbf16[r * 256 + e] = b;
                h_lfused[r * 1280 + e] = b;
            }
            // Inject deliberate exact ties in BF16!
            h_lbf16[r * 256 + 77] = h_lbf16[r * 256 + 13];
            h_lfused[r * 1280 + 77] = h_lfused[r * 1280 + 13];
            for (int c = 256; c < 1280; ++c) h_lfused[r * 1280 + c] = f2b(nd(rng));
        }
        DeviceMem dlf(sess.id(), h_lf32.size() * 4), dlb(sess.id(), h_lbf16.size() * 2),
                  dlfu(sess.id(), h_lfused.size() * 2), dti(sess.id(), R * 8 * 4), dtw(sess.id(), R * 8 * 4);
        rt.upload_sync(h_lf32.data(), dlf.addr(), h_lf32.size() * 4);
        rt.upload_sync(h_lbf16.data(), dlb.addr(), h_lbf16.size() * 2);
        rt.upload_sync(h_lfused.data(), dlfu.addr(), h_lfused.size() * 2);

        auto test_route = [&](const char* nm, uint64_t addr, DType dt, uint32_t d0, uint32_t flg, bool is_bf) {
            DirectPlan pl(rt); pl.set_host_code(false);
            std::array<DirectTpcTensor, 8> tr = {
                t2(addr, dt, d0, R), t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
                t1(d_dum.addr(), DType::I32, 64), t1(d_dum.addr(), DType::F32, 64),
                t2(dti.addr(), DType::I32, 8, R), t2(dtw.addr(), DType::F32, 8, R), t1(d_dum.addr(), DType::I32, 64)};
            pl.add_tpc(n_route, tr, std::array<uint32_t, 4>{0u, 0u, R, flg}, R, 24);
            pl.prepare(); pl.run();
            std::vector<int32_t> g_i(R * 8); std::vector<float> g_w(R * 8);
            rt.download_sync(dti.addr(), g_i.data(), g_i.size() * 4);
            rt.download_sync(dtw.addr(), g_w.data(), g_w.size() * 4);
            int idx_mism = 0; double max_we = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                std::vector<std::pair<double, int>> v(256);
                for (int e = 0; e < 256; ++e) {
                    double lv = is_bf ? double(b2f(d0 == 1280 ? h_lfused[r * 1280 + e] : h_lbf16[r * 256 + e]))
                                      : double(h_lf32[r * 256 + e]);
                    v[e] = {lv, e};
                }
                std::sort(v.begin(), v.end(), [](auto& a, auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                double mx = v[0].first, sw = 0.0;
                double ew[8];
                for (int k = 0; k < 8; ++k) { ew[k] = std::exp(v[k].first - mx); sw += ew[k]; }
                for (int k = 0; k < 8; ++k) {
                    if (g_i[r * 8 + k] != v[k].second) ++idx_mism;
                    max_we = std::max(max_we, std::fabs(double(g_w[r * 8 + k]) - ew[k] / sw));
                }
            }
            bool ok = (is_bf ? (idx_mism == 0 && max_we < 1e-5) : (idx_mism <= 2 && max_we < 1e-4));
            if (!ok) ++fails;
            printf("  [%s] %-42s idx_mism=%d/%u  max_w_err=%.3e\n", ok ? "PASS" : "FAIL", nm, idx_mism, R * 8, max_we);
        };
        test_route("moe_route Sub0 FP32 [256, R=259]",        dlf.addr(),  DType::F32,  256,  0u,  false);
        test_route("moe_route Sub0 BF16 [256, R=259] exact",  dlb.addr(),  DType::BF16, 256,  32u, true);
        test_route("moe_route Sub0 FUSED BF16 [1280, R=259]", dlfu.addr(), DType::BF16, 1280, 32u, true);

        // 5. qwen4_moe_exec.o Mode 2 SwiGLU on BOTH standard [1024, R] AND FUSED [1280, R]!
        std::vector<uint16_t> h_gu(R * 1024), h_swi(R * 512);
        std::vector<double> ref_swi(R * 512);
        for (uint32_t r = 0; r < R; ++r) {
            for (int c = 0; c < 512; ++c) {
                uint16_t gb = h_lfused[r * 1280 + 256 + c];
                uint16_t ub = h_lfused[r * 1280 + 768 + c];
                h_gu[r * 1024 + c] = gb;
                h_gu[r * 1024 + 512 + c] = ub;
                double g = b2f(gb), u = b2f(ub);
                ref_swi[r * 512 + c] = (g / (1.0 + std::exp(-g))) * u;
            }
        }
        DeviceMem dgu(sess.id(), h_gu.size() * 2), dsw(sess.id(), h_swi.size() * 2);
        rt.upload_sync(h_gu.data(), dgu.addr(), h_gu.size() * 2);
        for (int fused : {0, 1}) {
            DirectPlan pl(rt); pl.set_host_code(false);
            std::array<DirectTpcTensor, 8> tw = {
                t2(fused ? dlfu.addr() : dgu.addr(), DType::BF16, fused ? 1280u : 1024u, R),
                t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
                t1(d_dum.addr(), DType::I32, 64), t1(d_dum.addr(), DType::F32, 64),
                t2(dsw.addr(), DType::BF16, 512, R),
                t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64)};
            pl.add_tpc(n_exec, tw, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, R, 24);
            pl.prepare(); pl.run();
            rt.download_sync(dsw.addr(), h_swi.data(), h_swi.size() * 2);
            check_bf(fused ? "moe_exec Mode2 SwiGLU FUSED [1280, R]" : "moe_exec Mode2 SwiGLU [1024, R]",
                     cmp_bf16(h_swi, ref_swi), 0.999990, 5e-3);
        }
    }

    // 6. qwen4_moe_batched.o Mode 6 Fast Path A (`fin_whole` R=259) + Fast Path B (`split_c=3` R=8 decode)
    {
        const uint32_t R = 259u, n_dn = 2048u;
        std::vector<uint16_t> h_dn(n_dn * 2048), h_xin(R * 2048), h_sgw(2048), h_shdn(R * 2048), h_out(R * 2048);
        std::vector<int32_t> h_sl(R * 8);
        std::vector<float> h_tw(R * 8);
        for (auto& v : h_dn) v = f2b(0.5f * nd(rng));
        for (auto& v : h_xin) v = f2b(0.1f * nd(rng));
        for (auto& v : h_sgw) v = f2b(0.1f * nd(rng));
        for (auto& v : h_shdn) v = f2b(0.5f * nd(rng));
        for (uint32_t r = 0; r < R; ++r) {
            for (int j = 0; j < 8; ++j) {
                h_sl[r * 8 + j] = (r == 5 && j >= 5) ? -1 : int32_t((r * 73u + j * 197u) % n_dn);
                h_tw[r * 8 + j] = 0.05f + 0.03f * j;
            }
        }
        std::vector<double> ref_fin(R * 2048);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (int c = 0; c < 2048; ++c) dot += double(b2f(h_xin[r * 2048 + c])) * double(b2f(h_sgw[c]));
            double sg = 1.0 / (1.0 + std::exp(-dot));
            for (int c = 0; c < 2048; ++c) {
                double acc = sg * double(b2f(h_shdn[r * 2048 + c]));
                for (int j = 0; j < 8; ++j) {
                    int fi = h_sl[r * 8 + j];
                    if (fi >= 0) acc += double(h_tw[r * 8 + j]) * double(b2f(h_dn[size_t(fi) * 2048 + c]));
                }
                ref_fin[r * 2048 + c] = acc;
            }
        }
        DeviceMem ddn(sess.id(), h_dn.size() * 2), dxi(sess.id(), h_xin.size() * 2), dgw(sess.id(), h_sgw.size() * 2),
                  dsl(sess.id(), h_sl.size() * 4), dtw(sess.id(), h_tw.size() * 4), dsd(sess.id(), h_shdn.size() * 2),
                  dout(sess.id(), h_out.size() * 2);
        rt.upload_sync(h_dn.data(), ddn.addr(), h_dn.size() * 2);
        rt.upload_sync(h_xin.data(), dxi.addr(), h_xin.size() * 2);
        rt.upload_sync(h_sgw.data(), dgw.addr(), h_sgw.size() * 2);
        rt.upload_sync(h_sl.data(), dsl.addr(), h_sl.size() * 4);
        rt.upload_sync(h_tw.data(), dtw.addr(), h_tw.size() * 4);
        rt.upload_sync(h_shdn.data(), dsd.addr(), h_shdn.size() * 2);

        DirectPlan pl(rt); pl.set_host_code(false);
        std::array<DirectTpcTensor, 8> tf = {
            t2(ddn.addr(), DType::BF16, 2048, n_dn), t2(dxi.addr(), DType::BF16, 2048, R),
            t1(dgw.addr(), DType::BF16, 2048), t2(dsl.addr(), DType::I32, 8, R),
            t2(dtw.addr(), DType::F32, 8, R), t2(dout.addr(), DType::BF16, 2048, R),
            t1(d_dum.addr(), DType::F32, 64), t2(dsd.addr(), DType::BF16, 2048, R)};
        pl.add_tpc(n_fin, tf, std::array<uint32_t, 4>{R, 1u, 0u, 6u | (1u << 3) | (1u << 5)}, R, 24);
        pl.prepare(); pl.run();
        rt.download_sync(dout.addr(), h_out.data(), h_out.size() * 2);
        check_bf("moe_batched Mode6 fin_whole (R=259)", cmp_bf16(h_out, ref_fin), 0.999995, 3e-3);

        // Fast Path B: split_c=3 R=8 decode check!
        DirectPlan plb(rt); plb.set_host_code(false);
        plb.add_tpc(n_fin, tf, std::array<uint32_t, 4>{8u, 3u, 0u, 6u | (1u << 3) | (1u << 5)}, 24u, 24);
        plb.prepare(); plb.run();
        std::vector<uint16_t> h_out8(8 * 2048);
        rt.download_sync(dout.addr(), h_out8.data(), h_out8.size() * 2);
        std::vector<double> ref8(ref_fin.begin(), ref_fin.begin() + 8 * 2048);
        check_bf("moe_batched Mode6 split_c=3 R=8 decode", cmp_bf16(h_out8, ref8), 0.999995, 3e-3);
    }

    printf("\n==> PART 1 PARITY SUMMARY: %s (failures = %d)\n", fails == 0 ? "ALL PASS!" : "FAILED!", fails);
    if (fails > 0) return 1;

    // =========================================================================
    // PART 2: COLD-HBM BEFORE vs AFTER BENCHMARKS ON CARD 1
    // =========================================================================
    printf("\n==================================================================================\n");
    printf("PART 2: COLD-HBM BEFORE vs AFTER PER-KERNEL & FULL-PIPELINE BENCHMARK (CARD 1)\n");
    printf("==================================================================================\n");

    auto m_hcd1k = MmeTemplate::load_dir(dd + "hc_down_bf16_R1024");
    auto m_hcu1k = MmeTemplate::load_dir(dd + "hc_up_bf16_R1024");
    auto m_inj1k = MmeTemplate::load_dir(dd + "hc_inj_f32_R1024");
    auto m_rt1k  = MmeTemplate::load_dir(dd + "moe_router_f32_R1024");
    auto m_shgu1k= MmeTemplate::load_dir(dd + "gemm_2048x1024_bf16_R1024");
    auto m_shdn1k= MmeTemplate::load_dir(dd + "gemm_512x2048_bf16_R1024");
    auto m_f1280 = MmeTemplate::load_dir(dd + "gemm_2048x1280_bf16_R1024");

    constexpr uint64_t MiB = 1024ull * 1024ull;
    constexpr int NB = 12;
    DeviceMem d_X(sess.id(),     8192ull * 8192ull * 2ull);
    DeviceMem d_bo(sess.id(),    8192ull * 2048ull * 2ull);
    DeviceMem d_att_a(sess.id(), 8192ull * 4ull * 4ull);
    DeviceMem d_xin(sess.id(),   8192ull * 2048ull * 2ull);
    DeviceMem d_alpha(sess.id(), 8192ull * 4ull * 4ull);
    DeviceMem d_tidx(sess.id(),  8192ull * 8ull * 4ull);
    DeviceMem d_tw(sess.id(),    8192ull * 8ull * 4ull);
    DeviceMem d_sh_gu(sess.id(), 8192ull * 1024ull * 2ull);
    DeviceMem d_sh_dn(sess.id(), 8192ull * 2048ull * 2ull);
    DeviceMem d_bank1(sess.id(), 40ull * MiB);

    const uint64_t sz_wdown = 8192ull * 256ull * 2ull;
    const uint64_t sz_wup   = 256ull  * 8192ull * 2ull;
    const uint64_t sz_winj  = 8192ull * 4ull * 2ull;
    const uint64_t sz_wrt   = 2048ull * 256ull * 2ull;
    const uint64_t sz_wgu   = 2048ull * 1024ull * 2ull;
    const uint64_t sz_w1280 = 2048ull * 1280ull * 2ull;
    const uint64_t sz_wdn   = 512ull  * 2048ull * 2ull;
    const uint64_t sz_wnorm = 8192ull * 4ull;
    DeviceMem d_wdown(sess.id(), NB * sz_wdown), d_wup(sess.id(), NB * sz_wup),
              d_winj(sess.id(),  NB * sz_winj),  d_wrt(sess.id(), NB * sz_wrt),
              d_wgu(sess.id(),   NB * sz_wgu),   d_w1280(sess.id(), NB * sz_w1280),
              d_wdn(sess.id(),   NB * sz_wdn),   d_wnorm(sess.id(), NB * sz_wnorm);

    auto bench_pair = [&](const char* nm, uint64_t kb, uint64_t kn,
                          std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs, uint32_t items) {
        auto run1 = [&](uint64_t isa) {
            DirectPlan pl(rt); pl.set_host_code(false);
            constexpr int NREP = 8;
            for (int r = 0; r < NREP; ++r)
                pl.add_tpc(isa, ts, srfs, items, 24, r == 0 ? -1 : r - 1, r == 0 ? 0u : 24u, r + 1 < NREP ? r : -1);
            pl.prepare();
            return median_us(pl) / double(NREP);
        };
        double ub = run1(kb), un = run1(kn);
        printf("  %-38s : %6.2f -> %6.2f us (%4.2fx) | 40L: %5.3f -> %5.3f us/tok (%+5.3f)\n",
               nm, ub, un, ub / un, ub * 40.0 / 1024.0, un * 40.0 / 1024.0, (un - ub) * 40.0 / 1024.0);
    };

    printf("\n  --- Individual TPC Kernels @ R=1024 (BEFORE -> AFTER) ---\n");
    {
        std::array<DirectTpcTensor, 6> t = {
            t2(d_X.addr(), DType::BF16, 8192, 1024), t2(d_bo.addr(), DType::BF16, 2048, 1024),
            t2(d_att_a.addr(), DType::F32, 4, 1024), t1(d_wnorm.addr(), DType::F32, 8192),
            t2(d_X.addr(), DType::BF16, 8192, 1024), t2(sram, DType::BF16, 8192, 1024)};
        bench_pair("hc_fuse_pf Sub0 (->SRAM)", b_fuse_pf, n_fuse_pf, t, std::array<uint32_t, 2>{eps_u, 0u}, 4096u);
        t[5] = t2(d_bank1.addr(), DType::BF16, 8192, 1024);
        bench_pair("hc_fuse_pf Sub0 (->HBM)",  b_fuse_pf, n_fuse_pf, t, std::array<uint32_t, 2>{eps_u, 0u}, 4096u);
    }
    {
        std::array<DirectTpcTensor, 6> t = {
            t2(d_X.addr(), DType::BF16, 8192, 1024), t1(d_wnorm.addr(), DType::F32, 8192),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
            t2(sram, DType::BF16, 8192, 1024), t1(d_dum.addr(), DType::F32, 64)};
        bench_pair("hc_norm_elem Mode0 (->SRAM)", b_hc_norm, n_hc_norm, t, std::array<uint32_t, 2>{eps_u, 0u}, 4096u);
    }
    {
        std::array<DirectTpcTensor, 6> t = {
            t2(sram + 32 * MiB, DType::BF16, 256, 1024), t1(d_dum.addr(), DType::F32, 64),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64),
            t2(sram + 33 * MiB, DType::BF16, 256, 1024), t1(d_dum.addr(), DType::F32, 64)};
        bench_pair("hc_norm_elem Mode1 SiLU(0.25*x)", b_hc_norm, n_hc_norm, t, std::array<uint32_t, 2>{eps_u, 1u}, 1024u);
    }
    {
        std::array<DirectTpcTensor, 6> t = {
            t2(sram, DType::BF16, 8192, 1024), t2(sram + 16 * MiB, DType::BF16, 8192, 1024),
            t2(sram + 34 * MiB, DType::F32, 4, 1024), t1(d_dum.addr(), DType::F32, 64),
            t2(d_xin.addr(), DType::BF16, 2048, 1024), t2(d_alpha.addr(), DType::F32, 4, 1024)};
        bench_pair("hc_collapse Mode2 (Bank0 SRAM)", b_hc_col, n_hc_col, t, std::array<uint32_t, 2>{eps_u, 2u | 8u | 16u}, 1024u);
        t[0] = t2(d_bank1.addr(), DType::BF16, 8192, 1024);
        t[1] = t2(d_bank1.addr() + 16 * MiB, DType::BF16, 8192, 1024);
        bench_pair("hc_collapse Mode2 (Bank1 HBM)",  b_hc_col, n_hc_col, t, std::array<uint32_t, 2>{eps_u, 2u | 8u | 16u}, 1024u);
    }
    {
        std::array<DirectTpcTensor, 8> t = {
            t2(sram + 33 * MiB, DType::F32, 256, 1024), t1(d_dum.addr(), DType::F32, 64),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64),
            t1(d_dum.addr(), DType::F32, 64), t2(d_tidx.addr(), DType::I32, 8, 1024),
            t2(d_tw.addr(), DType::F32, 8, 1024), t1(d_dum.addr(), DType::I32, 64)};
        bench_pair("moe_route Sub0 (F32 SRAM)",  b_route, n_route, t, std::array<uint32_t, 4>{0u, 0u, 1024u, 0u}, 1024u);
        t[0] = t2(sram + 33 * MiB, DType::BF16, 1280, 1024);
        bench_pair("moe_route Sub0 (BF16 [1280])", b_route, n_route, t, std::array<uint32_t, 4>{0u, 0u, 1024u, 32u}, 1024u);
    }
    {
        std::array<DirectTpcTensor, 8> t = {
            t2(d_sh_gu.addr(), DType::BF16, 1024, 1024), t1(d_dum.addr(), DType::F32, 64),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64),
            t1(d_dum.addr(), DType::F32, 64), t2(sram, DType::BF16, 512, 1024),
            t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64)};
        bench_pair("moe_exec Mode2 SwiGLU (HBM->SRAM)", b_exec, n_exec, t, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, 1024u);
        t[0] = t2(sram + 2 * MiB, DType::BF16, 1024, 1024);
        bench_pair("moe_exec Mode2 SwiGLU (SRAM->SRAM)", b_exec, n_exec, t, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, 1024u);
    }

    printf("\n  --- Full Pipelined 4K Tile (Cold-HBM, Exact qwen4_model.cpp Schedule!) ---\n");
    auto bench_pipe = [&](const char* label, bool use_new, bool fuse_res, bool embed_gu, bool fuse_1280) {
        uint64_t kf = use_new ? n_fuse_pf : b_fuse_pf;
        uint64_t kn = use_new ? n_hc_norm : b_hc_norm;
        uint64_t kc = use_new ? n_hc_col  : b_hc_col;
        uint64_t kr = use_new ? n_route   : b_route;
        uint64_t ke = use_new ? n_exec    : b_exec;
        constexpr uint32_t R1k = 1024u, N1k = 4u;
        std::vector<std::unique_ptr<DirectPlan>> pls(NB);
        for (int bk = 0; bk < NB; ++bk) {
            pls[bk] = std::make_unique<DirectPlan>(rt);
            pls[bk]->set_host_code(false);
            auto& pl = *pls[bk];
            uint64_t wd = d_wdown.addr() + bk * sz_wdown, wu = d_wup.addr() + bk * sz_wup;
            uint64_t wi = d_winj.addr()  + bk * sz_winj,  wr = d_wrt.addr() + bk * sz_wrt;
            uint64_t wg = d_wgu.addr()   + bk * sz_wgu,   w12 = d_w1280.addr() + bk * sz_w1280;
            uint64_t wdn = d_wdn.addr()  + bk * sz_wdn,   wn = d_wnorm.addr() + bk * sz_wnorm;
            std::array<uint64_t, 2> s_xh = {sram, d_bank1.addr()};
            std::array<uint64_t, 2> s_up = {sram + 16 * MiB, d_bank1.addr() + 16 * MiB};
            std::array<uint64_t, 2> s_hd = {sram + 32 * MiB, sram + 33 * MiB};
            std::array<uint64_t, 2> s_hu = {sram + 34 * MiB, sram + 35 * MiB};
            std::array<uint64_t, 2> s_rl = {sram + 36 * MiB, sram + 39 * MiB}; // 3 MiB each -> fits [1280,1024] BF16 (2.5 MiB)!
            std::array<uint64_t, 2> s_inj= {sram + 42 * MiB, sram + 42 * MiB + 65536};
            std::array<uint64_t, 2> s_h  = {sram + 43 * MiB, sram + 44 * MiB};
            int sob = 0;
            int s_n[N1k], s_d[N1k], s_s[N1k], s_u[N1k], s_c[N1k];
            for (uint32_t k = 0; k < N1k; ++k) { s_n[k]=sob++; s_d[k]=sob++; s_s[k]=sob++; s_u[k]=sob++; s_c[k]=sob++; }
            int s_rlast = sob++;
            int s_sw[N1k];
            for (uint32_t k = 0; k < N1k; ++k) s_sw[k] = fuse_1280 ? sob++ : -1;
            auto tx  = [&](uint32_t k) { return d_X.addr()     + uint64_t(k) * R1k * 8192 * 2; };
            auto tbo = [&](uint32_t k) { return d_bo.addr()    + uint64_t(k) * R1k * 2048 * 2; };
            auto taa = [&](uint32_t k) { return d_att_a.addr() + uint64_t(k) * R1k * 4 * 4; };
            auto txi = [&](uint32_t k) { return d_xin.addr()   + uint64_t(k) * R1k * 2048 * 2; };
            auto tal = [&](uint32_t k) { return d_alpha.addr() + uint64_t(k) * R1k * 4 * 4; };
            auto tti = [&](uint32_t k) { return d_tidx.addr()  + uint64_t(k) * R1k * 8 * 4; };
            auto ttw = [&](uint32_t k) { return d_tw.addr()    + uint64_t(k) * R1k * 8 * 4; };
            auto tsg = [&](uint32_t k) { return d_sh_gu.addr() + uint64_t(k) * R1k * 1024 * 2; };
            auto tsd = [&](uint32_t k) { return d_sh_dn.addr() + uint64_t(k) * R1k * 2048 * 2; };
            auto emit_norm = [&](uint32_t k, int ws, uint32_t wt) {
                uint32_t b = k & 1u;
                if (fuse_res) {
                    std::array<DirectTpcTensor, 6> tn = {t2(tx(k), DType::BF16, 8192, R1k), t2(tbo(k), DType::BF16, 2048, R1k),
                        t2(taa(k), DType::F32, 4, R1k), t1(wn, DType::F32, 8192), t2(tx(k), DType::BF16, 8192, R1k), t2(s_xh[b], DType::BF16, 8192, R1k)};
                    pl.add_tpc(kf, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R1k, 24, ws, wt, s_n[k]);
                } else {
                    std::array<DirectTpcTensor, 6> tn = {t2(tx(k), DType::BF16, 8192, R1k), t1(wn, DType::F32, 8192),
                        t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64), t2(s_xh[b], DType::BF16, 8192, R1k), t1(d_dum.addr(), DType::F32, 64)};
                    pl.add_tpc(kn, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R1k, 24, ws, wt, s_n[k]);
                }
            };
            auto emit_silu = [&](uint32_t k) {
                uint32_t b = k & 1u;
                std::array<DirectTpcTensor, 6> ts = {t2(s_hd[b], DType::BF16, 256, R1k), t1(d_dum.addr(), DType::F32, 64),
                    t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64), t2(s_hu[b], DType::BF16, 256, R1k), t1(d_dum.addr(), DType::F32, 64)};
                pl.add_tpc(kn, ts, std::array<uint32_t, 2>{eps_u, 1u}, R1k, 24, s_d[k], m_hcd1k.signal_count, s_s[k]);
            };
            auto emit_col = [&](uint32_t k, uint32_t extra) {
                uint32_t b = k & 1u;
                uint32_t ut = m_hcu1k.signal_count + m_inj1k.signal_count + extra;
                std::array<DirectTpcTensor, 6> tc = {t2(s_xh[b], DType::BF16, 8192, R1k), t2(s_up[b], DType::BF16, 8192, R1k),
                    t2(s_inj[b], DType::F32, 4, R1k), t1(d_dum.addr(), DType::F32, 64), t2(txi(k), DType::BF16, 2048, R1k), t2(tal(k), DType::F32, 4, R1k)};
                pl.add_tpc(kc, tc, std::array<uint32_t, 2>{eps_u, 2u | 8u | 16u}, R1k, 24, s_u[k], ut, s_c[k]);
            };
            auto emit_rt = [&](uint32_t k, int ws, uint32_t wt) {
                uint32_t b = k & 1u;
                std::array<DirectTpcTensor, 8> tr = {
                    t2(s_rl[b], fuse_1280 ? DType::BF16 : DType::F32, fuse_1280 ? 1280u : 256u, R1k),
                    t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64),
                    t1(d_dum.addr(), DType::F32, 64), t2(tti(k), DType::I32, 8, R1k), t2(ttw(k), DType::F32, 8, R1k), t1(d_dum.addr(), DType::I32, 64)};
                pl.add_tpc(kr, tr, std::array<uint32_t, 4>{0u, 0u, R1k, fuse_1280 ? 32u : 0u}, R1k, 24, ws, wt, -1);
                if (fuse_1280) {
                    // Also run SwiGLU directly from SRAM [1280, R1k] -> s_h[b] + MME sh_dn! (Full route + shared MLP fused!)
                    std::array<DirectTpcTensor, 8> tw = {
                        t2(s_rl[b], DType::BF16, 1280, R1k), t1(d_dum.addr(), DType::F32, 64),
                        t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64),
                        t1(d_dum.addr(), DType::F32, 64), t2(s_h[b], DType::BF16, 512, R1k),
                        t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64)};
                    pl.add_tpc(ke, tw, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, R1k, 24, -1, 0u, s_sw[k]);
                    pl.add_mme(m_shdn1k, s_h[b], wdn, tsd(k), 0, s_sw[k], 24u, -1);
                }
            };
            const uint32_t rt_sig = fuse_1280 ? m_f1280.signal_count : m_rt1k.signal_count;
            emit_norm(0, -1, 0);
            pl.add_mme(m_hcd1k, s_xh[0], wd, s_hd[0], 0, s_n[0], 24u, s_d[0]);
            pl.add_mme(m_inj1k, s_xh[0], wi, s_inj[0], 0, s_n[0], 24u, s_u[0]);
            emit_silu(0);
            pl.add_mme(m_hcu1k, s_hu[0], wu, s_up[0], 0, s_s[0], 24u, s_u[0]);
            for (uint32_t k = 1; k < N1k; ++k) {
                uint32_t b = k & 1u, pb = b ^ 1u;
                emit_norm(k, k >= 2 ? s_c[k - 2] : -1, k >= 2 ? 24u : 0u);
                pl.add_mme(m_hcd1k, s_xh[b], wd, s_hd[b], 0, s_n[k], 24u, s_d[k]);
                pl.add_mme(m_inj1k, s_xh[b], wi, s_inj[b], 0, s_n[k], 24u, s_u[k]);
                emit_col(k - 1, k >= 2 ? rt_sig : 0u);
                if (fuse_1280) {
                    pl.add_mme(m_f1280, txi(k - 1), w12, s_rl[pb], 0, s_c[k - 1], 24u, s_u[k]);
                } else {
                    pl.add_mme(m_rt1k, txi(k - 1), wr, s_rl[pb], 0, s_c[k - 1], 24u, s_u[k]);
                    if (embed_gu) pl.add_mme(m_shgu1k, txi(k - 1), wg, tsg(k - 1), 0, -1, 0u, -1);
                }
                emit_silu(k);
                if (k >= 2) emit_rt(k - 2, -1, 0u);
                pl.add_mme(m_hcu1k, s_hu[b], wu, s_up[b], 0, s_s[k], 24u, s_u[k]);
            }
            emit_col(N1k - 1, rt_sig);
            if (fuse_1280) {
                pl.add_mme(m_f1280, txi(N1k - 1), w12, s_rl[(N1k - 1) & 1u], 0, s_c[N1k - 1], 24u, s_rlast);
            } else {
                pl.add_mme(m_rt1k, txi(N1k - 1), wr, s_rl[(N1k - 1) & 1u], 0, s_c[N1k - 1], 24u, s_rlast);
                if (embed_gu) pl.add_mme(m_shgu1k, txi(N1k - 1), wg, tsg(N1k - 1), 0, -1, 0u, -1);
            }
            emit_rt(N1k - 2, -1, 0u);
            emit_rt(N1k - 1, s_rlast, rt_sig);
            pl.prepare();
        }
        double us = cold_median_us(pls);
        printf("  %-46s : %6.2f us/4K (%6.2f us/1K) | 40L = %5.3f us/tok\n",
               label, us, us / 4.0, us * 40.0 / 4096.0);
        return us;
    };

    double u_rb  = bench_pipe("BEFORE mlp_route_1k_pipe (fuse=1, embed_gu=1)", false, true,  true,  false);
    double u_rn  = bench_pipe("AFTER  mlp_route_1k_pipe (fuse=1, embed_gu=1)", true,  true,  true,  false);
    double u_r0b = bench_pipe("BEFORE mlp_route_1k_pipe (fuse=0, embed_gu=1)", false, false, true,  false);
    double u_r0n = bench_pipe("AFTER  mlp_route_1k_pipe (fuse=0, embed_gu=1)", true,  false, true,  false);
    double u_f12 = bench_pipe("AFTER  ALL-IN-ONE FUSED 1280 + SwiGLU + sh_dn!", true, true,  false, true);
    printf("  ==> Drop-In mlp_route_1k_pipe (fuse=1) speedup: %.2fx (40L: %.3f -> %.3f us/tok, %+.3f us/tok!)\n",
           u_rb / u_rn, u_rb * 40.0 / 4096.0, u_rn * 40.0 / 4096.0, (u_rn - u_rb) * 40.0 / 4096.0);
    printf("  ==> Drop-In mlp_route_1k_pipe (fuse=0) speedup: %.2fx (40L: %.3f -> %.3f us/tok, %+.3f us/tok!)\n",
           u_r0b / u_r0n, u_r0b * 40.0 / 4096.0, u_r0n * 40.0 / 4096.0, (u_r0n - u_r0b) * 40.0 / 4096.0);

    // mlp_shared_pipe (4K, gu_precomp=1) BEFORE vs AFTER
    for (int use_new : {0, 1}) {
        constexpr uint32_t R1k = 1024u, N1k = 4u;
        std::vector<std::unique_ptr<DirectPlan>> pls(NB);
        for (int bk = 0; bk < NB; ++bk) {
            pls[bk] = std::make_unique<DirectPlan>(rt);
            pls[bk]->set_host_code(false);
            auto& pl = *pls[bk];
            uint64_t wd = d_wdn.addr() + bk * sz_wdn;
            uint64_t s_h[2] = {sram + 4 * MiB, sram + 5 * MiB};
            int sob = 0, s_w[N1k], s_d[N1k];
            for (uint32_t t = 0; t < N1k; ++t) { s_w[t] = sob++; s_d[t] = (t + 2 < N1k) ? sob++ : -1; }
            for (uint32_t t = 0; t < N1k; ++t) {
                uint32_t b = t & 1u;
                std::array<DirectTpcTensor, 8> tw = {t2(d_sh_gu.addr() + t * R1k * 1024 * 2, DType::BF16, 1024, R1k),
                    t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64),
                    t1(d_dum.addr(), DType::F32, 64), t2(s_h[b], DType::BF16, 512, R1k),
                    t1(d_dum.addr(), DType::F32, 64), t1(d_dum.addr(), DType::I32, 64)};
                pl.add_tpc(use_new ? n_exec : b_exec, tw, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, R1k, 24,
                           t >= 2 ? s_d[t - 2] : -1, t >= 2 ? m_shdn1k.signal_count : 0u, s_w[t]);
                pl.add_mme(m_shdn1k, s_h[b], wd, d_sh_dn.addr() + t * R1k * 2048 * 2, 0, s_w[t], 24u, s_d[t]);
            }
            pl.prepare();
        }
        double us = cold_median_us(pls);
        printf("  %-46s : %6.2f us/4K (%6.2f us/1K) | 40L = %5.3f us/tok\n",
               use_new ? "AFTER  mlp_shared_pipe (4K, gu_precomp=1)" : "BEFORE mlp_shared_pipe (4K, gu_precomp=1)",
               us, us / 4.0, us * 40.0 / 4096.0);
    }
    printf("  (Compare ALL-IN-ONE FUSED 1280 %.3f us/tok vs separate route+shared!)\n", u_f12 * 40.0 / 4096.0);

    // Fin_whole cold-HBM BEFORE vs AFTER (256 MiB dn_all, R=8192!)
    printf("\n  --- MoE fin_whole (Mode 6) Cold-HBM @ R=8192 (256 MiB dn_all!) ---\n");
    {
        constexpr uint32_t Rf = 8192u, n_dn_rows = 65536u;
        DeviceMem d_dn_all(sess.id(), uint64_t(n_dn_rows) * 2048ull * 2ull);
        DeviceMem d_tslots(sess.id(), uint64_t(Rf) * 8ull * 4ull);
        DeviceMem d_sgw(sess.id(), 2048ull * 2ull);
        std::vector<int32_t> h_slots(Rf * 8);
        std::vector<float> h_tw_v(Rf * 8, 0.125f);
        for (uint32_t r = 0; r < Rf; ++r)
            for (int j = 0; j < 8; ++j)
                h_slots[r * 8 + j] = int32_t((((r * 37u + j * 31u + (r >> 5) * 13u) & 255u) * 256u) + (r & 255u));
        rt.upload_sync(h_slots.data(), d_tslots.addr(), h_slots.size() * 4);
        rt.upload_sync(h_tw_v.data(), d_tw.addr(), h_tw_v.size() * 4);

        for (int bo_only : {1, 0}) {
            auto run_fin = [&](uint64_t kf, uint64_t kn) {
                DirectPlan pl(rt); pl.set_host_code(false);
                uint64_t bo_dst = bo_only ? d_bo.addr() : sram;
                std::array<DirectTpcTensor, 8> tf = {
                    t2(d_dn_all.addr(), DType::BF16, 2048, n_dn_rows), t2(d_xin.addr(), DType::BF16, 2048, Rf),
                    t1(d_sgw.addr(), DType::BF16, 2048), t2(d_tslots.addr(), DType::I32, 8, Rf),
                    t2(d_tw.addr(), DType::F32, 8, Rf), t2(bo_dst, DType::BF16, 2048, Rf),
                    t1(d_dum.addr(), DType::F32, 64), t2(d_sh_dn.addr(), DType::BF16, 2048, Rf)};
                pl.add_tpc(kf, tf, std::array<uint32_t, 4>{Rf, 1u, 0u, 6u | (1u << 3) | (1u << 5)}, Rf, 24, -1, 0u, bo_only ? -1 : 0);
                if (!bo_only) {
                    std::array<DirectTpcTensor, 6> ti = {
                        t2(d_X.addr(), DType::BF16, 8192, Rf), t2(bo_dst, DType::BF16, 2048, Rf),
                        t2(d_alpha.addr(), DType::F32, 4, Rf), t1(d_dum.addr(), DType::F32, 64),
                        t2(d_X.addr(), DType::BF16, 8192, Rf), t1(d_dum.addr(), DType::F32, 64)};
                    pl.add_tpc(kn, ti, std::array<uint32_t, 2>{eps_u, 3u}, 4u * Rf, 24, 0, 24u, -1);
                }
                pl.prepare();
                return median_us(pl, 3, 15);
            };
            double ub = run_fin(b_fin, b_hc_norm), un = run_fin(n_fin, n_hc_norm);
            double hbm_mb = bo_only ? (double(Rf) * 44.0 / 1024.0) : (double(Rf) * 72.0 / 1024.0);
            printf("  fin_whole R=8192 (bo_only=%d) : %6.2f -> %6.2f us (%4.2fx) | 40L: %5.3f -> %5.3f us/tok (%+5.3f) | %.0f -> %.0f GB/s\n",
                   bo_only, ub, un, ub / un, ub * 40.0 / double(Rf), un * 40.0 / double(Rf),
                   (un - ub) * 40.0 / double(Rf),
                   (hbm_mb * 1024.0 * 1024.0 / 1e9) / (ub / 1e6), (hbm_mb * 1024.0 * 1024.0 / 1e9) / (un / 1e6));
        }
    }
    return 0;
}
