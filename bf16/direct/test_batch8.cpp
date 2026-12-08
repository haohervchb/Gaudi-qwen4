// SPDX-License-Identifier: Apache-2.0
// Card 1 (`module_id = 1`, NUMA 0) Comprehensive Parity & Cold-HBM Multi-Layer Benchmark Suite
// for ALL 6 C=8 Continuous-Batching ELFs in `kernels/build_batch8/` (ALL small_vlm = 0):
//   1. qwen4_ple_batch.o        (B=8 K=1 & B=8 K=4 save_snaps=1, bit-exact vs independent qwen4_ple_ops.o + FP64)
//   2. qwen4_gdn_batch_conv.o   (B=8 K=1 & B=8 K=4 save_snaps=1 + fused ab->g,beta, bit-exact vs qwen4_gdn_conv.o + FP64)
//   3. qwen4_gdn_batch_dec.o    (B=8 K=1 in-place, B=8 K=4 snap_mode=2 w/ heterogeneous pending_a={0,1,2,3,4,0,4,2},
//                                + 2-step commit_only round-trip, FP64 parity S_rel < 3e-6 / out_rel < 2e-3)
//   4. qwen4_attn_batch_qkv.o   (sub=0 QK-Norm/RoPE/KV-Scatter & sub=1 QSA q_idx/k_blk/k_tail up to kv_base=1,000,000!)
//   5. qwen4_attn_batch_split.o + qwen4_attn_batch_merge.o
//                               (MIXED 8-slot dense + QSA sparse in ONE launch: pos={64,512,1900,2047,2055,16384,65536,250000},
//                                kv_base up to 1,000,000, B=8 K=1 & B=8 K=4 + mid-verify pos=2049->2052 transition!)
//   Part 2: Cold-HBM 1L PLE, 30L merged GDN (conv + dec), and 10L merged Attn (qkv + idx + split + merge) timings!

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;

namespace {
constexpr int kTargetModuleId      = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
constexpr float kEps               = 1.0e-6f;
constexpr int kMaxSlots            = 8;
constexpr int kMaxK                = 8;

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
inline double sig64(double x) {
    if (x >= 0.0) { double e = std::exp(-x); return 1.0 / (1.0 + e); }
    double e = std::exp(x);
    return e / (1.0 + e);
}
inline double softplus64(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline DirectTpcTensor t1(uint64_t a, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1;
    t.sizes[0] = d0; return t;
}
inline DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2;
    t.sizes[0] = d0; t.sizes[1] = d1; return t;
}
inline DirectTpcTensor t3(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
}
inline DirectTpcTensor t4(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
}
inline DirectTpcTensor t5(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d4) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 5;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; t.sizes[4] = d4; return t;
}

struct ErrMetrics {
    double rel_l2  = 0.0;
    double max_abs = 0.0;
    double cos_sim = 1.0;
    size_t nan_inf = 0;
    size_t flips   = 0;
};

ErrMetrics cmp_bf16_f64(const uint16_t* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float gf = bf16_to_f32(got[i]);
        if (!std::isfinite(gf)) { ++m.nan_inf; continue; }
        if (got[i] != f32_to_bf16(float(ref[i]))) ++m.flips;
        double g = gf, r = ref[i], d = std::abs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += r * r; sg += g * g; dot += g * r;
    }
    m.rel_l2  = (sr > 1e-30) ? std::sqrt(se / sr) : std::sqrt(se);
    m.cos_sim = (sr > 1e-30 && sg > 1e-30) ? (dot / std::sqrt(sr * sg)) : 1.0;
    return m;
}

ErrMetrics cmp_f32_f64(const float* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) { ++m.nan_inf; continue; }
        double g = got[i], r = ref[i], d = std::abs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += r * r; sg += g * g; dot += g * r;
    }
    m.rel_l2  = (sr > 1e-30) ? std::sqrt(se / sr) : std::sqrt(se);
    m.cos_sim = (sr > 1e-30 && sg > 1e-30) ? (dot / std::sqrt(sr * sg)) : 1.0;
    return m;
}

size_t count_u16_mm(const uint16_t* a, const uint16_t* b, size_t n) {
    size_t mm = 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++mm;
    return mm;
}

template <class T>
void h2d(DirectRuntime& rt, const std::vector<T>& src, uint64_t dst) {
    rt.upload_sync(src.data(), dst, src.size() * sizeof(T));
}
template <class T>
std::vector<T> d2h(DirectRuntime& rt, uint64_t src, size_t count) {
    std::vector<T> out(count);
    rt.download_sync(src, out.data(), count * sizeof(T));
    return out;
}

double bench_plan_us(DirectPlan& pl, int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        ts.push_back(pl.run()); // DirectPlan::run() returns elapsed us directly!
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// =========================================================================
// T1: qwen4_ple_batch.o Parity vs Baseline qwen4_ple_ops.o + FP64 CPU
// =========================================================================
int test_ple_batch(DirectRuntime& rt, synDeviceId dev, uint64_t isa_batch, uint64_t isa_base, uint64_t d_dummy) {
    int fails = 0;
    std::mt19937 rng(1001);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    constexpr int C = 8192;
    const int slots[8] = {5, 2, 7, 0, 4, 1, 6, 3};

    for (int tc = 0; tc < 2; ++tc) {
        const int B = 8;
        const int K = (tc == 0) ? 1 : 4;
        const int save_snaps = (tc == 0) ? 0 : 1;
        const int R = B * K;

        std::vector<uint16_t> h_zhat(C * R), h_z(C * R), h_xin(C * R);
        std::vector<float> h_w(C * 4);
        std::vector<uint16_t> h_pool(C * 9 * kMaxSlots);
        for (auto& v : h_zhat) v = f32_to_bf16(ud(rng));
        for (auto& v : h_z)    v = f32_to_bf16(ud(rng));
        for (auto& v : h_xin)  v = f32_to_bf16(ud(rng));
        for (auto& v : h_w)    v = ud(rng) * 0.5f;
        for (auto& v : h_pool) v = f32_to_bf16(ud(rng));

        std::vector<int32_t> h_meta(4 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = (b == 3) ? 1 : 0; // heterogeneous per-slot reset on b=3!
        }

        DeviceMem d_zhat(dev, h_zhat.size() * 2), d_z(dev, h_z.size() * 2), d_xin(dev, h_xin.size() * 2);
        DeviceMem d_w(dev, h_w.size() * 4), d_pool_in(dev, h_pool.size() * 2), d_meta(dev, h_meta.size() * 4);
        DeviceMem d_xout(dev, h_xin.size() * 2);
        DeviceMem d_snaps(dev, size_t(C) * 9 * kMaxK * kMaxSlots * 2);
        h2d(rt, h_zhat, d_zhat.addr()); h2d(rt, h_z, d_z.addr()); h2d(rt, h_xin, d_xin.addr());
        h2d(rt, h_w, d_w.addr()); h2d(rt, h_pool, d_pool_in.addr()); h2d(rt, h_meta, d_meta.addr());

        // Run batched kernel
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(d_zhat.addr(), DType::BF16, C, R),
                t2(d_z.addr(),    DType::BF16, C, R),
                t2(d_xin.addr(),  DType::BF16, C, R),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t3(d_pool_in.addr(), DType::BF16, C, 9, kMaxSlots),
                t2(d_meta.addr(), DType::I32,  4, B),
                t2(d_xout.addr(), DType::BF16, C, R),
                save_snaps ? t4(d_snaps.addr(), DType::BF16, C, 9, kMaxK, kMaxSlots)
                           : t3(d_pool_in.addr(), DType::BF16, C, 9, kMaxSlots),
            };
            std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), uint32_t(save_snaps ? 2u : 0u)};
            pl.add_tpc(isa_batch, ts, srfs, uint32_t(B * 64), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_xout = d2h<uint16_t>(rt, d_xout.addr(), h_xin.size());
        auto got_pool = d2h<uint16_t>(rt, d_pool_in.addr(), h_pool.size());
        auto got_snaps = save_snaps ? d2h<uint16_t>(rt, d_snaps.addr(), size_t(C) * 9 * kMaxK * kMaxSlots)
                                    : std::vector<uint16_t>{};

        // Run baseline qwen4_ple_ops.o independently per slot
        size_t xout_mm = 0, hist_mm = 0, pool_untouched_mm = 0;
        if (save_snaps) pool_untouched_mm = count_u16_mm(got_pool.data(), h_pool.data(), h_pool.size());

        std::vector<double> ref_xout_f64(C * R, 0.0);
        DeviceMem b_zhat(dev, C * K * 2), b_z(dev, C * K * 2), b_xin(dev, C * K * 2);
        DeviceMem b_hin(dev, C * 9 * 2), b_xout(dev, C * K * 2), b_hout(dev, C * 9 * K * 2);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            const int rst = h_meta[b * 4 + 1] & 1;
            rt.upload_sync(h_zhat.data() + size_t(b * K) * C, b_zhat.addr(), size_t(C) * K * 2);
            rt.upload_sync(h_z.data()    + size_t(b * K) * C, b_z.addr(),    size_t(C) * K * 2);
            rt.upload_sync(h_xin.data()  + size_t(b * K) * C, b_xin.addr(),  size_t(C) * K * 2);
            rt.upload_sync(h_pool.data() + size_t(s) * 9 * C, b_hin.addr(),  size_t(C) * 9 * 2);
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(b_zhat.addr(), DType::BF16, C, K),
                t2(b_z.addr(),    DType::BF16, C, K),
                t2(b_xin.addr(),  DType::BF16, C, K),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t2(b_hin.addr(),  DType::BF16, C, 9),
                t1(d_dummy,       DType::F32,  64),
                t2(b_xout.addr(), DType::BF16, C, K),
                save_snaps ? t3(b_hout.addr(), DType::BF16, C, 9, K)
                           : t2(b_hout.addr(), DType::BF16, C, 9),
            };
            uint32_t fl = 1u | (rst ? 2u : 0u) | (save_snaps ? 4u : 0u);
            std::array<uint32_t, 3> srfs = {f32_bits(kEps), uint32_t(K), fl};
            pl.add_tpc(isa_base, ts, srfs, 64u, 24u);
            pl.prepare();
            pl.run();

            auto bx = d2h<uint16_t>(rt, b_xout.addr(), size_t(C) * K);
            xout_mm += count_u16_mm(got_xout.data() + size_t(b * K) * C, bx.data(), size_t(C) * K);
            if (!save_snaps) {
                auto bh = d2h<uint16_t>(rt, b_hout.addr(), size_t(C) * 9);
                hist_mm += count_u16_mm(got_pool.data() + size_t(s) * 9 * C, bh.data(), size_t(C) * 9);
            } else {
                auto bh = d2h<uint16_t>(rt, b_hout.addr(), size_t(C) * 9 * K);
                for (int k = 0; k < K; ++k) {
                    const size_t off_got = (size_t(s) * kMaxK + k) * 9 * C;
                    const size_t off_ref = size_t(k) * 9 * C;
                    hist_mm += count_u16_mm(got_snaps.data() + off_got, bh.data() + off_ref, size_t(C) * 9);
                }
            }
            // FP64 CPU reference for slot b
            std::vector<double> ring(9 * C, 0.0);
            if (!rst) {
                for (int j = 0; j < 9 * C; ++j) ring[j] = bf16_to_f32(h_pool[size_t(s) * 9 * C + j]);
            }
            int rp = 0;
            for (int k = 0; k < K; ++k) {
                const int r = b * K + k;
                int i0 = rp, i1 = (rp + 3) % 9, i2 = (rp + 6) % 9;
                for (int c = 0; c < C; ++c) {
                    double cur = bf16_to_f32(h_zhat[size_t(r) * C + c]);
                    double acc = ring[i0 * C + c] * h_w[0 * C + c] + ring[i1 * C + c] * h_w[1 * C + c]
                               + ring[i2 * C + c] * h_w[2 * C + c] + cur * h_w[3 * C + c];
                    double sv = acc * sig64(acc);
                    ref_xout_f64[size_t(r) * C + c] = bf16_to_f32(h_xin[size_t(r) * C + c])
                                                    + (bf16_to_f32(h_z[size_t(r) * C + c]) + sv);
                    ring[rp * C + c] = cur;
                }
                rp = (rp + 1) % 9;
            }
        }
        auto m64 = cmp_bf16_f64(got_xout.data(), ref_xout_f64.data(), ref_xout_f64.size());
        bool ok = (xout_mm == 0 && hist_mm == 0 && pool_untouched_mm == 0 && m64.rel_l2 < 2.0e-3 && m64.nan_inf == 0);
        if (!ok) ++fails;
        std::printf("  [%s] T1 ple_batch B=8 K=%d snaps=%d : vs_base(xout_mm=%zu hist_mm=%zu pool_ro_mm=%zu) fp64(rel=%.3e)\n",
                    ok ? "PASS" : "FAIL", K, save_snaps, xout_mm, hist_mm, pool_untouched_mm, m64.rel_l2);
    }
    return fails;
}

// =========================================================================
// T2: qwen4_gdn_batch_conv.o Parity vs Baseline qwen4_gdn_conv.o + FP64 CPU
// =========================================================================
int test_gdn_batch_conv(DirectRuntime& rt, synDeviceId dev, uint64_t isa_batch, uint64_t isa_base) {
    int fails = 0;
    std::mt19937 rng(2002);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    constexpr int C = 8192;
    const int slots[8] = {7, 3, 5, 1, 6, 0, 4, 2};

    for (int tc = 0; tc < 2; ++tc) {
        const int B = 8;
        const int K = (tc == 0) ? 1 : 4;
        const int save_snaps = (tc == 0) ? 0 : 1;
        const int has_bias   = (tc == 0) ? 1 : 0;
        const int ab_is_bf16 = (tc == 0) ? 0 : 1;
        const int a_is_log   = (tc == 0) ? 0 : 1;
        const int R = B * K;

        std::vector<uint16_t> h_qkv(C * R), h_pool(C * 3 * kMaxSlots);
        std::vector<float> h_w(C * 4), h_bias(C), h_A(32), h_dt(32), h_ab_f32(64 * R);
        std::vector<uint16_t> h_ab_bf16(64 * R);
        for (auto& v : h_qkv)    v = f32_to_bf16(ud(rng));
        for (auto& v : h_pool)   v = f32_to_bf16(ud(rng));
        for (auto& v : h_w)      v = ud(rng) * 0.5f;
        for (auto& v : h_bias)   v = ud(rng) * 0.2f;
        for (int h = 0; h < 32; ++h) {
            float alog = ud(rng) * 0.5f;
            h_A[h]  = a_is_log ? alog : -std::exp(alog);
            h_dt[h] = ud(rng) * 0.5f;
        }
        for (size_t i = 0; i < h_ab_f32.size(); ++i) {
            h_ab_f32[i]  = ud(rng) * 2.0f;
            h_ab_bf16[i] = f32_to_bf16(h_ab_f32[i]);
        }

        std::vector<int32_t> h_meta(4 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = (b == 5) ? 1 : 0; // per-slot reset on b=5
        }

        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_w(dev, h_w.size() * 4), d_pool(dev, h_pool.size() * 2);
        DeviceMem d_bias(dev, h_bias.size() * 4), d_meta(dev, h_meta.size() * 4);
        DeviceMem d_ab(dev, ab_is_bf16 ? h_ab_bf16.size() * 2 : h_ab_f32.size() * 4);
        DeviceMem d_A(dev, 32 * 4), d_dt(dev, 32 * 4);
        DeviceMem d_out(dev, h_qkv.size() * 2), d_snaps(dev, size_t(C) * 3 * kMaxK * kMaxSlots * 2);
        DeviceMem d_g(dev, 32 * R * 4), d_beta(dev, 32 * R * 4);
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_w, d_w.addr()); h2d(rt, h_pool, d_pool.addr());
        h2d(rt, h_bias, d_bias.addr()); h2d(rt, h_meta, d_meta.addr());
        if (ab_is_bf16) h2d(rt, h_ab_bf16, d_ab.addr()); else h2d(rt, h_ab_f32, d_ab.addr());
        h2d(rt, h_A, d_A.addr()); h2d(rt, h_dt, d_dt.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 12> ts = {
                t2(d_qkv.addr(),  DType::BF16, C, R),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t3(d_pool.addr(), DType::BF16, C, 3, kMaxSlots),
                t1(d_bias.addr(), DType::F32,  C),
                t2(d_meta.addr(), DType::I32,  4, B),
                t2(d_ab.addr(),   ab_is_bf16 ? DType::BF16 : DType::F32, 64, R),
                t1(d_A.addr(),    DType::F32,  32),
                t1(d_dt.addr(),   DType::F32,  32),
                t2(d_out.addr(),  DType::BF16, C, R),
                save_snaps ? t4(d_snaps.addr(), DType::BF16, C, 3, kMaxK, kMaxSlots)
                           : t3(d_pool.addr(),  DType::BF16, C, 3, kMaxSlots),
                t2(d_g.addr(),    DType::F32,  32, R),
                t2(d_beta.addr(), DType::F32,  32, R),
            };
            uint32_t fl = (save_snaps ? 2u : 0u) | (has_bias ? 4u : 0u) | 16u
                        | (ab_is_bf16 ? 32u : 0u) | (a_is_log ? 64u : 0u);
            std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), fl};
            pl.add_tpc(isa_batch, ts, srfs, uint32_t(B * 64), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_out   = d2h<uint16_t>(rt, d_out.addr(), h_qkv.size());
        auto got_pool  = d2h<uint16_t>(rt, d_pool.addr(), h_pool.size());
        auto got_snaps = save_snaps ? d2h<uint16_t>(rt, d_snaps.addr(), size_t(C) * 3 * kMaxK * kMaxSlots)
                                    : std::vector<uint16_t>{};
        auto got_g     = d2h<float>(rt, d_g.addr(), 32 * R);
        auto got_beta  = d2h<float>(rt, d_beta.addr(), 32 * R);

        // Compare vs baseline qwen4_gdn_conv.o per slot + FP64 g/beta
        size_t out_mm = 0, hist_mm = 0, pool_ro_mm = 0;
        if (save_snaps) pool_ro_mm = count_u16_mm(got_pool.data(), h_pool.data(), h_pool.size());

        DeviceMem b_in(dev, C * K * 2), b_hin(dev, C * 3 * 2), b_out(dev, C * K * 2), b_hout(dev, C * 3 * K * 2);
        for (int b = 0; b < B; ++b) {
            const int s = slots[b];
            const int rst = h_meta[b * 4 + 1] & 1;
            rt.upload_sync(h_qkv.data()  + size_t(b * K) * C, b_in.addr(),  size_t(C) * K * 2);
            rt.upload_sync(h_pool.data() + size_t(s) * 3 * C, b_hin.addr(), size_t(C) * 3 * 2);
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> ts = {
                t2(b_in.addr(),   DType::BF16, C, K),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t2(b_hin.addr(),  DType::BF16, C, 3),
                t1(d_bias.addr(), DType::F32,  C),
                t2(b_out.addr(),  DType::BF16, C, K),
                save_snaps ? t3(b_hout.addr(), DType::BF16, C, 3, K)
                           : t2(b_hout.addr(), DType::BF16, C, 3),
            };
            uint32_t fl = (rst ? 2u : 0u) | (has_bias ? 4u : 0u) | (save_snaps ? 8u : 0u);
            std::array<uint32_t, 2> srfs = {uint32_t(K), fl};
            pl.add_tpc(isa_base, ts, srfs, 64u, 24u);
            pl.prepare();
            pl.run();
            auto bo = d2h<uint16_t>(rt, b_out.addr(), size_t(C) * K);
            out_mm += count_u16_mm(got_out.data() + size_t(b * K) * C, bo.data(), size_t(C) * K);
            if (!save_snaps) {
                auto bh = d2h<uint16_t>(rt, b_hout.addr(), size_t(C) * 3);
                hist_mm += count_u16_mm(got_pool.data() + size_t(s) * 3 * C, bh.data(), size_t(C) * 3);
            } else {
                auto bh = d2h<uint16_t>(rt, b_hout.addr(), size_t(C) * 3 * K);
                for (int k = 0; k < K; ++k) {
                    hist_mm += count_u16_mm(got_snaps.data() + (size_t(s) * kMaxK + k) * 3 * C,
                                            bh.data() + size_t(k) * 3 * C, size_t(C) * 3);
                }
            }
        }
        // FP64 reference for g & beta
        std::vector<double> ref_g(32 * R), ref_beta(32 * R);
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < 32; ++h) {
                double a_v = ab_is_bf16 ? bf16_to_f32(h_ab_bf16[r * 64 + h]) : double(h_ab_f32[r * 64 + h]);
                double b_v = ab_is_bf16 ? bf16_to_f32(h_ab_bf16[r * 64 + 32 + h]) : double(h_ab_f32[r * 64 + 32 + h]);
                double negA = a_is_log ? -std::exp(double(h_A[h])) : double(h_A[h]);
                ref_g[r * 32 + h]    = negA * softplus64(a_v + double(h_dt[h]));
                ref_beta[r * 32 + h] = sig64(b_v);
            }
        }
        auto mg = cmp_f32_f64(got_g.data(), ref_g.data(), ref_g.size());
        auto mb = cmp_f32_f64(got_beta.data(), ref_beta.data(), ref_beta.size());
        bool ok = (out_mm == 0 && hist_mm == 0 && pool_ro_mm == 0 && mg.rel_l2 < 5e-6 && mb.rel_l2 < 5e-6);
        if (!ok) ++fails;
        std::printf("  [%s] T2 gdn_batch_conv B=8 K=%d snaps=%d : vs_base(out_mm=%zu hist_mm=%zu pool_ro=%zu) g_rel=%.2e beta_rel=%.2e\n",
                    ok ? "PASS" : "FAIL", K, save_snaps, out_mm, hist_mm, pool_ro_mm, mg.rel_l2, mb.rel_l2);
    }
    return fails;
}

// =========================================================================
// T3: qwen4_gdn_batch_dec.o Exact FP64 Parity (B=8 K=1, B=8 K=4 Lazy Commit, + Commit-Only Round-Trip!)
// =========================================================================
static void cpu_gdn_step_f64(
    std::vector<double>& S, // [32][128_k][128_v]
    const uint16_t* qkv_row, const uint16_t* z_row,
    const float* g_row, const float* beta_row, const float* norm_w,
    double* out_row,
    double* delta_out, double* knorm_out)
{
    constexpr double q_scale = 0.08838834764831845;
    for (int h = 0; h < 32; ++h) {
        int h_kv = h >> 1;
        double q[128], k[128], v[128], z[128];
        double sq_q = 0.0, sq_k = 0.0;
        for (int i = 0; i < 128; ++i) {
            q[i] = bf16_to_f32(qkv_row[h_kv * 128 + i]);
            k[i] = bf16_to_f32(qkv_row[2048 + h_kv * 128 + i]);
            v[i] = bf16_to_f32(qkv_row[4096 + h * 128 + i]);
            z[i] = bf16_to_f32(z_row[h * 128 + i]);
            sq_q += q[i] * q[i];
            sq_k += k[i] * k[i];
        }
        double rq = q_scale / std::sqrt(sq_q + kEps);
        double rk = 1.0 / std::sqrt(sq_k + kEps);
        for (int i = 0; i < 128; ++i) { q[i] *= rq; k[i] *= rk; }
        double dec = std::exp(double(g_row[h]));
        double beta = double(beta_row[h]);
        double* Sh = S.data() + size_t(h) * 128 * 128;
        double vp[128] = {0};
        for (int ki = 0; ki < 128; ++ki) {
            for (int vi = 0; vi < 128; ++vi) vp[vi] += Sh[ki * 128 + vi] * k[ki];
        }
        double delta[128], o[128] = {0};
        for (int vi = 0; vi < 128; ++vi) delta[vi] = beta * (v[vi] - dec * vp[vi]);
        for (int ki = 0; ki < 128; ++ki) {
            for (int vi = 0; vi < 128; ++vi) {
                double nv = Sh[ki * 128 + vi] * dec + delta[vi] * k[ki];
                Sh[ki * 128 + vi] = nv;
                o[vi] += nv * q[ki];
            }
        }
        if (delta_out) for (int vi = 0; vi < 128; ++vi) delta_out[h * 128 + vi] = delta[vi];
        if (knorm_out) for (int ki = 0; ki < 128; ++ki) knorm_out[h * 128 + ki] = k[ki];
        double sq_o = 0.0;
        for (int vi = 0; vi < 128; ++vi) sq_o += o[vi] * o[vi];
        double ro = 1.0 / std::sqrt(sq_o / 128.0 + kEps);
        for (int vi = 0; vi < 128; ++vi) {
            out_row[h * 128 + vi] = (o[vi] * ro) * double(norm_w[vi]) * sig64(z[vi]);
        }
    }
}

int test_gdn_batch_dec(DirectRuntime& rt, synDeviceId dev, uint64_t isa_dec) {
    int fails = 0;
    std::mt19937 rng(3003);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ug(-1.2f, -0.05f);
    std::uniform_real_distribution<float> ub(0.05f, 0.95f);
    const int slots[8] = {4, 7, 1, 5, 0, 6, 2, 3};

    constexpr size_t kSOne   = 128ull * 128 * 32;
    constexpr size_t kSPool  = kSOne * kMaxSlots;            // 16 MiB
    constexpr size_t kLogOne = 128ull * 65 * kMaxK * 2;
    constexpr size_t kLogPool = kLogOne * kMaxSlots;         // 4.26 MiB

    std::vector<float> h_nw(128);
    for (auto& v : h_nw) v = 0.5f + 0.5f * ud(rng);

    DeviceMem d_nw(dev, 128 * 4);
    DeviceMem d_s_pool(dev, kSPool * 4);
    DeviceMem d_log_pool(dev, kLogPool * 4);
    DeviceMem d_meta(dev, 4 * 8 * 4);
    h2d(rt, h_nw, d_nw.addr());

    // ---- T3a: B=8, K=1, snap_mode=0 (fast in-place, mixed reset on b=2) ----
    {
        const int B = 8, K = 1, R = 8;
        std::vector<float> h_spool(kSPool);
        for (auto& v : h_spool) v = ud(rng) * 0.2f;
        std::vector<uint16_t> h_qkv(8192 * R), h_z(4096 * R);
        std::vector<float> h_g(32 * R), h_beta(32 * R);
        for (auto& v : h_qkv)  v = f32_to_bf16(ud(rng));
        for (auto& v : h_z)    v = f32_to_bf16(ud(rng) * 2.0f);
        for (auto& v : h_g)    v = ug(rng);
        for (auto& v : h_beta) v = ub(rng);

        std::vector<int32_t> h_meta(4 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 3] = (b == 2) ? 1 : 0; // reset on b=2
        }

        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_z(dev, h_z.size() * 2);
        DeviceMem d_g(dev, h_g.size() * 4), d_beta(dev, h_beta.size() * 4), d_out(dev, 4096 * R * 2);
        h2d(rt, h_spool, d_s_pool.addr()); h2d(rt, h_meta, d_meta.addr());
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_z, d_z.addr());
        h2d(rt, h_g, d_g.addr()); h2d(rt, h_beta, d_beta.addr());

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 11> ts = {
            t2(d_qkv.addr(),      DType::BF16, 8192, R),
            t2(d_z.addr(),        DType::BF16, 4096, R),
            t2(d_g.addr(),        DType::F32,  32, R),
            t2(d_beta.addr(),     DType::F32,  32, R),
            t1(d_nw.addr(),       DType::F32,  128),
            t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
            t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
            t2(d_out.addr(),      DType::BF16, 4096, R),
            t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
            t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
            t2(d_meta.addr(),     DType::I32,  4, B),
        };
        std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(K), 0u};
        pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
        pl.prepare();
        pl.run();

        auto got_out = d2h<uint16_t>(rt, d_out.addr(), 4096 * R);
        auto got_sp  = d2h<float>(rt, d_s_pool.addr(), kSPool);

        std::vector<double> ref_out(4096 * R, 0.0), ref_sp(kSPool, 0.0);
        for (size_t i = 0; i < kSPool; ++i) ref_sp[i] = h_spool[i];
        for (int b = 0; b < B; ++b) {
            int s = slots[b];
            std::vector<double> S(kSOne, 0.0);
            if (!(h_meta[b * 4 + 3] & 1)) {
                for (size_t i = 0; i < kSOne; ++i) S[i] = h_spool[size_t(s) * kSOne + i];
            }
            cpu_gdn_step_f64(S, h_qkv.data() + size_t(b) * 8192, h_z.data() + size_t(b) * 4096,
                             h_g.data() + b * 32, h_beta.data() + b * 32, h_nw.data(),
                             ref_out.data() + size_t(b) * 4096, nullptr, nullptr);
            for (size_t i = 0; i < kSOne; ++i) ref_sp[size_t(s) * kSOne + i] = S[i];
        }
        auto mo = cmp_bf16_f64(got_out.data(), ref_out.data(), ref_out.size());
        auto ms = cmp_f32_f64(got_sp.data(), ref_sp.data(), ref_sp.size());
        bool ok = (ms.rel_l2 < 3.0e-6 && mo.rel_l2 < 2.0e-3 && ms.nan_inf == 0 && mo.nan_inf == 0);
        if (!ok) ++fails;
        std::printf("  [%s] T3a gdn_batch_dec B=8 K=1 in-place  : S_rel=%.2e out_rel=%.3e cos=%.8f\n",
                    ok ? "PASS" : "FAIL", ms.rel_l2, mo.rel_l2, mo.cos_sim);
    }

    // ---- T3b: B=8, K=4, snap_mode=2 w/ heterogeneous pending_a={0,1,2,3,4,0,4,2}, log_cur mixed, reset on b=5 + commit_only round-trip! ----
    {
        const int B = 8, K = 4, R = B * K;
        const int pend_a[8]      = {0, 1, 2, 3, 4, 0, 4, 2};
        const int log_cur[8]     = {0, 1, 0, 1, 1, 0, 1, 0};
        const int pend_a_next[8] = {4, 0, 3, 1, 2, 4, 0, 3};

        std::vector<float> h_spool(kSPool), h_lpool(kLogPool, 0.0f);
        for (auto& v : h_spool) v = ud(rng) * 0.2f;

        // Populate valid previous-step lazy logs in bank log_cur[b] and build FP64 ground truth S^(a)
        std::vector<double> ref_sp_a(kSPool, 0.0);
        for (size_t i = 0; i < kSPool; ++i) ref_sp_a[i] = h_spool[i];
        for (int b = 0; b < B; ++b) {
            int s = slots[b];
            int rst = (b == 5) ? 1 : 0;
            std::vector<double> S(kSOne, 0.0);
            if (!rst) for (size_t i = 0; i < kSOne; ++i) S[i] = h_spool[size_t(s) * kSOne + i];
            for (int j = 0; j < pend_a[b]; ++j) {
                for (int h = 0; h < 32; ++h) {
                    float gj = ug(rng);
                    double dec = std::exp(double(gj));
                    double d_v[128], k_v[128];
                    for (int i = 0; i < 128; ++i) {
                        float dv = ud(rng) * 0.25f, kv = ud(rng) * 0.1f;
                        d_v[i] = dv; k_v[i] = kv;
                        // log_pool [128, 65, kMaxK, 2, kMaxSlots]
                        size_t base_s = (((size_t(s) * 2 + log_cur[b]) * kMaxK + j) * 65);
                        h_lpool[(base_s + h) * 128 + i]      = dv;
                        h_lpool[(base_s + 32 + h) * 128 + i] = kv;
                    }
                    size_t base_s = (((size_t(s) * 2 + log_cur[b]) * kMaxK + j) * 65);
                    h_lpool[(base_s + 64) * 128 + h] = gj;
                    double* Sh = S.data() + size_t(h) * 128 * 128;
                    for (int ki = 0; ki < 128; ++ki)
                        for (int vi = 0; vi < 128; ++vi)
                            Sh[ki * 128 + vi] = Sh[ki * 128 + vi] * dec + d_v[vi] * k_v[ki];
                }
            }
            for (size_t i = 0; i < kSOne; ++i) ref_sp_a[size_t(s) * kSOne + i] = S[i];
        }

        std::vector<uint16_t> h_qkv(8192 * R), h_z(4096 * R);
        std::vector<float> h_g(32 * R), h_beta(32 * R);
        for (auto& v : h_qkv)  v = f32_to_bf16(ud(rng));
        for (auto& v : h_z)    v = f32_to_bf16(ud(rng) * 2.0f);
        for (auto& v : h_g)    v = ug(rng);
        for (auto& v : h_beta) v = ub(rng);

        std::vector<int32_t> h_meta(4 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = pend_a[b];
            h_meta[b * 4 + 2] = log_cur[b];
            h_meta[b * 4 + 3] = (b == 5) ? 1 : 0; // reset on b=5
        }

        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_z(dev, h_z.size() * 2);
        DeviceMem d_g(dev, h_g.size() * 4), d_beta(dev, h_beta.size() * 4), d_out(dev, 4096 * R * 2);
        h2d(rt, h_spool, d_s_pool.addr()); h2d(rt, h_lpool, d_log_pool.addr()); h2d(rt, h_meta, d_meta.addr());
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_z, d_z.addr());
        h2d(rt, h_g, d_g.addr()); h2d(rt, h_beta, d_beta.addr());

        // Step 1: snap_mode = 2 (replay pending_a -> commit S^(a) + verify K=4 + write new log to log_cur ^ 1)
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_qkv.addr(),      DType::BF16, 8192, R),
                t2(d_z.addr(),        DType::BF16, 4096, R),
                t2(d_g.addr(),        DType::F32,  32, R),
                t2(d_beta.addr(),     DType::F32,  32, R),
                t1(d_nw.addr(),       DType::F32,  128),
                t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
                t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
                t2(d_out.addr(),      DType::BF16, 4096, R),
                t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
                t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
                t2(d_meta.addr(),     DType::I32,  4, B),
            };
            std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(K), 2u << 1};
            pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_out  = d2h<uint16_t>(rt, d_out.addr(), 4096 * R);
        auto got_sp_a = d2h<float>(rt, d_s_pool.addr(), kSPool);

        // Compute FP64 reference for K=4 verify outputs AND S^(a + pend_a_next)
        std::vector<double> ref_out(4096 * R, 0.0);
        std::vector<double> ref_sp_next = ref_sp_a;
        for (int b = 0; b < B; ++b) {
            int s = slots[b];
            std::vector<double> S(ref_sp_a.begin() + size_t(s) * kSOne, ref_sp_a.begin() + size_t(s + 1) * kSOne);
            for (int k = 0; k < K; ++k) {
                int r = b * K + k;
                cpu_gdn_step_f64(S, h_qkv.data() + size_t(r) * 8192, h_z.data() + size_t(r) * 4096,
                                 h_g.data() + r * 32, h_beta.data() + r * 32, h_nw.data(),
                                 ref_out.data() + size_t(r) * 4096, nullptr, nullptr);
                if (k + 1 == pend_a_next[b]) {
                    for (size_t i = 0; i < kSOne; ++i) ref_sp_next[size_t(s) * kSOne + i] = S[i];
                }
            }
        }
        auto mo1 = cmp_bf16_f64(got_out.data(), ref_out.data(), ref_out.size());
        auto ms1 = cmp_f32_f64(got_sp_a.data(), ref_sp_a.data(), ref_sp_a.size());
        bool ok1 = (ms1.rel_l2 < 3.0e-6 && mo1.rel_l2 < 2.0e-3 && ms1.nan_inf == 0 && mo1.nan_inf == 0);
        if (!ok1) ++fails;
        std::printf("  [%s] T3b gdn_batch_dec B=8 K=4 lazy    : S_rel=%.2e out_rel=%.3e cos=%.8f (pend={0,1,2,3,4,0,4,2})\n",
                    ok1 ? "PASS" : "FAIL", ms1.rel_l2, mo1.rel_l2, mo1.cos_sim);

        // Step 2: commit_only consuming the newly written bank (log_cur ^ 1) with pend_a_next!
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = pend_a_next[b];
            h_meta[b * 4 + 2] = log_cur[b] ^ 1;
            h_meta[b * 4 + 3] = 0;
        }
        h2d(rt, h_meta, d_meta.addr());
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_qkv.addr(),      DType::BF16, 8192, R),
                t2(d_z.addr(),        DType::BF16, 4096, R),
                t2(d_g.addr(),        DType::F32,  32, R),
                t2(d_beta.addr(),     DType::F32,  32, R),
                t1(d_nw.addr(),       DType::F32,  128),
                t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
                t4(d_s_pool.addr(),   DType::F32,  128, 128, 32, kMaxSlots),
                t2(d_out.addr(),      DType::BF16, 4096, R),
                t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
                t5(d_log_pool.addr(), DType::F32,  128, 65, kMaxK, 2, kMaxSlots),
                t2(d_meta.addr(),     DType::I32,  4, B),
            };
            std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), 0u, 16u};
            pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_sp_next = d2h<float>(rt, d_s_pool.addr(), kSPool);
        auto ms2 = cmp_f32_f64(got_sp_next.data(), ref_sp_next.data(), ref_sp_next.size());
        bool ok2 = (ms2.rel_l2 < 3.0e-6 && ms2.nan_inf == 0);
        if (!ok2) ++fails;
        std::printf("  [%s] T3c gdn_batch_dec commit_only RT  : S_rel=%.2e max=%.2e (pend_next={4,0,3,1,2,4,0,3})\n",
                    ok2 ? "PASS" : "FAIL", ms2.rel_l2, ms2.max_abs);
    }
    return fails;
}

// =========================================================================
// T4 & T5: qwen4_attn_batch_{qkv,split,merge}.o Full Parity (incl. kv_base up to 1,000,000 & mixed dense+sparse!)
// =========================================================================
int test_attn_batch(DirectRuntime& rt, synDeviceId dev,
                    uint64_t isa_qkv, uint64_t isa_split, uint64_t isa_merge,
                    uint64_t isa_base_qknorm, uint64_t isa_base_idx, uint64_t d_dummy) {
    int fails = 0;
    std::mt19937 rng(4004);
    std::uniform_real_distribution<float> ud(-1.2f, 1.2f);

    constexpr int B = 8;
    constexpr int kMaxRope = 262144;
    constexpr int kTotalKvToks = 1250016; // covers kv_base=1,000,000 + pos=250,004!
    constexpr int kTotalKvBlks = kTotalKvToks / 4;
    const int slots[8]     = {0, 1, 2, 3, 4, 5, 6, 7};
    const int pos_s[8]     = {64, 512, 1900, 2047, 2055, 16384, 65536, 250000};
    const int kv_bases[8]  = {0, 4096, 16384, 49152, 81920, 163840, 409600, 1000000};

    // Build cos/sin tables [32, kMaxRope]
    std::vector<float> h_cos(32 * kMaxRope), h_sin(32 * kMaxRope);
    for (int p = 0; p < kMaxRope; ++p) {
        for (int i = 0; i < 32; ++i) {
            double theta = double(p) * std::pow(10000000.0, -double(i) / 32.0);
            h_cos[p * 32 + i] = float(std::cos(theta));
            h_sin[p * 32 + i] = float(std::sin(theta));
        }
    }
    DeviceMem d_cos(dev, h_cos.size() * 4), d_sin(dev, h_sin.size() * 4);
    h2d(rt, h_cos, d_cos.addr()); h2d(rt, h_sin, d_sin.addr());

    // Allocate single contiguous KV pool [256, kTotalKvToks, 2] (~640 MiB each -> 1.28 GiB total!)
    const size_t kKvOneHead = size_t(256) * kTotalKvToks;
    DeviceMem d_kcache(dev, kKvOneHead * 2 * 2), d_vcache(dev, kKvOneHead * 2 * 2);
    DeviceMem d_kblk(dev, size_t(128) * kTotalKvBlks * 2);
    DeviceMem d_ktail(dev, size_t(128) * 3 * 2 * kMaxSlots * 2);

    // ---- T4a: qwen4_attn_batch_qkv sub=0 (B=8, K=4, R=32, kv_base up to 1,000,000) vs qwen4_qsa_qknorm.o ----
    {
        const int K = 4, R = B * K;
        std::vector<uint16_t> h_qg(8192 * R), h_kv(1024 * R);
        std::vector<float> h_qw(256), h_kw(256);
        for (auto& v : h_qg) v = f32_to_bf16(ud(rng));
        for (auto& v : h_kv) v = f32_to_bf16(ud(rng));
        for (auto& v : h_qw) v = 0.8f + 0.3f * ud(rng);
        for (auto& v : h_kw) v = 0.8f + 0.3f * ud(rng);

        std::vector<int32_t> h_meta(8 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 8 + 0] = slots[b];
            h_meta[b * 8 + 1] = pos_s[b];
            h_meta[b * 8 + 2] = kv_bases[b];
        }
        DeviceMem d_qg(dev, h_qg.size() * 2), d_kv(dev, h_kv.size() * 2);
        DeviceMem d_qw(dev, 256 * 4), d_kw(dev, 256 * 4), d_meta(dev, h_meta.size() * 4);
        DeviceMem d_qout(dev, 4096 * R * 2), d_gout(dev, 4096 * R * 2);
        h2d(rt, h_qg, d_qg.addr()); h2d(rt, h_kv, d_kv.addr());
        h2d(rt, h_qw, d_qw.addr()); h2d(rt, h_kw, d_kw.addr()); h2d(rt, h_meta, d_meta.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_qg.addr(),     DType::BF16, 8192, R),
                t2(d_kv.addr(),     DType::BF16, 1024, R),
                t1(d_qw.addr(),     DType::F32,  256),
                t1(d_kw.addr(),     DType::F32,  256),
                t2(d_cos.addr(),    DType::F32,  32, kMaxRope),
                t2(d_sin.addr(),    DType::F32,  32, kMaxRope),
                t2(d_meta.addr(),   DType::I32,  8, B),
                t3(d_qout.addr(),   DType::BF16, 256, 16, R),
                t2(d_gout.addr(),   DType::BF16, 4096, R),
                t3(d_kcache.addr(), DType::BF16, 256, kTotalKvToks, 2),
                t3(d_vcache.addr(), DType::BF16, 256, kTotalKvToks, 2),
            };
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(K), 0u};
            pl.add_tpc(isa_qkv, ts, srfs, uint32_t(R), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_q = d2h<uint16_t>(rt, d_qout.addr(), 4096 * R);
        auto got_g = d2h<uint16_t>(rt, d_gout.addr(), 4096 * R);

        // Compare bit-exact against baseline qwen4_qsa_qknorm.o per slot!
        size_t q_mm = 0, g_mm = 0, k_mm = 0, v_mm = 0;
        DeviceMem b_qg(dev, 8192 * K * 2), b_kv(dev, 1024 * K * 2);
        DeviceMem b_qo(dev, 4096 * K * 2), b_go(dev, 4096 * K * 2);
        DeviceMem b_kc(dev, size_t(256) * kMaxRope * 2 * 2), b_vc(dev, size_t(256) * kMaxRope * 2 * 2);
        for (int b = 0; b < B; ++b) {
            rt.upload_sync(h_qg.data() + size_t(b * K) * 8192, b_qg.addr(), size_t(8192) * K * 2);
            rt.upload_sync(h_kv.data() + size_t(b * K) * 1024, b_kv.addr(), size_t(1024) * K * 2);
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 10> ts = {
                t2(b_qg.addr(),  DType::BF16, 8192, K),
                t2(b_kv.addr(),  DType::BF16, 1024, K),
                t1(d_qw.addr(),  DType::F32,  256),
                t1(d_kw.addr(),  DType::F32,  256),
                t2(d_cos.addr(), DType::F32,  32, kMaxRope),
                t2(d_sin.addr(), DType::F32,  32, kMaxRope),
                t3(b_qo.addr(),  DType::BF16, 256, 16, K),
                t2(b_go.addr(),  DType::BF16, 4096, K),
                t3(b_kc.addr(),  DType::BF16, 256, kMaxRope, 2),
                t3(b_vc.addr(),  DType::BF16, 256, kMaxRope, 2),
            };
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(pos_s[b]), uint32_t(K), 0u};
            pl.add_tpc(isa_base_qknorm, ts, srfs, uint32_t(K), 24u);
            pl.prepare();
            pl.run();
            auto rq = d2h<uint16_t>(rt, b_qo.addr(), 4096 * K);
            auto rg = d2h<uint16_t>(rt, b_go.addr(), 4096 * K);
            q_mm += count_u16_mm(got_q.data() + size_t(b * K) * 4096, rq.data(), 4096 * K);
            g_mm += count_u16_mm(got_g.data() + size_t(b * K) * 4096, rg.data(), 4096 * K);
            for (int kh = 0; kh < 2; ++kh) {
                uint64_t g_off = (size_t(kh) * kTotalKvToks + size_t(kv_bases[b] + pos_s[b])) * 256 * 2;
                uint64_t b_off = (size_t(kh) * kMaxRope     + size_t(pos_s[b])) * 256 * 2;
                auto gk = d2h<uint16_t>(rt, d_kcache.addr() + g_off, 256 * K);
                auto rk = d2h<uint16_t>(rt, b_kc.addr()     + b_off, 256 * K);
                auto gv = d2h<uint16_t>(rt, d_vcache.addr() + g_off, 256 * K);
                auto rv = d2h<uint16_t>(rt, b_vc.addr()     + b_off, 256 * K);
                k_mm += count_u16_mm(gk.data(), rk.data(), 256 * K);
                v_mm += count_u16_mm(gv.data(), rv.data(), 256 * K);
            }
        }
        bool ok = (q_mm == 0 && g_mm == 0 && k_mm == 0 && v_mm == 0);
        if (!ok) ++fails;
        std::printf("  [%s] T4a attn_batch_qkv sub=0 B=8 K=4  : vs_base(q_mm=%zu gate_mm=%zu k_mm=%zu v_mm=%zu) max_gpos=1250003\n",
                    ok ? "PASS" : "FAIL", q_mm, g_mm, k_mm, v_mm);
    }

    // ---- T4b: qwen4_attn_batch_qkv sub=1 (QSA q_idx + k_blk_pool + 2-bank k_tail_pool, save_snaps=1) ----
    {
        const int K = 4, R = B * K;
        const int idx_pos[8]  = {0, 1, 2, 3, 2049, 2050, 2051, 250000};
        const int tail_cur[8] = {0, 1, 0, 1, 1, 0, 1, 0};
        std::vector<uint16_t> h_idx(640 * R), h_tail(128 * 3 * 2 * kMaxSlots);
        std::vector<float> h_iqw(128), h_ikw(128);
        for (auto& v : h_idx)  v = f32_to_bf16(ud(rng));
        for (auto& v : h_tail) v = f32_to_bf16(ud(rng));
        for (auto& v : h_iqw)  v = 0.8f + 0.3f * ud(rng);
        for (auto& v : h_ikw)  v = 0.8f + 0.3f * ud(rng);

        std::vector<int32_t> h_meta(8 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 8 + 0] = slots[b];
            h_meta[b * 8 + 1] = idx_pos[b];
            h_meta[b * 8 + 2] = kv_bases[b];
            h_meta[b * 8 + 3] = tail_cur[b];
        }
        DeviceMem d_idx(dev, h_idx.size() * 2), d_iqw(dev, 128 * 4), d_ikw(dev, 128 * 4);
        DeviceMem d_meta(dev, h_meta.size() * 4), d_qi_out(dev, 512 * R * 2);
        h2d(rt, h_idx, d_idx.addr()); h2d(rt, h_iqw, d_iqw.addr()); h2d(rt, h_ikw, d_ikw.addr());
        h2d(rt, h_tail, d_ktail.addr()); h2d(rt, h_meta, d_meta.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_idx.addr(),    DType::BF16, 640, R),
                t1(d_iqw.addr(),    DType::F32,  128),
                t1(d_ikw.addr(),    DType::F32,  128),
                t4(d_ktail.addr(),  DType::BF16, 128, 3, 2, kMaxSlots),
                t2(d_cos.addr(),    DType::F32,  32, kMaxRope),
                t2(d_sin.addr(),    DType::F32,  32, kMaxRope),
                t2(d_meta.addr(),   DType::I32,  8, B),
                t3(d_qi_out.addr(), DType::BF16, 128, 4, R),
                t2(d_kblk.addr(),   DType::BF16, 128, kTotalKvBlks),
                t4(d_ktail.addr(),  DType::BF16, 128, 3, 2, kMaxSlots),
                t1(d_dummy,         DType::F32,  64),
            };
            // sub_mode=1 (bit 0) | save_snaps=1 (bit 3) -> flags = 9
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(K), 9u};
            pl.add_tpc(isa_qkv, ts, srfs, uint32_t(B), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_qi   = d2h<uint16_t>(rt, d_qi_out.addr(), 512 * R);
        auto got_tail = d2h<uint16_t>(rt, d_ktail.addr(), h_tail.size());

        // Compare bit-exact against baseline qwen4_qsa_idx.o per slot!
        size_t qi_mm = 0, blk_mm = 0, tail_mm = 0, tail_ro_mm = 0;
        DeviceMem b_idx(dev, 640 * K * 2), b_tin(dev, 128 * 3 * 2), b_tout(dev, 128 * 3 * 2);
        DeviceMem b_qi(dev, 512 * K * 2), b_kblk(dev, size_t(128) * (kMaxRope / 4) * 2);
        for (int b = 0; b < B; ++b) {
            int s = slots[b], tc = tail_cur[b], td = tc ^ 1;
            const size_t t_in_off  = (size_t(s) * 2 + tc) * 3 * 128;
            const size_t t_dst_off = (size_t(s) * 2 + td) * 3 * 128;
            tail_ro_mm += count_u16_mm(got_tail.data() + t_in_off, h_tail.data() + t_in_off, 3 * 128);

            rt.upload_sync(h_idx.data() + size_t(b * K) * 640, b_idx.addr(), size_t(640) * K * 2);
            rt.upload_sync(h_tail.data() + t_in_off, b_tin.addr(), 128 * 3 * 2);
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 10> ts = {
                t2(b_idx.addr(),  DType::BF16, 640, K),
                t1(d_iqw.addr(),  DType::F32,  128),
                t1(d_ikw.addr(),  DType::F32,  128),
                t2(b_tin.addr(),  DType::BF16, 128, 3),
                t2(d_cos.addr(),  DType::F32,  32, kMaxRope),
                t2(d_sin.addr(),  DType::F32,  32, kMaxRope),
                t3(b_qi.addr(),   DType::BF16, 128, 4, K),
                t2(b_kblk.addr(), DType::BF16, 128, kMaxRope / 4),
                t2(b_tout.addr(), DType::BF16, 128, 3),
                t1(d_dummy,       DType::F32,  64),
            };
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(idx_pos[b]), uint32_t(K), 1u};
            pl.add_tpc(isa_base_idx, ts, srfs, uint32_t(K), 24u);
            pl.prepare();
            pl.run();
            auto rqi = d2h<uint16_t>(rt, b_qi.addr(), 512 * K);
            qi_mm += count_u16_mm(got_qi.data() + size_t(b * K) * 512, rqi.data(), 512 * K);
            for (int k = 0; k < K; ++k) {
                int p = idx_pos[b] + k;
                if ((p & 3) == 3) {
                    int g = p >> 2;
                    int gb = (kv_bases[b] >> 2) + g;
                    auto gbk = d2h<uint16_t>(rt, d_kblk.addr() + size_t(gb) * 128 * 2, 128);
                    auto rbk = d2h<uint16_t>(rt, b_kblk.addr() + size_t(g) * 128 * 2, 128);
                    blk_mm += count_u16_mm(gbk.data(), rbk.data(), 128);
                }
            }
            int rem = (idx_pos[b] + K) & 3;
            if (rem > 0) {
                auto rt_out = d2h<uint16_t>(rt, b_tout.addr(), 128 * rem);
                tail_mm += count_u16_mm(got_tail.data() + t_dst_off, rt_out.data(), 128 * rem);
            }
        }
        bool ok = (qi_mm == 0 && blk_mm == 0 && tail_mm == 0 && tail_ro_mm == 0);
        if (!ok) ++fails;
        std::printf("  [%s] T4b attn_batch_qkv sub=1 B=8 K=4  : vs_base(qi_mm=%zu blk_mm=%zu tail_mm=%zu tail_ro=%zu)\n",
                    ok ? "PASS" : "FAIL", qi_mm, blk_mm, tail_mm, tail_ro_mm);
    }

    // ---- T5: qwen4_attn_batch_split + merge — MIXED 8-SLOT DENSE + QSA SPARSE IN ONE LAUNCH! ----
    // Test T5a: B=8, K=1 (n_splits=3), T5b: B=8, K=4 (n_splits=2), T5c: B=8, K=4 w/ pos=2049->2052 mid-verify dense->sparse!
    const float attn_scale = 0.0625f; // 1 / sqrt(256)
    for (int tc = 0; tc < 3; ++tc) {
        const int K        = (tc == 0) ? 1 : 4;
        const int n_splits = (tc == 0) ? 3 : 2;
        const int R        = B * K;
        int cur_pos[8];
        for (int b = 0; b < B; ++b) cur_pos[b] = pos_s[b];
        if (tc == 2) cur_pos[3] = 2049; // k=0:2049(dense), k=1:2050(dense), k=2:2051(sparse!), k=3:2052(sparse!)

        std::vector<uint16_t> h_q(4096 * R), h_gate(4096 * R);
        for (auto& v : h_q)    v = f32_to_bf16(ud(rng) * 0.6f);
        for (auto& v : h_gate) v = f32_to_bf16(ud(rng) * 1.5f);

        std::vector<int32_t> h_meta(8 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 8 + 0] = slots[b];
            h_meta[b * 8 + 1] = cur_pos[b];
            h_meta[b * 8 + 2] = kv_bases[b];
        }
        std::vector<int32_t> h_tmeta(4 * R, 0), h_topb(512 * R, -1);

        // Populate ONLY the attended KV tokens on HBM + mirror them in host sparse map for exact FP64 CPU check!
        // For dense slots (pos < 2051): contiguous [base .. base + pos_start + K - 1].
        // For sparse slots (pos >= 2051): 512 ascending blocks in [0 .. n_vis - 1] + tail [tail_start .. pos].
        struct SlotKvData {
            std::vector<int> tok_list; // global token indices uploaded for this slot
        };
        // Host map per (kh, global_tok) -> 256 BF16 K & V stored in compact vector of uploaded spans!
        std::vector<std::vector<int>> row_gslots(R);
        std::vector<int> all_gslots;
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < K; ++k) {
                int r = b * K + k;
                int p = cur_pos[b] + k;
                int base = kv_bases[b];
                if (p < 2051) {
                    for (int t = 0; t <= p; ++t) {
                        row_gslots[r].push_back(base + t);
                        all_gslots.push_back(base + t);
                    }
                } else {
                    int n_vis = (p + 1) >> 2;
                    int tail_start = n_vis << 2;
                    int tail_cnt = (p + 1) & 3;
                    h_tmeta[r * 4 + 0] = 512;
                    h_tmeta[r * 4 + 1] = tail_start;
                    h_tmeta[r * 4 + 2] = tail_cnt;
                    h_tmeta[r * 4 + 3] = 2048 + tail_cnt;
                    // Spread 512 strictly ascending blocks across [0 .. n_vis - 1] (hitting up to block 62,500!)
                    for (int bi = 0; bi < 512; ++bi) {
                        int blk = int((int64_t(bi) * (n_vis - 1)) / 511);
                        if (bi > 0 && blk <= h_topb[r * 512 + bi - 1]) blk = h_topb[r * 512 + bi - 1] + 1;
                        h_topb[r * 512 + bi] = blk;
                        for (int m = 0; m < 4; ++m) {
                            row_gslots[r].push_back(base + blk * 4 + m);
                            all_gslots.push_back(base + blk * 4 + m);
                        }
                    }
                    for (int m = 0; m < tail_cnt; ++m) {
                        row_gslots[r].push_back(base + tail_start + m);
                        all_gslots.push_back(base + tail_start + m);
                    }
                }
            }
        }
        std::sort(all_gslots.begin(), all_gslots.end());
        all_gslots.erase(std::unique(all_gslots.begin(), all_gslots.end()), all_gslots.end());

        // Group contiguous runs in all_gslots and upload seeded deterministic BF16 K/V directly to d_kcache/d_vcache!
        auto gen_kv_vec = [](int kh, int gslot, int is_v, uint16_t* dst) {
            uint64_t st = uint64_t(gslot) * 0x9e3779b97f4a7c15ull ^ (uint64_t(kh) << 17) ^ (uint64_t(is_v) << 33) ^ 0x55aa1234ull;
            for (int d = 0; d < 256; ++d) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                float x = (float(int32_t(st >> 40) - (1 << 23)) / float(1 << 23)) * 0.7f;
                dst[d] = f32_to_bf16(x);
            }
        };
        {
            std::vector<uint16_t> kbuf, vbuf;
            size_t i = 0;
            while (i < all_gslots.size()) {
                size_t j = i + 1;
                while (j < all_gslots.size() && all_gslots[j] == all_gslots[j - 1] + 1 && (j - i) < 4096) ++j;
                size_t cnt = j - i;
                int g0 = all_gslots[i];
                kbuf.resize(cnt * 256); vbuf.resize(cnt * 256);
                for (int kh = 0; kh < 2; ++kh) {
                    for (size_t c = 0; c < cnt; ++c) {
                        gen_kv_vec(kh, g0 + int(c), 0, kbuf.data() + c * 256);
                        gen_kv_vec(kh, g0 + int(c), 1, vbuf.data() + c * 256);
                    }
                    uint64_t off = (size_t(kh) * kTotalKvToks + size_t(g0)) * 256 * 2;
                    rt.upload_sync(kbuf.data(), d_kcache.addr() + off, cnt * 256 * 2);
                    rt.upload_sync(vbuf.data(), d_vcache.addr() + off, cnt * 256 * 2);
                }
                i = j;
            }
        }

        DeviceMem d_q(dev, h_q.size() * 2), d_gate(dev, h_gate.size() * 2), d_o(dev, 4096 * R * 2);
        DeviceMem d_meta(dev, h_meta.size() * 4), d_tm(dev, h_tmeta.size() * 4), d_tb(dev, h_topb.size() * 4);
        DeviceMem d_po(dev, size_t(256) * 8 * n_splits * 2 * R * 4);
        DeviceMem d_pm(dev, size_t(8) * n_splits * 2 * R * 4);
        DeviceMem d_pl(dev, size_t(8) * n_splits * 2 * R * 4);
        h2d(rt, h_q, d_q.addr()); h2d(rt, h_gate, d_gate.addr());
        h2d(rt, h_meta, d_meta.addr()); h2d(rt, h_tmeta, d_tm.addr()); h2d(rt, h_topb, d_tb.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 10> ts_sp = {
                t3(d_q.addr(),      DType::BF16, 256, 16, R),
                t3(d_kcache.addr(), DType::BF16, 256, kTotalKvToks, 2),
                t3(d_vcache.addr(), DType::BF16, 256, kTotalKvToks, 2),
                t2(d_tm.addr(),     DType::I32,  4, R),
                t2(d_tb.addr(),     DType::I32,  512, R),
                t2(d_meta.addr(),   DType::I32,  8, B),
                t1(d_dummy,         DType::F32,  64),
                t4(d_po.addr(),     DType::F32,  256, 8, n_splits, 2 * R),
                t3(d_pm.addr(),     DType::F32,  8, n_splits, 2 * R),
                t3(d_pl.addr(),     DType::F32,  8, n_splits, 2 * R),
            };
            std::array<uint32_t, 4> srfs_sp = {f32_bits(attn_scale), uint32_t(n_splits), uint32_t(K), 1u};
            uint32_t grid_sp = uint32_t(2 * R * n_splits);
            pl.add_tpc(isa_split, ts_sp, srfs_sp, grid_sp, 24u, -1, 0u, 0);

            std::array<DirectTpcTensor, 10> ts_mg = {
                t1(d_dummy,       DType::F32,  64),
                t1(d_dummy,       DType::F32,  64),
                t1(d_dummy,       DType::F32,  64),
                t1(d_dummy,       DType::F32,  64),
                t1(d_dummy,       DType::F32,  64),
                t2(d_gate.addr(), DType::BF16, 4096, R),
                t2(d_o.addr(),    DType::BF16, 4096, R),
                t4(d_po.addr(),   DType::F32,  256, 8, n_splits, 2 * R),
                t3(d_pm.addr(),   DType::F32,  8, n_splits, 2 * R),
                t3(d_pl.addr(),   DType::F32,  8, n_splits, 2 * R),
            };
            std::array<uint32_t, 4> srfs_mg = {f32_bits(attn_scale), uint32_t(n_splits), uint32_t(K), 2u};
            uint32_t wait_t = std::min(grid_sp, 24u);
            pl.add_tpc(isa_merge, ts_mg, srfs_mg, uint32_t(2 * R), 24u, 0, wait_t, -1);
            pl.prepare();
            pl.run();
        }
        auto got_o = d2h<uint16_t>(rt, d_o.addr(), 4096 * R);

        // Exact FP64 CPU reference across ALL R rows (mixed dense + sparse!)
        std::vector<double> ref_o(4096 * R, 0.0);
        uint16_t kv_tmp[256];
        double min_slot_cos = 1.0, max_slot_rel = 0.0;
        for (int r = 0; r < R; ++r) {
            const auto& gs = row_gslots[r];
            for (int kh = 0; kh < 2; ++kh) {
                std::vector<double> scores(8 * gs.size(), 0.0);
                double qf[8][256];
                for (int h = 0; h < 8; ++h)
                    for (int d = 0; d < 256; ++d)
                        qf[h][d] = bf16_to_f32(h_q[(size_t(r) * 16 + kh * 8 + h) * 256 + d]);

                double mx[8];
                for (int h = 0; h < 8; ++h) mx[h] = -1e30;
                for (size_t ti = 0; ti < gs.size(); ++ti) {
                    gen_kv_vec(kh, gs[ti], 0, kv_tmp);
                    double kf[256];
                    for (int d = 0; d < 256; ++d) kf[d] = bf16_to_f32(kv_tmp[d]);
                    for (int h = 0; h < 8; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < 256; ++d) dot += qf[h][d] * kf[d];
                        double sc = dot * double(attn_scale);
                        scores[h * gs.size() + ti] = sc;
                        if (sc > mx[h]) mx[h] = sc;
                    }
                }
                double lsum[8] = {0};
                double acc[8][256] = {{0}};
                for (size_t ti = 0; ti < gs.size(); ++ti) {
                    gen_kv_vec(kh, gs[ti], 1, kv_tmp);
                    double vf[256];
                    for (int d = 0; d < 256; ++d) vf[d] = bf16_to_f32(kv_tmp[d]);
                    for (int h = 0; h < 8; ++h) {
                        double w = std::exp(scores[h * gs.size() + ti] - mx[h]);
                        lsum[h] += w;
                        for (int d = 0; d < 256; ++d) acc[h][d] += w * vf[d];
                    }
                }
                for (int h = 0; h < 8; ++h) {
                    for (int d = 0; d < 256; ++d) {
                        size_t idx = (size_t(r) * 16 + kh * 8 + h) * 256 + d;
                        double g = sig64(bf16_to_f32(h_gate[idx]));
                        ref_o[idx] = (acc[h][d] / lsum[h]) * g;
                    }
                }
            }
            auto mr = cmp_bf16_f64(got_o.data() + size_t(r) * 4096, ref_o.data() + size_t(r) * 4096, 4096);
            if (mr.cos_sim < min_slot_cos) min_slot_cos = mr.cos_sim;
            if (mr.rel_l2  > max_slot_rel) max_slot_rel = mr.rel_l2;
        }
        auto mtot = cmp_bf16_f64(got_o.data(), ref_o.data(), ref_o.size());
        bool ok = (min_slot_cos >= 0.99999 && mtot.rel_l2 < 3.0e-3 && mtot.nan_inf == 0);
        if (!ok) ++fails;
        const char* tag = (tc == 0) ? "B=8 K=1 sp=3" : (tc == 1 ? "B=8 K=4 sp=2" : "B=8 K=4 2049->2052");
        std::printf("  [%s] T5 attn_batch split+merge (%-18s): rel=%.3e min_cos=%.8f max_row_rel=%.3e nan=%zu\n",
                    ok ? "PASS" : "FAIL", tag, mtot.rel_l2, min_slot_cos, max_slot_rel, mtot.nan_inf);
    }
    return fails;
}

// =========================================================================
// PART 2: REAL COLD-HBM MULTI-LAYER SILICON BENCHMARKS ON CARD 1
// =========================================================================
void run_cold_hbm_benchmarks(DirectRuntime& rt, synDeviceId dev,
                             uint64_t isa_ple, uint64_t isa_gconv, uint64_t isa_gdec,
                             uint64_t isa_aqkv, uint64_t isa_asplit, uint64_t isa_amerge,
                             uint64_t d_dummy) {
    std::printf("\n==================== PART 2: COLD-HBM MULTI-LAYER BENCHMARKS (CARD 1) ====================\n");

    // ---- 1. Layer-1 PLE (qwen4_ple_batch.o) — 8 rotating 16 MiB cold-HBM instances (> 48 MiB L2!) ----
    {
        constexpr int B = 8, C = 8192, Nrot = 16;
        DeviceMem d_zhat(dev, size_t(C) * 32 * 2), d_z(dev, size_t(C) * 32 * 2), d_xin(dev, size_t(C) * 32 * 2);
        DeviceMem d_w(dev, size_t(C) * 4 * 4 * Nrot), d_meta(dev, 4 * B * 4);
        DeviceMem d_pool(dev, size_t(C) * 9 * kMaxSlots * 2 * Nrot);
        DeviceMem d_snaps(dev, size_t(C) * 9 * kMaxK * kMaxSlots * 2 * Nrot); // 16 * 9.44 MiB = 151 MiB >> L2!
        std::vector<int32_t> h_meta(4 * B, 0);
        for (int b = 0; b < B; ++b) h_meta[b * 4 + 0] = b;
        h2d(rt, h_meta, d_meta.addr());

        for (int tc = 0; tc < 2; ++tc) {
            const int K = (tc == 0) ? 1 : 4;
            const int snaps = (tc == 0) ? 0 : 1;
            const int R = B * K;
            DirectPlan pl(rt);
            int sob = 0;
            for (int i = 0; i < Nrot; ++i) {
                int w_sob = (i == 0) ? -1 : (sob - 1);
                uint32_t wt = (i == 0) ? 0u : 24u;
                int s_sob = (i + 1 < Nrot) ? sob++ : -1;
                uint64_t w_off = uint64_t(i) * C * 4 * 4;
                uint64_t p_off = uint64_t(i) * C * 9 * kMaxSlots * 2;
                uint64_t s_off = uint64_t(i) * C * 9 * kMaxK * kMaxSlots * 2;
                std::array<DirectTpcTensor, 8> ts = {
                    t2(d_zhat.addr(), DType::BF16, C, R),
                    t2(d_z.addr(),    DType::BF16, C, R),
                    t2(d_xin.addr(),  DType::BF16, C, R),
                    t2(d_w.addr() + w_off, DType::F32, C, 4),
                    t3(d_pool.addr() + p_off, DType::BF16, C, 9, kMaxSlots),
                    t2(d_meta.addr(), DType::I32, 4, B),
                    t2(d_xin.addr(),  DType::BF16, C, R),
                    snaps ? t4(d_snaps.addr() + s_off, DType::BF16, C, 9, kMaxK, kMaxSlots)
                          : t3(d_pool.addr() + p_off,  DType::BF16, C, 9, kMaxSlots),
                };
                std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), uint32_t(snaps ? 2u : 0u)};
                pl.add_tpc(isa_ple, ts, srfs, uint32_t(B * 64), 24u, w_sob, wt, s_sob);
            }
            pl.prepare();
            double us = bench_plan_us(pl) / double(Nrot);
            std::printf("  [BENCH] 1L PLE  qwen4_ple_batch    B=8 K=%d (snaps=%d): %6.2f us/L\n", K, snaps, us);
        }
    }

    // ---- 2. 30-Layer Merged Cold-HBM GDN (qwen4_gdn_batch_conv + qwen4_gdn_batch_dec) ----
    // 30 distinct layers x (16 MiB s_pool + 4.26 MiB log_pool + 384 KiB conv_pool + 1.57 MiB conv_snaps) = 666 MiB >> 48 MiB L2!
    {
        constexpr int L = 30, B = 8, C = 8192;
        constexpr uint64_t kSOneL   = 128ull * 128 * 32 * kMaxSlots * 4;       // 16 MiB
        constexpr uint64_t kLogOneL = 128ull * 65 * kMaxK * 2 * kMaxSlots * 4; // 4.26 MiB
        constexpr uint64_t kCPOneL  = uint64_t(C) * 3 * kMaxSlots * 2;         // 384 KiB
        constexpr uint64_t kCSOneL  = uint64_t(C) * 3 * kMaxK * kMaxSlots * 2; // 3.15 MiB
        constexpr uint64_t kCWOneL  = uint64_t(C) * 4 * 4;                     // 128 KiB

        DeviceMem d_spool(dev, kSOneL * L);
        DeviceMem d_lpool(dev, kLogOneL * L);
        DeviceMem d_cpool(dev, kCPOneL * L);
        DeviceMem d_csnap(dev, kCSOneL * L);
        DeviceMem d_cw(dev, kCWOneL * L);
        DeviceMem d_qkv(dev, size_t(C) * 32 * 2), d_qkv_o(dev, size_t(C) * 32 * 2), d_z(dev, size_t(4096) * 32 * 2);
        DeviceMem d_ab(dev, 64 * 32 * 4), d_A(dev, 32 * 4), d_dt(dev, 32 * 4), d_nw(dev, 128 * 4);
        DeviceMem d_g(dev, 32 * 32 * 4), d_beta(dev, 32 * 32 * 4), d_out(dev, 4096 * 32 * 2);
        DeviceMem d_meta(dev, 4 * B * 4);

        // Zero s_pool & log_pool so FP32 math has zero NaN/denormals
        {
            std::vector<float> zbuf(kSOneL / 4, 0.0f);
            for (int l = 0; l < L; ++l) rt.upload_sync(zbuf.data(), d_spool.addr() + l * kSOneL, kSOneL);
            std::vector<float> lbuf(kLogOneL / 4, 0.0f);
            for (int l = 0; l < L; ++l) rt.upload_sync(lbuf.data(), d_lpool.addr() + l * kLogOneL, kLogOneL);
        }

        // GDN Conv benchmarks (30L merged cold-HBM)
        for (int tc = 0; tc < 2; ++tc) {
            const int K = (tc == 0) ? 1 : 4;
            const int snaps = (tc == 0) ? 0 : 1;
            const int R = B * K;
            std::vector<int32_t> h_meta(4 * B, 0);
            for (int b = 0; b < B; ++b) h_meta[b * 4 + 0] = b;
            h2d(rt, h_meta, d_meta.addr());

            DirectPlan pl(rt);
            int sob = 0;
            for (int l = 0; l < L; ++l) {
                int ws = (l == 0) ? -1 : (sob - 1);
                uint32_t wt = (l == 0) ? 0u : 24u;
                int ss = (l + 1 < L) ? sob++ : -1;
                std::array<DirectTpcTensor, 12> ts = {
                    t2(d_qkv.addr(), DType::BF16, C, R),
                    t2(d_cw.addr() + l * kCWOneL, DType::F32, C, 4),
                    t3(d_cpool.addr() + l * kCPOneL, DType::BF16, C, 3, kMaxSlots),
                    t1(d_dummy, DType::F32, C),
                    t2(d_meta.addr(), DType::I32, 4, B),
                    t2(d_ab.addr(), DType::F32, 64, R),
                    t1(d_A.addr(), DType::F32, 32),
                    t1(d_dt.addr(), DType::F32, 32),
                    t2(d_qkv_o.addr(), DType::BF16, C, R),
                    snaps ? t4(d_csnap.addr() + l * kCSOneL, DType::BF16, C, 3, kMaxK, kMaxSlots)
                          : t3(d_cpool.addr() + l * kCPOneL, DType::BF16, C, 3, kMaxSlots),
                    t2(d_g.addr(), DType::F32, 32, R),
                    t2(d_beta.addr(), DType::F32, 32, R),
                };
                std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), uint32_t((snaps ? 2u : 0u) | 16u)};
                pl.add_tpc(isa_gconv, ts, srfs, uint32_t(B * 64), 24u, ws, wt, ss);
            }
            pl.prepare();
            double tot_us = bench_plan_us(pl);
            std::printf("  [BENCH] 30L GDN qwen4_gdn_batch_conv B=8 K=%d (snaps=%d, do_ab=1): %6.2f us/L | %5.3f ms/30L\n",
                        K, snaps, tot_us / L, tot_us / 1000.0);
        }

        // GDN Dec benchmarks (30L merged cold-HBM: K=1 in-place, K=4 lazy w/ pend_a={0,1,2,3,4,0,4,2}, commit_only)
        struct GdnBenchCfg { const char* name; int K; uint32_t flags; int pa[8]; };
        const GdnBenchCfg cfgs[3] = {
            {"B=8 K=1 in-place (snap=0)",            1, 0u,      {0,0,0,0,0,0,0,0}},
            {"B=8 K=4 lazy (pend={0,1,2,3,4,0,4,2})",4, 2u << 1, {0,1,2,3,4,0,4,2}},
            {"B=8 commit_only (pend={0,1,2,3,4,0,4,2})", 0, 16u, {0,1,2,3,4,0,4,2}},
        };
        for (const auto& cfg : cfgs) {
            std::vector<int32_t> h_meta(4 * B, 0);
            for (int b = 0; b < B; ++b) {
                h_meta[b * 4 + 0] = b;
                h_meta[b * 4 + 1] = cfg.pa[b];
                h_meta[b * 4 + 2] = b & 1;
            }
            h2d(rt, h_meta, d_meta.addr());
            const int R = (cfg.K > 0) ? (B * cfg.K) : 1;

            DirectPlan pl(rt);
            int sob = 0;
            for (int l = 0; l < L; ++l) {
                int ws = (l == 0) ? -1 : (sob - 1);
                uint32_t wt = (l == 0) ? 0u : 24u;
                int ss = (l + 1 < L) ? sob++ : -1;
                std::array<DirectTpcTensor, 11> ts = {
                    t2(d_qkv_o.addr(), DType::BF16, C, R),
                    t2(d_z.addr(),     DType::BF16, 4096, R),
                    t2(d_g.addr(),     DType::F32,  32, R),
                    t2(d_beta.addr(),  DType::F32,  32, R),
                    t1(d_nw.addr(),    DType::F32,  128),
                    t4(d_spool.addr() + l * kSOneL, DType::F32, 128, 128, 32, kMaxSlots),
                    t4(d_spool.addr() + l * kSOneL, DType::F32, 128, 128, 32, kMaxSlots),
                    t2(d_out.addr(),   DType::BF16, 4096, R),
                    t5(d_lpool.addr() + l * kLogOneL, DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                    t5(d_lpool.addr() + l * kLogOneL, DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                    t2(d_meta.addr(),  DType::I32,  4, B),
                };
                std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(cfg.K), cfg.flags};
                pl.add_tpc(isa_gdec, ts, srfs, uint32_t(B * 32), 24u, ws, wt, ss);
            }
            pl.prepare();
            double tot_us = bench_plan_us(pl);
            std::printf("  [BENCH] 30L GDN qwen4_gdn_batch_dec  %-40s: %6.2f us/L | %5.3f ms/30L\n",
                        cfg.name, tot_us / L, tot_us / 1000.0);
        }
    }

    // ---- 3. 10-Layer Merged Cold-HBM Attn (qkv sub=0, idx sub=1, split + merge) ----
    // 10 distinct KV pools x 131,072 toks x 2 heads x 256 x 2B x 2 (K+V) = 2.56 GiB HBM!
    // Active attended KV across 8 mixed slots = (65+513+1901+2048 + 4*2051) = 12,731 toks = 26.1 MiB/L x 10 = 261 MiB >> 48 MiB L2!
    {
        constexpr int L = 10, B = 8;
        constexpr int kLayKvToks = 131072; // 131,072 toks per layer (16,384 per slot -> 100% genuine cold HBM!)
        constexpr int kLayKvBlks = kLayKvToks / 4;
        constexpr uint64_t kKvOneL = uint64_t(256) * kLayKvToks * 2 * 2; // 128 MiB per K or V per layer!
        const int b_pos[8]  = {64, 512, 1900, 2047, 2055, 8192, 12288, 16000};
        const int b_base[8] = {0, 16384, 32768, 49152, 65536, 81920, 98304, 114688};

        DeviceMem d_kpool(dev, kKvOneL * L), d_vpool(dev, kKvOneL * L); // 2.56 GiB total!
        DeviceMem d_kblk(dev, uint64_t(128) * kLayKvBlks * 2 * L);
        DeviceMem d_ktail(dev, uint64_t(128) * 3 * 2 * kMaxSlots * 2 * L);
        DeviceMem d_cos(dev, 32 * 16384 * 4), d_sin(dev, 32 * 16384 * 4);
        DeviceMem d_qg(dev, 8192 * 32 * 2), d_kv(dev, 1024 * 32 * 2), d_idx(dev, 640 * 32 * 2);
        DeviceMem d_qw(dev, 256 * 4), d_kw(dev, 256 * 4), d_iqw(dev, 128 * 4), d_ikw(dev, 128 * 4);
        DeviceMem d_q(dev, 4096 * 32 * 2), d_gate(dev, 4096 * 32 * 2), d_qi(dev, 512 * 32 * 2), d_o(dev, 4096 * 32 * 2);
        DeviceMem d_meta(dev, 8 * B * 4), d_tm(dev, 4 * 32 * 4), d_tb(dev, 512 * 32 * 4);
        DeviceMem d_po(dev, size_t(256) * 8 * 6 * 64 * 4), d_pm(dev, size_t(8) * 6 * 64 * 4), d_pl(dev, size_t(8) * 6 * 64 * 4);

        std::vector<int32_t> h_meta(8 * B, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 8 + 0] = b;
            h_meta[b * 8 + 1] = b_pos[b];
            h_meta[b * 8 + 2] = b_base[b];
            h_meta[b * 8 + 3] = b & 1;
        }
        h2d(rt, h_meta, d_meta.addr());

        for (int tc = 0; tc < 2; ++tc) {
            const int K = (tc == 0) ? 1 : 4;
            const int R = B * K;
            std::vector<int32_t> h_tm(4 * R, 0), h_tb(512 * R, 0);
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < K; ++k) {
                    int r = b * K + k, p = b_pos[b] + k;
                    if (p >= 2051) {
                        int n_vis = (p + 1) >> 2;
                        h_tm[r * 4 + 0] = 512;
                        h_tm[r * 4 + 1] = n_vis << 2;
                        h_tm[r * 4 + 2] = (p + 1) & 3;
                        h_tm[r * 4 + 3] = 2048 + ((p + 1) & 3);
                        for (int bi = 0; bi < 512; ++bi) h_tb[r * 512 + bi] = int((int64_t(bi) * (n_vis - 1)) / 511);
                    }
                }
            }
            h2d(rt, h_tm, d_tm.addr()); h2d(rt, h_tb, d_tb.addr());

            // 3a. 10L qkv sub=0
            double qkv_us = 0.0;
            {
                DirectPlan pl(rt);
                int sob = 0;
                uint32_t t_sigs = std::min<uint32_t>(R, 24u);
                for (int l = 0; l < L; ++l) {
                    int ws = (l == 0) ? -1 : (sob - 1);
                    uint32_t wt = (l == 0) ? 0u : t_sigs;
                    int ss = (l + 1 < L) ? sob++ : -1;
                    std::array<DirectTpcTensor, 11> ts = {
                        t2(d_qg.addr(), DType::BF16, 8192, R),
                        t2(d_kv.addr(), DType::BF16, 1024, R),
                        t1(d_qw.addr(), DType::F32, 256),
                        t1(d_kw.addr(), DType::F32, 256),
                        t2(d_cos.addr(), DType::F32, 32, 16384),
                        t2(d_sin.addr(), DType::F32, 32, 16384),
                        t2(d_meta.addr(), DType::I32, 8, B),
                        t3(d_q.addr(), DType::BF16, 256, 16, R),
                        t2(d_gate.addr(), DType::BF16, 4096, R),
                        t3(d_kpool.addr() + l * kKvOneL, DType::BF16, 256, kLayKvToks, 2),
                        t3(d_vpool.addr() + l * kKvOneL, DType::BF16, 256, kLayKvToks, 2),
                    };
                    std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(K), 0u};
                    pl.add_tpc(isa_aqkv, ts, srfs, uint32_t(R), 24u, ws, wt, ss);
                }
                pl.prepare();
                qkv_us = bench_plan_us(pl);
            }

            // 3b. 10L idx sub=1
            double idx_us = 0.0;
            {
                DirectPlan pl(rt);
                int sob = 0;
                for (int l = 0; l < L; ++l) {
                    int ws = (l == 0) ? -1 : (sob - 1);
                    uint32_t wt = (l == 0) ? 0u : uint32_t(B);
                    int ss = (l + 1 < L) ? sob++ : -1;
                    uint64_t boff = uint64_t(l) * 128 * kLayKvBlks * 2;
                    uint64_t toff = uint64_t(l) * 128 * 3 * 2 * kMaxSlots * 2;
                    std::array<DirectTpcTensor, 11> ts = {
                        t2(d_idx.addr(), DType::BF16, 640, R),
                        t1(d_iqw.addr(), DType::F32, 128),
                        t1(d_ikw.addr(), DType::F32, 128),
                        t4(d_ktail.addr() + toff, DType::BF16, 128, 3, 2, kMaxSlots),
                        t2(d_cos.addr(), DType::F32, 32, 16384),
                        t2(d_sin.addr(), DType::F32, 32, 16384),
                        t2(d_meta.addr(), DType::I32, 8, B),
                        t3(d_qi.addr(), DType::BF16, 128, 4, R),
                        t2(d_kblk.addr() + boff, DType::BF16, 128, kLayKvBlks),
                        t4(d_ktail.addr() + toff, DType::BF16, 128, 3, 2, kMaxSlots),
                        t1(d_dummy, DType::F32, 64),
                    };
                    std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(K), uint32_t(K > 1 ? 9u : 1u)};
                    pl.add_tpc(isa_aqkv, ts, srfs, uint32_t(B), 24u, ws, wt, ss);
                }
                pl.prepare();
                idx_us = bench_plan_us(pl);
            }

            // 3c. 10L split + merge (sweep n_splits = 1, 2, 3, 4 for K=1; 1, 2 for K=4)
            std::printf("  [BENCH] 10L Attn B=8 K=%d : qkv=%.2f us/L (%.3f ms/10L) | idx=%.2f us/L (%.3f ms/10L)\n",
                        K, qkv_us / L, qkv_us / 1000.0, idx_us / L, idx_us / 1000.0);
            const int sp_list_k1[4] = {1, 2, 3, 6};
            const int sp_list_k4[3] = {1, 2, 3};
            const int* sp_list = (K == 1) ? sp_list_k1 : sp_list_k4;
            const int n_sp_test = (K == 1) ? 4 : 3;
            for (int si = 0; si < n_sp_test; ++si) {
                const int nsp = sp_list[si];
                DirectPlan pl(rt);
                int sob = 0;
                uint32_t grid_sp = uint32_t(2 * R * nsp);
                uint32_t grid_mg = uint32_t(2 * R);
                uint32_t sp_sigs = std::min(grid_sp, 24u);
                uint32_t mg_sigs = std::min(grid_mg, 24u);
                for (int l = 0; l < L; ++l) {
                    int w_sp = (l == 0) ? -1 : (sob - 1);
                    uint32_t wt_sp = (l == 0) ? 0u : mg_sigs;
                    int s_sp = sob++;
                    int s_mg = (l + 1 < L) ? sob++ : -1;
                    std::array<DirectTpcTensor, 10> ts_sp = {
                        t3(d_q.addr(), DType::BF16, 256, 16, R),
                        t3(d_kpool.addr() + l * kKvOneL, DType::BF16, 256, kLayKvToks, 2),
                        t3(d_vpool.addr() + l * kKvOneL, DType::BF16, 256, kLayKvToks, 2),
                        t2(d_tm.addr(), DType::I32, 4, R),
                        t2(d_tb.addr(), DType::I32, 512, R),
                        t2(d_meta.addr(), DType::I32, 8, B),
                        t1(d_dummy, DType::F32, 64),
                        t4(d_po.addr(), DType::F32, 256, 8, nsp, 2 * R),
                        t3(d_pm.addr(), DType::F32, 8, nsp, 2 * R),
                        t3(d_pl.addr(), DType::F32, 8, nsp, 2 * R),
                    };
                    std::array<uint32_t, 4> srfs_sp = {f32_bits(0.0625f), uint32_t(nsp), uint32_t(K), 1u};
                    pl.add_tpc(isa_asplit, ts_sp, srfs_sp, grid_sp, 24u, w_sp, wt_sp, s_sp);

                    std::array<DirectTpcTensor, 10> ts_mg = {
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t2(d_gate.addr(), DType::BF16, 4096, R),
                        t2(d_o.addr(),    DType::BF16, 4096, R),
                        t4(d_po.addr(),   DType::F32,  256, 8, nsp, 2 * R),
                        t3(d_pm.addr(),   DType::F32,  8, nsp, 2 * R),
                        t3(d_pl.addr(),   DType::F32,  8, nsp, 2 * R),
                    };
                    std::array<uint32_t, 4> srfs_mg = {f32_bits(0.0625f), uint32_t(nsp), uint32_t(K), 2u};
                    pl.add_tpc(isa_amerge, ts_mg, srfs_mg, grid_mg, 24u, s_sp, sp_sigs, s_mg);
                }
                pl.prepare();
                double sm_us = bench_plan_us(pl);
                std::printf("  [BENCH] 10L Attn split+merge B=8 K=%d (n_splits=%d): %6.2f us/L | %5.3f ms/10L\n",
                            K, nsp, sm_us / L, sm_us / 1000.0);
            }
        }
    }
}

} // namespace

int main() {
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    std::printf("[INIT] Card 1 ready: SRAM base=0x%llx size=%.1f MiB sob=%u\n",
                (unsigned long long)rt.sram_base(), double(rt.sram_size()) / (1024.0 * 1024.0), rt.sob_count());

    const std::string kNew  = qwen4_direct::bf16_path("kernels/build_batch8/");
    const std::string kBase = qwen4_direct::bf16_path("kernels/build/");

    uint64_t isa_ple    = rt.load_tpc_elf(kNew + "qwen4_ple_batch.o");
    uint64_t isa_gconv  = rt.load_tpc_elf(kNew + "qwen4_gdn_batch_conv.o");
    uint64_t isa_gdec   = rt.load_tpc_elf(kNew + "qwen4_gdn_batch_dec.o");
    uint64_t isa_aqkv   = rt.load_tpc_elf(kNew + "qwen4_attn_batch_qkv.o");
    uint64_t isa_asplit = rt.load_tpc_elf(kNew + "qwen4_attn_batch_split.o");
    uint64_t isa_amerge = rt.load_tpc_elf(kNew + "qwen4_attn_batch_merge.o");

    const std::array<std::pair<const char*, uint64_t>, 6> loaded = {{
        {"qwen4_ple_batch.o",        isa_ple},
        {"qwen4_gdn_batch_conv.o",   isa_gconv},
        {"qwen4_gdn_batch_dec.o",    isa_gdec},
        {"qwen4_attn_batch_qkv.o",   isa_aqkv},
        {"qwen4_attn_batch_split.o", isa_asplit},
        {"qwen4_attn_batch_merge.o", isa_amerge},
    }};
    for (auto [name, isa] : loaded) {
        std::printf("  [ELF] %-26s .text=%5zu B (%5.2f KiB) small_vlm=%d\n",
                    name, rt.isa_text_bytes(isa), double(rt.isa_text_bytes(isa)) / 1024.0,
                    rt.isa_uses_small_vlm(isa) ? 1 : 0);
    }

    uint64_t isa_base_ple    = rt.load_tpc_elf(kBase + "qwen4_ple_ops.o");
    uint64_t isa_base_gconv  = rt.load_tpc_elf(kBase + "qwen4_gdn_conv.o");
    uint64_t isa_base_qknorm = rt.load_tpc_elf(kBase + "qwen4_qsa_qknorm.o");
    uint64_t isa_base_idx    = rt.load_tpc_elf(kBase + "qwen4_qsa_idx.o");

    DeviceMem d_dummy(sess.id(), 65536);

    std::printf("\n==================== PART 1: STRICT FP64 + BASELINE PARITY ====================\n");
    int fails = 0;
    fails += test_ple_batch(rt, sess.id(), isa_ple, isa_base_ple, d_dummy.addr());
    fails += test_gdn_batch_conv(rt, sess.id(), isa_gconv, isa_base_gconv);
    fails += test_gdn_batch_dec(rt, sess.id(), isa_gdec);
    fails += test_attn_batch(rt, sess.id(), isa_aqkv, isa_asplit, isa_amerge,
                             isa_base_qknorm, isa_base_idx, d_dummy.addr());
    std::printf("  ==> PART 1 SUMMARY: failures=%d\n", fails);

    if (fails == 0) {
        run_cold_hbm_benchmarks(rt, sess.id(), isa_ple, isa_gconv, isa_gdec,
                                isa_aqkv, isa_asplit, isa_amerge, d_dummy.addr());
    }

    std::printf("\n[DONE] test_batch8 completed cleanly (failures=%d).\n", fails);
    return fails ? 1 : 0;
}
