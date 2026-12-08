// SPDX-License-Identifier: Apache-2.0
// Card 1 (`module_id = 1`, NUMA 0) Comprehensive Parity & Cold-HBM Benchmark Suite
// for ALL 8 Dynamic Paged KV (PAGE_SIZE=256, max_slots=64, 256K) + Large-Batch (B=1..64) ELFs
// in `bf16/kernels/build_paged64/`:
//   T1. qwen4_ple_batch.o              (B=16,32,64; K=1 & K=2 snaps=1; shuffled slots in 0..63; FP64 parity)
//   T2. qwen4_gdn_batch_conv.o         (B=16,32,64; K=1,2; do_ab=1 distributed ct==(b&63); FP64 parity)
//   T3. qwen4_gdn_batch_dec.o          (B=64 K=1 in-place + B=32 K=4 snap_mode=2 w/ heterogeneous pending_a + commit_only)
//   T4. qwen4_attn_paged_qkv.o         (sub=0/1; B=32 K=4, B=64 K=1, B=1 K=1024 prefill, K=0 packed var-len; shuffled 256K pages)
//   T5. qwen4_attn_paged_split.o + qwen4_attn_batch_merge.o
//                                      (B=16 K=4 w/ Slot 17@200K, B=32 K=4, B=64 K=1, K=0 packed; shuffled 256K pages; mixed dense+sparse)
//   T6. qwen4_kblk_paged_gather.o      (shuffled 256K pages: 32K, 256K, partial boundary + zero-fill padding; 0 bit mismatches)
//   T7. qwen4_qsa_pf_gather_paged_v2.o (bit-exact vs build_qsapf_256k/qwen4_qsa_pf_gather_v2.o at 256K shuffled pages; q_mode=1,2,5)
//   Part 2: Cold-HBM Benchmarks across B=8,16,32,64 + kblk_paged_gather (32K, 256K < 20 us target) + pf_gather_paged vs non-paged!

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;

namespace {
constexpr int kTargetModuleId      = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kPagedDir = qwen4_direct::bf16_path("kernels/build_paged64/");
const std::string kBasePfDir = qwen4_direct::bf16_path("kernels/build_qsapf_256k/");
constexpr float kEps               = 1.0e-6f;
constexpr int kMaxSlots            = 64;
constexpr int kPageSize            = 256;
constexpr int kBlksPerPage         = 64;
constexpr int kMaxPagesPerSeq      = 1024; // 256K tokens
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
inline float bf16_round_f32(float x) {
    return bf16_to_f32(f32_to_bf16(x));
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
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
}
inline DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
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
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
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

template <typename T>
size_t count_mm(const T* a, const T* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) ++bad;
    return bad;
}

void fill_bf16(std::vector<uint16_t>& v, std::mt19937& rng, float lo = -1.2f, float hi = 1.2f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = f32_to_bf16(d(rng));
}
void fill_f32(std::vector<float>& v, std::mt19937& rng, float lo = -1.2f, float hi = 1.2f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
}

std::vector<int32_t> shuffled_slots(int B, std::mt19937& rng) {
    std::vector<int32_t> perm(kMaxSlots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    perm.resize(B);
    return perm;
}

void build_rope_tables(std::vector<float>& cos_tab, std::vector<float>& sin_tab, int max_pos) {
    cos_tab.resize(size_t(max_pos) * 32);
    sin_tab.resize(size_t(max_pos) * 32);
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < 32; ++i) {
            double theta = double(p) / std::pow(10000000.0, double(2 * i) / 64.0);
            cos_tab[size_t(p) * 32 + i] = float(std::cos(theta));
            sin_tab[size_t(p) * 32 + i] = float(std::sin(theta));
        }
    }
}

void ref_norm_rope_d256(const uint16_t* x_bf, const float* w_f32, const float* cos32, const float* sin32,
                        float eps, uint16_t* out_bf) {
    double x[256], ss = 0.0;
    for (int i = 0; i < 256; ++i) { x[i] = bf16_to_f32(x_bf[i]); ss += x[i] * x[i]; }
    double rrms = 1.0 / std::sqrt(ss / 256.0 + double(eps));
    double n[256];
    for (int i = 0; i < 256; ++i) n[i] = bf16_round_f32(float(x[i] * rrms * double(w_f32[i])));
    for (int i = 0; i < 32; ++i) {
        double c = cos32[i], s = sin32[i];
        out_bf[i]      = f32_to_bf16(float(n[i] * c - n[i + 32] * s));
        out_bf[i + 32] = f32_to_bf16(float(n[i + 32] * c + n[i] * s));
    }
    for (int i = 64; i < 256; ++i) out_bf[i] = f32_to_bf16(float(n[i]));
}

void ref_norm_rope_d128(const double* x, const float* w_f32, const float* cos32, const float* sin32,
                        float eps, uint16_t* out_bf) {
    double ss = 0.0;
    for (int i = 0; i < 128; ++i) ss += x[i] * x[i];
    double rrms = 1.0 / std::sqrt(ss / 128.0 + double(eps));
    double n[128];
    for (int i = 0; i < 128; ++i) n[i] = bf16_round_f32(float(x[i] * rrms * double(w_f32[i])));
    for (int i = 0; i < 32; ++i) {
        double c = cos32[i], s = sin32[i];
        out_bf[i]      = f32_to_bf16(float(n[i] * c - n[i + 32] * s));
        out_bf[i + 32] = f32_to_bf16(float(n[i + 32] * c + n[i] * s));
    }
    for (int i = 64; i < 128; ++i) out_bf[i] = f32_to_bf16(float(n[i]));
}

// =========================================================================
// T1: qwen4_ple_batch.o (B=16, 32, 64; max_slots=64; shuffled slots + per-slot reset!)
// =========================================================================
int test_ple_batch(DirectRuntime& rt, synDeviceId dev, uint64_t isa_ple, std::mt19937& rng) {
    int fails = 0;
    constexpr int C = 8192;
    struct Case { int B; int K; int snaps; };
    Case cases[] = {{16, 1, 0}, {32, 2, 1}, {64, 1, 0}};
    for (auto tc : cases) {
        const int B = tc.B, K = tc.K, R = B * K;
        auto slots = shuffled_slots(B, rng);
        std::vector<uint16_t> h_zhat(size_t(R) * C), h_z(size_t(R) * C), h_xin(size_t(R) * C);
        std::vector<float> h_w(size_t(C) * 4);
        std::vector<uint16_t> h_pool(size_t(kMaxSlots) * 9 * C);
        fill_bf16(h_zhat, rng, -1.2f, 1.2f);
        fill_bf16(h_z, rng, -1.2f, 1.2f);
        fill_bf16(h_xin, rng, -1.2f, 1.2f);
        fill_f32(h_w, rng, -0.5f, 0.5f);
        fill_bf16(h_pool, rng, -1.2f, 1.2f);

        std::vector<int32_t> h_meta(size_t(B) * 4, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = (b % 7 == 3) ? 1 : 0; // heterogeneous per-slot resets
        }

        DeviceMem d_zhat(dev, h_zhat.size() * 2), d_z(dev, h_z.size() * 2), d_xin(dev, h_xin.size() * 2);
        DeviceMem d_w(dev, h_w.size() * 4), d_pool(dev, h_pool.size() * 2), d_meta(dev, h_meta.size() * 4);
        DeviceMem d_xout(dev, h_xin.size() * 2);
        DeviceMem d_snaps(dev, size_t(kMaxSlots) * kMaxK * 9 * C * 2);
        h2d(rt, h_zhat, d_zhat.addr()); h2d(rt, h_z, d_z.addr()); h2d(rt, h_xin, d_xin.addr());
        h2d(rt, h_w, d_w.addr()); h2d(rt, h_pool, d_pool.addr()); h2d(rt, h_meta, d_meta.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(d_zhat.addr(), DType::BF16, C, R),
                t2(d_z.addr(),    DType::BF16, C, R),
                t2(d_xin.addr(),  DType::BF16, C, R),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t3(d_pool.addr(), DType::BF16, C, 9, kMaxSlots),
                t2(d_meta.addr(), DType::I32,  4, B),
                t2(d_xout.addr(), DType::BF16, C, R),
                tc.snaps ? t4(d_snaps.addr(), DType::BF16, C, 9, kMaxK, kMaxSlots)
                         : t3(d_pool.addr(),  DType::BF16, C, 9, kMaxSlots),
            };
            std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), uint32_t(tc.snaps ? 2u : 0u)};
            pl.add_tpc(isa_ple, ts, srfs, uint32_t(B * 64), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_xout  = d2h<uint16_t>(rt, d_xout.addr(), h_xin.size());
        auto got_pool  = d2h<uint16_t>(rt, d_pool.addr(), h_pool.size());
        auto got_snaps = tc.snaps ? d2h<uint16_t>(rt, d_snaps.addr(), size_t(kMaxSlots) * kMaxK * 9 * C)
                                  : std::vector<uint16_t>{};

        std::vector<double> ref_xout(size_t(R) * C, 0.0);
        std::vector<uint16_t> ref_pool = h_pool;
        size_t sn_bad = 0;
        for (int b = 0; b < B; ++b) {
            int s = slots[b], rst = h_meta[b * 4 + 1] & 1;
            std::vector<uint16_t> ring(9 * C, 0);
            if (!rst) std::copy_n(h_pool.data() + size_t(s) * 9 * C, 9 * C, ring.data());
            int rp = 0;
            for (int k = 0; k < K; ++k) {
                int r = b * K + k;
                int i0 = rp, i1 = (rp + 3) % 9, i2 = (rp + 6) % 9;
                for (int c = 0; c < C; ++c) {
                    double cur = bf16_to_f32(h_zhat[size_t(r) * C + c]);
                    double acc = bf16_to_f32(ring[i0 * C + c]) * h_w[0 * C + c]
                               + bf16_to_f32(ring[i1 * C + c]) * h_w[1 * C + c]
                               + bf16_to_f32(ring[i2 * C + c]) * h_w[2 * C + c]
                               + cur * h_w[3 * C + c];
                    double sv = acc * sig64(acc);
                    ref_xout[size_t(r) * C + c] = bf16_to_f32(h_xin[size_t(r) * C + c])
                                                + (bf16_to_f32(h_z[size_t(r) * C + c]) + sv);
                    ring[rp * C + c] = h_zhat[size_t(r) * C + c];
                }
                rp = (rp + 1) % 9;
                if (tc.snaps) {
                    // Snapshot stores logical chronological order [0..8] starting from rp!
                    for (int t = 0; t < 9; ++t) {
                        int src_t = (rp + t) % 9;
                        const uint16_t* gp = &got_snaps[((size_t(s) * kMaxK + k) * 9 + t) * C];
                        sn_bad += count_mm(gp, &ring[src_t * C], C);
                    }
                }
            }
            if (!tc.snaps) {
                for (int t = 0; t < 9; ++t) {
                    int src_t = (rp + t) % 9;
                    std::copy_n(&ring[src_t * C], C, &ref_pool[(size_t(s) * 9 + t) * C]);
                }
            }
        }
        auto m = cmp_bf16_f64(got_xout.data(), ref_xout.data(), ref_xout.size());
        size_t pool_bad = count_mm(got_pool.data(), ref_pool.data(), ref_pool.size());
        bool ok = (m.nan_inf == 0 && m.rel_l2 < 2.5e-3 && m.cos_sim > 0.99999 && pool_bad == 0 && sn_bad == 0);
        if (!ok) ++fails;
        printf("  [%s] T1 PLE-BATCH  B=%2d K=%d snaps=%d : rel=%.2e cos=%.6f pool_bad=%zu sn_bad=%zu\n",
               ok ? "PASS" : "FAIL", B, K, tc.snaps, m.rel_l2, m.cos_sim, pool_bad, sn_bad);
    }
    return fails;
}

// =========================================================================
// T2: qwen4_gdn_batch_conv.o (B=16, 32, 64; do_ab=1 distributed ct==(b&63)!)
// =========================================================================
int test_gdn_conv(DirectRuntime& rt, synDeviceId dev, uint64_t isa_conv, std::mt19937& rng) {
    int fails = 0;
    constexpr int C = 8192;
    struct Case { int B; int K; int snaps; int has_bias; int ab_bf16; int a_log; };
    Case cases[] = {
        {16, 2, 1, 0, 1, 1},
        {32, 2, 1, 1, 0, 0},
        {64, 1, 0, 1, 1, 1},
    };
    for (auto tc : cases) {
        const int B = tc.B, K = tc.K, R = B * K;
        auto slots = shuffled_slots(B, rng);
        std::vector<uint16_t> h_qkv(size_t(R) * C), h_pool(size_t(kMaxSlots) * 3 * C), h_ab_bf(size_t(R) * 64);
        std::vector<float> h_w(size_t(C) * 4), h_bias(C), h_A(32), h_dt(32), h_ab_f(size_t(R) * 64);
        fill_bf16(h_qkv, rng, -1.2f, 1.2f);
        fill_bf16(h_pool, rng, -1.2f, 1.2f);
        fill_f32(h_w, rng, -0.5f, 0.5f);
        fill_f32(h_bias, rng, -0.2f, 0.2f);
        fill_f32(h_dt, rng, -0.5f, 0.5f);
        fill_f32(h_ab_f, rng, -2.0f, 2.0f);
        for (size_t i = 0; i < h_ab_f.size(); ++i) h_ab_bf[i] = f32_to_bf16(h_ab_f[i]);
        std::uniform_real_distribution<float> ua(-0.5f, 0.5f);
        for (int h = 0; h < 32; ++h) {
            float al = ua(rng);
            h_A[h] = tc.a_log ? al : -std::exp(al);
        }

        std::vector<int32_t> h_meta(size_t(B) * 4, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 1] = (b % 9 == 5) ? 1 : 0; // heterogeneous reset
        }

        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_w(dev, h_w.size() * 4), d_pool(dev, h_pool.size() * 2);
        DeviceMem d_bias(dev, h_bias.size() * 4), d_meta(dev, h_meta.size() * 4);
        DeviceMem d_ab(dev, tc.ab_bf16 ? h_ab_bf.size() * 2 : h_ab_f.size() * 4);
        DeviceMem d_A(dev, 32 * 4), d_dt(dev, 32 * 4);
        DeviceMem d_out(dev, h_qkv.size() * 2), d_snaps(dev, size_t(kMaxSlots) * kMaxK * 3 * C * 2);
        DeviceMem d_g(dev, size_t(R) * 32 * 4), d_bt(dev, size_t(R) * 32 * 4);
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_w, d_w.addr()); h2d(rt, h_pool, d_pool.addr());
        h2d(rt, h_bias, d_bias.addr()); h2d(rt, h_meta, d_meta.addr());
        if (tc.ab_bf16) h2d(rt, h_ab_bf, d_ab.addr()); else h2d(rt, h_ab_f, d_ab.addr());
        h2d(rt, h_A, d_A.addr()); h2d(rt, h_dt, d_dt.addr());

        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 12> ts = {
                t2(d_qkv.addr(),  DType::BF16, C, R),
                t2(d_w.addr(),    DType::F32,  C, 4),
                t3(d_pool.addr(), DType::BF16, C, 3, kMaxSlots),
                t1(d_bias.addr(), DType::F32,  C),
                t2(d_meta.addr(), DType::I32,  4, B),
                t2(d_ab.addr(),   tc.ab_bf16 ? DType::BF16 : DType::F32, 64, R),
                t1(d_A.addr(),    DType::F32,  32),
                t1(d_dt.addr(),   DType::F32,  32),
                t2(d_out.addr(),  DType::BF16, C, R),
                tc.snaps ? t4(d_snaps.addr(), DType::BF16, C, 3, kMaxK, kMaxSlots)
                         : t3(d_pool.addr(),  DType::BF16, C, 3, kMaxSlots),
                t2(d_g.addr(),    DType::F32,  32, R),
                t2(d_bt.addr(),   DType::F32,  32, R),
            };
            uint32_t fl = (tc.snaps ? 2u : 0u) | (tc.has_bias ? 4u : 0u) | 16u
                        | (tc.ab_bf16 ? 32u : 0u) | (tc.a_log ? 64u : 0u);
            std::array<uint32_t, 3> srfs = {uint32_t(B), uint32_t(K), fl};
            pl.add_tpc(isa_conv, ts, srfs, uint32_t(B * 64), 24u);
            pl.prepare();
            pl.run();
        }
        auto got_out   = d2h<uint16_t>(rt, d_out.addr(), h_qkv.size());
        auto got_pool  = d2h<uint16_t>(rt, d_pool.addr(), h_pool.size());
        auto got_snaps = tc.snaps ? d2h<uint16_t>(rt, d_snaps.addr(), size_t(kMaxSlots) * kMaxK * 3 * C)
                                  : std::vector<uint16_t>{};
        auto got_g     = d2h<float>(rt, d_g.addr(), size_t(R) * 32);
        auto got_bt    = d2h<float>(rt, d_bt.addr(), size_t(R) * 32);

        std::vector<double> ref_out(size_t(R) * C, 0.0), ref_g(size_t(R) * 32), ref_bt(size_t(R) * 32);
        std::vector<uint16_t> ref_pool = h_pool;
        size_t sn_bad = 0;
        for (int b = 0; b < B; ++b) {
            int s = slots[b], rst = h_meta[b * 4 + 1] & 1;
            std::vector<uint16_t> h0(C, 0), h1(C, 0), h2(C, 0);
            if (!rst) {
                std::copy_n(&h_pool[(size_t(s) * 3 + 0) * C], C, h0.data());
                std::copy_n(&h_pool[(size_t(s) * 3 + 1) * C], C, h1.data());
                std::copy_n(&h_pool[(size_t(s) * 3 + 2) * C], C, h2.data());
            }
            for (int k = 0; k < K; ++k) {
                int r = b * K + k;
                for (int c = 0; c < C; ++c) {
                    uint16_t cur_bf = h_qkv[size_t(r) * C + c];
                    double acc = bf16_to_f32(h0[c]) * h_w[0 * C + c]
                               + bf16_to_f32(h1[c]) * h_w[1 * C + c]
                               + bf16_to_f32(h2[c]) * h_w[2 * C + c]
                               + bf16_to_f32(cur_bf) * h_w[3 * C + c]
                               + (tc.has_bias ? double(h_bias[c]) : 0.0);
                    ref_out[size_t(r) * C + c] = acc * sig64(acc);
                    h0[c] = h1[c]; h1[c] = h2[c]; h2[c] = cur_bf;
                }
                if (tc.snaps) {
                    size_t off = ((size_t(s) * kMaxK + k) * 3) * C;
                    sn_bad += count_mm(&got_snaps[off + 0 * C], h0.data(), C);
                    sn_bad += count_mm(&got_snaps[off + 1 * C], h1.data(), C);
                    sn_bad += count_mm(&got_snaps[off + 2 * C], h2.data(), C);
                }
                for (int h = 0; h < 32; ++h) {
                    double av = tc.ab_bf16 ? bf16_to_f32(h_ab_bf[size_t(r) * 64 + h])
                                           : double(h_ab_f[size_t(r) * 64 + h]);
                    double bv = tc.ab_bf16 ? bf16_to_f32(h_ab_bf[size_t(r) * 64 + 32 + h])
                                           : double(h_ab_f[size_t(r) * 64 + 32 + h]);
                    double negA = tc.a_log ? -std::exp(double(h_A[h])) : double(h_A[h]);
                    ref_g[size_t(r) * 32 + h]  = negA * softplus64(av + double(h_dt[h]));
                    ref_bt[size_t(r) * 32 + h] = sig64(bv);
                }
            }
            if (!tc.snaps) {
                std::copy_n(h0.data(), C, &ref_pool[(size_t(s) * 3 + 0) * C]);
                std::copy_n(h1.data(), C, &ref_pool[(size_t(s) * 3 + 1) * C]);
                std::copy_n(h2.data(), C, &ref_pool[(size_t(s) * 3 + 2) * C]);
            }
        }
        auto my = cmp_bf16_f64(got_out.data(), ref_out.data(), ref_out.size());
        auto mg = cmp_f32_f64(got_g.data(), ref_g.data(), ref_g.size());
        auto mb = cmp_f32_f64(got_bt.data(), ref_bt.data(), ref_bt.size());
        size_t pool_bad = count_mm(got_pool.data(), ref_pool.data(), ref_pool.size());
        bool ok = (my.nan_inf == 0 && my.rel_l2 < 2.5e-3 && my.cos_sim > 0.99999 &&
                   mg.nan_inf == 0 && mg.rel_l2 < 1e-5 && mb.nan_inf == 0 && mb.rel_l2 < 1e-5 &&
                   pool_bad == 0 && sn_bad == 0);
        if (!ok) ++fails;
        printf("  [%s] T2 GDN-CONV   B=%2d K=%d snaps=%d : y_rel=%.2e g_rel=%.2e bt_rel=%.2e pool_bad=%zu sn_bad=%zu\n",
               ok ? "PASS" : "FAIL", B, K, tc.snaps, my.rel_l2, mg.rel_l2, mb.rel_l2, pool_bad, sn_bad);
    }
    return fails;
}

// =========================================================================
// T3: qwen4_gdn_batch_dec.o (B=64 K=1 in-place + B=32 K=4 snap_mode=2 + 2-step commit_only!)
// =========================================================================
void cpu_gdn_step_f64(std::vector<double>& S, const uint16_t* qkv_row, const uint16_t* z_row,
                      const float* g_row, const float* beta_row, const float* norm_w,
                      double* out_row) {
    constexpr double q_scale = 0.08838834764831845;
    for (int h = 0; h < 32; ++h) {
        int h_kv = h >> 1;
        double q[128], k[128], v[128], z[128], sq_q = 0.0, sq_k = 0.0;
        for (int i = 0; i < 128; ++i) {
            q[i] = bf16_to_f32(qkv_row[h_kv * 128 + i]);
            k[i] = bf16_to_f32(qkv_row[2048 + h_kv * 128 + i]);
            v[i] = bf16_to_f32(qkv_row[4096 + h * 128 + i]);
            z[i] = bf16_to_f32(z_row[h * 128 + i]);
            sq_q += q[i] * q[i]; sq_k += k[i] * k[i];
        }
        double rq = q_scale / std::sqrt(sq_q + kEps), rk = 1.0 / std::sqrt(sq_k + kEps);
        for (int i = 0; i < 128; ++i) { q[i] *= rq; k[i] *= rk; }
        double dec = std::exp(double(g_row[h])), beta = double(beta_row[h]);
        double* Sh = S.data() + size_t(h) * 128 * 128;
        double vp[128] = {0};
        for (int ki = 0; ki < 128; ++ki)
            for (int vi = 0; vi < 128; ++vi) vp[vi] += Sh[ki * 128 + vi] * k[ki];
        double delta[128], o[128] = {0};
        for (int vi = 0; vi < 128; ++vi) delta[vi] = beta * (v[vi] - dec * vp[vi]);
        for (int ki = 0; ki < 128; ++ki)
            for (int vi = 0; vi < 128; ++vi) {
                double nv = Sh[ki * 128 + vi] * dec + delta[vi] * k[ki];
                Sh[ki * 128 + vi] = nv;
                o[vi] += nv * q[ki];
            }
        double sq_o = 0.0;
        for (int vi = 0; vi < 128; ++vi) sq_o += o[vi] * o[vi];
        double ro = 1.0 / std::sqrt(sq_o / 128.0 + kEps);
        for (int vi = 0; vi < 128; ++vi) out_row[h * 128 + vi] = (o[vi] * ro) * double(norm_w[vi]) * sig64(z[vi]);
    }
}

int test_gdn_dec(DirectRuntime& rt, synDeviceId dev, uint64_t isa_dec, std::mt19937& rng) {
    int fails = 0;
    constexpr size_t kSOne    = 128ull * 128 * 32;
    constexpr size_t kSPool   = kSOne * kMaxSlots;          // 134 MiB
    constexpr size_t kLogOne  = 128ull * 65 * kMaxK * 2;
    constexpr size_t kLogPool = kLogOne * kMaxSlots;        // 34.1 MiB

    std::vector<float> h_nw(128);
    fill_f32(h_nw, rng, 0.5f, 1.5f);
    DeviceMem d_nw(dev, 128 * 4);
    DeviceMem d_spool(dev, kSPool * 4);
    DeviceMem d_lpool(dev, kLogPool * 4);
    h2d(rt, h_nw, d_nw.addr());

    // T3a: B=64, K=1 in-place (all 64 slots active, mixed per-slot resets!)
    {
        const int B = 64, K = 1, R = 64;
        auto slots = shuffled_slots(B, rng);
        std::vector<float> h_sp(kSPool);
        fill_f32(h_sp, rng, -0.2f, 0.2f);
        std::vector<uint16_t> h_qkv(size_t(R) * 8192), h_z(size_t(R) * 4096);
        std::vector<float> h_g(size_t(R) * 32), h_bt(size_t(R) * 32);
        fill_bf16(h_qkv, rng, -1.0f, 1.0f); fill_bf16(h_z, rng, -2.0f, 2.0f);
        fill_f32(h_g, rng, -1.2f, -0.05f);  fill_f32(h_bt, rng, 0.05f, 0.95f);

        std::vector<int32_t> h_meta(size_t(B) * 4, 0);
        for (int b = 0; b < B; ++b) {
            h_meta[b * 4 + 0] = slots[b];
            h_meta[b * 4 + 3] = (b % 11 == 2) ? 1 : 0;
        }
        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_z(dev, h_z.size() * 2);
        DeviceMem d_g(dev, h_g.size() * 4), d_bt(dev, h_bt.size() * 4);
        DeviceMem d_out(dev, h_z.size() * 2), d_meta(dev, h_meta.size() * 4);
        h2d(rt, h_sp, d_spool.addr()); h2d(rt, h_meta, d_meta.addr());
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_z, d_z.addr());
        h2d(rt, h_g, d_g.addr()); h2d(rt, h_bt, d_bt.addr());

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 11> ts = {
            t2(d_qkv.addr(), DType::BF16, 8192, R), t2(d_z.addr(), DType::BF16, 4096, R),
            t2(d_g.addr(), DType::F32, 32, R), t2(d_bt.addr(), DType::F32, 32, R),
            t1(d_nw.addr(), DType::F32, 128),
            t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
            t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
            t2(d_out.addr(), DType::BF16, 4096, R),
            t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
            t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
            t2(d_meta.addr(), DType::I32, 4, B),
        };
        std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(K), 0u};
        pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
        pl.prepare();
        pl.run();

        auto got_out = d2h<uint16_t>(rt, d_out.addr(), h_z.size());
        auto got_sp  = d2h<float>(rt, d_spool.addr(), kSPool);

        std::vector<double> ref_out(h_z.size(), 0.0), ref_sp(kSPool, 0.0);
        for (size_t i = 0; i < kSPool; ++i) ref_sp[i] = h_sp[i];
        for (int b = 0; b < B; ++b) {
            int s = slots[b];
            std::vector<double> S(kSOne, 0.0);
            if (!(h_meta[b * 4 + 3] & 1)) for (size_t i = 0; i < kSOne; ++i) S[i] = h_sp[size_t(s) * kSOne + i];
            cpu_gdn_step_f64(S, &h_qkv[size_t(b) * 8192], &h_z[size_t(b) * 4096],
                             &h_g[b * 32], &h_bt[b * 32], h_nw.data(), &ref_out[size_t(b) * 4096]);
            for (size_t i = 0; i < kSOne; ++i) ref_sp[size_t(s) * kSOne + i] = S[i];
        }
        auto mo = cmp_bf16_f64(got_out.data(), ref_out.data(), ref_out.size());
        auto ms = cmp_f32_f64(got_sp.data(), ref_sp.data(), ref_sp.size());
        bool ok = (ms.nan_inf == 0 && ms.rel_l2 < 3e-6 && mo.nan_inf == 0 && mo.rel_l2 < 2e-3 && mo.cos_sim > 0.99999);
        if (!ok) ++fails;
        printf("  [%s] T3a GDN-DEC   B=64 K=1 in-place : S_rel=%.2e out_rel=%.2e cos=%.6f\n",
               ok ? "PASS" : "FAIL", ms.rel_l2, mo.rel_l2, mo.cos_sim);
    }

    // T3b: B=32, K=4 (R=128), snap_mode=2 w/ heterogeneous pending_a & log_cur + commit_only 2-step round-trip!
    {
        const int B = 32, K = 4, R = B * K;
        auto slots = shuffled_slots(B, rng);
        std::vector<int> pend_a(B), log_cur(B), pend_next(B);
        for (int b = 0; b < B; ++b) {
            pend_a[b]    = b % 5;         // {0,1,2,3,4} heterogeneous!
            log_cur[b]   = (b * 3) & 1;   // mixed bank 0/1
            pend_next[b] = (b + 2) % 5;   // heterogeneous commit count after verify!
        }

        std::vector<float> h_sp(kSPool), h_lp(kLogPool, 0.0f);
        fill_f32(h_sp, rng, -0.2f, 0.2f);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f), ug(-1.2f, -0.05f);

        std::vector<double> ref_sp(kSPool, 0.0);
        for (size_t i = 0; i < kSPool; ++i) ref_sp[i] = h_sp[i];
        for (int b = 0; b < B; ++b) {
            int s = slots[b], rst = (b == 13) ? 1 : 0;
            std::vector<double> S(kSOne, 0.0);
            if (!rst) for (size_t i = 0; i < kSOne; ++i) S[i] = h_sp[size_t(s) * kSOne + i];
            for (int j = 0; j < pend_a[b]; ++j) {
                for (int h = 0; h < 32; ++h) {
                    float gj = ug(rng);
                    double dec = std::exp(double(gj)), dv[128], kv[128];
                    size_t base_s = (((size_t(s) * 2 + log_cur[b]) * kMaxK + j) * 65);
                    for (int i = 0; i < 128; ++i) {
                        float d0 = ud(rng) * 0.2f, k0 = ud(rng) * 0.1f;
                        dv[i] = d0; kv[i] = k0;
                        h_lp[(base_s + h) * 128 + i]      = d0;
                        h_lp[(base_s + 32 + h) * 128 + i] = k0;
                    }
                    h_lp[(base_s + 64) * 128 + h] = gj;
                    double* Sh = S.data() + size_t(h) * 128 * 128;
                    for (int ki = 0; ki < 128; ++ki)
                        for (int vi = 0; vi < 128; ++vi) Sh[ki * 128 + vi] = Sh[ki * 128 + vi] * dec + dv[vi] * kv[ki];
                }
            }
            for (size_t i = 0; i < kSOne; ++i) ref_sp[size_t(s) * kSOne + i] = S[i];
        }

        std::vector<uint16_t> h_qkv(size_t(R) * 8192), h_z(size_t(R) * 4096);
        std::vector<float> h_g(size_t(R) * 32), h_bt(size_t(R) * 32);
        fill_bf16(h_qkv, rng, -0.9f, 0.9f); fill_bf16(h_z, rng, -2.0f, 2.0f);
        fill_f32(h_g, rng, -1.2f, -0.05f);  fill_f32(h_bt, rng, 0.05f, 0.95f);

        std::vector<double> ref_out(h_z.size(), 0.0);
        for (int b = 0; b < B; ++b) {
            int s = slots[b];
            std::vector<double> S(kSOne, 0.0), S_commit(kSOne, 0.0);
            for (size_t i = 0; i < kSOne; ++i) S[i] = ref_sp[size_t(s) * kSOne + i];
            if (pend_next[b] == 0) S_commit = S;
            for (int k = 0; k < K; ++k) {
                int r = b * K + k;
                cpu_gdn_step_f64(S, &h_qkv[size_t(r) * 8192], &h_z[size_t(r) * 4096],
                                 &h_g[size_t(r) * 32], &h_bt[size_t(r) * 32], h_nw.data(),
                                 &ref_out[size_t(r) * 4096]);
                if (k + 1 == pend_next[b]) S_commit = S;
            }
            for (size_t i = 0; i < kSOne; ++i) ref_sp[size_t(s) * kSOne + i] = S_commit[i];
        }

        std::vector<int32_t> meta1(size_t(B) * 4, 0), meta2(size_t(B) * 4, 0);
        for (int b = 0; b < B; ++b) {
            meta1[b * 4 + 0] = slots[b]; meta1[b * 4 + 1] = pend_a[b];
            meta1[b * 4 + 2] = log_cur[b]; meta1[b * 4 + 3] = (b == 13) ? 1 : 0;
            meta2[b * 4 + 0] = slots[b]; meta2[b * 4 + 1] = pend_next[b];
            meta2[b * 4 + 2] = log_cur[b] ^ 1; meta2[b * 4 + 3] = 0;
        }
        DeviceMem d_qkv(dev, h_qkv.size() * 2), d_z(dev, h_z.size() * 2);
        DeviceMem d_g(dev, h_g.size() * 4), d_bt(dev, h_bt.size() * 4), d_out(dev, h_z.size() * 2);
        DeviceMem d_m1(dev, meta1.size() * 4), d_m2(dev, meta2.size() * 4);
        h2d(rt, h_sp, d_spool.addr()); h2d(rt, h_lp, d_lpool.addr());
        h2d(rt, h_qkv, d_qkv.addr()); h2d(rt, h_z, d_z.addr());
        h2d(rt, h_g, d_g.addr()); h2d(rt, h_bt, d_bt.addr());
        h2d(rt, meta1, d_m1.addr()); h2d(rt, meta2, d_m2.addr());

        // Step 1: commit pending_a + verify K=4 + write lazy log to log_cur^1 (snap_mode=2 -> flags bit1=1 => 2u)
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_qkv.addr(), DType::BF16, 8192, R), t2(d_z.addr(), DType::BF16, 4096, R),
                t2(d_g.addr(), DType::F32, 32, R), t2(d_bt.addr(), DType::F32, 32, R),
                t1(d_nw.addr(), DType::F32, 128),
                t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
                t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
                t2(d_out.addr(), DType::BF16, 4096, R),
                t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                t2(d_m1.addr(), DType::I32, 4, B),
            };
            std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(K), 4u};
            pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
            pl.prepare();
            pl.run();
        }
        // Step 2: commit_only (flags bit4 = 16u, K=0) -> commits pend_next from log_cur^1!
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 11> ts = {
                t2(d_qkv.addr(), DType::BF16, 8192, R), t2(d_z.addr(), DType::BF16, 4096, R),
                t2(d_g.addr(), DType::F32, 32, R), t2(d_bt.addr(), DType::F32, 32, R),
                t1(d_nw.addr(), DType::F32, 128),
                t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
                t4(d_spool.addr(), DType::F32, 128, 128, 32, kMaxSlots),
                t2(d_out.addr(), DType::BF16, 4096, R),
                t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                t5(d_lpool.addr(), DType::F32, 128, 65, kMaxK, 2, kMaxSlots),
                t2(d_m2.addr(), DType::I32, 4, B),
            };
            std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), 0u, 16u};
            pl.add_tpc(isa_dec, ts, srfs, uint32_t(B * 32), 24u);
            pl.prepare();
            pl.run();
        }

        auto got_out = d2h<uint16_t>(rt, d_out.addr(), h_z.size());
        auto got_sp  = d2h<float>(rt, d_spool.addr(), kSPool);
        auto mo = cmp_bf16_f64(got_out.data(), ref_out.data(), ref_out.size());
        auto ms = cmp_f32_f64(got_sp.data(), ref_sp.data(), ref_sp.size());
        bool ok = (ms.nan_inf == 0 && ms.rel_l2 < 3e-6 && mo.nan_inf == 0 && mo.rel_l2 < 2e-3 && mo.cos_sim > 0.99999);
        if (!ok) ++fails;
        printf("  [%s] T3b GDN-DEC   B=32 K=4 snap2+cmt: S_rel=%.2e out_rel=%.2e cos=%.6f\n",
               ok ? "PASS" : "FAIL", ms.rel_l2, mo.rel_l2, mo.cos_sim);
    }
    return fails;
}

// =========================================================================
// T4: qwen4_attn_paged_qkv.o (sub=0 & sub=1; B=32 K=4, B=64 K=1, B=1 K=1024, K=0 packed var-len!)
// =========================================================================
int test_attn_paged_qkv(DirectRuntime& rt, synDeviceId dev, uint64_t isa_qkv, uint64_t d_dummy,
                        std::mt19937& rng, const std::vector<float>& cos_tab, const std::vector<float>& sin_tab,
                        uint64_t d_cos, uint64_t d_sin) {
    int fails = 0;
    const int max_rope_pos    = int(cos_tab.size() / 32);
    const int num_phys_pages  = 256;
    const int total_pool_toks = num_phys_pages * kPageSize;
    const int total_pool_blks = num_phys_pages * kBlksPerPage;

    std::vector<float> qw(256), kw(256), iqw(128), ikw(128);
    fill_f32(qw, rng, 0.5f, 1.5f); fill_f32(kw, rng, 0.5f, 1.5f);
    fill_f32(iqw, rng, 0.5f, 1.5f); fill_f32(ikw, rng, 0.5f, 1.5f);
    DeviceMem d_qw(dev, 256 * 4), d_kw(dev, 256 * 4), d_iqw(dev, 128 * 4), d_ikw(dev, 128 * 4);
    h2d(rt, qw, d_qw.addr()); h2d(rt, kw, d_kw.addr());
    h2d(rt, iqw, d_iqw.addr()); h2d(rt, ikw, d_ikw.addr());

    DeviceMem d_kc(dev, size_t(2) * total_pool_toks * 256 * 2);
    DeviceMem d_vc(dev, size_t(2) * total_pool_toks * 256 * 2);
    DeviceMem d_kb(dev, size_t(total_pool_blks) * 128 * 2);

    struct QkvCase {
        const char* name;
        int B, K_srf, q_grp_major, pingpong_tail;
        std::vector<int> row_lens, pos_starts;
    };
    std::vector<QkvCase> cases;
    {
        QkvCase c{"B=32 K=4 (R=128) uniform", 32, 4, 1, 1, {}, {}};
        for (int b = 0; b < 32; ++b) {
            c.row_lens.push_back(4);
            int p = (b == 0) ? 254 : (b == 1) ? 250110 : (b * 7919 + 253) % 255000;
            c.pos_starts.push_back(p);
        }
        cases.push_back(c);
    }
    {
        QkvCase c{"B=64 K=1 (R=64) uniform", 64, 1, 0, 0, {}, {}};
        for (int b = 0; b < 64; ++b) {
            c.row_lens.push_back(1);
            c.pos_starts.push_back((b * 3989 + 3) % 260000);
        }
        cases.push_back(c);
    }
    cases.push_back({"B=1 K=1024 single-slot pf", 1, 1024, 1, 1, {1024}, {130045}});
    cases.push_back({"B=8 K=0 packed var-len R=1294", 8, 0, 1, 1,
                     {17, 260, 3, 513, 128, 64, 9, 300},
                     {0, 250, 2046, 102395, 511, 200000, 127, 65533}});

    for (const auto& tc : cases) {
        const int B = tc.B;
        int R_tot = 0;
        for (int rl : tc.row_lens) R_tot += rl;
        auto slots = shuffled_slots(B, rng);

        std::vector<int32_t> phys_perm(num_phys_pages);
        std::iota(phys_perm.begin(), phys_perm.end(), 0);
        std::shuffle(phys_perm.begin(), phys_perm.end(), rng);
        int next_pp = 0;

        std::vector<int32_t> page_table(size_t(kMaxSlots) * kMaxPagesPerSeq, 0);
        std::vector<int32_t> slot_meta(size_t(B) * 8, 0);
        int ro = 0;
        for (int b = 0; b < B; ++b) {
            int sl = slots[b], ps = tc.pos_starts[b], rl = tc.row_lens[b];
            slot_meta[b * 8 + 0] = sl;
            slot_meta[b * 8 + 1] = ps;
            slot_meta[b * 8 + 2] = ro;
            slot_meta[b * 8 + 3] = rl;
            slot_meta[b * 8 + 4] = b & 1;
            for (int lp = (ps >> 8); lp <= ((ps + rl - 1) >> 8); ++lp)
                page_table[size_t(sl) * kMaxPagesPerSeq + lp] = phys_perm[next_pp++];
            ro += rl;
        }

        std::vector<uint16_t> q_gate(size_t(R_tot) * 8192), kv(size_t(R_tot) * 1024);
        std::vector<uint16_t> idx_qk(size_t(R_tot) * 640);
        std::vector<uint16_t> k_tail_in(size_t(kMaxSlots) * 2 * 3 * 128);
        fill_bf16(q_gate, rng, -1.2f, 1.2f); fill_bf16(kv, rng, -1.2f, 1.2f);
        fill_bf16(idx_qk, rng, -1.2f, 1.2f); fill_bf16(k_tail_in, rng, -1.2f, 1.2f);

        std::vector<uint16_t> z_kv(size_t(2) * total_pool_toks * 256, 0), z_kb(size_t(total_pool_blks) * 128, 0);
        h2d(rt, z_kv, d_kc.addr()); h2d(rt, z_kv, d_vc.addr()); h2d(rt, z_kb, d_kb.addr());

        DeviceMem d_qg(dev, q_gate.size() * 2), d_kv(dev, kv.size() * 2), d_iqk(dev, idx_qk.size() * 2);
        DeviceMem d_kti(dev, k_tail_in.size() * 2), d_kto(dev, k_tail_in.size() * 2);
        DeviceMem d_meta(dev, slot_meta.size() * 4), d_pt(dev, page_table.size() * 4);
        DeviceMem d_qo(dev, size_t(R_tot) * 16 * 256 * 2), d_go(dev, size_t(R_tot) * 4096 * 2);
        DeviceMem d_qio(dev, size_t(R_tot) * 4 * 128 * 2);
        h2d(rt, q_gate, d_qg.addr()); h2d(rt, kv, d_kv.addr()); h2d(rt, idx_qk, d_iqk.addr());
        h2d(rt, k_tail_in, d_kti.addr()); h2d(rt, k_tail_in, d_kto.addr());
        h2d(rt, slot_meta, d_meta.addr()); h2d(rt, page_table, d_pt.addr());

        // sub=0
        {
            DirectPlan pl(rt);
            DirectTpcTensor qo_t = tc.q_grp_major
                ? t4(d_qo.addr(), DType::BF16, 256, 8, R_tot, 2)
                : t3(d_qo.addr(), DType::BF16, 256, 16, R_tot);
            std::array<DirectTpcTensor, 12> ts = {
                t2(d_qg.addr(), DType::BF16, 8192, R_tot), t2(d_kv.addr(), DType::BF16, 1024, R_tot),
                t1(d_qw.addr(), DType::F32, 256), t1(d_kw.addr(), DType::F32, 256),
                t2(d_cos, DType::F32, 32, max_rope_pos), t2(d_sin, DType::F32, 32, max_rope_pos),
                t2(d_meta.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                qo_t, t2(d_go.addr(), DType::BF16, 4096, R_tot),
                t3(d_kc.addr(), DType::BF16, 256, total_pool_toks, 2),
                t3(d_vc.addr(), DType::BF16, 256, total_pool_toks, 2),
            };
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(tc.K_srf), tc.q_grp_major ? 4u : 0u};
            pl.add_tpc(isa_qkv, ts, srfs, uint32_t(R_tot), 24u);
            pl.prepare();
            pl.run();
        }
        // sub=1
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 12> ts = {
                t2(d_iqk.addr(), DType::BF16, 640, R_tot), t1(d_iqw.addr(), DType::F32, 128),
                t1(d_ikw.addr(), DType::F32, 128), t4(d_kti.addr(), DType::BF16, 128, 3, 2, kMaxSlots),
                t2(d_cos, DType::F32, 32, max_rope_pos), t2(d_sin, DType::F32, 32, max_rope_pos),
                t2(d_meta.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                t3(d_qio.addr(), DType::BF16, 128, 4, R_tot),
                t2(d_kb.addr(), DType::BF16, 128, total_pool_blks),
                t4(d_kto.addr(), DType::BF16, 128, 3, 2, kMaxSlots),
                t1(d_dummy, DType::BF16, 128),
            };
            std::array<uint32_t, 4> srfs = {f32_bits(kEps), uint32_t(B), uint32_t(tc.K_srf),
                                            1u | (tc.pingpong_tail ? 8u : 0u)};
            pl.add_tpc(isa_qkv, ts, srfs, uint32_t(R_tot), 24u);
            pl.prepare();
            pl.run();
        }

        auto qo_got  = d2h<uint16_t>(rt, d_qo.addr(), size_t(R_tot) * 16 * 256);
        auto go_got  = d2h<uint16_t>(rt, d_go.addr(), size_t(R_tot) * 4096);
        auto kc_got  = d2h<uint16_t>(rt, d_kc.addr(), z_kv.size());
        auto vc_got  = d2h<uint16_t>(rt, d_vc.addr(), z_kv.size());
        auto qio_got = d2h<uint16_t>(rt, d_qio.addr(), size_t(R_tot) * 4 * 128);
        auto kb_got  = d2h<uint16_t>(rt, d_kb.addr(), z_kb.size());
        auto kto_got = d2h<uint16_t>(rt, d_kto.addr(), k_tail_in.size());

        size_t g_bad = 0, v_bad = 0, kt_bad = 0;
        double q_max = 0, k_max = 0, qi_max = 0, kb_max = 0;
        for (int b = 0; b < B; ++b) {
            int sl = slots[b], ps = tc.pos_starts[b], rl = tc.row_lens[b];
            int roff = slot_meta[b * 8 + 2], tcur = slot_meta[b * 8 + 4];
            for (int k = 0; k < rl; ++k) {
                int r = roff + k, pos = ps + k;
                int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (pos >> 8)];
                int phys_tok = (pp << 8) | (pos & 255);
                const float* c32 = &cos_tab[size_t(pos) * 32];
                const float* s32 = &sin_tab[size_t(pos) * 32];

                for (int h = 0; h < 16; ++h) {
                    uint16_t qref[256];
                    ref_norm_rope_d256(&q_gate[size_t(r) * 8192 + h * 512], qw.data(), c32, s32, kEps, qref);
                    const uint16_t* qp = tc.q_grp_major
                        ? &qo_got[((size_t(h >> 3) * R_tot + r) * 8 + (h & 7)) * 256]
                        : &qo_got[(size_t(r) * 16 + h) * 256];
                    for (int i = 0; i < 256; ++i)
                        q_max = std::max(q_max, std::abs(double(bf16_to_f32(qp[i])) - bf16_to_f32(qref[i])));
                    g_bad += count_mm(&q_gate[size_t(r) * 8192 + h * 512 + 256], &go_got[size_t(r) * 4096 + h * 256], 256);
                }
                for (int kh = 0; kh < 2; ++kh) {
                    uint16_t kref[256];
                    ref_norm_rope_d256(&kv[size_t(r) * 1024 + kh * 256], kw.data(), c32, s32, kEps, kref);
                    const uint16_t* kp = &kc_got[(size_t(kh) * total_pool_toks + phys_tok) * 256];
                    for (int i = 0; i < 256; ++i)
                        k_max = std::max(k_max, std::abs(double(bf16_to_f32(kp[i])) - bf16_to_f32(kref[i])));
                    v_bad += count_mm(&vc_got[(size_t(kh) * total_pool_toks + phys_tok) * 256],
                                      &kv[size_t(r) * 1024 + 512 + kh * 256], 256);
                }
                for (int h = 0; h < 4; ++h) {
                    double qx[128];
                    for (int i = 0; i < 128; ++i) qx[i] = bf16_to_f32(idx_qk[size_t(r) * 640 + h * 128 + i]);
                    uint16_t qiref[128];
                    ref_norm_rope_d128(qx, iqw.data(), c32, s32, kEps, qiref);
                    const uint16_t* qip = &qio_got[(size_t(r) * 4 + h) * 128];
                    for (int i = 0; i < 128; ++i)
                        qi_max = std::max(qi_max, std::abs(double(bf16_to_f32(qip[i])) - bf16_to_f32(qiref[i])));
                }
                if ((pos & 3) == 3) {
                    int g_id = pos >> 2, base_p = g_id << 2;
                    double mean[128] = {0};
                    for (int m = 0; m < 4; ++m) {
                        int gp = base_p + m;
                        const uint16_t* src = (gp < ps)
                            ? &k_tail_in[((size_t(sl) * 2 + tcur) * 3 + m) * 128]
                            : &idx_qk[size_t(roff + (gp - ps)) * 640 + 512];
                        for (int i = 0; i < 128; ++i) mean[i] += bf16_to_f32(src[i]);
                    }
                    for (int i = 0; i < 128; ++i) mean[i] = bf16_round_f32(float(mean[i] * 0.25));
                    uint16_t kbref[128];
                    ref_norm_rope_d128(mean, ikw.data(), &cos_tab[size_t(base_p) * 32],
                                       &sin_tab[size_t(base_p) * 32], kEps, kbref);
                    int pp_b = page_table[size_t(sl) * kMaxPagesPerSeq + (g_id >> 6)];
                    int phys_blk = (pp_b << 6) | (g_id & 63);
                    const uint16_t* kbp = &kb_got[size_t(phys_blk) * 128];
                    for (int i = 0; i < 128; ++i)
                        kb_max = std::max(kb_max, std::abs(double(bf16_to_f32(kbp[i])) - bf16_to_f32(kbref[i])));
                }
            }
            int end_pos = ps + rl, rem = end_pos & 3, tail_base = end_pos - rem;
            int tail_dst = tc.pingpong_tail ? (tcur ^ 1) : tcur;
            for (int m = 0; m < rem; ++m) {
                int gp = tail_base + m;
                const uint16_t* exp_p = (gp < ps)
                    ? &k_tail_in[((size_t(sl) * 2 + tcur) * 3 + m) * 128]
                    : &idx_qk[size_t(roff + (gp - ps)) * 640 + 512];
                kt_bad += count_mm(exp_p, &kto_got[((size_t(sl) * 2 + tail_dst) * 3 + m) * 128], 128);
            }
        }
        bool ok = (g_bad == 0 && v_bad == 0 && kt_bad == 0 &&
                   q_max < 0.05 && k_max < 0.05 && qi_max < 0.05 && kb_max < 0.05);
        if (!ok) ++fails;
        printf("  [%s] T4 PAGED-QKV %-29s : q=%.2e k=%.2e qi=%.2e kb=%.2e copy_bad=%zu/%zu/%zu\n",
               ok ? "PASS" : "FAIL", tc.name, q_max, k_max, qi_max, kb_max, g_bad, v_bad, kt_bad);
    }
    return fails;
}

// =========================================================================
// T5: qwen4_attn_paged_split.o + qwen4_attn_batch_merge.o
//     (B=16 K=4 w/ Slot 17@200K, B=32 K=4, B=64 K=1, K=0 packed; shuffled 256K pages!)
// =========================================================================
int test_attn_paged_split_merge(DirectRuntime& rt, synDeviceId dev,
                                uint64_t isa_split, uint64_t isa_merge, uint64_t d_dummy,
                                std::mt19937& rng) {
    int fails = 0;
    const int num_phys_pages  = 1024;
    const int total_pool_toks = num_phys_pages * kPageSize; // 262,144 tokens (256 MiB K + 256 MiB V)

    std::vector<uint16_t> k_pool(size_t(2) * total_pool_toks * 256);
    std::vector<uint16_t> v_pool(size_t(2) * total_pool_toks * 256);
    {
        uint32_t s = 0x13579bdfu;
        for (size_t i = 0; i < k_pool.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            k_pool[i] = f32_to_bf16((float(int32_t(s >> 8)) / float(1 << 23)) * 0.45f);
            s = s * 1664525u + 1013904223u;
            v_pool[i] = f32_to_bf16((float(int32_t(s >> 8)) / float(1 << 23)) * 0.45f);
        }
    }
    DeviceMem d_kpool(dev, k_pool.size() * 2), d_vpool(dev, v_pool.size() * 2);
    h2d(rt, k_pool, d_kpool.addr()); h2d(rt, v_pool, d_vpool.addr());

    std::vector<int32_t> page_table(size_t(kMaxSlots) * kMaxPagesPerSeq);
    for (int sl = 0; sl < kMaxSlots; ++sl) {
        std::vector<int32_t> perm(num_phys_pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.end(), page_table.begin() + size_t(sl) * kMaxPagesPerSeq);
    }
    DeviceMem d_pt(dev, page_table.size() * 4);
    h2d(rt, page_table, d_pt.addr());

    struct SplitCase {
        const char* name;
        int B, K_srf, n_splits;
        std::vector<int> row_lens, pos_starts, forced_slots;
    };
    std::vector<SplitCase> cases;
    {
        SplitCase c{"B=16 K=4 (R=64) Slot17@200K", 16, 4, 3, {}, {}, {}};
        int ps_arr[16] = {64, 250, 511, 1020, 1900, 2045, 2049, 2055,
                          4096, 8192, 16384, 32768, 65536, 131072, 200000, 250000};
        auto sls = shuffled_slots(16, rng);
        auto it = std::find(sls.begin(), sls.end(), 17);
        if (it != sls.end()) std::swap(*it, sls[14]); else sls[14] = 17;
        for (int b = 0; b < 16; ++b) {
            c.row_lens.push_back(4); c.pos_starts.push_back(ps_arr[b]); c.forced_slots.push_back(sls[b]);
        }
        cases.push_back(c);
    }
    {
        SplitCase c{"B=32 K=4 (R=128) mix+256K", 32, 4, 2, {}, {}, {}};
        auto sls = shuffled_slots(32, rng);
        for (int b = 0; b < 32; ++b) {
            c.row_lens.push_back(4);
            int p = (b % 4 == 0) ? (250 + b * 53) : (b % 4 == 1) ? (2049 + (b & 1)) :
                    (b % 4 == 2) ? (4096 + b * 1021) : (100000 + b * 4800);
            c.pos_starts.push_back(std::min(p, 260000));
            c.forced_slots.push_back(sls[b]);
        }
        cases.push_back(c);
    }
    {
        SplitCase c{"B=64 K=1 (R=64) all-64 mix", 64, 1, 2, {}, {}, {}};
        auto sls = shuffled_slots(64, rng);
        for (int b = 0; b < 64; ++b) {
            c.row_lens.push_back(1);
            int p = (b < 24) ? (37 + b * 83) : (b < 48) ? (2052 + (b - 24) * 2047) : (120000 + (b - 48) * 8500);
            c.pos_starts.push_back(std::min(p, 261000));
            c.forced_slots.push_back(sls[b]);
        }
        cases.push_back(c);
    }
    {
        SplitCase c{"B=8 K=0 packed var-len R=16", 8, 0, 2,
                    {1, 4, 2, 1, 3, 2, 1, 2},
                    {254, 2049, 511, 200000, 127, 65536, 1024, 255000}, {}};
        auto sls = shuffled_slots(8, rng);
        for (int b = 0; b < 8; ++b) c.forced_slots.push_back(sls[b]);
        cases.push_back(c);
    }

    const float scale = 1.0f / std::sqrt(256.0f);
    for (const auto& tc : cases) {
        const int B = tc.B, sp_cnt = tc.n_splits;
        int R = 0; for (int rl : tc.row_lens) R += rl;

        std::vector<int32_t> slot_meta(size_t(B) * 8, 0), meta_qsa(size_t(R) * 4, 0), blk_ids(size_t(R) * 512, 0);
        int ro = 0;
        for (int b = 0; b < B; ++b) {
            slot_meta[b * 8 + 0] = tc.forced_slots[b];
            slot_meta[b * 8 + 1] = tc.pos_starts[b];
            slot_meta[b * 8 + 2] = ro;
            slot_meta[b * 8 + 3] = tc.row_lens[b];
            for (int k = 0; k < tc.row_lens[b]; ++k) {
                int r = ro + k, pos = tc.pos_starts[b] + k;
                if (pos >= 2051) {
                    int tail_len = 512 + (pos & 3), tail_start = pos + 1 - tail_len;
                    int max_blk = tail_start >> 2, n_blks = std::min(512, max_blk);
                    meta_qsa[r * 4 + 0] = n_blks;
                    meta_qsa[r * 4 + 1] = tail_start;
                    meta_qsa[r * 4 + 2] = tail_len;
                    meta_qsa[r * 4 + 3] = n_blks * 4 + tail_len;
                    for (int bi = 0; bi < n_blks; ++bi)
                        blk_ids[size_t(r) * 512 + bi] = int32_t((int64_t(bi) * max_blk) / n_blks);
                }
            }
            ro += tc.row_lens[b];
        }

        std::vector<uint16_t> q_in(size_t(R) * 16 * 256), gate_in(size_t(R) * 4096);
        fill_bf16(q_in, rng, -0.8f, 0.8f); fill_bf16(gate_in, rng, -2.0f, 2.0f);

        DeviceMem d_q(dev, q_in.size() * 2), d_gate(dev, gate_in.size() * 2);
        DeviceMem d_mq(dev, meta_qsa.size() * 4), d_bi(dev, blk_ids.size() * 4), d_sm(dev, slot_meta.size() * 4);
        DeviceMem d_po(dev, size_t(2 * R) * sp_cnt * 8 * 256 * 4);
        DeviceMem d_pm(dev, size_t(2 * R) * sp_cnt * 8 * 4), d_pl(dev, size_t(2 * R) * sp_cnt * 8 * 4);
        DeviceMem d_out(dev, size_t(R) * 4096 * 2);
        h2d(rt, q_in, d_q.addr()); h2d(rt, gate_in, d_gate.addr());
        h2d(rt, meta_qsa, d_mq.addr()); h2d(rt, blk_ids, d_bi.addr()); h2d(rt, slot_meta, d_sm.addr());

        {
            DirectPlan pl(rt);
            uint32_t grid_sp = uint32_t(2 * R * sp_cnt), grid_mg = uint32_t(2 * R);
            uint32_t sp_sigs = std::min(grid_sp, 24u);
            std::array<DirectTpcTensor, 11> ts_sp = {
                t3(d_q.addr(),     DType::BF16, 256, 16, R),
                t3(d_kpool.addr(), DType::BF16, 256, total_pool_toks, 2),
                t3(d_vpool.addr(), DType::BF16, 256, total_pool_toks, 2),
                t2(d_mq.addr(),    DType::I32,  4, R),
                t2(d_bi.addr(),    DType::I32,  512, R),
                t2(d_sm.addr(),    DType::I32,  8, B),
                t2(d_pt.addr(),    DType::I32,  kMaxPagesPerSeq, kMaxSlots),
                t1(d_dummy,        DType::F32,  64),
                t4(d_po.addr(),    DType::F32,  256, 8, sp_cnt, 2 * R),
                t3(d_pm.addr(),    DType::F32,  8, sp_cnt, 2 * R),
                t3(d_pl.addr(),    DType::F32,  8, sp_cnt, 2 * R),
            };
            std::array<uint32_t, 4> srfs_sp = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(tc.K_srf), 1u};
            pl.add_tpc(isa_split, ts_sp, srfs_sp, grid_sp, 24u, -1, 0u, 0);

            std::array<DirectTpcTensor, 10> ts_mg = {
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_gate.addr(), DType::BF16, 4096, R),
                t2(d_out.addr(),  DType::BF16, 4096, R),
                t4(d_po.addr(),   DType::F32,  256, 8, sp_cnt, 2 * R),
                t3(d_pm.addr(),   DType::F32,  8, sp_cnt, 2 * R),
                t3(d_pl.addr(),   DType::F32,  8, sp_cnt, 2 * R),
            };
            std::array<uint32_t, 4> srfs_mg = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(tc.K_srf), 2u};
            pl.add_tpc(isa_merge, ts_mg, srfs_mg, grid_mg, 24u, 0, sp_sigs, -1);
            pl.prepare();
            pl.run();
        }
        auto out_got = d2h<uint16_t>(rt, d_out.addr(), size_t(R) * 4096);

        std::vector<double> out_ref(size_t(R) * 4096, 0.0);
        ro = 0;
        for (int b = 0; b < B; ++b) {
            int sl = tc.forced_slots[b];
            for (int k = 0; k < tc.row_lens[b]; ++k) {
                int r = ro + k, pos = tc.pos_starts[b] + k;
                std::vector<int> phys_toks;
                if (pos < 2051) {
                    phys_toks.reserve(pos + 1);
                    for (int t = 0; t <= pos; ++t) {
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (t >> 8)];
                        phys_toks.push_back((pp << 8) | (t & 255));
                    }
                } else {
                    int n_blks = meta_qsa[r * 4 + 0], tail_start = meta_qsa[r * 4 + 1], tail_len = meta_qsa[r * 4 + 2];
                    phys_toks.reserve(n_blks * 4 + tail_len);
                    for (int bi = 0; bi < n_blks; ++bi) {
                        int blk = blk_ids[size_t(r) * 512 + bi];
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (blk >> 6)];
                        int p0 = (pp << 8) | ((blk & 63) << 2);
                        for (int j = 0; j < 4; ++j) phys_toks.push_back(p0 + j);
                    }
                    for (int j = 0; j < tail_len; ++j) {
                        int lt = tail_start + j;
                        int pp = page_table[size_t(sl) * kMaxPagesPerSeq + (lt >> 8)];
                        phys_toks.push_back((pp << 8) | (lt & 255));
                    }
                }
                const int N = int(phys_toks.size());
                std::vector<double> scores(N);
                for (int h = 0; h < 16; ++h) {
                    int kvg = h >> 3;
                    const uint16_t* qp = &q_in[(size_t(r) * 16 + h) * 256];
                    double qf[256], mx = -1e30;
                    for (int d = 0; d < 256; ++d) qf[d] = bf16_to_f32(qp[d]);
                    for (int j = 0; j < N; ++j) {
                        const uint16_t* kp = &k_pool[(size_t(kvg) * total_pool_toks + phys_toks[j]) * 256];
                        double dot = 0.0;
                        for (int d = 0; d < 256; ++d) dot += qf[d] * bf16_to_f32(kp[d]);
                        scores[j] = dot * double(scale);
                        if (scores[j] > mx) mx = scores[j];
                    }
                    double sumw = 0.0;
                    for (int j = 0; j < N; ++j) { scores[j] = std::exp(scores[j] - mx); sumw += scores[j]; }
                    double inv = 1.0 / sumw, oacc[256] = {0};
                    for (int j = 0; j < N; ++j) {
                        double w = scores[j] * inv;
                        const uint16_t* vp = &v_pool[(size_t(kvg) * total_pool_toks + phys_toks[j]) * 256];
                        for (int d = 0; d < 256; ++d) oacc[d] += w * bf16_to_f32(vp[d]);
                    }
                    const uint16_t* gp = &gate_in[size_t(r) * 4096 + h * 256];
                    for (int d = 0; d < 256; ++d)
                        out_ref[size_t(r) * 4096 + h * 256 + d] = oacc[d] * sig64(bf16_to_f32(gp[d]));
                }
            }
            ro += tc.row_lens[b];
        }
        auto m = cmp_bf16_f64(out_got.data(), out_ref.data(), out_ref.size());
        bool ok = (m.nan_inf == 0 && m.rel_l2 < 3e-3 && m.cos_sim >= 0.99999);
        if (!ok) ++fails;
        printf("  [%s] T5 PAGED-SPLIT %-27s : rel=%.2e cos=%.6f max=%.2e\n",
               ok ? "PASS" : "FAIL", tc.name, m.rel_l2, m.cos_sim, m.max_abs);
    }
    return fails;
}

// =========================================================================
// T6: qwen4_kblk_paged_gather.o (32K, 256K, partial boundary + zero-fill padding -> 0 bit mismatches!)
// =========================================================================
int test_kblk_paged_gather(DirectRuntime& rt, synDeviceId dev, uint64_t isa_kblk, std::mt19937& rng) {
    int fails = 0;
    const int num_phys_pages = 1024, total_pool_blks = num_phys_pages * kBlksPerPage;
    std::vector<uint16_t> pool(size_t(total_pool_blks) * 128);
    {
        uint32_t s = 0x2468ace1u;
        for (size_t i = 0; i < pool.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            pool[i] = uint16_t((s >> 16) | 1u);
        }
    }
    const int slot_id = 37;
    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(num_phys_pages);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::copy(perm.begin(), perm.end(), pt.begin() + size_t(slot_id) * kMaxPagesPerSeq);

    DeviceMem d_pool(dev, pool.size() * 2), d_pt(dev, pt.size() * 4);
    h2d(rt, pool, d_pool.addr()); h2d(rt, pt, d_pt.addr());

    struct KblkCase { const char* name; int num_blks; int Nb_pad; };
    KblkCase cases[] = {
        {"32K (8192 blks)",          8192,  8192},
        {"256K (65536 blks)",       65536, 65536},
        {"Partial 8157 -> pad 8704", 8157,  8704},
        {"Tiny 17 -> pad 512",         17,   512},
    };
    for (auto tc : cases) {
        std::vector<uint16_t> init(size_t(tc.Nb_pad) * 128, 0x3f80u);
        DeviceMem d_out(dev, init.size() * 2);
        h2d(rt, init, d_out.addr());

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 3> ts = {
            t2(d_pool.addr(), DType::BF16, 128, total_pool_blks),
            t2(d_pt.addr(),   DType::I32,  kMaxPagesPerSeq, kMaxSlots),
            t2(d_out.addr(),  DType::BF16, 128, tc.Nb_pad),
        };
        std::array<uint32_t, 3> srfs = {uint32_t(slot_id), uint32_t(tc.num_blks), uint32_t(tc.Nb_pad)};
        pl.add_tpc(isa_kblk, ts, srfs, uint32_t((tc.Nb_pad + 63) >> 6), 24u);
        pl.prepare();
        pl.run();

        auto got = d2h<uint16_t>(rt, d_out.addr(), init.size());
        size_t copy_bad = 0, pad_bad = 0;
        for (int b = 0; b < tc.Nb_pad; ++b) {
            if (b < tc.num_blks) {
                int pp = pt[size_t(slot_id) * kMaxPagesPerSeq + (b >> 6)];
                int pb = (pp << 6) | (b & 63);
                copy_bad += count_mm(&got[size_t(b) * 128], &pool[size_t(pb) * 128], 128);
            } else {
                for (int i = 0; i < 128; ++i) if (got[size_t(b) * 128 + i] != 0) ++pad_bad;
            }
        }
        bool ok = (copy_bad == 0 && pad_bad == 0);
        if (!ok) ++fails;
        printf("  [%s] T6 KBLK-GATHER %-24s : copy_bad=%zu pad_bad=%zu\n",
               ok ? "PASS" : "FAIL", tc.name, copy_bad, pad_bad);
    }
    return fails;
}

// =========================================================================
// T7: qwen4_qsa_pf_gather_paged_v2.o vs non-paged build_qsapf_256k/qwen4_qsa_pf_gather_v2.o
//     BIT-EXACT (0 mismatches across ALL 6 outputs) at 256K shuffled pages for q_mode = 1, 2, 5!
// =========================================================================
int test_qsa_pf_gather_paged(DirectRuntime& rt, synDeviceId dev,
                             uint64_t isa_base, uint64_t isa_paged, std::mt19937& rng) {
    int fails = 0;
    const int num_pages = 1024, total_blks = num_pages * kBlksPerPage; // 65,536 blks = 256K tokens
    const int slot_id = 53, Rq = 512, tile_shift = 6, bpt = 64, n_tiles = 32, U_pad = n_tiles * bpt;

    std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(num_pages);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::copy(perm.begin(), perm.end(), pt.begin() + size_t(slot_id) * kMaxPagesPerSeq);

    const size_t kv_elems = size_t(2) * total_blks * 1024; // 256 MiB each
    std::vector<uint16_t> k_lin(kv_elems), v_lin(kv_elems), k_pg(kv_elems), v_pg(kv_elems);
    {
        uint32_t s = 0x55aa33ccu;
        for (int kvg = 0; kvg < 2; ++kvg) {
            for (int lp = 0; lp < num_pages; ++lp) {
                int pp = perm[lp];
                size_t l_off = (size_t(kvg) * total_blks + size_t(lp) * kBlksPerPage) * 1024;
                size_t p_off = (size_t(kvg) * total_blks + size_t(pp) * kBlksPerPage) * 1024;
                for (size_t i = 0; i < size_t(kBlksPerPage) * 1024; ++i) {
                    s = s * 1664525u + 1013904223u; uint16_t kv_v = uint16_t((s >> 16) | 1u);
                    s = s * 1664525u + 1013904223u; uint16_t vv_v = uint16_t((s >> 16) | 1u);
                    k_lin[l_off + i] = kv_v; k_pg[p_off + i] = kv_v;
                    v_lin[l_off + i] = vv_v; v_pg[p_off + i] = vv_v;
                }
            }
        }
    }

    const int max_q_pos = 262141; // partial causal tail block 65535 + -1 padding blocks!
    std::vector<int32_t> u_blk_ids(U_pad, -1);
    for (int u = 0; u < U_pad - 37; ++u) u_blk_ids[u] = (u == U_pad - 38) ? 65535 : ((u * 31) % 65535);

    std::vector<int32_t> q_pos_in(Rq);
    std::vector<uint32_t> q_mask_in(size_t(Rq) * 64);
    for (int q = 0; q < Rq; ++q) {
        q_pos_in[q] = (q << 20) | ((max_q_pos - Rq + 1 + q) & 0xFFFFF);
        for (int w = 0; w < 64; ++w) q_mask_in[size_t(q) * 64 + w] = uint32_t(q * 64 + w + 1);
    }
    std::vector<uint16_t> q_in_m1(size_t(Rq) * 16 * 256), q_in_m2(size_t(2) * Rq * 8 * 256);
    fill_bf16(q_in_m1, rng, -1.0f, 1.0f); fill_bf16(q_in_m2, rng, -1.0f, 1.0f);

    DeviceMem d_klin(dev, kv_elems * 2), d_vlin(dev, kv_elems * 2);
    DeviceMem d_kpg(dev, kv_elems * 2),  d_vpg(dev, kv_elems * 2);
    DeviceMem d_pt(dev, pt.size() * 4),  d_ub(dev, u_blk_ids.size() * 4);
    DeviceMem d_qp(dev, q_pos_in.size() * 4), d_qm(dev, q_mask_in.size() * 4);
    DeviceMem d_qm1(dev, q_in_m1.size() * 2), d_qm2(dev, q_in_m2.size() * 2);
    h2d(rt, k_lin, d_klin.addr()); h2d(rt, v_lin, d_vlin.addr());
    h2d(rt, k_pg,  d_kpg.addr());  h2d(rt, v_pg,  d_vpg.addr());
    h2d(rt, pt, d_pt.addr()); h2d(rt, u_blk_ids, d_ub.addr());
    h2d(rt, q_pos_in, d_qp.addr()); h2d(rt, q_mask_in, d_qm.addr());
    h2d(rt, q_in_m1, d_qm1.addr()); h2d(rt, q_in_m2, d_qm2.addr());

    const size_t sk_elems = size_t(n_tiles) * 2 * bpt * 1024;
    const size_t sq_elems = size_t(2) * Rq * 8 * 256;
    DeviceMem d_sk0(dev, sk_elems * 2), d_sv0(dev, sk_elems * 2), d_sb0(dev, U_pad * 4);
    DeviceMem d_sq0(dev, sq_elems * 2), d_sp0(dev, Rq * 4), d_sm0(dev, q_mask_in.size() * 4);
    DeviceMem d_sk1(dev, sk_elems * 2), d_sv1(dev, sk_elems * 2), d_sb1(dev, U_pad * 4);
    DeviceMem d_sq1(dev, sq_elems * 2), d_sp1(dev, Rq * 4), d_sm1(dev, q_mask_in.size() * 4);

    for (int qm : {1, 2, 5}) {
        const uint32_t cfg = uint32_t(qm) | (uint32_t(n_tiles) << 8) | (uint32_t(tile_shift) << 16);
        DirectTpcTensor q_tens = (qm == 1)
            ? t3(d_qm1.addr(), DType::BF16, 256, 16, Rq)
            : t4(d_qm2.addr(), DType::BF16, 256, 8, Rq, 2);

        std::vector<uint16_t> init_sk(sk_elems, 0x3c00u), init_sq(sq_elems, 0x3c00u);
        std::vector<int32_t> init_sb(U_pad, 7), init_sp(Rq, 7);
        std::vector<uint32_t> init_sm(q_mask_in.size(), 7);
        h2d(rt, init_sk, d_sk0.addr()); h2d(rt, init_sk, d_sv0.addr()); h2d(rt, init_sb, d_sb0.addr());
        h2d(rt, init_sq, d_sq0.addr()); h2d(rt, init_sp, d_sp0.addr()); h2d(rt, init_sm, d_sm0.addr());
        h2d(rt, init_sk, d_sk1.addr()); h2d(rt, init_sk, d_sv1.addr()); h2d(rt, init_sb, d_sb1.addr());
        h2d(rt, init_sq, d_sq1.addr()); h2d(rt, init_sp, d_sp1.addr()); h2d(rt, init_sm, d_sm1.addr());

        DirectPlan p_base(rt);
        std::array<DirectTpcTensor, 12> ts0 = {
            t3(d_klin.addr(), DType::BF16, 1024, total_blks, 2),
            t3(d_vlin.addr(), DType::BF16, 1024, total_blks, 2),
            t1(d_ub.addr(),   DType::I32,  U_pad),
            t1(d_qp.addr(),   DType::I32,  Rq),
            t2(d_qm.addr(),   DType::I32,  64, Rq),
            q_tens,
            t4(d_sk0.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t4(d_sv0.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t2(d_sb0.addr(),  DType::I32,  bpt, n_tiles),
            t4(d_sq0.addr(),  DType::BF16, 256, 8, Rq, 2),
            t1(d_sp0.addr(),  DType::I32,  Rq),
            t2(d_sm0.addr(),  DType::I32,  64, Rq),
        };
        std::array<uint32_t, 5> srfs0 = {uint32_t(Rq), 0u, cfg, uint32_t(max_q_pos), f32_bits(1.0f)};
        p_base.add_tpc(isa_base, ts0, srfs0, uint32_t(U_pad), 24u);
        p_base.prepare();
        p_base.run();

        DirectPlan p_pg(rt);
        std::array<DirectTpcTensor, 13> ts1 = {
            t3(d_kpg.addr(),  DType::BF16, 1024, total_blks, 2),
            t3(d_vpg.addr(),  DType::BF16, 1024, total_blks, 2),
            t1(d_ub.addr(),   DType::I32,  U_pad),
            t1(d_qp.addr(),   DType::I32,  Rq),
            t2(d_qm.addr(),   DType::I32,  64, Rq),
            q_tens,
            t2(d_pt.addr(),   DType::I32,  kMaxPagesPerSeq, kMaxSlots),
            t4(d_sk1.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t4(d_sv1.addr(),  DType::BF16, 1024, bpt, 2, n_tiles),
            t2(d_sb1.addr(),  DType::I32,  bpt, n_tiles),
            t4(d_sq1.addr(),  DType::BF16, 256, 8, Rq, 2),
            t1(d_sp1.addr(),  DType::I32,  Rq),
            t2(d_sm1.addr(),  DType::I32,  64, Rq),
        };
        std::array<uint32_t, 6> srfs1 = {uint32_t(Rq), 0u, cfg, uint32_t(max_q_pos), f32_bits(1.0f), uint32_t(slot_id)};
        p_pg.add_tpc(isa_paged, ts1, srfs1, uint32_t(U_pad), 24u);
        p_pg.prepare();
        p_pg.run();

        auto sk0 = d2h<uint16_t>(rt, d_sk0.addr(), sk_elems);
        auto sv0 = d2h<uint16_t>(rt, d_sv0.addr(), sk_elems);
        auto sb0 = d2h<int32_t>(rt,  d_sb0.addr(), U_pad);
        auto sq0 = d2h<uint16_t>(rt, d_sq0.addr(), sq_elems);
        auto sp0 = d2h<int32_t>(rt,  d_sp0.addr(), Rq);
        auto sm0 = d2h<uint32_t>(rt, d_sm0.addr(), q_mask_in.size());
        auto sk1 = d2h<uint16_t>(rt, d_sk1.addr(), sk_elems);
        auto sv1 = d2h<uint16_t>(rt, d_sv1.addr(), sk_elems);
        auto sb1 = d2h<int32_t>(rt,  d_sb1.addr(), U_pad);
        auto sq1 = d2h<uint16_t>(rt, d_sq1.addr(), sq_elems);
        auto sp1 = d2h<int32_t>(rt,  d_sp1.addr(), Rq);
        auto sm1 = d2h<uint32_t>(rt, d_sm1.addr(), q_mask_in.size());

        size_t bk = count_mm(sk0.data(), sk1.data(), sk_elems);
        size_t bv = count_mm(sv0.data(), sv1.data(), sk_elems);
        size_t bb = count_mm(sb0.data(), sb1.data(), U_pad);
        size_t bq = count_mm(sq0.data(), sq1.data(), sq_elems);
        size_t bp = count_mm(sp0.data(), sp1.data(), Rq);
        size_t bm = count_mm(sm0.data(), sm1.data(), q_mask_in.size());
        bool ok = (bk == 0 && bv == 0 && bb == 0 && bq == 0 && bp == 0 && bm == 0);
        if (!ok) ++fails;
        printf("  [%s] T7 PF-GATHER 256K q_mode=%d : mm(K/V/blk/Q/pos/msk)=%zu/%zu/%zu/%zu/%zu/%zu (cos=1.000000 max=0.0000)\n",
               ok ? "PASS" : "FAIL", qm, bk, bv, bb, bq, bp, bm);

        if (qm == 2 || qm == 5) {
            double tb = bench_plan_us(p_base, 5, 30), tp = bench_plan_us(p_pg, 5, 30);
            printf("    [BENCH PF-GATHER 256K U=2048 Rq=512 q_mode=%d] non-paged=%.2f us  paged=%.2f us  delta=%+.2f us\n",
                   qm, tb, tp, tp - tb);
        }
    }
    return fails;
}

// =========================================================================
// PART 2: Card 1 Cold-HBM Performance Benchmarks
// =========================================================================
void bench_all(DirectRuntime& rt, synDeviceId dev,
               uint64_t isa_ple, uint64_t isa_gconv, uint64_t isa_gdec,
               uint64_t isa_qkv, uint64_t isa_split, uint64_t isa_merge,
               uint64_t isa_kblk, uint64_t d_dummy,
               int max_rope_pos, uint64_t d_cos, uint64_t d_sin, std::mt19937& rng) {
    printf("\n==================== PART 2: CARD 1 COLD-HBM BENCHMARKS ====================\n");

    // 2a. kblk_paged_gather COLD-HBM rotating 8x16 MiB = 128 MiB >> 48 MiB L2!
    {
        const int n_rot = 8, num_pages = 1024, total_blks = 65536;
        std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq, 0), perm(num_pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.end(), pt.begin());
        DeviceMem d_pt(dev, pt.size() * 4);
        h2d(rt, pt, d_pt.addr());

        std::vector<DeviceMem> pools, outs;
        pools.reserve(n_rot); outs.reserve(n_rot);
        for (int i = 0; i < n_rot; ++i) {
            pools.emplace_back(dev, size_t(total_blks) * 128 * 2);
            outs.emplace_back(dev, size_t(total_blks) * 128 * 2);
        }
        for (int nb : {8192, 65536}) {
            DirectPlan pl(rt);
            uint32_t g = uint32_t((nb + 63) >> 6);
            uint32_t sigs = std::min(g, 24u);
            for (int i = 0; i < n_rot; ++i) {
                std::array<DirectTpcTensor, 3> ts = {
                    t2(pools[i].addr(), DType::BF16, 128, total_blks),
                    t2(d_pt.addr(),     DType::I32,  kMaxPagesPerSeq, kMaxSlots),
                    t2(outs[i].addr(),  DType::BF16, 128, nb),
                };
                std::array<uint32_t, 3> srfs = {0u, uint32_t(nb), uint32_t(nb)};
                pl.add_tpc(isa_kblk, ts, srfs, g, 24u,
                           (i == 0 ? -1 : i - 1), (i == 0 ? 0u : sigs), (i + 1 < n_rot ? i : -1));
            }
            pl.prepare();
            double us = bench_plan_us(pl, 5, 30) / double(n_rot);
            double bytes = double(nb) * 256.0 * 2.0;
            double gbps = (bytes / 1e9) / (us / 1e6);
            printf("  [BENCH kblk_paged_gather COLD] Nb=%5d (%3dK) : %6.2f us/call  (%.1f GB/s)\n",
                   nb, (nb * 4) / 1024, us, gbps);
        }
    }

    // 2b. PLE (1L) across B = 8, 16, 32, 64 (K = 1)
    {
        constexpr int C = 8192;
        DeviceMem d_zh(dev, 128 * C * 2), d_z(dev, 128 * C * 2), d_xi(dev, 128 * C * 2);
        DeviceMem d_w(dev, C * 4 * 4), d_pool(dev, size_t(kMaxSlots) * 9 * C * 2);
        DeviceMem d_xo(dev, 128 * C * 2);
        std::vector<int32_t> meta(64 * 4, 0);
        for (int b = 0; b < 64; ++b) meta[b * 4 + 0] = b;
        DeviceMem d_meta(dev, meta.size() * 4); h2d(rt, meta, d_meta.addr());
        for (int B : {8, 16, 32, 64}) {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(d_zh.addr(), DType::BF16, C, B), t2(d_z.addr(), DType::BF16, C, B),
                t2(d_xi.addr(), DType::BF16, C, B), t2(d_w.addr(), DType::F32, C, 4),
                t3(d_pool.addr(), DType::BF16, C, 9, kMaxSlots), t2(d_meta.addr(), DType::I32, 4, B),
                t2(d_xo.addr(), DType::BF16, C, B), t3(d_pool.addr(), DType::BF16, C, 9, kMaxSlots),
            };
            std::array<uint32_t, 3> srfs = {uint32_t(B), 1u, 0u};
            pl.add_tpc(isa_ple, ts, srfs, uint32_t(B * 64), 24u);
            pl.prepare();
            printf("  [BENCH PLE  1L  B=%2d K=1] %6.2f us\n", B, bench_plan_us(pl, 5, 30));
        }
    }

    // 2c. GDN 30-layer cold-HBM rotating (conv + dec) across B = 8, 16, 32, 64 (K = 1) & B = 8, 16, 32 (K = 4)
    {
        constexpr int C = 8192, H = 32, D = 128, nL = 30, n_rot = 4; // 4 x 134 MiB = 536 MiB >> 48 MiB L2!
        std::vector<DeviceMem> d_s, d_ch, d_log;
        d_s.reserve(n_rot); d_ch.reserve(n_rot); d_log.reserve(n_rot);
        for (int i = 0; i < n_rot; ++i) {
            d_s.emplace_back(dev, size_t(kMaxSlots) * H * D * D * 4);
            d_ch.emplace_back(dev, size_t(kMaxSlots) * 3 * C * 2);
            d_log.emplace_back(dev, size_t(kMaxSlots) * 2 * kMaxK * 65 * D * 4);
        }
        DeviceMem d_qkv(dev, 128 * C * 2), d_y(dev, 128 * C * 2), d_cw(dev, C * 4 * 4), d_cb(dev, C * 4);
        DeviceMem d_ab(dev, 128 * 64 * 2), d_A(dev, 32 * 4), d_dt(dev, 32 * 4);
        DeviceMem d_g(dev, 128 * 32 * 4), d_bt(dev, 128 * 32 * 4);
        DeviceMem d_z(dev, 128 * 4096 * 2), d_nw(dev, D * 4), d_out(dev, 128 * 4096 * 2);
        DeviceMem d_csn(dev, size_t(kMaxSlots) * kMaxK * 3 * C * 2);
        std::vector<int32_t> meta(64 * 4, 0);
        for (int b = 0; b < 64; ++b) meta[b * 4 + 0] = b;
        DeviceMem d_meta(dev, meta.size() * 4); h2d(rt, meta, d_meta.addr());

        struct GB { int B, K; };
        GB gbs[] = {{8, 1}, {16, 1}, {32, 1}, {64, 1}, {8, 4}, {16, 4}, {32, 4}};
        for (auto gb : gbs) {
            int B = gb.B, K = gb.K, R = B * K;
            uint32_t cf = (K > 1 ? 2u : 0u) | 16u | 32u | 64u;
            uint32_t df = (K > 1 ? 4u : 0u);
            DirectPlan pc(rt), pd(rt);
            uint32_t gc = uint32_t(B * 64), gd = uint32_t(B * 32);
            uint32_t sc = std::min(gc, 24u), sd = std::min(gd, 24u);
            for (int l = 0; l < nL; ++l) {
                int ri = l % n_rot;
                std::array<DirectTpcTensor, 12> tsc = {
                    t2(d_qkv.addr(), DType::BF16, C, R), t2(d_cw.addr(), DType::F32, C, 4),
                    t3(d_ch[ri].addr(), DType::BF16, C, 3, kMaxSlots), t1(d_cb.addr(), DType::F32, C),
                    t2(d_meta.addr(), DType::I32, 4, B), t2(d_ab.addr(), DType::BF16, 64, R),
                    t1(d_A.addr(), DType::F32, 32), t1(d_dt.addr(), DType::F32, 32),
                    t2(d_y.addr(), DType::BF16, C, R),
                    K > 1 ? t4(d_csn.addr(), DType::BF16, C, 3, kMaxK, kMaxSlots)
                          : t3(d_ch[ri].addr(), DType::BF16, C, 3, kMaxSlots),
                    t2(d_g.addr(), DType::F32, 32, R), t2(d_bt.addr(), DType::F32, 32, R),
                };
                std::array<uint32_t, 3> srfsc = {uint32_t(B), uint32_t(K), cf};
                pc.add_tpc(isa_gconv, tsc, srfsc, gc, 24u,
                           (l == 0 ? -1 : l - 1), (l == 0 ? 0u : sc), (l + 1 < nL ? l : -1));

                std::array<DirectTpcTensor, 11> tsd = {
                    t2(d_y.addr(), DType::BF16, C, R), t2(d_z.addr(), DType::BF16, 4096, R),
                    t2(d_g.addr(), DType::F32, 32, R), t2(d_bt.addr(), DType::F32, 32, R),
                    t1(d_nw.addr(), DType::F32, D),
                    t4(d_s[ri].addr(), DType::F32, D, D, H, kMaxSlots),
                    t4(d_s[ri].addr(), DType::F32, D, D, H, kMaxSlots),
                    t2(d_out.addr(), DType::BF16, 4096, R),
                    t5(d_log[ri].addr(), DType::F32, D, 65, kMaxK, 2, kMaxSlots),
                    t5(d_log[ri].addr(), DType::F32, D, 65, kMaxK, 2, kMaxSlots),
                    t2(d_meta.addr(), DType::I32, 4, B),
                };
                std::array<uint32_t, 5> srfsd = {f32_bits(kEps), f32_bits(kEps), uint32_t(B), uint32_t(K), df};
                pd.add_tpc(isa_gdec, tsd, srfsd, gd, 24u,
                           (l == 0 ? -1 : l - 1), (l == 0 ? 0u : sd), (l + 1 < nL ? l : -1));
            }
            pc.prepare(); pd.prepare();
            double tc = bench_plan_us(pc, 3, 15), td = bench_plan_us(pd, 3, 15);
            double s_bytes = double(B) * H * D * D * 4.0 * (K > 1 ? 1.0 : 2.0) * nL;
            double gbps = (s_bytes / 1e9) / (td / 1e6);
            printf("  [BENCH GDN 30L COLD B=%2d K=%d R=%3d] conv=%5.2f ms (%5.1f us/L)  dec=%5.2f ms (%5.1f us/L, %4.0f GB/s)  tot=%5.2f ms\n",
                   B, K, R, tc / 1000.0, tc / nL, td / 1000.0, td / nL, gbps, (tc + td) / 1000.0);
        }
    }

    // 2d. Paged Attention 10L COLD-HBM (qkv+idx & split+merge) across B = 8, 16, 32, 64 (K=1, sparse 2560 toks/slot)
    {
        const int nL = 10, n_rot = 2, num_pages = 1024;
        const int total_toks = num_pages * kPageSize, total_blks = num_pages * kBlksPerPage;
        std::vector<DeviceMem> d_kc, d_vc, d_kb;
        d_kc.reserve(n_rot); d_vc.reserve(n_rot); d_kb.reserve(n_rot);
        for (int i = 0; i < n_rot; ++i) {
            d_kc.emplace_back(dev, size_t(2) * total_toks * 256 * 2);
            d_vc.emplace_back(dev, size_t(2) * total_toks * 256 * 2);
            d_kb.emplace_back(dev, size_t(total_blks) * 128 * 2);
        }
        std::vector<int32_t> pt(size_t(kMaxSlots) * kMaxPagesPerSeq);
        for (int sl = 0; sl < kMaxSlots; ++sl) {
            std::vector<int32_t> perm(num_pages);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::copy(perm.begin(), perm.end(), pt.begin() + size_t(sl) * kMaxPagesPerSeq);
        }
        DeviceMem d_pt(dev, pt.size() * 4); h2d(rt, pt, d_pt.addr());
        DeviceMem d_qg(dev, 128 * 8192 * 2), d_kv(dev, 128 * 1024 * 2), d_iqk(dev, 128 * 640 * 2);
        DeviceMem d_qw(dev, 256 * 4), d_kw(dev, 256 * 4), d_iqw(dev, 128 * 4), d_ikw(dev, 128 * 4);
        DeviceMem d_qo(dev, 128 * 16 * 256 * 2), d_go(dev, 128 * 4096 * 2), d_qio(dev, 128 * 4 * 128 * 2);
        DeviceMem d_kt(dev, size_t(kMaxSlots) * 2 * 3 * 128 * 2), d_out(dev, 128 * 4096 * 2);

        const float scale = 1.0f / std::sqrt(256.0f);
        for (int B : {8, 16, 32, 64}) {
            const int K = 1, R = B, sp_cnt = (B <= 16) ? 3 : 2;
            std::vector<int32_t> sm(B * 8, 0), mq(R * 4, 0), bi(R * 512, 0);
            for (int b = 0; b < B; ++b) {
                sm[b * 8 + 0] = b; sm[b * 8 + 1] = 32768 + b * 2048;
                mq[b * 4 + 0] = 512; mq[b * 4 + 1] = 32256 + b * 2048; mq[b * 4 + 2] = 512; mq[b * 4 + 3] = 2560;
                for (int i = 0; i < 512; ++i) bi[b * 512 + i] = i * 15;
            }
            DeviceMem d_sm(dev, sm.size() * 4), d_mq(dev, mq.size() * 4), d_bi(dev, bi.size() * 4);
            h2d(rt, sm, d_sm.addr()); h2d(rt, mq, d_mq.addr()); h2d(rt, bi, d_bi.addr());
            DeviceMem d_po(dev, size_t(2 * R) * sp_cnt * 8 * 256 * 4);
            DeviceMem d_pm(dev, size_t(2 * R) * sp_cnt * 8 * 4), d_pl(dev, size_t(2 * R) * sp_cnt * 8 * 4);

            DirectPlan pq(rt), ps(rt);
            int sob_q = 0, sob_s = 0;
            uint32_t q_sigs = std::min(uint32_t(R), 24u);
            uint32_t grid_sp = uint32_t(2 * R * sp_cnt), grid_mg = uint32_t(2 * R);
            uint32_t sp_sigs = std::min(grid_sp, 24u), mg_sigs = std::min(grid_mg, 24u);
            for (int l = 0; l < nL; ++l) {
                int ri = l % n_rot;
                int w0 = (l == 0) ? -1 : (sob_q - 1);
                int s0 = sob_q++;
                int s1 = (l + 1 < nL) ? sob_q++ : -1;
                std::array<DirectTpcTensor, 12> tq0 = {
                    t2(d_qg.addr(), DType::BF16, 8192, R), t2(d_kv.addr(), DType::BF16, 1024, R),
                    t1(d_qw.addr(), DType::F32, 256), t1(d_kw.addr(), DType::F32, 256),
                    t2(d_cos, DType::F32, 32, max_rope_pos), t2(d_sin, DType::F32, 32, max_rope_pos),
                    t2(d_sm.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                    t3(d_qo.addr(), DType::BF16, 256, 16, R), t2(d_go.addr(), DType::BF16, 4096, R),
                    t3(d_kc[ri].addr(), DType::BF16, 256, total_toks, 2),
                    t3(d_vc[ri].addr(), DType::BF16, 256, total_toks, 2),
                };
                std::array<uint32_t, 4> sq0 = {f32_bits(kEps), uint32_t(B), uint32_t(K), 0u};
                pq.add_tpc(isa_qkv, tq0, sq0, uint32_t(R), 24u, w0, (w0 < 0 ? 0u : q_sigs), s0);

                std::array<DirectTpcTensor, 12> tq1 = {
                    t2(d_iqk.addr(), DType::BF16, 640, R), t1(d_iqw.addr(), DType::F32, 128),
                    t1(d_ikw.addr(), DType::F32, 128), t4(d_kt.addr(), DType::BF16, 128, 3, 2, kMaxSlots),
                    t2(d_cos, DType::F32, 32, max_rope_pos), t2(d_sin, DType::F32, 32, max_rope_pos),
                    t2(d_sm.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                    t3(d_qio.addr(), DType::BF16, 128, 4, R), t2(d_kb[ri].addr(), DType::BF16, 128, total_blks),
                    t4(d_kt.addr(), DType::BF16, 128, 3, 2, kMaxSlots), t1(d_dummy, DType::BF16, 128),
                };
                std::array<uint32_t, 4> sq1 = {f32_bits(kEps), uint32_t(B), uint32_t(K), 1u};
                pq.add_tpc(isa_qkv, tq1, sq1, uint32_t(R), 24u, s0, q_sigs, s1);

                int wsp = (l == 0) ? -1 : (sob_s - 1);
                int ssp = sob_s++;
                int smg = (l + 1 < nL) ? sob_s++ : -1;
                std::array<DirectTpcTensor, 11> tsp = {
                    t3(d_qo.addr(), DType::BF16, 256, 16, R),
                    t3(d_kc[ri].addr(), DType::BF16, 256, total_toks, 2),
                    t3(d_vc[ri].addr(), DType::BF16, 256, total_toks, 2),
                    t2(d_mq.addr(), DType::I32, 4, R), t2(d_bi.addr(), DType::I32, 512, R),
                    t2(d_sm.addr(), DType::I32, 8, B), t2(d_pt.addr(), DType::I32, kMaxPagesPerSeq, kMaxSlots),
                    t1(d_dummy, DType::F32, 64),
                    t4(d_po.addr(), DType::F32, 256, 8, sp_cnt, 2 * R),
                    t3(d_pm.addr(), DType::F32, 8, sp_cnt, 2 * R), t3(d_pl.addr(), DType::F32, 8, sp_cnt, 2 * R),
                };
                std::array<uint32_t, 4> srfsp = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(K), 1u};
                ps.add_tpc(isa_split, tsp, srfsp, grid_sp, 24u, wsp, (wsp < 0 ? 0u : mg_sigs), ssp);

                std::array<DirectTpcTensor, 10> tmg = {
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t2(d_go.addr(), DType::BF16, 4096, R), t2(d_out.addr(), DType::BF16, 4096, R),
                    t4(d_po.addr(), DType::F32, 256, 8, sp_cnt, 2 * R),
                    t3(d_pm.addr(), DType::F32, 8, sp_cnt, 2 * R), t3(d_pl.addr(), DType::F32, 8, sp_cnt, 2 * R),
                };
                std::array<uint32_t, 4> srfmg = {f32_bits(scale), uint32_t(sp_cnt), uint32_t(K), 2u};
                ps.add_tpc(isa_merge, tmg, srfmg, grid_mg, 24u, ssp, sp_sigs, smg);
            }
            pq.prepare(); ps.prepare();
            double tq = bench_plan_us(pq, 3, 15), ts = bench_plan_us(ps, 3, 15);
            printf("  [BENCH PAGED-ATTN 10L COLD B=%2d K=1 sp=%d] qkv+idx=%5.2f ms (%5.1f us/L)  split+mrg=%5.2f ms (%5.1f us/L)\n",
                   B, sp_cnt, tq / 1000.0, tq / nL, ts / 1000.0, ts / nL);
        }
    }
}

} // namespace

int main() {
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    printf("[INIT] Card %d ready: SRAM base=0x%llx size=%.1f MiB sob=%u\n",
           kTargetModuleId, (unsigned long long)rt.sram_base(),
           double(rt.sram_size()) / (1024.0 * 1024.0), rt.sob_count());

    uint64_t isa_ple    = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_ple_batch.o");
    uint64_t isa_gconv  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_gdn_batch_conv.o");
    uint64_t isa_gdec   = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_gdn_batch_dec.o");
    uint64_t isa_qkv    = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_paged_qkv.o");
    uint64_t isa_split  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_paged_split.o");
    uint64_t isa_merge  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_attn_batch_merge.o");
    uint64_t isa_kblk   = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_kblk_paged_gather.o");
    uint64_t isa_pf_pg  = rt.load_tpc_elf(std::string(kPagedDir)  + "qwen4_qsa_pf_gather_paged_v2.o");
    uint64_t isa_pf_ref = rt.load_tpc_elf(std::string(kBasePfDir) + "qwen4_qsa_pf_gather_v2.o");

    const std::array<std::pair<const char*, uint64_t>, 8> loaded = {{
        {"qwen4_ple_batch.o",              isa_ple},
        {"qwen4_gdn_batch_conv.o",         isa_gconv},
        {"qwen4_gdn_batch_dec.o",          isa_gdec},
        {"qwen4_attn_paged_qkv.o",         isa_qkv},
        {"qwen4_attn_paged_split.o",       isa_split},
        {"qwen4_attn_batch_merge.o",       isa_merge},
        {"qwen4_kblk_paged_gather.o",      isa_kblk},
        {"qwen4_qsa_pf_gather_paged_v2.o", isa_pf_pg},
    }};
    for (auto [name, isa] : loaded) {
        printf("  [ELF] %-31s .text=%5zu B (%5.2f KiB) small_vlm=%d\n",
               name, rt.isa_text_bytes(isa), double(rt.isa_text_bytes(isa)) / 1024.0,
               rt.isa_uses_small_vlm(isa) ? 1 : 0);
    }

    DeviceMem d_dummy(sess.id(), 65536);
    std::mt19937 rng(20261205u);
    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(cos_tab, sin_tab, 262144);
    DeviceMem d_cos(sess.id(), cos_tab.size() * 4), d_sin(sess.id(), sin_tab.size() * 4);
    h2d(rt, cos_tab, d_cos.addr()); h2d(rt, sin_tab, d_sin.addr());

    printf("\n==================== PART 1: SHUFFLED-PAGE & B=1..64 PARITY ====================\n");
    int fails = 0;
    fails += test_ple_batch(rt, sess.id(), isa_ple, rng);
    fails += test_gdn_conv(rt, sess.id(), isa_gconv, rng);
    fails += test_gdn_dec(rt, sess.id(), isa_gdec, rng);
    fails += test_attn_paged_qkv(rt, sess.id(), isa_qkv, d_dummy.addr(), rng, cos_tab, sin_tab, d_cos.addr(), d_sin.addr());
    fails += test_attn_paged_split_merge(rt, sess.id(), isa_split, isa_merge, d_dummy.addr(), rng);
    fails += test_kblk_paged_gather(rt, sess.id(), isa_kblk, rng);
    fails += test_qsa_pf_gather_paged(rt, sess.id(), isa_pf_ref, isa_pf_pg, rng);
    printf("  ==> PART 1 SUMMARY: failures=%d\n", fails);

    if (fails == 0) {
        bench_all(rt, sess.id(), isa_ple, isa_gconv, isa_gdec, isa_qkv, isa_split, isa_merge, isa_kblk,
                  d_dummy.addr(), 262144, d_cos.addr(), d_sin.addr(), rng);
    }
    printf("\n[DONE] test_paged64_kernels completed (failures=%d).\n", fails);
    return fails == 0 ? 0 : 1;
}
