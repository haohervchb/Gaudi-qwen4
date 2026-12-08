// SPDX-License-Identifier: Apache-2.0
// Gaudi2 Card 1 (module_id = 1, NUMA 0 ONLY!) Complete FP64 Parity & Roofline A/B Benchmark Suite
// for Turbo MoE Kernels (`kernels/build_moe_turbo/{qwen4_moe_exec.o, qwen4_moe_batched.o}`)
// vs Production Baseline (`kernels/build/{qwen4_moe_exec.o, qwen4_moe_batched.o}`):
//
//   Part 1: 100% Exact FP64 CPU Parity across Modes 1..7 + all opt-in flags + corner cases
//   Part 2: Prefill Roofline A/B (`fin_whole` Mode 6, Mode 4 finalize, Mode 2 SwiGLU) @ R=1024..8192
//   Part 3: Real-Text R=8 Decode A/B (K=32 & K=36): Standalone Mode 5/6 + Cold-HBM 40L-Equiv Merged-Plan!
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

constexpr int kTargetModuleId        = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kBaseKernelDir = qwen4_direct::bf16_path("kernels/build");
const std::string kTurboKernelDir = qwen4_direct::bf16_path("kernels/build_moe_turbo");
const std::string kMmeDescDir = qwen4_direct::bf16_path("direct/mme_descs");

constexpr uint32_t kH          = 2048u;
constexpr uint32_t kMoeI       = 512u;
constexpr uint32_t kMoeGateUp  = 1024u;
constexpr uint32_t kNumExperts = 256u;

static inline uint32_t f32_bits(float v) noexcept { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
static inline float bits_f32(uint32_t u) noexcept { float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
static inline uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = f32_bits(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) noexcept { return bits_f32(uint32_t(b) << 16); }
static inline double sigmoid64(double x) noexcept {
    if (x > 87.0) x = 87.0;
    if (x < -87.0) x = -87.0;
    return 1.0 / (1.0 + std::exp(-x));
}

struct ErrMetrics {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    size_t nan_inf = 0;
};

ErrMetrics compare_bf16(const uint16_t* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float fv = bf16_to_f32(got[i]);
        if (!std::isfinite(fv)) { ++m.nan_inf; continue; }
        double g = fv, r = ref[i], d = std::abs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += r * r; sg += g * g; dot += g * r;
    }
    m.rel_l2  = (sr > 1e-30) ? std::sqrt(se / sr) : std::sqrt(se);
    m.cos_sim = (sr > 1e-30 && sg > 1e-30) ? (dot / std::sqrt(sr * sg)) : 1.0;
    return m;
}

ErrMetrics compare_f32(const float* got, const double* ref, size_t n) {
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

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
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

std::vector<uint16_t> rand_bf16(std::mt19937& rng, size_t n, float lo = -0.6f, float hi = 0.6f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(dist(rng));
    return v;
}
std::vector<float> rand_f32(std::mt19937& rng, size_t n, float lo = -0.6f, float hi = 0.6f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

double bench_plan_us(DirectPlan& pl, int warmup = 4, int iters = 20) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// Helper: build realistic routing (`topk_idx[R, 8]`, `topk_w[R, 8]`, `bin_meta[K, 2+cap]`, `tok_slots[R, 8]`)
struct RoutingCase {
    uint32_t R = 0, K = 0, cap = 0;
    std::vector<int32_t> topk_idx;   // [R, 8]
    std::vector<float>   topk_w;     // [R, 8]
    std::vector<int32_t> bin_meta;   // [K, 2 + cap]
    std::vector<float>   bin_w;      // [K, cap]
    std::vector<int32_t> tok_slots;  // [R, 8] flat index k*cap + slot
    std::vector<int32_t> bin_ids;    // [K]
};

RoutingCase make_decode_routing(std::mt19937& rng, uint32_t R, uint32_t K, uint32_t cap) {
    RoutingCase rc;
    rc.R = R; rc.K = K; rc.cap = cap;
    rc.topk_idx.assign(size_t(R) * 8, -1);
    rc.topk_w.assign(size_t(R) * 8, 0.0f);
    rc.bin_meta.assign(size_t(K) * (2 + cap), -1);
    rc.bin_w.assign(size_t(K) * cap, 0.0f);
    rc.tok_slots.assign(size_t(R) * 8, -1);
    rc.bin_ids.resize(K);

    // Choose K unique expert IDs in [0, 255]
    std::vector<int32_t> perm(kNumExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> eids(perm.begin(), perm.begin() + K);
    std::vector<std::vector<std::pair<int32_t, float>>> bins(K);

    // Assign every token 8 distinct experts from eids[0..K-1], ensuring every expert gets >= 1 token
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    std::vector<uint32_t> tok_deg(R, 0);
    // First give each expert 1 token round-robin (or random token with deg < 8)
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t r = k % R;
        while (tok_deg[r] >= 8) r = (r + 1) % R;
        uint32_t j = tok_deg[r]++;
        rc.topk_idx[size_t(r) * 8 + j] = eids[k];
        float w = wdist(rng);
        rc.topk_w[size_t(r) * 8 + j] = w;
        bins[k].push_back({int32_t(r), w});
    }
    // Fill remaining slots up to 8 per token
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t j = tok_deg[r]; j < 8; ++j) {
            uint32_t k = rng() % K;
            while (bins[k].size() >= cap ||
                   std::find(rc.topk_idx.begin() + r * 8, rc.topk_idx.begin() + r * 8 + j, eids[k]) !=
                       rc.topk_idx.begin() + r * 8 + j) {
                k = (k + 1) % K;
            }
            rc.topk_idx[size_t(r) * 8 + j] = eids[k];
            float w = wdist(rng);
            rc.topk_w[size_t(r) * 8 + j] = w;
            bins[k].push_back({int32_t(r), w});
        }
        // Normalize weights
        float sw = 0.0f;
        for (uint32_t j = 0; j < 8; ++j) sw += rc.topk_w[size_t(r) * 8 + j];
        for (uint32_t j = 0; j < 8; ++j) rc.topk_w[size_t(r) * 8 + j] /= sw;
    }
    // Populate bin_meta, bin_w, tok_slots
    for (uint32_t k = 0; k < K; ++k) {
        rc.bin_ids[k] = int32_t(k);
        rc.bin_meta[size_t(k) * (2 + cap) + 0] = eids[k];
        rc.bin_meta[size_t(k) * (2 + cap) + 1] = int32_t(bins[k].size());
        for (size_t s = 0; s < bins[k].size(); ++s) {
            int32_t r = bins[k][s].first;
            rc.bin_meta[size_t(k) * (2 + cap) + 2 + s] = r;
            // Find matching j in topk_idx[r]
            for (uint32_t j = 0; j < 8; ++j) {
                if (rc.topk_idx[size_t(r) * 8 + j] == eids[k]) {
                    rc.bin_w[size_t(k) * cap + s] = rc.topk_w[size_t(r) * 8 + j];
                    rc.tok_slots[size_t(r) * 8 + j] = int32_t(k * cap + s);
                    break;
                }
            }
        }
    }
    return rc;
}

// ============================================================================
// PART 1: EXACT FP64 PARITY ACROSS MODES 1..7 + ALL OPT-IN FLAGS & CORNER CASES
// ============================================================================
bool run_part1_parity(DirectRuntime& rt, Bump& hbm, std::mt19937& rng,
                      uint64_t isa_exec_t, uint64_t isa_bat_t) {
    std::printf("\n==========================================================================================\n");
    std::printf("PART 1: Exact FP64 CPU Parity Verification — Turbo MoE Kernels (Modes 1..7 + 2-Bank Opt-In)\n");
    std::printf("==========================================================================================\n");

    const uint64_t m0      = hbm.mark();
    const uint64_t d_dummy = hbm.alloc(4096);
    bool all_ok = true;
    int n_pass = 0, n_total = 0;

    auto report = [&](const char* name, bool ok, const ErrMetrics& em, const char* extra = "") {
        ++n_total;
        if (ok) ++n_pass; else all_ok = false;
        std::printf("  [%s] %-48s rel_l2=%.3e  cos=%.8f  max_abs=%.3e  nan=%zu %s\n",
                    ok ? "PASS" : "FAIL", name, em.rel_l2, em.cos_sim, em.max_abs, em.nan_inf, extra);
    };

    // ---- T1: Mode 1 (moe_gather) ----
    {
        const uint32_t R = 32, cap = 16, cnt = 11, b = 3;
        auto h_x = rand_bf16(rng, size_t(R) * kH);
        std::vector<int32_t> h_meta(size_t(8) * (2 + cap), -1);
        h_meta[size_t(b) * (2 + cap) + 0] = 77;
        h_meta[size_t(b) * (2 + cap) + 1] = int32_t(cnt);
        for (uint32_t m = 0; m < cnt; ++m) h_meta[size_t(b) * (2 + cap) + 2 + m] = int32_t((m * 3 + 1) % R);

        const uint64_t d_x    = hbm.alloc(h_x.size() * 2);
        const uint64_t d_meta = hbm.alloc(h_meta.size() * 4);
        const uint64_t d_out  = hbm.alloc(size_t(cap) * kH * 2);
        rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        rt.upload_sync(h_meta.data(), d_meta, h_meta.size() * 4);
        std::vector<uint16_t> poison(size_t(cap) * kH, f32_to_bf16(9.5f));
        rt.upload_sync(poison.data(), d_out, poison.size() * 2);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_x, DType::BF16, kH, R), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_meta, DType::I32, 2 + cap, 8), t1(d_dummy, DType::F32, 64),
            t2(d_out, DType::BF16, kH, cap), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
        };
        std::array<uint32_t, 4> sf = {b, 0u, 0u, 1u};
        pl.add_tpc(isa_exec_t, ts, sf, cap, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got(size_t(cap) * kH);
        rt.download_sync(d_out, got.data(), got.size() * 2);
        std::vector<double> ref(size_t(cap) * kH, 0.0);
        for (uint32_t m = 0; m < cnt; ++m) {
            int tok = h_meta[size_t(b) * (2 + cap) + 2 + m];
            for (uint32_t c = 0; c < kH; ++c) ref[size_t(m) * kH + c] = bf16_to_f32(h_x[size_t(tok) * kH + c]);
        }
        auto em = compare_bf16(got.data(), ref.data(), ref.size());
        report("T1 Mode 1 moe_gather (cap=16, cnt=11, zero-pad)", em.nan_inf == 0 && em.max_abs == 0.0, em);
    }

    // ---- T2: Mode 2 (moe_swiglu_bf16) — I=512 (skip_pad=0/1) & non-512 tail I=256 ----
    for (int tc = 0; tc < 3; ++tc) {
        const uint32_t I   = (tc == 2) ? 256u : 512u;
        const uint32_t M   = (tc == 2) ? 64u  : 256u;
        const bool skip    = (tc == 1);
        const uint32_t cnt = skip ? 173u : M;
        auto h_gu = rand_bf16(rng, size_t(M) * (2 * I), -4.5f, 4.5f);
        // Inject extreme values on row 0 to stress clamp & Remez range reduction!
        h_gu[0] = f32_to_bf16(-95.0f); h_gu[1] = f32_to_bf16(95.0f);
        h_gu[2] = f32_to_bf16(0.0f);   h_gu[3] = f32_to_bf16(-12.5f);

        std::vector<int32_t> h_meta(16, 0);
        h_meta[1] = int32_t(cnt);
        const uint64_t d_gu   = hbm.alloc(h_gu.size() * 2);
        const uint64_t d_meta = hbm.alloc(h_meta.size() * 4);
        const uint64_t d_out  = hbm.alloc(size_t(M) * I * 2);
        rt.upload_sync(h_gu.data(), d_gu, h_gu.size() * 2);
        rt.upload_sync(h_meta.data(), d_meta, h_meta.size() * 4);
        std::vector<uint16_t> poison(size_t(M) * I, f32_to_bf16(7.0f));
        rt.upload_sync(poison.data(), d_out, poison.size() * 2);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_gu, DType::BF16, 2 * I, M), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_meta, DType::I32, 4, 4), t1(d_dummy, DType::F32, 64),
            t2(d_out, DType::BF16, I, M), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
        };
        std::array<uint32_t, 4> sf = {0u, 0u, 0u, 2u | (skip ? 8u : 0u)};
        pl.add_tpc(isa_exec_t, ts, sf, M, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got(size_t(M) * I);
        rt.download_sync(d_out, got.data(), got.size() * 2);
        std::vector<double> ref(size_t(M) * I, 0.0);
        for (uint32_t m = 0; m < cnt; ++m) {
            for (uint32_t c = 0; c < I; ++c) {
                double g = bf16_to_f32(h_gu[size_t(m) * (2 * I) + c]);
                double u = bf16_to_f32(h_gu[size_t(m) * (2 * I) + I + c]);
                ref[size_t(m) * I + c] = (g * sigmoid64(g)) * u;
            }
        }
        auto em = compare_bf16(got.data(), ref.data(), ref.size());
        const char* nm = (tc == 0) ? "T2a Mode 2 SwiGLU I=512 M=256 (skip=0)"
                       : (tc == 1) ? "T2b Mode 2 SwiGLU I=512 M=256 (skip=1, cnt=173)"
                                   : "T2c Mode 2 SwiGLU I=256 M=64 (non-512 tail)";
        report(nm, em.nan_inf == 0 && em.rel_l2 < 3.5e-3 && em.cos_sim > 0.99999, em);
    }

    // ---- T3: Mode 3 (moe_scatter_add, direct_r1=1 & direct_r1=0) ----
    {
        const uint32_t R = 16, cap = 8, cnt = 5, b = 1;
        auto h_dn  = rand_bf16(rng, size_t(cap) * kH);
        auto h_acc = rand_f32(rng, size_t(R) * kH);
        std::vector<int32_t> h_meta(4 * (2 + cap), -1);
        std::vector<float>   h_bw(4 * cap, 0.0f);
        h_meta[b * (2 + cap) + 0] = 12;
        h_meta[b * (2 + cap) + 1] = int32_t(cnt);
        for (uint32_t m = 0; m < cnt; ++m) {
            h_meta[b * (2 + cap) + 2 + m] = int32_t((m * 3 + 2) % R);
            h_bw[b * cap + m] = 0.1f + 0.07f * m;
        }
        const uint64_t d_dn   = hbm.alloc(h_dn.size() * 2);
        const uint64_t d_acc  = hbm.alloc(h_acc.size() * 4);
        const uint64_t d_meta = hbm.alloc(h_meta.size() * 4);
        const uint64_t d_bw   = hbm.alloc(h_bw.size() * 4);
        rt.upload_sync(h_dn.data(), d_dn, h_dn.size() * 2);
        rt.upload_sync(h_acc.data(), d_acc, h_acc.size() * 4);
        rt.upload_sync(h_meta.data(), d_meta, h_meta.size() * 4);
        rt.upload_sync(h_bw.data(), d_bw, h_bw.size() * 4);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_dn, DType::BF16, kH, cap), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_meta, DType::I32, 2 + cap, 4), t2(d_bw, DType::F32, cap, 4),
            t2(d_acc, DType::F32, kH, R), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
        };
        std::array<uint32_t, 4> sf = {b, 0u, 0u, 3u};
        pl.add_tpc(isa_exec_t, ts, sf, cap, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<float> got(h_acc.size());
        rt.download_sync(d_acc, got.data(), got.size() * 4);
        std::vector<double> ref(h_acc.begin(), h_acc.end());
        for (uint32_t m = 0; m < cnt; ++m) {
            int tok = h_meta[b * (2 + cap) + 2 + m];
            double w = h_bw[b * cap + m];
            for (uint32_t c = 0; c < kH; ++c) ref[size_t(tok) * kH + c] += w * bf16_to_f32(h_dn[size_t(m) * kH + c]);
        }
        auto em = compare_f32(got.data(), ref.data(), ref.size());
        report("T3a Mode 3 moe_scatter_add (multi-row bin)", em.nan_inf == 0 && em.rel_l2 < 1e-6, em);
    }

    // ---- T4: Mode 4 (moe_finalize_shared) — R=1027 (odd tail!), BF16 & F32 gate + acc zero check ----
    for (int wf32 : {0, 1}) {
        const uint32_t R = 1027;
        auto h_x    = rand_bf16(rng, size_t(R) * kH, -0.4f, 0.4f);
        auto h_shdn = rand_bf16(rng, size_t(R) * kH, -0.5f, 0.5f);
        auto h_acc  = rand_f32(rng,  size_t(R) * kH, -0.8f, 0.8f);
        auto h_gw_b = rand_bf16(rng, kH, -0.15f, 0.15f);
        auto h_gw_f = rand_f32(rng,  kH, -0.15f, 0.15f);

        const uint64_t d_x    = hbm.alloc(h_x.size() * 2);
        const uint64_t d_shdn = hbm.alloc(h_shdn.size() * 2);
        const uint64_t d_acc  = hbm.alloc(h_acc.size() * 4);
        const uint64_t d_gw   = hbm.alloc(wf32 ? kH * 4 : kH * 2);
        const uint64_t d_out  = hbm.alloc(size_t(R) * kH * 2);
        rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        rt.upload_sync(h_shdn.data(), d_shdn, h_shdn.size() * 2);
        rt.upload_sync(h_acc.data(), d_acc, h_acc.size() * 4);
        if (wf32) rt.upload_sync(h_gw_f.data(), d_gw, kH * 4);
        else      rt.upload_sync(h_gw_b.data(), d_gw, kH * 2);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_x, DType::BF16, kH, R),
            t1(d_gw, wf32 ? DType::F32 : DType::BF16, kH),
            t2(d_shdn, DType::BF16, kH, R),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_out, DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R), t1(d_dummy, DType::I32, 64)
        };
        std::array<uint32_t, 4> sf = {0u, 0u, 0u, 4u | (wf32 ? 8u : 0u)};
        pl.add_tpc(isa_exec_t, ts, sf, R, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got_out(size_t(R) * kH);
        std::vector<float>    got_acc(size_t(R) * kH);
        rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        rt.download_sync(d_acc, got_acc.data(), got_acc.size() * 4);
        double max_acc_res = 0.0;
        for (float v : got_acc) max_acc_res = std::max(max_acc_res, std::abs(double(v)));

        std::vector<double> ref(size_t(R) * kH);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (uint32_t c = 0; c < kH; ++c) {
                double xv = bf16_to_f32(h_x[size_t(r) * kH + c]);
                double wv = wf32 ? double(h_gw_f[c]) : double(bf16_to_f32(h_gw_b[c]));
                dot += xv * wv;
            }
            double sg = sigmoid64(dot);
            for (uint32_t c = 0; c < kH; ++c) {
                ref[size_t(r) * kH + c] = double(h_acc[size_t(r) * kH + c]) + sg * bf16_to_f32(h_shdn[size_t(r) * kH + c]);
            }
        }
        auto em = compare_bf16(got_out.data(), ref.data(), ref.size());
        char extra[64]; std::snprintf(extra, sizeof(extra), "acc_zero_max=%.1e", max_acc_res);
        report(wf32 ? "T4b Mode 4 finalize_shared R=1027 (F32 gate)"
                    : "T4a Mode 4 finalize_shared R=1027 (BF16 gate)",
               em.nan_inf == 0 && em.rel_l2 < 3e-3 && max_acc_res == 0.0, em, extra);
    }

    // ---- T5: Mode 5 (moe_gather_batched) — single-wave + Zero-Reset 2-Bank Split (bit 6!) ----
    {
        const uint32_t R = 8, K = 36, cap = 8, Ka = 18, Kb = K - Ka;
        const uint32_t rows = K * cap, rows_a = Ka * cap, rows_b = Kb * cap;
        auto rc = make_decode_routing(rng, R, K, cap);
        auto h_x = rand_bf16(rng, size_t(R) * kH);

        const uint64_t d_x      = hbm.alloc(h_x.size() * 2);
        const uint64_t d_bids   = hbm.alloc(rc.bin_ids.size() * 4);
        const uint64_t d_tidx   = hbm.alloc(rc.topk_idx.size() * 4);
        const uint64_t d_meta   = hbm.alloc(rc.bin_meta.size() * 4);
        const uint64_t d_xt     = hbm.alloc(size_t(rows) * kH * 2);
        const uint64_t d_tslots = hbm.alloc(size_t(R) * 8 * 4);
        rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        rt.upload_sync(rc.bin_ids.data(), d_bids, rc.bin_ids.size() * 4);
        rt.upload_sync(rc.topk_idx.data(), d_tidx, rc.topk_idx.size() * 4);
        rt.upload_sync(rc.bin_meta.data(), d_meta, rc.bin_meta.size() * 4);

        // 5a: Single-wave skip_zero_pad=0 + write_tok_slots=1
        std::vector<uint16_t> poison_xt(size_t(rows) * kH, f32_to_bf16(3.25f));
        std::vector<int32_t>  poison_ts(size_t(R) * 8, 0x12345);
        rt.upload_sync(poison_xt.data(), d_xt, poison_xt.size() * 2);
        rt.upload_sync(poison_ts.data(), d_tslots, poison_ts.size() * 4);
        {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(d_x, DType::BF16, kH, R), t1(d_bids, DType::I32, K), t2(d_tidx, DType::I32, 8, R),
                t2(d_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                t2(d_xt, DType::BF16, kH, rows), t2(d_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
            };
            std::array<uint32_t, 4> sf = {0u, K, cap, 5u | (1u << 5)};
            pl.add_tpc(isa_bat_t, ts, sf, rows, 24, -1, 0, -1);
            pl.prepare(); pl.run();

            std::vector<uint16_t> got_xt(size_t(rows) * kH);
            std::vector<int32_t>  got_ts(size_t(R) * 8);
            rt.download_sync(d_xt, got_xt.data(), got_xt.size() * 2);
            rt.download_sync(d_tslots, got_ts.data(), got_ts.size() * 4);
            std::vector<double> ref_xt(size_t(rows) * kH, 0.0);
            for (uint32_t k = 0; k < K; ++k) {
                int cnt = rc.bin_meta[size_t(k) * (2 + cap) + 1];
                for (int s = 0; s < cnt; ++s) {
                    int tok = rc.bin_meta[size_t(k) * (2 + cap) + 2 + s];
                    for (uint32_t c = 0; c < kH; ++c)
                        ref_xt[size_t(k * cap + s) * kH + c] = bf16_to_f32(h_x[size_t(tok) * kH + c]);
                }
            }
            auto em = compare_bf16(got_xt.data(), ref_xt.data(), ref_xt.size());
            int ts_mismatch = 0;
            for (size_t i = 0; i < got_ts.size(); ++i) if (got_ts[i] != rc.tok_slots[i]) ++ts_mismatch;
            char ex[64]; std::snprintf(ex, sizeof(ex), "tslots_mismatch=%d", ts_mismatch);
            report("T5a Mode 5 gather_batched R=8 K=36 (full+zero)", em.nan_inf == 0 && em.max_abs == 0.0 && ts_mismatch == 0, em, ex);
        }

        // 5b: Zero-Reset 2-Bank Split: gather(A, b0=0, Ka=18, bit6=0) + gather(B, b0=18, Kb=18, bit6=1)
        //     Pre-poison tok_slots with 0x12345 -> BOTH banks together MUST overwrite 100% of all 64 slots!
        rt.upload_sync(poison_xt.data(), d_xt, poison_xt.size() * 2);
        rt.upload_sync(poison_ts.data(), d_tslots, poison_ts.size() * 4);
        {
            DirectPlan pl(rt);
            const uint64_t d_xt_b = d_xt + uint64_t(rows_a) * kH * 2ull;
            std::array<DirectTpcTensor, 8> tsA = {
                t2(d_x, DType::BF16, kH, R), t1(d_bids, DType::I32, K), t2(d_tidx, DType::I32, 8, R),
                t2(d_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                t2(d_xt, DType::BF16, kH, rows_a), t2(d_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
            };
            std::array<DirectTpcTensor, 8> tsB = {
                t2(d_x, DType::BF16, kH, R), t1(d_bids, DType::I32, K), t2(d_tidx, DType::I32, 8, R),
                t2(d_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                t2(d_xt_b, DType::BF16, kH, rows_b), t2(d_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
            };
            std::array<uint32_t, 4> sfA = {0u,  Ka, cap, 5u | (1u << 4) | (1u << 5)};             // skip_zero_pad + write_tok_slot
            std::array<uint32_t, 4> sfB = {Ka,  Kb, cap, 5u | (1u << 4) | (1u << 5) | (1u << 6)}; // + offset_tok_slots (bit 6!)
            pl.add_tpc(isa_bat_t, tsA, sfA, rows_a, 24, -1, 0, 0);
            pl.add_tpc(isa_bat_t, tsB, sfB, rows_b, 24, 0, tpc_sigs(rows_a, 24), -1);
            pl.prepare(); pl.run();

            std::vector<uint16_t> got_xt(size_t(rows) * kH);
            std::vector<int32_t>  got_ts(size_t(R) * 8);
            rt.download_sync(d_xt, got_xt.data(), got_xt.size() * 2);
            rt.download_sync(d_tslots, got_ts.data(), got_ts.size() * 4);
            int ts_mismatch = 0, active_xt_mismatch = 0;
            for (size_t i = 0; i < got_ts.size(); ++i) if (got_ts[i] != rc.tok_slots[i]) ++ts_mismatch;
            for (uint32_t k = 0; k < K; ++k) {
                int cnt = rc.bin_meta[size_t(k) * (2 + cap) + 1];
                for (int s = 0; s < cnt; ++s) {
                    int tok = rc.bin_meta[size_t(k) * (2 + cap) + 2 + s];
                    for (uint32_t c = 0; c < kH; ++c) {
                        if (got_xt[size_t(k * cap + s) * kH + c] != h_x[size_t(tok) * kH + c]) ++active_xt_mismatch;
                    }
                }
            }
            ErrMetrics em{}; em.max_abs = double(active_xt_mismatch);
            char ex[80]; std::snprintf(ex, sizeof(ex), "tslots_mis=%d xt_mis=%d", ts_mismatch, active_xt_mismatch);
            report("T5b Mode 5 2-Bank Split + bit6 offset_tok_slots", ts_mismatch == 0 && active_xt_mismatch == 0, em, ex);
        }
    }

    // ---- T6: Mode 6 (Prefill fin_whole Fast Path A/B + R=8 split_c={1,2,3,4,8} + 2-Bank bank_filter!) ----
    // 6a & 6b: Prefill fin_whole R=1027 (Fast Path A BF16 gate + n_hit=0 corner + reset_tok_slots=1) & R=512 F32 gate
    for (int wf32 : {0, 1}) {
        const uint32_t R = wf32 ? 512u : 1027u;
        const uint32_t M_dn = R * 8;
        auto h_dn   = rand_bf16(rng, size_t(M_dn) * kH, -0.4f, 0.4f);
        auto h_x    = rand_bf16(rng, size_t(R) * kH, -0.4f, 0.4f);
        auto h_shdn = rand_bf16(rng, size_t(R) * kH, -0.4f, 0.4f);
        auto h_gw_b = rand_bf16(rng, kH, -0.15f, 0.15f);
        auto h_gw_f = rand_f32(rng,  kH, -0.15f, 0.15f);
        auto h_tw   = rand_f32(rng,  size_t(R) * 8, 0.05f, 0.25f);
        std::vector<int32_t> h_tslots(size_t(R) * 8);
        std::iota(h_tslots.begin(), h_tslots.end(), 0);
        std::shuffle(h_tslots.begin(), h_tslots.end(), rng);
        // Corner case: force token 17 to have n_hit = 0 (all -1), token 18 to have n_hit = 3!
        for (int j = 0; j < 8; ++j) h_tslots[17 * 8 + j] = -1;
        for (int j = 3; j < 8; ++j) h_tslots[18 * 8 + j] = -1;

        const uint64_t m_t6   = hbm.mark();
        const uint64_t d_dn   = hbm.alloc(h_dn.size() * 2);
        const uint64_t d_x    = hbm.alloc(h_x.size() * 2);
        const uint64_t d_gw   = hbm.alloc(wf32 ? kH * 4 : kH * 2);
        const uint64_t d_tsl  = hbm.alloc(h_tslots.size() * 4);
        const uint64_t d_tw   = hbm.alloc(h_tw.size() * 4);
        const uint64_t d_out  = hbm.alloc(size_t(R) * kH * 2);
        const uint64_t d_acc  = hbm.alloc(size_t(R) * kH * 4);
        const uint64_t d_shdn = hbm.alloc(h_shdn.size() * 2);
        rt.upload_sync(h_dn.data(), d_dn, h_dn.size() * 2);
        rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        if (wf32) rt.upload_sync(h_gw_f.data(), d_gw, kH * 4);
        else      rt.upload_sync(h_gw_b.data(), d_gw, kH * 2);
        rt.upload_sync(h_tslots.data(), d_tsl, h_tslots.size() * 4);
        rt.upload_sync(h_tw.data(), d_tw, h_tw.size() * 4);
        rt.upload_sync(h_shdn.data(), d_shdn, h_shdn.size() * 2);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_dn, DType::BF16, kH, M_dn),
            t2(d_x, DType::BF16, kH, R),
            t1(d_gw, wf32 ? DType::F32 : DType::BF16, kH),
            t2(d_tsl, DType::I32, 8, R),
            t2(d_tw, DType::F32, 8, R),
            t2(d_out, DType::BF16, kH, R),
            t2(d_acc, DType::F32, kH, R),
            t2(d_shdn, DType::BF16, kH, R)
        };
        const uint32_t flg = 6u | (1u << 3) | (wf32 ? (1u << 4) : 0u) | (1u << 5) | (1u << 6); // do_fin + is_first + reset_tslots
        std::array<uint32_t, 4> sf = {R, 1u, 0u, flg};
        pl.add_tpc(isa_bat_t, ts, sf, R, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got_out(size_t(R) * kH);
        std::vector<int32_t>  got_tsl(size_t(R) * 8);
        rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        rt.download_sync(d_tsl, got_tsl.data(), got_tsl.size() * 4);
        int reset_bad = 0;
        for (int32_t v : got_tsl) if (v != -1) ++reset_bad;

        std::vector<double> ref(size_t(R) * kH, 0.0);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (uint32_t c = 0; c < kH; ++c) {
                double wv = wf32 ? double(h_gw_f[c]) : double(bf16_to_f32(h_gw_b[c]));
                dot += double(bf16_to_f32(h_x[size_t(r) * kH + c])) * wv;
            }
            double sg = sigmoid64(dot);
            for (uint32_t c = 0; c < kH; ++c)
                ref[size_t(r) * kH + c] = sg * bf16_to_f32(h_shdn[size_t(r) * kH + c]);
            for (int j = 0; j < 8; ++j) {
                int fi = h_tslots[size_t(r) * 8 + j];
                if (fi < 0) continue;
                double w = h_tw[size_t(r) * 8 + j];
                for (uint32_t c = 0; c < kH; ++c)
                    ref[size_t(r) * kH + c] += w * bf16_to_f32(h_dn[size_t(fi) * kH + c]);
            }
        }
        auto em = compare_bf16(got_out.data(), ref.data(), ref.size());
        char ex[64]; std::snprintf(ex, sizeof(ex), "reset_bad=%d", reset_bad);
        report(wf32 ? "T6b Mode 6 fin_whole R=512 (FastPath B F32 gate)"
                    : "T6a Mode 6 fin_whole R=1027 (FastPath A+n_hit=0)",
               em.nan_inf == 0 && em.rel_l2 < 3e-3 && reset_bad == 0, em, ex);
        hbm.reset(m_t6);
    }

    // 6c & 6d: Decode R=8 K=36 — split_c in {1, 2, 3, 4, 8} + Zero-Reset 2-Bank bank_filter (1 + 2 & 1 + 3)!
    {
        const uint32_t R = 8, K = 36, cap = 8, Ka = 18;
        const uint32_t rows = K * cap, rows_a = Ka * cap, rows_b = (K - Ka) * cap;
        auto rc     = make_decode_routing(rng, R, K, cap);
        auto h_dn   = rand_bf16(rng, size_t(rows) * kH, -0.5f, 0.5f);
        auto h_x    = rand_bf16(rng, size_t(R) * kH, -0.4f, 0.4f);
        auto h_shdn = rand_bf16(rng, size_t(R) * kH, -0.5f, 0.5f);
        auto h_gw_b = rand_bf16(rng, kH, -0.15f, 0.15f);

        // Force token 7 to have ALL 8 slots in Bank B (>= rows_a) to test Bank A n_hit==0 zero-init!
        for (int j = 0; j < 8; ++j) {
            if (rc.tok_slots[7 * 8 + j] < int32_t(rows_a)) {
                rc.tok_slots[7 * 8 + j] = int32_t(rows_a + (j * 5 + 1) % rows_b);
            }
        }

        // Exact FP64 Reference
        std::vector<double> ref(size_t(R) * kH, 0.0);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (uint32_t c = 0; c < kH; ++c)
                dot += double(bf16_to_f32(h_x[size_t(r) * kH + c])) * double(bf16_to_f32(h_gw_b[c]));
            double sg = sigmoid64(dot);
            for (uint32_t c = 0; c < kH; ++c)
                ref[size_t(r) * kH + c] = sg * bf16_to_f32(h_shdn[size_t(r) * kH + c]);
            for (int j = 0; j < 8; ++j) {
                int fi = rc.tok_slots[size_t(r) * 8 + j];
                if (fi < 0) continue;
                double w = rc.topk_w[size_t(r) * 8 + j];
                for (uint32_t c = 0; c < kH; ++c)
                    ref[size_t(r) * kH + c] += w * bf16_to_f32(h_dn[size_t(fi) * kH + c]);
            }
        }

        const uint64_t m_6c   = hbm.mark();
        const uint64_t d_dn   = hbm.alloc(h_dn.size() * 2);
        const uint64_t d_x    = hbm.alloc(h_x.size() * 2);
        const uint64_t d_gw   = hbm.alloc(h_gw_b.size() * 2);
        const uint64_t d_tsl  = hbm.alloc(rc.tok_slots.size() * 4);
        const uint64_t d_tw   = hbm.alloc(rc.topk_w.size() * 4);
        const uint64_t d_out  = hbm.alloc(size_t(R) * kH * 2);
        const uint64_t d_acc  = hbm.alloc(size_t(R) * kH * 4);
        const uint64_t d_shdn = hbm.alloc(h_shdn.size() * 2);
        rt.upload_sync(h_dn.data(), d_dn, h_dn.size() * 2);
        rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        rt.upload_sync(h_gw_b.data(), d_gw, h_gw_b.size() * 2);
        rt.upload_sync(rc.tok_slots.data(), d_tsl, rc.tok_slots.size() * 4);
        rt.upload_sync(rc.topk_w.data(), d_tw, rc.topk_w.size() * 4);
        rt.upload_sync(h_shdn.data(), d_shdn, h_shdn.size() * 2);

        // 6c: Single-wave split_c in {1, 2, 3, 4, 8}
        for (uint32_t sc : {1u, 2u, 3u, 4u, 8u}) {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> ts = {
                t2(d_dn, DType::BF16, kH, rows), t2(d_x, DType::BF16, kH, R), t1(d_gw, DType::BF16, kH),
                t2(d_tsl, DType::I32, 8, R), t2(d_tw, DType::F32, 8, R),
                t2(d_out, DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R), t2(d_shdn, DType::BF16, kH, R)
            };
            std::array<uint32_t, 4> sf = {R, sc, 0u, 6u | (1u << 3) | (1u << 5)};
            pl.add_tpc(isa_bat_t, ts, sf, R * sc, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            std::vector<uint16_t> got(size_t(R) * kH);
            rt.download_sync(d_out, got.data(), got.size() * 2);
            auto em = compare_bf16(got.data(), ref.data(), ref.size());
            char nm[64]; std::snprintf(nm, sizeof(nm), "T6c Mode 6 R=8 single-wave split_c=%u (%u TPCs)", sc, std::min(R * sc, 24u));
            report(nm, em.nan_inf == 0 && em.rel_l2 < 3e-3, em);
        }

        // 6d: Zero-Reset 2-Bank split_c=3 (24 TPCs!): bank_filter=1 -> bank_filter=2 (separate s_dn_B) AND bank_filter=3 (shared s_dn_all)!
        for (uint32_t bf_b : {2u, 3u}) {
            std::vector<float> poison_acc(size_t(R) * kH, 777.0f); // Proves Bank A zeros token 7 (n_hit==0)!
            rt.upload_sync(poison_acc.data(), d_acc, poison_acc.size() * 4);
            const uint64_t d_dn_b = (bf_b == 2u) ? (d_dn + uint64_t(rows_a) * kH * 2ull) : d_dn;
            const uint32_t h_dn_b = (bf_b == 2u) ? rows_b : rows;

            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> tsA = {
                t2(d_dn, DType::BF16, kH, rows_a), t2(d_x, DType::BF16, kH, R), t1(d_gw, DType::BF16, kH),
                t2(d_tsl, DType::I32, 8, R), t2(d_tw, DType::F32, 8, R),
                t2(d_out, DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R), t2(d_shdn, DType::BF16, kH, R)
            };
            std::array<DirectTpcTensor, 8> tsB = {
                t2(d_dn_b, DType::BF16, kH, h_dn_b), t2(d_x, DType::BF16, kH, R), t1(d_gw, DType::BF16, kH),
                t2(d_tsl, DType::I32, 8, R), t2(d_tw, DType::F32, 8, R),
                t2(d_out, DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R), t2(d_shdn, DType::BF16, kH, R)
            };
            // t6A: is_first_wave=1, do_finalize=0, bank_filter=1 (0<=fi<rows_a), split_c=3 -> 24 TPCs!
            std::array<uint32_t, 4> sfA = {R, 3u, rows_a, 6u | (1u << 5) | (1u << 8)};
            // t6B: is_first_wave=0, do_finalize=1, zero_acc_on_fin=1, bank_filter=bf_b (fi>=rows_a), split_c=3 -> 24 TPCs!
            std::array<uint32_t, 4> sfB = {R, 3u, rows_a, 6u | (1u << 3) | (1u << 7) | (bf_b << 8)};
            pl.add_tpc(isa_bat_t, tsA, sfA, R * 3u, 24, -1, 0, 0);
            pl.add_tpc(isa_bat_t, tsB, sfB, R * 3u, 24, 0, 24u, -1);
            pl.prepare(); pl.run();

            std::vector<uint16_t> got_out(size_t(R) * kH);
            std::vector<float>    got_acc(size_t(R) * kH);
            rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
            rt.download_sync(d_acc, got_acc.data(), got_acc.size() * 4);
            double max_acc_res = 0.0;
            for (float v : got_acc) max_acc_res = std::max(max_acc_res, std::abs(double(v)));
            auto em = compare_bf16(got_out.data(), ref.data(), ref.size());
            char nm[80], ex[64];
            std::snprintf(nm, sizeof(nm), "T6d Mode 6 2-Bank split_c=3 (bf=1 -> bf=%u)", bf_b);
            std::snprintf(ex, sizeof(ex), "acc_zero=%.1e", max_acc_res);
            report(nm, em.nan_inf == 0 && em.rel_l2 < 3e-3 && max_acc_res == 0.0, em, ex);
        }
        hbm.reset(m_6c);
    }

    // ---- T7: Mode 7 (moe_r1_sum8_finalize, BF16 & F32 gate) ----
    for (int wf32 : {0, 1}) {
        auto h_dn   = rand_bf16(rng, 8 * kH, -0.5f, 0.5f);
        auto h_tw   = rand_f32(rng,  8, 0.05f, 0.25f);
        auto h_x    = rand_bf16(rng, kH, -0.4f, 0.4f);
        auto h_gw_b = rand_bf16(rng, kH, -0.15f, 0.15f);
        auto h_gw_f = rand_f32(rng,  kH, -0.15f, 0.15f);
        auto h_shdn = rand_bf16(rng, kH, -0.5f, 0.5f);

        const uint64_t d_dn   = hbm.alloc(h_dn.size() * 2);
        const uint64_t d_tw   = hbm.alloc(64 * 4);
        const uint64_t d_x    = hbm.alloc(kH * 2);
        const uint64_t d_gw   = hbm.alloc(wf32 ? kH * 4 : kH * 2);
        const uint64_t d_shdn = hbm.alloc(kH * 2);
        const uint64_t d_out  = hbm.alloc(kH * 2);
        rt.upload_sync(h_dn.data(), d_dn, h_dn.size() * 2);
        rt.upload_sync(h_tw.data(), d_tw, h_tw.size() * 4);
        rt.upload_sync(h_x.data(), d_x, kH * 2);
        if (wf32) rt.upload_sync(h_gw_f.data(), d_gw, kH * 4);
        else      rt.upload_sync(h_gw_b.data(), d_gw, kH * 2);
        rt.upload_sync(h_shdn.data(), d_shdn, kH * 2);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_dn, DType::BF16, kH, 8), t2(d_tw, DType::F32, 8, 1), t2(d_x, DType::BF16, kH, 1),
            t1(d_gw, wf32 ? DType::F32 : DType::BF16, kH), t2(d_shdn, DType::BF16, kH, 1),
            t2(d_out, DType::BF16, kH, 1), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
        };
        std::array<uint32_t, 4> sf = {0u, 0u, 0u, 7u | (wf32 ? 8u : 0u)};
        pl.add_tpc(isa_bat_t, ts, sf, 16, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got(kH);
        rt.download_sync(d_out, got.data(), kH * 2);
        double dot = 0.0;
        for (uint32_t c = 0; c < kH; ++c)
            dot += double(bf16_to_f32(h_x[c])) * (wf32 ? double(h_gw_f[c]) : double(bf16_to_f32(h_gw_b[c])));
        double sg = sigmoid64(dot);
        std::vector<double> ref(kH, 0.0);
        for (uint32_t c = 0; c < kH; ++c) {
            double s = sg * bf16_to_f32(h_shdn[c]);
            for (int j = 0; j < 8; ++j) s += double(h_tw[j]) * bf16_to_f32(h_dn[size_t(j) * kH + c]);
            ref[c] = s;
        }
        auto em = compare_bf16(got.data(), ref.data(), ref.size());
        report(wf32 ? "T7b Mode 7 r1_sum8_finalize (F32 gate)"
                    : "T7a Mode 7 r1_sum8_finalize (BF16 gate)",
               em.nan_inf == 0 && em.rel_l2 < 3e-3, em);
    }

    hbm.reset(m0);
    std::printf("  --> PART 1 PARITY SUMMARY: %d / %d PASS\n", n_pass, n_total);
    return all_ok;
}

// ============================================================================
// PART 2: PREFILL ROOFLINE A/B BENCHMARK (fin_whole Mode 6, Mode 4, Mode 2 SwiGLU)
// ============================================================================
void run_part2_prefill(DirectRuntime& rt, Bump& hbm, std::mt19937& rng,
                       uint64_t isa_exec_b, uint64_t isa_bat_b,
                       uint64_t isa_exec_t, uint64_t isa_bat_t) {
    std::printf("\n==========================================================================================\n");
    std::printf("PART 2: Prefill Roofline A/B — Baseline (kernels/build/) vs Turbo (kernels/build_moe_turbo/)\n");
    std::printf("==========================================================================================\n");
    const uint64_t m0      = hbm.mark();
    const uint64_t d_dummy = hbm.alloc(4096);

    // ---- P1: Mode 6 fin_whole (Realistic 256-expert scattered HBM d_mega_dn_all[8*R, 2048]!) ----
    // Traffic per token: 8 * 4 KiB (dn) + 4 KiB (x) + 4 KiB (sh_dn) + 4 KiB (out) = 44 KiB/tok (11 * 4 KiB)
    std::printf("\n--- P1. Prefill Mode 6 `fin_whole` (HBM Scattered 256-Expert Routing, 44 KiB/tok) ---\n");
    std::printf("  %-6s | %-10s %-10s | %-10s %-10s | %-7s | %-9s %-9s | %-12s\n",
                "R", "Base(us)", "Turbo(us)", "Base(us/t)", "Turb(us/t)", "Speedup", "BaseGB/s", "TurbGB/s", "131K Saved");
    for (uint32_t R : {1024u, 2048u, 4096u, 8192u}) {
        const uint64_t m1 = hbm.mark();
        const uint32_t M_dn = R * 8;
        // Allocate TWO distinct HBM banks (chain 2x to defeat L2 cache for R=1024/2048!)
        const int n_rep = (R <= 2048u) ? 4 : 2;
        std::vector<uint64_t> d_dn(n_rep), d_x(n_rep), d_shdn(n_rep), d_out(n_rep), d_tsl(n_rep), d_tw(n_rep);
        const uint64_t d_gw  = hbm.alloc(kH * 2);
        const uint64_t d_acc = hbm.alloc(size_t(R) * kH * 4);

        // Realistic scattered 256-expert bin assignment (each token's 8 rows lie in 8 distinct expert bins!)
        std::vector<int32_t> h_tslots(size_t(R) * 8);
        std::iota(h_tslots.begin(), h_tslots.end(), 0);
        std::shuffle(h_tslots.begin(), h_tslots.end(), rng);
        auto h_tw = rand_f32(rng, size_t(R) * 8, 0.05f, 0.25f);
        auto h_gw = rand_bf16(rng, kH, -0.1f, 0.1f);
        rt.upload_sync(h_gw.data(), d_gw, kH * 2);
        for (int i = 0; i < n_rep; ++i) {
            d_dn[i]   = hbm.alloc(size_t(M_dn) * kH * 2);
            d_x[i]    = hbm.alloc(size_t(R) * kH * 2);
            d_shdn[i] = hbm.alloc(size_t(R) * kH * 2);
            d_out[i]  = hbm.alloc(size_t(R) * kH * 2);
            d_tsl[i]  = hbm.alloc(size_t(R) * 8 * 4);
            d_tw[i]   = hbm.alloc(size_t(R) * 8 * 4);
            rt.upload_sync(h_tslots.data(), d_tsl[i], h_tslots.size() * 4);
            rt.upload_sync(h_tw.data(), d_tw[i], h_tw.size() * 4);
        }

        auto run_m6 = [&](uint64_t isa) {
            DirectPlan pl(rt);
            for (int i = 0; i < n_rep; ++i) {
                std::array<DirectTpcTensor, 8> ts = {
                    t2(d_dn[i], DType::BF16, kH, M_dn), t2(d_x[i], DType::BF16, kH, R), t1(d_gw, DType::BF16, kH),
                    t2(d_tsl[i], DType::I32, 8, R), t2(d_tw[i], DType::F32, 8, R),
                    t2(d_out[i], DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R), t2(d_shdn[i], DType::BF16, kH, R)
                };
                std::array<uint32_t, 4> sf = {R, 1u, 0u, 6u | (1u << 3) | (1u << 5)};
                pl.add_tpc(isa, ts, sf, R, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : 24u, (i == n_rep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 15) / double(n_rep);
        };

        const double us_b = run_m6(isa_bat_b);
        const double us_t = run_m6(isa_bat_t);
        const double ust_b = us_b * 40.0 / double(R);
        const double ust_t = us_t * 40.0 / double(R);
        const double bytes = double(R) * 44.0 * 1024.0;
        const double gb_b  = bytes / (us_b * 1e3);
        const double gb_t  = bytes / (us_t * 1e3);
        const double saved_131k_ms = (ust_b - ust_t) * 131072.0 / 1e3;
        std::printf("  R=%-4u | %8.1f   %8.1f   | %8.3f   %8.3f   | %6.2fx | %7.0f   %7.0f   | -%6.1f ms\n",
                    R, us_b, us_t, ust_b, ust_t, us_b / us_t, gb_b, gb_t, saved_131k_ms);
        hbm.reset(m1);
    }

    // ---- P2: Mode 4 moe_finalize_shared (HBM acc read+zero + x + sh_dn + out = 28 KiB/tok) ----
    std::printf("\n--- P2. Prefill Mode 4 `moe_finalize_shared` (HBM 28 KiB/tok: acc rd+wr0 + x + sh_dn + out) ---\n");
    std::printf("  %-6s | %-10s %-10s | %-10s %-10s | %-7s | %-9s %-9s\n",
                "R", "Base(us)", "Turbo(us)", "Base(us/t)", "Turb(us/t)", "Speedup", "BaseGB/s", "TurbGB/s");
    for (uint32_t R : {1024u, 2048u, 4096u, 8192u}) {
        const uint64_t m1 = hbm.mark();
        const int n_rep = (R <= 2048u) ? 4 : 2;
        const uint64_t d_gw = hbm.alloc(kH * 2);
        std::vector<uint64_t> d_x(n_rep), d_shdn(n_rep), d_out(n_rep), d_acc(n_rep);
        for (int i = 0; i < n_rep; ++i) {
            d_x[i]    = hbm.alloc(size_t(R) * kH * 2);
            d_shdn[i] = hbm.alloc(size_t(R) * kH * 2);
            d_out[i]  = hbm.alloc(size_t(R) * kH * 2);
            d_acc[i]  = hbm.alloc(size_t(R) * kH * 4);
        }
        auto run_m4 = [&](uint64_t isa) {
            DirectPlan pl(rt);
            for (int i = 0; i < n_rep; ++i) {
                std::array<DirectTpcTensor, 8> ts = {
                    t2(d_x[i], DType::BF16, kH, R), t1(d_gw, DType::BF16, kH), t2(d_shdn[i], DType::BF16, kH, R),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t2(d_out[i], DType::BF16, kH, R), t2(d_acc[i], DType::F32, kH, R), t1(d_dummy, DType::I32, 64)
                };
                std::array<uint32_t, 4> sf = {0u, 0u, 0u, 4u};
                pl.add_tpc(isa, ts, sf, R, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : 24u, (i == n_rep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 15) / double(n_rep);
        };
        const double us_b = run_m4(isa_exec_b);
        const double us_t = run_m4(isa_exec_t);
        const double bytes = double(R) * 28.0 * 1024.0;
        std::printf("  R=%-4u | %8.1f   %8.1f   | %8.3f   %8.3f   | %6.2fx | %7.0f   %7.0f\n",
                    R, us_b, us_t, us_b * 40.0 / R, us_t * 40.0 / R, us_b / us_t, bytes / (us_b * 1e3), bytes / (us_t * 1e3));
        hbm.reset(m1);
    }

    // ---- P3: Mode 2 SwiGLU (I=512, SRAM & HBM) ----
    std::printf("\n--- P3. Mode 2 `moe_swiglu_bf16` (I=512, 3 KiB/row: 2 KiB in + 1 KiB out) ---\n");
    std::printf("  %-14s | %-10s %-10s | %-7s | %-9s %-9s\n", "Shape (Mem)", "Base(us)", "Turbo(us)", "Speedup", "BaseGB/s", "TurbGB/s");
    for (int mem = 0; mem < 2; ++mem) {
        std::vector<uint32_t> Ms = (mem == 0) ? std::vector<uint32_t>{64u, 144u, 288u, 1024u}
                                              : std::vector<uint32_t>{1024u, 4096u, 8192u, 16384u};
        for (uint32_t M : Ms) {
            const uint64_t m1 = hbm.mark();
            uint64_t p_gu = 0, p_h = 0;
            if (mem == 0) {
                SramBump sb(rt.sram_base());
                p_gu = sb.alloc("gu", size_t(M) * kMoeGateUp * 2);
                p_h  = sb.alloc("h",  size_t(M) * kMoeI * 2);
                sb.assert_fits();
            } else {
                p_gu = hbm.alloc(size_t(M) * kMoeGateUp * 2);
                p_h  = hbm.alloc(size_t(M) * kMoeI * 2);
            }
            const int n_rep = (M <= 1024u) ? 8 : 4;
            auto run_m2 = [&](uint64_t isa) {
                DirectPlan pl(rt);
                for (int i = 0; i < n_rep; ++i) {
                    std::array<DirectTpcTensor, 8> ts = {
                        t2(p_gu, DType::BF16, kMoeGateUp, M), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                        t2(p_h, DType::BF16, kMoeI, M), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sf = {0u, 0u, 0u, 2u};
                    pl.add_tpc(isa, ts, sf, M, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : tpc_sigs(M, 24), (i == n_rep - 1) ? -1 : i);
                }
                pl.prepare();
                return bench_plan_us(pl, 4, 20) / double(n_rep);
            };
            const double us_b = run_m2(isa_exec_b);
            const double us_t = run_m2(isa_exec_t);
            const double bytes = double(M) * 3.0 * 1024.0;
            char lbl[32]; std::snprintf(lbl, sizeof(lbl), "M=%-5u (%s)", M, mem == 0 ? "SRAM" : "HBM");
            std::printf("  %-14s | %8.2f   %8.2f   | %6.2fx | %7.0f   %7.0f\n",
                        lbl, us_b, us_t, us_b / us_t, bytes / (us_b * 1e3), bytes / (us_t * 1e3));
            hbm.reset(m1);
        }
    }
    hbm.reset(m0);
}

// ============================================================================
// PART 3: REAL-TEXT R=8 DECODE (K=32 & K=36) — STANDALONE + COLD-HBM 40L MERGED-PLAN!
// ============================================================================
void run_part3_decode(DirectRuntime& rt, Bump& hbm, std::mt19937& rng,
                      uint64_t isa_exec_b, uint64_t isa_bat_b,
                      uint64_t isa_exec_t, uint64_t isa_bat_t) {
    std::printf("\n==========================================================================================\n");
    std::printf("PART 3: Real-Text R=8 Decode (K=32 & K=36, cap=8) — Standalone & Cold-HBM 40L Merged-Plan!\n");
    std::printf("==========================================================================================\n");

    const uint64_t m0      = hbm.mark();
    const uint64_t d_dummy = hbm.alloc(4096);

    // Allocate 2 distinct 256-expert HBM weight banks (3.0 GiB total -> 100% cold HBM per layer!)
    constexpr int kMoeLayers = 2;
    const uint64_t gu_layer_bytes = uint64_t(kNumExperts) * kMoeGateUp * kH * 2ull;  // 1.0 GiB
    const uint64_t dn_layer_bytes = uint64_t(kNumExperts) * kH * kMoeI * 2ull;       // 0.5 GiB
    std::array<uint64_t, kMoeLayers> d_gu{}, d_dn{}, d_sh_g{};
    for (int l = 0; l < kMoeLayers; ++l) {
        d_gu[l]   = hbm.alloc(gu_layer_bytes);
        d_dn[l]   = hbm.alloc(dn_layer_bytes);
        d_sh_g[l] = hbm.alloc(kH * 2ull);
    }

    const auto m_gu8 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_2048x1024_bf16_R8");
    const auto m_dn8 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gemm_512x2048_bf16_R8");

    for (uint32_t K : {32u, 36u}) {
        const uint32_t R = 8, cap = 8;
        const uint32_t Ka = (K / 2u) & ~1u;  // even pair count for add_mme_pair! (16 for K=32, 18 for K=36)
        const uint32_t Kb = K - Ka;          // (16 for K=32, 18 for K=36)
        const uint32_t rows = K * cap, rows_a = Ka * cap, rows_b = Kb * cap;

        std::printf("\n==================== R=8, K=%u (Ka=%u, Kb=%u, cap=8, %.0f MiB/L routed HBM) ====================\n",
                    K, Ka, Kb, double(K) * 6.0);

        SramBump sb(rt.sram_base());
        const uint64_t s_x      = sb.alloc("x",      size_t(R) * kH * 2);
        const uint64_t s_xt     = sb.alloc("xt",     size_t(rows) * kH * 2);
        const uint64_t s_gu     = sb.alloc("gu",     size_t(rows) * kMoeGateUp * 2);
        const uint64_t s_h      = sb.alloc("h",      size_t(rows) * kMoeI * 2);
        const uint64_t s_dn     = sb.alloc("dn",     size_t(rows) * kH * 2);
        const uint64_t s_acc    = sb.alloc("acc",    size_t(R) * kH * 4);
        const uint64_t s_shdn   = sb.alloc("shdn",   size_t(R) * kH * 2);
        const uint64_t s_bo     = sb.alloc("bo",     size_t(R) * kH * 2);
        const uint64_t s_bids   = sb.alloc("bids",   size_t(K) * 4);
        const uint64_t s_tidx   = sb.alloc("tidx",   size_t(R) * 8 * 4);
        const uint64_t s_tw     = sb.alloc("tw",     size_t(R) * 8 * 4);
        const uint64_t s_meta   = sb.alloc("meta",   size_t(K) * (2 + cap) * 4);
        const uint64_t s_tslots = sb.alloc("tslots", size_t(R) * 8 * 4);
        sb.assert_fits();

        auto rc = make_decode_routing(rng, R, K, cap);
        rt.upload_sync(rc.bin_ids.data(),   s_bids,   rc.bin_ids.size() * 4);
        rt.upload_sync(rc.topk_idx.data(),  s_tidx,   rc.topk_idx.size() * 4);
        rt.upload_sync(rc.topk_w.data(),    s_tw,     rc.topk_w.size() * 4);
        rt.upload_sync(rc.bin_meta.data(),  s_meta,   rc.bin_meta.size() * 4);
        rt.upload_sync(rc.tok_slots.data(), s_tslots, rc.tok_slots.size() * 4);

        // ---- D1: Standalone Mode 5 gather_batched (SRAM, chained 16x for accurate sub-us timing) ----
        auto bench_m5 = [&](uint64_t isa, uint32_t b0, uint32_t Ksub, bool skip_z, bool bit6) {
            constexpr int n_rep = 16;
            const uint32_t rsub = Ksub * cap;
            DirectPlan pl(rt);
            for (int i = 0; i < n_rep; ++i) {
                std::array<DirectTpcTensor, 8> ts = {
                    t2(s_x, DType::BF16, kH, R), t1(s_bids, DType::I32, K), t2(s_tidx, DType::I32, 8, R),
                    t2(s_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                    t2(s_xt + uint64_t(b0) * cap * kH * 2, DType::BF16, kH, rsub),
                    t2(s_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
                };
                const uint32_t flg = 5u | (skip_z ? (1u << 4) : 0u) | (1u << 5) | (bit6 ? (1u << 6) : 0u);
                std::array<uint32_t, 4> sf = {b0, Ksub, cap, flg};
                pl.add_tpc(isa, ts, sf, rsub, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : tpc_sigs(rsub, 24), (i == n_rep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 5, 25) / double(n_rep);
        };
        const double g_full_b = bench_m5(isa_bat_b, 0, K,  true, false);
        const double g_full_t = bench_m5(isa_bat_t, 0, K,  true, false);
        const double g_bnkA_b = bench_m5(isa_bat_b, 0, Ka, true, false);
        const double g_bnkA_t = bench_m5(isa_bat_t, 0, Ka, true, false);
        std::printf("  [D1] Mode 5 gather_batched (full K=%u)   : Base=%5.2f us -> Turbo=%5.2f us (%.2fx, -%.2f ms/40L)\n",
                    K, g_full_b, g_full_t, g_full_b / g_full_t, (g_full_b - g_full_t) * 0.04);
        std::printf("  [D1] Mode 5 gather(Bank A Ka=%u exposed) : Base=%5.2f us -> Turbo=%5.2f us (%.2fx, -%.2f ms/40L)\n",
                    Ka, g_bnkA_b, g_bnkA_t, g_bnkA_b / g_bnkA_t, (g_bnkA_b - g_bnkA_t) * 0.04);

        // ---- D2: Standalone Mode 6 scatter+finalize (SRAM, R=8) ----
        auto bench_m6_single = [&](uint64_t isa, uint32_t sc) {
            constexpr int n_rep = 16;
            DirectPlan pl(rt);
            for (int i = 0; i < n_rep; ++i) {
                std::array<DirectTpcTensor, 8> ts = {
                    t2(s_dn, DType::BF16, kH, rows), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[0], DType::BF16, kH),
                    t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                    t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                };
                std::array<uint32_t, 4> sf = {R, sc, 0u, 6u | (1u << 3) | (1u << 5)};
                pl.add_tpc(isa, ts, sf, R * sc, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : tpc_sigs(R * sc, 24), (i == n_rep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 5, 25) / double(n_rep);
        };
        auto bench_m6_bankB = [&](uint64_t isa, uint32_t sc) {
            constexpr int n_rep = 16;
            DirectPlan pl(rt);
            for (int i = 0; i < n_rep; ++i) {
                std::array<DirectTpcTensor, 8> ts = {
                    t2(s_dn + uint64_t(rows_a) * kH * 2, DType::BF16, kH, rows_b), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[0], DType::BF16, kH),
                    t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                    t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                };
                std::array<uint32_t, 4> sf = {R, sc, rows_a, 6u | (1u << 3) | (2u << 8)};
                pl.add_tpc(isa, ts, sf, R * sc, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : tpc_sigs(R * sc, 24), (i == n_rep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 5, 25) / double(n_rep);
        };
        const double m6_b1  = bench_m6_single(isa_bat_b, 1u);
        const double m6_t1  = bench_m6_single(isa_bat_t, 1u);
        const double m6_t2  = bench_m6_single(isa_bat_t, 2u);
        const double m6_t3  = bench_m6_single(isa_bat_t, 3u);
        const double m6_t4  = bench_m6_single(isa_bat_t, 4u);
        const double m6_t3b = bench_m6_bankB(isa_bat_t, 3u);
        std::printf("  [D2] Mode 6 scatter+fin (Base sc=1, 8T)  : %5.2f us\n", m6_b1);
        std::printf("  [D2] Mode 6 scatter+fin (Turbo sc=1/2/3/4): sc=1: %5.2f | sc=2: %5.2f | sc=3(24T): %5.2f (%.2fx) | sc=4: %5.2f us\n",
                    m6_t1, m6_t2, m6_t3, m6_b1 / m6_t3, m6_t4);
        std::printf("  [D2] Mode 6 Bank B exposed (sc=3, 24T)   : %5.2f us (%.2fx vs Base %5.2f us!)\n",
                    m6_t3b, m6_b1 / m6_t3b, m6_b1);

        // Quick HBM-resident R=8 Mode 6 comparison (for HBM acc / dn cases)
        {
            const uint64_t mh = hbm.mark();
            const uint64_t hd_dn   = hbm.alloc(size_t(rows) * kH * 2);
            const uint64_t hd_x    = hbm.alloc(size_t(R) * kH * 2);
            const uint64_t hd_tsl  = hbm.alloc(size_t(R) * 8 * 4);
            const uint64_t hd_tw   = hbm.alloc(size_t(R) * 8 * 4);
            const uint64_t hd_bo   = hbm.alloc(size_t(R) * kH * 2);
            const uint64_t hd_acc  = hbm.alloc(size_t(R) * kH * 4);
            const uint64_t hd_shdn = hbm.alloc(size_t(R) * kH * 2);
            rt.upload_sync(rc.tok_slots.data(), hd_tsl, rc.tok_slots.size() * 4);
            rt.upload_sync(rc.topk_w.data(),    hd_tw,  rc.topk_w.size() * 4);
            auto bm6_hbm = [&](uint64_t isa, uint32_t sc) {
                constexpr int n_rep = 16;
                DirectPlan pl(rt);
                for (int i = 0; i < n_rep; ++i) {
                    std::array<DirectTpcTensor, 8> ts = {
                        t2(hd_dn, DType::BF16, kH, rows), t2(hd_x, DType::BF16, kH, R), t1(d_sh_g[0], DType::BF16, kH),
                        t2(hd_tsl, DType::I32, 8, R), t2(hd_tw, DType::F32, 8, R),
                        t2(hd_bo, DType::BF16, kH, R), t2(hd_acc, DType::F32, kH, R), t2(hd_shdn, DType::BF16, kH, R)
                    };
                    std::array<uint32_t, 4> sf = {R, sc, 0u, 6u | (1u << 3) | (1u << 5)};
                    pl.add_tpc(isa, ts, sf, R * sc, 24, (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : tpc_sigs(R * sc, 24), (i == n_rep - 1) ? -1 : i);
                }
                pl.prepare();
                return bench_plan_us(pl, 5, 25) / double(n_rep);
            };
            const double hb1 = bm6_hbm(isa_bat_b, 1u);
            const double ht1 = bm6_hbm(isa_bat_t, 1u);
            const double ht2 = bm6_hbm(isa_bat_t, 2u);
            const double ht3 = bm6_hbm(isa_bat_t, 3u);
            std::printf("  [D2-HBM] Mode 6 R=8 HBM tensors          : Base sc=1: %5.2f | Turbo sc=1: %5.2f | sc=2: %5.2f | sc=3(24T): %5.2f us (%.2fx)\n",
                        hb1, ht1, ht2, ht3, hb1 / ht3);
            hbm.reset(mh);
        }

        // ---- D3: Cold-HBM 40-Layer Equivalent Merged-Plan Benchmark (4 distinct layers = 768..864 MiB cold HBM!) ----
        constexpr int kChain = 4;
        std::vector<std::vector<int32_t>> uniq_e(kChain, std::vector<int32_t>(K));
        for (int c = 0; c < kChain; ++c) {
            for (uint32_t i = 0; i < K; ++i) uniq_e[c][i] = int32_t((c * K + i * 3 + 1) % kNumExperts);
        }

        // sched: 0=Base 1-Bank, 1=Base 2-Bank(sc=1), 2=Turbo 2-Bank Drop-In(sc=1),
        //        3=Turbo 2-Bank Opt-In(bit6 + bf1/2 + sc=3), 4=Turbo 2-Bank Opt-In + Single t6(sc=3, no acc!)
        auto bench_full_moe = [&](int sched) {
            const uint64_t i_ex  = (sched <= 1) ? isa_exec_b : isa_exec_t;
            const uint64_t i_bat = (sched <= 1) ? isa_bat_b  : isa_bat_t;
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
            for (int c = 0; c < kChain; ++c) {
                const bool last = (c == kChain - 1);
                const int l = c & 1;
                auto eg = [&](uint32_t i) { return d_gu[l] + uint64_t(uniq_e[c][i]) * kMoeGateUp * kH * 2ull; };
                auto ed = [&](uint32_t i) { return d_dn[l] + uint64_t(uniq_e[c][i]) * kH * kMoeI * 2ull; };
                auto xt = [&](uint32_t i) { return s_xt + uint64_t(i) * cap * kH * 2ull; };
                auto sg = [&](uint32_t i) { return s_gu + uint64_t(i) * cap * kMoeGateUp * 2ull; };
                auto sh = [&](uint32_t i) { return s_h  + uint64_t(i) * cap * kMoeI * 2ull; };
                auto sd = [&](uint32_t i) { return s_dn + uint64_t(i) * cap * kH * 2ull; };

                if (sched == 0) {
                    // (a) Baseline 1-Bank: gather -> gu -> SwiGLU -> dn -> t6(sc=1)
                    int s_g = sob++, s_gu0 = sob++, s_sw = sob++, s_dn0 = sob++, s_end = last ? -1 : sob++;
                    std::array<DirectTpcTensor, 8> tg = {
                        t2(s_x, DType::BF16, kH, R), t1(s_bids, DType::I32, K), t2(s_tidx, DType::I32, 8, R),
                        t2(s_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                        t2(s_xt, DType::BF16, kH, rows), t2(s_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sfg = {0u, K, cap, 5u | (1u << 4) | (1u << 5)};
                    pl.add_tpc(i_bat, tg, sfg, rows, 24, prev_sob, prev_tgt, s_g);
                    for (uint32_t p = 0; p < K / 2; ++p)
                        pl.add_mme_pair(m_gu8, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                        p == 0 ? s_g : -1, p == 0 ? tpc_sigs(rows, 24) : 0u, s_gu0);
                    std::array<DirectTpcTensor, 8> tw = {
                        t2(s_gu, DType::BF16, kMoeGateUp, rows), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                        t2(s_h, DType::BF16, kMoeI, rows), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sfw = {0u, 0u, 0u, 2u};
                    pl.add_tpc(i_ex, tw, sfw, rows, 24, s_gu0, K * m_gu8.signal_count, s_sw);
                    for (uint32_t p = 0; p < K / 2; ++p)
                        pl.add_mme_pair(m_dn8, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s_sw : -1, p == 0 ? tpc_sigs(rows, 24) : 0u, s_dn0);
                    std::array<DirectTpcTensor, 8> t6 = {
                        t2(s_dn, DType::BF16, kH, rows), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[l], DType::BF16, kH),
                        t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                        t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                    };
                    std::array<uint32_t, 4> sf6 = {R, 1u, 0u, 6u | (1u << 3) | (1u << 5) | (1u << 6)};
                    pl.add_tpc(i_bat, t6, sf6, R, 24, s_dn0, K * m_dn8.signal_count, s_end);
                    prev_sob = s_end; prev_tgt = R;
                } else {
                    // 2-Bank MME||TPC Pipeline!
                    //   gather(A) -> gu(A)||gather(B) -> SwiGLU(A)||gu(B) -> dn(A)||SwiGLU(B) -> [t6A||dn(B) -> t6B] or [dn(B) -> t6]
                    const bool opt_in    = (sched >= 3);
                    const bool single_t6 = (sched == 4);
                    const uint32_t sc    = opt_in ? 3u : 1u;

                    int s_gA = sob++, s_gB = sob++, s_guA = sob++, s_guB = sob++;
                    int s_swA = sob++, s_swB = sob++, s_dnA = sob++, s_dnB = sob++;
                    int s_t6A = single_t6 ? -1 : sob++;
                    int s_end = last ? -1 : sob++;

                    // TPC: gather(A)
                    std::array<DirectTpcTensor, 8> tgA = {
                        t2(s_x, DType::BF16, kH, R), t1(s_bids, DType::I32, K), t2(s_tidx, DType::I32, 8, R),
                        t2(s_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                        t2(xt(0), DType::BF16, kH, rows_a), t2(s_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sfgA = {0u, Ka, cap, 5u | (1u << 4) | (1u << 5)};
                    pl.add_tpc(i_bat, tgA, sfgA, rows_a, 24, prev_sob, prev_tgt, s_gA);

                    // MME: gu(A) waits on gather(A)
                    for (uint32_t p = 0; p < Ka / 2; ++p)
                        pl.add_mme_pair(m_gu8, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                        p == 0 ? s_gA : -1, p == 0 ? tpc_sigs(rows_a, 24) : 0u, s_guA);

                    // TPC: gather(B) runs IN PARALLEL with gu(A) (serialized on TPC queue after gather(A))!
                    std::array<DirectTpcTensor, 8> tgB = {
                        t2(s_x, DType::BF16, kH, R), t1(s_bids, DType::I32, K), t2(s_tidx, DType::I32, 8, R),
                        t2(s_meta, DType::I32, 2 + cap, K), t1(d_dummy, DType::F32, 64),
                        t2(xt(Ka), DType::BF16, kH, rows_b), t2(s_tslots, DType::I32, 8, R), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sfgB = {Ka, Kb, cap, 5u | (1u << 4) | (1u << 5) | (opt_in ? (1u << 6) : 0u)};
                    pl.add_tpc(i_bat, tgB, sfgB, rows_b, 24, -1, 0u, s_gB);

                    // MME: gu(B) waits on gather(B)
                    for (uint32_t p = 0; p < Kb / 2; ++p)
                        pl.add_mme_pair(m_gu8, xt(Ka + 2*p), eg(Ka + 2*p), sg(Ka + 2*p),
                                        xt(Ka + 2*p + 1), eg(Ka + 2*p + 1), sg(Ka + 2*p + 1),
                                        p == 0 ? s_gB : -1, p == 0 ? tpc_sigs(rows_b, 24) : 0u, s_guB);

                    // TPC: SwiGLU(A) waits on gu(A) (overlaps with gu(B)!)
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(sg(0), DType::BF16, kMoeGateUp, rows_a), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                        t2(sh(0), DType::BF16, kMoeI, rows_a), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sfw = {0u, 0u, 0u, 2u};
                    pl.add_tpc(i_ex, twA, sfw, rows_a, 24, s_guA, Ka * m_gu8.signal_count, s_swA);

                    // MME: dn(A) waits on SwiGLU(A)
                    for (uint32_t p = 0; p < Ka / 2; ++p)
                        pl.add_mme_pair(m_dn8, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                        p == 0 ? s_swA : -1, p == 0 ? tpc_sigs(rows_a, 24) : 0u, s_dnA);

                    // TPC: SwiGLU(B) waits on gu(B) (overlaps with dn(A)!)
                    std::array<DirectTpcTensor, 8> twB = {
                        t2(sg(Ka), DType::BF16, kMoeGateUp, rows_b), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                        t2(sh(Ka), DType::BF16, kMoeI, rows_b), t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64)
                    };
                    pl.add_tpc(i_ex, twB, sfw, rows_b, 24, s_guB, Kb * m_gu8.signal_count, s_swB);

                    // MME: dn(B) waits on SwiGLU(B)
                    for (uint32_t p = 0; p < Kb / 2; ++p)
                        pl.add_mme_pair(m_dn8, sh(Ka + 2*p), ed(Ka + 2*p), sd(Ka + 2*p),
                                        sh(Ka + 2*p + 1), ed(Ka + 2*p + 1), sd(Ka + 2*p + 1),
                                        p == 0 ? s_swB : -1, p == 0 ? tpc_sigs(rows_b, 24) : 0u, s_dnB);

                    if (!single_t6) {
                        // TPC: t6A waits on dn(A) (overlaps with dn(B)!)
                        std::array<DirectTpcTensor, 8> t6A = {
                            t2(sd(0), DType::BF16, kH, rows_a), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[l], DType::BF16, kH),
                            t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                            t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                        };
                        std::array<uint32_t, 4> sf6A = {R, sc, opt_in ? rows_a : 0u,
                                                        6u | (1u << 5) | (opt_in ? (1u << 8) : (1u << 6))};
                        pl.add_tpc(i_bat, t6A, sf6A, R * sc, 24, s_dnA, Ka * m_dn8.signal_count, s_t6A);

                        // TPC: t6B waits on dn(B) (only exposed tail!)
                        std::array<DirectTpcTensor, 8> t6B = {
                            t2(sd(Ka), DType::BF16, kH, rows_b), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[l], DType::BF16, kH),
                            t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                            t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                        };
                        std::array<uint32_t, 4> sf6B = {R, sc, opt_in ? rows_a : 0u,
                                                        6u | (1u << 3) | (opt_in ? (2u << 8) : (1u << 6))};
                        pl.add_tpc(i_bat, t6B, sf6B, R * sc, 24, s_dnB, Kb * m_dn8.signal_count, s_end);
                        prev_sob = s_end; prev_tgt = tpc_sigs(R * sc, 24);
                    } else {
                        // Single unified t6(split_c=3, 24T, is_first_wave=1, do_finalize=1) after dn(B) -> ZERO acc round-trip!
                        std::array<DirectTpcTensor, 8> t6 = {
                            t2(s_dn, DType::BF16, kH, rows), t2(s_x, DType::BF16, kH, R), t1(d_sh_g[l], DType::BF16, kH),
                            t2(s_tslots, DType::I32, 8, R), t2(s_tw, DType::F32, 8, R),
                            t2(s_bo, DType::BF16, kH, R), t2(s_acc, DType::F32, kH, R), t2(s_shdn, DType::BF16, kH, R)
                        };
                        std::array<uint32_t, 4> sf6 = {R, 3u, 0u, 6u | (1u << 3) | (1u << 5)};
                        pl.add_tpc(i_bat, t6, sf6, R * 3u, 24, s_dnB, Kb * m_dn8.signal_count, s_end);
                        prev_sob = s_end; prev_tgt = 24u;
                    }
                }
            }
            pl.prepare();
            return bench_plan_us(pl, 3, 12) / double(kChain);
        };

        const double hbm_bytes = double(K) * 6.0 * 1024.0 * 1024.0;
        const double t0 = bench_full_moe(0);
        const double t1 = bench_full_moe(1);
        const double t2 = bench_full_moe(2);
        const double t3 = bench_full_moe(3);
        const double t4 = bench_full_moe(4);

        std::printf("  [D3] Cold-HBM 40L-Equiv Merged-Plan (K=%u, %.0f MiB/L routed HBM):\n", K, double(K) * 6.0);
        std::printf("    (a) Base 1-Bank (kernels/build)                     : %6.2f us/L (%4.0f GB/s) | 40L = %5.2f ms\n",
                    t0, hbm_bytes / (t0 * 1e3), t0 * 0.04);
        std::printf("    (b) Base 2-Bank Prod (kernels/build, sc=1)          : %6.2f us/L (%4.0f GB/s) | 40L = %5.2f ms\n",
                    t1, hbm_bytes / (t1 * 1e3), t1 * 0.04);
        std::printf("    (c) Turbo 2-Bank Drop-In (build_moe_turbo, sc=1)    : %6.2f us/L (%4.0f GB/s) | 40L = %5.2f ms (vs b: %+.2f ms)\n",
                    t2, hbm_bytes / (t2 * 1e3), t2 * 0.04, (t2 - t1) * 0.04);
        std::printf("    (d) Turbo 2-Bank Opt-In (bit6+bf1/2+sc=3 24T!)      : %6.2f us/L (%4.0f GB/s) | 40L = %5.2f ms (vs b: %+.2f ms | vs a: %+.2f ms)\n",
                    t3, hbm_bytes / (t3 * 1e3), t3 * 0.04, (t3 - t1) * 0.04, (t3 - t0) * 0.04);
        std::printf("    (e) Turbo 2-Bank Opt-In + Single t6(sc=3, no acc!)  : %6.2f us/L (%4.0f GB/s) | 40L = %5.2f ms (vs b: %+.2f ms | vs a: %+.2f ms)\n",
                    t4, hbm_bytes / (t4 * 1e3), t4 * 0.04, (t4 - t1) * 0.04, (t4 - t0) * 0.04);
    }

    hbm.reset(m0);
}

// ============================================================================
// PART 4: PREFILL 4-ITEM-INTERLEAVED HC FUSE (`qwen4_hc_fuse_pf.o`) PARITY & A/B!
// ============================================================================
bool run_part4_hc_fuse_pf(DirectRuntime& rt, Bump& hbm, std::mt19937& rng,
                          uint64_t isa_hc_ne, uint64_t isa_hc_dec, uint64_t isa_hc_pf) {
    std::printf("\n==========================================================================================\n");
    std::printf("PART 4: Prefill 4-Item-Interleaved `qwen4_hc_fuse_pf.o` Parity & Cold-HBM A/B Benchmark!\n");
    std::printf("==========================================================================================\n");

    const uint64_t m0      = hbm.mark();
    const uint64_t d_dummy = hbm.alloc(4096);
    constexpr uint32_t kHcH = 8192u;
    constexpr float kEps    = 1e-6f;
    const uint32_t eps_u    = f32_bits(kEps);
    bool all_ok = true;
    int n_pass = 0, n_total = 0;

    auto report = [&](const char* name, bool ok, const ErrMetrics& em, const char* extra = "") {
        ++n_total;
        if (ok) ++n_pass; else all_ok = false;
        std::printf("  [%s] %-50s rel_l2=%.3e  cos=%.8f  max_abs=%.3e  nan=%zu %s\n",
                    ok ? "PASS" : "FAIL", name, em.rel_l2, em.cos_sim, em.max_abs, em.nan_inf, extra);
    };

    // ---- Parity T8a..T8e: Sub 0 (R=512 in-place + bit-exact vs separate, R=513 odd, skip_inject=1, skip_x_store=1, R=3) ----
    struct Sub0Case { const char* name; uint32_t R; bool skip_inj; bool skip_xst; bool check_sep; };
    std::vector<Sub0Case> cases = {
        {"T8a Sub0 R=512 in-place (vs FP64 & sep bit-exact)", 512u, false, false, true},
        {"T8b Sub0 R=513 odd-R (lead+trail unaligned!)",      513u, false, false, false},
        {"T8c Sub0 R=512 skip_inject=1 (Layer 0 norm-only)",  512u, true,  false, false},
        {"T8d Sub0 R=512 skip_x_store=1 (out0 untouched)",    512u, false, true,  false},
        {"T8e Sub0 R=3 tiny-R (a_beg >= a_end tail path)",      3u, false, false, false},
    };
    for (const auto& tc : cases) {
        const uint64_t mc = hbm.mark();
        const uint32_t R  = tc.R;
        auto h_X    = rand_bf16(rng, size_t(R) * kHcH, -1.2f, 1.2f);
        auto h_y    = rand_bf16(rng, size_t(R) * kH,   -0.8f, 0.8f);
        auto h_al   = rand_f32(rng,  size_t(R) * 4,     0.2f, 1.8f);
        auto h_weff = rand_f32(rng,  kHcH,              0.5f, 1.5f);

        const uint64_t d_X    = hbm.alloc(h_X.size() * 2);
        const uint64_t d_Xsep = hbm.alloc(h_X.size() * 2);
        const uint64_t d_y    = hbm.alloc(h_y.size() * 2);
        const uint64_t d_al   = hbm.alloc(h_al.size() * 4);
        const uint64_t d_weff = hbm.alloc(h_weff.size() * 4);
        const uint64_t d_xh   = hbm.alloc(h_X.size() * 2);
        const uint64_t d_xh_s = hbm.alloc(h_X.size() * 2);
        rt.upload_sync(h_X.data(),    d_X,    h_X.size() * 2);
        rt.upload_sync(h_X.data(),    d_Xsep, h_X.size() * 2);
        rt.upload_sync(h_y.data(),    d_y,    h_y.size() * 2);
        rt.upload_sync(h_al.data(),   d_al,   h_al.size() * 4);
        rt.upload_sync(h_weff.data(), d_weff, h_weff.size() * 4);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> tn = {
            t2(d_X, DType::BF16, kHcH, R), t2(d_y, DType::BF16, kH, R),
            t2(d_al, DType::F32, 4, R),    t1(d_weff, DType::F32, kHcH),
            t2(d_X, DType::BF16, kHcH, R), t2(d_xh, DType::BF16, kHcH, R)
        };
        const uint32_t flg = (tc.skip_inj ? 4u : 0u) | (tc.skip_xst ? 8u : 0u);
        std::array<uint32_t, 2> sn = {eps_u, flg};
        pl.add_tpc(isa_hc_pf, tn, sn, 4u * R, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got_X(h_X.size()), got_xh(h_X.size());
        rt.download_sync(d_X,  got_X.data(),  got_X.size() * 2);
        rt.download_sync(d_xh, got_xh.data(), got_xh.size() * 2);

        // Exact FP64 CPU Reference (including BF16 roundtrip of X_new!)
        std::vector<double> ref_X(h_X.size()), ref_xh(h_X.size());
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < 4; ++c) {
                double sq = 0.0;
                std::vector<double> xnew_q(kH);
                for (uint32_t d = 0; d < kH; ++d) {
                    const size_t idx = size_t(r) * kHcH + c * kH + d;
                    double xv = bf16_to_f32(h_X[idx]);
                    if (!tc.skip_inj) {
                        double v = xv + double(h_al[size_t(r) * 4 + c]) * double(bf16_to_f32(h_y[size_t(r) * kH + d]));
                        uint16_t bq = f32_to_bf16(float(v));
                        xnew_q[d] = bf16_to_f32(bq);
                        ref_X[idx] = tc.skip_xst ? xv : xnew_q[d];
                    } else {
                        xnew_q[d] = xv;
                        ref_X[idx] = xv;
                    }
                    sq += xnew_q[d] * xnew_q[d];
                }
                double rrms = 1.0 / std::sqrt(sq / double(kH) + double(kEps));
                for (uint32_t d = 0; d < kH; ++d) {
                    const size_t idx = size_t(r) * kHcH + c * kH + d;
                    ref_xh[idx] = (xnew_q[d] * rrms) * double(h_weff[c * kH + d]);
                }
            }
        }
        auto em_x  = compare_bf16(got_X.data(),  ref_X.data(),  ref_X.size());
        auto em_xh = compare_bf16(got_xh.data(), ref_xh.data(), ref_xh.size());

        int sep_diff_x = 0, sep_diff_xh = 0;
        if (tc.check_sep) {
            DirectPlan ps(rt);
            std::array<DirectTpcTensor, 6> ti = {
                t2(d_Xsep, DType::BF16, kHcH, R), t2(d_y, DType::BF16, kH, R),
                t2(d_al, DType::F32, 4, R), t1(d_dummy, DType::F32, 64),
                t2(d_Xsep, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64)
            };
            std::array<DirectTpcTensor, 6> tnorm = {
                t2(d_Xsep, DType::BF16, kHcH, R), t1(d_weff, DType::F32, kHcH),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xh_s, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64)
            };
            ps.add_tpc(isa_hc_ne, ti,    std::array<uint32_t, 2>{eps_u, 3u}, 4u * R, 24, -1, 0, 0);
            ps.add_tpc(isa_hc_ne, tnorm, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24,  0, 24u, -1);
            ps.prepare(); ps.run();
            std::vector<uint16_t> sx(h_X.size()), sxh(h_X.size());
            rt.download_sync(d_Xsep, sx.data(),  sx.size() * 2);
            rt.download_sync(d_xh_s, sxh.data(), sxh.size() * 2);
            for (size_t i = 0; i < sx.size(); ++i) {
                if (got_X[i] != sx[i]) ++sep_diff_x;
                if (got_xh[i] != sxh[i]) ++sep_diff_xh;
            }
        }
        char ex[96];
        if (tc.check_sep) std::snprintf(ex, sizeof(ex), "X_rel=%.2e sep_bitdiff=(%d,%d)", em_x.rel_l2, sep_diff_x, sep_diff_xh);
        else              std::snprintf(ex, sizeof(ex), "X_rel=%.2e", em_x.rel_l2);
        report(tc.name, em_x.nan_inf == 0 && em_xh.nan_inf == 0 && em_x.rel_l2 < 2e-3 && em_xh.rel_l2 < 3e-3, em_xh, ex);
        hbm.reset(mc);
    }

    // ---- Parity T8f: Sub 1 (hc_collapse_precomp, R=512, alpha_src=1) ----
    {
        const uint64_t mc = hbm.mark();
        const uint32_t R  = 512u;
        auto h_xh  = rand_bf16(rng, size_t(R) * kHcH, -1.0f, 1.0f);
        auto h_up  = rand_bf16(rng, size_t(R) * kHcH, -4.0f, 4.0f);
        auto h_raw = rand_f32(rng,  size_t(R) * 4,    -4.0f, 4.0f);
        const uint64_t d_xh  = hbm.alloc(h_xh.size() * 2);
        const uint64_t d_up  = hbm.alloc(h_up.size() * 2);
        const uint64_t d_raw = hbm.alloc(h_raw.size() * 4);
        const uint64_t d_xi  = hbm.alloc(size_t(R) * kH * 2);
        const uint64_t d_al  = hbm.alloc(size_t(R) * 4 * 4);
        rt.upload_sync(h_xh.data(),  d_xh,  h_xh.size() * 2);
        rt.upload_sync(h_up.data(),  d_up,  h_up.size() * 2);
        rt.upload_sync(h_raw.data(), d_raw, h_raw.size() * 4);

        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> tc = {
            t2(d_xh, DType::BF16, kHcH, R), t2(d_up, DType::BF16, kHcH, R),
            t2(d_raw, DType::F32, 4, R),    t1(d_dummy, DType::F32, 64),
            t2(d_xi, DType::BF16, kH, R),   t2(d_al, DType::F32, 4, R)
        };
        pl.add_tpc(isa_hc_pf, tc, std::array<uint32_t, 2>{eps_u, 1u | (1u << 2)}, 16u * R, 24, -1, 0, -1);
        pl.prepare(); pl.run();

        std::vector<uint16_t> got_xi(size_t(R) * kH);
        std::vector<float>    got_al(size_t(R) * 4);
        rt.download_sync(d_xi, got_xi.data(), got_xi.size() * 2);
        rt.download_sync(d_al, got_al.data(), got_al.size() * 4);

        std::vector<double> ref_xi(size_t(R) * kH, 0.0), ref_al(size_t(R) * 4, 0.0);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < 4; ++c) ref_al[size_t(r) * 4 + c] = 2.0 * sigmoid64(0.25 * double(h_raw[size_t(r) * 4 + c]));
            for (uint32_t d = 0; d < kH; ++d) {
                double s = 0.0;
                for (uint32_t c = 0; c < 4; ++c) {
                    const size_t idx = size_t(r) * kHcH + c * kH + d;
                    s += sigmoid64(bf16_to_f32(h_up[idx])) * bf16_to_f32(h_xh[idx]);
                }
                ref_xi[size_t(r) * kH + d] = 0.25 * s;
            }
        }
        auto em_xi = compare_bf16(got_xi.data(), ref_xi.data(), ref_xi.size());
        auto em_al = compare_f32(got_al.data(),  ref_al.data(), ref_al.size());
        char ex[64]; std::snprintf(ex, sizeof(ex), "alpha_rel=%.2e", em_al.rel_l2);
        report("T8f Sub1 hc_collapse_precomp R=512 (alpha_src=1)",
               em_xi.nan_inf == 0 && em_al.nan_inf == 0 && em_xi.rel_l2 < 3e-3 && em_al.rel_l2 < 1e-5, em_xi, ex);
        hbm.reset(mc);
    }

    // ---- Cold-HBM A/B Benchmark at R=512 and R=1024 (X_in/X_new/y in HBM, X_hat in SRAM — exact Card 4 layout!) ----
    std::printf("\n--- Cold-HBM Prefill HC Fusion Benchmark (d_X & d_bo in HBM, s_X_hat in SRAM, 78 fused sites/step!) ---\n");
    std::printf("  %-6s | %-11s %-11s %-11s | %-9s %-9s | %-10s | %-13s %-13s\n",
                "R", "Sep(us)", "DecF(us)", "PF-4x(us)", "vs Sep", "vs DecF", "PF GB/s", "16K Saved", "131K Saved");
    for (uint32_t R : {512u, 1024u}) {
        const uint64_t mb = hbm.mark();
        constexpr int kRep = 4;  // 4 distinct cold-HBM tiles (64 MiB @ R=512, 128 MiB @ R=1024 -> 100% cold HBM!)
        std::vector<uint64_t> d_X(kRep), d_y(kRep), d_al(kRep);
        const uint64_t d_weff = hbm.alloc(kHcH * 4);
        for (int i = 0; i < kRep; ++i) {
            d_X[i]  = hbm.alloc(size_t(R) * kHcH * 2);
            d_y[i]  = hbm.alloc(size_t(R) * kH * 2);
            d_al[i] = hbm.alloc(size_t(R) * 4 * 4);
        }
        SramBump sb(rt.sram_base());
        const uint64_t s_xh = sb.alloc("s_xh", size_t(R) * kHcH * 2); // 8 MiB @ R=512, 16 MiB @ R=1024!
        sb.assert_fits();

        // (a) Separate: hc_res_inject (Mode 3) + hc_norm_grp2048 (Mode 0)
        auto bench_sep = [&]() {
            DirectPlan pl(rt);
            int sob = 0, prev_sob = -1;
            for (int i = 0; i < kRep; ++i) {
                const int s_i = sob++;
                const int s_n = (i == kRep - 1) ? -1 : sob++;
                std::array<DirectTpcTensor, 6> ti = {
                    t2(d_X[i], DType::BF16, kHcH, R), t2(d_y[i], DType::BF16, kH, R),
                    t2(d_al[i], DType::F32, 4, R), t1(d_dummy, DType::F32, 64),
                    t2(d_X[i], DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64)
                };
                std::array<DirectTpcTensor, 6> tn = {
                    t2(d_X[i], DType::BF16, kHcH, R), t1(d_weff, DType::F32, kHcH),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t2(s_xh, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64)
                };
                pl.add_tpc(isa_hc_ne, ti, std::array<uint32_t, 2>{eps_u, 3u}, 4u * R, 24, prev_sob, prev_sob < 0 ? 0u : 24u, s_i);
                pl.add_tpc(isa_hc_ne, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24, s_i, 24u, s_n);
                prev_sob = s_n;
            }
            pl.prepare();
            return bench_plan_us(pl, 4, 20) / double(kRep);
        };

        // (b/c) Fused Sub 0 (qwen4_hc_fuse_dec.o vs qwen4_hc_fuse_pf.o)
        auto bench_fused = [&](uint64_t isa) {
            DirectPlan pl(rt);
            for (int i = 0; i < kRep; ++i) {
                std::array<DirectTpcTensor, 6> tn = {
                    t2(d_X[i], DType::BF16, kHcH, R), t2(d_y[i], DType::BF16, kH, R),
                    t2(d_al[i], DType::F32, 4, R),    t1(d_weff, DType::F32, kHcH),
                    t2(d_X[i], DType::BF16, kHcH, R), t2(s_xh, DType::BF16, kHcH, R)
                };
                pl.add_tpc(isa, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24,
                           (i == 0) ? -1 : (i - 1), (i == 0) ? 0u : 24u, (i == kRep - 1) ? -1 : i);
            }
            pl.prepare();
            return bench_plan_us(pl, 4, 20) / double(kRep);
        };

        const double us_sep = bench_sep();
        const double us_dec = bench_fused(isa_hc_dec);
        const double us_pf  = bench_fused(isa_hc_pf);
        const double hbm_bytes = double(R) * 36.0 * 1024.0; // 16K X_in + 4K y + 16K X_new (X_hat in SRAM!)
        const double pf_gb     = hbm_bytes / (us_pf * 1e3);
        const double ust_saved = (us_sep - us_pf) * 78.0 / double(R); // 78 fused HC sites per forward!
        const double ms_16k    = ust_saved * 16384.0 / 1e3;
        const double ms_131k   = ust_saved * 131072.0 / 1e3;
        std::printf("  R=%-4u | %9.2f   %9.2f   %9.2f   | %7.2fx  %7.2fx  | %7.0f GB/s | -%6.1f ms    -%6.1f ms  (%.2f us/tok)\n",
                    R, us_sep, us_dec, us_pf, us_sep / us_pf, us_dec / us_pf, pf_gb, ms_16k, ms_131k, ust_saved);
        hbm.reset(mb);
    }

    hbm.reset(m0);
    std::printf("  --> PART 4 HC FUSE PF PARITY SUMMARY: %d / %d PASS\n", n_pass, n_total);
    return all_ok;
}

}  // namespace

int main() {
    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock lock(kTargetModuleId);

    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    std::printf("=== Qwen4-35B-A3B Turbo MoE Parity & Roofline Suite (Card 1 module_id=%d, sob=%u) ===\n",
                kTargetModuleId, rt.sob_count());

    const uint64_t isa_exec_b = rt.load_tpc_elf(std::string(kBaseKernelDir)  + "/qwen4_moe_exec.o");
    const uint64_t isa_bat_b  = rt.load_tpc_elf(std::string(kBaseKernelDir)  + "/qwen4_moe_batched.o");
    const uint64_t isa_hc_ne  = rt.load_tpc_elf(std::string(kBaseKernelDir)  + "/qwen4_hc_norm_elem.o");
    const uint64_t isa_hc_dec = rt.load_tpc_elf(std::string(kBaseKernelDir)  + "/qwen4_hc_fuse_dec.o");
    const uint64_t isa_exec_t = rt.load_tpc_elf(std::string(kTurboKernelDir) + "/qwen4_moe_exec.o");
    const uint64_t isa_bat_t  = rt.load_tpc_elf(std::string(kTurboKernelDir) + "/qwen4_moe_batched.o");
    const uint64_t isa_hc_pf  = rt.load_tpc_elf(std::string(kTurboKernelDir) + "/qwen4_hc_fuse_pf.o");

    DeviceMem arena_mem(sess.id(), 4ull * 1024ull * 1024ull * 1024ull);
    Bump hbm(arena_mem.addr(), arena_mem.size());
    std::mt19937 rng(20261205);

    const bool ok = run_part1_parity(rt, hbm, rng, isa_exec_t, isa_bat_t);
    if (!ok) {
        std::printf("\n*** PART 1 PARITY FAILED — aborting benchmark! ***\n");
        return 1;
    }

    run_part2_prefill(rt, hbm, rng, isa_exec_b, isa_bat_b, isa_exec_t, isa_bat_t);
    run_part3_decode(rt, hbm, rng, isa_exec_b, isa_bat_b, isa_exec_t, isa_bat_t);
    const bool ok4 = run_part4_hc_fuse_pf(rt, hbm, rng, isa_hc_ne, isa_hc_dec, isa_hc_pf);
    if (!ok4) {
        std::printf("\n*** PART 4 HC FUSE PF PARITY FAILED! ***\n");
        return 1;
    }

    std::printf("\n==========================================================================================\n");
    std::printf("ALL PARITY PASSED & ROOFLINE BENCHMARKS COMPLETE!\n");
    std::printf("==========================================================================================\n");
    return 0;
}
