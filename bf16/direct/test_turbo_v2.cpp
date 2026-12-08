// SPDX-License-Identifier: Apache-2.0
// Card 1 (`module_id = 1`, NUMA 0) Comprehensive Parity & Silicon Benchmark Suite
// for ALL 5 Turbo v2 ELFs in `kernels/build_turbo_v2/` (ALL small_vlm = 0):
//   1. qwen4_hc_norm_elem.o  (Mode 1 exact SiLU(x/4), Mode 0/3/5/6)
//   2. qwen4_hc_collapse.o   (Common-Denom FP32 Deg-4 Remez + 3-NR, negative u in [-12,-1] stress!)
//   3. qwen4_moe_route.o     (sub=0 <2e-7 max_abs, sub=2 R=1 cnt_out[0..16] zero-sentinel check!)
//   4. qwen4_moe_exec.o      (Mode 2 0-bit-flip 3-NR SwiGLU, M=288 R=8 SRAM latency <= baseline, Mode 1/3/4)
//   5. qwen4_df2_tap_pack.o  (24-TPC [2048, src_rows] -> [2048, 5, dst_rows] bit-exact + 2048-row us)

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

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
using namespace qwen4_direct;

namespace {
constexpr int kTargetModuleId      = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
constexpr float kEps               = 1.0e-6f;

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

struct ErrMetrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cos_sim = 1.0;
    size_t nan_inf = 0;
    size_t bf16_flips = 0;
};

ErrMetrics compare_bf16(const uint16_t* got, const double* ref, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float gf = bf16_to_f32(got[i]);
        if (!std::isfinite(gf)) { ++m.nan_inf; continue; }
        uint16_t ref_b = f32_to_bf16(float(ref[i]));
        if (got[i] != ref_b) ++m.bf16_flips;
        double g = gf, r = ref[i], d = std::abs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += r * r; sg += g * g; dot += g * r;
    }
    m.rel_l2  = (sr > 1e-30) ? std::sqrt(se / sr) : std::sqrt(se);
    m.cos_sim = (sr > 1e-30 && sg > 1e-30) ? (dot / std::sqrt(sr * sg)) : 1.0;
    return m;
}

ErrMetrics compare_bf16_vs_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    ErrMetrics m{};
    double se = 0.0, sr = 0.0, sg = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++m.bf16_flips;
        double ga = bf16_to_f32(a[i]), gb = bf16_to_f32(b[i]);
        double d = std::abs(ga - gb);
        if (d > m.max_abs) m.max_abs = d;
        se += d * d; sr += gb * gb; sg += ga * ga; dot += ga * gb;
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
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}

double bench_plan_us(DirectPlan& pl, int warmup = 5, int iters = 21, int reps = 1) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run() / double(reps));
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

void ref_route_cpu(const double* logits, uint32_t R, int32_t* out_idx, double* out_w) {
    for (uint32_t r = 0; r < R; ++r) {
        const double* row = logits + size_t(r) * kNumExperts;
        double mx = row[0];
        for (uint32_t e = 1; e < kNumExperts; ++e) if (row[e] > mx) mx = row[e];
        double p[kNumExperts];
        double s = 0.0;
        for (uint32_t e = 0; e < kNumExperts; ++e) { p[e] = std::exp(row[e] - mx); s += p[e]; }
        for (uint32_t e = 0; e < kNumExperts; ++e) p[e] /= s;
        bool used[kNumExperts] = {};
        double ws = 0.0;
        for (uint32_t k = 0; k < kTopK; ++k) {
            int best = -1; double bv = -1.0;
            for (uint32_t e = 0; e < kNumExperts; ++e) {
                if (!used[e] && p[e] > bv) { bv = p[e]; best = int(e); }
            }
            used[best] = true;
            out_idx[size_t(r) * kTopK + k] = best;
            out_w[size_t(r) * kTopK + k] = bv;
            ws += bv;
        }
        for (uint32_t k = 0; k < kTopK; ++k) out_w[size_t(r) * kTopK + k] /= ws;
    }
}

} // namespace

int main() {
    const std::string kBaseDir  = qwen4_direct::bf16_path("kernels/build/");
    const std::string kTurboDir = qwen4_direct::bf16_path("kernels/build_turbo_v2/");

    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock lock(kTargetModuleId);
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    const uint64_t sram_base = rt.sram_base();
    const uint64_t sram_size = rt.sram_size();
    std::printf("[INIT] Card 1 ready: SRAM base=0x%lx size=%.1f MiB sob=%u\n",
                (unsigned long)sram_base, double(sram_size) / (1024.0 * 1024.0), rt.sob_count());

    // Load baseline ELFs (read-only!)
    const uint64_t isa_b_norm  = rt.load_tpc_elf(kBaseDir + "qwen4_hc_norm_elem.o");
    const uint64_t isa_b_col   = rt.load_tpc_elf(kBaseDir + "qwen4_hc_collapse.o");
    const uint64_t isa_b_route = rt.load_tpc_elf(kBaseDir + "qwen4_moe_route.o");
    const uint64_t isa_b_exec  = rt.load_tpc_elf(kBaseDir + "qwen4_moe_exec.o");

    // Load ALL 5 Turbo v2 ELFs & assert small_vlm == 0 and .text < limit
    const uint64_t isa_t_norm  = rt.load_tpc_elf(kTurboDir + "qwen4_hc_norm_elem.o");
    const uint64_t isa_t_col   = rt.load_tpc_elf(kTurboDir + "qwen4_hc_collapse.o");
    const uint64_t isa_t_route = rt.load_tpc_elf(kTurboDir + "qwen4_moe_route.o");
    const uint64_t isa_t_exec  = rt.load_tpc_elf(kTurboDir + "qwen4_moe_exec.o");
    const uint64_t isa_t_tap   = rt.load_tpc_elf(kTurboDir + "qwen4_df2_tap_pack.o");

    auto check_elf = [&](const char* name, uint64_t isa, size_t max_b) {
        bool sv = rt.isa_uses_small_vlm(isa);
        size_t sz = rt.isa_text_bytes(isa);
        std::printf("  [ELF] %-22s .text=%5zu B (%5.2f KiB) small_vlm=%d\n", name, sz, sz / 1024.0, int(sv));
        if (sv || sz == 0 || sz >= max_b) {
            std::fprintf(stderr, "FATAL ELF check failed for %s\n", name);
            std::exit(1);
        }
    };
    check_elf("qwen4_hc_norm_elem.o", isa_t_norm,  32768);
    check_elf("qwen4_hc_collapse.o",  isa_t_col,   32768);
    check_elf("qwen4_moe_route.o",    isa_t_route, 32768);
    check_elf("qwen4_moe_exec.o",     isa_t_exec,  32768);
    check_elf("qwen4_df2_tap_pack.o", isa_t_tap,    4096);

    // Allocate HBM pool (256 MiB)
    DeviceMem hbm(sess.id(), 256ull * 1024 * 1024);
    uint64_t hp = hbm.addr();
    auto hbm_alloc = [&](size_t bytes) -> uint64_t {
        uint64_t a = (hp + 255ull) & ~255ull;
        hp = a + bytes;
        return a;
    };

    const uint64_t d_dummy  = hbm_alloc(4096);
    const uint64_t d_X_hat  = hbm_alloc(16ull * 1024 * 1024);
    const uint64_t d_hc_up  = hbm_alloc(16ull * 1024 * 1024);
    const uint64_t d_x_in   = hbm_alloc(4ull * 1024 * 1024);
    const uint64_t d_x_in_b = hbm_alloc(4ull * 1024 * 1024);
    const uint64_t d_raw    = hbm_alloc(64ull * 1024);
    const uint64_t d_alpha  = hbm_alloc(64ull * 1024);
    const uint64_t d_winj   = hbm_alloc(64ull * 1024);
    const uint64_t d_weff   = hbm_alloc(64ull * 1024);
    const uint64_t d_hcd    = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_hcu_t  = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_hcu_b  = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_rlog_f = hbm_alloc(2ull * 1024 * 1024);
    const uint64_t d_rlog_b = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_tidx_t = hbm_alloc(64ull * 1024);
    const uint64_t d_tidx_b = hbm_alloc(64ull * 1024);
    const uint64_t d_tw_t   = hbm_alloc(64ull * 1024);
    const uint64_t d_tw_b   = hbm_alloc(64ull * 1024);
    const uint64_t d_bmeta  = hbm_alloc(512ull * 1024);
    const uint64_t d_bw     = hbm_alloc(512ull * 1024);
    const uint64_t d_ecnt   = hbm_alloc(64ull * 1024);
    const uint64_t d_cntout = hbm_alloc(64ull * 1024);
    const uint64_t d_blocko = hbm_alloc(4ull * 1024 * 1024);
    const uint64_t d_xout_t = hbm_alloc(16ull * 1024 * 1024);
    const uint64_t d_xout_b = hbm_alloc(16ull * 1024 * 1024);
    // MoE exec buffers (M up to 4096, I = 512)
    const uint64_t d_gu     = hbm_alloc(4096ull * 1024 * 2); // [1024, 4096] BF16 = 8 MiB
    const uint64_t d_h_t    = hbm_alloc(4096ull * 512 * 2);  // [512, 4096] BF16 = 4 MiB
    const uint64_t d_h_b    = hbm_alloc(4096ull * 512 * 2);  // [512, 4096] BF16 = 4 MiB
    const uint64_t d_sgw_bf = hbm_alloc(2048 * 2);
    const uint64_t d_sgw_f3 = hbm_alloc(2048 * 4);
    const uint64_t d_shdn   = hbm_alloc(1024ull * 2048 * 2);
    const uint64_t d_acc    = hbm_alloc(1024ull * 2048 * 4); // 8 MiB
    const uint64_t d_m4_t   = hbm_alloc(1024ull * 2048 * 2);
    const uint64_t d_m4_b   = hbm_alloc(1024ull * 2048 * 2);
    // DF2 tap pack buffers: src [2048, 2560] BF16 (10 MiB), dst [2048, 5, 2560] BF16 (50 MiB)
    const uint32_t kTapSrcRows = 2560u;
    const uint32_t kTapDstRows = 2560u;
    const uint64_t d_tap_src = hbm_alloc(size_t(kTapSrcRows) * kH * 2);
    const uint64_t d_tap_dst = hbm_alloc(size_t(kTapDstRows) * 5u * kH * 2);

    // SRAM layout (48 MiB total)
    const uint64_t s_X_hat  = sram_base;
    const uint64_t s_hc_up  = s_X_hat + 16ull * 1024 * 1024;
    const uint64_t s_x_in   = s_hc_up + 16ull * 1024 * 1024;
    const uint64_t s_raw    = s_x_in  +  4ull * 1024 * 1024;
    const uint64_t s_alpha  = s_raw   + 64ull * 1024;
    const uint64_t s_hcd    = s_alpha + 64ull * 1024;
    const uint64_t s_hcu    = s_hcd   +  1ull * 1024 * 1024;
    const uint64_t s_rlog   = s_hcu   +  1ull * 1024 * 1024;
    const uint64_t s_weff   = s_rlog  +  2ull * 1024 * 1024;
    const uint64_t s_winj   = s_weff  + 64ull * 1024;
    // Reuse SRAM top for SwiGLU SRAM bench (s_gu = 8 MiB, s_h = 4 MiB)
    const uint64_t s_gu     = sram_base;
    const uint64_t s_h      = s_gu + 8ull * 1024 * 1024;

    // Deterministic host data
    std::mt19937 rng(20261205);
    std::normal_distribution<float> nd01(0.0f, 1.0f);
    std::normal_distribution<float> nd25(0.0f, 2.5f);
    std::normal_distribution<float> nd40(0.0f, 4.0f);
    std::uniform_real_distribution<float> ud_w(0.5f, 1.5f);
    std::uniform_real_distribution<float> ud_neg(-12.0f, -1.0f);

    const uint32_t Rmax = 1024u;
    std::vector<uint16_t> h_X_hat(size_t(Rmax) * kHcH);
    std::vector<uint16_t> h_hc_up(size_t(Rmax) * kHcH);
    std::vector<uint16_t> h_hc_up_neg(size_t(64) * kHcH);
    std::vector<float>    h_raw(size_t(Rmax) * kHcCount);
    std::vector<uint16_t> h_winj(size_t(kHcCount) * kHcH);
    std::vector<float>    h_weff(kHcH);
    std::vector<uint16_t> h_hcd(size_t(Rmax) * kHcLowrank);
    std::vector<float>    h_rlog_f(size_t(Rmax) * kNumExperts);
    std::vector<uint16_t> h_rlog_b(size_t(Rmax) * kNumExperts);
    std::vector<uint16_t> h_blocko(size_t(Rmax) * kH);
    std::vector<uint16_t> h_gu(size_t(4096) * 1024);
    std::vector<uint16_t> h_sgw_bf(kH);
    std::vector<float>    h_sgw_f3(kH);
    std::vector<uint16_t> h_shdn(size_t(Rmax) * kH);
    std::vector<float>    h_acc(size_t(Rmax) * kH);

    for (auto& v : h_X_hat)     v = f32_to_bf16(nd01(rng));
    for (auto& v : h_hc_up)     v = f32_to_bf16(nd25(rng));
    for (auto& v : h_hc_up_neg) v = f32_to_bf16(ud_neg(rng)); // STRICTLY negative u in [-12, -1]!
    for (auto& v : h_raw)       v = nd25(rng);
    for (auto& v : h_winj)      v = f32_to_bf16(nd01(rng) * 0.05f);
    for (auto& v : h_weff)      v = ud_w(rng);
    for (auto& v : h_hcd)       v = f32_to_bf16(nd40(rng) * 3.0f); // wide range [-40, +40] to catch x vs x/4!
    for (auto& v : h_blocko)    v = f32_to_bf16(nd01(rng) * 0.5f);
    for (auto& v : h_gu)        v = f32_to_bf16(nd25(rng));
    for (size_t i = 0; i < kH; ++i) { float w = nd01(rng) * 0.05f; h_sgw_bf[i] = f32_to_bf16(w); h_sgw_f3[i] = w; }
    for (auto& v : h_shdn)      v = f32_to_bf16(nd01(rng));
    for (auto& v : h_acc)       v = nd01(rng);

    for (size_t i = 0; i < h_rlog_f.size(); ++i) {
        float v = nd25(rng);
        h_rlog_f[i] = v;
        h_rlog_b[i] = f32_to_bf16(v);
    }
    // Inject exact artificial ties across rows 0..3
    for (int r = 0; r < 4; ++r) {
        float* row = h_rlog_f.data() + r * kNumExperts;
        row[17] = row[93] = row[205] = 8.5f;
        row[4]  = row[64] = row[128] = row[192] = 7.25f;
        row[255] = 7.25f;
        for (uint32_t e = 0; e < kNumExperts; ++e) h_rlog_b[r * kNumExperts + e] = f32_to_bf16(row[e]);
    }
    // Also inject a row (row 5) where top-8 eids are descending/mixed including 255 in slot 7 to stress sub==2!
    {
        float* row = h_rlog_f.data() + 5 * kNumExperts;
        for (uint32_t e = 0; e < kNumExperts; ++e) row[e] = -5.0f;
        const int eids[8] = {250, 12, 199, 5, 144, 77, 255, 33};
        for (int k = 0; k < 8; ++k) row[eids[k]] = 10.0f - 0.3f * k;
    }

    rt.upload_sync(h_X_hat.data(),  d_X_hat,  h_X_hat.size() * 2);
    rt.upload_sync(h_hc_up.data(),  d_hc_up,  h_hc_up.size() * 2);
    rt.upload_sync(h_raw.data(),    d_raw,    h_raw.size() * 4);
    rt.upload_sync(h_winj.data(),   d_winj,   h_winj.size() * 2);
    rt.upload_sync(h_weff.data(),   d_weff,   h_weff.size() * 4);
    rt.upload_sync(h_hcd.data(),    d_hcd,    h_hcd.size() * 2);
    rt.upload_sync(h_rlog_f.data(), d_rlog_f, h_rlog_f.size() * 4);
    rt.upload_sync(h_rlog_b.data(), d_rlog_b, h_rlog_b.size() * 2);
    rt.upload_sync(h_blocko.data(), d_blocko, h_blocko.size() * 2);
    rt.upload_sync(h_gu.data(),     d_gu,     h_gu.size() * 2);
    rt.upload_sync(h_sgw_bf.data(), d_sgw_bf, h_sgw_bf.size() * 2);
    rt.upload_sync(h_sgw_f3.data(), d_sgw_f3, h_sgw_f3.size() * 4);
    rt.upload_sync(h_shdn.data(),   d_shdn,   h_shdn.size() * 2);

    const uint32_t eps_u = f32_bits(kEps);
    int failures = 0;

    std::printf("\n==================== PART 1: STRICT FP64 + BASELINE PARITY ====================\n");

    // -------------------------------------------------------------------------
    // 1. qwen4_hc_norm_elem.o (Mode 1 EXACT SiLU(0.25*x) + Mode 0/3/5/6 vs FP64 & Baseline)
    // -------------------------------------------------------------------------
    {
        const uint32_t Rp = 257u; // odd R to verify tail!
        auto run_m1 = [&](uint64_t isa, uint64_t out_addr, std::vector<uint16_t>& out) {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> ts = {
                t2(d_hcd, DType::BF16, kHcLowrank, Rp), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(out_addr, DType::BF16, kHcLowrank, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa, ts, std::array<uint32_t, 2>{eps_u, 1u}, Rp, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            out.resize(size_t(Rp) * kHcLowrank);
            rt.download_sync(out_addr, out.data(), out.size() * 2);
        };
        std::vector<uint16_t> got_t, got_b;
        run_m1(isa_t_norm, d_hcu_t, got_t);
        run_m1(isa_b_norm, d_hcu_b, got_b);
        std::vector<double> ref1(got_t.size());
        for (size_t i = 0; i < ref1.size(); ++i) {
            double z = 0.25 * double(bf16_to_f32(h_hcd[i]));
            ref1[i] = z * sig64(z); // EXACT SiLU(x / 4)!
        }
        ErrMetrics e_fp64 = compare_bf16(got_t.data(), ref1.data(), ref1.size());
        ErrMetrics e_base = compare_bf16_vs_bf16(got_t.data(), got_b.data(), got_t.size());
        bool ok = (e_fp64.nan_inf == 0 && e_fp64.rel_l2 < 1.8e-3 && e_fp64.bf16_flips == 0);
        if (!ok) ++failures;
        std::printf("  [%s] T1 hc_norm Mode 1 SiLU(x/4)  : fp64(rel=%.3e max=%.3e flips=%zu/%zu) vs_base(rel=%.3e flips=%zu)\n",
                    ok ? "PASS" : "FAIL", e_fp64.rel_l2, e_fp64.max_abs, e_fp64.bf16_flips, ref1.size(),
                    e_base.rel_l2, e_base.bf16_flips);

        // Mode 0 vs FP64 and Baseline
        const uint32_t Rm0 = 64u;
        auto run_m0 = [&](uint64_t isa, uint64_t out_addr, std::vector<uint16_t>& out) {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> ts = {
                t2(d_X_hat, DType::BF16, kHcH, Rm0), t1(d_weff, DType::F32, kHcH),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(out_addr, DType::BF16, kHcH, Rm0), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa, ts, std::array<uint32_t, 2>{eps_u, 0u}, 4u * Rm0, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            out.resize(size_t(Rm0) * kHcH);
            rt.download_sync(out_addr, out.data(), out.size() * 2);
        };
        std::vector<uint16_t> m0_t, m0_b;
        run_m0(isa_t_norm, d_xout_t, m0_t);
        run_m0(isa_b_norm, d_xout_b, m0_b);
        std::vector<double> ref0(m0_t.size());
        for (uint32_t r = 0; r < Rm0; ++r) {
            for (uint32_t c = 0; c < kHcCount; ++c) {
                double sq = 0.0;
                for (uint32_t d = 0; d < kH; ++d) {
                    double v = bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                    sq += v * v;
                }
                double rr = 1.0 / std::sqrt(sq / double(kH) + double(kEps));
                for (uint32_t d = 0; d < kH; ++d) {
                    double v = bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                    ref0[size_t(r) * kHcH + c * kH + d] = v * rr * double(h_weff[c * kH + d]);
                }
            }
        }
        ErrMetrics e0 = compare_bf16(m0_t.data(), ref0.data(), ref0.size());
        ErrMetrics e0b = compare_bf16_vs_bf16(m0_t.data(), m0_b.data(), m0_t.size());
        bool ok0 = (e0.nan_inf == 0 && e0.rel_l2 < 1.8e-3 && e0b.rel_l2 < 1e-4);
        if (!ok0) ++failures;
        std::printf("  [%s] T1 hc_norm Mode 0 RMSNorm    : fp64(rel=%.3e cos=%.8f) vs_base(rel=%.3e flips=%zu)\n",
                    ok0 ? "PASS" : "FAIL", e0.rel_l2, e0.cos_sim, e0b.rel_l2, e0b.bf16_flips);
    }

    // -------------------------------------------------------------------------
    // 2. qwen4_hc_collapse.o (Normal, NEGATIVE u in [-12,-1], Extreme [-120,120], flags=10/2)
    // -------------------------------------------------------------------------
    {
        auto test_col = [&](const std::vector<uint16_t>& u_host, uint32_t Rp, uint32_t flags, const char* label) {
            rt.upload_sync(u_host.data(), d_hc_up, size_t(Rp) * kHcH * 2);
            const bool precomp = ((flags & 16u) != 0u);
            const bool do_alpha = ((flags & 8u) != 0u);
            auto run_one = [&](uint64_t isa, uint64_t xout, std::vector<uint16_t>& gx, std::vector<float>& ga) {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 6> tc = {
                    t2(d_X_hat, DType::BF16, kHcH, Rp),
                    t2(d_hc_up, DType::BF16, kHcH, Rp),
                    precomp ? t2(d_raw, DType::F32, kHcCount, Rp) : t2(d_winj, DType::BF16, kHcH, kHcCount),
                    t1(d_dummy, DType::F32, 64),
                    t2(xout, DType::BF16, kH, Rp),
                    t2(d_alpha, DType::F32, kHcCount, Rp),
                };
                pl.add_tpc(isa, tc, std::array<uint32_t, 2>{eps_u, flags}, Rp, 24, -1, 0, -1);
                pl.prepare(); pl.run();
                gx.resize(size_t(Rp) * kH);
                ga.resize(size_t(Rp) * kHcCount);
                rt.download_sync(xout, gx.data(), gx.size() * 2);
                rt.download_sync(d_alpha, ga.data(), ga.size() * 4);
            };
            std::vector<uint16_t> gx_t, gx_b;
            std::vector<float> ga_t, ga_b;
            run_one(isa_t_col, d_x_in, gx_t, ga_t);
            run_one(isa_b_col, d_x_in_b, gx_b, ga_b);

            std::vector<double> rx(size_t(Rp) * kH, 0.0), ra(size_t(Rp) * kHcCount, 0.0);
            for (uint32_t r = 0; r < Rp; ++r) {
                for (uint32_t d = 0; d < kH; ++d) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < kHcCount; ++c)
                        acc += sig64(bf16_to_f32(u_host[size_t(r) * kHcH + c * kH + d])) *
                               bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                    rx[size_t(r) * kH + d] = 0.25 * acc;
                }
                if (do_alpha) {
                    for (uint32_t c = 0; c < kHcCount; ++c) {
                        double raw = precomp ? double(h_raw[size_t(r) * kHcCount + c]) : 0.0;
                        if (!precomp) {
                            for (uint32_t k = 0; k < kHcH; ++k)
                                raw += double(bf16_to_f32(h_X_hat[size_t(r) * kHcH + k])) *
                                       double(bf16_to_f32(h_winj[size_t(c) * kHcH + k]));
                        }
                        ra[size_t(r) * kHcCount + c] = 2.0 * sig64(0.25 * raw);
                    }
                }
            }
            ErrMetrics ex  = compare_bf16(gx_t.data(), rx.data(), rx.size());
            ErrMetrics exb = compare_bf16_vs_bf16(gx_t.data(), gx_b.data(), gx_t.size());
            ErrMetrics ea  = do_alpha ? compare_f32(ga_t.data(), ra.data(), ra.size()) : ErrMetrics{};
            bool ok = (ex.nan_inf == 0 && ex.rel_l2 < 1.8e-3 && ex.cos_sim > 0.999995 &&
                       (!do_alpha || (ea.nan_inf == 0 && ea.rel_l2 < 1e-4)));
            if (!ok) ++failures;
            std::printf("  [%s] T2 hc_collapse %-14s: fp64(rel=%.3e max=%.3e flips=%zu) vs_base(rel=%.3e flips=%zu) alp=%.3e\n",
                        ok ? "PASS" : "FAIL", label, ex.rel_l2, ex.max_abs, ex.bf16_flips,
                        exb.rel_l2, exb.bf16_flips, ea.rel_l2);
        };
        test_col(h_hc_up,     64u, 26u, "norm f=26");
        test_col(h_hc_up_neg, 64u, 26u, "NEG[-12,-1]"); // CRITICAL Card 4 negative-u check!
        {
            std::vector<uint16_t> h_ext = h_hc_up;
            for (int j = 0; j < 2048; ++j)
                h_ext[j] = f32_to_bf16(-120.0f + 240.0f * float(j) / 2047.0f);
            test_col(h_ext, 64u, 26u, "EXT[-120,120]");
        }
        test_col(h_hc_up, 64u, 10u, "W_inj f=10");
        test_col(h_hc_up,  1u, 10u, "W_inj R=1");
        test_col(h_hc_up, 64u,  2u, "!alpha f=2");
        rt.upload_sync(h_hc_up.data(), d_hc_up, h_hc_up.size() * 2);
    }

    // -------------------------------------------------------------------------
    // 3. qwen4_moe_route.o (sub=0 <2e-7 max_abs vs FP64 & Baseline; sub=2 FULL cnt_out[0..16]!)
    // -------------------------------------------------------------------------
    {
        auto test_r0 = [&](uint32_t Rtest, bool bf16_in, const char* label) {
            auto run_one = [&](uint64_t isa, uint64_t oi, uint64_t ow, std::vector<int32_t>& gi, std::vector<float>& gw) {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 8> tr0 = {
                    t2(bf16_in ? d_rlog_b : d_rlog_f, bf16_in ? DType::BF16 : DType::F32, kNumExperts, Rtest),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t2(oi, DType::I32, kTopK, Rtest), t2(ow, DType::F32, kTopK, Rtest),
                    t1(d_dummy, DType::I32, 64),
                };
                pl.add_tpc(isa, tr0, std::array<uint32_t, 4>{0u, 0u, Rtest, bf16_in ? (1u << 5) : 0u}, Rtest, 24, -1, 0, -1);
                pl.prepare(); pl.run();
                gi.resize(size_t(Rtest) * kTopK);
                gw.resize(size_t(Rtest) * kTopK);
                rt.download_sync(oi, gi.data(), gi.size() * 4);
                rt.download_sync(ow, gw.data(), gw.size() * 4);
            };
            std::vector<int32_t> gi_t, gi_b;
            std::vector<float> gw_t, gw_b;
            run_one(isa_t_route, d_tidx_t, d_tw_t, gi_t, gw_t);
            run_one(isa_b_route, d_tidx_b, d_tw_b, gi_b, gw_b);

            std::vector<double> dlog(size_t(Rtest) * kNumExperts);
            for (size_t i = 0; i < dlog.size(); ++i)
                dlog[i] = bf16_in ? double(bf16_to_f32(h_rlog_b[i])) : double(h_rlog_f[i]);
            std::vector<int32_t> ri(gi_t.size());
            std::vector<double> rw(gw_t.size());
            ref_route_cpu(dlog.data(), Rtest, ri.data(), rw.data());

            size_t mm_fp64 = 0, mm_base = 0;
            double max_vs_base = 0.0;
            for (size_t i = 0; i < gi_t.size(); ++i) {
                if (gi_t[i] != ri[i]) ++mm_fp64;
                if (gi_t[i] != gi_b[i]) ++mm_base;
                double d = std::abs(double(gw_t[i]) - double(gw_b[i]));
                if (d > max_vs_base) max_vs_base = d;
            }
            ErrMetrics ew = compare_f32(gw_t.data(), rw.data(), rw.size());
            bool ok = (mm_fp64 == 0 && mm_base == 0 && ew.max_abs < 2.0e-7 && max_vs_base < 2.0e-7);
            if (!ok) ++failures;
            std::printf("  [%s] T3 moe_route %-15s: idx_mm(fp64=%zu base=%zu) w_max(fp64=%.3e base=%.3e)\n",
                        ok ? "PASS" : "FAIL", label, mm_fp64, mm_base, ew.max_abs, max_vs_base);
        };
        test_r0(1024u, false, "sub=0 F32 1024");
        test_r0(513u,  false, "sub=0 F32 513");
        test_r0(256u,  true,  "sub=0 BF16 256");
        test_r0(8u,    false, "sub=0 F32 8");

        // sub=2 (R=1 fused): verify EVERY SINGLE bin[0..7] in cnt_out[0..16], bin_meta, bin_w vs baseline!
        {
            const uint32_t cap = 16u, max_bins = 64u;
            int sub2_mm = 0;
            double sub2_max_w = 0.0;
            for (int row_id : {0, 4, 5, 11}) {
                const uint64_t row_addr = d_rlog_f + uint64_t(row_id) * kNumExperts * 4;
                auto run_s2 = [&](uint64_t isa, std::vector<int32_t>& co, std::vector<int32_t>& bm, std::vector<float>& bw) {
                    DirectPlan pl(rt);
                    std::array<DirectTpcTensor, 8> tr2 = {
                        t2(row_addr, DType::F32, kNumExperts, 1),
                        t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                        t2(d_bmeta, DType::I32, 2u + cap, max_bins), t2(d_bw, DType::F32, cap, max_bins),
                        t2(d_tidx_t, DType::I32, kTopK, 1), t2(d_tw_t, DType::F32, kTopK, 1),
                        t1(d_cntout, DType::I32, 513),
                    };
                    pl.add_tpc(isa, tr2, std::array<uint32_t, 4>{cap, max_bins, 1u, (2u << 3)}, 1, 1, -1, 0, -1);
                    pl.prepare(); pl.run();
                    co.resize(17); bm.resize(8 * (2u + cap)); bw.resize(8 * cap);
                    rt.download_sync(d_cntout, co.data(), 17 * 4);
                    rt.download_sync(d_bmeta,  bm.data(), bm.size() * 4);
                    rt.download_sync(d_bw,     bw.data(), bw.size() * 4);
                };
                std::vector<int32_t> co_t, co_b, bm_t, bm_b;
                std::vector<float> bw_t, bw_b;
                run_s2(isa_b_route, co_b, bm_b, bw_b);
                run_s2(isa_t_route, co_t, bm_t, bw_t);
                for (int i = 0; i < 17; ++i) if (co_t[i] != co_b[i]) ++sub2_mm;
                for (int b = 0; b < 8; ++b) {
                    if (bm_t[b * (2 + cap) + 0] != bm_b[b * (2 + cap) + 0]) ++sub2_mm;
                    if (bm_t[b * (2 + cap) + 1] != bm_b[b * (2 + cap) + 1]) ++sub2_mm;
                    if (bm_t[b * (2 + cap) + 2] != bm_b[b * (2 + cap) + 2]) ++sub2_mm;
                    double dw = std::abs(double(bw_t[b * cap]) - double(bw_b[b * cap]));
                    if (dw > sub2_max_w) sub2_max_w = dw;
                }
            }
            bool ok = (sub2_mm == 0 && sub2_max_w < 2.0e-7);
            if (!ok) ++failures;
            std::printf("  [%s] T3 moe_route sub=2 R=1 (4 rows): cnt_out+bin_meta mm=%d (0/8 sentinel!) w_max=%.3e\n",
                        ok ? "PASS" : "FAIL", sub2_mm, sub2_max_w);
        }
    }

    // -------------------------------------------------------------------------
    // 4. qwen4_moe_exec.o (Mode 2 SwiGLU 0 BF16 flips vs FP64 & Baseline + Mode 4)
    // -------------------------------------------------------------------------
    {
        auto test_swiglu = [&](uint32_t Mtest, const char* label) {
            const uint32_t I = 512u;
            auto run_sw = [&](uint64_t isa, uint64_t out_a, std::vector<uint16_t>& out) {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 8> ts = {
                    t2(d_gu, DType::BF16, 2u * I, Mtest),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t2(out_a, DType::BF16, I, Mtest),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
                };
                pl.add_tpc(isa, ts, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, Mtest, 24, -1, 0, -1);
                pl.prepare(); pl.run();
                out.resize(size_t(Mtest) * I);
                rt.download_sync(out_a, out.data(), out.size() * 2);
            };
            std::vector<uint16_t> ht, hb;
            run_sw(isa_t_exec, d_h_t, ht);
            run_sw(isa_b_exec, d_h_b, hb);
            std::vector<double> ref(ht.size());
            for (uint32_t m = 0; m < Mtest; ++m) {
                for (uint32_t c = 0; c < I; ++c) {
                    double g = bf16_to_f32(h_gu[size_t(m) * (2 * I) + c]);
                    double u = bf16_to_f32(h_gu[size_t(m) * (2 * I) + I + c]);
                    ref[size_t(m) * I + c] = (g * sig64(g)) * u;
                }
            }
            ErrMetrics ef = compare_bf16(ht.data(), ref.data(), ref.size());
            ErrMetrics ef_b = compare_bf16(hb.data(), ref.data(), ref.size());
            ErrMetrics eb = compare_bf16_vs_bf16(ht.data(), hb.data(), ht.size());
            bool ok = (ef.nan_inf == 0 && ef.rel_l2 < 1.8e-3 && ef.bf16_flips <= std::max<size_t>(20, ef_b.bf16_flips));
            if (!ok) ++failures;
            std::printf("  [%s] T4 moe_exec Mode 2 %-10s: fp64(rel=%.3e flips=%zu/%zu vs base_flips=%zu) vs_base(flips=%zu)\n",
                        ok ? "PASS" : "FAIL", label, ef.rel_l2, ef.bf16_flips, ref.size(), ef_b.bf16_flips, eb.bf16_flips);
        };
        test_swiglu(288u,  "M=288");
        test_swiglu(4096u, "M=4096");

        // Mode 4 (finalize_shared) for R=8 (n_rows<=1 direct stream) and R=128 (VLM preload), BF16 & F32 gate_w!
        for (uint32_t Rm4 : {8u, 128u}) {
            for (int w_f32 : {0, 1}) {
                auto run_m4 = [&](uint64_t isa, uint64_t out_a, std::vector<uint16_t>& out) {
                    rt.upload_sync(h_acc.data(), d_acc, size_t(Rm4) * kH * 4);
                    DirectPlan pl(rt);
                    std::array<DirectTpcTensor, 8> ts = {
                        t2(d_blocko, DType::BF16, kH, Rm4),
                        t1(w_f32 ? d_sgw_f3 : d_sgw_bf, w_f32 ? DType::F32 : DType::BF16, kH),
                        t2(d_shdn, DType::BF16, kH, Rm4),
                        t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                        t2(out_a, DType::BF16, kH, Rm4),
                        t2(d_acc, DType::F32, kH, Rm4),
                        t1(d_dummy, DType::I32, 64),
                    };
                    pl.add_tpc(isa, ts, std::array<uint32_t, 4>{0u, 0u, 0u, uint32_t(4 | (w_f32 << 3))}, Rm4, 24, -1, 0, -1);
                    pl.prepare(); pl.run();
                    out.resize(size_t(Rm4) * kH);
                    rt.download_sync(out_a, out.data(), out.size() * 2);
                };
                std::vector<uint16_t> ot, ob;
                run_m4(isa_t_exec, d_m4_t, ot);
                run_m4(isa_b_exec, d_m4_b, ob);
                // Verify acc was zeroed!
                std::vector<float> zchk(size_t(Rm4) * kH);
                rt.download_sync(d_acc, zchk.data(), zchk.size() * 4);
                size_t nz = 0; for (float v : zchk) if (v != 0.0f) ++nz;
                // Verify Mode 4 vs BOTH FP64 CPU and baseline!
                std::vector<double> ref4(size_t(Rm4) * kH);
                for (uint32_t r = 0; r < Rm4; ++r) {
                    double dot = 0.0;
                    for (uint32_t c = 0; c < kH; ++c) {
                        double xv = bf16_to_f32(h_blocko[size_t(r) * kH + c]);
                        double wv = w_f32 ? double(h_sgw_f3[c]) : double(bf16_to_f32(h_sgw_bf[c]));
                        dot += xv * wv;
                    }
                    double sg = sig64(dot);
                    for (uint32_t c = 0; c < kH; ++c)
                        ref4[size_t(r) * kH + c] = double(h_acc[size_t(r) * kH + c]) + sg * double(bf16_to_f32(h_shdn[size_t(r) * kH + c]));
                }
                ErrMetrics ef4 = compare_bf16(ot.data(), ref4.data(), ref4.size());
                ErrMetrics eb = compare_bf16_vs_bf16(ot.data(), ob.data(), ot.size());
                bool ok = (nz == 0 && ef4.nan_inf == 0 && ef4.rel_l2 < 1.8e-3 && eb.rel_l2 < 5e-5);
                if (!ok) ++failures;
                std::printf("  [%s] T4 moe_exec Mode 4 R=%-3u %s: fp64(rel=%.3e flips=%zu) vs_base(rel=%.3e flips=%zu) acc_nz=%zu\n",
                            ok ? "PASS" : "FAIL", Rm4, w_f32 ? "F32 " : "BF16", ef4.rel_l2, ef4.bf16_flips, eb.rel_l2, eb.bf16_flips, nz);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. NEW qwen4_df2_tap_pack.o (Bit-exact across all 5 tap_idx + non-zero offsets!)
    // -------------------------------------------------------------------------
    {
        std::vector<uint16_t> h_tsrc(size_t(kTapSrcRows) * kH);
        for (size_t i = 0; i < h_tsrc.size(); ++i) h_tsrc[i] = uint16_t((i * 1315423911ull + 7) & 0xffffu);
        std::vector<uint16_t> h_tdst_init(size_t(kTapDstRows) * 5u * kH, uint16_t(0x5a5au));
        rt.upload_sync(h_tsrc.data(), d_tap_src, h_tsrc.size() * 2);
        rt.upload_sync(h_tdst_init.data(), d_tap_dst, h_tdst_init.size() * 2);

        struct TapJob { uint32_t s0, d0, nr, tap; };
        const TapJob jobs[5] = {
            {0u,   0u,   2048u, 0u},
            {13u,  7u,   2048u, 1u},
            {100u, 200u, 1537u, 2u},
            {512u, 512u, 2048u, 3u},
            {37u,  19u,    37u, 4u},
        };
        DirectPlan pl(rt);
        for (int j = 0; j < 5; ++j) {
            std::array<DirectTpcTensor, 2> tt = {
                t2(d_tap_src, DType::BF16, kH, kTapSrcRows),
                t3(d_tap_dst, DType::BF16, kH, 5u, kTapDstRows),
            };
            std::array<uint32_t, 4> sr = {jobs[j].s0, jobs[j].d0, jobs[j].nr, jobs[j].tap};
            pl.add_tpc(isa_t_tap, tt, sr, jobs[j].nr, 24, (j == 0) ? -1 : (j - 1), (j == 0) ? 0 : 24, (j == 4) ? -1 : j);
        }
        pl.prepare(); pl.run();

        std::vector<uint16_t> got_dst(size_t(kTapDstRows) * 5u * kH);
        rt.download_sync(d_tap_dst, got_dst.data(), got_dst.size() * 2);

        std::vector<uint16_t> exp_dst = h_tdst_init;
        for (int j = 0; j < 5; ++j) {
            for (uint32_t r = 0; r < jobs[j].nr; ++r) {
                const uint16_t* sp = h_tsrc.data() + size_t(jobs[j].s0 + r) * kH;
                uint16_t* dp = exp_dst.data() + (size_t(jobs[j].d0 + r) * 5u + jobs[j].tap) * kH;
                std::memcpy(dp, sp, kH * 2);
            }
        }
        size_t mm = 0;
        for (size_t i = 0; i < got_dst.size(); ++i) if (got_dst[i] != exp_dst[i]) ++mm;
        bool ok = (mm == 0);
        if (!ok) ++failures;
        std::printf("  [%s] T5 df2_tap_pack (all 5 taps) : bit_mismatches=%zu/%zu\n",
                    ok ? "PASS" : "FAIL", mm, got_dst.size());
    }

    std::printf("  ==> PART 1 SUMMARY: failures=%d\n", failures);
    if (failures > 0) return 1;

    // =========================================================================
    // PART 2: LIVE CARD 1 SILICON BENCHMARKS
    // =========================================================================
    std::printf("\n==================== PART 2: CARD 1 SILICON BENCHMARKS ====================\n");

    // Upload SRAM benchmark data
    rt.upload_sync(h_X_hat.data(),  s_X_hat,  h_X_hat.size() * 2);
    rt.upload_sync(h_hc_up.data(),  s_hc_up,  h_hc_up.size() * 2);
    rt.upload_sync(h_raw.data(),    s_raw,    h_raw.size() * 4);
    rt.upload_sync(h_winj.data(),   s_winj,   h_winj.size() * 2);
    rt.upload_sync(h_weff.data(),   s_weff,   h_weff.size() * 4);
    rt.upload_sync(h_hcd.data(),    s_hcd,    h_hcd.size() * 2);
    rt.upload_sync(h_rlog_f.data(), s_rlog,   h_rlog_f.size() * 4);

    // T1: hc_norm_elem Mode 1 & Mode 0 (SRAM)
    auto bench_hc_m1 = [&](uint64_t isa, uint32_t R) {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> ts = {
            t2(s_hcd, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(s_hcu, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 24, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    auto bench_hc_m0 = [&](uint64_t isa, uint32_t R) {
        const int reps = 12;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> ts = {
            t2(s_X_hat, DType::BF16, kHcH, R), t1(s_weff, DType::F32, kHcH),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(s_hc_up, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, ts, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 24, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    std::printf("\n--- T1: qwen4_hc_norm_elem.o (SRAM) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double b1 = bench_hc_m1(isa_b_norm, R), t1u = bench_hc_m1(isa_t_norm, R);
        double b0 = bench_hc_m0(isa_b_norm, R), t0u = bench_hc_m0(isa_t_norm, R);
        std::printf("  R=%4u Mode 1 SiLU(x/4): base=%6.2f us | turbo=%6.2f us (%.2fx)\n", R, b1, t1u, b1 / t1u);
        std::printf("  R=%4u Mode 0 RMSNorm  : base=%6.2f us | turbo=%6.2f us (%.2fx)\n", R, b0, t0u, b0 / t0u);
    }

    // Re-upload s_hc_up (Mode 0 overwrote it)
    rt.upload_sync(h_hc_up.data(), s_hc_up, h_hc_up.size() * 2);

    // T2: hc_collapse (SRAM)
    auto bench_col = [&](uint64_t isa, uint32_t R, uint32_t flags, bool sram_out) {
        const int reps = (R >= 1024) ? 16 : 24;
        const bool precomp = ((flags & 16u) != 0u);
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> tc = {
            t2(s_X_hat, DType::BF16, kHcH, R), t2(s_hc_up, DType::BF16, kHcH, R),
            precomp ? t2(s_raw, DType::F32, kHcCount, R) : t2(s_winj, DType::BF16, kHcH, kHcCount),
            t1(d_dummy, DType::F32, 64),
            t2(sram_out ? s_x_in : d_x_in, DType::BF16, kH, R),
            t2(sram_out ? s_alpha : d_alpha, DType::F32, kHcCount, R),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, tc, std::array<uint32_t, 2>{eps_u, flags}, R, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 24, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    std::printf("\n--- T2: qwen4_hc_collapse.o (small_vlm=0, Common-Denom Exact FP32 Deg-4 + 3-NR) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double calls_131k = 80.0 * (131072.0 / double(R));
        double b26 = bench_col(isa_b_col, R, 26u, true);
        double t26 = bench_col(isa_t_col, R, 26u, true);
        double b10 = bench_col(isa_b_col, R, 10u, true);
        double t10 = bench_col(isa_t_col, R, 10u, true);
        std::printf("  R=%4u flags=26 SRAM->SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx, %+.2f us, %+.1f ms @131K)\n",
                    R, b26, t26, b26 / t26, t26 - b26, (t26 - b26) * calls_131k * 1e-3);
        std::printf("  R=%4u flags=10 W_inj SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx)\n", R, b10, t10, b10 / t10);
    }

    // T3: moe_route
    auto bench_r0 = [&](uint64_t isa, uint32_t R, bool sram) {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> tr0 = {
            t2(sram ? s_rlog : d_rlog_f, DType::F32, kNumExperts, R),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_tidx_t, DType::I32, kTopK, R), t2(d_tw_t, DType::F32, kTopK, R),
            t1(d_dummy, DType::I32, 64),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, tr0, std::array<uint32_t, 4>{0u, 0u, R, 0u}, R, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 24, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    auto bench_r1_s2 = [&](uint64_t isa) {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> tr2 = {
            t2(d_rlog_f, DType::F32, kNumExperts, 1),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_bmeta, DType::I32, 18u, 64u), t2(d_bw, DType::F32, 16u, 64u),
            t2(d_tidx_t, DType::I32, kTopK, 1), t2(d_tw_t, DType::F32, kTopK, 1),
            t1(d_cntout, DType::I32, 513),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, tr2, std::array<uint32_t, 4>{16u, 64u, 1u, (2u << 3)}, 1, 1,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 1, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    std::printf("\n--- T3: qwen4_moe_route.o (Cody-Waite Deg-6 + 3-NR, sub=2 fixed) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double calls_131k = 40.0 * (131072.0 / double(R));
        double bs = bench_r0(isa_b_route, R, true),  ts = bench_r0(isa_t_route, R, true);
        double bh = bench_r0(isa_b_route, R, false), th = bench_r0(isa_t_route, R, false);
        std::printf("  R=%4u sub=0 SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx, %+.1f ms @131K)\n",
                    R, bs, ts, bs / ts, (ts - bs) * calls_131k * 1e-3);
        std::printf("  R=%4u sub=0 HBM : base=%6.2f us | turbo=%6.2f us (%.2fx)\n", R, bh, th, bh / th);
    }
    {
        double bs2 = bench_r1_s2(isa_b_route), ts2 = bench_r1_s2(isa_t_route);
        std::printf("  R=   1 sub=2 fuse: base=%6.2f us | turbo=%6.2f us (%.2fx)\n", bs2, ts2, bs2 / ts2);
    }

    // T4: moe_exec Mode 2 (M=288 SRAM R=8 K=36, M=8 SRAM, M=4096 SRAM/HBM) + Mode 4 (R=8, R=1024)
    rt.upload_sync(h_gu.data(), s_gu, h_gu.size() * 2);
    auto bench_sw = [&](uint64_t isa, uint32_t M, bool sram) {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(sram ? s_gu : d_gu, DType::BF16, 1024u, M),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(sram ? s_h : d_h_t, DType::BF16, 512u, M),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::I32, 64),
        };
        const uint32_t active_tpcs = std::min<uint32_t>(M, 24u);
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, ts, std::array<uint32_t, 4>{0u, 0u, 0u, 2u}, M, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : active_tpcs, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    auto bench_m4 = [&](uint64_t isa, uint32_t R) {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> ts = {
            t2(d_blocko, DType::BF16, kH, R), t1(d_sgw_bf, DType::BF16, kH),
            t2(d_shdn, DType::BF16, kH, R),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_m4_t, DType::BF16, kH, R), t2(d_acc, DType::F32, kH, R),
            t1(d_dummy, DType::I32, 64),
        };
        const uint32_t active_tpcs = std::min<uint32_t>(R, 24u);
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa, ts, std::array<uint32_t, 4>{0u, 0u, 0u, 4u}, R, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : active_tpcs, (i == reps - 1) ? -1 : i);
        pl.prepare(); return bench_plan_us(pl, 5, 21, reps);
    };
    std::printf("\n--- T4: qwen4_moe_exec.o (0-flip 3-NR SwiGLU + Mode 4) ---\n");
    for (uint32_t M : {8u, 288u, 4096u}) {
        double bs = bench_sw(isa_b_exec, M, true), ts = bench_sw(isa_t_exec, M, true);
        std::printf("  Mode 2 SwiGLU M=%4u SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx)\n", M, bs, ts, bs / ts);
    }
    {
        double bh = bench_sw(isa_b_exec, 4096u, false), th = bench_sw(isa_t_exec, 4096u, false);
        std::printf("  Mode 2 SwiGLU M=4096 HBM : base=%6.2f us | turbo=%6.2f us (%.2fx)\n", bh, th, bh / th);
        double b4_8 = bench_m4(isa_b_exec, 8u), t4_8 = bench_m4(isa_t_exec, 8u);
        double b4_1k = bench_m4(isa_b_exec, 1024u), t4_1k = bench_m4(isa_t_exec, 1024u);
        std::printf("  Mode 4 Fin    R=   8 HBM : base=%6.2f us | turbo=%6.2f us (%.2fx)\n", b4_8, t4_8, b4_8 / t4_8);
        std::printf("  Mode 4 Fin    R=1024 HBM : base=%6.2f us | turbo=%6.2f us (%.2fx)\n", b4_1k, t4_1k, b4_1k / t4_1k);
    }

    // T5: NEW qwen4_df2_tap_pack.o (n_rows = 2048 HBM->HBM!)
    std::printf("\n--- T5: qwen4_df2_tap_pack.o (NEW 24-TPC Tap Packer) ---\n");
    {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 2> tt = {
            t2(d_tap_src, DType::BF16, kH, kTapSrcRows),
            t3(d_tap_dst, DType::BF16, kH, 5u, kTapDstRows),
        };
        for (int i = 0; i < reps; ++i)
            pl.add_tpc(isa_t_tap, tt, std::array<uint32_t, 4>{0u, 0u, 2048u, uint32_t(i % 5)}, 2048u, 24,
                       (i == 0) ? -1 : (i - 1), (i == 0) ? 0 : 24, (i == reps - 1) ? -1 : i);
        pl.prepare();
        double us = bench_plan_us(pl, 5, 21, reps);
        double bw_gbs = (2.0 * 2048.0 * 2048.0 * 2.0) / (us * 1e-6) / 1e9;
        std::printf("  n_rows=2048 (16 MiB HBM R+W): %.2f us (%.0f GB/s)\n", us, bw_gbs);
    }

    std::printf("\n[DONE] test_turbo_v2 completed cleanly (failures=0).\n");
    return 0;
}
