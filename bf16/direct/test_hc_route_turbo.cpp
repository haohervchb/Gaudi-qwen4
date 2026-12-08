// SPDX-License-Identifier: Apache-2.0
// Gaudi2 Card 1 (module_id = 1, NUMA 0 ONLY!) Parity & Roofline A/B Suite for:
//   Target 1: qwen4_hc_collapse.o  (Mode 2: flags=26 precomp_alpha, flags=10 W_inj, flags=2 !do_alpha)
//             + comparison vs qwen4_hc_fuse_pf.o Sub 1 (grid=16*R)
//   Target 2: qwen4_hc_norm_elem.o (Mode 1 hc_silu, Mode 0 hc_norm, Mode 3/5/6 parity)
//   Target 3: qwen4_moe_route.o    (sub=0 route_24tpc F32 & BF16, sub=1, sub=2 R=1, sub=3+4 R=8)
//   Probe 0:  Optional HW SFU ROM silicon probe (test_sig_builtin.o)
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

constexpr int kTargetModuleId         = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kBaseDir = qwen4_direct::bf16_path("kernels/build");
const std::string kMoeTurboDir = qwen4_direct::bf16_path("kernels/build_moe_turbo");
const std::string kHcRouteDir = qwen4_direct::bf16_path("kernels/build_hc_route_turbo");
const std::string kSfuProbeObj = qwen4_direct::bf16_path("kernels/build_hc_route_turbo/test_sig_builtin.o");

constexpr float    kEps        = 1e-6f;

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
static inline double sig64(double x) noexcept {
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

double bench_plan_us(DirectPlan& pl, int warmup = 5, int iters = 21, int reps = 1) {
    for (int i = 0; i < warmup; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        ts.push_back(pl.run() / double(reps));
    }
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

// Reference FP64 CPU router (EXACT softmax-before-top8 -> renorm, lowest-eid tiebreak!)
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
            int best = -1;
            double bv = -1.0;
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

int main(int argc, char** argv) {
    bool baseline_only = false;
    bool probe_sfu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--baseline") == 0) baseline_only = true;
        if (std::strcmp(argv[i], "--probe-sfu") == 0) probe_sfu = true;
    }

    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock lock(kTargetModuleId);
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    const uint64_t sram_base = rt.sram_base();
    const uint64_t sram_size = rt.sram_size();
    std::printf("[INIT] Card %d ready: SRAM base=0x%lx size=%.1f MiB sob=%u\n",
                kTargetModuleId, (unsigned long)sram_base, double(sram_size) / (1024.0 * 1024.0), rt.sob_count());

    // Allocate HBM workspace (128 MiB)
    const size_t kHbmBytes = 128ull * 1024 * 1024;
    DeviceMem arena_mem(sess.id(), kHbmBytes);
    const uint64_t hbm_base = arena_mem.addr();
    uint64_t hbm_cur = hbm_base;
    auto hbm_alloc = [&](size_t bytes) -> uint64_t {
        hbm_cur = (hbm_cur + 4095ull) & ~4095ull;
        uint64_t a = hbm_cur;
        hbm_cur += bytes;
        if (hbm_cur > hbm_base + kHbmBytes) throw std::runtime_error("HBM OOM");
        return a;
    };
    const uint64_t d_dummy = hbm_alloc(4096);

    // =========================================================================
    // Probe 0: Live-Silicon Gaudi2 HW SFU ROM (`sigmoid_bf16`, small_vlm = 1)
    // =========================================================================
    if (probe_sfu) {
        std::printf("\n=== PROBE 0: Gaudi2 HW SFU ROM (sigmoid_bf16, small_vlm auto-detect) ===\n");
        uint64_t isa_sfu = rt.load_tpc_elf(kSfuProbeObj);
        std::printf("  Loaded %s: small_vlm=%d text=%zu B\n",
                    kSfuProbeObj, int(rt.isa_uses_small_vlm(isa_sfu)), rt.isa_text_bytes(isa_sfu));
        uint64_t d_in  = hbm_alloc(4096);
        uint64_t d_out = hbm_alloc(4096);
        std::vector<uint16_t> h_in(128), h_out(128, 0);
        std::vector<double> ref(128);
        for (int i = 0; i < 128; ++i) {
            float x = -12.0f + 24.0f * float(i) / 127.0f;
            h_in[i] = f32_to_bf16(x);
            ref[i] = sig64(double(bf16_to_f32(h_in[i])));
        }
        rt.upload_sync(h_in.data(), d_in, 128 * 2);
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 2> ts = {t2(d_in, DType::BF16, 128, 1), t2(d_out, DType::BF16, 128, 1)};
        pl.add_tpc(isa_sfu, ts, {}, 1, 1, -1, 0, -1);
        pl.prepare();
        pl.run();
        rt.download_sync(d_out, h_out.data(), 128 * 2);
        ErrMetrics em = compare_bf16(h_out.data(), ref.data(), 128);
        std::printf("  HW SFU sigmoid_bf16 parity: max_abs=%.4e rel_L2=%.4e cos=%.8f nan=%zu\n",
                    em.max_abs, em.rel_l2, em.cos_sim, em.nan_inf);
        std::printf("  Sample points: x=%.2f->%.5f(ref %.5f), x=%.2f->%.5f(ref %.5f), x=%.2f->%.5f(ref %.5f)\n",
                    bf16_to_f32(h_in[0]), bf16_to_f32(h_out[0]), ref[0],
                    bf16_to_f32(h_in[64]), bf16_to_f32(h_out[64]), ref[64],
                    bf16_to_f32(h_in[127]), bf16_to_f32(h_out[127]), ref[127]);
    }

    // Load baseline ELFs + prior qwen4_hc_fuse_pf.o
    const uint64_t isa_base_col   = rt.load_tpc_elf(std::string(kBaseDir) + "/qwen4_hc_collapse.o");
    const uint64_t isa_base_norm  = rt.load_tpc_elf(std::string(kBaseDir) + "/qwen4_hc_norm_elem.o");
    const uint64_t isa_base_route = rt.load_tpc_elf(std::string(kBaseDir) + "/qwen4_moe_route.o");
    const uint64_t isa_pf_fuse    = rt.load_tpc_elf(std::string(kMoeTurboDir) + "/qwen4_hc_fuse_pf.o");

    uint64_t isa_turbo_col = 0, isa_turbo_norm = 0, isa_turbo_route = 0;
    if (!baseline_only) {
        isa_turbo_col   = rt.load_tpc_elf(std::string(kHcRouteDir) + "/qwen4_hc_collapse.o");
        isa_turbo_norm  = rt.load_tpc_elf(std::string(kHcRouteDir) + "/qwen4_hc_norm_elem.o");
        isa_turbo_route = rt.load_tpc_elf(std::string(kHcRouteDir) + "/qwen4_moe_route.o");
        std::printf("[INIT] Turbo ELFs: col(svlm=%d,%zuB) norm(svlm=%d,%zuB) route(svlm=%d,%zuB)\n",
                    int(rt.isa_uses_small_vlm(isa_turbo_col)), rt.isa_text_bytes(isa_turbo_col),
                    int(rt.isa_uses_small_vlm(isa_turbo_norm)), rt.isa_text_bytes(isa_turbo_norm),
                    int(rt.isa_uses_small_vlm(isa_turbo_route)), rt.isa_text_bytes(isa_turbo_route));
    }

    // SRAM layout for R=1024 (fits inside 48 MiB SRAM!):
    //   s_X_hat : 16 MiB  [8192, 1024] BF16
    //   s_hc_up : 16 MiB  [8192, 1024] BF16
    //   s_x_in  :  4 MiB  [2048, 1024] BF16
    //   s_extra :  8 MiB  (for raw_inj/alpha/hc_down/hc_u/router_logits/w_eff/block_out!)
    const uint64_t s_X_hat = sram_base;
    const uint64_t s_hc_up = s_X_hat + 16ull * 1024 * 1024;
    const uint64_t s_x_in  = s_hc_up + 16ull * 1024 * 1024;
    const uint64_t s_raw   = s_x_in  +  4ull * 1024 * 1024;  // 16 KiB
    const uint64_t s_alpha = s_raw   + 64ull * 1024;         // 16 KiB
    const uint64_t s_hcd   = s_alpha + 64ull * 1024;         // 512 KiB [256, 1024] BF16
    const uint64_t s_hcu   = s_hcd   +  1ull * 1024 * 1024;  // 512 KiB [256, 1024] BF16
    const uint64_t s_rlog  = s_hcu   +  1ull * 1024 * 1024;  // 1 MiB   [256, 1024] F32
    const uint64_t s_weff  = s_rlog  +  2ull * 1024 * 1024;  // 32 KiB  [8192] F32
    const uint64_t s_winj  = s_weff  + 64ull * 1024;         // 64 KiB  [8192, 4] BF16

    // HBM buffers for parity + HBM benchmarks
    const uint64_t d_X_hat   = hbm_alloc(16ull * 1024 * 1024);
    const uint64_t d_hc_up   = hbm_alloc(16ull * 1024 * 1024);
    const uint64_t d_x_in    = hbm_alloc(4ull * 1024 * 1024);
    const uint64_t d_raw     = hbm_alloc(64ull * 1024);
    const uint64_t d_alpha   = hbm_alloc(64ull * 1024);
    const uint64_t d_winj    = hbm_alloc(64ull * 1024);
    const uint64_t d_weff    = hbm_alloc(64ull * 1024);
    const uint64_t d_hcd     = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_hcu     = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_rlog_f  = hbm_alloc(2ull * 1024 * 1024);
    const uint64_t d_rlog_b  = hbm_alloc(1ull * 1024 * 1024);
    const uint64_t d_tidx    = hbm_alloc(64ull * 1024);
    const uint64_t d_tw      = hbm_alloc(64ull * 1024);
    const uint64_t d_bmeta   = hbm_alloc(512ull * 1024);
    const uint64_t d_bw      = hbm_alloc(512ull * 1024);
    const uint64_t d_ecnt    = hbm_alloc(64ull * 1024);
    const uint64_t d_cntout  = hbm_alloc(64ull * 1024);
    const uint64_t d_blocko  = hbm_alloc(4ull * 1024 * 1024);
    const uint64_t d_xout    = hbm_alloc(16ull * 1024 * 1024);

    // Populate realistic deterministic data
    std::mt19937 rng(20261205);
    std::normal_distribution<float> nd01(0.0f, 1.0f);
    std::normal_distribution<float> nd25(0.0f, 2.5f);
    std::uniform_real_distribution<float> ud_w(0.5f, 1.5f);

    const uint32_t Rmax = 1024u;
    std::vector<uint16_t> h_X_hat(size_t(Rmax) * kHcH);
    std::vector<uint16_t> h_hc_up(size_t(Rmax) * kHcH);
    std::vector<float>    h_raw(size_t(Rmax) * kHcCount);
    std::vector<uint16_t> h_winj(size_t(kHcCount) * kHcH);
    std::vector<float>    h_weff(kHcH);
    std::vector<uint16_t> h_hcd(size_t(Rmax) * kHcLowrank);
    std::vector<float>    h_rlog_f(size_t(Rmax) * kNumExperts);
    std::vector<uint16_t> h_rlog_b(size_t(Rmax) * kNumExperts);
    std::vector<uint16_t> h_blocko(size_t(Rmax) * kH);

    for (size_t i = 0; i < h_X_hat.size(); ++i) h_X_hat[i] = f32_to_bf16(nd01(rng));
    for (size_t i = 0; i < h_hc_up.size(); ++i) h_hc_up[i] = f32_to_bf16(nd25(rng));
    // Inject extreme values into first 2 rows of hc_up to test saturation [-87, +87]!
    for (int j = 0; j < 256; ++j) {
        h_hc_up[j] = f32_to_bf16(-50.0f + 100.0f * float(j) / 255.0f);
        h_hc_up[kHcH + j] = f32_to_bf16(-120.0f + 240.0f * float(j) / 255.0f);
    }
    for (size_t i = 0; i < h_raw.size(); ++i)   h_raw[i]   = nd25(rng);
    for (size_t i = 0; i < h_winj.size(); ++i)  h_winj[i]  = f32_to_bf16(nd01(rng) * 0.05f);
    for (size_t i = 0; i < h_weff.size(); ++i)  h_weff[i]  = ud_w(rng);
    for (size_t i = 0; i < h_hcd.size(); ++i)   h_hcd[i]   = f32_to_bf16(nd25(rng));
    for (size_t i = 0; i < h_blocko.size(); ++i) h_blocko[i] = f32_to_bf16(nd01(rng) * 0.5f);
    for (size_t i = 0; i < h_rlog_f.size(); ++i) {
        float v = nd25(rng);
        h_rlog_f[i] = v;
        h_rlog_b[i] = f32_to_bf16(v);
    }
    // Inject exact artificial ties in row 0, 1, 2, 3 of router logits to stress deterministic lowest-eid tie-break!
    for (int r = 0; r < 4; ++r) {
        float* row = h_rlog_f.data() + r * kNumExperts;
        row[17] = row[93] = row[205] = 8.5f;
        row[4]  = row[64] = row[128] = row[192] = 7.25f;
        row[255] = 7.25f;
        for (uint32_t e = 0; e < kNumExperts; ++e) h_rlog_b[r * kNumExperts + e] = f32_to_bf16(row[e]);
    }

    // Upload to BOTH HBM and SRAM!
    rt.upload_sync(h_X_hat.data(),  d_X_hat,  h_X_hat.size() * 2);
    rt.upload_sync(h_hc_up.data(),  d_hc_up,  h_hc_up.size() * 2);
    rt.upload_sync(h_raw.data(),    d_raw,    h_raw.size() * 4);
    rt.upload_sync(h_winj.data(),   d_winj,   h_winj.size() * 2);
    rt.upload_sync(h_weff.data(),   d_weff,   h_weff.size() * 4);
    rt.upload_sync(h_hcd.data(),    d_hcd,    h_hcd.size() * 2);
    rt.upload_sync(h_rlog_f.data(), d_rlog_f, h_rlog_f.size() * 4);
    rt.upload_sync(h_rlog_b.data(), d_rlog_b, h_rlog_b.size() * 2);
    rt.upload_sync(h_blocko.data(), d_blocko, h_blocko.size() * 2);

    rt.upload_sync(h_X_hat.data(),  s_X_hat,  h_X_hat.size() * 2);
    rt.upload_sync(h_hc_up.data(),  s_hc_up,  h_hc_up.size() * 2);
    rt.upload_sync(h_raw.data(),    s_raw,    h_raw.size() * 4);
    rt.upload_sync(h_winj.data(),   s_winj,   h_winj.size() * 2);
    rt.upload_sync(h_weff.data(),   s_weff,   h_weff.size() * 4);
    rt.upload_sync(h_hcd.data(),    s_hcd,    h_hcd.size() * 2);
    rt.upload_sync(h_rlog_f.data(), s_rlog,   h_rlog_f.size() * 4);

    const uint32_t eps_u = f32_bits(kEps);
    int failures = 0;

    // =========================================================================
    // PART 1: EXACT FP64 PARITY (when turbo ELFs are loaded)
    // =========================================================================
    if (!baseline_only) {
        std::printf("\n==================== PART 1: EXACT FP64 PARITY ====================\n");
        const uint32_t Rp = 256u;

        // 1a. qwen4_hc_collapse flags=26 (precomp_alpha), flags=10 (W_inj), flags=2 (!do_alpha)
        auto test_col_parity = [&](uint32_t flags, const char* label) {
            DirectPlan pl(rt);
            const bool precomp = ((flags & 16u) != 0u);
            const bool do_alpha = ((flags & 8u) != 0u);
            std::array<DirectTpcTensor, 6> tc = {
                t2(d_X_hat, DType::BF16, kHcH, Rp),
                t2(d_hc_up, DType::BF16, kHcH, Rp),
                precomp ? t2(d_raw, DType::F32, kHcCount, Rp) : t2(d_winj, DType::BF16, kHcH, kHcCount),
                t1(d_dummy, DType::F32, 64),
                t2(d_x_in, DType::BF16, kH, Rp),
                t2(d_alpha, DType::F32, kHcCount, Rp),
            };
            std::array<uint32_t, 2> sc = {eps_u, flags};
            pl.add_tpc(isa_turbo_col, tc, sc, Rp, 24, -1, 0, -1);
            pl.prepare();
            pl.run();
            std::vector<uint16_t> got_x(size_t(Rp) * kH);
            std::vector<float>    got_a(size_t(Rp) * kHcCount);
            rt.download_sync(d_x_in, got_x.data(), got_x.size() * 2);
            rt.download_sync(d_alpha, got_a.data(), got_a.size() * 4);

            std::vector<double> ref_x(size_t(Rp) * kH, 0.0);
            std::vector<double> ref_a(size_t(Rp) * kHcCount, 0.0);
            for (uint32_t r = 0; r < Rp; ++r) {
                for (uint32_t d = 0; d < kH; ++d) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < kHcCount; ++c) {
                        double x = bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                        double u = bf16_to_f32(h_hc_up[size_t(r) * kHcH + c * kH + d]);
                        acc += sig64(u) * x;
                    }
                    ref_x[size_t(r) * kH + d] = 0.25 * acc;
                }
                if (do_alpha) {
                    for (uint32_t c = 0; c < kHcCount; ++c) {
                        double raw = 0.0;
                        if (precomp) {
                            raw = h_raw[size_t(r) * kHcCount + c];
                        } else {
                            for (uint32_t k = 0; k < kHcH; ++k) {
                                raw += double(bf16_to_f32(h_X_hat[size_t(r) * kHcH + k])) *
                                       double(bf16_to_f32(h_winj[size_t(c) * kHcH + k]));
                            }
                        }
                        ref_a[size_t(r) * kHcCount + c] = 2.0 * sig64(0.25 * raw);
                    }
                }
            }
            ErrMetrics ex = compare_bf16(got_x.data(), ref_x.data(), ref_x.size());
            ErrMetrics ea = do_alpha ? compare_f32(got_a.data(), ref_a.data(), ref_a.size()) : ErrMetrics{};
            bool ok = (ex.nan_inf == 0 && ex.rel_l2 < 3.5e-3 && ex.cos_sim > 0.99999 &&
                       (!do_alpha || (ea.nan_inf == 0 && ea.rel_l2 < 1e-4 && ea.cos_sim > 0.999999)));
            if (!ok) ++failures;
            std::printf("  [%s] hc_collapse %-16s: x_in(rel=%.3e cos=%.8f max=%.3e) alpha(rel=%.3e max=%.3e)\n",
                        ok ? "PASS" : "FAIL", label, ex.rel_l2, ex.cos_sim, ex.max_abs, ea.rel_l2, ea.max_abs);
        };
        test_col_parity(26u, "flags=26 precomp");
        test_col_parity(10u, "flags=10 W_inj");
        test_col_parity(2u,  "flags=2 !alpha");

        // 1b. qwen4_hc_norm_elem Modes 0, 1, 3, 5, 6
        {
            // Mode 1: hc_silu_div4
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> ts = {
                t2(d_hcd, DType::BF16, kHcLowrank, Rp), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_hcu, DType::BF16, kHcLowrank, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, Rp, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            std::vector<uint16_t> got(size_t(Rp) * kHcLowrank);
            rt.download_sync(d_hcu, got.data(), got.size() * 2);
            std::vector<double> ref(got.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                double x = bf16_to_f32(h_hcd[i]);
                ref[i] = 0.25 * x * sig64(x);
            }
            ErrMetrics em = compare_bf16(got.data(), ref.data(), ref.size());
            bool ok = (em.nan_inf == 0 && em.rel_l2 < 3.0e-3 && em.cos_sim > 0.999995);
            if (!ok) ++failures;
            std::printf("  [%s] hc_norm_elem Mode 1 silu  : rel=%.3e cos=%.8f max=%.3e\n",
                        ok ? "PASS" : "FAIL", em.rel_l2, em.cos_sim, em.max_abs);
        }
        {
            // Mode 0: hc_norm_grp2048
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> tn = {
                t2(d_X_hat, DType::BF16, kHcH, Rp), t1(d_weff, DType::F32, kHcH),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xout, DType::BF16, kHcH, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * Rp, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            std::vector<uint16_t> got(size_t(Rp) * kHcH);
            rt.download_sync(d_xout, got.data(), got.size() * 2);
            std::vector<double> ref(got.size());
            for (uint32_t r = 0; r < Rp; ++r) {
                for (uint32_t c = 0; c < kHcCount; ++c) {
                    double ss = 0.0;
                    for (uint32_t d = 0; d < kH; ++d) {
                        double v = bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                        ss += v * v;
                    }
                    double rr = 1.0 / std::sqrt(ss / double(kH) + double(kEps));
                    for (uint32_t d = 0; d < kH; ++d) {
                        double v = bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]);
                        ref[size_t(r) * kHcH + c * kH + d] = v * rr * double(h_weff[c * kH + d]);
                    }
                }
            }
            ErrMetrics em = compare_bf16(got.data(), ref.data(), ref.size());
            bool ok = (em.nan_inf == 0 && em.rel_l2 < 3.0e-3 && em.cos_sim > 0.999995);
            if (!ok) ++failures;
            std::printf("  [%s] hc_norm_elem Mode 0 norm  : rel=%.3e cos=%.8f max=%.3e\n",
                        ok ? "PASS" : "FAIL", em.rel_l2, em.cos_sim, em.max_abs);
        }
        {
            // Mode 3: hc_res_inject
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 6> ti = {
                t2(d_X_hat, DType::BF16, kHcH, Rp), t2(d_blocko, DType::BF16, kH, Rp),
                t2(d_raw, DType::F32, kHcCount, Rp), t1(d_dummy, DType::F32, 64),
                t2(d_xout, DType::BF16, kHcH, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, ti, std::array<uint32_t, 2>{eps_u, 3u}, 4u * Rp, 24, -1, 0, -1);
            pl.prepare(); pl.run();
            std::vector<uint16_t> got(size_t(Rp) * kHcH);
            rt.download_sync(d_xout, got.data(), got.size() * 2);
            std::vector<double> ref(got.size());
            for (uint32_t r = 0; r < Rp; ++r) {
                for (uint32_t c = 0; c < kHcCount; ++c) {
                    double a = h_raw[size_t(r) * kHcCount + c];
                    for (uint32_t d = 0; d < kH; ++d) {
                        ref[size_t(r) * kHcH + c * kH + d] =
                            double(bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d])) +
                            a * double(bf16_to_f32(h_blocko[size_t(r) * kH + d]));
                    }
                }
            }
            ErrMetrics em = compare_bf16(got.data(), ref.data(), ref.size());
            bool ok = (em.nan_inf == 0 && em.rel_l2 < 3.0e-3 && em.cos_sim > 0.999995);
            if (!ok) ++failures;
            std::printf("  [%s] hc_norm_elem Mode 3 inj   : rel=%.3e cos=%.8f max=%.3e\n",
                        ok ? "PASS" : "FAIL", em.rel_l2, em.cos_sim, em.max_abs);
        }
        {
            // Mode 5: mtp_fc_broadcast_add & Mode 6: embed_repeat4
            DirectPlan pl5(rt);
            std::array<DirectTpcTensor, 6> t5 = {
                t2(d_blocko, DType::BF16, kH, Rp), t2(d_X_hat, DType::BF16, kHcH, Rp),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xout, DType::BF16, kHcH, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl5.add_tpc(isa_turbo_norm, t5, std::array<uint32_t, 2>{eps_u, 5u}, 4u * Rp, 24, -1, 0, -1);
            pl5.prepare(); pl5.run();
            std::vector<uint16_t> got5(size_t(Rp) * kHcH);
            rt.download_sync(d_xout, got5.data(), got5.size() * 2);
            std::vector<double> ref5(got5.size());
            for (uint32_t r = 0; r < Rp; ++r)
                for (uint32_t c = 0; c < kHcCount; ++c)
                    for (uint32_t d = 0; d < kH; ++d)
                        ref5[size_t(r) * kHcH + c * kH + d] =
                            double(bf16_to_f32(h_blocko[size_t(r) * kH + d])) +
                            double(bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d]));
            ErrMetrics e5 = compare_bf16(got5.data(), ref5.data(), ref5.size());
            bool ok5 = (e5.nan_inf == 0 && e5.rel_l2 < 3.0e-3);
            if (!ok5) ++failures;
            std::printf("  [%s] hc_norm_elem Mode 5 mtpadd: rel=%.3e cos=%.8f max=%.3e\n",
                        ok5 ? "PASS" : "FAIL", e5.rel_l2, e5.cos_sim, e5.max_abs);

            DirectPlan pl6(rt);
            std::array<DirectTpcTensor, 6> t6 = {
                t2(d_blocko, DType::BF16, kH, Rp), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xout, DType::BF16, kHcH, Rp), t1(d_dummy, DType::F32, 64),
            };
            pl6.add_tpc(isa_turbo_norm, t6, std::array<uint32_t, 2>{eps_u, 6u}, 4u * Rp, 24, -1, 0, -1);
            pl6.prepare(); pl6.run();
            std::vector<uint16_t> got6(size_t(Rp) * kHcH);
            rt.download_sync(d_xout, got6.data(), got6.size() * 2);
            size_t bad6 = 0;
            for (uint32_t r = 0; r < Rp; ++r)
                for (uint32_t c = 0; c < kHcCount; ++c)
                    for (uint32_t d = 0; d < kH; ++d)
                        if (got6[size_t(r) * kHcH + c * kH + d] != h_blocko[size_t(r) * kH + d]) ++bad6;
            bool ok6 = (bad6 == 0);
            if (!ok6) ++failures;
            std::printf("  [%s] hc_norm_elem Mode 6 rep4  : mismatches=%zu\n", ok6 ? "PASS" : "FAIL", bad6);
        }

        // 1c. qwen4_moe_route sub=0 (F32 & BF16, R=1024 incl. exact ties!), sub=1, sub=2 (R=1), sub=3+4 (R=8)
        auto test_route_sub0 = [&](uint32_t Rtest, bool bf16_in, const char* label) {
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> tr0 = {
                t2(bf16_in ? d_rlog_b : d_rlog_f, bf16_in ? DType::BF16 : DType::F32, kNumExperts, Rtest),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_tidx, DType::I32, kTopK, Rtest), t2(d_tw, DType::F32, kTopK, Rtest),
                t1(d_dummy, DType::I32, 64),
            };
            std::array<uint32_t, 4> sr0 = {0u, 0u, Rtest, bf16_in ? (1u << 5) : 0u};
            pl.add_tpc(isa_turbo_route, tr0, sr0, Rtest, 24, -1, 0, -1);
            pl.prepare(); pl.run();

            std::vector<int32_t> got_i(size_t(Rtest) * kTopK);
            std::vector<float>   got_w(size_t(Rtest) * kTopK);
            rt.download_sync(d_tidx, got_i.data(), got_i.size() * 4);
            rt.download_sync(d_tw,   got_w.data(), got_w.size() * 4);

            std::vector<double> dlog(size_t(Rtest) * kNumExperts);
            for (size_t i = 0; i < dlog.size(); ++i)
                dlog[i] = bf16_in ? double(bf16_to_f32(h_rlog_b[i])) : double(h_rlog_f[i]);
            std::vector<int32_t> ref_i(size_t(Rtest) * kTopK);
            std::vector<double>  ref_w(size_t(Rtest) * kTopK);
            ref_route_cpu(dlog.data(), Rtest, ref_i.data(), ref_w.data());

            size_t idx_mm = 0;
            for (size_t i = 0; i < got_i.size(); ++i) if (got_i[i] != ref_i[i]) ++idx_mm;
            ErrMetrics ew = compare_f32(got_w.data(), ref_w.data(), ref_w.size());
            bool ok = (idx_mm == 0 && ew.nan_inf == 0 && ew.rel_l2 < 1e-5 && ew.max_abs < 1e-5);
            if (!ok) ++failures;
            std::printf("  [%s] moe_route %-18s: top8_idx_mm=%zu/%zu  w(rel=%.3e max=%.3e cos=%.8f)\n",
                        ok ? "PASS" : "FAIL", label, idx_mm, got_i.size(), ew.rel_l2, ew.max_abs, ew.cos_sim);
        };
        test_route_sub0(1024u, false, "sub=0 F32 R=1024");
        test_route_sub0(513u,  false, "sub=0 F32 R=513"); // odd R to test remainder!
        test_route_sub0(256u,  true,  "sub=0 BF16 R=256");
        test_route_sub0(8u,    false, "sub=0 F32 R=8");

        // sub=2 (R=1 fused route+plan!)
        {
            const uint32_t cap = 16u, max_bins = 64u;
            DirectPlan pl(rt);
            std::array<DirectTpcTensor, 8> tr2 = {
                t2(d_rlog_f, DType::F32, kNumExperts, 1),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_bmeta, DType::I32, 2u + cap, max_bins), t2(d_bw, DType::F32, cap, max_bins),
                t2(d_tidx, DType::I32, kTopK, 1), t2(d_tw, DType::F32, kTopK, 1),
                t1(d_cntout, DType::I32, 513),
            };
            std::array<uint32_t, 4> sr2 = {cap, max_bins, 1u, (2u << 3)};
            pl.add_tpc(isa_turbo_route, tr2, sr2, 1, 1, -1, 0, -1);
            pl.prepare(); pl.run();
            std::vector<int32_t> got_i(kTopK), got_co(17);
            std::vector<float> got_w(kTopK);
            rt.download_sync(d_tidx, got_i.data(), kTopK * 4);
            rt.download_sync(d_tw, got_w.data(), kTopK * 4);
            rt.download_sync(d_cntout, got_co.data(), 17 * 4);
            std::vector<double> dlog(kNumExperts);
            for (uint32_t e = 0; e < kNumExperts; ++e) dlog[e] = h_rlog_f[e];
            std::vector<int32_t> ref_i(kTopK); std::vector<double> ref_w(kTopK);
            ref_route_cpu(dlog.data(), 1, ref_i.data(), ref_w.data());
            size_t mm = 0;
            for (uint32_t k = 0; k < kTopK; ++k) if (got_i[k] != ref_i[k]) ++mm;
            ErrMetrics ew = compare_f32(got_w.data(), ref_w.data(), kTopK);
            bool ok = (mm == 0 && got_co[0] == 8 && ew.rel_l2 < 1e-5);
            if (!ok) ++failures;
            std::printf("  [%s] moe_route sub=2 R=1 fused  : idx_mm=%zu n_bins=%d w_rel=%.3e\n",
                        ok ? "PASS" : "FAIL", mm, got_co[0], ew.rel_l2);
        }

        // sub=0 + sub=3 + sub=4 (R=8 decode full pipeline!) vs baseline sub=0 + sub=3 + sub=4!
        {
            const uint32_t R8 = 8u, cap = 8u, max_bins = 64u;
            auto run_r8_pipe = [&](uint64_t isa, std::vector<int32_t>& co_out, std::vector<int32_t>& bm_out, std::vector<float>& bw_out) {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 8> tr0 = {
                    t2(d_rlog_f, DType::F32, kNumExperts, R8),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t2(d_tidx, DType::I32, kTopK, R8), t2(d_tw, DType::F32, kTopK, R8),
                    t1(d_dummy, DType::I32, 64),
                };
                std::array<DirectTpcTensor, 8> tr3 = {
                    t1(d_tidx, DType::I32, 8u * R8), t1(d_tw, DType::F32, 8u * R8),
                    t1(d_dummy, DType::F32, 64),
                    t2(d_bmeta, DType::I32, 2u + cap, kNumExperts), t2(d_bw, DType::F32, cap, kNumExperts),
                    t1(d_ecnt, DType::I32, kNumExperts), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64),
                };
                std::array<DirectTpcTensor, 8> tr4 = {
                    t1(d_ecnt, DType::I32, kNumExperts),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_cntout, DType::I32, 513),
                };
                pl.add_tpc(isa, tr0, std::array<uint32_t, 4>{0u, 0u, R8, 0u}, R8, 24, -1, 0, 0);
                pl.add_tpc(isa, tr3, std::array<uint32_t, 4>{cap, max_bins, R8, (3u << 3)}, 256u, 24, 0, R8, 1);
                pl.add_tpc(isa, tr4, std::array<uint32_t, 4>{cap, max_bins, R8, (1u << 6)}, 1u, 1, 1, 24u, -1);
                pl.prepare(); pl.run();
                co_out.resize(513); bm_out.resize(size_t(2u + cap) * kNumExperts); bw_out.resize(size_t(cap) * kNumExperts);
                rt.download_sync(d_cntout, co_out.data(), co_out.size() * 4);
                rt.download_sync(d_bmeta,  bm_out.data(), bm_out.size() * 4);
                rt.download_sync(d_bw,     bw_out.data(), bw_out.size() * 4);
            };
            std::vector<int32_t> co_b, bm_b, co_t, bm_t;
            std::vector<float> bw_b, bw_t;
            run_r8_pipe(isa_base_route, co_b, bm_b, bw_b);
            run_r8_pipe(isa_turbo_route, co_t, bm_t, bw_t);
            int nb = co_b[0];
            bool ok = (nb > 0 && co_t[0] == nb);
            for (int i = 1; ok && i <= 2 * nb; ++i) if (co_t[i] != co_b[i]) ok = false;
            double max_wdiff = 0.0;
            for (int b = 0; ok && b < nb; ++b) {
                int e = co_b[1 + 2 * b], cnt = co_b[2 + 2 * b];
                if (bm_t[e * (2 + cap) + 0] != e || bm_t[e * (2 + cap) + 1] != cnt) ok = false;
                for (int m = 0; ok && m < cnt; ++m) {
                    if (bm_t[e * (2 + cap) + 2 + m] != bm_b[e * (2 + cap) + 2 + m]) ok = false;
                    double wd = std::abs(double(bw_t[e * cap + m]) - double(bw_b[e * cap + m]));
                    if (wd > max_wdiff) max_wdiff = wd;
                }
            }
            if (max_wdiff > 1e-5) ok = false;
            if (!ok) ++failures;
            std::printf("  [%s] moe_route sub=0+3+4 R=8    : active_bins=%d (base=%d) max_w_diff=%.3e\n",
                        ok ? "PASS" : "FAIL", co_t[0], co_b[0], max_wdiff);
        }

        // sub=1 (R=8 1-TPC planner) vs baseline!
        {
            const uint32_t R8 = 8u, cap = 8u, max_bins = 64u;
            auto run_sub1 = [&](uint64_t isa, std::vector<int32_t>& co_out) {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 8> tr0 = {
                    t2(d_rlog_f, DType::F32, kNumExperts, R8),
                    t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t2(d_tidx, DType::I32, kTopK, R8), t2(d_tw, DType::F32, kTopK, R8),
                    t1(d_dummy, DType::I32, 64),
                };
                std::array<DirectTpcTensor, 8> tr1 = {
                    t2(d_tidx, DType::I32, kTopK, R8), t2(d_tw, DType::F32, kTopK, R8),
                    t1(d_dummy, DType::F32, 64),
                    t2(d_bmeta, DType::I32, 2u + cap, max_bins), t2(d_bw, DType::F32, cap, max_bins),
                    t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                    t1(d_cntout, DType::I32, 513),
                };
                pl.add_tpc(isa, tr0, std::array<uint32_t, 4>{0u, 0u, R8, 0u}, R8, 24, -1, 0, 0);
                pl.add_tpc(isa, tr1, std::array<uint32_t, 4>{cap, max_bins, R8, (1u << 3)}, 1u, 1, 0, R8, -1);
                pl.prepare(); pl.run();
                co_out.resize(1 + 2 * max_bins);
                rt.download_sync(d_cntout, co_out.data(), co_out.size() * 4);
            };
            std::vector<int32_t> c_b, c_t;
            run_sub1(isa_base_route, c_b);
            run_sub1(isa_turbo_route, c_t);
            bool ok = (c_b[0] > 0 && c_t[0] == c_b[0]);
            for (int i = 1; ok && i <= 2 * c_b[0]; ++i) if (c_t[i] != c_b[i]) ok = false;
            if (!ok) ++failures;
            std::printf("  [%s] moe_route sub=0+1 R=8      : active_bins=%d (base=%d)\n",
                        ok ? "PASS" : "FAIL", c_t[0], c_b[0]);
        }

        // 1d. CRITICAL PRODUCTION SAFETY TEST: Mixed small_vlm=0 -> small_vlm=1 -> small_vlm=0 in ONE DirectPlan!
        // Chains: Stage 0: hc_norm Mode 0 (svlm=0, 24 KiB Large-VLM)
        //      -> Stage 1: hc_collapse flags=26 (svlm=1, Gaudi2 HW SFU ROM)
        //      -> Stage 2: hc_norm Mode 0 (svlm=0, 24 KiB Large-VLM again!)
        //      -> Stage 3: hc_norm Mode 3 (svlm=0)
        //      -> Stage 4: moe_route sub=0 (svlm=0)
        // Proves 0 hardware transition hazard when DirectRuntime auto-switches kernel_config.small_vlm 0->1->0!
        {
            const uint32_t Rm = 64u;
            const uint64_t d_xout2 = hbm_alloc(size_t(Rm) * kHcH * 2);
            const uint64_t d_xinj  = hbm_alloc(size_t(Rm) * kHcH * 2);
            DirectPlan pl(rt);
            // Stage 0: Mode 0 (svlm=0) -> d_xout
            std::array<DirectTpcTensor, 6> ts0 = {
                t2(d_X_hat, DType::BF16, kHcH, Rm), t1(d_weff, DType::F32, kHcH),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xout,  DType::BF16, kHcH, Rm), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, ts0, std::array<uint32_t, 2>{eps_u, 0u}, 4u * Rm, 24, -1, 0, 0);
            // Stage 1: hc_collapse flags=26 (svlm=1) reading d_xout -> d_x_in, d_alpha
            std::array<DirectTpcTensor, 6> ts1 = {
                t2(d_xout,  DType::BF16, kHcH, Rm), t2(d_hc_up, DType::BF16, kHcH, Rm),
                t2(d_raw,   DType::F32,  kHcCount, Rm), t1(d_dummy, DType::F32, 64),
                t2(d_x_in,  DType::BF16, kH, Rm), t2(d_alpha, DType::F32, kHcCount, Rm),
            };
            pl.add_tpc(isa_turbo_col, ts1, std::array<uint32_t, 2>{eps_u, 26u}, Rm, 24, 0, 24, 1);
            // Stage 2: Mode 0 (svlm=0) AGAIN immediately after svlm=1 -> d_xout2 (must be BIT-EXACT == d_xout!)
            std::array<DirectTpcTensor, 6> ts2 = {
                t2(d_X_hat, DType::BF16, kHcH, Rm), t1(d_weff, DType::F32, kHcH),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_xout2, DType::BF16, kHcH, Rm), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, ts2, std::array<uint32_t, 2>{eps_u, 0u}, 4u * Rm, 24, 1, 24, 2);
            // Stage 3: Mode 3 (svlm=0) using d_alpha from Stage 1 -> d_xinj
            std::array<DirectTpcTensor, 6> ts3 = {
                t2(d_X_hat,  DType::BF16, kHcH, Rm), t2(d_blocko, DType::BF16, kH, Rm),
                t2(d_alpha,  DType::F32,  kHcCount, Rm), t1(d_dummy, DType::F32, 64),
                t2(d_xinj,   DType::BF16, kHcH, Rm), t1(d_dummy, DType::F32, 64),
            };
            pl.add_tpc(isa_turbo_norm, ts3, std::array<uint32_t, 2>{eps_u, 3u}, 4u * Rm, 24, 2, 24, 3);
            // Stage 4: moe_route sub=0 (svlm=0) -> d_tidx, d_tw
            std::array<DirectTpcTensor, 8> ts4 = {
                t2(d_rlog_f, DType::F32, kNumExperts, Rm),
                t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
                t2(d_tidx, DType::I32, kTopK, Rm), t2(d_tw, DType::F32, kTopK, Rm),
                t1(d_dummy, DType::I32, 64),
            };
            pl.add_tpc(isa_turbo_route, ts4, std::array<uint32_t, 4>{0u, 0u, Rm, 0u}, Rm, 24, 3, 24, -1);
            pl.prepare();
            pl.run();

            std::vector<uint16_t> g_s0(size_t(Rm) * kHcH), g_s2(size_t(Rm) * kHcH);
            std::vector<uint16_t> g_xin(size_t(Rm) * kH), g_xinj(size_t(Rm) * kHcH);
            std::vector<float>    g_alp(size_t(Rm) * kHcCount), g_tw(size_t(Rm) * kTopK);
            std::vector<int32_t>  g_ti(size_t(Rm) * kTopK);
            rt.download_sync(d_xout,  g_s0.data(),   g_s0.size() * 2);
            rt.download_sync(d_xout2, g_s2.data(),   g_s2.size() * 2);
            rt.download_sync(d_x_in,  g_xin.data(),  g_xin.size() * 2);
            rt.download_sync(d_alpha, g_alp.data(),  g_alp.size() * 4);
            rt.download_sync(d_xinj,  g_xinj.data(), g_xinj.size() * 2);
            rt.download_sync(d_tidx,  g_ti.data(),   g_ti.size() * 4);
            rt.download_sync(d_tw,    g_tw.data(),   g_tw.size() * 4);

            size_t svlm_bit_mm = 0;
            for (size_t i = 0; i < g_s0.size(); ++i) if (g_s0[i] != g_s2[i]) ++svlm_bit_mm;
            // Verify Stage 1 (x_in, alpha) against FP64 reference using Stage 0's output g_s0!
            std::vector<double> r_xin(size_t(Rm) * kH, 0.0), r_alp(size_t(Rm) * kHcCount, 0.0);
            for (uint32_t r = 0; r < Rm; ++r) {
                for (uint32_t d = 0; d < kH; ++d) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < kHcCount; ++c) {
                        double x = bf16_to_f32(g_s0[size_t(r) * kHcH + c * kH + d]);
                        double u = bf16_to_f32(h_hc_up[size_t(r) * kHcH + c * kH + d]);
                        acc += sig64(u) * x;
                    }
                    r_xin[size_t(r) * kH + d] = 0.25 * acc;
                }
                for (uint32_t c = 0; c < kHcCount; ++c)
                    r_alp[size_t(r) * kHcCount + c] = 2.0 * sig64(0.25 * double(h_raw[size_t(r) * kHcCount + c]));
            }
            ErrMetrics exin = compare_bf16(g_xin.data(), r_xin.data(), r_xin.size());
            ErrMetrics ealp = compare_f32(g_alp.data(), r_alp.data(), r_alp.size());
            // Verify Stage 3 (Mode 3 inject) using Stage 1's alpha!
            std::vector<double> r_inj(size_t(Rm) * kHcH);
            for (uint32_t r = 0; r < Rm; ++r)
                for (uint32_t c = 0; c < kHcCount; ++c) {
                    const double a = r_alp[size_t(r) * kHcCount + c];
                    for (uint32_t d = 0; d < kH; ++d)
                        r_inj[size_t(r) * kHcH + c * kH + d] =
                            double(bf16_to_f32(h_X_hat[size_t(r) * kHcH + c * kH + d])) +
                            a * double(bf16_to_f32(h_blocko[size_t(r) * kH + d]));
                }
            ErrMetrics einj = compare_bf16(g_xinj.data(), r_inj.data(), r_inj.size());
            // Verify Stage 4 (moe_route) exact top-8!
            std::vector<double> dlog(size_t(Rm) * kNumExperts);
            for (size_t i = 0; i < dlog.size(); ++i) dlog[i] = double(h_rlog_f[i]);
            std::vector<int32_t> r_ti(size_t(Rm) * kTopK);
            std::vector<double>  r_tw(size_t(Rm) * kTopK);
            ref_route_cpu(dlog.data(), Rm, r_ti.data(), r_tw.data());
            size_t r_mm = 0;
            for (size_t i = 0; i < g_ti.size(); ++i) if (g_ti[i] != r_ti[i]) ++r_mm;
            ErrMetrics etw = compare_f32(g_tw.data(), r_tw.data(), r_tw.size());

            bool ok_mix = (svlm_bit_mm == 0 && exin.rel_l2 < 5e-3 && ealp.rel_l2 < 1e-4 &&
                           einj.rel_l2 < 3e-3 && r_mm == 0 && etw.rel_l2 < 1e-5);
            if (!ok_mix) ++failures;
            std::printf("  [%s] MIXED svlm 0->1->0->0->0 : s0==s2 bit_mm=%zu/%zu xin=%.3e alp=%.3e inj=%.3e route_mm=%zu\n",
                        ok_mix ? "PASS" : "FAIL", svlm_bit_mm, g_s0.size(), exin.rel_l2, ealp.rel_l2, einj.rel_l2, r_mm);
        }

        std::printf("  ==> PART 1 SUMMARY: failures=%d\n", failures);
        if (failures > 0) return 1;
    }

    // =========================================================================
    // PART 2: SILICON BENCHMARKS ON CARD 1 (Back-to-back SOB-chained reps!)
    // =========================================================================
    std::printf("\n==================== PART 2: CARD 1 SILICON BENCHMARKS ====================\n");

    // Helper: benchmark hc_collapse (reps back-to-back in 1 plan!)
    auto bench_col = [&](uint64_t isa, uint32_t R, uint32_t flags, bool sram_out, bool is_pf_sub1) -> double {
        const int reps = (R >= 1024) ? 16 : 32;
        DirectPlan pl(rt);
        const bool precomp = ((flags & 16u) != 0u) || is_pf_sub1;
        std::array<DirectTpcTensor, 6> tc = {
            t2(s_X_hat, DType::BF16, kHcH, R),
            t2(s_hc_up, DType::BF16, kHcH, R),
            precomp ? t2(s_raw, DType::F32, kHcCount, R) : t2(s_winj, DType::BF16, kHcH, kHcCount),
            t1(d_dummy, DType::F32, 64),
            t2(sram_out ? s_x_in : d_x_in, DType::BF16, kH, R),
            t2(sram_out ? s_alpha : d_alpha, DType::F32, kHcCount, R),
        };
        std::array<uint32_t, 2> sc = {eps_u, is_pf_sub1 ? (1u | (1u << 2)) : flags};
        const uint32_t grid = is_pf_sub1 ? (16u * R) : R;
        const uint32_t sigs = std::min(grid, 24u);
        for (int k = 0; k < reps; ++k) {
            pl.add_tpc(isa, tc, sc, grid, 24, (k == 0) ? -1 : (k - 1), (k == 0) ? 0u : sigs, (k + 1 < reps) ? k : -1);
        }
        pl.prepare();
        return bench_plan_us(pl, 5, 21, reps);
    };

    std::printf("\n--- Target 1: qwen4_hc_collapse.o (SRAM inputs!) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double b26_s = bench_col(isa_base_col, R, 26u, true,  false);
        double b26_h = bench_col(isa_base_col, R, 26u, false, false);
        double b10_s = bench_col(isa_base_col, R, 10u, true,  false);
        double pf1_s = bench_col(isa_pf_fuse,  R, 26u, true,  true);
        if (!baseline_only) {
            double t26_s = bench_col(isa_turbo_col, R, 26u, true,  false);
            double t26_h = bench_col(isa_turbo_col, R, 26u, false, false);
            double t10_s = bench_col(isa_turbo_col, R, 10u, true,  false);
            std::printf("  R=%4u flags=26 SRAM->SRAM: base=%6.2f us | pf_Sub1=%6.2f us | turbo=%6.2f us (%.2fx, %+.2f us/call, %+.1f ms @131K)\n",
                        R, b26_s, pf1_s, t26_s, b26_s / t26_s, t26_s - b26_s,
                        (t26_s - b26_s) * 80.0 * (131072.0 / double(R)) / 1000.0);
            std::printf("  R=%4u flags=26 SRAM->HBM : base=%6.2f us | turbo=%6.2f us (%.2fx)\n",
                        R, b26_h, t26_h, b26_h / t26_h);
            std::printf("  R=%4u flags=10 W_inj SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx)\n",
                        R, b10_s, t10_s, b10_s / t10_s);
        } else {
            std::printf("  R=%4u flags=26 SRAM->SRAM: base=%6.2f us (%.2f us/tok @80x) | SRAM->HBM=%6.2f us | pf_Sub1=%6.2f us | flags=10=%6.2f us\n",
                        R, b26_s, b26_s * 80.0 / double(R), b26_h, pf1_s, b10_s);
        }
    }

    // Target 2: qwen4_hc_norm_elem.o (Mode 1 hc_silu & Mode 0 hc_norm, SRAM!)
    auto bench_hc_elem = [&](uint64_t isa, uint32_t R, uint32_t mode) -> double {
        const int reps = (mode == 1) ? 16 : 12;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 6> t{};
        uint32_t grid = R;
        if (mode == 1) {
            t = {t2(s_hcd, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64),
                 t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                 t2(s_hcu, DType::BF16, kHcLowrank, R), t1(d_dummy, DType::F32, 64)};
            grid = R;
        } else {
            t = {t2(s_X_hat, DType::BF16, kHcH, R), t1(s_weff, DType::F32, kHcH),
                 t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
                 t2(s_hc_up, DType::BF16, kHcH, R), t1(d_dummy, DType::F32, 64)};
            grid = 4u * R;
        }
        std::array<uint32_t, 2> s = {eps_u, mode};
        const uint32_t sigs = std::min(grid, 24u);
        for (int k = 0; k < reps; ++k) {
            pl.add_tpc(isa, t, s, grid, 24, (k == 0) ? -1 : (k - 1), (k == 0) ? 0u : sigs, (k + 1 < reps) ? k : -1);
        }
        pl.prepare();
        return bench_plan_us(pl, 5, 21, reps);
    };

    std::printf("\n--- Target 2: qwen4_hc_norm_elem.o (SRAM!) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double bm1 = bench_hc_elem(isa_base_norm, R, 1u);
        double bm0 = bench_hc_elem(isa_base_norm, R, 0u);
        if (!baseline_only) {
            double tm1 = bench_hc_elem(isa_turbo_norm, R, 1u);
            double tm0 = bench_hc_elem(isa_turbo_norm, R, 0u);
            std::printf("  R=%4u Mode 1 hc_silu SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx, %+.1f ms @131K)\n",
                        R, bm1, tm1, bm1 / tm1, (tm1 - bm1) * 80.0 * (131072.0 / double(R)) / 1000.0);
            std::printf("  R=%4u Mode 0 hc_norm SRAM: base=%6.2f us | turbo=%6.2f us (%.2fx, %+.1f ms @131K)\n",
                        R, bm0, tm0, bm0 / tm0, (tm0 - bm0) * 80.0 * (131072.0 / double(R)) / 1000.0);
        } else {
            std::printf("  R=%4u Mode 1 hc_silu SRAM: base=%6.2f us (%.2f ms @131K) | Mode 0 hc_norm SRAM: base=%6.2f us (%.2f ms @131K)\n",
                        R, bm1, bm1 * 80.0 * (131072.0 / double(R)) / 1000.0,
                        bm0, bm0 * 80.0 * (131072.0 / double(R)) / 1000.0);
        }
    }

    // Target 3: qwen4_moe_route.o (sub=0 SRAM & HBM @ R=512, 1024; sub=0+3+4 @ R=8; sub=2 @ R=1)
    auto bench_route_sub0 = [&](uint64_t isa, uint32_t R, bool sram_in) -> double {
        const int reps = 16;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> tr0 = {
            t2(sram_in ? s_rlog : d_rlog_f, DType::F32, kNumExperts, R),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_tidx, DType::I32, kTopK, R), t2(d_tw, DType::F32, kTopK, R),
            t1(d_dummy, DType::I32, 64),
        };
        std::array<uint32_t, 4> sr0 = {0u, 0u, R, 0u};
        const uint32_t sigs = std::min(R, 24u);
        for (int k = 0; k < reps; ++k) {
            pl.add_tpc(isa, tr0, sr0, R, 24, (k == 0) ? -1 : (k - 1), (k == 0) ? 0u : sigs, (k + 1 < reps) ? k : -1);
        }
        pl.prepare();
        return bench_plan_us(pl, 5, 21, reps);
    };

    auto bench_route_r8 = [&](uint64_t isa) -> double {
        const int reps = 12;
        const uint32_t R8 = 8u, cap = 8u, max_bins = 64u;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> tr0 = {
            t2(s_rlog, DType::F32, kNumExperts, R8),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_tidx, DType::I32, kTopK, R8), t2(d_tw, DType::F32, kTopK, R8),
            t1(d_dummy, DType::I32, 64),
        };
        std::array<DirectTpcTensor, 8> tr3 = {
            t1(d_tidx, DType::I32, 8u * R8), t1(d_tw, DType::F32, 8u * R8),
            t1(d_dummy, DType::F32, 64),
            t2(d_bmeta, DType::I32, 2u + cap, kNumExperts), t2(d_bw, DType::F32, cap, kNumExperts),
            t1(d_ecnt, DType::I32, kNumExperts), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64),
        };
        std::array<DirectTpcTensor, 8> tr4 = {
            t1(d_ecnt, DType::I32, kNumExperts),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_dummy, DType::I32, 64), t1(d_dummy, DType::F32, 64),
            t1(d_cntout, DType::I32, 513),
        };
        int sob = 0;
        for (int k = 0; k < reps; ++k) {
            int w = (k == 0) ? -1 : (sob - 1);
            uint32_t wt = (k == 0) ? 0u : 1u;
            int s0 = sob++, s3 = sob++;
            int s4 = (k + 1 < reps) ? sob++ : -1;
            pl.add_tpc(isa, tr0, std::array<uint32_t, 4>{0u, 0u, R8, 0u}, R8, 24, w, wt, s0);
            pl.add_tpc(isa, tr3, std::array<uint32_t, 4>{cap, max_bins, R8, (3u << 3)}, 256u, 24, s0, R8, s3);
            pl.add_tpc(isa, tr4, std::array<uint32_t, 4>{cap, max_bins, R8, (1u << 6)}, 1u, 1, s3, 24u, s4);
        }
        pl.prepare();
        return bench_plan_us(pl, 5, 21, reps);
    };

    auto bench_route_r1 = [&](uint64_t isa) -> double {
        const int reps = 12;
        const uint32_t cap = 16u, max_bins = 64u;
        DirectPlan pl(rt);
        std::array<DirectTpcTensor, 8> tr2 = {
            t2(s_rlog, DType::F32, kNumExperts, 1),
            t1(d_dummy, DType::F32, 64), t1(d_dummy, DType::F32, 64),
            t2(d_bmeta, DType::I32, 2u + cap, max_bins), t2(d_bw, DType::F32, cap, max_bins),
            t2(d_tidx, DType::I32, kTopK, 1), t2(d_tw, DType::F32, kTopK, 1),
            t1(d_cntout, DType::I32, 513),
        };
        for (int k = 0; k < reps; ++k) {
            pl.add_tpc(isa, tr2, std::array<uint32_t, 4>{cap, max_bins, 1u, (2u << 3)}, 1, 1,
                       (k == 0) ? -1 : (k - 1), (k == 0) ? 0u : 1u, (k + 1 < reps) ? k : -1);
        }
        pl.prepare();
        return bench_plan_us(pl, 5, 21, reps);
    };

    std::printf("\n--- Target 3: qwen4_moe_route.o (256-expert FP32 softmax + top-8!) ---\n");
    for (uint32_t R : {512u, 1024u}) {
        double bs = bench_route_sub0(isa_base_route, R, true);
        double bh = bench_route_sub0(isa_base_route, R, false);
        if (!baseline_only) {
            double ts = bench_route_sub0(isa_turbo_route, R, true);
            double th = bench_route_sub0(isa_turbo_route, R, false);
            std::printf("  R=%4u sub=0 SRAM : base=%6.2f us | turbo=%6.2f us (%.2fx, %+.1f ms @131K)\n",
                        R, bs, ts, bs / ts, (ts - bs) * 40.0 * (131072.0 / double(R)) / 1000.0);
            std::printf("  R=%4u sub=0 HBM  : base=%6.2f us | turbo=%6.2f us (%.2fx)\n",
                        R, bh, th, bh / th);
        } else {
            std::printf("  R=%4u sub=0 SRAM : base=%6.2f us (%.2f ms @131K) | HBM=%6.2f us\n",
                        R, bs, bs * 40.0 * (131072.0 / double(R)) / 1000.0, bh);
        }
    }
    {
        double b8 = bench_route_r8(isa_base_route);
        double b1 = bench_route_r1(isa_base_route);
        if (!baseline_only) {
            double t8 = bench_route_r8(isa_turbo_route);
            double t1_us = bench_route_r1(isa_turbo_route);
            std::printf("  R=   8 sub=0+3+4  : base=%6.2f us/L (%.2f ms/40L) | turbo=%6.2f us/L (%.2f ms/40L, %.2fx, %+.3f ms/step)\n",
                        b8, b8 * 40.0 / 1000.0, t8, t8 * 40.0 / 1000.0, b8 / t8, (t8 - b8) * 40.0 / 1000.0);
            std::printf("  R=   1 sub=2 fused: base=%6.2f us/L (%.2f ms/40L) | turbo=%6.2f us/L (%.2f ms/40L, %.2fx, %+.3f ms/step)\n",
                        b1, b1 * 40.0 / 1000.0, t1_us, t1_us * 40.0 / 1000.0, b1 / t1_us, (t1_us - b1) * 40.0 / 1000.0);
        } else {
            std::printf("  R=   8 sub=0+3+4  : base=%6.2f us/L (%.2f ms/40L)\n", b8, b8 * 40.0 / 1000.0);
            std::printf("  R=   1 sub=2 fused: base=%6.2f us/L (%.2f ms/40L)\n", b1, b1 * 40.0 / 1000.0);
        }
    }

    std::printf("\n[DONE] test_hc_route_turbo completed cleanly (failures=%d).\n", failures);
    return failures ? 1 : 0;
}
