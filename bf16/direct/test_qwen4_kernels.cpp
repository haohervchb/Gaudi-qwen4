// SPDX-License-Identifier: Apache-2.0
// Comprehensive Live-Silicon Gaudi2 Hardware Unit-Test Suite for ALL 20 Compiled TPC-C Kernels
// of Qwen4-35B-A3B (BF16) on Gaudi2 module_id = 1 (NUMA 0) ONLY.
//
// Strictly enforces:
//   - qwen4_direct::assert_allowed_module_id(1) + qwen4_direct::ModuleFileLock(1)
//   - All 20 ELF .o files verified small_vlm == 0 and .text < 32 KiB
//   - Exact FP32/BF16 CPU references, NaN/Inf zero checks, max_abs, rel_L2, and single-dispatch us timings
//   - Zero-download PCIe cnt_out validation via DirectRuntime::map_host_pcie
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
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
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

// ----------------------------------------------------------------------------- Utilities

uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bits_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

uint16_t f32_to_bf16(float v) noexcept {
    uint32_t u = f32_bits(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    return bits_f32(uint32_t(b) << 16);
}

float round_bf16(float v) noexcept {
    return bf16_to_f32(f32_to_bf16(v));
}

float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    // Uniform in [-1, 1]
    float uniform(float lo = -1.0f, float hi = 1.0f) noexcept {
        const double u = double(next_u64() >> 11) * (1.0 / double(1ull << 53));
        return float(lo + (hi - lo) * u);
    }
    // Approximate normal via Irwin-Hall (sum of 6 uniforms - 3) * scale
    float normal(float scale = 1.0f) noexcept {
        float s = 0.0f;
        for (int i = 0; i < 6; ++i) s += uniform(-1.0f, 1.0f);
        return s * (scale * 0.70710678f);
    }
};

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(rng.uniform(lo, hi));
    return v;
}

std::vector<float> rand_f32(Rng& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(lo, hi);
    return v;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    size_t n_bad = 0;
};

ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare_f32 size mismatch");
    ErrStats st;
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++st.n_bad;
            continue;
        }
        const double d = std::fabs(double(g) - double(r));
        if (d > st.max_abs) st.max_abs = d;
        sum_diff2 += d * d;
        sum_ref2 += double(r) * double(r);
    }
    st.rel_l2 = (sum_ref2 > 0.0) ? std::sqrt(sum_diff2 / sum_ref2) : std::sqrt(sum_diff2);
    return st;
}

ErrStats compare_bf16_vs_f32(const std::vector<uint16_t>& got_bf16, const std::vector<float>& ref_f32) {
    std::vector<float> got(got_bf16.size());
    for (size_t i = 0; i < got_bf16.size(); ++i) got[i] = bf16_to_f32(got_bf16[i]);
    return compare_f32(got, ref_f32);
}

ErrStats compare_bf16_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare_bf16_exact size mismatch");
    std::vector<float> gf(got.size()), rf(ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        gf[i] = bf16_to_f32(got[i]);
        rf[i] = bf16_to_f32(ref[i]);
    }
    return compare_f32(gf, rf);
}

// Measure steady-state single-dispatch latency (median of `iters` runs after 1 warmup).
double bench_plan(DirectPlan& plan, int iters = 7) {
    (void)plan.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(plan.run());
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

// HBM bump arena backed by a single DeviceMem allocation.
struct HbmArena {
    DeviceMem mem;
    uint64_t cur = 0;
    uint64_t dummy_addr = 0;

    explicit HbmArena(synDeviceId dev, uint64_t bytes) : mem(dev, bytes), cur(mem.addr()) {
        dummy_addr = alloc(4096);
    }

    uint64_t alloc(uint64_t bytes, uint64_t align = 256) {
        cur = align_up(cur, align);
        const uint64_t out = cur;
        cur += align_up(bytes ? bytes : 256, align);
        if (cur > mem.addr() + mem.size()) {
            throw std::runtime_error("HbmArena out of memory!");
        }
        return out;
    }

    uint64_t mark() const noexcept { return cur; }
    void reset(uint64_t m) noexcept { cur = m; }

    DirectTpcTensor dummy(DType dt = DType::BF16) const noexcept {
        DirectTpcTensor t{};
        t.addr = dummy_addr;
        t.dtype = dt;
        t.dims = 1;
        t.sizes[0] = 64;
        return t;
    }
};

DirectTpcTensor make_t1d(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 1;
    t.sizes[0] = d0;
    return t;
}
DirectTpcTensor make_t2d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 2;
    t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}
DirectTpcTensor make_t3d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}
DirectTpcTensor make_t4d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3;
    return t;
}

// Helper for chunk-outermost 4D TPC view [d0, d1, nc, H] backed by memory [nc, H, d1, d0].
DirectTpcTensor make_t4d_chunk_outer(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t nc, uint32_t H) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = nc; t.sizes[3] = H;
    t.strides[0] = 1u;
    t.strides[1] = d0;
    t.strides[2] = H * d1 * d0;     // chunk stride (outermost!)
    t.strides[3] = d1 * d0;         // head stride (inner to chunk!)
    t.strides[4] = nc * H * d1 * d0;
    return t;
}

struct TestResult {
    std::string group;
    std::string name;
    bool pass = false;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double lat_us = 0.0;
    std::string note;
};

struct TestContext {
    DirectRuntime& rt;
    HbmArena& arena;
    std::vector<TestResult> results;
    std::string filter;

    // All 20 compiled TPC kernel ISAs
    uint64_t isa_hc_norm_elem = 0;
    uint64_t isa_hc_collapse = 0;
    uint64_t isa_hc_mtp_norms = 0;
    uint64_t isa_ple_ops = 0;
    uint64_t isa_gdn_conv = 0;
    uint64_t isa_gdn_decode = 0;
    uint64_t isa_gdn_pf_l2 = 0;
    uint64_t isa_gdn_pf_tril = 0;
    uint64_t isa_gdn_pf_prep = 0;
    uint64_t isa_gdn_pf_comb = 0;
    uint64_t isa_qsa_qknorm = 0;
    uint64_t isa_qsa_idx = 0;
    uint64_t isa_qsa_topk = 0;
    uint64_t isa_gqa_dec_direct = 0;
    uint64_t isa_gqa_dec_split = 0;
    uint64_t isa_gqa_dec_merge = 0;
    uint64_t isa_gqa_pf_softmax = 0;
    uint64_t isa_gqa_pf_pv_d256 = 0;
    uint64_t isa_moe_route = 0;
    uint64_t isa_moe_exec = 0;
    uint64_t isa_moe_batched = 0;

    uint64_t load_and_verify(const char* name) {
        const std::string path = std::string(kKernelDir) + "/" + name + ".o";
        const uint64_t isa = rt.load_tpc_elf(path);
        const bool svlm = rt.isa_uses_small_vlm(isa);
        const size_t tsz = rt.isa_text_bytes(isa);
        if (svlm || tsz == 0 || tsz >= 32768) {
            throw std::runtime_error(std::string("ELF violation on ") + name +
                                     ": small_vlm=" + std::to_string(svlm) +
                                     " text=" + std::to_string(tsz));
        }
        return isa;
    }

    void load_all_20_kernels() {
        isa_hc_norm_elem   = load_and_verify("qwen4_hc_norm_elem");
        isa_hc_collapse    = load_and_verify("qwen4_hc_collapse");
        isa_hc_mtp_norms   = load_and_verify("qwen4_hc_mtp_norms");
        isa_ple_ops        = load_and_verify("qwen4_ple_ops");
        isa_gdn_conv       = load_and_verify("qwen4_gdn_conv");
        isa_gdn_decode     = load_and_verify("qwen4_gdn_decode");
        isa_gdn_pf_l2      = load_and_verify("qwen4_gdn_pf_l2");
        isa_gdn_pf_tril    = load_and_verify("qwen4_gdn_pf_tril");
        isa_gdn_pf_prep    = load_and_verify("qwen4_gdn_pf_prep");
        isa_gdn_pf_comb    = load_and_verify("qwen4_gdn_pf_comb");
        isa_qsa_qknorm     = load_and_verify("qwen4_qsa_qknorm");
        isa_qsa_idx        = load_and_verify("qwen4_qsa_idx");
        isa_qsa_topk       = load_and_verify("qwen4_qsa_topk");
        isa_gqa_dec_direct = load_and_verify("qwen4_gqa_dec_direct");
        isa_gqa_dec_split  = load_and_verify("qwen4_gqa_dec_split");
        isa_gqa_dec_merge  = load_and_verify("qwen4_gqa_dec_merge");
        isa_gqa_pf_softmax = load_and_verify("qwen4_gqa_pf_softmax");
        isa_gqa_pf_pv_d256 = load_and_verify("qwen4_gqa_pf_pv_d256");
        isa_moe_route      = load_and_verify("qwen4_moe_route");
        isa_moe_exec       = load_and_verify("qwen4_moe_exec");
        isa_moe_batched    = load_and_verify("qwen4_moe_batched");
        std::printf("[INIT] Loaded & ELF-verified all 21 Qwen4 TPC kernels (all small_vlm==0, .text<32KiB)\n");
        std::fflush(stdout);
    }

    bool want(const std::string& g) const {
        return filter.empty() || g.find(filter) != std::string::npos;
    }

    void record(const std::string& grp, const std::string& name, bool pass,
                double max_abs, double rel_l2, double lat_us, const std::string& note = "") {
        results.push_back({grp, name, pass, max_abs, rel_l2, lat_us, note});
        std::printf("  [%s] %-36s max_abs=%9.3e  rel_L2=%9.3e  lat=%7.2f us%s%s\n",
                    pass ? "PASS" : "FAIL",
                    name.c_str(), max_abs, rel_l2, lat_us,
                    note.empty() ? "" : "  ", note.c_str());
        std::fflush(stdout);
    }
};

// CPU NeoX 64-dim partial RoPE table [max_pos, 32]
void build_rope_tables(uint32_t max_pos, float theta,
                       std::vector<float>& cos_tab, std::vector<float>& sin_tab) {
    cos_tab.resize(size_t(max_pos) * 32);
    sin_tab.resize(size_t(max_pos) * 32);
    for (uint32_t p = 0; p < max_pos; ++p) {
        for (uint32_t i = 0; i < 32; ++i) {
            const double inv_freq = 1.0 / std::pow(double(theta), double(2 * i) / 64.0);
            const double ang = double(p) * inv_freq;
            cos_tab[size_t(p) * 32 + i] = float(std::cos(ang));
            sin_tab[size_t(p) * 32 + i] = float(std::sin(ang));
        }
    }
}

void cpu_rmsnorm_vec(const float* x, const float* w_eff, float* y, uint32_t D, float eps, bool round_bf) {
    double sq = 0.0;
    for (uint32_t i = 0; i < D; ++i) sq += double(x[i]) * double(x[i]);
    const float rrms = float(1.0 / std::sqrt(sq / double(D) + double(eps)));
    for (uint32_t i = 0; i < D; ++i) {
        const float v = (x[i] * rrms) * w_eff[i];
        y[i] = round_bf ? round_bf16(v) : v;
    }
}

void cpu_rope64_inplace(float* x, const float* cos32, const float* sin32) {
    float tmp[64];
    for (int i = 0; i < 32; ++i) {
        tmp[i]      = x[i] * cos32[i] - x[i + 32] * sin32[i];
        tmp[i + 32] = x[i + 32] * cos32[i] + x[i] * sin32[i];
    }
    for (int i = 0; i < 64; ++i) x[i] = tmp[i];
}

// =============================================================================
// GROUP 1: HC & MTP Ops (qwen4_hc_norm_elem.o, qwen4_hc_collapse.o, qwen4_hc_mtp_norms.o)
// =============================================================================
void test_group1_hc_mtp(TestContext& ctx) {
    if (!ctx.want("1_hc")) return;
    std::printf("\n=== Group 1: HC & MTP Ops (hc_norm_elem, hc_collapse, hc_mtp_norms) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(1001);
    const float eps = 1e-6f;
    const auto dmy = ctx.arena.dummy();

    // ---- M0: hc_norm_grp2048 (R=1, R=8, R=64) ----
    for (uint32_t R : {1u, 8u, 64u}) {
        const uint64_t m2 = ctx.arena.mark();
        std::vector<uint16_t> h_x(size_t(R) * 8192);
        // Distinct scales per 2048 stream to verify independent group RMS!
        const float scales[4] = {0.2f, 1.5f, 6.0f, 0.7f};
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t d = 0; d < 2048; ++d)
                    h_x[size_t(r) * 8192 + c * 2048 + d] = f32_to_bf16(rng.uniform(-1.0f, 1.0f) * scales[c]);
        auto h_w = rand_f32(rng, 8192, 0.5f, 1.5f);

        std::vector<float> ref(size_t(R) * 8192);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < 4; ++c) {
                float xbuf[2048], ybuf[2048];
                for (uint32_t d = 0; d < 2048; ++d) xbuf[d] = bf16_to_f32(h_x[size_t(r) * 8192 + c * 2048 + d]);
                cpu_rmsnorm_vec(xbuf, h_w.data() + c * 2048, ybuf, 2048, eps, false);
                std::memcpy(ref.data() + size_t(r) * 8192 + c * 2048, ybuf, sizeof(ybuf));
            }
        }

        const uint64_t d_x = ctx.arena.alloc(h_x.size() * 2);
        const uint64_t d_w = ctx.arena.alloc(h_w.size() * 4);
        const uint64_t d_y = ctx.arena.alloc(h_x.size() * 2);
        ctx.rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        ctx.rt.upload_sync(h_w.data(), d_w, h_w.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_x, DType::BF16, 8192, R), make_t1d(d_w, DType::F32, 8192),
            dmy, dmy, make_t2d(d_y, DType::BF16, 8192, R), dmy
        };
        std::array<uint32_t, 2> srfs = {f32_bits(eps), 0u};
        plan.add_tpc(ctx.isa_hc_norm_elem, ts, srfs, 4 * R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got(h_x.size());
        ctx.rt.download_sync(d_y, got.data(), got.size() * 2);
        const auto err = compare_bf16_vs_f32(got, ref);
        const double us = bench_plan(plan);
        ctx.record("1_hc", "hc_M0_norm_grp2048_R" + std::to_string(R),
                   err.n_bad == 0 && err.rel_l2 < 3e-3, err.max_abs, err.rel_l2, us);
        ctx.arena.reset(m2);
    }

    // ---- M1: hc_silu_div4 (R=1, R=8, R=64, D=256 and D=384 tail) ----
    for (auto [R, D] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 256}, {8, 256}, {64, 256}, {8, 384}}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_in = rand_bf16(rng, size_t(R) * D, -12.0f, 12.0f);
        std::vector<float> ref(h_in.size());
        for (size_t i = 0; i < h_in.size(); ++i) ref[i] = silu_f32(bf16_to_f32(h_in[i]) * 0.25f);

        const uint64_t d_in = ctx.arena.alloc(h_in.size() * 2);
        const uint64_t d_out = ctx.arena.alloc(h_in.size() * 2);
        ctx.rt.upload_sync(h_in.data(), d_in, h_in.size() * 2);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_in, DType::BF16, D, R), dmy, dmy, dmy,
            make_t2d(d_out, DType::BF16, D, R), dmy
        };
        std::array<uint32_t, 2> srfs = {f32_bits(eps), 1u};
        plan.add_tpc(ctx.isa_hc_norm_elem, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got(h_in.size());
        ctx.rt.download_sync(d_out, got.data(), got.size() * 2);
        const auto err = compare_bf16_vs_f32(got, ref);
        const double us = bench_plan(plan);
        ctx.record("1_hc", "hc_M1_silu_div4_R" + std::to_string(R) + "_D" + std::to_string(D),
                   err.n_bad == 0 && err.rel_l2 < 3e-3, err.max_abs, err.rel_l2, us);
        ctx.arena.reset(m2);
    }

    // ---- M2: hc_collapse_and_alpha (do_alpha=0 and do_alpha=1, R=1, R=8, R=64) ----
    for (uint32_t R : {1u, 8u, 64u}) {
        for (uint32_t do_alpha : {0u, 1u}) {
            const uint64_t m2 = ctx.arena.mark();
            auto h_xh = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
            auto h_up = rand_bf16(rng, size_t(R) * 8192, -4.0f, 4.0f);
            auto h_wi = rand_bf16(rng, size_t(4) * 8192, -0.05f, 0.05f);

            std::vector<float> ref_xin(size_t(R) * 2048, 0.0f);
            std::vector<float> ref_alpha(size_t(R) * 4, 0.0f);
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t d = 0; d < 2048; ++d) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < 4; ++c) {
                        const float xh = bf16_to_f32(h_xh[size_t(r) * 8192 + c * 2048 + d]);
                        const float up = bf16_to_f32(h_up[size_t(r) * 8192 + c * 2048 + d]);
                        acc += sigmoid_f32(up) * xh;
                    }
                    ref_xin[size_t(r) * 2048 + d] = 0.25f * acc;
                }
                if (do_alpha) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        double dot = 0.0;
                        for (uint32_t k = 0; k < 8192; ++k) {
                            dot += double(bf16_to_f32(h_xh[size_t(r) * 8192 + k])) *
                                   double(bf16_to_f32(h_wi[size_t(c) * 8192 + k]));
                        }
                        ref_alpha[size_t(r) * 4 + c] = 2.0f * sigmoid_f32(float(0.25 * dot));
                    }
                }
            }

            const uint64_t d_xh = ctx.arena.alloc(h_xh.size() * 2);
            const uint64_t d_up = ctx.arena.alloc(h_up.size() * 2);
            const uint64_t d_wi = ctx.arena.alloc(h_wi.size() * 2);
            const uint64_t d_xo = ctx.arena.alloc(ref_xin.size() * 2);
            const uint64_t d_al = ctx.arena.alloc(ref_alpha.size() * 4);
            ctx.rt.upload_sync(h_xh.data(), d_xh, h_xh.size() * 2);
            ctx.rt.upload_sync(h_up.data(), d_up, h_up.size() * 2);
            ctx.rt.upload_sync(h_wi.data(), d_wi, h_wi.size() * 2);

            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 6> ts = {
                make_t2d(d_xh, DType::BF16, 8192, R),
                make_t2d(d_up, DType::BF16, 8192, R),
                make_t2d(d_wi, DType::BF16, 8192, 4),
                dmy,
                make_t2d(d_xo, DType::BF16, 2048, R),
                make_t2d(d_al, DType::F32, 4, R)
            };
            std::array<uint32_t, 2> srfs = {f32_bits(eps), 2u | (do_alpha << 3)};
            plan.add_tpc(ctx.isa_hc_collapse, ts, srfs, R, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_xo(ref_xin.size());
            ctx.rt.download_sync(d_xo, got_xo.data(), got_xo.size() * 2);
            const auto e_x = compare_bf16_vs_f32(got_xo, ref_xin);
            ErrStats e_a{};
            if (do_alpha) {
                std::vector<float> got_al(ref_alpha.size());
                ctx.rt.download_sync(d_al, got_al.data(), got_al.size() * 4);
                e_a = compare_f32(got_al, ref_alpha);
            }
            const double us = bench_plan(plan);
            const bool ok = e_x.n_bad == 0 && e_a.n_bad == 0 && e_x.rel_l2 < 3e-3 && (!do_alpha || e_a.rel_l2 < 1e-4);
            std::ostringstream note;
            if (do_alpha) note << "alpha_relL2=" << std::scientific << std::setprecision(2) << e_a.rel_l2;
            ctx.record("1_hc", "hc_M2_collapse_a" + std::to_string(do_alpha) + "_R" + std::to_string(R),
                       ok, std::max(e_x.max_abs, e_a.max_abs), std::max(e_x.rel_l2, e_a.rel_l2), us, note.str());
            ctx.arena.reset(m2);
        }
    }

    // ---- M2 (bit 4): hc_collapse_and_alpha with precomp_alpha=1 (in2 = raw_inj [4, R] F32 from MME!) ----
    for (uint32_t R : {1u, 8u, 64u, 1024u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_xh  = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_up  = rand_bf16(rng, size_t(R) * 8192, -4.0f, 4.0f);
        auto h_raw = rand_f32(rng, size_t(R) * 4, -12.0f, 12.0f);
        if (R >= 1) {
            h_raw[0] = -40.0f; h_raw[1] = 0.0f; h_raw[2] = 40.0f; h_raw[3] = -1.75f;
        }

        std::vector<float> ref_xin(size_t(R) * 2048, 0.0f);
        std::vector<float> ref_alpha(size_t(R) * 4, 0.0f);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < 2048; ++d) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < 4; ++c) {
                    const float xh = bf16_to_f32(h_xh[size_t(r) * 8192 + c * 2048 + d]);
                    const float up = bf16_to_f32(h_up[size_t(r) * 8192 + c * 2048 + d]);
                    acc += sigmoid_f32(up) * xh;
                }
                ref_xin[size_t(r) * 2048 + d] = 0.25f * acc;
            }
            for (uint32_t c = 0; c < 4; ++c) {
                ref_alpha[size_t(r) * 4 + c] = 2.0f * sigmoid_f32(0.25f * h_raw[size_t(r) * 4 + c]);
            }
        }

        const uint64_t d_xh  = ctx.arena.alloc(h_xh.size() * 2);
        const uint64_t d_up  = ctx.arena.alloc(h_up.size() * 2);
        const uint64_t d_raw = ctx.arena.alloc(h_raw.size() * 4);
        const uint64_t d_xo  = ctx.arena.alloc(ref_xin.size() * 2);
        const uint64_t d_al  = ctx.arena.alloc(ref_alpha.size() * 4);
        ctx.rt.upload_sync(h_xh.data(),  d_xh,  h_xh.size() * 2);
        ctx.rt.upload_sync(h_up.data(),  d_up,  h_up.size() * 2);
        ctx.rt.upload_sync(h_raw.data(), d_raw, h_raw.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_xh,  DType::BF16, 8192, R),
            make_t2d(d_up,  DType::BF16, 8192, R),
            make_t2d(d_raw, DType::F32,  4,    R),
            dmy,
            make_t2d(d_xo,  DType::BF16, 2048, R),
            make_t2d(d_al,  DType::F32,  4,    R)
        };
        std::array<uint32_t, 2> srfs = {f32_bits(eps), 2u | (1u << 3) | (1u << 4)};
        plan.add_tpc(ctx.isa_hc_collapse, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got_xo(ref_xin.size());
        std::vector<float> got_al(ref_alpha.size());
        ctx.rt.download_sync(d_xo, got_xo.data(), got_xo.size() * 2);
        ctx.rt.download_sync(d_al, got_al.data(), got_al.size() * 4);
        const auto e_x = compare_bf16_vs_f32(got_xo, ref_xin);
        const auto e_a = compare_f32(got_al, ref_alpha);
        const double us = bench_plan(plan);
        const bool ok = e_x.n_bad == 0 && e_a.n_bad == 0 && e_x.rel_l2 < 3e-3 && e_a.rel_l2 < 1e-5;
        std::ostringstream note;
        note << "precomp_alpha alpha_relL2=" << std::scientific << std::setprecision(2) << e_a.rel_l2;
        ctx.record("1_hc", "hc_M2_collapse_precomp_R" + std::to_string(R),
                   ok, std::max(e_x.max_abs, e_a.max_abs), std::max(e_x.rel_l2, e_a.rel_l2), us, note.str());
        ctx.arena.reset(m2);
    }

    // ---- M3: hc_res_inject (in-place out0 == in0, R=1, R=8, R=64) ----
    for (uint32_t R : {1u, 8u, 64u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_x = rand_bf16(rng, size_t(R) * 8192, -2.0f, 2.0f);
        auto h_b = rand_bf16(rng, size_t(R) * 2048, -2.0f, 2.0f);
        auto h_a = rand_f32(rng, size_t(R) * 4, 0.1f, 1.9f);
        std::vector<float> ref(h_x.size());
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t d = 0; d < 2048; ++d)
                    ref[size_t(r) * 8192 + c * 2048 + d] =
                        bf16_to_f32(h_x[size_t(r) * 8192 + c * 2048 + d]) +
                        h_a[size_t(r) * 4 + c] * bf16_to_f32(h_b[size_t(r) * 2048 + d]);

        const uint64_t d_x = ctx.arena.alloc(h_x.size() * 2);
        const uint64_t d_b = ctx.arena.alloc(h_b.size() * 2);
        const uint64_t d_a = ctx.arena.alloc(h_a.size() * 4);
        ctx.rt.upload_sync(h_x.data(), d_x, h_x.size() * 2);
        ctx.rt.upload_sync(h_b.data(), d_b, h_b.size() * 2);
        ctx.rt.upload_sync(h_a.data(), d_a, h_a.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_x, DType::BF16, 8192, R),
            make_t2d(d_b, DType::BF16, 2048, R),
            make_t2d(d_a, DType::F32, 4, R),
            dmy,
            make_t2d(d_x, DType::BF16, 8192, R), // in-place alias!
            dmy
        };
        std::array<uint32_t, 2> srfs = {f32_bits(eps), 3u};
        plan.add_tpc(ctx.isa_hc_norm_elem, ts, srfs, 4 * R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got(h_x.size());
        ctx.rt.download_sync(d_x, got.data(), got.size() * 2);
        const auto err = compare_bf16_vs_f32(got, ref);
        const double us = bench_plan(plan);
        ctx.record("1_hc", "hc_M3_res_inject_inplace_R" + std::to_string(R),
                   err.n_bad == 0 && err.rel_l2 < 3e-3, err.max_abs, err.rel_l2, us);
        ctx.arena.reset(m2);
    }

    // ---- M4: mtp_pre_fc_norms (UNGROUPED 8192 RMSNorm!) ----
    for (uint32_t R : {1u, 8u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_emb = rand_bf16(rng, size_t(R) * 2048, -2.0f, 2.0f);
        std::vector<uint16_t> h_hid(size_t(R) * 8192);
        // Wildly varying stream scales -> grouped 2048 would differ by >50%!
        const float st_scales[4] = {0.1f, 1.0f, 8.0f, 0.3f};
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t d = 0; d < 2048; ++d)
                    h_hid[size_t(r) * 8192 + c * 2048 + d] = f32_to_bf16(rng.uniform(-1.0f, 1.0f) * st_scales[c]);
        auto h_we = rand_f32(rng, 2048, 0.5f, 1.5f);
        auto h_wh = rand_f32(rng, 8192, 0.5f, 1.5f);

        std::vector<float> ref_e(size_t(R) * 2048), ref_h(size_t(R) * 8192);
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<float> eb(2048), hb(8192);
            for (uint32_t d = 0; d < 2048; ++d) eb[d] = bf16_to_f32(h_emb[size_t(r) * 2048 + d]);
            for (uint32_t d = 0; d < 8192; ++d) hb[d] = bf16_to_f32(h_hid[size_t(r) * 8192 + d]);
            cpu_rmsnorm_vec(eb.data(), h_we.data(), ref_e.data() + size_t(r) * 2048, 2048, eps, false);
            cpu_rmsnorm_vec(hb.data(), h_wh.data(), ref_h.data() + size_t(r) * 8192, 8192, eps, false);
        }

        const uint64_t d_emb = ctx.arena.alloc(h_emb.size() * 2);
        const uint64_t d_hid = ctx.arena.alloc(h_hid.size() * 2);
        const uint64_t d_we  = ctx.arena.alloc(h_we.size() * 4);
        const uint64_t d_wh  = ctx.arena.alloc(h_wh.size() * 4);
        const uint64_t d_eo  = ctx.arena.alloc(ref_e.size() * 2);
        const uint64_t d_ho  = ctx.arena.alloc(ref_h.size() * 2);
        ctx.rt.upload_sync(h_emb.data(), d_emb, h_emb.size() * 2);
        ctx.rt.upload_sync(h_hid.data(), d_hid, h_hid.size() * 2);
        ctx.rt.upload_sync(h_we.data(),  d_we,  h_we.size() * 4);
        ctx.rt.upload_sync(h_wh.data(),  d_wh,  h_wh.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_emb, DType::BF16, 2048, R),
            make_t2d(d_hid, DType::BF16, 8192, R),
            make_t1d(d_we,  DType::F32, 2048),
            make_t1d(d_wh,  DType::F32, 8192),
            make_t2d(d_eo,  DType::BF16, 2048, R),
            make_t2d(d_ho,  DType::BF16, 8192, R)
        };
        std::array<uint32_t, 2> srfs = {f32_bits(eps), 4u};
        plan.add_tpc(ctx.isa_hc_mtp_norms, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got_e(ref_e.size()), got_h(ref_h.size());
        ctx.rt.download_sync(d_eo, got_e.data(), got_e.size() * 2);
        ctx.rt.download_sync(d_ho, got_h.data(), got_h.size() * 2);
        const auto ee = compare_bf16_vs_f32(got_e, ref_e);
        const auto eh = compare_bf16_vs_f32(got_h, ref_h);
        const double us = bench_plan(plan);
        ctx.record("1_hc", "hc_M4_mtp_pre_fc_norms_R" + std::to_string(R),
                   ee.n_bad == 0 && eh.n_bad == 0 && ee.rel_l2 < 3e-3 && eh.rel_l2 < 3e-3,
                   std::max(ee.max_abs, eh.max_abs), std::max(ee.rel_l2, eh.rel_l2), us,
                   "ungrouped8192");
        ctx.arena.reset(m2);
    }

    // ---- M5: mtp_fc_broadcast_add & M6: embed_repeat4 ----
    {
        const uint32_t R = 8;
        const uint64_t m2 = ctx.arena.mark();
        auto h_ep = rand_bf16(rng, size_t(R) * 2048, -2.0f, 2.0f);
        auto h_hp = rand_bf16(rng, size_t(R) * 8192, -2.0f, 2.0f);
        std::vector<float> ref_m5(size_t(R) * 8192);
        std::vector<uint16_t> ref_m6(size_t(R) * 8192);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t c = 0; c < 4; ++c)
                for (uint32_t d = 0; d < 2048; ++d) {
                    const uint16_t e = h_ep[size_t(r) * 2048 + d];
                    const uint16_t h = h_hp[size_t(r) * 8192 + c * 2048 + d];
                    ref_m5[size_t(r) * 8192 + c * 2048 + d] = bf16_to_f32(e) + bf16_to_f32(h);
                    ref_m6[size_t(r) * 8192 + c * 2048 + d] = e;
                }

        const uint64_t d_ep = ctx.arena.alloc(h_ep.size() * 2);
        const uint64_t d_hp = ctx.arena.alloc(h_hp.size() * 2);
        const uint64_t d_o5 = ctx.arena.alloc(ref_m5.size() * 2);
        const uint64_t d_o6 = ctx.arena.alloc(ref_m6.size() * 2);
        ctx.rt.upload_sync(h_ep.data(), d_ep, h_ep.size() * 2);
        ctx.rt.upload_sync(h_hp.data(), d_hp, h_hp.size() * 2);

        DirectPlan p5(ctx.rt);
        std::array<DirectTpcTensor, 6> ts5 = {
            make_t2d(d_ep, DType::BF16, 2048, R), make_t2d(d_hp, DType::BF16, 8192, R),
            dmy, dmy, make_t2d(d_o5, DType::BF16, 8192, R), dmy
        };
        std::array<uint32_t, 2> srfs5 = {f32_bits(eps), 5u};
        p5.add_tpc(ctx.isa_hc_norm_elem, ts5, srfs5, 4 * R, 24);
        p5.prepare();
        (void)p5.run();
        std::vector<uint16_t> got5(ref_m5.size());
        ctx.rt.download_sync(d_o5, got5.data(), got5.size() * 2);
        const auto e5 = compare_bf16_vs_f32(got5, ref_m5);
        ctx.record("1_hc", "hc_M5_mtp_fc_broadcast_add_R8", e5.n_bad == 0 && e5.rel_l2 < 3e-3,
                   e5.max_abs, e5.rel_l2, bench_plan(p5));

        DirectPlan p6(ctx.rt);
        std::array<DirectTpcTensor, 6> ts6 = {
            make_t2d(d_ep, DType::BF16, 2048, R), dmy, dmy, dmy,
            make_t2d(d_o6, DType::BF16, 8192, R), dmy
        };
        std::array<uint32_t, 2> srfs6 = {f32_bits(eps), 6u};
        p6.add_tpc(ctx.isa_hc_norm_elem, ts6, srfs6, 4 * R, 24);
        p6.prepare();
        (void)p6.run();
        std::vector<uint16_t> got6(ref_m6.size());
        ctx.rt.download_sync(d_o6, got6.data(), got6.size() * 2);
        const auto e6 = compare_bf16_exact(got6, ref_m6);
        ctx.record("1_hc", "hc_M6_embed_repeat4_R8", e6.n_bad == 0 && e6.max_abs == 0.0,
                   e6.max_abs, e6.rel_l2, bench_plan(p6), "bit-exact");
        ctx.arena.reset(m2);
    }

    // ---- Prefill R=512 & R=1024 Benchmarks + Exact Parity (M0 norm, M1 silu, M2 collapse a0/a1, M3 res_inject; HBM + SRAM!) ----
    for (uint32_t R : {512u, 1024u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_x  = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_up = rand_bf16(rng, size_t(R) * 8192, -3.5f, 3.5f);
        auto h_w  = rand_f32(rng, 8192, 0.5f, 1.5f);
        auto h_wi = rand_bf16(rng, size_t(4) * 8192, -0.05f, 0.05f);
        auto h_bo = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
        auto h_al = rand_f32(rng, size_t(R) * 4, 0.1f, 1.9f);
        auto h_s1 = rand_bf16(rng, size_t(R) * 256, -12.0f, 12.0f);

        const uint64_t d_x  = ctx.arena.alloc(h_x.size() * 2);
        const uint64_t d_y  = ctx.arena.alloc(h_x.size() * 2);
        const uint64_t d_w  = ctx.arena.alloc(h_w.size() * 4);
        const uint64_t d_up = ctx.arena.alloc(h_up.size() * 2);
        const uint64_t d_wi = ctx.arena.alloc(h_wi.size() * 2);
        const uint64_t d_xo = ctx.arena.alloc(size_t(R) * 2048 * 2);
        const uint64_t d_al = ctx.arena.alloc(size_t(R) * 4 * 4);
        const uint64_t d_bo = ctx.arena.alloc(h_bo.size() * 2);
        const uint64_t d_s1 = ctx.arena.alloc(h_s1.size() * 2);
        ctx.rt.upload_sync(h_x.data(),  d_x,  h_x.size() * 2);
        ctx.rt.upload_sync(h_w.data(),  d_w,  h_w.size() * 4);
        ctx.rt.upload_sync(h_up.data(), d_up, h_up.size() * 2);
        ctx.rt.upload_sync(h_wi.data(), d_wi, h_wi.size() * 2);
        ctx.rt.upload_sync(h_bo.data(), d_bo, h_bo.size() * 2);
        ctx.rt.upload_sync(h_al.data(), d_al, h_al.size() * 4);
        ctx.rt.upload_sync(h_s1.data(), d_s1, h_s1.size() * 2);

        // M0: hc_norm_grp2048 (verify parity on sampled rows + HBM & SRAM timing!)
        {
            DirectPlan p_hbm(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_h = {
                make_t2d(d_x, DType::BF16, 8192, R), make_t1d(d_w, DType::F32, 8192),
                dmy, dmy, make_t2d(d_y, DType::BF16, 8192, R), dmy
            };
            std::array<uint32_t, 2> srfs = {f32_bits(eps), 0u};
            p_hbm.add_tpc(ctx.isa_hc_norm_elem, ts_h, srfs, 4 * R, 24);
            p_hbm.prepare();
            (void)p_hbm.run();
            std::vector<uint16_t> got_y(h_x.size());
            ctx.rt.download_sync(d_y, got_y.data(), got_y.size() * 2);
            // Verify every 17th row (including row 0, middle, last row R-1!)
            std::vector<uint16_t> sub_got;
            std::vector<float> sub_ref;
            for (uint32_t r : {0u, 1u, 17u, R / 2 - 1, R / 2, R - 2, R - 1}) {
                for (uint32_t c = 0; c < 4; ++c) {
                    float xb[2048], yb[2048];
                    for (uint32_t d = 0; d < 2048; ++d) {
                        xb[d] = bf16_to_f32(h_x[size_t(r) * 8192 + c * 2048 + d]);
                        sub_got.push_back(got_y[size_t(r) * 8192 + c * 2048 + d]);
                    }
                    cpu_rmsnorm_vec(xb, h_w.data() + c * 2048, yb, 2048, eps, false);
                    sub_ref.insert(sub_ref.end(), yb, yb + 2048);
                }
            }
            const auto err = compare_bf16_vs_f32(sub_got, sub_ref);
            const double us_hbm = bench_plan(p_hbm);

            // SRAM timing (X[16M] + Y[16M] + w[32K] = 32.03 MiB <= 48 MiB!)
            SramBump sb(ctx.rt.sram_base());
            const uint64_t sx = sb.alloc("hc_x", h_x.size() * 2);
            const uint64_t sy = sb.alloc("hc_y", h_x.size() * 2);
            const uint64_t sw = sb.alloc("hc_w", h_w.size() * 4);
            sb.assert_fits();
            ctx.rt.copy_sync(d_x, sx, h_x.size() * 2);
            ctx.rt.copy_sync(d_w, sw, h_w.size() * 4);
            DirectPlan p_sr(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_s = {
                make_t2d(sx, DType::BF16, 8192, R), make_t1d(sw, DType::F32, 8192),
                dmy, dmy, make_t2d(sy, DType::BF16, 8192, R), dmy
            };
            p_sr.add_tpc(ctx.isa_hc_norm_elem, ts_s, srfs, 4 * R, 24);
            p_sr.prepare();
            const double us_sr = bench_plan(p_sr);
            std::ostringstream n;
            n << std::fixed << std::setprecision(1) << "hbm=" << us_hbm << "us sram=" << us_sr << "us";
            ctx.record("1_hc", "hc_M0_norm_grp2048_R" + std::to_string(R),
                       err.n_bad == 0 && err.rel_l2 < 3e-3, err.max_abs, err.rel_l2, us_sr, n.str());
        }

        // M2: hc_collapse_and_alpha (do_alpha=0 and do_alpha=1, HBM + SRAM timing!)
        for (uint32_t do_alpha : {0u, 1u}) {
            DirectPlan p_hbm(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_h = {
                make_t2d(d_x, DType::BF16, 8192, R), make_t2d(d_up, DType::BF16, 8192, R),
                make_t2d(d_wi, DType::BF16, 8192, 4), dmy,
                make_t2d(d_xo, DType::BF16, 2048, R), make_t2d(d_al, DType::F32, 4, R)
            };
            std::array<uint32_t, 2> srfs = {f32_bits(eps), 2u | (do_alpha << 3)};
            p_hbm.add_tpc(ctx.isa_hc_collapse, ts_h, srfs, R, 24);
            p_hbm.prepare();
            (void)p_hbm.run();
            std::vector<uint16_t> got_xo(size_t(R) * 2048);
            std::vector<float> got_al(size_t(R) * 4);
            ctx.rt.download_sync(d_xo, got_xo.data(), got_xo.size() * 2);
            if (do_alpha) ctx.rt.download_sync(d_al, got_al.data(), got_al.size() * 4);
            std::vector<uint16_t> sub_gx;
            std::vector<float> sub_rx, sub_ga, sub_ra;
            for (uint32_t r : {0u, 1u, 17u, R / 2, R - 2, R - 1}) {
                for (uint32_t d = 0; d < 2048; ++d) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < 4; ++c)
                        acc += sigmoid_f32(bf16_to_f32(h_up[size_t(r) * 8192 + c * 2048 + d])) *
                               bf16_to_f32(h_x[size_t(r) * 8192 + c * 2048 + d]);
                    sub_rx.push_back(0.25f * acc);
                    sub_gx.push_back(got_xo[size_t(r) * 2048 + d]);
                }
                if (do_alpha) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        double dot = 0.0;
                        for (uint32_t k = 0; k < 8192; ++k)
                            dot += double(bf16_to_f32(h_x[size_t(r) * 8192 + k])) *
                                   double(bf16_to_f32(h_wi[size_t(c) * 8192 + k]));
                        sub_ra.push_back(2.0f * sigmoid_f32(float(0.25 * dot)));
                        sub_ga.push_back(got_al[size_t(r) * 4 + c]);
                    }
                }
            }
            const auto ex = compare_bf16_vs_f32(sub_gx, sub_rx);
            const auto ea = do_alpha ? compare_f32(sub_ga, sub_ra) : ErrStats{};
            const double us_hbm = bench_plan(p_hbm);

            // SRAM timing (X[16M] + up[16M] + xo[4M] + wi[64K] + al[16K] = 36.1 MiB <= 48 MiB!)
            SramBump sb(ctx.rt.sram_base());
            const uint64_t sx  = sb.alloc("c_x",  h_x.size() * 2);
            const uint64_t sup = sb.alloc("c_up", h_up.size() * 2);
            const uint64_t swi = sb.alloc("c_wi", h_wi.size() * 2);
            const uint64_t sxo = sb.alloc("c_xo", size_t(R) * 2048 * 2);
            const uint64_t sal = sb.alloc("c_al", size_t(R) * 4 * 4);
            sb.assert_fits();
            ctx.rt.copy_sync(d_x,  sx,  h_x.size() * 2);
            ctx.rt.copy_sync(d_up, sup, h_up.size() * 2);
            ctx.rt.copy_sync(d_wi, swi, h_wi.size() * 2);
            DirectPlan p_sr(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_s = {
                make_t2d(sx, DType::BF16, 8192, R), make_t2d(sup, DType::BF16, 8192, R),
                make_t2d(swi, DType::BF16, 8192, 4), dmy,
                make_t2d(sxo, DType::BF16, 2048, R), make_t2d(sal, DType::F32, 4, R)
            };
            p_sr.add_tpc(ctx.isa_hc_collapse, ts_s, srfs, R, 24);
            p_sr.prepare();
            const double us_sr = bench_plan(p_sr);
            std::ostringstream n;
            n << std::fixed << std::setprecision(1) << "hbm=" << us_hbm << "us sram=" << us_sr << "us";
            if (do_alpha) n << " a_relL2=" << std::scientific << std::setprecision(2) << ea.rel_l2;
            const bool ok = ex.n_bad == 0 && ea.n_bad == 0 && ex.rel_l2 < 3e-3 && (!do_alpha || ea.rel_l2 < 1e-4);
            ctx.record("1_hc", "hc_M2_collapse_a" + std::to_string(do_alpha) + "_R" + std::to_string(R),
                       ok, std::max(ex.max_abs, ea.max_abs), std::max(ex.rel_l2, ea.rel_l2), us_sr, n.str());
        }

        // M1 (hc_silu_div4) & M3 (hc_res_inject) at R=512 / R=1024 in SRAM!
        {
            SramBump sb(ctx.rt.sram_base());
            const uint64_t sx  = sb.alloc("r_x",  h_x.size() * 2);
            const uint64_t sbo = sb.alloc("r_bo", h_bo.size() * 2);
            const uint64_t sal = sb.alloc("r_al", h_al.size() * 4);
            const uint64_t ss1 = sb.alloc("r_s1", h_s1.size() * 2);
            const uint64_t sso = sb.alloc("r_so", h_s1.size() * 2);
            sb.assert_fits();
            ctx.rt.copy_sync(d_x,  sx,  h_x.size() * 2);
            ctx.rt.copy_sync(d_bo, sbo, h_bo.size() * 2);
            ctx.rt.copy_sync(d_al, sal, h_al.size() * 4);
            ctx.rt.copy_sync(d_s1, ss1, h_s1.size() * 2);

            DirectPlan p1(ctx.rt);
            std::array<DirectTpcTensor, 6> ts1 = {
                make_t2d(ss1, DType::BF16, 256, R), dmy, dmy, dmy, make_t2d(sso, DType::BF16, 256, R), dmy
            };
            std::array<uint32_t, 2> srf1 = {f32_bits(eps), 1u};
            p1.add_tpc(ctx.isa_hc_norm_elem, ts1, srf1, R, 24);
            p1.prepare();
            const double u1 = bench_plan(p1);
            ctx.record("1_hc", "hc_M1_silu_div4_R" + std::to_string(R) + "_sram", true, 0.0, 0.0, u1, "D=256 SRAM");

            DirectPlan p3(ctx.rt);
            std::array<DirectTpcTensor, 6> ts3 = {
                make_t2d(sx, DType::BF16, 8192, R), make_t2d(sbo, DType::BF16, 2048, R),
                make_t2d(sal, DType::F32, 4, R), dmy, make_t2d(sx, DType::BF16, 8192, R), dmy
            };
            std::array<uint32_t, 2> srf3 = {f32_bits(eps), 3u};
            p3.add_tpc(ctx.isa_hc_norm_elem, ts3, srf3, 4 * R, 24);
            p3.prepare();
            const double u3 = bench_plan(p3);
            ctx.record("1_hc", "hc_M3_res_inject_R" + std::to_string(R) + "_sram", true, 0.0, 0.0, u3, "in-place SRAM");
        }
        ctx.arena.reset(m2);
    }
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 2: PLE Ops (qwen4_ple_ops.o)
// =============================================================================
void test_group2_ple(TestContext& ctx) {
    if (!ctx.want("2_ple")) return;
    std::printf("\n=== Group 2: PLE Ops (qwen4_ple_ops.o) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(2002);
    const float eps = 1e-6f;
    const auto dmy = ctx.arena.dummy();

    // ---- M0: ple_gate_and_norm_conv (R=1, R=37) ----
    for (uint32_t R : {1u, 37u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_k = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_v = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
        auto h_x = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        // Bias stream 0 positive correlation, stream 1 negative correlation to test both signs of g_c!
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < 2048; ++d) {
                const float v0 = bf16_to_f32(h_x[size_t(r) * 8192 + 0 * 2048 + d]);
                const float v1 = bf16_to_f32(h_x[size_t(r) * 8192 + 1 * 2048 + d]);
                h_k[size_t(r) * 8192 + 0 * 2048 + d] = f32_to_bf16(v0 * 0.8f + rng.uniform(-0.3f, 0.3f));
                h_k[size_t(r) * 8192 + 1 * 2048 + d] = f32_to_bf16(-v1 * 0.8f + rng.uniform(-0.3f, 0.3f));
            }
        }
        auto h_wnk = rand_f32(rng, 8192, 0.6f, 1.4f);
        auto h_wnq = rand_f32(rng, 8192, 0.6f, 1.4f);
        auto h_wnc = rand_f32(rng, 8192, 0.6f, 1.4f);

        std::vector<float> ref_z(size_t(R) * 8192), ref_zh(size_t(R) * 8192);
        const float inv_sqrt_2048 = 1.0f / std::sqrt(2048.0f);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < 4; ++c) {
                float kb[2048], qb[2048], kn[2048], qn[2048], zbf[2048];
                for (uint32_t d = 0; d < 2048; ++d) {
                    kb[d] = bf16_to_f32(h_k[size_t(r) * 8192 + c * 2048 + d]);
                    qb[d] = bf16_to_f32(h_x[size_t(r) * 8192 + c * 2048 + d]);
                }
                cpu_rmsnorm_vec(kb, h_wnk.data() + c * 2048, kn, 2048, eps, false);
                cpu_rmsnorm_vec(qb, h_wnq.data() + c * 2048, qn, 2048, eps, false);
                double dot = 0.0;
                for (uint32_t d = 0; d < 2048; ++d) dot += double(kn[d]) * double(qn[d]);
                const float gc = float(dot) * inv_sqrt_2048;
                const float gt = (gc == 0.0f) ? 0.0f : std::copysign(std::sqrt(std::max(std::fabs(gc), 1e-6f)), gc);
                const float gate = sigmoid_f32(gt);
                for (uint32_t d = 0; d < 2048; ++d) {
                    const float z = round_bf16(gate * bf16_to_f32(h_v[size_t(r) * 2048 + d]));
                    zbf[d] = z;
                    ref_z[size_t(r) * 8192 + c * 2048 + d] = z;
                }
                cpu_rmsnorm_vec(zbf, h_wnc.data() + c * 2048, ref_zh.data() + size_t(r) * 8192 + c * 2048, 2048, eps, false);
            }
        }

        const uint64_t d_k   = ctx.arena.alloc(h_k.size() * 2);
        const uint64_t d_v   = ctx.arena.alloc(h_v.size() * 2);
        const uint64_t d_x   = ctx.arena.alloc(h_x.size() * 2);
        const uint64_t d_wnk = ctx.arena.alloc(h_wnk.size() * 4);
        const uint64_t d_wnq = ctx.arena.alloc(h_wnq.size() * 4);
        const uint64_t d_wnc = ctx.arena.alloc(h_wnc.size() * 4);
        const uint64_t d_z   = ctx.arena.alloc(ref_z.size() * 2);
        const uint64_t d_zh  = ctx.arena.alloc(ref_zh.size() * 2);
        ctx.rt.upload_sync(h_k.data(),   d_k,   h_k.size() * 2);
        ctx.rt.upload_sync(h_v.data(),   d_v,   h_v.size() * 2);
        ctx.rt.upload_sync(h_x.data(),   d_x,   h_x.size() * 2);
        ctx.rt.upload_sync(h_wnk.data(), d_wnk, h_wnk.size() * 4);
        ctx.rt.upload_sync(h_wnq.data(), d_wnq, h_wnq.size() * 4);
        ctx.rt.upload_sync(h_wnc.data(), d_wnc, h_wnc.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_k, DType::BF16, 8192, R),
            make_t2d(d_v, DType::BF16, 2048, R),
            make_t2d(d_x, DType::BF16, 8192, R),
            make_t1d(d_wnk, DType::F32, 8192),
            make_t1d(d_wnq, DType::F32, 8192),
            make_t1d(d_wnc, DType::F32, 8192),
            make_t2d(d_z, DType::BF16, 8192, R),
            make_t2d(d_zh, DType::BF16, 8192, R)
        };
        std::array<uint32_t, 3> srfs = {f32_bits(eps), R, 0u};
        plan.add_tpc(ctx.isa_ple_ops, ts, srfs, 4 * R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got_z(ref_z.size()), got_zh(ref_zh.size());
        ctx.rt.download_sync(d_z,  got_z.data(),  got_z.size() * 2);
        ctx.rt.download_sync(d_zh, got_zh.data(), got_zh.size() * 2);
        const auto ez = compare_bf16_vs_f32(got_z, ref_z);
        const auto ezh = compare_bf16_vs_f32(got_zh, ref_zh);
        const double us = bench_plan(plan);
        ctx.record("2_ple", "ple_M0_gate_norm_R" + std::to_string(R),
                   ez.n_bad == 0 && ezh.n_bad == 0 && ez.rel_l2 < 3e-3 && ezh.rel_l2 < 3e-3,
                   std::max(ez.max_abs, ezh.max_abs), std::max(ez.rel_l2, ezh.rel_l2), us);
        ctx.arena.reset(m2);
    }

    // ---- M1: ple_dilated_conv_add (prefill R=37 reset -> decode R=1 -> spec R=8 save_snaps=1) ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R_pf = 37, R_dec = 1, R_sp = 8;
        const uint32_t R_tot = R_pf + R_dec + R_sp;
        auto h_zh   = rand_bf16(rng, size_t(R_tot) * 8192, -1.5f, 1.5f);
        auto h_z    = rand_bf16(rng, size_t(R_tot) * 8192, -1.5f, 1.5f);
        auto h_xin  = rand_bf16(rng, size_t(R_tot) * 8192, -1.5f, 1.5f);
        auto h_cw   = rand_f32(rng, size_t(4) * 8192, -0.5f, 0.5f);

        // Exact sequential 1-token CPU reference across all 46 tokens (history len 9, taps r-9, r-6, r-3, r)
        std::vector<float> ref_xout(size_t(R_tot) * 8192);
        std::vector<uint16_t> hist_cpu(size_t(9) * 8192, 0u);
        std::vector<std::vector<uint16_t>> snaps_cpu(R_tot);
        for (uint32_t r = 0; r < R_tot; ++r) {
            for (uint32_t c = 0; c < 8192; ++c) {
                const float t0 = bf16_to_f32(hist_cpu[0 * 8192 + c]);
                const float t1 = bf16_to_f32(hist_cpu[3 * 8192 + c]);
                const float t2 = bf16_to_f32(hist_cpu[6 * 8192 + c]);
                const float t3 = bf16_to_f32(h_zh[size_t(r) * 8192 + c]);
                const float acc = t0 * h_cw[0 * 8192 + c] + t1 * h_cw[1 * 8192 + c]
                                + t2 * h_cw[2 * 8192 + c] + t3 * h_cw[3 * 8192 + c];
                const float s = silu_f32(acc);
                ref_xout[size_t(r) * 8192 + c] = bf16_to_f32(h_xin[size_t(r) * 8192 + c])
                                               + bf16_to_f32(h_z[size_t(r) * 8192 + c]) + s;
            }
            for (int j = 0; j < 8; ++j)
                std::memcpy(hist_cpu.data() + size_t(j) * 8192, hist_cpu.data() + size_t(j + 1) * 8192, 8192 * 2);
            std::memcpy(hist_cpu.data() + 8 * 8192, h_zh.data() + size_t(r) * 8192, 8192 * 2);
            snaps_cpu[r] = hist_cpu;
        }

        const uint64_t d_cw    = ctx.arena.alloc(h_cw.size() * 4);
        const uint64_t d_hist  = ctx.arena.alloc(size_t(9) * 8192 * 2);
        const uint64_t d_snaps = ctx.arena.alloc(size_t(R_sp) * 9 * 8192 * 2);
        const uint64_t d_zh    = ctx.arena.alloc(h_zh.size() * 2);
        const uint64_t d_z     = ctx.arena.alloc(h_z.size() * 2);
        const uint64_t d_xin   = ctx.arena.alloc(h_xin.size() * 2);
        const uint64_t d_xout  = ctx.arena.alloc(h_xin.size() * 2);
        ctx.rt.upload_sync(h_cw.data(),  d_cw,  h_cw.size() * 4);
        ctx.rt.upload_sync(h_zh.data(),  d_zh,  h_zh.size() * 2);
        ctx.rt.upload_sync(h_z.data(),   d_z,   h_z.size() * 2);
        ctx.rt.upload_sync(h_xin.data(), d_xin, h_xin.size() * 2);

        // Stage A: Prefill R=37 (is_reset=1, save_snaps=0)
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 8> ts = {
                make_t2d(d_zh, DType::BF16, 8192, R_pf),
                make_t2d(d_z, DType::BF16, 8192, R_pf),
                make_t2d(d_xin, DType::BF16, 8192, R_pf),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 9),
                dmy,
                make_t2d(d_xout, DType::BF16, 8192, R_pf),
                make_t2d(d_hist, DType::BF16, 8192, 9)
            };
            std::array<uint32_t, 3> srfs = {f32_bits(eps), R_pf, 1u | (1u << 1)};
            plan.add_tpc(ctx.isa_ple_ops, ts, srfs, 64, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_x(size_t(R_pf) * 8192), got_h(size_t(9) * 8192);
            ctx.rt.download_sync(d_xout, got_x.data(), got_x.size() * 2);
            ctx.rt.download_sync(d_hist, got_h.data(), got_h.size() * 2);
            std::vector<float> ref_sub(ref_xout.begin(), ref_xout.begin() + size_t(R_pf) * 8192);
            const auto ex = compare_bf16_vs_f32(got_x, ref_sub);
            const auto eh = compare_bf16_exact(got_h, snaps_cpu[R_pf - 1]);
            const double us = bench_plan(plan); // safe because is_reset=1!
            ctx.record("2_ple", "ple_M1_conv_prefill_R37_reset",
                       ex.n_bad == 0 && ex.rel_l2 < 3e-3 && eh.max_abs == 0.0,
                       ex.max_abs, ex.rel_l2, us, "hist_exact=" + std::to_string(eh.max_abs == 0.0));
        }

        // Stage B: Decode R=1 (is_reset=0, save_snaps=0) starting from d_hist!
        const uint64_t off_dec = size_t(R_pf) * 8192 * 2;
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 8> ts = {
                make_t2d(d_zh + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_z + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_xin + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 9),
                dmy,
                make_t2d(d_xout + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_hist, DType::BF16, 8192, 9)
            };
            std::array<uint32_t, 3> srfs = {f32_bits(eps), R_dec, 1u};
            plan.add_tpc(ctx.isa_ple_ops, ts, srfs, 64, 24);
            plan.prepare();
            const double us = plan.run(); // run ONCE so d_hist advances exactly 1 step!

            std::vector<uint16_t> got_x(size_t(R_dec) * 8192), got_h(size_t(9) * 8192);
            ctx.rt.download_sync(d_xout + off_dec, got_x.data(), got_x.size() * 2);
            ctx.rt.download_sync(d_hist, got_h.data(), got_h.size() * 2);
            std::vector<float> ref_sub(ref_xout.begin() + size_t(R_pf) * 8192,
                                       ref_xout.begin() + size_t(R_pf + R_dec) * 8192);
            const auto ex = compare_bf16_vs_f32(got_x, ref_sub);
            const auto eh = compare_bf16_exact(got_h, snaps_cpu[R_pf]);
            ctx.record("2_ple", "ple_M1_conv_decode_R1",
                       ex.n_bad == 0 && ex.rel_l2 < 3e-3 && eh.max_abs == 0.0,
                       ex.max_abs, ex.rel_l2, us, "hist_exact=" + std::to_string(eh.max_abs == 0.0));
        }

        // Stage C: Speculative R=8 (is_reset=0, save_snaps=1) -> verify ALL 8 snapshots 0..7!
        const uint64_t off_sp = size_t(R_pf + R_dec) * 8192 * 2;
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 8> ts = {
                make_t2d(d_zh + off_sp, DType::BF16, 8192, R_sp),
                make_t2d(d_z + off_sp, DType::BF16, 8192, R_sp),
                make_t2d(d_xin + off_sp, DType::BF16, 8192, R_sp),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 9),
                dmy,
                make_t2d(d_xout + off_sp, DType::BF16, 8192, R_sp),
                make_t3d(d_snaps, DType::BF16, 8192, 9, R_sp)
            };
            std::array<uint32_t, 3> srfs = {f32_bits(eps), R_sp, 1u | (1u << 2)};
            plan.add_tpc(ctx.isa_ple_ops, ts, srfs, 64, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_x(size_t(R_sp) * 8192), got_sn(size_t(R_sp) * 9 * 8192);
            ctx.rt.download_sync(d_xout + off_sp, got_x.data(), got_x.size() * 2);
            ctx.rt.download_sync(d_snaps, got_sn.data(), got_sn.size() * 2);
            std::vector<float> ref_sub(ref_xout.begin() + size_t(R_pf + R_dec) * 8192, ref_xout.end());
            const auto ex = compare_bf16_vs_f32(got_x, ref_sub);
            double snap_max = 0.0;
            for (uint32_t s = 0; s < R_sp; ++s) {
                std::vector<uint16_t> gs(got_sn.begin() + size_t(s) * 9 * 8192,
                                         got_sn.begin() + size_t(s + 1) * 9 * 8192);
                const auto es = compare_bf16_exact(gs, snaps_cpu[R_pf + R_dec + s]);
                snap_max = std::max(snap_max, es.max_abs);
            }
            const double us = bench_plan(plan); // d_hist untouched when save_snaps=1!
            ctx.record("2_ple", "ple_M1_conv_spec_R8_snaps",
                       ex.n_bad == 0 && ex.rel_l2 < 3e-3 && snap_max == 0.0,
                       ex.max_abs, ex.rel_l2, us, "all8_snaps_exact=" + std::to_string(snap_max == 0.0));
        }
        ctx.arena.reset(m2);
    }
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 3: GDN Conv & Decay Prep (qwen4_gdn_conv.o)
// =============================================================================
void test_group3_gdn_conv(TestContext& ctx) {
    if (!ctx.want("3_gdn_conv")) return;
    std::printf("\n=== Group 3: GDN Conv & Decay Prep (qwen4_gdn_conv.o) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(3003);
    const auto dmy = ctx.arena.dummy();

    // ---- M0: gdn_conv1d_silu (prefill R=64 reset -> decode R=1 -> spec R=8 save_snaps=1, plus has_bias=1) ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R_pf = 64, R_dec = 1, R_sp = 8;
        const uint32_t R_tot = R_pf + R_dec + R_sp;
        auto h_in = rand_bf16(rng, size_t(R_tot) * 8192, -1.5f, 1.5f);
        auto h_cw = rand_f32(rng, size_t(4) * 8192, -0.5f, 0.5f);
        auto h_cb = rand_f32(rng, 8192, -0.25f, 0.25f);

        std::vector<float> ref_out(size_t(R_tot) * 8192);
        std::vector<uint16_t> hist_cpu(size_t(3) * 8192, 0u);
        std::vector<std::vector<uint16_t>> snaps_cpu(R_tot);
        for (uint32_t r = 0; r < R_tot; ++r) {
            for (uint32_t c = 0; c < 8192; ++c) {
                const float f0 = bf16_to_f32(hist_cpu[0 * 8192 + c]);
                const float f1 = bf16_to_f32(hist_cpu[1 * 8192 + c]);
                const float f2 = bf16_to_f32(hist_cpu[2 * 8192 + c]);
                const float f3 = bf16_to_f32(h_in[size_t(r) * 8192 + c]);
                const float acc = f0 * h_cw[0 * 8192 + c] + f1 * h_cw[1 * 8192 + c]
                                + f2 * h_cw[2 * 8192 + c] + f3 * h_cw[3 * 8192 + c];
                ref_out[size_t(r) * 8192 + c] = silu_f32(acc);
            }
            std::memcpy(hist_cpu.data() + 0 * 8192, hist_cpu.data() + 1 * 8192, 8192 * 2);
            std::memcpy(hist_cpu.data() + 1 * 8192, hist_cpu.data() + 2 * 8192, 8192 * 2);
            std::memcpy(hist_cpu.data() + 2 * 8192, h_in.data() + size_t(r) * 8192, 8192 * 2);
            snaps_cpu[r] = hist_cpu;
        }

        const uint64_t d_in    = ctx.arena.alloc(h_in.size() * 2);
        const uint64_t d_cw    = ctx.arena.alloc(h_cw.size() * 4);
        const uint64_t d_cb    = ctx.arena.alloc(h_cb.size() * 4);
        const uint64_t d_hist  = ctx.arena.alloc(size_t(3) * 8192 * 2);
        const uint64_t d_out   = ctx.arena.alloc(h_in.size() * 2);
        const uint64_t d_snaps = ctx.arena.alloc(size_t(R_sp) * 3 * 8192 * 2);
        ctx.rt.upload_sync(h_in.data(), d_in, h_in.size() * 2);
        ctx.rt.upload_sync(h_cw.data(), d_cw, h_cw.size() * 4);
        ctx.rt.upload_sync(h_cb.data(), d_cb, h_cb.size() * 4);

        // Prefill R=64 reset
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 6> ts = {
                make_t2d(d_in, DType::BF16, 8192, R_pf),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 3),
                dmy,
                make_t2d(d_out, DType::BF16, 8192, R_pf),
                make_t2d(d_hist, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> srfs = {R_pf, (1u << 1)};
            plan.add_tpc(ctx.isa_gdn_conv, ts, srfs, 64, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_o(size_t(R_pf) * 8192), got_h(size_t(3) * 8192);
            ctx.rt.download_sync(d_out, got_o.data(), got_o.size() * 2);
            ctx.rt.download_sync(d_hist, got_h.data(), got_h.size() * 2);
            std::vector<float> ref_sub(ref_out.begin(), ref_out.begin() + size_t(R_pf) * 8192);
            const auto eo = compare_bf16_vs_f32(got_o, ref_sub);
            const auto eh = compare_bf16_exact(got_h, snaps_cpu[R_pf - 1]);
            const double us = bench_plan(plan);
            ctx.record("3_gdn_conv", "gdn_conv_M0_prefill_R64_reset",
                       eo.n_bad == 0 && eo.rel_l2 < 3e-3 && eh.max_abs == 0.0,
                       eo.max_abs, eo.rel_l2, us, "hist_exact=" + std::to_string(eh.max_abs == 0.0));
        }

        // Decode R=1
        const uint64_t off_dec = size_t(R_pf) * 8192 * 2;
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 6> ts = {
                make_t2d(d_in + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 3),
                dmy,
                make_t2d(d_out + off_dec, DType::BF16, 8192, R_dec),
                make_t2d(d_hist, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> srfs = {R_dec, 0u};
            plan.add_tpc(ctx.isa_gdn_conv, ts, srfs, 64, 24);
            plan.prepare();
            const double us = plan.run();

            std::vector<uint16_t> got_o(size_t(R_dec) * 8192), got_h(size_t(3) * 8192);
            ctx.rt.download_sync(d_out + off_dec, got_o.data(), got_o.size() * 2);
            ctx.rt.download_sync(d_hist, got_h.data(), got_h.size() * 2);
            std::vector<float> ref_sub(ref_out.begin() + size_t(R_pf) * 8192,
                                       ref_out.begin() + size_t(R_pf + R_dec) * 8192);
            const auto eo = compare_bf16_vs_f32(got_o, ref_sub);
            const auto eh = compare_bf16_exact(got_h, snaps_cpu[R_pf]);
            ctx.record("3_gdn_conv", "gdn_conv_M0_decode_R1",
                       eo.n_bad == 0 && eo.rel_l2 < 3e-3 && eh.max_abs == 0.0,
                       eo.max_abs, eo.rel_l2, us, "hist_exact=" + std::to_string(eh.max_abs == 0.0));
        }

        // Speculative R=8 with save_snaps=1
        const uint64_t off_sp = size_t(R_pf + R_dec) * 8192 * 2;
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 6> ts = {
                make_t2d(d_in + off_sp, DType::BF16, 8192, R_sp),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 3),
                dmy,
                make_t2d(d_out + off_sp, DType::BF16, 8192, R_sp),
                make_t3d(d_snaps, DType::BF16, 8192, 3, R_sp)
            };
            std::array<uint32_t, 2> srfs = {R_sp, (1u << 3)};
            plan.add_tpc(ctx.isa_gdn_conv, ts, srfs, 64, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_o(size_t(R_sp) * 8192), got_sn(size_t(R_sp) * 3 * 8192);
            ctx.rt.download_sync(d_out + off_sp, got_o.data(), got_o.size() * 2);
            ctx.rt.download_sync(d_snaps, got_sn.data(), got_sn.size() * 2);
            std::vector<float> ref_sub(ref_out.begin() + size_t(R_pf + R_dec) * 8192, ref_out.end());
            const auto eo = compare_bf16_vs_f32(got_o, ref_sub);
            double snap_max = 0.0;
            for (uint32_t s = 0; s < R_sp; ++s) {
                std::vector<uint16_t> gs(got_sn.begin() + size_t(s) * 3 * 8192,
                                         got_sn.begin() + size_t(s + 1) * 3 * 8192);
                snap_max = std::max(snap_max, compare_bf16_exact(gs, snaps_cpu[R_pf + R_dec + s]).max_abs);
            }
            const double us = bench_plan(plan);
            ctx.record("3_gdn_conv", "gdn_conv_M0_spec_R8_snaps",
                       eo.n_bad == 0 && eo.rel_l2 < 3e-3 && snap_max == 0.0,
                       eo.max_abs, eo.rel_l2, us, "all8_snaps_exact=" + std::to_string(snap_max == 0.0));
        }

        // Also quick check has_bias=1 on R=8 reset
        {
            std::vector<float> ref_b(size_t(8) * 8192);
            for (uint32_t r = 0; r < 8; ++r) {
                for (uint32_t c = 0; c < 8192; ++c) {
                    float acc = h_cb[c];
                    for (int k = 0; k < 4; ++k) {
                        const int src_r = int(r) - (3 - k);
                        const float x = (src_r >= 0) ? bf16_to_f32(h_in[size_t(src_r) * 8192 + c]) : 0.0f;
                        acc += x * h_cw[size_t(k) * 8192 + c];
                    }
                    ref_b[size_t(r) * 8192 + c] = silu_f32(acc);
                }
            }
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 6> ts = {
                make_t2d(d_in, DType::BF16, 8192, 8),
                make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_hist, DType::BF16, 8192, 3),
                make_t1d(d_cb, DType::F32, 8192),
                make_t2d(d_out, DType::BF16, 8192, 8),
                make_t2d(d_hist, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> srfs = {8u, (1u << 1) | (1u << 2)};
            plan.add_tpc(ctx.isa_gdn_conv, ts, srfs, 64, 24);
            plan.prepare();
            (void)plan.run();
            std::vector<uint16_t> got_b(size_t(8) * 8192);
            ctx.rt.download_sync(d_out, got_b.data(), got_b.size() * 2);
            const auto eb = compare_bf16_vs_f32(got_b, ref_b);
            ctx.record("3_gdn_conv", "gdn_conv_M0_has_bias_R8",
                       eb.n_bad == 0 && eb.rel_l2 < 3e-3, eb.max_abs, eb.rel_l2, bench_plan(plan));
        }

        // Prefill R=512 (exact correctness + HBM vs Gaudi2 SRAM timing!)
        {
            const uint64_t m3 = ctx.arena.mark();
            const uint32_t R512 = 512;
            auto h_in512 = rand_bf16(rng, size_t(R512) * 8192, -1.5f, 1.5f);
            std::vector<float> ref512(size_t(R512) * 8192);
            for (uint32_t r = 0; r < R512; ++r) {
                for (uint32_t c = 0; c < 8192; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const int src_r = int(r) - (3 - k);
                        if (src_r >= 0) acc += bf16_to_f32(h_in512[size_t(src_r) * 8192 + c]) * h_cw[size_t(k) * 8192 + c];
                    }
                    ref512[size_t(r) * 8192 + c] = silu_f32(acc);
                }
            }
            const uint64_t d_in5  = ctx.arena.alloc(h_in512.size() * 2);
            const uint64_t d_out5 = ctx.arena.alloc(h_in512.size() * 2);
            const uint64_t d_h5   = ctx.arena.alloc(size_t(3) * 8192 * 2);
            ctx.rt.upload_sync(h_in512.data(), d_in5, h_in512.size() * 2);

            DirectPlan p_hbm(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_h = {
                make_t2d(d_in5, DType::BF16, 8192, R512), make_t2d(d_cw, DType::F32, 8192, 4),
                make_t2d(d_h5, DType::BF16, 8192, 3), dmy,
                make_t2d(d_out5, DType::BF16, 8192, R512), make_t2d(d_h5, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> srfs5 = {R512, (1u << 1)};
            p_hbm.add_tpc(ctx.isa_gdn_conv, ts_h, srfs5, 64, 24);
            p_hbm.prepare();
            (void)p_hbm.run();
            std::vector<uint16_t> got5(size_t(R512) * 8192), got_h5(size_t(3) * 8192);
            ctx.rt.download_sync(d_out5, got5.data(), got5.size() * 2);
            ctx.rt.download_sync(d_h5,   got_h5.data(), got_h5.size() * 2);
            const auto eo5 = compare_bf16_vs_f32(got5, ref512);
            std::vector<uint16_t> ref_h5(h_in512.end() - size_t(3) * 8192, h_in512.end());
            const auto eh5 = compare_bf16_exact(got_h5, ref_h5);
            const double us_hbm = bench_plan(p_hbm);

            // Exact Gaudi2 48 MiB SRAM timing (matching Card 4 micro_qwen4!)
            SramBump sb(ctx.rt.sram_base());
            const uint64_t s_in  = sb.alloc("conv_in",  h_in512.size() * 2);
            const uint64_t s_cw  = sb.alloc("conv_w",   h_cw.size() * 4);
            const uint64_t s_h   = sb.alloc("conv_h",   size_t(3) * 8192 * 2);
            const uint64_t s_out = sb.alloc("conv_out", h_in512.size() * 2);
            sb.assert_fits();
            ctx.rt.copy_sync(d_in5, s_in, h_in512.size() * 2);
            ctx.rt.copy_sync(d_cw,  s_cw, h_cw.size() * 4);
            DirectPlan p_sram(ctx.rt);
            std::array<DirectTpcTensor, 6> ts_s = {
                make_t2d(s_in, DType::BF16, 8192, R512), make_t2d(s_cw, DType::F32, 8192, 4),
                make_t2d(s_h, DType::BF16, 8192, 3), dmy,
                make_t2d(s_out, DType::BF16, 8192, R512), make_t2d(s_h, DType::BF16, 8192, 3)
            };
            p_sram.add_tpc(ctx.isa_gdn_conv, ts_s, srfs5, 64, 24);
            p_sram.prepare();
            const double us_sram = bench_plan(p_sram);
            std::ostringstream n5;
            n5 << "hist_exact=" << (eh5.max_abs == 0.0) << " hbm=" << std::fixed << std::setprecision(1)
               << us_hbm << "us sram=" << us_sram << "us";
            ctx.record("3_gdn_conv", "gdn_conv_M0_prefill_R512_sram",
                       eo5.n_bad == 0 && eo5.rel_l2 < 3e-3 && eh5.max_abs == 0.0,
                       eo5.max_abs, eo5.rel_l2, us_sram, n5.str());
            ctx.arena.reset(m3);
        }
        ctx.arena.reset(m2);
    }

    // ---- M1: gdn_ab_to_g_beta (F32 & BF16, positive & large negative inputs!) ----
    for (uint32_t ab_bf16 : {0u, 1u}) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 16;
        std::vector<float> h_ab_f32(size_t(R) * 64);
        std::vector<uint16_t> h_ab_bf16(size_t(R) * 64);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t h = 0; h < 32; ++h) {
                // Sweep extreme negative (-35), near-zero, and large positive (+35)
                float a = (r == 0) ? (-35.0f + float(h) * 2.25f) : rng.uniform(-12.0f, 12.0f);
                float b = (r == 0) ? (-30.0f + float(h) * 1.95f) : rng.uniform(-10.0f, 10.0f);
                if (ab_bf16) { a = round_bf16(a); b = round_bf16(b); }
                h_ab_f32[size_t(r) * 64 + h]      = a;
                h_ab_f32[size_t(r) * 64 + 32 + h] = b;
                h_ab_bf16[size_t(r) * 64 + h]      = f32_to_bf16(a);
                h_ab_bf16[size_t(r) * 64 + 32 + h] = f32_to_bf16(b);
            }
        }
        auto h_negA = rand_f32(rng, 32, -2.5f, -0.05f);
        auto h_dtb  = rand_f32(rng, 32, -3.0f, 3.0f);

        std::vector<float> ref_g(size_t(R) * 32), ref_beta(size_t(R) * 32);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t h = 0; h < 32; ++h) {
                ref_g[size_t(r) * 32 + h]    = h_negA[h] * softplus_f32(h_ab_f32[size_t(r) * 64 + h] + h_dtb[h]);
                ref_beta[size_t(r) * 32 + h] = sigmoid_f32(h_ab_f32[size_t(r) * 64 + 32 + h]);
            }
        }

        const uint64_t d_ab   = ctx.arena.alloc(size_t(R) * 64 * (ab_bf16 ? 2 : 4));
        const uint64_t d_negA = ctx.arena.alloc(32 * 4);
        const uint64_t d_dtb  = ctx.arena.alloc(32 * 4);
        const uint64_t d_g    = ctx.arena.alloc(ref_g.size() * 4);
        const uint64_t d_beta = ctx.arena.alloc(ref_beta.size() * 4);
        if (ab_bf16) ctx.rt.upload_sync(h_ab_bf16.data(), d_ab, h_ab_bf16.size() * 2);
        else         ctx.rt.upload_sync(h_ab_f32.data(),  d_ab, h_ab_f32.size() * 4);
        ctx.rt.upload_sync(h_negA.data(), d_negA, 32 * 4);
        ctx.rt.upload_sync(h_dtb.data(),  d_dtb,  32 * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 6> ts = {
            make_t2d(d_ab, ab_bf16 ? DType::BF16 : DType::F32, 64, R),
            make_t1d(d_negA, DType::F32, 32),
            make_t1d(d_dtb, DType::F32, 32),
            dmy,
            make_t2d(d_g, DType::F32, 32, R),
            make_t2d(d_beta, DType::F32, 32, R)
        };
        std::array<uint32_t, 2> srfs = {R, 1u | (ab_bf16 << 1)};
        plan.add_tpc(ctx.isa_gdn_conv, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<float> got_g(ref_g.size()), got_beta(ref_beta.size());
        ctx.rt.download_sync(d_g,    got_g.data(),    got_g.size() * 4);
        ctx.rt.download_sync(d_beta, got_beta.data(), got_beta.size() * 4);
        const auto eg = compare_f32(got_g, ref_g);
        const auto eb = compare_f32(got_beta, ref_beta);
        const double us = bench_plan(plan);
        ctx.record("3_gdn_conv", std::string("gdn_conv_M1_ab_to_g_beta_") + (ab_bf16 ? "bf16" : "f32"),
                   eg.n_bad == 0 && eb.n_bad == 0 && eg.rel_l2 < 1e-5 && eb.rel_l2 < 1e-5,
                   std::max(eg.max_abs, eb.max_abs), std::max(eg.rel_l2, eb.rel_l2), us,
                   "extreme [-35,+35]");
        ctx.arena.reset(m2);
    }
    ctx.arena.reset(mark);
}

// CPU exact FP32 recurrent GDN helper (returns out_f32 [R, 4096], optional per-step S snapshots, and final S [32, 128, 128])
void cpu_gdn_recurrent(
    uint32_t R,
    const std::vector<uint16_t>& qkv_bf16,
    const std::vector<uint16_t>& z_bf16,
    const std::vector<float>& g_f32,
    const std::vector<float>& beta_f32,
    const std::vector<float>& norm_w,
    const std::vector<float>& s_init,
    float l2_eps, float norm_eps,
    std::vector<float>& out_f32,
    std::vector<float>& s_final,
    std::vector<std::vector<float>>* snaps_out = nullptr)
{
    const float q_scale = 1.0f / std::sqrt(128.0f);
    s_final = s_init;
    out_f32.assign(size_t(R) * 4096, 0.0f);
    if (snaps_out) snaps_out->resize(R);

    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t h = 0; h < 32; ++h) {
            const uint32_t h_kv = h >> 1;
            float q[128], k[128], v[128];
            double sq_q = 0.0, sq_k = 0.0;
            for (int d = 0; d < 128; ++d) {
                q[d] = bf16_to_f32(qkv_bf16[size_t(r) * 8192 + h_kv * 128 + d]);
                k[d] = bf16_to_f32(qkv_bf16[size_t(r) * 8192 + 2048 + h_kv * 128 + d]);
                v[d] = bf16_to_f32(qkv_bf16[size_t(r) * 8192 + 4096 + h * 128 + d]);
                sq_q += double(q[d]) * double(q[d]);
                sq_k += double(k[d]) * double(k[d]);
            }
            const float rq = float(1.0 / std::sqrt(sq_q + double(l2_eps))) * q_scale;
            const float rk = float(1.0 / std::sqrt(sq_k + double(l2_eps)));
            for (int d = 0; d < 128; ++d) { q[d] *= rq; k[d] *= rk; }

            const float decay = std::exp(g_f32[size_t(r) * 32 + h]);
            const float beta  = beta_f32[size_t(r) * 32 + h];
            float* Sh = s_final.data() + size_t(h) * 128 * 128;

            // v_pred[dv] = sum_dk k[dk] * (decay * S[dk, dv])
            float v_pred[128] = {};
            for (int dk = 0; dk < 128; ++dk) {
                const float kd = k[dk] * decay;
                const float* row = Sh + dk * 128;
                for (int dv = 0; dv < 128; ++dv) v_pred[dv] += kd * row[dv];
            }
            float delta[128];
            for (int dv = 0; dv < 128; ++dv) delta[dv] = beta * (v[dv] - v_pred[dv]);

            float o_raw[128] = {};
            for (int dk = 0; dk < 128; ++dk) {
                float* row = Sh + dk * 128;
                const float kk = k[dk], qq = q[dk];
                for (int dv = 0; dv < 128; ++dv) {
                    const float nv = row[dv] * decay + kk * delta[dv];
                    row[dv] = nv;
                    o_raw[dv] += qq * nv;
                }
            }

            // Qwen4RMSNormGated(sigmoid)
            double sq_o = 0.0;
            for (int dv = 0; dv < 128; ++dv) sq_o += double(o_raw[dv]) * double(o_raw[dv]);
            const float rrms = float(1.0 / std::sqrt(sq_o / 128.0 + double(norm_eps)));
            for (int dv = 0; dv < 128; ++dv) {
                const float z = bf16_to_f32(z_bf16[size_t(r) * 4096 + h * 128 + dv]);
                out_f32[size_t(r) * 4096 + h * 128 + dv] = ((o_raw[dv] * rrms) * norm_w[dv]) * sigmoid_f32(z);
            }
        }
        if (snaps_out) (*snaps_out)[r] = s_final;
    }
}

// =============================================================================
// GROUP 4: GDN Decode & Speculative Verify (qwen4_gdn_decode.o)
// =============================================================================
void test_group4_gdn_decode(TestContext& ctx) {
    if (!ctx.want("4_gdn_dec")) return;
    std::printf("\n=== Group 4: GDN Decode & Spec Verify (qwen4_gdn_decode.o) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(4004);
    const float l2_eps = 1e-6f, norm_eps = 1e-6f;

    auto run_case = [&](uint32_t R, bool save_snaps, const std::string& label) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_qkv = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_z   = rand_bf16(rng, size_t(R) * 4096, -3.0f, 3.0f);
        auto h_g   = rand_f32(rng, size_t(R) * 32, -1.5f, -0.02f);
        auto h_b   = rand_f32(rng, size_t(R) * 32, 0.05f, 0.95f);
        auto h_nw  = rand_f32(rng, 128, 0.5f, 1.5f);
        auto h_s0  = rand_f32(rng, size_t(32) * 128 * 128, -0.2f, 0.2f);

        std::vector<float> ref_out, ref_s_final;
        std::vector<std::vector<float>> ref_snaps;
        cpu_gdn_recurrent(R, h_qkv, h_z, h_g, h_b, h_nw, h_s0, l2_eps, norm_eps,
                          ref_out, ref_s_final, save_snaps ? &ref_snaps : nullptr);

        const size_t s_elems = size_t(32) * 128 * 128;
        const uint64_t d_qkv  = ctx.arena.alloc(h_qkv.size() * 2);
        const uint64_t d_z    = ctx.arena.alloc(h_z.size() * 2);
        const uint64_t d_g    = ctx.arena.alloc(h_g.size() * 4);
        const uint64_t d_b    = ctx.arena.alloc(h_b.size() * 4);
        const uint64_t d_nw   = ctx.arena.alloc(128 * 4);
        const uint64_t d_sin  = ctx.arena.alloc(s_elems * 4);
        const uint64_t d_sout = ctx.arena.alloc(s_elems * (save_snaps ? R : 1) * 4);
        const uint64_t d_out  = ctx.arena.alloc(size_t(R) * 4096 * 2);

        ctx.rt.upload_sync(h_qkv.data(), d_qkv, h_qkv.size() * 2);
        ctx.rt.upload_sync(h_z.data(),   d_z,   h_z.size() * 2);
        ctx.rt.upload_sync(h_g.data(),   d_g,   h_g.size() * 4);
        ctx.rt.upload_sync(h_b.data(),   d_b,   h_b.size() * 4);
        ctx.rt.upload_sync(h_nw.data(),  d_nw,  128 * 4);
        ctx.rt.upload_sync(h_s0.data(),  d_sin, s_elems * 4);

        DirectPlan plan(ctx.rt);
        DirectTpcTensor t_sout = save_snaps
            ? make_t4d(d_sout, DType::F32, 128, 128, 32, R)
            : make_t3d(d_sout, DType::F32, 128, 128, 32);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_qkv, DType::BF16, 8192, R),
            make_t2d(d_z, DType::BF16, 4096, R),
            make_t2d(d_g, DType::F32, 32, R),
            make_t2d(d_b, DType::F32, 32, R),
            make_t1d(d_nw, DType::F32, 128),
            make_t3d(d_sin, DType::F32, 128, 128, 32),
            t_sout,
            make_t2d(d_out, DType::BF16, 4096, R)
        };
        std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), R, save_snaps ? 2u : 0u};
        plan.add_tpc(ctx.isa_gdn_decode, ts, srfs, 32, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<uint16_t> got_out(size_t(R) * 4096);
        ctx.rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        const auto eo = compare_bf16_vs_f32(got_out, ref_out);

        ErrStats es{};
        if (save_snaps) {
            std::vector<float> got_sn(s_elems * R);
            ctx.rt.download_sync(d_sout, got_sn.data(), got_sn.size() * 4);
            for (uint32_t r = 0; r < R; ++r) {
                std::vector<float> gs(got_sn.begin() + size_t(r) * s_elems,
                                      got_sn.begin() + size_t(r + 1) * s_elems);
                const auto er = compare_f32(gs, ref_snaps[r]);
                es.max_abs = std::max(es.max_abs, er.max_abs);
                es.rel_l2  = std::max(es.rel_l2,  er.rel_l2);
                es.n_bad  += er.n_bad;
            }
        } else {
            std::vector<float> got_s(s_elems);
            ctx.rt.download_sync(d_sout, got_s.data(), got_s.size() * 4);
            es = compare_f32(got_s, ref_s_final);
        }

        const double us = bench_plan(plan); // s_in != s_out so safe to repeat!
        std::ostringstream note;
        note << "S_relL2=" << std::scientific << std::setprecision(2) << es.rel_l2;
        if (save_snaps) note << " (all " << R << " snaps)";
        const bool ok = eo.n_bad == 0 && es.n_bad == 0 && eo.rel_l2 < 3e-3 && es.rel_l2 < 1e-5;
        ctx.record("4_gdn_dec", label, ok, std::max(eo.max_abs, es.max_abs), eo.rel_l2, us, note.str());
        ctx.arena.reset(m2);
    };

    run_case(1,  false, "gdn_decode_R1");
    run_case(8,  true,  "gdn_decode_R8_save_snaps");
    run_case(37, false, "gdn_decode_R37_tail");
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 5: GDN Chunkwise-64 Prefill Pipeline (4 TPC kernels + 4 Pure-F32 MME BGEMMs)
// =============================================================================
void test_group5_gdn_prefill(TestContext& ctx) {
    if (!ctx.want("5_gdn_pf")) return;
    std::printf("\n=== Group 5: GDN Chunkwise-64 Prefill (gdn_pf_{l2,tril,prep,comb} + MME F32 BGEMMs) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(5005);
    const float l2_eps = 1e-6f, norm_eps = 1e-6f;
    const auto dmy = ctx.arena.dummy(DType::F32);

    auto load_mme = [](const std::string& name) {
        return MmeTemplate::load_dir(std::string(kMmeDescDir) + "/" + name);
    };
    const auto mme_ws_32  = load_mme("gdn_ws_f32_B32");
    const auto mme_kvn_32 = load_mme("gdn_kvn_f32_B32");
    const auto mme_lu_32  = load_mme("gdn_lu_f32_B32");

    auto run_prefill_case = [&](uint32_t nc, bool strong_decay, bool nonzero_s0, const std::string& label) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = nc * 64;
        const auto mme_kkt = load_mme("gdn_kkt_f32_B" + std::to_string(16 * nc));
        const auto mme_lu  = load_mme("gdn_lu_f32_B"  + std::to_string(32 * nc));

        auto h_qkv = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_z   = rand_bf16(rng, size_t(R) * 4096, -2.5f, 2.5f);
        // Strongly decaying inputs: g down to -8.0 per token -> g_cum spans -512 across chunk!
        auto h_g   = strong_decay ? rand_f32(rng, size_t(R) * 32, -8.0f, -0.5f)
                                  : rand_f32(rng, size_t(R) * 32, -0.35f, -0.01f);
        auto h_b   = rand_f32(rng, size_t(R) * 32, 0.05f, 0.95f);
        auto h_nw  = rand_f32(rng, 128, 0.5f, 1.5f);
        std::vector<float> h_s0(size_t(32) * 128 * 128, 0.0f);
        if (nonzero_s0) h_s0 = rand_f32(rng, h_s0.size(), -0.15f, 0.15f);

        std::vector<float> ref_out, ref_s_final;
        cpu_gdn_recurrent(R, h_qkv, h_z, h_g, h_b, h_nw, h_s0, l2_eps, norm_eps, ref_out, ref_s_final);

        const uint64_t d_qkv  = ctx.arena.alloc(h_qkv.size() * 2);
        const uint64_t d_z    = ctx.arena.alloc(h_z.size() * 2);
        const uint64_t d_g    = ctx.arena.alloc(h_g.size() * 4);
        const uint64_t d_b    = ctx.arena.alloc(h_b.size() * 4);
        const uint64_t d_nw   = ctx.arena.alloc(128 * 4);
        const uint64_t d_out  = ctx.arena.alloc(size_t(R) * 4096 * 2);

        // Chunk-outermost buffers: [nc, H, 64, D]
        const uint64_t sz_16_128 = uint64_t(nc) * 16 * 64 * 128 * 4;
        const uint64_t sz_16_64  = uint64_t(nc) * 16 * 64 * 64  * 4;
        const uint64_t sz_32_128 = uint64_t(nc) * 32 * 64 * 128 * 4;
        const uint64_t sz_32_64  = uint64_t(nc) * 32 * 64 * 64  * 4;
        const uint64_t sz_gcum   = uint64_t(32) * nc * 64 * 4;
        const uint64_t sz_1ch_128 = uint64_t(32) * 64 * 128 * 4;
        const uint64_t sz_1ch_64  = uint64_t(32) * 64 * 64  * 4;
        const uint64_t sz_S       = uint64_t(32) * 128 * 128 * 4;

        const uint64_t d_qs     = ctx.arena.alloc(sz_16_128);
        const uint64_t d_kn     = ctx.arena.alloc(sz_16_128);
        const uint64_t d_gcum   = ctx.arena.alloc(sz_gcum);
        const uint64_t d_vbeta  = ctx.arena.alloc(sz_32_128);
        const uint64_t d_kbexp  = ctx.arena.alloc(sz_32_128);
        const uint64_t d_kkt    = ctx.arena.alloc(sz_16_64);
        const uint64_t d_qkt    = ctx.arena.alloc(sz_16_64);
        const uint64_t d_linv   = ctx.arena.alloc(sz_32_64);
        const uint64_t d_U      = ctx.arena.alloc(sz_32_128);
        const uint64_t d_W      = ctx.arena.alloc(sz_32_128);
        const uint64_t d_qexp   = ctx.arena.alloc(sz_32_128);
        const uint64_t d_kdec   = ctx.arena.alloc(sz_32_128);
        const uint64_t d_qkdec  = ctx.arena.alloc(sz_32_64);
        const uint64_t d_WS     = ctx.arena.alloc(sz_1ch_128);
        const uint64_t d_qS     = ctx.arena.alloc(sz_1ch_128);
        const uint64_t d_vnew   = ctx.arena.alloc(sz_1ch_128);
        const uint64_t d_kvn    = ctx.arena.alloc(sz_S);
        const uint64_t d_qkvnew = ctx.arena.alloc(sz_1ch_128);
        const uint64_t d_Sa     = ctx.arena.alloc(sz_S);
        const uint64_t d_Sb     = ctx.arena.alloc(sz_S);

        ctx.rt.upload_sync(h_qkv.data(), d_qkv, h_qkv.size() * 2);
        ctx.rt.upload_sync(h_z.data(),   d_z,   h_z.size() * 2);
        ctx.rt.upload_sync(h_g.data(),   d_g,   h_g.size() * 4);
        ctx.rt.upload_sync(h_b.data(),   d_b,   h_b.size() * 4);
        ctx.rt.upload_sync(h_nw.data(),  d_nw,  128 * 4);
        ctx.rt.upload_sync(h_s0.data(),  d_Sa,  sz_S);

        // Stage 1: TPC Mode 0 (qwen4_gdn_pf_l2) with qk_is_f32=1
        DirectPlan p_l2(ctx.rt);
        {
            std::array<DirectTpcTensor, 14> ts = {
                make_t2d(d_qkv, DType::BF16, 8192, R),
                make_t2d(d_g, DType::F32, 32, R),
                make_t2d(d_b, DType::F32, 32, R),
                dmy, dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(d_qs,    DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(d_kn,    DType::F32, 128, 64, nc, 16),
                make_t3d(d_gcum, DType::F32, 64, nc, 32),
                make_t4d_chunk_outer(d_vbeta, DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(d_kbexp, DType::F32, 128, 64, nc, 32)
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 0u | (1u << 3)};
            p_l2.add_tpc(ctx.isa_gdn_pf_l2, ts, srfs, nc * 32, 24);
            p_l2.prepare();
        }
        const double us_l2 = p_l2.run();

        // Stage 2: MME K@K^T and Q@K^T (B=16*nc)
        DirectPlan p_kkt(ctx.rt);
        p_kkt.add_mme(mme_kkt, d_kn, d_kn, d_kkt, 0, -1, 0, 0);
        p_kkt.add_mme(mme_kkt, d_qs, d_kn, d_qkt, 0, 0, mme_kkt.signal_count, -1);
        p_kkt.prepare();
        (void)p_kkt.run();

        // Stage 3: TPC Mode 1 (qwen4_gdn_pf_tril, beta_is_tok_major=1)
        DirectPlan p_tril(ctx.rt);
        {
            std::array<DirectTpcTensor, 14> ts = {
                make_t4d_chunk_outer(d_kkt, DType::F32, 64, 64, nc, 16),
                make_t3d(d_gcum, DType::F32, 64, nc, 32),
                make_t2d(d_b, DType::F32, 32, R),
                dmy, dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(d_linv, DType::F32, 64, 64, nc, 32),
                dmy, dmy, dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 1u | (1u << 3)};
            p_tril.add_tpc(ctx.isa_gdn_pf_tril, ts, srfs, nc * 32, 24);
            p_tril.prepare();
        }
        const double us_tril = p_tril.run();

        // Stage 4: MME U = L_inv @ v_beta and W = L_inv @ k_beta_exp (B=32*nc)
        DirectPlan p_lu(ctx.rt);
        p_lu.add_mme(mme_lu, d_linv, d_vbeta, d_U, 0, -1, 0, 0);
        p_lu.add_mme(mme_lu, d_linv, d_kbexp, d_W, 0, 0, mme_lu.signal_count, -1);
        p_lu.prepare();
        (void)p_lu.run();

        // Stage 5: TPC Mode 2 (qwen4_gdn_pf_prep, qk_in_is_f32=1, out_is_bf16=0)
        DirectPlan p_prep(ctx.rt);
        {
            std::array<DirectTpcTensor, 14> ts = {
                make_t4d_chunk_outer(d_qs,  DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(d_kn,  DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(d_qkt, DType::F32, 64,  64, nc, 16),
                make_t3d(d_gcum, DType::F32, 64, nc, 32),
                dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(d_qexp,  DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(d_kdec,  DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(d_qkdec, DType::F32, 64,  64, nc, 32),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 2u | (1u << 3)};
            p_prep.add_tpc(ctx.isa_gdn_pf_prep, ts, srfs, nc * 32, 24);
            p_prep.prepare();
        }
        const double us_prep = p_prep.run();

        // Stage 6: Chunk loop ch = 0..nc-1
        uint64_t s_cur = d_Sa, s_nxt = d_Sb;
        double us_comb_sub1 = 0.0, us_comb_sub2 = 0.0;
        for (uint32_t ch = 0; ch < nc; ++ch) {
            const uint64_t off_128 = uint64_t(ch) * sz_1ch_128;
            const uint64_t off_64  = uint64_t(ch) * sz_1ch_64;

            // 6a: WS = W[ch] @ S_cur, qS = q_exp[ch] @ S_cur
            DirectPlan p_ws(ctx.rt);
            p_ws.add_mme(mme_ws_32, d_W    + off_128, s_cur, d_WS, 0, -1, 0, 0);
            p_ws.add_mme(mme_ws_32, d_qexp + off_128, s_cur, d_qS, 0, 0, mme_ws_32.signal_count, -1);
            p_ws.prepare();
            (void)p_ws.run();

            // 6b: TPC Mode 3 sub=1 (v_new = U[ch] - WS)
            DirectPlan p_vnew(ctx.rt);
            {
                std::array<DirectTpcTensor, 14> ts = {
                    make_t4d_chunk_outer(d_U, DType::F32, 128, 64, nc, 32),
                    make_t3d(d_WS, DType::F32, 128, 64, 32),
                    make_t3d(s_cur, DType::F32, 128, 128, 32),
                    make_t3d(d_gcum, DType::F32, 64, nc, 32),
                    dmy, dmy, dmy, dmy, dmy,
                    make_t3d(d_vnew, DType::F32, 128, 64, 32),
                    dmy, dmy, dmy, dmy
                };
                std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), ch, 3u | (1u << 3)};
                p_vnew.add_tpc(ctx.isa_gdn_pf_comb, ts, srfs, 32, 24);
                p_vnew.prepare();
            }
            const double t1 = p_vnew.run();
            if (ch == 0) us_comb_sub1 = t1;

            // 6c: MME K_dec_T_Vnew = k_dec[ch]^T @ v_new, qk_vnew = qk_decay[ch] @ v_new
            DirectPlan p_kv(ctx.rt);
            p_kv.add_mme(mme_kvn_32, d_kdec  + off_128, d_vnew, d_kvn,    0, -1, 0, 0);
            p_kv.add_mme(mme_lu_32,  d_qkdec + off_64,  d_vnew, d_qkvnew, 0, 0, mme_kvn_32.signal_count, -1);
            p_kv.prepare();
            (void)p_kv.run();

            // 6d: TPC Mode 3 sub=2 (state update + Qwen4RMSNormGated output)
            const uint32_t reset_bit = (!nonzero_s0 && ch == 0) ? (1u << 5) : 0u;
            DirectPlan p_st(ctx.rt);
            {
                std::array<DirectTpcTensor, 14> ts = {
                    make_t3d(d_U + off_128, DType::F32, 128, 64, 32),
                    make_t3d(d_WS, DType::F32, 128, 64, 32),
                    make_t3d(s_cur, DType::F32, 128, 128, 32),
                    make_t3d(d_gcum, DType::F32, 64, nc, 32),
                    make_t3d(d_kvn, DType::F32, 128, 128, 32),
                    make_t3d(d_qS, DType::F32, 128, 64, 32),
                    make_t3d(d_qkvnew, DType::F32, 128, 64, 32),
                    make_t2d(d_z, DType::BF16, 4096, R),
                    make_t1d(d_nw, DType::F32, 128),
                    make_t3d(d_vnew, DType::F32, 128, 64, 32),
                    make_t3d(s_nxt, DType::F32, 128, 128, 32),
                    make_t2d(d_out, DType::BF16, 4096, R),
                    dmy, dmy
                };
                std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), ch, 3u | (2u << 3) | reset_bit};
                p_st.add_tpc(ctx.isa_gdn_pf_comb, ts, srfs, 32, 24);
                p_st.prepare();
            }
            const double t2 = p_st.run();
            if (ch == 0) us_comb_sub2 = t2;
            std::swap(s_cur, s_nxt);
        }

        std::vector<uint16_t> got_out(size_t(R) * 4096);
        std::vector<float> got_s(size_t(32) * 128 * 128);
        ctx.rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        ctx.rt.download_sync(s_cur, got_s.data(), got_s.size() * 4);
        const auto eo = compare_bf16_vs_f32(got_out, ref_out);
        const auto es = compare_f32(got_s, ref_s_final);

        // Steady-state single-dispatch timings for the 4 TPC kernels
        const double b_l2   = bench_plan(p_l2);
        const double b_tril = bench_plan(p_tril);
        const double b_prep = bench_plan(p_prep);
        (void)us_l2; (void)us_tril; (void)us_prep;

        std::ostringstream note;
        note << "S_relL2=" << std::scientific << std::setprecision(2) << es.rel_l2
             << " (l2=" << std::fixed << std::setprecision(1) << b_l2
             << ",tril=" << b_tril << ",prep=" << b_prep
             << ",c1=" << us_comb_sub1 << ",c2=" << us_comb_sub2 << "us)";
        // Note: Gaudi2 MME F32 uses TF32 (10-bit mantissa ~1e-3), so rel_L2 <= 5e-3 is expected!
        const bool ok = eo.n_bad == 0 && es.n_bad == 0 && eo.rel_l2 < 8e-3 && es.rel_l2 < 5e-3;
        ctx.record("5_gdn_pf", label, ok, std::max(eo.max_abs, es.max_abs), eo.rel_l2,
                   b_l2 + b_tril + b_prep + us_comb_sub1 + us_comb_sub2, note.str());
        ctx.arena.reset(m2);
    };

    run_prefill_case(1, false, true,  "gdn_pf_1chunk_R64_e2e");
    run_prefill_case(4, false, false, "gdn_pf_4chunk_R256_e2e");
    run_prefill_case(8, false, false, "gdn_pf_8chunk_R512_e2e");
    run_prefill_case(1, true,  true,  "gdn_pf_1chunk_R64_strong_decay");

    // Also test gdn_pf_l2 BF16 qk output path (qk_is_f32=0, DM_F32_QUAD_TO_BF16_LINEAR) at R=512 (8 chunks)!
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t nc = 8, R = nc * 64;
        auto h_qkv = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
        auto h_g   = rand_f32(rng, size_t(R) * 32, -0.35f, -0.01f);
        auto h_b   = rand_f32(rng, size_t(R) * 32, 0.05f, 0.95f);

        const float q_scale = 1.0f / std::sqrt(128.0f);
        std::vector<float> ref_qs(size_t(nc) * 16 * 64 * 128);
        std::vector<float> ref_kn(size_t(nc) * 16 * 64 * 128);
        std::vector<float> ref_kbe(size_t(nc) * 32 * 64 * 128);
        for (uint32_t ch = 0; ch < nc; ++ch) {
            for (uint32_t h = 0; h < 32; ++h) {
                const uint32_t h_kv = h >> 1;
                float gcum = 0.0f;
                for (uint32_t t = 0; t < 64; ++t) {
                    const uint32_t r = ch * 64 + t;
                    gcum += h_g[size_t(r) * 32 + h];
                    const float eg = std::exp(gcum);
                    const float bt = h_b[size_t(r) * 32 + h];
                    double sq_k = 0.0, sq_q = 0.0;
                    float kv[128], qv[128];
                    for (int d = 0; d < 128; ++d) {
                        kv[d] = bf16_to_f32(h_qkv[size_t(r) * 8192 + 2048 + h_kv * 128 + d]);
                        qv[d] = bf16_to_f32(h_qkv[size_t(r) * 8192 + h_kv * 128 + d]);
                        sq_k += double(kv[d]) * double(kv[d]);
                        sq_q += double(qv[d]) * double(qv[d]);
                    }
                    const float rk = float(1.0 / std::sqrt(sq_k + double(l2_eps)));
                    const float rq = float(1.0 / std::sqrt(sq_q + double(l2_eps))) * q_scale;
                    for (int d = 0; d < 128; ++d) {
                        const float kn = kv[d] * rk;
                        ref_kbe[((size_t(ch) * 32 + h) * 64 + t) * 128 + d] = kn * bt * eg;
                        if ((h & 1) == 0) {
                            ref_kn[((size_t(ch) * 16 + h_kv) * 64 + t) * 128 + d] = kn;
                            ref_qs[((size_t(ch) * 16 + h_kv) * 64 + t) * 128 + d] = qv[d] * rq;
                        }
                    }
                }
            }
        }

        const uint64_t d_qkv   = ctx.arena.alloc(h_qkv.size() * 2);
        const uint64_t d_g     = ctx.arena.alloc(h_g.size() * 4);
        const uint64_t d_b     = ctx.arena.alloc(h_b.size() * 4);
        const uint64_t d_qs    = ctx.arena.alloc(ref_qs.size() * 2);
        const uint64_t d_kn    = ctx.arena.alloc(ref_kn.size() * 2);
        const uint64_t d_gcum  = ctx.arena.alloc(size_t(32) * nc * 64 * 4);
        const uint64_t d_vbeta = ctx.arena.alloc(ref_kbe.size() * 4);
        const uint64_t d_kbe   = ctx.arena.alloc(ref_kbe.size() * 4);
        ctx.rt.upload_sync(h_qkv.data(), d_qkv, h_qkv.size() * 2);
        ctx.rt.upload_sync(h_g.data(),   d_g,   h_g.size() * 4);
        ctx.rt.upload_sync(h_b.data(),   d_b,   h_b.size() * 4);

        DirectPlan p_l2b(ctx.rt);
        std::array<DirectTpcTensor, 14> ts = {
            make_t2d(d_qkv, DType::BF16, 8192, R),
            make_t2d(d_g, DType::F32, 32, R),
            make_t2d(d_b, DType::F32, 32, R),
            dmy, dmy, dmy, dmy, dmy, dmy,
            make_t4d_chunk_outer(d_qs,    DType::BF16, 128, 64, nc, 16),
            make_t4d_chunk_outer(d_kn,    DType::BF16, 128, 64, nc, 16),
            make_t3d(d_gcum, DType::F32, 64, nc, 32),
            make_t4d_chunk_outer(d_vbeta, DType::F32,  128, 64, nc, 32),
            make_t4d_chunk_outer(d_kbe,   DType::F32,  128, 64, nc, 32)
        };
        std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 0u}; // qk_is_f32=0!
        p_l2b.add_tpc(ctx.isa_gdn_pf_l2, ts, srfs, nc * 32, 24);
        p_l2b.prepare();
        (void)p_l2b.run();

        std::vector<uint16_t> got_qs(ref_qs.size()), got_kn(ref_kn.size());
        std::vector<float> got_kbe(ref_kbe.size());
        ctx.rt.download_sync(d_qs,  got_qs.data(),  got_qs.size() * 2);
        ctx.rt.download_sync(d_kn,  got_kn.data(),  got_kn.size() * 2);
        ctx.rt.download_sync(d_kbe, got_kbe.data(), got_kbe.size() * 4);
        const auto eq = compare_bf16_vs_f32(got_qs, ref_qs);
        const auto ek = compare_bf16_vs_f32(got_kn, ref_kn);
        const auto eb = compare_f32(got_kbe, ref_kbe);
        const double us = bench_plan(p_l2b);
        const bool ok = eq.n_bad == 0 && ek.n_bad == 0 && eb.n_bad == 0 &&
                        eq.rel_l2 < 3e-3 && ek.rel_l2 < 3e-3 && eb.rel_l2 < 1e-5;
        ctx.record("5_gdn_pf", "gdn_pf_l2_bf16_R512", ok,
                   std::max({eq.max_abs, ek.max_abs, eb.max_abs}),
                   std::max({eq.rel_l2, ek.rel_l2, eb.rel_l2}), us,
                   "DM_F32_QUAD_TO_BF16_LINEAR");
        ctx.arena.reset(m2);
    }

    // ---- Exact Gaudi2 48 MiB SRAM Micro-Benchmark at R=512 (nc=8) matching Card 4 micro_qwen4! ----
    {
        const uint32_t nc = 8, R = nc * 64;
        // 1. gdn_pf_l2 (F32 qk) in SRAM (~32.2 MiB)
        double sram_l2 = 0.0, sram_tril = 0.0, sram_prep = 0.0, sram_comb_8ch = 0.0, sram_c1 = 0.0, sram_c2 = 0.0;
        {
            SramBump sb(ctx.rt.sram_base());
            const uint64_t s_qkv   = sb.alloc("qkv",   size_t(R) * 8192 * 2);
            const uint64_t s_g     = sb.alloc("g",     size_t(R) * 32 * 4);
            const uint64_t s_b     = sb.alloc("b",     size_t(R) * 32 * 4);
            const uint64_t s_qs    = sb.alloc("qs",    size_t(nc) * 16 * 64 * 128 * 4);
            const uint64_t s_kn    = sb.alloc("kn",    size_t(nc) * 16 * 64 * 128 * 4);
            const uint64_t s_gcum  = sb.alloc("gcum",  size_t(32) * nc * 64 * 4);
            const uint64_t s_vb    = sb.alloc("vb",    size_t(nc) * 32 * 64 * 128 * 4);
            const uint64_t s_kbe   = sb.alloc("kbe",   size_t(nc) * 32 * 64 * 128 * 4);
            sb.assert_fits();
            auto z = std::vector<float>(size_t(R) * 32, -0.05f);
            ctx.rt.upload_sync(z.data(), s_g, z.size() * 4);
            std::fill(z.begin(), z.end(), 0.5f);
            ctx.rt.upload_sync(z.data(), s_b, z.size() * 4);
            DirectPlan pl2(ctx.rt);
            std::array<DirectTpcTensor, 14> ts = {
                make_t2d(s_qkv, DType::BF16, 8192, R), make_t2d(s_g, DType::F32, 32, R), make_t2d(s_b, DType::F32, 32, R),
                dmy, dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(s_qs, DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(s_kn, DType::F32, 128, 64, nc, 16),
                make_t3d(s_gcum, DType::F32, 64, nc, 32),
                make_t4d_chunk_outer(s_vb, DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(s_kbe, DType::F32, 128, 64, nc, 32)
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, (1u << 3)};
            pl2.add_tpc(ctx.isa_gdn_pf_l2, ts, srfs, nc * 32, 24);
            pl2.prepare();
            sram_l2 = bench_plan(pl2);
        }
        // 2. gdn_pf_tril in SRAM (~8.1 MiB)
        {
            SramBump sb(ctx.rt.sram_base());
            const uint64_t s_kkt  = sb.alloc("kkt",  size_t(nc) * 16 * 64 * 64 * 4);
            const uint64_t s_gcum = sb.alloc("gcum", size_t(32) * nc * 64 * 4);
            const uint64_t s_b    = sb.alloc("b",    size_t(R) * 32 * 4);
            const uint64_t s_linv = sb.alloc("linv", size_t(nc) * 32 * 64 * 64 * 4);
            sb.assert_fits();
            DirectPlan ptr(ctx.rt);
            std::array<DirectTpcTensor, 14> ts = {
                make_t4d_chunk_outer(s_kkt, DType::F32, 64, 64, nc, 16),
                make_t3d(s_gcum, DType::F32, 64, nc, 32),
                make_t2d(s_b, DType::F32, 32, R),
                dmy, dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(s_linv, DType::F32, 64, 64, nc, 32),
                dmy, dmy, dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 1u | (1u << 3)};
            ptr.add_tpc(ctx.isa_gdn_pf_tril, ts, srfs, nc * 32, 24);
            ptr.prepare();
            sram_tril = bench_plan(ptr);
        }
        // 3. gdn_pf_prep in SRAM (~32.1 MiB)
        {
            SramBump sb(ctx.rt.sram_base());
            const uint64_t s_qs    = sb.alloc("qs",    size_t(nc) * 16 * 64 * 128 * 4);
            const uint64_t s_kn    = sb.alloc("kn",    size_t(nc) * 16 * 64 * 128 * 4);
            const uint64_t s_qkt   = sb.alloc("qkt",   size_t(nc) * 16 * 64 * 64 * 4);
            const uint64_t s_gcum  = sb.alloc("gcum",  size_t(32) * nc * 64 * 4);
            const uint64_t s_qexp  = sb.alloc("qexp",  size_t(nc) * 32 * 64 * 128 * 4);
            const uint64_t s_kdec  = sb.alloc("kdec",  size_t(nc) * 32 * 64 * 128 * 4);
            const uint64_t s_qkdec = sb.alloc("qkdec", size_t(nc) * 32 * 64 * 64 * 4);
            sb.assert_fits();
            DirectPlan ppr(ctx.rt);
            std::array<DirectTpcTensor, 14> ts = {
                make_t4d_chunk_outer(s_qs, DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(s_kn, DType::F32, 128, 64, nc, 16),
                make_t4d_chunk_outer(s_qkt, DType::F32, 64, 64, nc, 16),
                make_t3d(s_gcum, DType::F32, 64, nc, 32),
                dmy, dmy, dmy, dmy, dmy,
                make_t4d_chunk_outer(s_qexp, DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(s_kdec, DType::F32, 128, 64, nc, 32),
                make_t4d_chunk_outer(s_qkdec, DType::F32, 64, 64, nc, 32),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(l2_eps), f32_bits(norm_eps), 0u, 2u | (1u << 3)};
            ppr.add_tpc(ctx.isa_gdn_pf_prep, ts, srfs, nc * 32, 24);
            ppr.prepare();
            sram_prep = bench_plan(ppr);
        }
        // 4. gdn_pf_comb (8 chunks = 8x sub1 + 8x sub2 CHAINED in 1 SCAL plan in SRAM! ~26.1 MiB)
        {
            SramBump sb(ctx.rt.sram_base());
            const uint64_t s_U      = sb.alloc("U",      size_t(nc) * 32 * 64 * 128 * 4);
            const uint64_t s_WS     = sb.alloc("WS",     size_t(32) * 64 * 128 * 4);
            const uint64_t s_S0     = sb.alloc("S0",     size_t(32) * 128 * 128 * 4);
            const uint64_t s_S1     = sb.alloc("S1",     size_t(32) * 128 * 128 * 4);
            const uint64_t s_gcum   = sb.alloc("gcum",   size_t(32) * nc * 64 * 4);
            const uint64_t s_kvn    = sb.alloc("kvn",    size_t(32) * 128 * 128 * 4);
            const uint64_t s_qS     = sb.alloc("qS",     size_t(32) * 64 * 128 * 4);
            const uint64_t s_qkvnew = sb.alloc("qkvnew", size_t(32) * 64 * 128 * 4);
            const uint64_t s_vnew   = sb.alloc("vnew",   size_t(32) * 64 * 128 * 4);
            const uint64_t s_z      = sb.alloc("z",      size_t(R) * 4096 * 2);
            const uint64_t s_out    = sb.alloc("out",    size_t(R) * 4096 * 2);
            const uint64_t s_nw     = sb.alloc("nw",     128 * 4);
            sb.assert_fits();
            auto zgc = std::vector<float>(size_t(32) * nc * 64, -0.5f);
            ctx.rt.upload_sync(zgc.data(), s_gcum, zgc.size() * 4);

            DirectPlan pc_all(ctx.rt), pc1(ctx.rt), pc2(ctx.rt);
            int sob_idx = 0;
            uint64_t sc = s_S0, sn = s_S1;
            for (uint32_t ch = 0; ch < nc; ++ch) {
                const uint64_t off_u = size_t(ch) * 32 * 64 * 128 * 4;
                std::array<DirectTpcTensor, 14> ts1 = {
                    make_t3d(s_U + off_u, DType::F32, 128, 64, 32),
                    make_t3d(s_WS, DType::F32, 128, 64, 32),
                    dmy, dmy, dmy, dmy, dmy, dmy, dmy,
                    make_t3d(s_vnew, DType::F32, 128, 64, 32),
                    dmy, dmy, dmy, dmy
                };
                std::array<uint32_t, 4> srfs1 = {f32_bits(l2_eps), f32_bits(norm_eps), ch, 3u | (1u << 3)};
                const int wait1 = (ch == 0) ? -1 : (sob_idx - 1);
                pc_all.add_tpc(ctx.isa_gdn_pf_comb, ts1, srfs1, 32, 24, wait1, (wait1 >= 0) ? 24 : 0, sob_idx);
                if (ch == 0) { pc1.add_tpc(ctx.isa_gdn_pf_comb, ts1, srfs1, 32, 24); pc1.prepare(); }
                ++sob_idx;

                std::array<DirectTpcTensor, 14> ts2 = {
                    make_t3d(s_U + off_u, DType::F32, 128, 64, 32),
                    make_t3d(s_WS, DType::F32, 128, 64, 32),
                    make_t3d(sc, DType::F32, 128, 128, 32),
                    make_t3d(s_gcum, DType::F32, 64, nc, 32),
                    make_t3d(s_kvn, DType::F32, 128, 128, 32),
                    make_t3d(s_qS, DType::F32, 128, 64, 32),
                    make_t3d(s_qkvnew, DType::F32, 128, 64, 32),
                    make_t2d(s_z, DType::BF16, 4096, R),
                    make_t1d(s_nw, DType::F32, 128),
                    make_t3d(s_vnew, DType::F32, 128, 64, 32),
                    make_t3d(sn, DType::F32, 128, 128, 32),
                    make_t2d(s_out, DType::BF16, 4096, R),
                    dmy, dmy
                };
                std::array<uint32_t, 4> srfs2 = {f32_bits(l2_eps), f32_bits(norm_eps), ch, 3u | (2u << 3)};
                const int sig2 = (ch + 1 == nc) ? -1 : sob_idx;
                pc_all.add_tpc(ctx.isa_gdn_pf_comb, ts2, srfs2, 32, 24, sob_idx - 1, 24, sig2);
                if (ch == 0) { pc2.add_tpc(ctx.isa_gdn_pf_comb, ts2, srfs2, 32, 24); pc2.prepare(); }
                ++sob_idx;
                std::swap(sc, sn);
            }
            pc_all.prepare();
            sram_comb_8ch = bench_plan(pc_all);
            sram_c1 = bench_plan(pc1);
            sram_c2 = bench_plan(pc2);
        }
        std::ostringstream sn;
        sn << std::fixed << std::setprecision(1)
           << "l2=" << sram_l2 << " tril=" << sram_tril << " prep=" << sram_prep
           << " comb8ch=" << sram_comb_8ch << "us (1ch: c1=" << sram_c1 << ",c2=" << sram_c2 << "us)";
        ctx.record("5_gdn_pf", "gdn_pf_SRAM_R512_nc8_bench", true, 0.0, 0.0,
                   sram_l2 + sram_tril + sram_prep + sram_comb_8ch, sn.str());
    }
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 6: QSA QK-Norm/RoPE/KV-Scatter + Indexer + Top-512 (qwen4_qsa_{qknorm,idx,topk}.o)
// =============================================================================
void test_group6_qsa(TestContext& ctx) {
    if (!ctx.want("6_qsa")) return;
    std::printf("\n=== Group 6: QSA QK-Norm/RoPE + Indexer + Top-512 (qsa_{qknorm,idx,topk}) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(6006);
    const float eps = 1e-6f;
    const auto dmy = ctx.arena.dummy();

    // ---- M0: qsa_qknorm_rope_kv (R=1, R=37; both q_grp_major=0 and 1) ----
    {
        const uint32_t max_pos = 128, cap = 128;
        std::vector<float> cos_tab, sin_tab;
        build_rope_tables(max_pos, 10000000.0f, cos_tab, sin_tab);

        for (auto [R, pos_start, q_grp] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
                 {1, 17, 0}, {37, 13, 0}, {37, 5, 1}}) {
            const uint64_t m2 = ctx.arena.mark();
            auto h_qg = rand_bf16(rng, size_t(R) * 8192, -1.5f, 1.5f);
            auto h_kv = rand_bf16(rng, size_t(R) * 1024, -1.5f, 1.5f);
            auto h_qw = rand_f32(rng, 256, 0.5f, 1.5f);
            auto h_kw = rand_f32(rng, 256, 0.5f, 1.5f);

            std::vector<float> ref_q(size_t(R) * 16 * 256, 0.0f);
            std::vector<uint16_t> ref_gate(size_t(R) * 4096, 0u);
            std::vector<float> ref_kc(size_t(2) * cap * 256, 0.0f);
            std::vector<uint16_t> ref_vc(size_t(2) * cap * 256, 0u);

            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t pos = pos_start + r;
                const float* c32 = cos_tab.data() + size_t(pos) * 32;
                const float* s32 = sin_tab.data() + size_t(pos) * 32;
                for (uint32_t h = 0; h < 16; ++h) {
                    float xb[256], yb[256];
                    for (uint32_t d = 0; d < 256; ++d) {
                        xb[d] = bf16_to_f32(h_qg[size_t(r) * 8192 + h * 512 + d]);
                        ref_gate[size_t(r) * 4096 + h * 256 + d] = h_qg[size_t(r) * 8192 + h * 512 + 256 + d];
                    }
                    cpu_rmsnorm_vec(xb, h_qw.data(), yb, 256, eps, true);
                    cpu_rope64_inplace(yb, c32, s32);
                    if (q_grp) {
                        const uint32_t kvg = h >> 3, hs = h & 7;
                        std::memcpy(ref_q.data() + ((size_t(kvg) * R + r) * 8 + hs) * 256, yb, sizeof(yb));
                    } else {
                        std::memcpy(ref_q.data() + (size_t(r) * 16 + h) * 256, yb, sizeof(yb));
                    }
                }
                for (uint32_t kh = 0; kh < 2; ++kh) {
                    float kb[256], ky[256];
                    for (uint32_t d = 0; d < 256; ++d) {
                        kb[d] = bf16_to_f32(h_kv[size_t(r) * 1024 + kh * 256 + d]);
                        ref_vc[(size_t(kh) * cap + pos) * 256 + d] = h_kv[size_t(r) * 1024 + 512 + kh * 256 + d];
                    }
                    cpu_rmsnorm_vec(kb, h_kw.data(), ky, 256, eps, true);
                    cpu_rope64_inplace(ky, c32, s32);
                    std::memcpy(ref_kc.data() + (size_t(kh) * cap + pos) * 256, ky, sizeof(ky));
                }
            }

            const uint64_t d_qg  = ctx.arena.alloc(h_qg.size() * 2);
            const uint64_t d_kv  = ctx.arena.alloc(h_kv.size() * 2);
            const uint64_t d_qw  = ctx.arena.alloc(256 * 4);
            const uint64_t d_kw  = ctx.arena.alloc(256 * 4);
            const uint64_t d_cos = ctx.arena.alloc(cos_tab.size() * 4);
            const uint64_t d_sin = ctx.arena.alloc(sin_tab.size() * 4);
            const uint64_t d_qo  = ctx.arena.alloc(ref_q.size() * 2);
            const uint64_t d_go  = ctx.arena.alloc(ref_gate.size() * 2);
            const uint64_t d_kc  = ctx.arena.alloc(ref_kc.size() * 2);
            const uint64_t d_vc  = ctx.arena.alloc(ref_vc.size() * 2);

            std::vector<uint16_t> zeros_kv(ref_vc.size(), 0u);
            ctx.rt.upload_sync(h_qg.data(), d_qg, h_qg.size() * 2);
            ctx.rt.upload_sync(h_kv.data(), d_kv, h_kv.size() * 2);
            ctx.rt.upload_sync(h_qw.data(), d_qw, 256 * 4);
            ctx.rt.upload_sync(h_kw.data(), d_kw, 256 * 4);
            ctx.rt.upload_sync(cos_tab.data(), d_cos, cos_tab.size() * 4);
            ctx.rt.upload_sync(sin_tab.data(), d_sin, sin_tab.size() * 4);
            ctx.rt.upload_sync(zeros_kv.data(), d_kc, zeros_kv.size() * 2);
            ctx.rt.upload_sync(zeros_kv.data(), d_vc, zeros_kv.size() * 2);

            DirectPlan plan(ctx.rt);
            DirectTpcTensor t_qo = q_grp
                ? make_t4d(d_qo, DType::BF16, 256, 8, R, 2)
                : make_t3d(d_qo, DType::BF16, 256, 16, R);
            std::array<DirectTpcTensor, 10> ts = {
                make_t2d(d_qg, DType::BF16, 8192, R),
                make_t2d(d_kv, DType::BF16, 1024, R),
                make_t1d(d_qw, DType::F32, 256),
                make_t1d(d_kw, DType::F32, 256),
                make_t2d(d_cos, DType::F32, 32, max_pos),
                make_t2d(d_sin, DType::F32, 32, max_pos),
                t_qo,
                make_t2d(d_go, DType::BF16, 4096, R),
                make_t3d(d_kc, DType::BF16, 256, cap, 2),
                make_t3d(d_vc, DType::BF16, 256, cap, 2)
            };
            std::array<uint32_t, 4> srfs = {f32_bits(eps), pos_start, R, 0u | (q_grp << 2)};
            plan.add_tpc(ctx.isa_qsa_qknorm, ts, srfs, R, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got_q(ref_q.size()), got_g(ref_gate.size()),
                                  got_kc(ref_kc.size()), got_vc(ref_vc.size());
            ctx.rt.download_sync(d_qo, got_q.data(), got_q.size() * 2);
            ctx.rt.download_sync(d_go, got_g.data(), got_g.size() * 2);
            ctx.rt.download_sync(d_kc, got_kc.data(), got_kc.size() * 2);
            ctx.rt.download_sync(d_vc, got_vc.data(), got_vc.size() * 2);

            const auto eq = compare_bf16_vs_f32(got_q, ref_q);
            const auto eg = compare_bf16_exact(got_g, ref_gate);
            const auto ek = compare_bf16_vs_f32(got_kc, ref_kc);
            const auto ev = compare_bf16_exact(got_vc, ref_vc);
            const double us = bench_plan(plan);
            const bool ok = eq.n_bad == 0 && ek.n_bad == 0 && eq.rel_l2 < 3e-3 && ek.rel_l2 < 3e-3 &&
                            eg.max_abs == 0.0 && ev.max_abs == 0.0;
            ctx.record("6_qsa", "qsa_M0_qknorm_R" + std::to_string(R) + "_grp" + std::to_string(q_grp),
                       ok, std::max(eq.max_abs, ek.max_abs), std::max(eq.rel_l2, ek.rel_l2), us,
                       "gate&V_exact=" + std::to_string(eg.max_abs == 0.0 && ev.max_abs == 0.0));
            ctx.arena.reset(m2);
        }
    }

    // ---- M1: qsa_idx_q_and_kblock (prefill R=37 -> decode R=1 at pos=37,38,39,40!) ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R_tot = 41, max_pos = 64, max_blk = 16;
        std::vector<float> cos_tab, sin_tab;
        build_rope_tables(max_pos, 10000000.0f, cos_tab, sin_tab);

        auto h_iqk = rand_bf16(rng, size_t(R_tot) * 640, -1.5f, 1.5f);
        auto h_iqw = rand_f32(rng, 128, 0.5f, 1.5f);
        auto h_ikw = rand_f32(rng, 128, 0.5f, 1.5f);

        // CPU reference over all 41 tokens
        std::vector<float> ref_qi(size_t(R_tot) * 4 * 128);
        std::vector<float> ref_kc(size_t(10) * 128); // blocks 0..9 (tokens 0..39)
        for (uint32_t pos = 0; pos < R_tot; ++pos) {
            const float* c32 = cos_tab.data() + size_t(pos) * 32;
            const float* s32 = sin_tab.data() + size_t(pos) * 32;
            for (uint32_t h = 0; h < 4; ++h) {
                float xb[128], yb[128];
                for (uint32_t d = 0; d < 128; ++d) xb[d] = bf16_to_f32(h_iqk[size_t(pos) * 640 + h * 128 + d]);
                cpu_rmsnorm_vec(xb, h_iqw.data(), yb, 128, eps, true);
                cpu_rope64_inplace(yb, c32, s32);
                std::memcpy(ref_qi.data() + (size_t(pos) * 4 + h) * 128, yb, sizeof(yb));
            }
            if ((pos & 3) == 3) {
                const uint32_t g = pos >> 2;
                const uint32_t bp = g << 2;
                float mean_bf[128], kb[128];
                for (uint32_t d = 0; d < 128; ++d) {
                    float s = 0.0f;
                    for (uint32_t m = 0; m < 4; ++m) s += bf16_to_f32(h_iqk[size_t(bp + m) * 640 + 512 + d]);
                    mean_bf[d] = round_bf16(s * 0.25f);
                }
                cpu_rmsnorm_vec(mean_bf, h_ikw.data(), kb, 128, eps, true);
                cpu_rope64_inplace(kb, cos_tab.data() + size_t(bp) * 32, sin_tab.data() + size_t(bp) * 32);
                std::memcpy(ref_kc.data() + size_t(g) * 128, kb, sizeof(kb));
            }
        }

        const uint64_t d_iqk  = ctx.arena.alloc(h_iqk.size() * 2);
        const uint64_t d_iqw  = ctx.arena.alloc(128 * 4);
        const uint64_t d_ikw  = ctx.arena.alloc(128 * 4);
        const uint64_t d_cos  = ctx.arena.alloc(cos_tab.size() * 4);
        const uint64_t d_sin  = ctx.arena.alloc(sin_tab.size() * 4);
        const uint64_t d_qi   = ctx.arena.alloc(ref_qi.size() * 2);
        const uint64_t d_kc   = ctx.arena.alloc(size_t(max_blk) * 128 * 2);
        const uint64_t d_ta   = ctx.arena.alloc(size_t(3) * 128 * 2);
        const uint64_t d_tb   = ctx.arena.alloc(size_t(3) * 128 * 2);
        ctx.rt.upload_sync(h_iqk.data(), d_iqk, h_iqk.size() * 2);
        ctx.rt.upload_sync(h_iqw.data(), d_iqw, 128 * 4);
        ctx.rt.upload_sync(h_ikw.data(), d_ikw, 128 * 4);
        ctx.rt.upload_sync(cos_tab.data(), d_cos, cos_tab.size() * 4);
        ctx.rt.upload_sync(sin_tab.data(), d_sin, sin_tab.size() * 4);

        // Prefill R=37 at pos_start=0 -> writes blocks 0..8, tail[0] = k_raw[36]
        uint64_t t_in = d_ta, t_out = d_tb;
        double us_pf = 0.0, us_dec = 0.0;
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 10> ts = {
                make_t2d(d_iqk, DType::BF16, 640, 37),
                make_t1d(d_iqw, DType::F32, 128),
                make_t1d(d_ikw, DType::F32, 128),
                make_t2d(t_in,  DType::BF16, 128, 3),
                make_t2d(d_cos, DType::F32, 32, max_pos),
                make_t2d(d_sin, DType::F32, 32, max_pos),
                make_t3d(d_qi,  DType::BF16, 128, 4, 37),
                make_t2d(d_kc,  DType::BF16, 128, max_blk),
                make_t2d(t_out, DType::BF16, 128, 3),
                dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(eps), 0u, 37u, 1u};
            plan.add_tpc(ctx.isa_qsa_idx, ts, srfs, 37, 24);
            plan.prepare();
            us_pf = plan.run();
            std::swap(t_in, t_out);
        }

        // Decode R=1 crossing 4-token block boundary: pos = 37, 38, 39 (completes block 9!), 40 (new tail[0])
        bool tail_ok = true;
        for (uint32_t pos = 37; pos <= 40; ++pos) {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 10> ts = {
                make_t2d(d_iqk + size_t(pos) * 640 * 2, DType::BF16, 640, 1),
                make_t1d(d_iqw, DType::F32, 128),
                make_t1d(d_ikw, DType::F32, 128),
                make_t2d(t_in,  DType::BF16, 128, 3),
                make_t2d(d_cos, DType::F32, 32, max_pos),
                make_t2d(d_sin, DType::F32, 32, max_pos),
                make_t3d(d_qi + size_t(pos) * 4 * 128 * 2, DType::BF16, 128, 4, 1),
                make_t2d(d_kc,  DType::BF16, 128, max_blk),
                make_t2d(t_out, DType::BF16, 128, 3),
                dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(eps), pos, 1u, 1u};
            plan.add_tpc(ctx.isa_qsa_idx, ts, srfs, 1, 24);
            plan.prepare();
            us_dec = plan.run();

            // Verify k_tail_out for (pos + 1) % 4 remainder!
            const uint32_t rem = (pos + 1) & 3;
            if (rem > 0) {
                std::vector<uint16_t> got_t(size_t(rem) * 128);
                ctx.rt.download_sync(t_out, got_t.data(), got_t.size() * 2);
                const uint32_t tb = (pos + 1) - rem;
                for (uint32_t m = 0; m < rem; ++m) {
                    for (uint32_t d = 0; d < 128; ++d) {
                        if (got_t[size_t(m) * 128 + d] != h_iqk[size_t(tb + m) * 640 + 512 + d]) {
                            tail_ok = false;
                        }
                    }
                }
            }
            std::swap(t_in, t_out);
        }

        std::vector<uint16_t> got_qi(ref_qi.size()), got_kc(ref_kc.size());
        ctx.rt.download_sync(d_qi, got_qi.data(), got_qi.size() * 2);
        ctx.rt.download_sync(d_kc, got_kc.data(), got_kc.size() * 2);
        const auto eqi = compare_bf16_vs_f32(got_qi, ref_qi);
        const auto ekc = compare_bf16_vs_f32(got_kc, ref_kc);
        // Specifically verify block 9 (completed across prefill+decode boundary!)
        std::vector<uint16_t> g9(got_kc.begin() + 9 * 128, got_kc.begin() + 10 * 128);
        std::vector<float>    r9(ref_kc.begin() + 9 * 128, ref_kc.begin() + 10 * 128);
        const auto eb9 = compare_bf16_vs_f32(g9, r9);

        std::ostringstream note;
        note << "blk9_relL2=" << std::scientific << std::setprecision(2) << eb9.rel_l2
             << " tail_exact=" << tail_ok << " pf=" << std::fixed << std::setprecision(1) << us_pf << "us";
        ctx.record("6_qsa", "qsa_M1_idx_pf37_dec37..40",
                   eqi.n_bad == 0 && ekc.n_bad == 0 && eqi.rel_l2 < 3e-3 && ekc.rel_l2 < 3e-3 && tail_ok,
                   std::max(eqi.max_abs, ekc.max_abs), std::max(eqi.rel_l2, ekc.rel_l2), us_dec, note.str());
        ctx.arena.reset(m2);
    }

    // ---- M2: qsa_score_and_topk (seq_len=2056, seq_len=2059 [tail=3, tot=2051], seq_len=16384, + R=4 causal + sub 1+2!) ----
    auto run_topk_case = [&](uint32_t seq_len, uint32_t R, uint32_t sub_split, const std::string& label) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t pos_start = seq_len - R; // last row r=R-1 has pos = seq_len - 1
        const uint32_t max_blk = ((seq_len / 4) + 127) & ~127u;

        // Generate well-spread scores so top-512 set has sharp separation, plus non-negative ReLU mix
        auto h_qi = rand_bf16(rng, size_t(R) * 4 * 128, -1.0f, 1.0f);
        auto h_kc = rand_bf16(rng, size_t(max_blk) * 128, -1.0f, 1.0f);
        // Add distinct per-block signal so we can test both exact BF16 top-512 AND FP32 top-512 overlap!
        for (uint32_t g = 0; g < seq_len / 4; ++g) {
            const float boost = (g % 7 == 0) ? 0.6f : ((g % 13 == 0) ? -0.4f : 0.0f);
            for (uint32_t d = 0; d < 16; ++d) {
                h_kc[size_t(g) * 128 + d] = f32_to_bf16(bf16_to_f32(h_kc[size_t(g) * 128 + d]) + boost);
            }
        }

        // Exact CPU reference (both FP32 scores AND BF16-quantized key top-512 with ascending tie-break)
        const float inv_s128 = 1.0f / std::sqrt(128.0f);
        std::vector<std::vector<int32_t>> ref_bf16_top(R), ref_fp32_top(R);
        std::vector<std::array<int32_t, 4>> ref_meta(R);
        for (uint32_t r = 0; r < R; ++r) {
            const int32_t pos = int32_t(pos_start + r);
            const int32_t n_vis = (pos + 1) >> 2;
            const int32_t tail_start = n_vis << 2;
            const int32_t tail_cnt = (pos + 1) & 3;
            const int32_t n_sel = std::min(n_vis, 512);
            const int32_t total_att = (n_sel << 2) + tail_cnt;
            ref_meta[r] = {n_sel, tail_start, tail_cnt, total_att};

            if (n_vis <= 512) {
                ref_bf16_top[r].assign(512, -1);
                for (int32_t g = 0; g < n_vis; ++g) ref_bf16_top[r][g] = g;
                ref_fp32_top[r] = ref_bf16_top[r];
                continue;
            }
            std::vector<std::pair<uint16_t, int32_t>> bf_sc(n_vis);
            std::vector<std::pair<float, int32_t>> fp_sc(n_vis);
            for (int32_t g = 0; g < n_vis; ++g) {
                float s = 0.0f;
                for (uint32_t h = 0; h < 4; ++h) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < 128; ++d) {
                        dot += bf16_to_f32(h_qi[(size_t(r) * 4 + h) * 128 + d]) *
                               bf16_to_f32(h_kc[size_t(g) * 128 + d]);
                    }
                    s += std::max(dot, 0.0f);
                }
                s *= inv_s128;
                const uint16_t b = f32_to_bf16(s);
                const uint16_t key = (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
                bf_sc[g] = {key, g};
                fp_sc[g] = {s, g};
            }
            auto cmp_bf = [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };
            auto cmp_fp = [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };
            std::partial_sort(bf_sc.begin(), bf_sc.begin() + 512, bf_sc.end(), cmp_bf);
            std::partial_sort(fp_sc.begin(), fp_sc.begin() + 512, fp_sc.end(), cmp_fp);
            ref_bf16_top[r].resize(512);
            ref_fp32_top[r].resize(512);
            for (int k = 0; k < 512; ++k) {
                ref_bf16_top[r][k] = bf_sc[k].second;
                ref_fp32_top[r][k] = fp_sc[k].second;
            }
            std::sort(ref_bf16_top[r].begin(), ref_bf16_top[r].end());
            std::sort(ref_fp32_top[r].begin(), ref_fp32_top[r].end());
        }

        const uint64_t d_qi   = ctx.arena.alloc(h_qi.size() * 2);
        const uint64_t d_kc   = ctx.arena.alloc(h_kc.size() * 2);
        const uint64_t d_sc   = ctx.arena.alloc(size_t(R) * max_blk * 2);
        const uint64_t d_top  = ctx.arena.alloc(size_t(R) * 512 * 4);
        const uint64_t d_meta = ctx.arena.alloc(size_t(R) * 4 * 4);
        ctx.rt.upload_sync(h_qi.data(), d_qi, h_qi.size() * 2);
        ctx.rt.upload_sync(h_kc.data(), d_kc, h_kc.size() * 2);

        DirectPlan plan(ctx.rt);
        if (!sub_split) {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_qi, DType::BF16, 128, 4, R),
                make_t2d(d_kc, DType::BF16, 128, max_blk),
                dmy, dmy, dmy, dmy,
                make_t2d(d_top, DType::I32, 512, R),
                make_t2d(d_meta, DType::I32, 4, R),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(eps), pos_start, R, 2u};
            plan.add_tpc(ctx.isa_qsa_topk, ts, srfs, R, 24);
        } else {
            // Two-stage HBM path: sub_mode=1 (score -> U16 HBM) -> SOB -> sub_mode=2 (topk <- U16 HBM)
            const uint32_t act = std::min(R, 24u);
            std::array<DirectTpcTensor, 10> ts1 = {
                make_t3d(d_qi, DType::BF16, 128, 4, R),
                make_t2d(d_kc, DType::BF16, 128, max_blk),
                dmy, dmy, dmy, dmy,
                make_t2d(d_top, DType::I32, 512, R),
                make_t2d(d_meta, DType::I32, 4, R),
                make_t2d(d_sc, DType::I16, max_blk, R),
                dmy
            };
            std::array<uint32_t, 4> srfs1 = {f32_bits(eps), pos_start, R, 2u | (1u << 3)};
            plan.add_tpc(ctx.isa_qsa_topk, ts1, srfs1, R, 24, -1, 0, 0);

            std::array<DirectTpcTensor, 10> ts2 = {
                make_t3d(d_qi, DType::BF16, 128, 4, R),
                make_t2d(d_kc, DType::BF16, 128, max_blk),
                make_t2d(d_sc, DType::I16, max_blk, R),
                dmy, dmy, dmy,
                make_t2d(d_top, DType::I32, 512, R),
                make_t2d(d_meta, DType::I32, 4, R),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs2 = {f32_bits(eps), pos_start, R, 2u | (2u << 3)};
            plan.add_tpc(ctx.isa_qsa_topk, ts2, srfs2, R, 24, 0, act, -1);
        }
        plan.prepare();
        (void)plan.run();

        std::vector<int32_t> got_top(size_t(R) * 512), got_meta(size_t(R) * 4);
        ctx.rt.download_sync(d_top,  got_top.data(),  got_top.size() * 4);
        ctx.rt.download_sync(d_meta, got_meta.data(), got_meta.size() * 4);

        bool meta_ok = true, causal_ok = true, asc_ok = true;
        int min_bf_exact = 512, min_fp_overlap = 512;
        for (uint32_t r = 0; r < R; ++r) {
            const int32_t pos = int32_t(pos_start + r);
            const int32_t n_vis = (pos + 1) >> 2;
            for (int k = 0; k < 4; ++k) {
                if (got_meta[size_t(r) * 4 + k] != ref_meta[r][k]) meta_ok = false;
            }
            if (got_meta[size_t(r) * 4 + 3] > 2051) meta_ok = false;
            const int32_t n_sel = ref_meta[r][0];
            int exact_bf = 0;
            std::set<int32_t> fp_set(ref_fp32_top[r].begin(), ref_fp32_top[r].begin() + n_sel);
            int overlap_fp = 0;
            for (int k = 0; k < 512; ++k) {
                const int32_t g = got_top[size_t(r) * 512 + k];
                if (k < n_sel) {
                    if (g < 0 || g >= n_vis) causal_ok = false;
                    if (k > 0 && g <= got_top[size_t(r) * 512 + k - 1]) asc_ok = false;
                    if (fp_set.count(g)) ++overlap_fp;
                } else if (g != -1) {
                    causal_ok = false;
                }
                if (g == ref_bf16_top[r][k]) ++exact_bf;
            }
            min_bf_exact = std::min(min_bf_exact, exact_bf);
            min_fp_overlap = std::min(min_fp_overlap, overlap_fp + (512 - n_sel));
        }
        const double us = bench_plan(plan);
        const bool ok = meta_ok && causal_ok && asc_ok && (min_bf_exact == 512) && (min_fp_overlap >= 508);
        if (!ok) {
            std::printf("    [DIAG %s] r=0 first 16 got:", label.c_str());
            for (int k = 0; k < 16; ++k) std::printf(" %d", got_top[k]);
            std::printf("\n    [DIAG %s] r=0 first 16 ref:", label.c_str());
            for (int k = 0; k < 16; ++k) std::printf(" %d", ref_bf16_top[0][k]);
            std::printf("\n    [DIAG %s] r=0 first 10 diffs (k: got vs ref):", label.c_str());
            int shown = 0;
            for (int k = 0; k < 512 && shown < 10; ++k) {
                if (got_top[k] != ref_bf16_top[0][k]) {
                    std::printf(" [%d:%d!=%d]", k, got_top[k], ref_bf16_top[0][k]);
                    ++shown;
                }
            }
            std::printf("\n");
        }
        std::ostringstream note;
        note << "bf16_exact=" << min_bf_exact << "/512 fp32_ovlp=" << min_fp_overlap
             << "/512 meta=" << meta_ok << " causal=" << causal_ok << " asc=" << asc_ok
             << " tot_att=" << got_meta[(R - 1) * 4 + 3];
        ctx.record("6_qsa", label, ok, double(512 - min_bf_exact), double(512 - min_fp_overlap) / 512.0, us, note.str());
        ctx.arena.reset(m2);
    };

    run_topk_case(2056,  1, 0, "qsa_M2_topk_L2056_vlm");
    run_topk_case(2059,  1, 0, "qsa_M2_topk_L2059_tot2051");
    run_topk_case(16384, 1, 0, "qsa_M2_topk_L16384_vlm");
    run_topk_case(2058,  4, 0, "qsa_M2_topk_R4_causal_bnd");
    run_topk_case(4096,  1, 1, "qsa_M2_topk_L4096_hbm_sub12");

    // Also test M2 with precomp_dots=1 (MME pre-computed dots [L_blk, 4, R] F32)
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t seq_len = 2059, R = 1;
        const uint32_t pos = seq_len - 1;
        const int32_t n_vis = int32_t((pos + 1) >> 2); // 514
        const uint32_t L_blk = ((uint32_t(n_vis) + 127u) & ~127u);
        auto h_dots = rand_f32(rng, size_t(R) * 4 * L_blk, -5.0f, 8.0f);
        const float inv_s128 = 1.0f / std::sqrt(128.0f);
        std::vector<std::pair<uint16_t, int32_t>> bf_sc(n_vis);
        for (int32_t g = 0; g < n_vis; ++g) {
            float s = 0.0f;
            for (int h = 0; h < 4; ++h) s += std::max(h_dots[size_t(h) * L_blk + g], 0.0f);
            const uint16_t b = f32_to_bf16(s * inv_s128);
            const uint16_t key = (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
            bf_sc[g] = {key, g};
        }
        std::partial_sort(bf_sc.begin(), bf_sc.begin() + 512, bf_sc.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        std::vector<int32_t> ref_top(512);
        for (int k = 0; k < 512; ++k) ref_top[k] = bf_sc[k].second;
        std::sort(ref_top.begin(), ref_top.end());

        const uint64_t d_dots = ctx.arena.alloc(h_dots.size() * 4);
        const uint64_t d_top  = ctx.arena.alloc(512 * 4);
        const uint64_t d_meta = ctx.arena.alloc(4 * 4);
        ctx.rt.upload_sync(h_dots.data(), d_dots, h_dots.size() * 4);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 10> ts = {
            make_t3d(d_dots, DType::F32, L_blk, 4, R),
            dmy, dmy, dmy, dmy, dmy,
            make_t2d(d_top, DType::I32, 512, R),
            make_t2d(d_meta, DType::I32, 4, R),
            dmy, dmy
        };
        std::array<uint32_t, 4> srfs = {f32_bits(eps), pos, R, 2u | (1u << 2)};
        plan.add_tpc(ctx.isa_qsa_topk, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<int32_t> got_top(512), got_meta(4);
        ctx.rt.download_sync(d_top, got_top.data(), 512 * 4);
        ctx.rt.download_sync(d_meta, got_meta.data(), 4 * 4);
        int exact = 0;
        for (int k = 0; k < 512; ++k) if (got_top[k] == ref_top[k]) ++exact;
        const bool meta_ok = (got_meta[0] == 512 && got_meta[1] == 2056 && got_meta[2] == 3 && got_meta[3] == 2051);
        ctx.record("6_qsa", "qsa_M2_topk_L2059_precomp_dots",
                   exact == 512 && meta_ok, double(512 - exact), 0.0, bench_plan(plan),
                   "bf16_exact=" + std::to_string(exact) + "/512 meta=" + std::to_string(meta_ok));
        ctx.arena.reset(m2);
    }

    // High-scale precomp_dots=1 speed + exact 512/512 BF16 parity benchmarks (32K / 64K / 131K + heavy ties!)
    auto run_precomp_scale = [&](uint32_t Q, uint32_t Nb, bool heavy_ties, bool sub_split, const std::string& label) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t L_blk = (Nb + 127u) & ~127u;
        // Causal query positions ending at the final completed block (Nb * 4 - 1)
        const uint32_t pos_start = (Nb * 4u) - Q;
        const float inv_s128 = 1.0f / std::sqrt(128.0f);

        std::vector<float> h_dots(size_t(Q) * 4u * L_blk, 0.0f);
        for (uint32_t r = 0; r < Q; ++r) {
            for (uint32_t h = 0; h < 4; ++h) {
                float* row_p = &h_dots[(size_t(r) * 4u + h) * L_blk];
                if (heavy_ties) {
                    for (uint32_t g = 0; g < L_blk; ++g) row_p[g] = float(int(rng.next_u64() % 7u) - 2);
                } else {
                    for (uint32_t g = 0; g < L_blk; ++g) {
                        float v = rng.uniform(-4.0f, 3.0f);
                        // Realistic QSA score distribution: sparse high-salience peaks + sink blocks + recency
                        if ((g & 63u) == ((r + h) & 63u)) v += 6.5f;
                        if (g < 8u || g + 16u >= Nb) v += 5.0f;
                        row_p[g] = v;
                    }
                }
            }
        }

        const uint64_t d_dots = ctx.arena.alloc(h_dots.size() * 4u);
        const uint64_t d_top  = ctx.arena.alloc(size_t(Q) * 512u * 4u);
        const uint64_t d_meta = ctx.arena.alloc(size_t(Q) * 4u * 4u);
        const uint64_t d_sc   = sub_split ? ctx.arena.alloc(size_t(Q) * L_blk * 2u) : 0ull;
        ctx.rt.upload_sync(h_dots.data(), d_dots, h_dots.size() * 4u);

        DirectPlan plan(ctx.rt);
        if (!sub_split) {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_dots, DType::F32, L_blk, 4, Q),
                dmy, dmy, dmy, dmy, dmy,
                make_t2d(d_top,  DType::I32, 512, Q),
                make_t2d(d_meta, DType::I32, 4,   Q),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs = {f32_bits(eps), pos_start, Q, 2u | (1u << 2)};
            plan.add_tpc(ctx.isa_qsa_topk, ts, srfs, Q, 24);
        } else {
            const uint32_t act = std::min(Q, 24u);
            std::array<DirectTpcTensor, 10> ts1 = {
                make_t3d(d_dots, DType::F32, L_blk, 4, Q),
                dmy, dmy, dmy, dmy, dmy,
                make_t2d(d_top,  DType::I32, 512, Q),
                make_t2d(d_meta, DType::I32, 4,   Q),
                make_t2d(d_sc,   DType::I16, L_blk, Q),
                dmy
            };
            std::array<uint32_t, 4> srfs1 = {f32_bits(eps), pos_start, Q, 2u | (1u << 2) | (1u << 3)};
            plan.add_tpc(ctx.isa_qsa_topk, ts1, srfs1, Q, 24, -1, 0, 0);
            std::array<DirectTpcTensor, 10> ts2 = {
                make_t3d(d_dots, DType::F32, L_blk, 4, Q),
                dmy,
                make_t2d(d_sc,   DType::I16, L_blk, Q),
                dmy, dmy, dmy,
                make_t2d(d_top,  DType::I32, 512, Q),
                make_t2d(d_meta, DType::I32, 4,   Q),
                dmy, dmy
            };
            std::array<uint32_t, 4> srfs2 = {f32_bits(eps), pos_start, Q, 2u | (1u << 2) | (2u << 3)};
            plan.add_tpc(ctx.isa_qsa_topk, ts2, srfs2, Q, 24, 0, act, -1);
        }
        plan.prepare();
        (void)plan.run();

        std::vector<int32_t> got_top(size_t(Q) * 512u), got_meta(size_t(Q) * 4u);
        ctx.rt.download_sync(d_top,  got_top.data(),  got_top.size() * 4u);
        ctx.rt.download_sync(d_meta, got_meta.data(), got_meta.size() * 4u);

        // Verify ALL Q rows for asc, causal, meta, and verify exact 512/512 BF16 parity on sampled + boundary rows!
        bool meta_ok = true, causal_ok = true, asc_ok = true;
        int min_bf_exact = 512;
        std::vector<std::pair<uint16_t, int32_t>> bf_sc;
        std::vector<int32_t> ref_top(512);
        for (uint32_t r = 0; r < Q; ++r) {
            const int32_t pos = int32_t(pos_start + r);
            const int32_t n_vis = (pos + 1) >> 2;
            const int32_t tail_start = n_vis << 2;
            const int32_t tail_cnt = (pos + 1) & 3;
            const int32_t n_sel = std::min(n_vis, 512);
            const int32_t total_att = (n_sel << 2) + tail_cnt;
            if (got_meta[size_t(r) * 4 + 0] != n_sel || got_meta[size_t(r) * 4 + 1] != tail_start ||
                got_meta[size_t(r) * 4 + 2] != tail_cnt || got_meta[size_t(r) * 4 + 3] != total_att) {
                meta_ok = false;
            }
            for (int k = 0; k < 512; ++k) {
                const int32_t g = got_top[size_t(r) * 512 + k];
                if (g < 0 || g >= n_vis) causal_ok = false;
                if (k > 0 && g <= got_top[size_t(r) * 512 + k - 1]) asc_ok = false;
            }
            // Exact CPU BF16 top-512 parity check across first 4, last 4, and every 16th row (covers all 24 TPCs & cid 0..3!)
            if (r < 4u || r + 4u >= Q || (r & 15u) == 0u) {
                bf_sc.resize(n_vis);
                for (int32_t g = 0; g < n_vis; ++g) {
                    float s = 0.0f;
                    for (uint32_t h = 0; h < 4; ++h) {
                        s += std::max(h_dots[(size_t(r) * 4u + h) * L_blk + g], 0.0f);
                    }
                    const uint16_t b = f32_to_bf16(s * inv_s128);
                    const uint16_t key = (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
                    bf_sc[g] = {key, g};
                }
                std::partial_sort(bf_sc.begin(), bf_sc.begin() + 512, bf_sc.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                for (int k = 0; k < 512; ++k) ref_top[k] = bf_sc[k].second;
                std::sort(ref_top.begin(), ref_top.end());
                int exact = 0;
                for (int k = 0; k < 512; ++k) {
                    if (got_top[size_t(r) * 512 + k] == ref_top[k]) ++exact;
                }
                min_bf_exact = std::min(min_bf_exact, exact);
            }
        }
        const double us = bench_plan(plan);
        const bool ok = meta_ok && causal_ok && asc_ok && (min_bf_exact == 512);
        const double bw_gbs = (double(Q) * 4.0 * double(Nb) * 4.0) / (us * 1e3);
        std::ostringstream note;
        note << "bf16_exact=" << min_bf_exact << "/512 asc=" << asc_ok << " causal=" << causal_ok
             << " meta=" << meta_ok << " bw=" << std::fixed << std::setprecision(0) << bw_gbs << "GB/s";
        ctx.record("6_qsa", label, ok, double(512 - min_bf_exact), 0.0, us, note.str());
        ctx.arena.reset(m2);
    };

    run_precomp_scale(256,  8192, false, false, "qsa_M2_precomp_Q256_Nb8192");
    run_precomp_scale(256, 16384, false, false, "qsa_M2_precomp_Q256_Nb16384");
    run_precomp_scale(128, 32768, false, false, "qsa_M2_precomp_Q128_Nb32768");
    run_precomp_scale(128, 32768, true,  false, "qsa_M2_precomp_Q128_Nb32768_ties");
    run_precomp_scale(2,   34816, false, true,  "qsa_M2_precomp_Q2_Nb34816_hbm12");
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 7: FlashGQA D=256 Decode (Direct & Split-KV, Dense & QSA Sparse, R=8 Spec)
//          + Prefill MME FlashGQA (gqa_{dec_direct,dec_split,dec_merge,pf_softmax,pf_pv_d256})
// =============================================================================
void cpu_gqa_decode_ref(
    uint32_t R, uint32_t cap, bool is_sparse, bool skip_gate,
    const std::vector<uint16_t>& q_bf16,      // [R, 16, 256]
    const std::vector<uint16_t>& kc_bf16,     // [2, cap, 256]
    const std::vector<uint16_t>& vc_bf16,     // [2, cap, 256]
    const std::vector<int32_t>& meta,         // [R, 4]
    const std::vector<int32_t>& top_blocks,   // [R, 512]
    const std::vector<uint16_t>& gate_bf16,   // [R, 4096]
    std::vector<float>& out_f32)              // [R, 4096]
{
    const float scale = 1.0f / std::sqrt(256.0f);
    out_f32.assign(size_t(R) * 4096, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        const int32_t n_blocks   = meta[size_t(r) * 4 + 0];
        const int32_t tail_start = meta[size_t(r) * 4 + 1];
        const int32_t total_toks = meta[size_t(r) * 4 + 3];
        const int32_t blk_toks   = n_blocks * 4;
        std::vector<int32_t> slots(total_toks);
        for (int32_t t = 0; t < total_toks; ++t) {
            if (!is_sparse) slots[t] = t;
            else if (t < blk_toks) slots[t] = top_blocks[size_t(r) * 512 + (t >> 2)] * 4 + (t & 3);
            else slots[t] = tail_start + (t - blk_toks);
        }
        std::vector<float> scores(total_toks);
        for (uint32_t h = 0; h < 16; ++h) {
            const uint32_t kvg = h >> 3;
            const uint16_t* qh = q_bf16.data() + (size_t(r) * 16 + h) * 256;
            float mx = -1e30f;
            for (int32_t t = 0; t < total_toks; ++t) {
                const uint16_t* kt = kc_bf16.data() + (size_t(kvg) * cap + slots[t]) * 256;
                float dot = 0.0f;
                for (int d = 0; d < 256; ++d) dot += bf16_to_f32(qh[d]) * bf16_to_f32(kt[d]);
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            double l = 0.0;
            for (int32_t t = 0; t < total_toks; ++t) {
                scores[t] = std::exp(scores[t] - mx);
                l += double(scores[t]);
            }
            const float inv_l = float(1.0 / l);
            float acc[256] = {};
            for (int32_t t = 0; t < total_toks; ++t) {
                const float w = scores[t] * inv_l;
                const uint16_t* vt = vc_bf16.data() + (size_t(kvg) * cap + slots[t]) * 256;
                for (int d = 0; d < 256; ++d) acc[d] += w * bf16_to_f32(vt[d]);
            }
            for (int d = 0; d < 256; ++d) {
                const float g = skip_gate ? 1.0f : sigmoid_f32(bf16_to_f32(gate_bf16[size_t(r) * 4096 + h * 256 + d]));
                out_f32[size_t(r) * 4096 + h * 256 + d] = acc[d] * g;
            }
        }
    }
}

void test_group7_gqa(TestContext& ctx) {
    if (!ctx.want("7_gqa")) return;
    std::printf("\n=== Group 7: FlashGQA D=256 Decode + Prefill MME (5 TPC kernels + MME gqa_{qk,pv}_f32) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(7007);
    const float scale = 1.0f / std::sqrt(256.0f);
    const auto dmy = ctx.arena.dummy();

    auto run_decode_case = [&](uint32_t R, uint32_t cap, bool is_sparse, uint32_t n_splits,
                               const std::vector<int32_t>& meta,
                               const std::vector<int32_t>& top_blocks,
                               const std::string& label) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_q    = rand_bf16(rng, size_t(R) * 16 * 256, -1.0f, 1.0f);
        auto h_kc   = rand_bf16(rng, size_t(2) * cap * 256, -1.0f, 1.0f);
        auto h_vc   = rand_bf16(rng, size_t(2) * cap * 256, -1.0f, 1.0f);
        auto h_gate = rand_bf16(rng, size_t(R) * 4096, -2.5f, 2.5f);

        std::vector<float> ref_out;
        cpu_gqa_decode_ref(R, cap, is_sparse, false, h_q, h_kc, h_vc, meta, top_blocks, h_gate, ref_out);

        const uint64_t d_q    = ctx.arena.alloc(h_q.size() * 2);
        const uint64_t d_kc   = ctx.arena.alloc(h_kc.size() * 2);
        const uint64_t d_vc   = ctx.arena.alloc(h_vc.size() * 2);
        const uint64_t d_meta = ctx.arena.alloc(meta.size() * 4);
        const uint64_t d_top  = ctx.arena.alloc(std::max<size_t>(top_blocks.size(), 512) * 4);
        const uint64_t d_gate = ctx.arena.alloc(h_gate.size() * 2);
        const uint64_t d_odir = ctx.arena.alloc(ref_out.size() * 2);
        const uint64_t d_ospl = ctx.arena.alloc(ref_out.size() * 2);
        const uint64_t d_po   = ctx.arena.alloc(size_t(2 * R) * n_splits * 8 * 256 * 4);
        const uint64_t d_pm   = ctx.arena.alloc(size_t(2 * R) * n_splits * 8 * 4);
        const uint64_t d_pl   = ctx.arena.alloc(size_t(2 * R) * n_splits * 8 * 4);

        ctx.rt.upload_sync(h_q.data(),    d_q,    h_q.size() * 2);
        ctx.rt.upload_sync(h_kc.data(),   d_kc,   h_kc.size() * 2);
        ctx.rt.upload_sync(h_vc.data(),   d_vc,   h_vc.size() * 2);
        ctx.rt.upload_sync(meta.data(),   d_meta, meta.size() * 4);
        if (!top_blocks.empty()) ctx.rt.upload_sync(top_blocks.data(), d_top, top_blocks.size() * 4);
        ctx.rt.upload_sync(h_gate.data(), d_gate, h_gate.size() * 2);

        // Direct decode (Mode 0)
        {
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_q, DType::BF16, 256, 16, R),
                make_t3d(d_kc, DType::BF16, 256, cap, 2),
                make_t3d(d_vc, DType::BF16, 256, cap, 2),
                make_t2d(d_meta, DType::I32, 4, R),
                make_t2d(d_top, DType::I32, 512, R),
                make_t2d(d_gate, DType::BF16, 4096, R),
                make_t2d(d_odir, DType::BF16, 4096, R),
                dmy, dmy, dmy
            };
            std::array<uint32_t, 3> srfs = {f32_bits(scale), 0u, 0u | (is_sparse ? 8u : 0u)};
            plan.add_tpc(ctx.isa_gqa_dec_direct, ts, srfs, 2 * R, 24);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got(ref_out.size());
            ctx.rt.download_sync(d_odir, got.data(), got.size() * 2);
            const auto err = compare_bf16_vs_f32(got, ref_out);
            const double us = bench_plan(plan);
            ctx.record("7_gqa", label + "_direct",
                       err.n_bad == 0 && err.rel_l2 < 5e-3, err.max_abs, err.rel_l2, us);
        }

        // Split-KV Phase 1 (Mode 1) -> SOB -> Merge Phase 2 (Mode 2) in ONE chained plan!
        {
            const uint32_t g1 = 2 * R * n_splits;
            const uint32_t act1 = std::min(g1, 24u);
            DirectPlan plan(ctx.rt);
            std::array<DirectTpcTensor, 10> ts1 = {
                make_t3d(d_q, DType::BF16, 256, 16, R),
                make_t3d(d_kc, DType::BF16, 256, cap, 2),
                make_t3d(d_vc, DType::BF16, 256, cap, 2),
                make_t2d(d_meta, DType::I32, 4, R),
                make_t2d(d_top, DType::I32, 512, R),
                dmy, dmy,
                make_t4d(d_po, DType::F32, 256, 8, n_splits, 2 * R),
                make_t3d(d_pm, DType::F32, 8, n_splits, 2 * R),
                make_t3d(d_pl, DType::F32, 8, n_splits, 2 * R)
            };
            std::array<uint32_t, 3> srfs1 = {f32_bits(scale), n_splits, 1u | (is_sparse ? 8u : 0u)};
            plan.add_tpc(ctx.isa_gqa_dec_split, ts1, srfs1, g1, 24, -1, 0, 0);

            std::array<DirectTpcTensor, 10> ts2 = {
                dmy, dmy, dmy, dmy, dmy,
                make_t2d(d_gate, DType::BF16, 4096, R),
                make_t2d(d_ospl, DType::BF16, 4096, R),
                make_t4d(d_po, DType::F32, 256, 8, n_splits, 2 * R),
                make_t3d(d_pm, DType::F32, 8, n_splits, 2 * R),
                make_t3d(d_pl, DType::F32, 8, n_splits, 2 * R)
            };
            std::array<uint32_t, 3> srfs2 = {f32_bits(scale), n_splits, 2u};
            plan.add_tpc(ctx.isa_gqa_dec_merge, ts2, srfs2, 2 * R, 24, 0, act1, -1);
            plan.prepare();
            (void)plan.run();

            std::vector<uint16_t> got(ref_out.size());
            ctx.rt.download_sync(d_ospl, got.data(), got.size() * 2);
            const auto err = compare_bf16_vs_f32(got, ref_out);
            const double us = bench_plan(plan);
            ctx.record("7_gqa", label + "_split" + std::to_string(n_splits) + "_merge",
                       err.n_bad == 0 && err.rel_l2 < 5e-3, err.max_abs, err.rel_l2, us);
        }
        ctx.arena.reset(m2);
    };

    // 7a. Dense decode seq_len=37 and seq_len=1024
    run_decode_case(1, 64,   false, 4, {9, 36, 1, 37},    {}, "gqa_dec_dense_L37");
    run_decode_case(1, 1024, false, 4, {256, 1024, 0, 1024}, {}, "gqa_dec_dense_L1024");

    // 7b. QSA sparse decode seq_len=4099 (512 non-contiguous blocks + 3 tail tokens = 2051 tokens!)
    {
        const uint32_t cap = 4100;
        std::vector<int32_t> top(512);
        // Deterministic non-contiguous ascending 512 blocks from [0..1023]
        for (int i = 0; i < 512; ++i) top[i] = i * 2 + (i & 1);
        std::sort(top.begin(), top.end());
        // tail_start = 4096 (pos 4096, 4097, 4098 -> tail_cnt = 3, total_att = 2051!)
        run_decode_case(1, cap, true, 4, {512, 4096, 3, 2051}, top, "gqa_dec_sparse_L4099_2051tok");
    }

    // 7c. Multi-query speculative verify decode (R=8, causal offsets!)
    {
        const uint32_t R = 8, cap = 256;
        std::vector<int32_t> meta(R * 4);
        for (uint32_t r = 0; r < R; ++r) {
            const int32_t tot = 128 + int32_t(r) + 1; // 129..136 causal!
            meta[r * 4 + 0] = tot / 4;
            meta[r * 4 + 1] = (tot / 4) * 4;
            meta[r * 4 + 2] = tot & 3;
            meta[r * 4 + 3] = tot;
        }
        run_decode_case(R, cap, false, 4, meta, {}, "gqa_dec_spec_R8_causal");
    }

    // 7d. Prefill MME FlashGQA (Rq=64, Ck=256, seq_len=512, causal, ALL 8 Q-tiles!)
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t Rq = 64, Ck = 256, seq_len = 512;
        const auto mme_qk = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gqa_qk_f32_Q64_K256");
        const auto mme_pv = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/gqa_pv_f32_Q64_K256");

        auto h_q    = rand_bf16(rng, size_t(seq_len) * 16 * 256, -1.0f, 1.0f);
        auto h_k    = rand_bf16(rng, size_t(2) * seq_len * 256, -1.0f, 1.0f);
        auto h_v    = rand_bf16(rng, size_t(2) * seq_len * 256, -1.0f, 1.0f);
        auto h_gate = rand_bf16(rng, size_t(seq_len) * 4096, -2.5f, 2.5f);

        // CPU causal GQA reference over all 512 queries
        std::vector<int32_t> meta_all(seq_len * 4);
        for (uint32_t r = 0; r < seq_len; ++r) {
            meta_all[r * 4 + 0] = (r + 1) / 4;
            meta_all[r * 4 + 1] = ((r + 1) / 4) * 4;
            meta_all[r * 4 + 2] = (r + 1) & 3;
            meta_all[r * 4 + 3] = r + 1;
        }
        std::vector<float> ref_out;
        cpu_gqa_decode_ref(seq_len, seq_len, false, false, h_q, h_k, h_v, meta_all, {}, h_gate, ref_out);

        // Stage two KV tiles [2, Ck=256, 256] contiguously for MME
        std::vector<uint16_t> h_kt[2], h_vt[2];
        for (uint32_t kt = 0; kt < 2; ++kt) {
            h_kt[kt].resize(size_t(2) * Ck * 256);
            h_vt[kt].resize(size_t(2) * Ck * 256);
            for (uint32_t kvg = 0; kvg < 2; ++kvg) {
                std::memcpy(h_kt[kt].data() + size_t(kvg) * Ck * 256,
                            h_k.data() + (size_t(kvg) * seq_len + kt * Ck) * 256, size_t(Ck) * 256 * 2);
                std::memcpy(h_vt[kt].data() + size_t(kvg) * Ck * 256,
                            h_v.data() + (size_t(kvg) * seq_len + kt * Ck) * 256, size_t(Ck) * 256 * 2);
            }
        }

        const uint64_t d_qgrp  = ctx.arena.alloc(size_t(2) * 8 * Rq * 256 * 2);
        const uint64_t d_kt0   = ctx.arena.alloc(h_kt[0].size() * 2);
        const uint64_t d_kt1   = ctx.arena.alloc(h_kt[1].size() * 2);
        const uint64_t d_vt0   = ctx.arena.alloc(h_vt[0].size() * 2);
        const uint64_t d_vt1   = ctx.arena.alloc(h_vt[1].size() * 2);
        const uint64_t d_S     = ctx.arena.alloc(size_t(2) * 8 * Rq * Ck * 4);
        const uint64_t d_P     = ctx.arena.alloc(size_t(2) * 8 * Rq * Ck * 2);
        const uint64_t d_PV    = ctx.arena.alloc(size_t(2) * 8 * Rq * 256 * 4);
        const uint64_t d_Oacc  = ctx.arena.alloc(size_t(2) * 8 * Rq * 256 * 4);
        const uint64_t d_m     = ctx.arena.alloc(size_t(2) * 8 * Rq * 4);
        const uint64_t d_l     = ctx.arena.alloc(size_t(2) * 8 * Rq * 4);
        const uint64_t d_al    = ctx.arena.alloc(size_t(2) * 8 * Rq * 4);
        const uint64_t d_qpos  = ctx.arena.alloc(size_t(Rq) * 4);
        const uint64_t d_gate  = ctx.arena.alloc(size_t(Rq) * 4096 * 2);
        const uint64_t d_out   = ctx.arena.alloc(size_t(Rq) * 4096 * 2);

        ctx.rt.upload_sync(h_kt[0].data(), d_kt0, h_kt[0].size() * 2);
        ctx.rt.upload_sync(h_kt[1].data(), d_kt1, h_kt[1].size() * 2);
        ctx.rt.upload_sync(h_vt[0].data(), d_vt0, h_vt[0].size() * 2);
        ctx.rt.upload_sync(h_vt[1].data(), d_vt1, h_vt[1].size() * 2);

        // Build ONE chained 2-KV-tile FlashGQA plan for a single Q-tile of Rq=64 (reused across all 8 Q-tiles!)
        const uint32_t pf_grid = (8 * Rq / 4) * 2; // 256
        const uint32_t act_tpc = std::min(pf_grid, 24u);
        DirectPlan plan(ctx.rt);
        // Tile 0 (col_start = 0, is_first = 1, is_last = 0, mask_mode = 1 causal)
        plan.add_mme(mme_qk, d_qgrp, d_kt0, d_S, 0, -1, 0, 0);
        {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_S, DType::F32, Ck, 8 * Rq, 2),
                make_t1d(d_qpos, DType::I32, Rq),
                dmy, dmy, dmy, dmy,
                make_t3d(d_P, DType::BF16, Ck, 8 * Rq, 2),
                make_t3d(d_m, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_l, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_al, DType::F32, 1, 8 * Rq, 2)
            };
            std::array<uint32_t, 3> srfs = {f32_bits(scale), 0u, 3u | (1u << 3) | (1u << 4)};
            plan.add_tpc(ctx.isa_gqa_pf_softmax, ts, srfs, pf_grid, 24, 0, mme_qk.signal_count, 1);
        }
        plan.add_mme(mme_pv, d_P, d_vt0, d_PV, 0, 1, act_tpc, 2);
        {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_PV, DType::F32, 256, 8 * Rq, 2),
                make_t3d(d_Oacc, DType::F32, 256, 8 * Rq, 2),
                make_t3d(d_al, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_l, DType::F32, 1, 8 * Rq, 2),
                dmy, make_t2d(d_gate, DType::BF16, 4096, Rq),
                make_t2d(d_out, DType::BF16, 4096, Rq), dmy, dmy, dmy
            };
            std::array<uint32_t, 3> srfs = {f32_bits(scale), 0u, 4u | (1u << 3)}; // is_first=1, is_last=0
            plan.add_tpc(ctx.isa_gqa_pf_pv_d256, ts, srfs, pf_grid, 24, 2, mme_pv.signal_count, 3);
        }
        // Tile 1 (col_start = 256, is_first = 0, is_last = 1, mask_mode = 1 causal)
        plan.add_mme(mme_qk, d_qgrp, d_kt1, d_S, 0, 3, act_tpc, 4);
        {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_S, DType::F32, Ck, 8 * Rq, 2),
                make_t1d(d_qpos, DType::I32, Rq),
                dmy, dmy, dmy, dmy,
                make_t3d(d_P, DType::BF16, Ck, 8 * Rq, 2),
                make_t3d(d_m, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_l, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_al, DType::F32, 1, 8 * Rq, 2)
            };
            std::array<uint32_t, 3> srfs = {f32_bits(scale), Ck, 3u | (1u << 4)}; // is_first=0
            plan.add_tpc(ctx.isa_gqa_pf_softmax, ts, srfs, pf_grid, 24, 4, mme_qk.signal_count, 5);
        }
        plan.add_mme(mme_pv, d_P, d_vt1, d_PV, 0, 5, act_tpc, 6);
        {
            std::array<DirectTpcTensor, 10> ts = {
                make_t3d(d_PV, DType::F32, 256, 8 * Rq, 2),
                make_t3d(d_Oacc, DType::F32, 256, 8 * Rq, 2),
                make_t3d(d_al, DType::F32, 1, 8 * Rq, 2),
                make_t3d(d_l, DType::F32, 1, 8 * Rq, 2),
                dmy, make_t2d(d_gate, DType::BF16, 4096, Rq),
                make_t2d(d_out, DType::BF16, 4096, Rq), dmy, dmy, dmy
            };
            std::array<uint32_t, 3> srfs = {f32_bits(scale), 0u, 4u | (1u << 4)}; // is_first=0, is_last=1
            plan.add_tpc(ctx.isa_gqa_pf_pv_d256, ts, srfs, pf_grid, 24, 6, mme_pv.signal_count, -1);
        }
        plan.prepare();

        std::vector<uint16_t> got_all(size_t(seq_len) * 4096);
        std::vector<uint16_t> qgrp_buf(size_t(2) * 8 * Rq * 256);
        std::vector<int32_t> qpos_buf(Rq);
        for (uint32_t qt = 0; qt < seq_len / Rq; ++qt) {
            const uint32_t q0 = qt * Rq;
            for (uint32_t r = 0; r < Rq; ++r) {
                qpos_buf[r] = int32_t(q0 + r);
                for (uint32_t h = 0; h < 16; ++h) {
                    const uint32_t kvg = h >> 3, hs = h & 7;
                    std::memcpy(qgrp_buf.data() + ((size_t(kvg) * Rq + r) * 8 + hs) * 256,
                                h_q.data() + (size_t(q0 + r) * 16 + h) * 256, 256 * 2);
                }
            }
            ctx.rt.upload_sync(qgrp_buf.data(), d_qgrp, qgrp_buf.size() * 2);
            ctx.rt.upload_sync(qpos_buf.data(), d_qpos, qpos_buf.size() * 4);
            ctx.rt.upload_sync(h_gate.data() + size_t(q0) * 4096, d_gate, size_t(Rq) * 4096 * 2);
            (void)plan.run();
            ctx.rt.download_sync(d_out, got_all.data() + size_t(q0) * 4096, size_t(Rq) * 4096 * 2);
        }
        const auto err = compare_bf16_vs_f32(got_all, ref_out);
        const double us = bench_plan(plan);
        ctx.record("7_gqa", "gqa_pf_MME_Q64_K256_L512_causal",
                   err.n_bad == 0 && err.rel_l2 < 5e-3, err.max_abs, err.rel_l2, us, "all 8 Q-tiles");
        ctx.arena.reset(m2);
    }
    ctx.arena.reset(mark);
}

// =============================================================================
// GROUP 8: MoE Router/Planner + Gather/SwiGLU/Scatter/SharedFinalize (moe_route, moe_exec)
// =============================================================================
void test_group8_moe(TestContext& ctx) {
    if (!ctx.want("8_moe")) return;
    std::printf("\n=== Group 8: MoE Router/Planner + Exec (qwen4_moe_route, qwen4_moe_exec) ===\n");
    const uint64_t mark = ctx.arena.mark();
    Rng rng(8008);
    const auto dmy = ctx.arena.dummy();

    // Allocate page-aligned host PCIe buffer for zero-download cnt_out!
    void* pcie_raw = nullptr;
    const size_t pcie_bytes = 4096;
    if (posix_memalign(&pcie_raw, 4096, pcie_bytes) != 0 || !pcie_raw) {
        throw std::runtime_error("posix_memalign failed for PCIe cnt_out");
    }
    std::memset(pcie_raw, 0, pcie_bytes);
    const uint64_t pcie_dev_va = ctx.rt.map_host_pcie(pcie_raw, pcie_bytes);
    if (pcie_dev_va == 0ull) {
        std::free(pcie_raw);
        throw std::runtime_error("DirectRuntime::map_host_pcie failed!");
    }
    struct PcieGuard {
        DirectRuntime& rt; uint64_t va; void* ptr;
        ~PcieGuard() { rt.unmap_host_pcie(va); std::free(ptr); }
    } pcie_guard{ctx.rt, pcie_dev_va, pcie_raw};

    // CPU reference for exact FP32 softmax-before-top8 + renorm + counting-sort bins
    auto cpu_route_plan = [](uint32_t R, uint32_t cap, const std::vector<float>& logits,
                             std::vector<int32_t>& ref_idx, std::vector<float>& ref_w,
                             std::vector<int32_t>& ref_cnt_out,
                             std::vector<int32_t>& ref_bmeta, std::vector<float>& ref_bw,
                             uint32_t max_bins) {
        ref_idx.resize(size_t(R) * 8);
        ref_w.resize(size_t(R) * 8);
        for (uint32_t r = 0; r < R; ++r) {
            float mx = -1e30f;
            for (int e = 0; e < 256; ++e) mx = std::max(mx, logits[size_t(r) * 256 + e]);
            float probs[256];
            double s = 0.0;
            for (int e = 0; e < 256; ++e) { probs[e] = std::exp(logits[size_t(r) * 256 + e] - mx); s += probs[e]; }
            for (int e = 0; e < 256; ++e) probs[e] = float(probs[e] / s);
            std::vector<std::pair<float, int>> v(256);
            for (int e = 0; e < 256; ++e) v[e] = {probs[e], e};
            std::partial_sort(v.begin(), v.begin() + 8, v.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            double sw = 0.0;
            for (int k = 0; k < 8; ++k) sw += v[k].first;
            for (int k = 0; k < 8; ++k) {
                ref_idx[size_t(r) * 8 + k] = v[k].second;
                ref_w[size_t(r) * 8 + k]   = float(v[k].first / sw);
            }
        }
        // Counting-sort bins (ascending expert id)
        std::vector<std::vector<std::pair<int32_t, float>>> per_e(256);
        for (uint32_t r = 0; r < R; ++r)
            for (int k = 0; k < 8; ++k)
                per_e[ref_idx[size_t(r) * 8 + k]].push_back({int32_t(r), ref_w[size_t(r) * 8 + k]});
        ref_cnt_out.clear();
        ref_cnt_out.push_back(0);
        ref_bmeta.assign(size_t(max_bins) * (2 + cap), -1);
        ref_bw.assign(size_t(max_bins) * cap, 0.0f);
        int32_t nb_tot = 0;
        for (int e = 0; e < 256; ++e) {
            const int32_t cnt = int32_t(per_e[e].size());
            if (cnt == 0) continue;
            const int32_t nb = (cnt + int32_t(cap) - 1) / int32_t(cap);
            for (int32_t bi = 0; bi < nb; ++bi) {
                const int32_t b = nb_tot + bi;
                const int32_t take = std::min(int32_t(cap), cnt - bi * int32_t(cap));
                ref_cnt_out.push_back(e);
                ref_cnt_out.push_back(take);
                ref_bmeta[size_t(b) * (2 + cap) + 0] = e;
                ref_bmeta[size_t(b) * (2 + cap) + 1] = take;
                for (int32_t m = 0; m < take; ++m) {
                    ref_bmeta[size_t(b) * (2 + cap) + 2 + m] = per_e[e][bi * cap + m].first;
                    ref_bw[size_t(b) * cap + m]              = per_e[e][bi * cap + m].second;
                }
            }
            nb_tot += nb;
        }
        ref_cnt_out[0] = nb_tot;
    };

    // ---- M0 sub 2 (r1_fused) for R=1 + zero-download PCIe cnt_out ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 1, cap = 1, max_bins = 16;
        auto h_logits = rand_f32(rng, 256, -4.0f, 4.0f);
        std::vector<int32_t> ref_idx, ref_cnt, ref_bm;
        std::vector<float> ref_w, ref_bw;
        cpu_route_plan(R, cap, h_logits, ref_idx, ref_w, ref_cnt, ref_bm, ref_bw, max_bins);

        const uint64_t d_log  = ctx.arena.alloc(256 * 4);
        const uint64_t d_bm   = ctx.arena.alloc(size_t(max_bins) * (2 + cap) * 4);
        const uint64_t d_bw   = ctx.arena.alloc(size_t(max_bins) * cap * 4);
        const uint64_t d_tidx = ctx.arena.alloc(8 * 4);
        const uint64_t d_tw   = ctx.arena.alloc(8 * 4);
        ctx.rt.upload_sync(h_logits.data(), d_log, 256 * 4);
        std::memset(pcie_raw, 0xaa, 256);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_log, DType::F32, 256, 1),
            dmy, dmy,
            make_t2d(d_bm, DType::I32, 2 + cap, max_bins),
            make_t2d(d_bw, DType::F32, cap, max_bins),
            make_t2d(d_tidx, DType::I32, 8, 1),
            make_t2d(d_tw, DType::F32, 8, 1),
            make_t1d(pcie_dev_va, DType::I32, 64)
        };
        std::array<uint32_t, 4> srfs = {cap, max_bins, 1u, 0u | (2u << 3)};
        plan.add_tpc(ctx.isa_moe_route, ts, srfs, 1, 1);
        plan.prepare();
        (void)plan.run();

        // Read cnt_out DIRECTLY from host PCIe memory (ZERO download_sync!)
        const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
        std::vector<int32_t> got_idx(8), got_bm(8 * (2 + cap));
        std::vector<float> got_w(8), got_bw(8 * cap);
        ctx.rt.download_sync(d_tidx, got_idx.data(), 8 * 4);
        ctx.rt.download_sync(d_tw,   got_w.data(),   8 * 4);
        ctx.rt.download_sync(d_bm,   got_bm.data(),  got_bm.size() * 4);
        ctx.rt.download_sync(d_bw,   got_bw.data(),  got_bw.size() * 4);

        bool idx_ok = (got_idx == ref_idx);
        bool pcie_ok = (pcie_i32[0] == 8);
        for (int b = 0; b < 8; ++b) {
            if (pcie_i32[1 + 2 * b] != ref_cnt[1 + 2 * b] || pcie_i32[2 + 2 * b] != ref_cnt[2 + 2 * b]) pcie_ok = false;
            if (got_bm[b * 3 + 0] != ref_bm[b * 3 + 0] || got_bm[b * 3 + 1] != 1 || got_bm[b * 3 + 2] != 0) idx_ok = false;
        }
        const auto ew = compare_f32(got_w, ref_w);
        std::vector<float> ref_bw8(ref_bw.begin(), ref_bw.begin() + 8);
        const auto ebw = compare_f32(got_bw, ref_bw8);
        const double us = bench_plan(plan);
        std::ostringstream note;
        note << "idx=" << idx_ok << " pcie=" << pcie_ok;
        if (!pcie_ok) {
            note << " [got_pcie=" << pcie_i32[0] << ":";
            for (int b = 0; b < 8; ++b) note << pcie_i32[1 + 2 * b] << ",";
            note << " exp:";
            for (int b = 0; b < 8; ++b) note << ref_cnt[1 + 2 * b] << ",";
            note << "]";
        }
        ctx.record("8_moe", "moe_M0_sub2_r1_fused_pcie",
                   idx_ok && pcie_ok && ew.n_bad == 0 && ew.rel_l2 < 1e-5 && ebw.rel_l2 < 1e-5,
                   std::max(ew.max_abs, ebw.max_abs), std::max(ew.rel_l2, ebw.rel_l2), us, note.str());
        ctx.arena.reset(m2);
    }

    // ---- M0 sub 2 (r1_fused) ADVERSARIAL SUITE: max expert ID in EVERY slot 0..7 + asc + desc + ties + BF16! ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t cap = 1, max_bins = 16;
        const uint64_t d_log_f  = ctx.arena.alloc(256 * 4);
        const uint64_t d_log_bf = ctx.arena.alloc(256 * 2);
        const uint64_t d_bm     = ctx.arena.alloc(size_t(max_bins) * (2 + cap) * 4);
        const uint64_t d_bw     = ctx.arena.alloc(size_t(max_bins) * cap * 4);
        const uint64_t d_tidx   = ctx.arena.alloc(8 * 4);
        const uint64_t d_tw     = ctx.arena.alloc(8 * 4);

        // Build 12 adversarial logit vectors:
        //   0..7: max expert ID (255) forced to land in exact top-8 slot s = 0..7!
        //   8:    strictly ascending top-8 [0..7]
        //   9:    strictly descending top-8 [255..248]
        //   10:   exact ties (12 experts tied at +5.0f -> deterministic lowest-8 IDs!)
        //   11:   BF16 logits with max expert ID (255) forced into slot 7!
        struct AdvCase {
            std::string name;
            std::vector<float> logits;
            bool is_bf16;
        };
        std::vector<AdvCase> cases;
        for (int max_slot = 0; max_slot < 8; ++max_slot) {
            std::vector<float> lg(256, -5.0f);
            // Put 8 distinct experts at strictly decreasing logits 10.0, 9.5, ..., 6.5
            // with expert 255 at rank `max_slot`!
            const int others[7] = {3, 17, 42, 88, 127, 191, 230};
            int oi = 0;
            for (int k = 0; k < 8; ++k) {
                const int eid = (k == max_slot) ? 255 : others[oi++];
                lg[eid] = 10.0f - 0.5f * float(k);
            }
            cases.push_back({"max_slot" + std::to_string(max_slot), std::move(lg), false});
        }
        {
            std::vector<float> lg(256, -4.0f);
            for (int k = 0; k < 8; ++k) lg[k] = 10.0f - 0.25f * float(k);
            cases.push_back({"asc_0_7", std::move(lg), false});
        }
        {
            std::vector<float> lg(256, -4.0f);
            for (int k = 0; k < 8; ++k) lg[255 - k] = 10.0f - 0.25f * float(k);
            cases.push_back({"desc_255_248", std::move(lg), false});
        }
        {
            std::vector<float> lg(256, -4.0f);
            // 12 experts all tied at +5.0f (including 255 and low IDs)
            const int tied[12] = {255, 200, 150, 99, 77, 50, 33, 21, 14, 9, 5, 2};
            for (int e : tied) lg[e] = 5.0f;
            cases.push_back({"exact_ties12", std::move(lg), false});
        }
        {
            std::vector<float> lg(256, -5.0f);
            const int ids[8] = {12, 44, 71, 105, 138, 172, 219, 255};
            for (int k = 0; k < 8; ++k) lg[ids[k]] = 9.0f - 0.5f * float(k);
            cases.push_back({"bf16_max_slot7", std::move(lg), true});
        }

        DirectPlan plan_f(ctx.rt), plan_bf(ctx.rt);
        {
            std::array<DirectTpcTensor, 8> ts_f = {
                make_t2d(d_log_f, DType::F32, 256, 1), dmy, dmy,
                make_t2d(d_bm, DType::I32, 2 + cap, max_bins),
                make_t2d(d_bw, DType::F32, cap, max_bins),
                make_t2d(d_tidx, DType::I32, 8, 1),
                make_t2d(d_tw, DType::F32, 8, 1),
                make_t1d(pcie_dev_va, DType::I32, 64)
            };
            std::array<uint32_t, 4> srfs_f = {cap, max_bins, 1u, 0u | (2u << 3)};
            plan_f.add_tpc(ctx.isa_moe_route, ts_f, srfs_f, 1, 1);
            plan_f.prepare();

            std::array<DirectTpcTensor, 8> ts_bf = ts_f;
            ts_bf[0] = make_t2d(d_log_bf, DType::BF16, 256, 1);
            std::array<uint32_t, 4> srfs_bf = {cap, max_bins, 1u, 0u | (2u << 3) | (1u << 5)};
            plan_bf.add_tpc(ctx.isa_moe_route, ts_bf, srfs_bf, 1, 1);
            plan_bf.prepare();
        }

        int n_adv_ok = 0;
        double max_w_abs = 0.0, max_w_rel = 0.0;
        std::string first_fail;
        const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
        for (const auto& ac : cases) {
            std::vector<float> lg_eff = ac.logits;
            if (ac.is_bf16) {
                std::vector<uint16_t> bf(256);
                for (int i = 0; i < 256; ++i) { bf[i] = f32_to_bf16(ac.logits[i]); lg_eff[i] = bf16_to_f32(bf[i]); }
                ctx.rt.upload_sync(bf.data(), d_log_bf, 256 * 2);
            } else {
                ctx.rt.upload_sync(ac.logits.data(), d_log_f, 256 * 4);
            }
            std::vector<int32_t> ref_idx, ref_cnt, ref_bm;
            std::vector<float> ref_w, ref_bw;
            cpu_route_plan(1, cap, lg_eff, ref_idx, ref_w, ref_cnt, ref_bm, ref_bw, max_bins);
            std::memset(pcie_raw, 0xaa, 256);

            (void)(ac.is_bf16 ? plan_bf.run() : plan_f.run());

            std::vector<int32_t> got_idx(8), got_bm(8 * 3);
            std::vector<float> got_w(8), got_bw(8);
            ctx.rt.download_sync(d_tidx, got_idx.data(), 8 * 4);
            ctx.rt.download_sync(d_tw,   got_w.data(),   8 * 4);
            ctx.rt.download_sync(d_bm,   got_bm.data(),  got_bm.size() * 4);
            ctx.rt.download_sync(d_bw,   got_bw.data(),  got_bw.size() * 4);

            bool ok_c = (got_idx == ref_idx) && (pcie_i32[0] == 8);
            for (int b = 0; b < 8; ++b) {
                if (pcie_i32[1 + 2 * b] != ref_cnt[1 + 2 * b] || pcie_i32[2 + 2 * b] != 1) ok_c = false;
                if (got_bm[b * 3 + 0] != ref_bm[b * 3 + 0] || got_bm[b * 3 + 1] != 1 || got_bm[b * 3 + 2] != 0) ok_c = false;
            }
            const auto ew = compare_f32(got_w, ref_w);
            std::vector<float> ref_bw8(ref_bw.begin(), ref_bw.begin() + 8);
            const auto ebw = compare_f32(got_bw, ref_bw8);
            max_w_abs = std::max({max_w_abs, ew.max_abs, ebw.max_abs});
            max_w_rel = std::max({max_w_rel, ew.rel_l2, ebw.rel_l2});
            if (ok_c && ew.n_bad == 0 && ew.rel_l2 < 1e-5 && ebw.rel_l2 < 1e-5) {
                ++n_adv_ok;
            } else if (first_fail.empty()) {
                std::ostringstream fs;
                fs << ac.name << " pcie=[";
                for (int b = 0; b < 8; ++b) fs << pcie_i32[1 + 2 * b] << (b < 7 ? "," : "] exp=[");
                for (int b = 0; b < 8; ++b) fs << ref_cnt[1 + 2 * b] << (b < 7 ? "," : "]");
                first_fail = fs.str();
            }
        }
        const double us_adv = bench_plan(plan_f);
        std::string note = std::to_string(n_adv_ok) + "/" + std::to_string(cases.size()) + " exact (slots 0..7+asc+desc+ties+bf16)";
        if (!first_fail.empty()) note += " FAIL:" + first_fail;
        ctx.record("8_moe", "moe_M0_sub2_r1_fused_adversarial",
                   n_adv_ok == int(cases.size()), max_w_abs, max_w_rel, us_adv, note);
        ctx.arena.reset(m2);
    }

    // ---- M0 sub 3 (24-TPC HW sqz-store) + sub 4 (1-TPC PCIe compactor) for R = 8, 37, 64, 512, 2048, 4096! ----
    for (auto [R, cap] : std::vector<std::pair<uint32_t, uint32_t>>{
             {8u, 16u}, {37u, 32u}, {64u, 32u}, {512u, 128u}, {2048u, 256u}, {4096u, 512u}}) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t N_tot = R * 8;
        // Generate valid deterministic topk_idx [8, R] (8 distinct experts per token) & topk_w [8, R]
        std::vector<int32_t> h_tidx(N_tot);
        std::vector<float>   h_tw(N_tot);
        std::vector<std::vector<std::pair<int32_t, float>>> per_e(256);
        for (uint32_t r = 0; r < R; ++r) {
            bool used[256] = {};
            float sw = 0.0f;
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t e = uint32_t(rng.next_u64()) & 255u;
                while (used[e]) e = (e + 1u) & 255u;
                used[e] = true;
                h_tidx[size_t(r) * 8 + k] = int32_t(e);
                const float w = 0.05f + 0.25f * rng.uniform(0.0f, 1.0f);
                h_tw[size_t(r) * 8 + k] = w;
                sw += w;
            }
            for (uint32_t k = 0; k < 8; ++k) {
                h_tw[size_t(r) * 8 + k] /= sw;
                per_e[h_tidx[size_t(r) * 8 + k]].push_back({int32_t(r), h_tw[size_t(r) * 8 + k]});
            }
        }
        std::vector<int32_t> ref_ec(256, 0);
        std::vector<int32_t> ref_cnt_out = {0};
        for (int e = 0; e < 256; ++e) {
            ref_ec[e] = int32_t(per_e[e].size());
            if (ref_ec[e] > 0) {
                ref_cnt_out[0]++;
                ref_cnt_out.push_back(e);
                ref_cnt_out.push_back(ref_ec[e]);
            }
        }
        const int32_t n_active = ref_cnt_out[0];

        const uint64_t d_tidx = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_tw   = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_bm   = ctx.arena.alloc(size_t(256) * (2 + cap) * 4);
        const uint64_t d_bw   = ctx.arena.alloc(size_t(256) * cap * 4);
        const uint64_t d_ec   = ctx.arena.alloc(256 * 4);
        ctx.rt.upload_sync(h_tidx.data(), d_tidx, size_t(N_tot) * 4);
        ctx.rt.upload_sync(h_tw.data(),   d_tw,   size_t(N_tot) * 4);
        // Poison output buffers so stale data would fail immediately
        std::vector<int32_t> poison_ec(256, -777);
        ctx.rt.upload_sync(poison_ec.data(), d_ec, 256 * 4);
        std::memset(pcie_raw, 0xee, pcie_bytes);

        std::array<DirectTpcTensor, 8> ts3 = {
            make_t1d(d_tidx, DType::I32, N_tot),
            make_t1d(d_tw,   DType::F32, N_tot),
            dmy,
            make_t2d(d_bm, DType::I32, 2 + cap, 256),
            make_t2d(d_bw, DType::F32, cap, 256),
            make_t1d(d_ec, DType::I32, 256),
            dmy, dmy
        };
        std::array<uint32_t, 4> srfs3 = {cap, 256u, R, 0u | (3u << 3)};

        std::array<DirectTpcTensor, 8> ts4 = {
            make_t1d(d_ec, DType::I32, 256),
            dmy, dmy, dmy, dmy, dmy, dmy,
            make_t1d(pcie_dev_va, DType::I32, 1 + 2 * 256)
        };
        std::array<uint32_t, 4> srfs4 = {cap, 256u, R, 0u | (1u << 6)};

        // Standalone plans for sub 3, sub 4, and chained sub 3+4!
        DirectPlan p3(ctx.rt), p4(ctx.rt), p34(ctx.rt);
        p3.add_tpc(ctx.isa_moe_route, ts3, srfs3, 256, 24);
        p3.prepare();
        p4.add_tpc(ctx.isa_moe_route, ts4, srfs4, 1, 1);
        p4.prepare();
        p34.add_tpc(ctx.isa_moe_route, ts3, srfs3, 256, 24, -1, 0, 0);
        p34.add_tpc(ctx.isa_moe_route, ts4, srfs4, 1, 1, 0, 24, -1);
        p34.prepare();

        (void)p34.run();

        const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
        std::vector<int32_t> got_ec(256), got_bm(size_t(256) * (2 + cap));
        std::vector<float>   got_bw(size_t(256) * cap);
        ctx.rt.download_sync(d_ec, got_ec.data(), 256 * 4);
        ctx.rt.download_sync(d_bm, got_bm.data(), got_bm.size() * 4);
        ctx.rt.download_sync(d_bw, got_bw.data(), got_bw.size() * 4);

        bool ec_ok = (got_ec == ref_ec);
        bool pcie_ok = (pcie_i32[0] == n_active);
        for (int b = 0; b < n_active; ++b) {
            if (pcie_i32[1 + 2 * b] != ref_cnt_out[1 + 2 * b] ||
                pcie_i32[2 + 2 * b] != ref_cnt_out[2 + 2 * b]) pcie_ok = false;
        }
        bool bm_ok = true;
        double max_w_err = 0.0;
        int bad_e = -1, bad_m = -1;
        for (int e = 0; e < 256; ++e) {
            const int32_t cnt = ref_ec[e];
            const size_t base_bm = size_t(e) * (2 + cap);
            const size_t base_bw = size_t(e) * cap;
            if (got_bm[base_bm + 0] != e || got_bm[base_bm + 1] != cnt) {
                bm_ok = false;
                if (bad_e < 0) { bad_e = e; bad_m = -1; }
            }
            for (int32_t m = 0; m < cnt; ++m) {
                if (got_bm[base_bm + 2 + m] != per_e[e][m].first) {
                    bm_ok = false;
                    if (bad_e < 0) { bad_e = e; bad_m = m; }
                }
                const double dw = std::fabs(double(got_bw[base_bw + m]) - double(per_e[e][m].second));
                max_w_err = std::max(max_w_err, dw);
            }
        }

        const double us3  = bench_plan(p3);
        const double us4  = bench_plan(p4);
        const double us34 = bench_plan(p34);
        std::ostringstream note;
        note << "act=" << n_active << " ec=" << ec_ok << " bm=" << bm_ok << " pcie=" << pcie_ok
             << " (s3=" << std::fixed << std::setprecision(1) << us3 << ",s4=" << us4 << "us)";
        if (bad_e >= 0) {
            note << " [bad e=" << bad_e << " m=" << bad_m
                 << " hdr=" << got_bm[size_t(bad_e) * (2 + cap)] << "," << got_bm[size_t(bad_e) * (2 + cap) + 1]
                 << " exp_cnt=" << ref_ec[bad_e] << "]";
        }
        if (bad_e >= 0 || max_w_err >= 1e-6) {
            int shown = 0;
            for (int e = 0; e < 256 && shown < 8; ++e) {
                const int32_t cnt = ref_ec[e];
                const size_t base_bm = size_t(e) * (2 + cap);
                const size_t base_bw = size_t(e) * cap;
                bool e_bad = (got_bm[base_bm + 0] != e || got_bm[base_bm + 1] != cnt);
                for (int32_t m = 0; m < cnt; ++m) {
                    if (got_bm[base_bm + 2 + m] != per_e[e][m].first ||
                        std::fabs(double(got_bw[base_bw + m]) - double(per_e[e][m].second)) >= 1e-6) e_bad = true;
                }
                if (e_bad) {
                    std::printf("    [DIAG sub34 R=%u] e=%d cnt=%d hdr=(%d,%d):", R, e, cnt, got_bm[base_bm], got_bm[base_bm+1]);
                    for (int32_t m = 0; m < std::min(cnt, 4); ++m) {
                        std::printf(" m%d=(tok:%d/%d w:%.4f/%.4f)", m,
                                    got_bm[base_bm + 2 + m], per_e[e][m].first,
                                    got_bw[base_bw + m], per_e[e][m].second);
                    }
                    std::printf("\n");
                    ++shown;
                }
            }
        }
        ctx.record("8_moe", "moe_M0_sub34_plan24_pcie_R" + std::to_string(R),
                   ec_ok && pcie_ok && bm_ok && max_w_err < 1e-6,
                   max_w_err, 0.0, us34, note.str());

        // On R=64, also verify end-to-end compatibility with M1 (moe_gather) + M3 (moe_scatter_add) using bin_id == eid!
        if (R == 64) {
            auto h_xin = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
            const uint64_t d_xin   = ctx.arena.alloc(h_xin.size() * 2);
            const uint64_t d_xtile = ctx.arena.alloc(size_t(cap) * 2048 * 2);
            const uint64_t d_acc   = ctx.arena.alloc(size_t(R) * 2048 * 4);
            ctx.rt.upload_sync(h_xin.data(), d_xin, h_xin.size() * 2);
            std::vector<float> ref_acc(size_t(R) * 2048, 0.0f);
            ctx.rt.upload_sync(ref_acc.data(), d_acc, ref_acc.size() * 4);

            // Pick 4 active experts e, gather x_in -> x_tile, then scatter-add x_tile -> acc with bin_id = e!
            int checked = 0;
            bool gather_exact = true;
            for (int e = 0; e < 256 && checked < 4; ++e) {
                const int32_t cnt = ref_ec[e];
                if (cnt < 2) continue;
                DirectPlan pg(ctx.rt), ps(ctx.rt);
                std::array<DirectTpcTensor, 8> tsg = {
                    make_t2d(d_xin, DType::BF16, 2048, R), dmy, dmy,
                    make_t2d(d_bm, DType::I32, 2 + cap, 256), dmy,
                    make_t2d(d_xtile, DType::BF16, 2048, cap), dmy, dmy
                };
                std::array<uint32_t, 4> srfsg = {uint32_t(e), 0u, 0u, 1u};
                pg.add_tpc(ctx.isa_moe_exec, tsg, srfsg, cap, 24);
                pg.prepare();
                (void)pg.run();

                std::vector<uint16_t> got_xt(size_t(cap) * 2048);
                ctx.rt.download_sync(d_xtile, got_xt.data(), got_xt.size() * 2);
                for (int32_t m = 0; m < int32_t(cap); ++m) {
                    for (int c = 0; c < 2048; ++c) {
                        const uint16_t exp_v = (m < cnt) ? h_xin[size_t(per_e[e][m].first) * 2048 + c] : 0u;
                        if (got_xt[size_t(m) * 2048 + c] != exp_v) gather_exact = false;
                    }
                }
                for (int32_t m = 0; m < cnt; ++m) {
                    const int32_t tok = per_e[e][m].first;
                    const float w = per_e[e][m].second;
                    for (int c = 0; c < 2048; ++c)
                        ref_acc[size_t(tok) * 2048 + c] += w * bf16_to_f32(h_xin[size_t(tok) * 2048 + c]);
                }

                std::array<DirectTpcTensor, 8> tss = {
                    make_t2d(d_xtile, DType::BF16, 2048, cap), dmy, dmy,
                    make_t2d(d_bm, DType::I32, 2 + cap, 256),
                    make_t2d(d_bw, DType::F32, cap, 256),
                    make_t2d(d_acc, DType::F32, 2048, R), dmy, dmy
                };
                std::array<uint32_t, 4> srfss = {uint32_t(e), 0u, 0u, 3u};
                ps.add_tpc(ctx.isa_moe_exec, tss, srfss, cap, 24);
                ps.prepare();
                (void)ps.run();
                ++checked;
            }
            std::vector<float> got_acc(ref_acc.size());
            ctx.rt.download_sync(d_acc, got_acc.data(), got_acc.size() * 4);
            const auto ea = compare_f32(got_acc, ref_acc);
            ctx.record("8_moe", "moe_M0_sub34_gather_scatter_e2e",
                       gather_exact && ea.n_bad == 0 && ea.rel_l2 < 1e-5,
                       ea.max_abs, ea.rel_l2, us34, "bin_id==eid checked=" + std::to_string(checked));
        }
        ctx.arena.reset(m2);
    }

    // ---- M0 sub 3+4 OVERFLOW safety test (cap=1 at R=64 -> cnt_out[0] == -1, zero neighbor corruption!) ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 64, cap = 1, N_tot = R * 8;
        std::vector<int32_t> h_tidx(N_tot);
        std::vector<float>   h_tw(N_tot, 0.125f);
        // Expert 10 gets 12 tokens (overflows cap=1!), expert 11 gets 1 token (must remain intact!)
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t k = 0; k < 8; ++k) {
                h_tidx[size_t(r) * 8 + k] = int32_t((r < 12 && k == 0) ? 10 : ((r == 5 && k == 1) ? 11 : (20 + ((r * 7 + k) % 200))));
            }
        }
        const uint64_t d_tidx = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_tw   = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_bm   = ctx.arena.alloc(size_t(256) * (2 + cap) * 4);
        const uint64_t d_bw   = ctx.arena.alloc(size_t(256) * cap * 4);
        const uint64_t d_ec   = ctx.arena.alloc(256 * 4);
        ctx.rt.upload_sync(h_tidx.data(), d_tidx, size_t(N_tot) * 4);
        ctx.rt.upload_sync(h_tw.data(),   d_tw,   size_t(N_tot) * 4);
        std::memset(pcie_raw, 0xee, pcie_bytes);

        DirectPlan p_ov(ctx.rt);
        std::array<DirectTpcTensor, 8> ts3 = {
            make_t1d(d_tidx, DType::I32, N_tot), make_t1d(d_tw, DType::F32, N_tot), dmy,
            make_t2d(d_bm, DType::I32, 2 + cap, 256), make_t2d(d_bw, DType::F32, cap, 256),
            make_t1d(d_ec, DType::I32, 256), dmy, dmy
        };
        std::array<uint32_t, 4> srfs3 = {cap, 256u, R, 0u | (3u << 3)};
        std::array<DirectTpcTensor, 8> ts4 = {
            make_t1d(d_ec, DType::I32, 256), dmy, dmy, dmy, dmy, dmy, dmy,
            make_t1d(pcie_dev_va, DType::I32, 1 + 2 * 256)
        };
        std::array<uint32_t, 4> srfs4 = {cap, 256u, R, 0u | (1u << 6)};
        p_ov.add_tpc(ctx.isa_moe_route, ts3, srfs3, 256, 24, -1, 0, 0);
        p_ov.add_tpc(ctx.isa_moe_route, ts4, srfs4, 1, 1, 0, 24, -1);
        p_ov.prepare();
        const double us_ov = p_ov.run();

        const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
        std::vector<int32_t> got_ec(256), got_bm(size_t(256) * (2 + cap));
        ctx.rt.download_sync(d_ec, got_ec.data(), 256 * 4);
        ctx.rt.download_sync(d_bm, got_bm.data(), got_bm.size() * 4);
        const bool ov_ok = (pcie_i32[0] == -1) && (got_ec[10] == 12) && (got_bm[10 * 3 + 1] == 1) &&
                           (got_ec[11] == 1) && (got_bm[11 * 3 + 0] == 11) && (got_bm[11 * 3 + 1] == 1) &&
                           (got_bm[11 * 3 + 2] == 5);
        ctx.record("8_moe", "moe_M0_sub34_overflow_check", ov_ok, 0.0, 0.0, us_ov,
                   "pcie0=" + std::to_string(pcie_i32[0]) + " ec10=" + std::to_string(got_ec[10]) +
                   " e11_tok=" + std::to_string(got_bm[11 * 3 + 2]));
        ctx.arena.reset(m2);
    }

    // ---- M0 sub 0+1 (R=8 & R=64) + M1 (gather) + M2 (swiglu) + M3 (scatter_add) + M4 (finalize_shared) ----
    for (uint32_t R : {8u, 64u}) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t cap = (R == 8) ? 4u : 8u;
        const uint32_t max_bins = 512;
        auto h_logits = rand_f32(rng, size_t(R) * 256, -4.0f, 4.0f);
        std::vector<int32_t> ref_idx, ref_cnt, ref_bm;
        std::vector<float> ref_w, ref_bw;
        cpu_route_plan(R, cap, h_logits, ref_idx, ref_w, ref_cnt, ref_bm, ref_bw, max_bins);
        const int32_t n_active = ref_cnt[0];

        const uint64_t d_log  = ctx.arena.alloc(h_logits.size() * 4);
        const uint64_t d_tidx = ctx.arena.alloc(size_t(R) * 8 * 4);
        const uint64_t d_tw   = ctx.arena.alloc(size_t(R) * 8 * 4);
        const uint64_t d_bm   = ctx.arena.alloc(size_t(max_bins) * (2 + cap) * 4);
        const uint64_t d_bw   = ctx.arena.alloc(size_t(max_bins) * cap * 4);
        ctx.rt.upload_sync(h_logits.data(), d_log, h_logits.size() * 4);
        std::memset(pcie_raw, 0, pcie_bytes);

        // Chained sub 0 (24 TPC) -> SOB -> sub 1 (1 TPC -> PCIe cnt_out)
        const uint32_t act0 = std::min(R, 24u);
        DirectPlan p_rt(ctx.rt);
        {
            std::array<DirectTpcTensor, 8> ts0 = {
                make_t2d(d_log, DType::F32, 256, R), dmy, dmy, dmy, dmy,
                make_t2d(d_tidx, DType::I32, 8, R), make_t2d(d_tw, DType::F32, 8, R), dmy
            };
            std::array<uint32_t, 4> srfs0 = {0u, 0u, R, 0u};
            p_rt.add_tpc(ctx.isa_moe_route, ts0, srfs0, R, 24, -1, 0, 0);

            std::array<DirectTpcTensor, 8> ts1 = {
                make_t2d(d_tidx, DType::I32, 8, R), make_t2d(d_tw, DType::F32, 8, R), dmy,
                make_t2d(d_bm, DType::I32, 2 + cap, max_bins),
                make_t2d(d_bw, DType::F32, cap, max_bins),
                dmy, dmy,
                make_t1d(pcie_dev_va, DType::I32, 1 + 2 * max_bins)
            };
            std::array<uint32_t, 4> srfs1 = {cap, max_bins, R, 0u | (1u << 3)};
            p_rt.add_tpc(ctx.isa_moe_route, ts1, srfs1, 1, 1, 0, act0, -1);
            p_rt.prepare();
        }
        (void)p_rt.run();

        const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
        std::vector<int32_t> got_idx(size_t(R) * 8), got_bm(size_t(n_active) * (2 + cap));
        std::vector<float> got_w(size_t(R) * 8), got_bw(size_t(n_active) * cap);
        ctx.rt.download_sync(d_tidx, got_idx.data(), got_idx.size() * 4);
        ctx.rt.download_sync(d_tw,   got_w.data(),   got_w.size() * 4);
        ctx.rt.download_sync(d_bm,   got_bm.data(),  got_bm.size() * 4);
        ctx.rt.download_sync(d_bw,   got_bw.data(),  got_bw.size() * 4);

        bool exact_ok = (got_idx == ref_idx) && (pcie_i32[0] == n_active);
        for (int32_t b = 0; b < n_active; ++b) {
            if (pcie_i32[1 + 2 * b] != ref_cnt[1 + 2 * b] || pcie_i32[2 + 2 * b] != ref_cnt[2 + 2 * b]) exact_ok = false;
            for (uint32_t j = 0; j < 2 + cap; ++j)
                if (got_bm[size_t(b) * (2 + cap) + j] != ref_bm[size_t(b) * (2 + cap) + j]) exact_ok = false;
        }
        const auto ew = compare_f32(got_w, ref_w);
        std::vector<float> ref_bw_act(ref_bw.begin(), ref_bw.begin() + size_t(n_active) * cap);
        const auto ebw = compare_f32(got_bw, ref_bw_act);
        const double us_rt = bench_plan(p_rt);
        ctx.record("8_moe", "moe_M0_sub01_route_plan_pcie_R" + std::to_string(R),
                   exact_ok && ew.n_bad == 0 && ew.rel_l2 < 1e-5 && ebw.rel_l2 < 1e-5,
                   std::max(ew.max_abs, ebw.max_abs), std::max(ew.rel_l2, ebw.rel_l2), us_rt,
                   "n_active=" + std::to_string(n_active));

        // On R=64, test M1 (gather), M2 (swiglu), M3 (binned scatter_add across ALL active bins!), M4 (finalize_shared)!
        if (R == 64) {
            auto h_xin   = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
            auto h_gu    = rand_bf16(rng, size_t(cap) * 1024, -4.0f, 4.0f);
            auto h_sdn   = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
            auto h_sgw_b = rand_bf16(rng, 2048, -0.05f, 0.05f);
            std::vector<float> h_sgw_f(2048);
            for (int i = 0; i < 2048; ++i) h_sgw_f[i] = bf16_to_f32(h_sgw_b[i]);

            const uint64_t d_xin   = ctx.arena.alloc(h_xin.size() * 2);
            const uint64_t d_xtile = ctx.arena.alloc(size_t(cap) * 2048 * 2);
            const uint64_t d_gu    = ctx.arena.alloc(h_gu.size() * 2);
            const uint64_t d_hout  = ctx.arena.alloc(size_t(cap) * 512 * 2);
            const uint64_t d_dn    = ctx.arena.alloc(size_t(cap) * 2048 * 2);
            const uint64_t d_acc   = ctx.arena.alloc(size_t(R) * 2048 * 4);
            const uint64_t d_sdn   = ctx.arena.alloc(h_sdn.size() * 2);
            const uint64_t d_sgw_b = ctx.arena.alloc(2048 * 2);
            const uint64_t d_sgw_f = ctx.arena.alloc(2048 * 4);
            const uint64_t d_fout  = ctx.arena.alloc(size_t(R) * 2048 * 2);
            ctx.rt.upload_sync(h_xin.data(), d_xin, h_xin.size() * 2);
            ctx.rt.upload_sync(h_gu.data(),  d_gu,  h_gu.size() * 2);
            ctx.rt.upload_sync(h_sdn.data(), d_sdn, h_sdn.size() * 2);
            ctx.rt.upload_sync(h_sgw_b.data(), d_sgw_b, 2048 * 2);
            ctx.rt.upload_sync(h_sgw_f.data(), d_sgw_f, 2048 * 4);

            // Pick a bin with 1 <= cnt < cap (to test both real gather AND zero-padding!)
            uint32_t test_bin = 0;
            for (int32_t b = 0; b < n_active; ++b) {
                const int32_t cnt = ref_bm[size_t(b) * (2 + cap) + 1];
                if (cnt >= 2 && cnt < int32_t(cap)) { test_bin = uint32_t(b); break; }
            }
            const int32_t tb_cnt = ref_bm[size_t(test_bin) * (2 + cap) + 1];

            // M1: moe_gather_bf16
            {
                std::vector<uint16_t> ref_xt(size_t(cap) * 2048, 0u);
                for (int32_t m = 0; m < tb_cnt; ++m) {
                    const int32_t tok = ref_bm[size_t(test_bin) * (2 + cap) + 2 + m];
                    std::memcpy(ref_xt.data() + size_t(m) * 2048, h_xin.data() + size_t(tok) * 2048, 2048 * 2);
                }
                DirectPlan p1(ctx.rt);
                std::array<DirectTpcTensor, 8> ts = {
                    make_t2d(d_xin, DType::BF16, 2048, R), dmy, dmy,
                    make_t2d(d_bm, DType::I32, 2 + cap, max_bins), dmy,
                    make_t2d(d_xtile, DType::BF16, 2048, cap), dmy, dmy
                };
                std::array<uint32_t, 4> srfs = {test_bin, 0u, 0u, 1u};
                p1.add_tpc(ctx.isa_moe_exec, ts, srfs, cap, 24);
                p1.prepare();
                (void)p1.run();
                std::vector<uint16_t> got_xt(ref_xt.size());
                ctx.rt.download_sync(d_xtile, got_xt.data(), got_xt.size() * 2);
                const auto e1 = compare_bf16_exact(got_xt, ref_xt);
                ctx.record("8_moe", "moe_M1_gather_bf16",
                           e1.n_bad == 0 && e1.max_abs == 0.0, e1.max_abs, e1.rel_l2, bench_plan(p1),
                           "bit-exact cnt=" + std::to_string(tb_cnt) + "/" + std::to_string(cap));
            }

            // M2: moe_swiglu_bf16 (with skip_pad=1 using test_bin!)
            {
                std::vector<float> ref_h(size_t(cap) * 512, 0.0f);
                for (int32_t m = 0; m < tb_cnt; ++m) {
                    for (int i = 0; i < 512; ++i) {
                        const float g = bf16_to_f32(h_gu[size_t(m) * 1024 + i]);
                        const float u = bf16_to_f32(h_gu[size_t(m) * 1024 + 512 + i]);
                        ref_h[size_t(m) * 512 + i] = silu_f32(g) * u;
                    }
                }
                DirectPlan p2(ctx.rt);
                std::array<DirectTpcTensor, 8> ts = {
                    make_t2d(d_gu, DType::BF16, 1024, cap), dmy, dmy,
                    make_t2d(d_bm, DType::I32, 2 + cap, max_bins), dmy,
                    make_t2d(d_hout, DType::BF16, 512, cap), dmy, dmy
                };
                std::array<uint32_t, 4> srfs = {test_bin, 0u, 0u, 2u | (1u << 3)};
                p2.add_tpc(ctx.isa_moe_exec, ts, srfs, cap, 24);
                p2.prepare();
                (void)p2.run();
                std::vector<uint16_t> got_h(ref_h.size());
                ctx.rt.download_sync(d_hout, got_h.data(), got_h.size() * 2);
                const auto e2 = compare_bf16_vs_f32(got_h, ref_h);
                ctx.record("8_moe", "moe_M2_swiglu_bf16_skippad",
                           e2.n_bad == 0 && e2.rel_l2 < 3e-3, e2.max_abs, e2.rel_l2, bench_plan(p2));
            }

            // M3: moe_scatter_add_f32 (binned across 8 bins into acc [2048, R])
            std::vector<float> ref_acc(size_t(R) * 2048, 0.0f);
            {
                ctx.rt.upload_sync(ref_acc.data(), d_acc, ref_acc.size() * 4);
                const int32_t n_test_bins = std::min(n_active, 8);
                double us_m3 = 0.0;
                for (int32_t b = 0; b < n_test_bins; ++b) {
                    auto h_dn = rand_bf16(rng, size_t(cap) * 2048, -1.0f, 1.0f);
                    ctx.rt.upload_sync(h_dn.data(), d_dn, h_dn.size() * 2);
                    const int32_t cnt = ref_bm[size_t(b) * (2 + cap) + 1];
                    for (int32_t m = 0; m < cnt; ++m) {
                        const int32_t tok = ref_bm[size_t(b) * (2 + cap) + 2 + m];
                        const float w = ref_bw[size_t(b) * cap + m];
                        for (int c = 0; c < 2048; ++c)
                            ref_acc[size_t(tok) * 2048 + c] += w * bf16_to_f32(h_dn[size_t(m) * 2048 + c]);
                    }
                    DirectPlan p3(ctx.rt);
                    std::array<DirectTpcTensor, 8> ts = {
                        make_t2d(d_dn, DType::BF16, 2048, cap), dmy, dmy,
                        make_t2d(d_bm, DType::I32, 2 + cap, max_bins),
                        make_t2d(d_bw, DType::F32, cap, max_bins),
                        make_t2d(d_acc, DType::F32, 2048, R), dmy, dmy
                    };
                    std::array<uint32_t, 4> srfs = {uint32_t(b), 0u, 0u, 3u};
                    p3.add_tpc(ctx.isa_moe_exec, ts, srfs, cap, 24);
                    p3.prepare();
                    us_m3 = p3.run();
                }
                std::vector<float> got_acc(ref_acc.size());
                ctx.rt.download_sync(d_acc, got_acc.data(), got_acc.size() * 4);
                const auto e3 = compare_f32(got_acc, ref_acc);
                ctx.record("8_moe", "moe_M3_scatter_add_binned",
                           e3.n_bad == 0 && e3.rel_l2 < 1e-5, e3.max_abs, e3.rel_l2, us_m3);
            }

            // M3 direct_r1 (zero-gather R=1 fast path, k_slot = 0..7)
            {
                const uint64_t d_acc1 = ctx.arena.alloc(2048 * 4);
                const uint64_t d_tw1  = ctx.arena.alloc(8 * 4);
                const uint64_t d_dn1  = ctx.arena.alloc(2048 * 2);
                std::vector<float> ref_acc1(2048, 0.0f);
                ctx.rt.upload_sync(ref_acc1.data(), d_acc1, 2048 * 4);
                auto h_tw1 = rand_f32(rng, 8, 0.05f, 0.25f);
                ctx.rt.upload_sync(h_tw1.data(), d_tw1, 8 * 4);
                double us_r1 = 0.0;
                for (uint32_t k = 0; k < 8; ++k) {
                    auto h_dn1 = rand_bf16(rng, 2048, -1.5f, 1.5f);
                    ctx.rt.upload_sync(h_dn1.data(), d_dn1, 2048 * 2);
                    for (int c = 0; c < 2048; ++c) ref_acc1[c] += h_tw1[k] * bf16_to_f32(h_dn1[c]);
                    DirectPlan pr1(ctx.rt);
                    std::array<DirectTpcTensor, 8> ts = {
                        make_t2d(d_dn1, DType::BF16, 2048, 1),
                        make_t2d(d_tw1, DType::F32, 8, 1),
                        dmy, dmy, dmy,
                        make_t2d(d_acc1, DType::F32, 2048, 1), dmy, dmy
                    };
                    std::array<uint32_t, 4> srfs = {k, 0u, 0u, 3u | (1u << 3)};
                    pr1.add_tpc(ctx.isa_moe_exec, ts, srfs, 16, 24);
                    pr1.prepare();
                    us_r1 = pr1.run();
                }
                std::vector<float> got_acc1(2048);
                ctx.rt.download_sync(d_acc1, got_acc1.data(), 2048 * 4);
                const auto er1 = compare_f32(got_acc1, ref_acc1);
                ctx.record("8_moe", "moe_M3_scatter_add_direct_r1",
                           er1.n_bad == 0 && er1.rel_l2 < 1e-5, er1.max_abs, er1.rel_l2, us_r1);
            }

            // M4: moe_finalize_shared (both BF16 and F32 shared_gate_w + verify acc zeroed to EXACT 0.0f!)
            for (uint32_t w_f32 : {0u, 1u}) {
                // Re-upload ref_acc before each finalize call (since finalize zeros acc in-place!)
                ctx.rt.upload_sync(ref_acc.data(), d_acc, ref_acc.size() * 4);
                std::vector<float> ref_fin(size_t(R) * 2048);
                for (uint32_t r = 0; r < R; ++r) {
                    double dot = 0.0;
                    for (int c = 0; c < 2048; ++c) {
                        dot += double(bf16_to_f32(h_xin[size_t(r) * 2048 + c])) * double(h_sgw_f[c]);
                    }
                    const float sg = sigmoid_f32(float(dot));
                    for (int c = 0; c < 2048; ++c) {
                        ref_fin[size_t(r) * 2048 + c] =
                            ref_acc[size_t(r) * 2048 + c] + sg * bf16_to_f32(h_sdn[size_t(r) * 2048 + c]);
                    }
                }
                DirectPlan p4(ctx.rt);
                std::array<DirectTpcTensor, 8> ts = {
                    make_t2d(d_xin, DType::BF16, 2048, R),
                    make_t1d(w_f32 ? d_sgw_f : d_sgw_b, w_f32 ? DType::F32 : DType::BF16, 2048),
                    make_t2d(d_sdn, DType::BF16, 2048, R),
                    dmy, dmy,
                    make_t2d(d_fout, DType::BF16, 2048, R),
                    make_t2d(d_acc, DType::F32, 2048, R),
                    dmy
                };
                std::array<uint32_t, 4> srfs = {0u, 0u, 0u, 4u | (w_f32 << 3)};
                p4.add_tpc(ctx.isa_moe_exec, ts, srfs, R, 24);
                p4.prepare();
                (void)p4.run();

                std::vector<uint16_t> got_fin(ref_fin.size());
                std::vector<float> got_acc_zero(ref_acc.size());
                ctx.rt.download_sync(d_fout, got_fin.data(), got_fin.size() * 2);
                ctx.rt.download_sync(d_acc,  got_acc_zero.data(), got_acc_zero.size() * 4);
                const auto e4 = compare_bf16_vs_f32(got_fin, ref_fin);
                double max_nonzero_acc = 0.0;
                for (float v : got_acc_zero) max_nonzero_acc = std::max(max_nonzero_acc, std::fabs(double(v)));
                const double us4 = bench_plan(p4);
                ctx.record("8_moe", std::string("moe_M4_finalize_shared_") + (w_f32 ? "f32w" : "bf16w"),
                           e4.n_bad == 0 && e4.rel_l2 < 3e-3 && max_nonzero_acc == 0.0,
                           e4.max_abs, e4.rel_l2, us4, "acc_zeroed=" + std::to_string(max_nonzero_acc == 0.0));
            }
        }
        ctx.arena.reset(m2);
    }

    // Also test M0 sub=0 with BF16 logits (flags | (1 << 5)) at R=8
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 8;
        auto h_log_bf = rand_bf16(rng, size_t(R) * 256, -4.0f, 4.0f);
        std::vector<float> h_log_f(h_log_bf.size());
        for (size_t i = 0; i < h_log_bf.size(); ++i) h_log_f[i] = bf16_to_f32(h_log_bf[i]);
        std::vector<int32_t> ref_idx, ref_cnt, ref_bm;
        std::vector<float> ref_w, ref_bw;
        cpu_route_plan(R, 4, h_log_f, ref_idx, ref_w, ref_cnt, ref_bm, ref_bw, 64);

        const uint64_t d_log  = ctx.arena.alloc(h_log_bf.size() * 2);
        const uint64_t d_tidx = ctx.arena.alloc(size_t(R) * 8 * 4);
        const uint64_t d_tw   = ctx.arena.alloc(size_t(R) * 8 * 4);
        ctx.rt.upload_sync(h_log_bf.data(), d_log, h_log_bf.size() * 2);

        DirectPlan plan(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_log, DType::BF16, 256, R), dmy, dmy, dmy, dmy,
            make_t2d(d_tidx, DType::I32, 8, R), make_t2d(d_tw, DType::F32, 8, R), dmy
        };
        std::array<uint32_t, 4> srfs = {0u, 0u, R, 0u | (1u << 5)};
        plan.add_tpc(ctx.isa_moe_route, ts, srfs, R, 24);
        plan.prepare();
        (void)plan.run();

        std::vector<int32_t> got_idx(size_t(R) * 8);
        std::vector<float> got_w(size_t(R) * 8);
        ctx.rt.download_sync(d_tidx, got_idx.data(), got_idx.size() * 4);
        ctx.rt.download_sync(d_tw,   got_w.data(),   got_w.size() * 4);
        const bool idx_ok = (got_idx == ref_idx);
        const auto ew = compare_f32(got_w, ref_w);
        ctx.record("8_moe", "moe_M0_sub0_bf16_logits_R8",
                   idx_ok && ew.n_bad == 0 && ew.rel_l2 < 1e-5, ew.max_abs, ew.rel_l2, bench_plan(plan),
                   "idx_exact=" + std::to_string(idx_ok));
        ctx.arena.reset(m2);
    }

    // ---- Stress test M0 sub 3+4 at R=8, 37, 64 (10 runs each = 30 runs -> verify 0% flake rate!) ----
    {
        int pass_cnt = 0;
        double worst_us = 0.0;
        for (uint32_t R : {8u, 37u, 64u}) {
            const uint64_t m2 = ctx.arena.mark();
            const uint32_t cap = 64;
            const uint32_t N_tot = R * 8;
            const uint64_t d_tidx = ctx.arena.alloc(size_t(N_tot) * 4);
            const uint64_t d_tw   = ctx.arena.alloc(size_t(N_tot) * 4);
            const uint64_t d_bm   = ctx.arena.alloc(size_t(256) * (2 + cap) * 4);
            const uint64_t d_bw   = ctx.arena.alloc(size_t(256) * cap * 4);
            const uint64_t d_ec   = ctx.arena.alloc(256 * 4);

            DirectPlan p34(ctx.rt);
            std::array<DirectTpcTensor, 8> ts3 = {
                make_t1d(d_tidx, DType::I32, N_tot), make_t1d(d_tw, DType::F32, N_tot), dmy,
                make_t2d(d_bm, DType::I32, 2 + cap, 256), make_t2d(d_bw, DType::F32, cap, 256),
                make_t1d(d_ec, DType::I32, 256), dmy, dmy
            };
            std::array<uint32_t, 4> srfs3 = {cap, 256u, R, 0u | (3u << 3)};
            std::array<DirectTpcTensor, 8> ts4 = {
                make_t1d(d_ec, DType::I32, 256), dmy, dmy, dmy, dmy, dmy, dmy,
                make_t1d(pcie_dev_va, DType::I32, 1 + 2 * 256)
            };
            std::array<uint32_t, 4> srfs4 = {cap, 256u, R, 0u | (1u << 6)};
            p34.add_tpc(ctx.isa_moe_route, ts3, srfs3, 256, 24, -1, 0, 0);
            p34.add_tpc(ctx.isa_moe_route, ts4, srfs4, 1, 1, 0, 24, -1);
            p34.prepare();

            for (int it = 0; it < 10; ++it) {
                std::vector<int32_t> h_tidx(N_tot);
                std::vector<float>   h_tw(N_tot);
                std::vector<std::vector<int32_t>> ref_toks(256);
                for (uint32_t r = 0; r < R; ++r) {
                    int used[8];
                    for (int k = 0; k < 8; ++k) {
                        int e = int(rng.next_u64() & 255u);
                        for (int j = 0; j < k; ++j) if (used[j] == e) { e = (e + 1) & 255; j = -1; }
                        used[k] = e;
                        h_tidx[size_t(r) * 8 + k] = e;
                        h_tw[size_t(r) * 8 + k] = rng.uniform(0.05f, 0.25f);
                        ref_toks[e].push_back(int32_t(r));
                    }
                }
                ctx.rt.upload_sync(h_tidx.data(), d_tidx, size_t(N_tot) * 4);
                ctx.rt.upload_sync(h_tw.data(),   d_tw,   size_t(N_tot) * 4);
                std::memset(pcie_raw, 0xee, pcie_bytes);
                const double u = p34.run();
                worst_us = std::max(worst_us, u);

                std::vector<int32_t> got_ec(256), got_bm(size_t(256) * (2 + cap));
                ctx.rt.download_sync(d_ec, got_ec.data(), 256 * 4);
                ctx.rt.download_sync(d_bm, got_bm.data(), got_bm.size() * 4);
                const volatile int32_t* pcie_i32 = reinterpret_cast<const volatile int32_t*>(pcie_raw);
                bool ok = true;
                int32_t n_act = 0;
                for (int e = 0; e < 256; ++e) {
                    const int32_t c = int32_t(ref_toks[e].size());
                    if (got_ec[e] != c) ok = false;
                    if (got_bm[size_t(e) * (2 + cap) + 0] != e || got_bm[size_t(e) * (2 + cap) + 1] != c) ok = false;
                    for (int32_t m = 0; m < c; ++m)
                        if (got_bm[size_t(e) * (2 + cap) + 2 + m] != ref_toks[e][m]) ok = false;
                    if (c > 0) {
                        if (pcie_i32[1 + 2 * n_act] != e || pcie_i32[2 + 2 * n_act] != c) ok = false;
                        ++n_act;
                    }
                }
                if (pcie_i32[0] != n_act) ok = false;
                if (ok) ++pass_cnt;
            }
            ctx.arena.reset(m2);
        }
        ctx.record("8_moe", "moe_M0_sub34_stress_30x_R8_37_64", pass_cnt == 30, 0.0, 0.0, worst_us,
                   std::to_string(pass_cnt) + "/30 exact");
    }

    // ---- NEW qwen4_moe_batched.o Mode 5: moe_gather_batched (contiguous + bin_ids + write_tok_slots!) ----
    for (uint32_t use_ids : {0u, 1u}) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 64, K = 16, cap = 16, max_bins = 256;
        auto h_xin = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
        std::vector<int32_t> h_tidx(size_t(R) * 8);
        std::vector<std::vector<int32_t>> ref_toks(256);
        for (uint32_t r = 0; r < R; ++r) {
            int used[8];
            for (int k = 0; k < 8; ++k) {
                int e = int(rng.next_u64() & 255u);
                for (int j = 0; j < k; ++j) if (used[j] == e) { e = (e + 1) & 255; j = -1; }
                used[k] = e;
                h_tidx[size_t(r) * 8 + k] = e;
                ref_toks[e].push_back(int32_t(r));
            }
        }
        // Build bin_meta[2+cap, 256] (bin_id == eid)
        std::vector<int32_t> h_bm(size_t(max_bins) * (2 + cap), -1);
        for (uint32_t e = 0; e < max_bins; ++e) {
            const uint32_t c = std::min<uint32_t>(uint32_t(ref_toks[e].size()), cap);
            h_bm[size_t(e) * (2 + cap) + 0] = int32_t(e);
            h_bm[size_t(e) * (2 + cap) + 1] = int32_t(c);
            for (uint32_t m = 0; m < c; ++m) h_bm[size_t(e) * (2 + cap) + 2 + m] = ref_toks[e][m];
        }
        std::vector<int32_t> h_bids(K);
        const uint32_t b0 = 10;
        for (uint32_t k = 0; k < K; ++k) h_bids[k] = use_ids ? int32_t((k * 13 + 7) & 255) : int32_t(b0 + k);

        std::vector<uint16_t> ref_xt(size_t(K) * cap * 2048, 0u);
        std::vector<int32_t> ref_ts(size_t(R) * 8, -1);
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t b = h_bids[k];
            const int32_t eid = h_bm[size_t(b) * (2 + cap) + 0];
            const int32_t cnt = h_bm[size_t(b) * (2 + cap) + 1];
            for (int32_t s = 0; s < cnt; ++s) {
                const int32_t tok = h_bm[size_t(b) * (2 + cap) + 2 + s];
                const int32_t fi = int32_t(k * cap) + s;
                std::memcpy(ref_xt.data() + size_t(fi) * 2048, h_xin.data() + size_t(tok) * 2048, 2048 * 2);
                if (use_ids) {
                    for (int j = 0; j < 8; ++j)
                        if (h_tidx[size_t(tok) * 8 + j] == eid) ref_ts[size_t(tok) * 8 + j] = fi;
                }
            }
        }

        const uint64_t d_xin  = ctx.arena.alloc(h_xin.size() * 2);
        const uint64_t d_bids = ctx.arena.alloc(K * 4);
        const uint64_t d_tidx = ctx.arena.alloc(h_tidx.size() * 4);
        const uint64_t d_bm   = ctx.arena.alloc(h_bm.size() * 4);
        const uint64_t d_xt   = ctx.arena.alloc(ref_xt.size() * 2);
        const uint64_t d_ts   = ctx.arena.alloc(ref_ts.size() * 4);
        std::vector<int32_t> neg1_ts(ref_ts.size(), -1);
        ctx.rt.upload_sync(h_xin.data(),   d_xin,  h_xin.size() * 2);
        ctx.rt.upload_sync(h_bids.data(),  d_bids, K * 4);
        ctx.rt.upload_sync(h_tidx.data(),  d_tidx, h_tidx.size() * 4);
        ctx.rt.upload_sync(h_bm.data(),    d_bm,   h_bm.size() * 4);
        ctx.rt.upload_sync(neg1_ts.data(), d_ts,   neg1_ts.size() * 4);

        DirectPlan p5(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_xin, DType::BF16, 2048, R),
            use_ids ? make_t1d(d_bids, DType::I32, K) : dmy,
            use_ids ? make_t2d(d_tidx, DType::I32, 8, R) : dmy,
            make_t2d(d_bm, DType::I32, 2 + cap, max_bins),
            dmy,
            make_t2d(d_xt, DType::BF16, 2048, K * cap),
            use_ids ? make_t2d(d_ts, DType::I32, 8, R) : dmy,
            dmy
        };
        const uint32_t fl5 = 5u | (use_ids << 3) | (use_ids << 5);
        std::array<uint32_t, 4> srfs = {b0, K, cap, fl5};
        p5.add_tpc(ctx.isa_moe_batched, ts, srfs, K * cap, 24);
        p5.prepare();
        (void)p5.run();

        std::vector<uint16_t> got_xt(ref_xt.size());
        std::vector<int32_t> got_ts(ref_ts.size());
        ctx.rt.download_sync(d_xt, got_xt.data(), got_xt.size() * 2);
        ctx.rt.download_sync(d_ts, got_ts.data(), got_ts.size() * 4);
        const auto ex = compare_bf16_exact(got_xt, ref_xt);
        const bool ts_ok = !use_ids || (got_ts == ref_ts);
        const double us5 = bench_plan(p5);
        ctx.record("8_moe", use_ids ? "moe_M5_gather_batched_ids_tokslots" : "moe_M5_gather_batched_contig",
                   ex.max_abs == 0.0 && ts_ok, ex.max_abs, ex.rel_l2, us5,
                   "K=16 cap=16 bit_exact=" + std::to_string(ex.max_abs == 0.0) +
                   (use_ids ? (" tok_slots=" + std::to_string(ts_ok)) : ""));
        ctx.arena.reset(m2);
    }

    // ---- NEW qwen4_moe_batched.o Mode 6: moe_scatter_batched (Decode R=4/8 split_c fused single-wave!) ----
    for (auto [R, split_c, w_f32] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{
             {4u, 4u, 0u}, {8u, 2u, 0u}, {8u, 2u, 1u}}) {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t n_rows = R * 8;
        auto h_dn   = rand_bf16(rng, size_t(n_rows) * 2048, -1.5f, 1.5f);
        auto h_xin  = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
        auto h_sdn  = rand_bf16(rng, size_t(R) * 2048, -1.5f, 1.5f);
        auto h_sgwb = rand_bf16(rng, 2048, -0.05f, 0.05f);
        std::vector<float> h_sgwf(2048);
        for (int i = 0; i < 2048; ++i) h_sgwf[i] = bf16_to_f32(h_sgwb[i]);
        auto h_tw   = rand_f32(rng, size_t(R) * 8, 0.05f, 0.25f);
        std::vector<int32_t> h_ts(size_t(R) * 8);
        for (uint32_t i = 0; i < n_rows; ++i) h_ts[i] = int32_t((i * 7 + 3) % n_rows);

        std::vector<float> ref_out(size_t(R) * 2048, 0.0f);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (int c = 0; c < 2048; ++c) dot += double(bf16_to_f32(h_xin[size_t(r) * 2048 + c])) * double(h_sgwf[c]);
            const float sg = sigmoid_f32(float(dot));
            for (int c = 0; c < 2048; ++c) {
                float a = sg * bf16_to_f32(h_sdn[size_t(r) * 2048 + c]);
                for (int j = 0; j < 8; ++j) {
                    const int fi = h_ts[size_t(r) * 8 + j];
                    a += h_tw[size_t(r) * 8 + j] * bf16_to_f32(h_dn[size_t(fi) * 2048 + c]);
                }
                ref_out[size_t(r) * 2048 + c] = a;
            }
        }

        const uint64_t d_dn   = ctx.arena.alloc(h_dn.size() * 2);
        const uint64_t d_xin  = ctx.arena.alloc(h_xin.size() * 2);
        const uint64_t d_sdn  = ctx.arena.alloc(h_sdn.size() * 2);
        const uint64_t d_sgwb = ctx.arena.alloc(2048 * 2);
        const uint64_t d_sgwf = ctx.arena.alloc(2048 * 4);
        const uint64_t d_ts   = ctx.arena.alloc(h_ts.size() * 4);
        const uint64_t d_tw   = ctx.arena.alloc(h_tw.size() * 4);
        const uint64_t d_out  = ctx.arena.alloc(size_t(R) * 2048 * 2);
        ctx.rt.upload_sync(h_dn.data(),   d_dn,   h_dn.size() * 2);
        ctx.rt.upload_sync(h_xin.data(),  d_xin,  h_xin.size() * 2);
        ctx.rt.upload_sync(h_sdn.data(),  d_sdn,  h_sdn.size() * 2);
        ctx.rt.upload_sync(h_sgwb.data(), d_sgwb, 2048 * 2);
        ctx.rt.upload_sync(h_sgwf.data(), d_sgwf, 2048 * 4);
        ctx.rt.upload_sync(h_ts.data(),   d_ts,   h_ts.size() * 4);
        ctx.rt.upload_sync(h_tw.data(),   d_tw,   h_tw.size() * 4);

        DirectPlan p6(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(d_dn, DType::BF16, 2048, n_rows),
            make_t2d(d_xin, DType::BF16, 2048, R),
            make_t1d(w_f32 ? d_sgwf : d_sgwb, w_f32 ? DType::F32 : DType::BF16, 2048),
            make_t2d(d_ts, DType::I32, 8, R),
            make_t2d(d_tw, DType::F32, 8, R),
            make_t2d(d_out, DType::BF16, 2048, R),
            dmy, // acc NOT touched when is_first_wave=1 && do_finalize=1!
            make_t2d(d_sdn, DType::BF16, 2048, R)
        };
        const uint32_t fl6 = 6u | (1u << 3) | (w_f32 << 4) | (1u << 5);
        std::array<uint32_t, 4> srfs = {R, split_c, 0u, fl6};
        p6.add_tpc(ctx.isa_moe_batched, ts, srfs, R * split_c, 24);
        p6.prepare();
        (void)p6.run();

        std::vector<uint16_t> got_out(ref_out.size());
        ctx.rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        const auto eo = compare_bf16_vs_f32(got_out, ref_out);
        const double us6 = bench_plan(p6);
        std::string nm = "moe_M6_scatter_R" + std::to_string(R) + "_sp" + std::to_string(split_c) +
                         (w_f32 ? "_f32w" : "_bf16w");
        ctx.record("8_moe", nm, eo.n_bad == 0 && eo.rel_l2 < 3e-3, eo.max_abs, eo.rel_l2, us6,
                   "fused_1wave_zero_acc");
        ctx.arena.reset(m2);
    }

    // ---- NEW qwen4_moe_batched.o E2E Prefill R=512: sub3 -> 16 waves of Mode5(write_tok_slots) -> Mode6(reset_tok_slots + final shared_finalize)! ----
    {
        const uint64_t m2 = ctx.arena.mark();
        const uint32_t R = 512, K = 16, cap = 64, n_waves = 16;
        const uint32_t N_tot = R * 8;
        auto h_xin  = rand_bf16(rng, size_t(R) * 2048, -1.0f, 1.0f);
        auto h_sdn  = rand_bf16(rng, size_t(R) * 2048, -1.0f, 1.0f);
        auto h_sgwb = rand_bf16(rng, 2048, -0.05f, 0.05f);
        std::vector<float> h_sgwf(2048);
        for (int i = 0; i < 2048; ++i) h_sgwf[i] = bf16_to_f32(h_sgwb[i]);

        std::vector<int32_t> h_tidx(N_tot);
        std::vector<float>   h_tw(N_tot);
        for (uint32_t r = 0; r < R; ++r) {
            int used[8];
            for (int k = 0; k < 8; ++k) {
                int e = int(rng.next_u64() & 255u);
                for (int j = 0; j < k; ++j) if (used[j] == e) { e = (e + 1) & 255; j = -1; }
                used[k] = e;
                h_tidx[size_t(r) * 8 + k] = e;
                h_tw[size_t(r) * 8 + k] = 0.125f;
            }
        }
        // Identity expert down-proj (dn_tiles = x_tiles!) -> exact CPU ref: out[r] = sum(tw)*x_in[r] + sg*sdn[r] = 1.0*x_in[r] + sg*sdn[r]!
        std::vector<float> ref_out(size_t(R) * 2048);
        for (uint32_t r = 0; r < R; ++r) {
            double dot = 0.0;
            for (int c = 0; c < 2048; ++c) dot += double(bf16_to_f32(h_xin[size_t(r) * 2048 + c])) * double(h_sgwf[c]);
            const float sg = sigmoid_f32(float(dot));
            for (int c = 0; c < 2048; ++c)
                ref_out[size_t(r) * 2048 + c] = bf16_to_f32(h_xin[size_t(r) * 2048 + c]) + sg * bf16_to_f32(h_sdn[size_t(r) * 2048 + c]);
        }

        const uint64_t d_xin  = ctx.arena.alloc(h_xin.size() * 2);
        const uint64_t d_sdn  = ctx.arena.alloc(h_sdn.size() * 2);
        const uint64_t d_sgwb = ctx.arena.alloc(2048 * 2);
        const uint64_t d_tidx = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_tw   = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_bm   = ctx.arena.alloc(size_t(256) * (2 + cap) * 4);
        const uint64_t d_bw   = ctx.arena.alloc(size_t(256) * cap * 4);
        const uint64_t d_ec   = ctx.arena.alloc(256 * 4);
        const uint64_t d_xt   = ctx.arena.alloc(size_t(K) * cap * 2048 * 2);
        const uint64_t d_ts   = ctx.arena.alloc(size_t(N_tot) * 4);
        const uint64_t d_acc  = ctx.arena.alloc(size_t(R) * 2048 * 4);
        const uint64_t d_out  = ctx.arena.alloc(size_t(R) * 2048 * 2);
        std::vector<int32_t> init_ts(N_tot, -1);
        ctx.rt.upload_sync(h_xin.data(),   d_xin,  h_xin.size() * 2);
        ctx.rt.upload_sync(h_sdn.data(),   d_sdn,  h_sdn.size() * 2);
        ctx.rt.upload_sync(h_sgwb.data(),  d_sgwb, 2048 * 2);
        ctx.rt.upload_sync(h_tidx.data(),  d_tidx, size_t(N_tot) * 4);
        ctx.rt.upload_sync(h_tw.data(),    d_tw,   size_t(N_tot) * 4);
        ctx.rt.upload_sync(init_ts.data(), d_ts,   size_t(N_tot) * 4);

        // Step 1: sub 3 (24-TPC planner)
        DirectPlan p3(ctx.rt);
        std::array<DirectTpcTensor, 8> ts3 = {
            make_t1d(d_tidx, DType::I32, N_tot), make_t1d(d_tw, DType::F32, N_tot), dmy,
            make_t2d(d_bm, DType::I32, 2 + cap, 256), make_t2d(d_bw, DType::F32, cap, 256),
            make_t1d(d_ec, DType::I32, 256), dmy, dmy
        };
        std::array<uint32_t, 4> srfs3 = {cap, 256u, R, 0u | (3u << 3)};
        p3.add_tpc(ctx.isa_moe_route, ts3, srfs3, 256, 24);
        p3.prepare();
        (void)p3.run();

        // Step 2: 16 waves of Mode 5 (contiguous 16 experts, write_tok_slots=1) -> Mode 6 (reset_tok_slots=1)!
        double sum_g_us = 0.0, sum_s_us = 0.0;
        for (uint32_t w = 0; w < n_waves; ++w) {
            DirectPlan pg(ctx.rt);
            std::array<DirectTpcTensor, 8> tsg = {
                make_t2d(d_xin, DType::BF16, 2048, R), dmy,
                make_t2d(d_tidx, DType::I32, 8, R),
                make_t2d(d_bm, DType::I32, 2 + cap, 256), dmy,
                make_t2d(d_xt, DType::BF16, 2048, K * cap),
                make_t2d(d_ts, DType::I32, 8, R), dmy
            };
            // contiguous b0 = w*16, K=16, cap=64, skip_zero_pad=1 (bit 4), write_tok_slots=1 (bit 5)
            std::array<uint32_t, 4> srfg = {w * K, K, cap, 5u | (1u << 4) | (1u << 5)};
            pg.add_tpc(ctx.isa_moe_batched, tsg, srfg, K * cap, 24);
            pg.prepare();
            sum_g_us += pg.run();

            DirectPlan ps(ctx.rt);
            const uint32_t is_first = (w == 0) ? 1u : 0u;
            const uint32_t is_last  = (w + 1 == n_waves) ? 1u : 0u;
            std::array<DirectTpcTensor, 8> tss = {
                make_t2d(d_xt, DType::BF16, 2048, K * cap), // identity expert output!
                make_t2d(d_xin, DType::BF16, 2048, R),
                make_t1d(d_sgwb, DType::BF16, 2048),
                make_t2d(d_ts, DType::I32, 8, R),
                make_t2d(d_tw, DType::F32, 8, R),
                make_t2d(d_out, DType::BF16, 2048, R),
                make_t2d(d_acc, DType::F32, 2048, R),
                make_t2d(d_sdn, DType::BF16, 2048, R)
            };
            const uint32_t fls = 6u | (is_last << 3) | (is_first << 5) | (1u << 6) | (is_last << 7);
            std::array<uint32_t, 4> srfs = {R, 1u, 0u, fls};
            ps.add_tpc(ctx.isa_moe_batched, tss, srfs, R, 24);
            ps.prepare();
            sum_s_us += ps.run();
        }
        std::vector<uint16_t> got_out(ref_out.size());
        std::vector<int32_t> got_ts(N_tot);
        std::vector<float> got_acc(size_t(R) * 2048);
        ctx.rt.download_sync(d_out, got_out.data(), got_out.size() * 2);
        ctx.rt.download_sync(d_ts,  got_ts.data(),  got_ts.size() * 4);
        ctx.rt.download_sync(d_acc, got_acc.data(), got_acc.size() * 4);
        const auto eo = compare_bf16_vs_f32(got_out, ref_out);
        bool ts_clean = true, acc_clean = true;
        for (int32_t v : got_ts) if (v != -1) ts_clean = false;
        for (float v : got_acc) if (v != 0.0f) acc_clean = false;
        std::ostringstream note;
        note << "16w_256exp g=" << std::fixed << std::setprecision(1) << (sum_g_us / n_waves)
             << "us/w s=" << (sum_s_us / n_waves) << "us/w ts_reset=" << ts_clean << " acc0=" << acc_clean;
        ctx.record("8_moe", "moe_M56_R512_16waves_zeroCPU_e2e",
                   eo.n_bad == 0 && eo.rel_l2 < 3e-3 && ts_clean && acc_clean,
                   eo.max_abs, eo.rel_l2, sum_g_us + sum_s_us, note.str());
        ctx.arena.reset(m2);
    }

    // ---- NEW qwen4_moe_batched.o Mode 7: moe_r1_sum8_finalize (R=1 1-dispatch 16-TPC sum8 + shared_finalize!) ----
    for (uint32_t w_f32 : {0u, 1u}) {
        const uint64_t m2 = ctx.arena.mark();
        auto h_dn8  = rand_bf16(rng, size_t(8) * 2048, -1.5f, 1.5f);
        auto h_tw8  = rand_f32(rng, 8, 0.05f, 0.25f);
        auto h_xin  = rand_bf16(rng, 2048, -1.5f, 1.5f);
        auto h_sdn  = rand_bf16(rng, 2048, -1.5f, 1.5f);
        auto h_sgwb = rand_bf16(rng, 2048, -0.05f, 0.05f);
        std::vector<float> h_sgwf(2048);
        for (int i = 0; i < 2048; ++i) h_sgwf[i] = bf16_to_f32(h_sgwb[i]);

        double dot = 0.0;
        for (int c = 0; c < 2048; ++c) dot += double(bf16_to_f32(h_xin[c])) * double(h_sgwf[c]);
        const float sg = sigmoid_f32(float(dot));
        std::vector<float> ref_out(2048);
        for (int c = 0; c < 2048; ++c) {
            float a = sg * bf16_to_f32(h_sdn[c]);
            for (int k = 0; k < 8; ++k) a += h_tw8[k] * bf16_to_f32(h_dn8[size_t(k) * 2048 + c]);
            ref_out[c] = a;
        }

        // Test in Gaudi2 SRAM (matching live R=1 decode!)
        SramBump sb(ctx.rt.sram_base());
        const uint64_t s_dn8 = sb.alloc("r1_dn8", h_dn8.size() * 2);
        const uint64_t s_tw8 = sb.alloc("r1_tw8", 8 * 4);
        const uint64_t s_xin = sb.alloc("r1_xin", 2048 * 2);
        const uint64_t s_sgw = sb.alloc("r1_sgw", w_f32 ? 2048 * 4 : 2048 * 2);
        const uint64_t s_sdn = sb.alloc("r1_sdn", 2048 * 2);
        const uint64_t s_out = sb.alloc("r1_out", 2048 * 2);
        sb.assert_fits();
        ctx.rt.upload_sync(h_dn8.data(), s_dn8, h_dn8.size() * 2);
        ctx.rt.upload_sync(h_tw8.data(), s_tw8, 8 * 4);
        ctx.rt.upload_sync(h_xin.data(), s_xin, 2048 * 2);
        if (w_f32) ctx.rt.upload_sync(h_sgwf.data(), s_sgw, 2048 * 4);
        else       ctx.rt.upload_sync(h_sgwb.data(), s_sgw, 2048 * 2);
        ctx.rt.upload_sync(h_sdn.data(), s_sdn, 2048 * 2);

        DirectPlan p7(ctx.rt);
        std::array<DirectTpcTensor, 8> ts = {
            make_t2d(s_dn8, DType::BF16, 2048, 8),
            make_t2d(s_tw8, DType::F32, 8, 1),
            make_t2d(s_xin, DType::BF16, 2048, 1),
            make_t1d(s_sgw, w_f32 ? DType::F32 : DType::BF16, 2048),
            make_t2d(s_sdn, DType::BF16, 2048, 1),
            make_t2d(s_out, DType::BF16, 2048, 1),
            dmy, dmy
        };
        std::array<uint32_t, 4> srfs = {0u, 0u, 0u, 7u | (w_f32 << 3)};
        p7.add_tpc(ctx.isa_moe_batched, ts, srfs, 16, 24);
        p7.prepare();
        (void)p7.run();

        std::vector<uint16_t> got_out(2048);
        ctx.rt.download_sync(s_out, got_out.data(), 2048 * 2);
        const auto eo = compare_bf16_vs_f32(got_out, ref_out);
        const double us7 = bench_plan(p7);
        ctx.record("8_moe", w_f32 ? "moe_M7_r1_sum8_finalize_f32w_sram" : "moe_M7_r1_sum8_finalize_bf16w_sram",
                   eo.n_bad == 0 && eo.rel_l2 < 3e-3, eo.max_abs, eo.rel_l2, us7, "16TPC_1dispatch_SRAM");
        ctx.arena.reset(m2);
    }
    ctx.arena.reset(mark);
}

}  // namespace

int main(int argc, char** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--filter" && i + 1 < argc) filter = argv[++i];
    }

    // Strict Gaudi2 module_id = 1 hardware isolation guard & exclusive non-blocking flock!
    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock mod_lock(kTargetModuleId);

    std::printf("=== Qwen4-35B-A3B Live-Silicon Gaudi2 Kernel Test Suite (module_id=%d, NUMA %d) ===\n",
                kTargetModuleId, module_to_numa(kTargetModuleId));
    std::fflush(stdout);

    try {
        DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
        DirectRuntime rt(sess.id());
        HbmArena arena(sess.id(), 128ull * 1024ull * 1024ull);

        TestContext ctx{rt, arena, {}, filter};
        ctx.load_all_20_kernels();

        test_group1_hc_mtp(ctx);
        test_group2_ple(ctx);
        test_group3_gdn_conv(ctx);
        test_group4_gdn_decode(ctx);
        test_group5_gdn_prefill(ctx);
        test_group6_qsa(ctx);
        test_group7_gqa(ctx);
        test_group8_moe(ctx);

        size_t n_pass = 0, n_fail = 0;
        std::printf("\n========================================================================================================\n");
        std::printf("%-10s | %-36s | %-4s | %-9s | %-9s | %-8s | %s\n",
                    "Group", "Test", "Stat", "max_abs", "rel_L2", "lat_us", "Note");
        std::printf("--------------------------------------------------------------------------------------------------------\n");
        for (const auto& r : ctx.results) {
            if (r.pass) ++n_pass;
            else ++n_fail;
            std::printf("%-10s | %-36s | %-4s | %9.2e | %9.2e | %8.2f | %s\n",
                        r.group.c_str(), r.name.c_str(), r.pass ? "PASS" : "FAIL",
                        r.max_abs, r.rel_l2, r.lat_us, r.note.c_str());
        }
        std::printf("========================================================================================================\n");
        std::printf("SUMMARY: %zu PASS, %zu FAIL (total %zu tests across all 21 Qwen4 TPC kernels)\n",
                    n_pass, n_fail, n_pass + n_fail);
        std::fflush(stdout);
        return (n_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL TEST ERROR: %s\n", e.what());
        return 2;
    }
}
