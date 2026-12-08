// SPDX-License-Identifier: Apache-2.0
// Card 1 (module_id = 1, NUMA 0 ONLY!) Live-Silicon Verification & Cold-HBM Roofline Benchmark:
//   - Mission 1: qwen4_gdn_decode_v2.o (32-Head x2 + Fused Pass B+A + Lazy Rank-a Commit)
//                AND Opt C (64-Half-Head + epilogue) vs Old qwen4_gdn_decode.o
//                (exact FP64 CPU parity for R=1, R=8 fresh, R=8 pending_a={1,4,8} rollback+commit,
//                 commit_only={1,4,8}, AND 30-layer cold-HBM merged-plan benchmark!)
//   - Mission 2: qwen4_hc_fuse_dec.o (Zero-Repack Sub 0 res_inject_norm + Sub 1 24-TPC collapse +
//                Sub 2A/2B overlapped alpha_dot & MME hc_inj_f32) vs Old 6-stage res_inject + append_hc
//                (exact FP64 CPU parity for R=1 & R=8 AND 80-call cold-HBM merged-plan benchmark!)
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
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

constexpr int kTargetModuleId = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
const std::string kKernelDir = qwen4_direct::bf16_path("kernels/build");
const std::string kMmeDescDir = qwen4_direct::bf16_path("direct/mme_descs");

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

struct ErrStats { double max_abs = 0.0; double rel_l2 = 0.0; size_t n_bad = 0; };

ErrStats cmp_f32(const float* got, const double* ref, size_t n) {
    ErrStats e{};
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) { ++e.n_bad; continue; }
        double d = std::abs(double(got[i]) - ref[i]);
        if (d > e.max_abs) e.max_abs = d;
        se += d * d;
        sr += ref[i] * ref[i];
    }
    e.rel_l2 = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
    return e;
}

ErrStats cmp_f32_f32(const float* a, const float* b, size_t n) {
    ErrStats e{};
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++e.n_bad; continue; }
        double d = std::abs(double(a[i]) - double(b[i]));
        if (d > e.max_abs) e.max_abs = d;
        se += d * d;
        sr += double(b[i]) * double(b[i]);
    }
    e.rel_l2 = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
    return e;
}

ErrStats cmp_bf16(const uint16_t* got, const double* ref, size_t n) {
    ErrStats e{};
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float fv = bf16_to_f32(got[i]);
        if (!std::isfinite(fv)) { ++e.n_bad; continue; }
        double d = std::abs(double(fv) - ref[i]);
        if (d > e.max_abs) e.max_abs = d;
        se += d * d;
        sr += ref[i] * ref[i];
    }
    e.rel_l2 = (sr > 0.0) ? std::sqrt(se / sr) : std::sqrt(se);
    return e;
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
DirectTpcTensor t4(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
}

uint32_t tpc_sigs(uint32_t grid, uint32_t max_tpc = 24) { return std::min(grid, max_tpc); }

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

double bench_chain_median_us(DirectRuntime& rt, const std::vector<DirectPlan*>& ptrs,
                             int warmup = 4, int iters = 15) {
    for (int i = 0; i < warmup; ++i) (void)rt.run_chain(ptrs);
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        ts.push_back(rt.run_chain(ptrs));
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// Exact FP64 CPU reference for GDN recurrence (R tokens starting from S_init [32, 128, 128]).
void cpu_gdn_ref(
    uint32_t R, float l2_eps, float norm_eps,
    const std::vector<uint16_t>& qkv_bf16,
    const std::vector<uint16_t>& z_bf16,
    const std::vector<float>& g_in,
    const std::vector<float>& beta_in,
    const std::vector<float>& norm_w,
    const std::vector<float>& s_init,
    std::vector<std::vector<double>>& s_snaps_out, // [R][32*128*128]
    std::vector<double>& out_ref                   // [R*4096]
) {
    constexpr uint32_t H = 32, D = 128;
    const double q_scale = 1.0 / std::sqrt(128.0);
    std::vector<double> S(size_t(H) * D * D);
    for (size_t i = 0; i < S.size(); ++i) S[i] = double(s_init[i]);
    s_snaps_out.assign(R, {});
    out_ref.assign(size_t(R) * 4096u, 0.0);

    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t h_kv = h >> 1;
            double q[D], k[D], v[D];
            double sq_q = 0.0, sq_k = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                q[i] = double(bf16_to_f32(qkv_bf16[size_t(r) * 8192u + h_kv * D + i]));
                k[i] = double(bf16_to_f32(qkv_bf16[size_t(r) * 8192u + 2048u + h_kv * D + i]));
                v[i] = double(bf16_to_f32(qkv_bf16[size_t(r) * 8192u + 4096u + h * D + i]));
                sq_q += q[i] * q[i];
                sq_k += k[i] * k[i];
            }
            const double rq = q_scale / std::sqrt(sq_q + double(l2_eps));
            const double rk = 1.0 / std::sqrt(sq_k + double(l2_eps));
            for (uint32_t i = 0; i < D; ++i) { q[i] *= rq; k[i] *= rk; }

            const double decay = std::exp(double(g_in[size_t(r) * H + h]));
            const double beta  = double(beta_in[size_t(r) * H + h]);
            double* Sh = &S[size_t(h) * D * D];

            double vp[D] = {};
            for (uint32_t ki = 0; ki < D; ++ki) {
                const double kk = k[ki];
                const double* row = Sh + size_t(ki) * D;
                for (uint32_t vi = 0; vi < D; ++vi) vp[vi] += kk * row[vi];
            }
            double delta[D];
            for (uint32_t vi = 0; vi < D; ++vi) delta[vi] = beta * (v[vi] - decay * vp[vi]);

            double o[D] = {};
            for (uint32_t ki = 0; ki < D; ++ki) {
                const double kk = k[ki], qq = q[ki];
                double* row = Sh + size_t(ki) * D;
                for (uint32_t vi = 0; vi < D; ++vi) {
                    const double sn = decay * row[vi] + kk * delta[vi];
                    row[vi] = sn;
                    o[vi] += qq * sn;
                }
            }
            double sum_sq = 0.0;
            for (uint32_t vi = 0; vi < D; ++vi) sum_sq += o[vi] * o[vi];
            const double rrms = 1.0 / std::sqrt(sum_sq / 128.0 + double(norm_eps));
            for (uint32_t vi = 0; vi < D; ++vi) {
                const double z = double(bf16_to_f32(z_bf16[size_t(r) * 4096u + h * D + vi]));
                out_ref[size_t(r) * 4096u + h * D + vi] = (o[vi] * rrms) * double(norm_w[vi]) * sigmoid64(z);
            }
        }
        s_snaps_out[r] = S;
    }
}

// Exact FP64 CPU reference for res_inject + HC (with exact BF16 intermediate roundtrips matching HW!).
void cpu_hc_ref(
    uint32_t R, float eps,
    const std::vector<uint16_t>& x_in,       // [R, 8192]
    const std::vector<uint16_t>& y_in,       // [R, 2048]
    const std::vector<float>& alpha_prev,    // [R, 4]
    const std::vector<float>& w_norm,        // [8192]
    const std::vector<uint16_t>& w_down,     // [8192, 256] row-major (transB=0: X_hat[R,8192] @ w_down[8192,256])
    const std::vector<uint16_t>& w_up,       // [256, 8192] row-major (transB=0: U[R,256] @ w_up[256,8192])
    const std::vector<uint16_t>& w_inj,      // [4, 8192] row-major (transB=1: X_hat[R,8192] @ w_inj[4,8192]^T)
    std::vector<double>& ref_x_new,          // [R, 8192]
    std::vector<double>& ref_x_in,           // [R, 2048]
    std::vector<double>& ref_alpha           // [R, 4]
) {
    ref_x_new.assign(size_t(R) * 8192u, 0.0);
    ref_x_in.assign(size_t(R) * 2048u, 0.0);
    ref_alpha.assign(size_t(R) * 4u, 0.0);
    std::vector<float> x_hat(size_t(R) * 8192u, 0.0f);

    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < 4; ++c) {
            const double a = double(alpha_prev[size_t(r) * 4 + c]);
            double xn[2048];
            double sq = 0.0;
            for (uint32_t d = 0; d < 2048; ++d) {
                const double x = double(bf16_to_f32(x_in[size_t(r) * 8192 + c * 2048 + d]));
                const double y = double(bf16_to_f32(y_in[size_t(r) * 2048 + d]));
                const float x_bf = bf16_to_f32(f32_to_bf16(float(x + a * y)));
                ref_x_new[size_t(r) * 8192 + c * 2048 + d] = double(x_bf);
                xn[d] = double(x_bf);
                sq += xn[d] * xn[d];
            }
            const double rrms = 1.0 / std::sqrt(sq / 2048.0 + double(eps));
            for (uint32_t d = 0; d < 2048; ++d) {
                const float xh = bf16_to_f32(f32_to_bf16(float(xn[d] * rrms * double(w_norm[c * 2048 + d]))));
                x_hat[size_t(r) * 8192 + c * 2048 + d] = xh;
            }
        }
        // hc_down [R,8192] @ w_down [256,8192]^T -> silu(x/4) -> hc_up [R,256] @ w_up [8192,256]^T
        float u[256];
        for (uint32_t j = 0; j < 256; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < 8192; ++k) {
                acc += double(x_hat[size_t(r) * 8192 + k]) * double(bf16_to_f32(w_down[size_t(j) * 8192 + k]));
            }
            const double hd = double(bf16_to_f32(f32_to_bf16(float(acc))));
            const double z = 0.25 * hd;
            u[j] = bf16_to_f32(f32_to_bf16(float(z * sigmoid64(z))));
        }
        float up[8192];
        for (uint32_t k = 0; k < 8192; ++k) {
            double acc = 0.0;
            for (uint32_t j = 0; j < 256; ++j) {
                acc += double(u[j]) * double(bf16_to_f32(w_up[size_t(k) * 256 + j]));
            }
            up[k] = bf16_to_f32(f32_to_bf16(float(acc)));
        }
        for (uint32_t d = 0; d < 2048; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t idx = c * 2048 + d;
                acc += sigmoid64(double(up[idx])) * double(x_hat[size_t(r) * 8192 + idx]);
            }
            ref_x_in[size_t(r) * 2048 + d] = 0.25 * acc;
        }
        for (uint32_t c = 0; c < 4; ++c) {
            double dot = 0.0;
            for (uint32_t k = 0; k < 8192; ++k) {
                dot += double(x_hat[size_t(r) * 8192 + k]) * double(bf16_to_f32(w_inj[size_t(c) * 8192 + k]));
            }
            ref_alpha[size_t(r) * 4 + c] = 2.0 * sigmoid64(0.25 * dot);
        }
    }
}

}  // namespace

int main() {
    assert_allowed_module_id(kTargetModuleId);
    ModuleFileLock mod_lock(kTargetModuleId);

    std::printf("=========================================================================================\n");
    std::printf("Card 1 (module_id=%d, NUMA %d) Decode Roofline Strike v2: GDN Decode v2 + Fast Decode HC\n",
                kTargetModuleId, module_to_numa(kTargetModuleId));
    std::printf("=========================================================================================\n");
    std::fflush(stdout);

    int total_pass = 0, total_fail = 0;
    auto check = [&](const std::string& name, bool ok, const std::string& detail) {
        if (ok) ++total_pass; else ++total_fail;
        std::printf("  [%s] %-42s  %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
        std::fflush(stdout);
    };

    try {
        DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
        DirectRuntime rt(sess.id());
        // 1.4 GiB HBM arena for 30L cold-HBM GDN (600 MiB) + 80-call cold-HBM HC (660 MiB)
        DeviceMem arena_mem(sess.id(), 1400ull * 1024ull * 1024ull);
        Bump arena(arena_mem.addr(), arena_mem.size());

        auto load_k = [&](const char* name) -> uint64_t {
            const std::string p = std::string(kKernelDir) + "/" + name + ".o";
            uint64_t isa = rt.load_tpc_elf(p);
            if (rt.isa_uses_small_vlm(isa) || rt.isa_text_bytes(isa) >= 32768) {
                throw std::runtime_error(std::string("Invalid ELF: ") + name);
            }
            return isa;
        };
        const uint64_t isa_gdn_old     = load_k("qwen4_gdn_decode");
        const uint64_t isa_gdn_v2      = load_k("qwen4_gdn_decode_v2");
        const uint64_t isa_gdn_v2_h64  = load_k("qwen4_gdn_decode_v2_h64");
        const uint64_t isa_gdn_v2_epi  = load_k("qwen4_gdn_decode_v2_h64_epi");
        const uint64_t isa_hc_norm     = load_k("qwen4_hc_norm_elem");
        const uint64_t isa_hc_coll     = load_k("qwen4_hc_collapse");
        const uint64_t isa_hc_fuse     = load_k("qwen4_hc_fuse_dec");

        const auto m_hcd_r1 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_down_bf16_R1");
        const auto m_hcu_r1 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_up_bf16_R1");
        const auto m_hci_r1 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_inj_f32_R1");
        const auto m_hcd_r8 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_down_bf16_R8");
        const auto m_hcu_r8 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_up_bf16_R8");
        const auto m_hci_r8 = MmeTemplate::load_dir(std::string(kMmeDescDir) + "/hc_inj_f32_R8");

        const uint64_t sram_base = rt.sram_base();
        const uint64_t d_dummy   = arena.alloc(4096);
        const DirectTpcTensor dmy = t1(d_dummy, DType::F32, 64);

        std::mt19937 rng(20261205);
        auto rand_f32 = [&](size_t n, float lo, float hi) {
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<float> v(n);
            for (auto& x : v) x = dist(rng);
            return v;
        };
        auto rand_bf16 = [&](size_t n, float lo, float hi) {
            std::uniform_real_distribution<float> dist(lo, hi);
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };

        const float eps = 1e-6f;
        const uint32_t eps_u = f32_bits(eps);

        // =====================================================================
        // MISSION 1A: GDN Decode v2 Parity (R=1, R=8 fresh, R=8 pending_a={1,4,8}, commit_only)
        // =====================================================================
        std::printf("\n--- [Mission 1A] GDN Decode v2 Exact Parity (32-Head & 64-Half-Head vs FP64 CPU & Old Snaps) ---\n");
        {
            const uint64_t m0 = arena.mark();
            constexpr uint32_t kStateElems = 32u * 128u * 128u;
            constexpr uint64_t kStateBytes = uint64_t(kStateElems) * 4ull;
            constexpr uint64_t kLogBytes   = 128ull * 65ull * 8ull * 4ull; // 260 KiB

            auto h_s0     = rand_f32(kStateElems, -0.5f, 0.5f);
            auto h_nw     = rand_f32(128, 0.5f, 1.5f);
            auto h_qkv1   = rand_bf16(8u * 8192u, -1.0f, 1.0f);
            auto h_z1     = rand_bf16(8u * 4096u, -2.5f, 2.5f);
            auto h_g1     = rand_f32(8u * 32u, -0.8f, -0.02f);
            auto h_b1     = rand_f32(8u * 32u, 0.05f, 0.95f);
            auto h_qkv2   = rand_bf16(8u * 8192u, -1.0f, 1.0f);
            auto h_z2     = rand_bf16(8u * 4096u, -2.5f, 2.5f);
            auto h_g2     = rand_f32(8u * 32u, -0.8f, -0.02f);
            auto h_b2     = rand_f32(8u * 32u, 0.05f, 0.95f);

            std::vector<std::vector<double>> ref_snaps1;
            std::vector<double> ref_out1;
            cpu_gdn_ref(8, eps, eps, h_qkv1, h_z1, h_g1, h_b1, h_nw, h_s0, ref_snaps1, ref_out1);

            const uint64_t d_qkv1 = arena.alloc(h_qkv1.size() * 2);
            const uint64_t d_z1   = arena.alloc(h_z1.size() * 2);
            const uint64_t d_g1   = arena.alloc(h_g1.size() * 4);
            const uint64_t d_b1   = arena.alloc(h_b1.size() * 4);
            const uint64_t d_qkv2 = arena.alloc(h_qkv2.size() * 2);
            const uint64_t d_z2   = arena.alloc(h_z2.size() * 2);
            const uint64_t d_g2   = arena.alloc(h_g2.size() * 4);
            const uint64_t d_b2   = arena.alloc(h_b2.size() * 4);
            const uint64_t d_nw   = arena.alloc(h_nw.size() * 4);
            const uint64_t d_s_work = arena.alloc(kStateBytes);
            const uint64_t d_s_old_snaps = arena.alloc(kStateBytes * 8ull);
            const uint64_t d_out  = arena.alloc(8u * 4096u * 2);
            const uint64_t d_oraw = sram_base; // 128 KiB in SRAM for H64 o_raw!
            const uint64_t d_logA = arena.alloc(kLogBytes);
            const uint64_t d_logB = arena.alloc(kLogBytes);

            rt.upload_sync(h_qkv1.data(), d_qkv1, h_qkv1.size() * 2);
            rt.upload_sync(h_z1.data(),   d_z1,   h_z1.size() * 2);
            rt.upload_sync(h_g1.data(),   d_g1,   h_g1.size() * 4);
            rt.upload_sync(h_b1.data(),   d_b1,   h_b1.size() * 4);
            rt.upload_sync(h_qkv2.data(), d_qkv2, h_qkv2.size() * 2);
            rt.upload_sync(h_z2.data(),   d_z2,   h_z2.size() * 2);
            rt.upload_sync(h_g2.data(),   d_g2,   h_g2.size() * 4);
            rt.upload_sync(h_b2.data(),   d_b2,   h_b2.size() * 4);
            rt.upload_sync(h_nw.data(),   d_nw,   h_nw.size() * 4);

            // Run OLD qwen4_gdn_decode.o save_snaps=1 on Step 1 to get exact HW baseline snapshots!
            rt.upload_sync(h_s0.data(), d_s_work, kStateBytes);
            {
                DirectPlan pl(rt);
                std::array<DirectTpcTensor, 8> ts = {
                    t2(d_qkv1, DType::BF16, 8192, 8), t2(d_z1, DType::BF16, 4096, 8),
                    t2(d_g1, DType::F32, 32, 8),      t2(d_b1, DType::F32, 32, 8),
                    t1(d_nw, DType::F32, 128),        t3(d_s_work, DType::F32, 128, 128, 32),
                    t4(d_s_old_snaps, DType::F32, 128, 128, 32, 8), t2(d_out, DType::BF16, 4096, 8)
                };
                std::array<uint32_t, 4> srfs = {eps_u, eps_u, 8u, 2u};
                pl.add_tpc(isa_gdn_old, ts, srfs, 32, 24);
                pl.prepare();
                (void)pl.run();
            }
            std::vector<float> old_snaps(size_t(kStateElems) * 8u);
            rt.download_sync(d_s_old_snaps, old_snaps.data(), kStateBytes * 8ull);

            // Helper to run either 32-Head (use_h64=false) or 64-Half-Head (use_h64=true)
            auto run_v2 = [&](bool use_h64, uint64_t qkv, uint64_t z, uint64_t g, uint64_t b,
                              uint64_t sin, uint64_t sout, uint64_t logi, uint64_t logo,
                              uint32_t R, uint32_t flags) {
                DirectPlan pl(rt);
                const bool commit_only = (flags & 16u) != 0u;
                std::array<DirectTpcTensor, 10> ts = {
                    t2(qkv, DType::BF16, 8192, std::max(R, 1u)), t2(z, DType::BF16, 4096, std::max(R, 1u)),
                    t2(g, DType::F32, 32, std::max(R, 1u)),      t2(b, DType::F32, 32, std::max(R, 1u)),
                    t1(d_nw, DType::F32, 128),                   t3(sin, DType::F32, 128, 128, 32),
                    t3(sout, DType::F32, 128, 128, 32),
                    t2(use_h64 ? d_oraw : d_out, use_h64 ? DType::F32 : DType::BF16, 4096, std::max(R, 1u)),
                    t3(logi, DType::F32, 128, 65, 8),            t3(logo, DType::F32, 128, 65, 8)
                };
                std::array<uint32_t, 4> srfs = {eps_u, eps_u, R, flags};
                if (!use_h64) {
                    pl.add_tpc(isa_gdn_v2, ts, srfs, 32, 24);
                } else {
                    if (commit_only) {
                        pl.add_tpc(isa_gdn_v2_h64, ts, srfs, 64, 24);
                    } else {
                        pl.add_tpc(isa_gdn_v2_h64, ts, srfs, 64, 24, -1, 0, 0);
                        std::array<DirectTpcTensor, 10> te = ts;
                        te[0] = t2(d_oraw, DType::F32, 4096, R);
                        te[7] = t2(d_out, DType::BF16, 4096, R);
                        pl.add_tpc(isa_gdn_v2_epi, te, srfs, 32u * R, 24, 0, 24u, -1);
                    }
                }
                pl.prepare();
                (void)pl.run();
            };

            std::vector<float> got_s(kStateElems);
            std::vector<uint16_t> got_o(8u * 4096u);

            for (bool use_h64 : {false, true}) {
                const std::string tag = use_h64 ? "h64" : "h32";
                // 1a. R=1 in-place (snap_mode=0, s_out == s_in)
                rt.upload_sync(h_s0.data(), d_s_work, kStateBytes);
                run_v2(use_h64, d_qkv1, d_z1, d_g1, d_b1, d_s_work, d_s_work, d_logA, d_logB, 1, 0u);
                rt.download_sync(d_s_work, got_s.data(), kStateBytes);
                rt.download_sync(d_out,    got_o.data(), 4096u * 2);
                auto es = cmp_f32(got_s.data(), ref_snaps1[0].data(), kStateElems);
                auto eo = cmp_bf16(got_o.data(), ref_out1.data(), 4096u);
                char buf[256];
                std::snprintf(buf, sizeof(buf), "S_max=%.2e S_rL2=%.2e out_max=%.2e out_rL2=%.2e",
                              es.max_abs, es.rel_l2, eo.max_abs, eo.rel_l2);
                check("gdn_v2_" + tag + "_R1_inplace",
                      es.n_bad == 0 && eo.n_bad == 0 && es.max_abs < 1e-4 && eo.max_abs < 1e-2 && eo.rel_l2 < 3e-3, buf);

                // 1b. R=8 fresh lazy-commit (pending_a=0, snap_mode=2 -> flags = 2<<1 = 4)
                rt.upload_sync(h_s0.data(), d_s_work, kStateBytes);
                run_v2(use_h64, d_qkv1, d_z1, d_g1, d_b1, d_s_work, d_s_work, d_logA, d_logA, 8, (2u << 1));
                rt.download_sync(d_s_work, got_s.data(), kStateBytes);
                rt.download_sync(d_out,    got_o.data(), 8u * 4096u * 2);
                auto ero = cmp_f32_f32(got_s.data(), h_s0.data(), kStateElems);
                auto eo8 = cmp_bf16(got_o.data(), ref_out1.data(), 8u * 4096u);
                std::snprintf(buf, sizeof(buf), "s_in_ro_diff=%.2e out8_max=%.2e out8_rL2=%.2e",
                              ero.max_abs, eo8.max_abs, eo8.rel_l2);
                check("gdn_v2_" + tag + "_R8_fresh_lazy",
                      ero.max_abs == 0.0 && eo8.n_bad == 0 && eo8.max_abs < 1e-2 && eo8.rel_l2 < 3e-3, buf);

                // 1c. R=8 Rollback + Lazy-Commit Chain for pending_a in {1, 4, 8}!
                for (uint32_t pa : {1u, 4u, 8u}) {
                    // CPU reference for Step 2 starting from accepted state S_{pa-1}
                    std::vector<float> s_acc_f32(kStateElems);
                    for (size_t i = 0; i < kStateElems; ++i) s_acc_f32[i] = float(ref_snaps1[pa - 1][i]);
                    std::vector<std::vector<double>> ref_snaps2;
                    std::vector<double> ref_out2;
                    cpu_gdn_ref(8, eps, eps, h_qkv2, h_z2, h_g2, h_b2, h_nw, s_acc_f32, ref_snaps2, ref_out2);

                    // Step 1 fresh -> logA
                    rt.upload_sync(h_s0.data(), d_s_work, kStateBytes);
                    run_v2(use_h64, d_qkv1, d_z1, d_g1, d_b1, d_s_work, d_s_work, d_logA, d_logA, 8, (2u << 1));
                    // Step 2: replay pending_a=pa from logA -> commit S_pa to s_work + run R=8 new tokens -> logB
                    // (For 32-Head also test in-place log_in == log_out == d_logA!)
                    const uint64_t logo_step2 = use_h64 ? d_logB : d_logA;
                    run_v2(use_h64, d_qkv2, d_z2, d_g2, d_b2, d_s_work, d_s_work, d_logA, logo_step2,
                           8, (2u << 1) | (pa << 8));
                    rt.download_sync(d_s_work, got_s.data(), kStateBytes);
                    rt.download_sync(d_out,    got_o.data(), 8u * 4096u * 2);

                    auto es_cpu = cmp_f32(got_s.data(), ref_snaps1[pa - 1].data(), kStateElems);
                    auto es_old = cmp_f32_f32(got_s.data(), &old_snaps[size_t(pa - 1) * kStateElems], kStateElems);
                    auto eo2    = cmp_bf16(got_o.data(), ref_out2.data(), 8u * 4096u);
                    std::snprintf(buf, sizeof(buf), "S_vs_cpu=%.2e S_vs_old=%.2e out2_max=%.2e out2_rL2=%.2e",
                                  es_cpu.max_abs, es_old.max_abs, eo2.max_abs, eo2.rel_l2);
                    check("gdn_v2_" + tag + "_R8_chain_pa" + std::to_string(pa),
                          es_cpu.n_bad == 0 && eo2.n_bad == 0 && es_cpu.max_abs < 1e-4 &&
                          es_old.max_abs < 1e-5 && eo2.max_abs < 1e-2 && eo2.rel_l2 < 3e-3, buf);

                    // 1d. commit_only = 1 (EOS / prefix-cache flush!)
                    rt.upload_sync(h_s0.data(), d_s_work, kStateBytes);
                    run_v2(use_h64, d_qkv1, d_z1, d_g1, d_b1, d_s_work, d_s_work, d_logA, d_logA, 8, (2u << 1));
                    run_v2(use_h64, d_qkv2, d_z2, d_g2, d_b2, d_s_work, d_s_work, d_logA, d_logB,
                           0, 16u | (pa << 8));
                    rt.download_sync(d_s_work, got_s.data(), kStateBytes);
                    auto ec_cpu = cmp_f32(got_s.data(), ref_snaps1[pa - 1].data(), kStateElems);
                    auto ec_old = cmp_f32_f32(got_s.data(), &old_snaps[size_t(pa - 1) * kStateElems], kStateElems);
                    std::snprintf(buf, sizeof(buf), "commit_vs_cpu=%.2e commit_vs_old=%.2e",
                                  ec_cpu.max_abs, ec_old.max_abs);
                    check("gdn_v2_" + tag + "_commit_only_pa" + std::to_string(pa),
                          ec_cpu.n_bad == 0 && ec_cpu.max_abs < 1e-4 && ec_old.max_abs < 1e-5, buf);
                }
            }
            arena.reset(m0);
        }

        // =====================================================================
        // MISSION 1B: Cold-HBM 30-Layer Merged-Plan GDN Decode Benchmark!
        // =====================================================================
        std::printf("\n--- [Mission 1B] Cold-HBM 30-Layer Merged-Plan GDN Decode Benchmark (SRAM acts, 30 distinct states in HBM!) ---\n");
        {
            const uint64_t m0 = arena.mark();
            constexpr uint32_t kLayers = 30;
            constexpr uint64_t kStateBytes = 32ull * 128ull * 128ull * 4ull; // 2 MiB
            constexpr uint64_t kLogBytes   = 128ull * 65ull * 8ull * 4ull;   // 260 KiB

            // Allocate 30 distinct 2 MiB HBM states (60 MiB) + 30 distinct 16 MiB snaps (480 MiB) + 30 distinct logs (7.8 MiB)
            std::vector<uint64_t> d_states(kLayers), d_snaps(kLayers), d_log_in(kLayers), d_log_out(kLayers), d_nws(kLayers);
            for (uint32_t l = 0; l < kLayers; ++l) {
                d_states[l]  = arena.alloc(kStateBytes);
                d_snaps[l]   = arena.alloc(kStateBytes * 8ull);
                d_log_in[l]  = arena.alloc(kLogBytes);
                d_log_out[l] = arena.alloc(kLogBytes);
                d_nws[l]     = arena.alloc(128u * 4u);
            }
            // SRAM activation buffers (exactly as in qwen4_model.cpp!)
            const uint64_t s_qkv  = sram_base + 0x000000ull; // 8 * 8192 * 2 = 128 KiB
            const uint64_t s_z    = sram_base + 0x040000ull; // 64 KiB
            const uint64_t s_g    = sram_base + 0x060000ull; // 1 KiB
            const uint64_t s_b    = sram_base + 0x064000ull; // 1 KiB
            const uint64_t s_out  = sram_base + 0x080000ull; // 64 KiB
            const uint64_t s_oraw = sram_base + 0x0c0000ull; // 128 KiB (for H64)

            auto bench_30l_old = [&](uint32_t R, bool snaps, const char* label) {
                constexpr uint32_t kChunk = 10;
                std::vector<std::unique_ptr<DirectPlan>> plans;
                std::vector<DirectPlan*> ptrs;
                for (uint32_t b = 0; b < kLayers; b += kChunk) {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    int sob = 0, prev_s = -1;
                    uint32_t prev_t = 0;
                    for (uint32_t l = b; l < b + kChunk; ++l) {
                        int s_cur = (l + 1 < b + kChunk) ? (sob++) : -1;
                        std::array<DirectTpcTensor, 8> ts = {
                            t2(s_qkv, DType::BF16, 8192, R), t2(s_z, DType::BF16, 4096, R),
                            t2(s_g, DType::F32, 32, R),      t2(s_b, DType::F32, 32, R),
                            t1(d_nws[l], DType::F32, 128),   t3(d_states[l], DType::F32, 128, 128, 32),
                            snaps ? t4(d_snaps[l], DType::F32, 128, 128, 32, R) : t3(d_states[l], DType::F32, 128, 128, 32),
                            t2(s_out, DType::BF16, 4096, R)
                        };
                        std::array<uint32_t, 4> srfs = {eps_u, eps_u, R, snaps ? 2u : 0u};
                        pl->add_tpc(isa_gdn_old, ts, srfs, 32, 24, prev_s, prev_t, s_cur);
                        prev_s = s_cur; prev_t = 24u;
                    }
                    pl->prepare();
                    ptrs.push_back(pl.get());
                    plans.push_back(std::move(pl));
                }
                double tot_us = bench_chain_median_us(rt, ptrs);
                std::printf("  %-44s  %6.2f us/L   %5.3f ms/30L\n", label, tot_us / kLayers, tot_us / 1000.0);
                std::fflush(stdout);
                return tot_us;
            };

            auto bench_30l_v2 = [&](bool use_h64, uint32_t R, uint32_t flags, const char* label) {
                constexpr uint32_t kChunk = 10;
                const bool commit_only = (flags & 16u) != 0u;
                const uint32_t R_dim = std::max(R, 1u);
                std::vector<std::unique_ptr<DirectPlan>> plans;
                std::vector<DirectPlan*> ptrs;
                for (uint32_t b = 0; b < kLayers; b += kChunk) {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    int sob = 0, prev_s = -1;
                    uint32_t prev_t = 0;
                    for (uint32_t l = b; l < b + kChunk; ++l) {
                        int s_fin = (l + 1 < b + kChunk) ? (sob++) : -1;
                        std::array<DirectTpcTensor, 10> ts = {
                            t2(s_qkv, DType::BF16, 8192, R_dim), t2(s_z, DType::BF16, 4096, R_dim),
                            t2(s_g, DType::F32, 32, R_dim),      t2(s_b, DType::F32, 32, R_dim),
                            t1(d_nws[l], DType::F32, 128),       t3(d_states[l], DType::F32, 128, 128, 32),
                            t3(d_states[l], DType::F32, 128, 128, 32),
                            t2(use_h64 ? s_oraw : s_out, use_h64 ? DType::F32 : DType::BF16, 4096, R_dim),
                            t3(d_log_in[l], DType::F32, 128, 65, 8), t3(d_log_out[l], DType::F32, 128, 65, 8)
                        };
                        std::array<uint32_t, 4> srfs = {eps_u, eps_u, R, flags};
                        if (!use_h64) {
                            pl->add_tpc(isa_gdn_v2, ts, srfs, 32, 24, prev_s, prev_t, s_fin);
                            prev_s = s_fin; prev_t = 24u;
                        } else if (commit_only) {
                            pl->add_tpc(isa_gdn_v2_h64, ts, srfs, 64, 24, prev_s, prev_t, s_fin);
                            prev_s = s_fin; prev_t = 24u;
                        } else {
                            int s_mid = sob++;
                            pl->add_tpc(isa_gdn_v2_h64, ts, srfs, 64, 24, prev_s, prev_t, s_mid);
                            std::array<DirectTpcTensor, 10> te = ts;
                            te[0] = t2(s_oraw, DType::F32, 4096, R);
                            te[7] = t2(s_out, DType::BF16, 4096, R);
                            pl->add_tpc(isa_gdn_v2_epi, te, srfs, 32u * R, 24, s_mid, 24u, s_fin);
                            prev_s = s_fin; prev_t = 24u;
                        }
                    }
                    pl->prepare();
                    ptrs.push_back(pl.get());
                    plans.push_back(std::move(pl));
                }
                double tot_us = bench_chain_median_us(rt, ptrs);
                std::printf("  %-44s  %6.2f us/L   %5.3f ms/30L\n", label, tot_us / kLayers, tot_us / 1000.0);
                std::fflush(stdout);
                return tot_us;
            };

            double old_r1 = bench_30l_old(1, false, "OLD gdn_decode      R=1 (in-place)");
            double v2_r1  = bench_30l_v2(false, 1, 0u,              "NEW gdn_v2 (32H)    R=1 (in-place)");
            double h64_r1 = bench_30l_v2(true,  1, 0u,              "NEW gdn_v2 (64H+ep) R=1 (in-place)");
            std::printf("  --> R=1 speedup: 32H=%.2fx (saved %.3f ms/30L), 64H=%.2fx (saved %.3f ms/30L)\n\n",
                        old_r1 / v2_r1, (old_r1 - v2_r1) / 1000.0, old_r1 / h64_r1, (old_r1 - h64_r1) / 1000.0);

            double old_r8 = bench_30l_old(8, true,  "OLD gdn_decode      R=8 (save_snaps=1, 16M)");
            double v2_r8f = bench_30l_v2(false, 8, (2u << 1),              "NEW gdn_v2 (32H)    R=8 fresh (pa=0, lazy)");
            double v2_r8p = bench_30l_v2(false, 8, (2u << 1) | (4u << 8),  "NEW gdn_v2 (32H)    R=8 steady (pa=4, lazy)");
            double v2_co4 = bench_30l_v2(false, 0, 16u | (4u << 8),        "NEW gdn_v2 (32H)    commit_only (pa=4)");
            double h64_r8f= bench_30l_v2(true,  8, (2u << 1),              "NEW gdn_v2 (64H+ep) R=8 fresh (pa=0, lazy)");
            double h64_r8p= bench_30l_v2(true,  8, (2u << 1) | (4u << 8),  "NEW gdn_v2 (64H+ep) R=8 steady (pa=4, lazy)");
            double h64_co4= bench_30l_v2(true,  0, 16u | (4u << 8),        "NEW gdn_v2 (64H+ep) commit_only (pa=4)");
            std::printf("  --> R=8 (pa=4) speedup: 32H=%.2fx (saved %.3f ms/30L), 64H=%.2fx (saved %.3f ms/30L)\n",
                        old_r8 / v2_r8p, (old_r8 - v2_r8p) / 1000.0, old_r8 / h64_r8p, (old_r8 - h64_r8p) / 1000.0);
            (void)v2_r8f; (void)v2_co4; (void)h64_r8f; (void)h64_co4;
            arena.reset(m0);
        }

        // =====================================================================
        // MISSION 2A: Zero-Repack Fast Decode HC Parity (R=1 and R=8, ALL 3 Paths!)
        // =====================================================================
        std::printf("\n--- [Mission 2A] Fast Decode HC Exact Parity (Old 6-stage & New Paths A/B/C vs FP64 CPU) ---\n");
        for (uint32_t R : {1u, 8u}) {
            const uint64_t m0 = arena.mark();
            const auto& m_hcd = (R == 1) ? m_hcd_r1 : m_hcd_r8;
            const auto& m_hcu = (R == 1) ? m_hcu_r1 : m_hcu_r8;
            const auto& m_hci = (R == 1) ? m_hci_r1 : m_hci_r8;

            auto h_xin   = rand_bf16(size_t(R) * 8192u, -1.2f, 1.2f);
            auto h_y     = rand_bf16(size_t(R) * 2048u, -1.2f, 1.2f);
            auto h_aprev = rand_f32(size_t(R) * 4u, 0.2f, 1.8f);
            auto h_wnorm = rand_f32(8192u, 0.6f, 1.4f);
            auto h_wd    = rand_bf16(8192u * 256u, -0.04f, 0.04f);
            auto h_wu    = rand_bf16(256u * 8192u, -0.08f, 0.08f);
            auto h_wi    = rand_bf16(4u * 8192u, -0.04f, 0.04f);

            std::vector<double> ref_xnew, ref_xin, ref_alpha;
            cpu_hc_ref(R, eps, h_xin, h_y, h_aprev, h_wnorm, h_wd, h_wu, h_wi, ref_xnew, ref_xin, ref_alpha);

            const uint64_t d_X     = arena.alloc(size_t(R) * 8192u * 2);
            const uint64_t d_y     = arena.alloc(size_t(R) * 2048u * 2);
            const uint64_t d_aprev = arena.alloc(size_t(R) * 4u * 4);
            const uint64_t d_wn    = arena.alloc(8192u * 4);
            const uint64_t d_wd    = arena.alloc(8192u * 256u * 2);
            const uint64_t d_wu    = arena.alloc(256u * 8192u * 2);
            const uint64_t d_wi    = arena.alloc(4u * 8192u * 2);
            const uint64_t d_xout  = arena.alloc(size_t(R) * 2048u * 2);
            const uint64_t d_aout  = arena.alloc(size_t(R) * 4u * 4);
            rt.upload_sync(h_y.data(),     d_y,     h_y.size() * 2);
            rt.upload_sync(h_aprev.data(), d_aprev, h_aprev.size() * 4);
            rt.upload_sync(h_wnorm.data(), d_wn,    h_wnorm.size() * 4);
            rt.upload_sync(h_wd.data(),    d_wd,    h_wd.size() * 2);
            rt.upload_sync(h_wu.data(),    d_wu,    h_wu.size() * 2);
            rt.upload_sync(h_wi.data(),    d_wi,    h_wi.size() * 2);

            const uint64_t s_xhat   = sram_base + 0x000000ull; // 128 KiB
            const uint64_t s_hcd    = sram_base + 0x040000ull; // 4 KiB
            const uint64_t s_hcu    = sram_base + 0x050000ull; // 4 KiB
            const uint64_t s_hcup   = sram_base + 0x060000ull; // 128 KiB
            const uint64_t s_rawinj = sram_base + 0x0a0000ull; // 4 KiB

            std::vector<uint16_t> got_xnew(size_t(R) * 8192u), got_xin(size_t(R) * 2048u);
            std::vector<float> got_a(size_t(R) * 4u);

            // Paths: 0=Old 6-stage, 1=New Path A (MME hc_inj), 2=New Path B (Sub2A||hc_up), 3=New Path C (4-TPC Sub2B||hc_up)
            const char* pnames[4] = {"old_6stage", "newA_mme_inj", "newB_sub2A_ovl", "newC_sub2B_4tpc"};
            for (int path = 0; path < 4; ++path) {
                rt.upload_sync(h_xin.data(), d_X, h_xin.size() * 2);
                DirectPlan pl(rt);
                if (path == 0) {
                    std::array<DirectTpcTensor, 6> ti = {
                        t2(d_X, DType::BF16, 8192, R), t2(d_y, DType::BF16, 2048, R),
                        t2(d_aprev, DType::F32, 4, R), dmy,
                        t2(d_X, DType::BF16, 8192, R), dmy
                    };
                    pl.add_tpc(isa_hc_norm, ti, std::array<uint32_t, 2>{eps_u, 3u}, 4u * R, 24, -1, 0, 0);
                    std::array<DirectTpcTensor, 6> tn = {
                        t2(d_X, DType::BF16, 8192, R), t1(d_wn, DType::F32, 8192), dmy, dmy,
                        t2(s_xhat, DType::BF16, 8192, R), dmy
                    };
                    pl.add_tpc(isa_hc_norm, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24, 0, tpc_sigs(4u * R), 1);
                    pl.add_mme(m_hcd, s_xhat, d_wd, s_hcd, 0, 1, tpc_sigs(4u * R), 2);
                    std::array<DirectTpcTensor, 6> ts = {
                        t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                    };
                    pl.add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, 2, m_hcd.signal_count, 3);
                    pl.add_mme(m_hcu, s_hcu, d_wu, s_hcup, 0, 3, tpc_sigs(R), 4);
                    std::array<DirectTpcTensor, 6> tc = {
                        t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                        t2(d_wi, DType::BF16, 8192, 4), dmy,
                        t2(d_xout, DType::BF16, 2048, R), t2(d_aout, DType::F32, 4, R)
                    };
                    pl.add_tpc(isa_hc_coll, tc, std::array<uint32_t, 2>{eps_u, 2u | 8u}, R, 24, 4, m_hcu.signal_count, -1);
                } else {
                    // Sub 0: fused res_inject_norm -> signals 0
                    std::array<DirectTpcTensor, 6> t0 = {
                        t2(d_X, DType::BF16, 8192, R), t2(d_y, DType::BF16, 2048, R),
                        t2(d_aprev, DType::F32, 4, R), t1(d_wn, DType::F32, 8192),
                        t2(d_X, DType::BF16, 8192, R), t2(s_xhat, DType::BF16, 8192, R)
                    };
                    pl.add_tpc(isa_hc_fuse, t0, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24, -1, 0, 0);
                    if (path == 1) {
                        // Path A: hc_down MME + hc_inj_f32 MME -> silu -> hc_up MME -> Sub 1 (alpha_src=1)
                        pl.add_mme(m_hcd, s_xhat, d_wd, s_hcd, 0, 0, tpc_sigs(4u * R), 1);
                        pl.add_mme(m_hci, s_xhat, d_wi, s_rawinj, 0, -1, 0u, 1);
                        const uint32_t m1_sigs = m_hcd.signal_count + m_hci.signal_count;
                        std::array<DirectTpcTensor, 6> ts = {
                            t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                        };
                        pl.add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, 1, m1_sigs, 2);
                        pl.add_mme(m_hcu, s_hcu, d_wu, s_hcup, 0, 2, tpc_sigs(R), 3);
                        std::array<DirectTpcTensor, 6> t1c = {
                            t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                            t2(s_rawinj, DType::F32, 4, R), dmy,
                            t2(d_xout, DType::BF16, 2048, R), t2(d_aout, DType::F32, 4, R)
                        };
                        pl.add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u | (1u << 2)},
                                   16u * R, 24, 3, m_hcu.signal_count, -1);
                    } else if (path == 2) {
                        // Path B: hc_down -> silu -> [hc_up MME || Sub 2A (R-TPC alpha_dot)] -> Sub 1 (alpha_src=0)
                        pl.add_mme(m_hcd, s_xhat, d_wd, s_hcd, 0, 0, tpc_sigs(4u * R), 1);
                        std::array<DirectTpcTensor, 6> ts = {
                            t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                        };
                        pl.add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, 1, m_hcd.signal_count, 2);
                        pl.add_mme(m_hcu, s_hcu, d_wu, s_hcup, 0, 2, tpc_sigs(R), 3);
                        std::array<DirectTpcTensor, 6> t2a = {
                            t2(s_xhat, DType::BF16, 8192, R), t2(d_wi, DType::BF16, 8192, 4),
                            dmy, dmy, t2(d_aout, DType::F32, 4, R), dmy
                        };
                        pl.add_tpc(isa_hc_fuse, t2a, std::array<uint32_t, 2>{eps_u, 2u | (R << 8)},
                                   R, 24, 2, tpc_sigs(R), 3);
                        std::array<DirectTpcTensor, 6> t1c = {
                            t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                            dmy, dmy, t2(d_xout, DType::BF16, 2048, R), dmy
                        };
                        pl.add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u},
                                   16u * R, 24, 3, m_hcu.signal_count + tpc_sigs(R), -1);
                    } else {
                        // Path C: hc_down -> silu -> [hc_up MME || Sub 2B (4-TPC raw_inj_T)] -> Sub 1 (alpha_src=2)
                        pl.add_mme(m_hcd, s_xhat, d_wd, s_hcd, 0, 0, tpc_sigs(4u * R), 1);
                        std::array<DirectTpcTensor, 6> ts = {
                            t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                        };
                        pl.add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, 1, m_hcd.signal_count, 2);
                        pl.add_mme(m_hcu, s_hcu, d_wu, s_hcup, 0, 2, tpc_sigs(R), 3);
                        std::array<DirectTpcTensor, 6> t2b = {
                            t2(s_xhat, DType::BF16, 8192, R), t2(d_wi, DType::BF16, 8192, 4),
                            dmy, dmy, t2(s_rawinj, DType::F32, 64, 4), dmy
                        };
                        pl.add_tpc(isa_hc_fuse, t2b, std::array<uint32_t, 2>{eps_u, 2u | 4u | (R << 8)},
                                   4, 24, 2, tpc_sigs(R), 3);
                        std::array<DirectTpcTensor, 6> t1c = {
                            t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                            t2(s_rawinj, DType::F32, 64, 4), dmy,
                            t2(d_xout, DType::BF16, 2048, R), t2(d_aout, DType::F32, 4, R)
                        };
                        pl.add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u | (2u << 2)},
                                   16u * R, 24, 3, m_hcu.signal_count + 4u, -1);
                    }
                }
                pl.prepare();
                (void)pl.run();
                rt.download_sync(d_X,    got_xnew.data(), got_xnew.size() * 2);
                rt.download_sync(d_xout, got_xin.data(),  got_xin.size() * 2);
                rt.download_sync(d_aout, got_a.data(),    got_a.size() * 4);
                auto exn = cmp_bf16(got_xnew.data(), ref_xnew.data(), ref_xnew.size());
                auto exi = cmp_bf16(got_xin.data(),  ref_xin.data(),  ref_xin.size());
                auto ea  = cmp_f32(got_a.data(),     ref_alpha.data(), ref_alpha.size());
                char buf[256];
                std::snprintf(buf, sizeof(buf), "Xnew_rL2=%.2e xin_rL2=%.2e alpha_max=%.2e alpha_rL2=%.2e",
                              exn.rel_l2, exi.rel_l2, ea.max_abs, ea.rel_l2);
                check(std::string("hc_") + pnames[path] + "_R" + std::to_string(R),
                      exn.n_bad == 0 && exi.n_bad == 0 && ea.n_bad == 0 &&
                      exn.rel_l2 < 1e-4 && exi.rel_l2 < 4e-3 && ea.rel_l2 < 1e-4, buf);
            }
            arena.reset(m0);
        }

        // =====================================================================
        // MISSION 2B: Cold-HBM 80-Call Merged-Plan Decode HC Benchmark (R=1 & R=8)!
        // =====================================================================
        std::printf("\n--- [Mission 2B] Cold-HBM 80-Call Merged-Plan Decode HC Benchmark (80 distinct HC weight sets = 648 MiB!) ---\n");
        {
            const uint64_t m0 = arena.mark();
            constexpr uint32_t kCalls = 80;
            std::vector<uint64_t> d_wn(kCalls), d_wd(kCalls), d_wu(kCalls), d_wi(kCalls);
            for (uint32_t i = 0; i < kCalls; ++i) {
                d_wn[i] = arena.alloc(8192u * 4u);
                d_wd[i] = arena.alloc(8192u * 256u * 2u);
                d_wu[i] = arena.alloc(256u * 8192u * 2u);
                d_wi[i] = arena.alloc(4u * 8192u * 2u);
            }
            const uint64_t d_X      = arena.alloc(8u * 8192u * 2u);
            const uint64_t s_y      = sram_base + 0x000000ull; // 32 KiB
            const uint64_t s_xhat   = sram_base + 0x020000ull; // 128 KiB
            const uint64_t s_hcd    = sram_base + 0x060000ull; // 4 KiB
            const uint64_t s_hcu    = sram_base + 0x070000ull; // 4 KiB
            const uint64_t s_hcup   = sram_base + 0x080000ull; // 128 KiB
            const uint64_t s_xin    = sram_base + 0x0c0000ull; // 32 KiB
            const uint64_t s_alpha  = sram_base + 0x0d0000ull; // 4 KiB
            const uint64_t s_rawinj = sram_base + 0x0e0000ull; // 4 KiB

            for (uint32_t R : {1u, 8u}) {
                const auto& m_hcd = (R == 1) ? m_hcd_r1 : m_hcd_r8;
                const auto& m_hcu = (R == 1) ? m_hcu_r1 : m_hcu_r8;
                const auto& m_hci = (R == 1) ? m_hci_r1 : m_hci_r8;

                constexpr uint32_t kChunk = 8; // 10 plans x 8 calls = ALL 80 distinct cold-HBM calls (648 MiB!) via run_chain!
                double base_us = 0.0;
                const char* labels[4] = {
                    "OLD 6-stage res_inj + append_hc",
                    "NEW Path A: Sub0 + [hcd+hci MME] + Sub1",
                    "NEW Path B: Sub0 + [hcu||Sub2A]  + Sub1",
                    "NEW Path C: Sub0 + [hcu||Sub2B4] + Sub1"
                };
                std::printf("  === R=%u (ALL %u distinct cold-HBM calls = 648 MiB weights in 1 hardware run_chain!) ===\n",
                            R, kCalls);
                for (int path = 0; path < 4; ++path) {
                    std::vector<std::unique_ptr<DirectPlan>> plans;
                    std::vector<DirectPlan*> ptrs;
                    for (uint32_t b = 0; b < kCalls; b += kChunk) {
                        auto pl = std::make_unique<DirectPlan>(rt);
                        int sob = 0, prev_s = -1;
                        uint32_t prev_t = 0;
                        for (uint32_t i = b; i < b + kChunk; ++i) {
                            const bool last = (i + 1 == b + kChunk);
                            if (path == 0) {
                                int s0 = sob++, s1 = sob++, s2 = sob++, s3 = sob++, s4 = sob++;
                                int s5 = last ? -1 : (sob++);
                                std::array<DirectTpcTensor, 6> ti = {
                                    t2(d_X, DType::BF16, 8192, R), t2(s_y, DType::BF16, 2048, R),
                                    t2(s_alpha, DType::F32, 4, R), dmy, t2(d_X, DType::BF16, 8192, R), dmy
                                };
                                pl->add_tpc(isa_hc_norm, ti, std::array<uint32_t, 2>{eps_u, 3u}, 4u * R, 24, prev_s, prev_t, s0);
                                std::array<DirectTpcTensor, 6> tn = {
                                    t2(d_X, DType::BF16, 8192, R), t1(d_wn[i], DType::F32, 8192), dmy, dmy,
                                    t2(s_xhat, DType::BF16, 8192, R), dmy
                                };
                                pl->add_tpc(isa_hc_norm, tn, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24, s0, tpc_sigs(4u * R), s1);
                                pl->add_mme(m_hcd, s_xhat, d_wd[i], s_hcd, 0, s1, tpc_sigs(4u * R), s2);
                                std::array<DirectTpcTensor, 6> ts = {
                                    t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                                };
                                pl->add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, s2, m_hcd.signal_count, s3);
                                pl->add_mme(m_hcu, s_hcu, d_wu[i], s_hcup, 0, s3, tpc_sigs(R), s4);
                                std::array<DirectTpcTensor, 6> tc = {
                                    t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                                    t2(d_wi[i], DType::BF16, 8192, 4), dmy,
                                    t2(s_xin, DType::BF16, 2048, R), t2(s_alpha, DType::F32, 4, R)
                                };
                                pl->add_tpc(isa_hc_coll, tc, std::array<uint32_t, 2>{eps_u, 2u | 8u}, R, 24, s4, m_hcu.signal_count, s5);
                                prev_s = s5; prev_t = tpc_sigs(R);
                            } else {
                                int s0 = sob++, s1 = sob++, s2 = sob++, s3 = sob++;
                                int s4 = last ? -1 : (sob++);
                                std::array<DirectTpcTensor, 6> t0 = {
                                    t2(d_X, DType::BF16, 8192, R), t2(s_y, DType::BF16, 2048, R),
                                    t2(s_alpha, DType::F32, 4, R), t1(d_wn[i], DType::F32, 8192),
                                    t2(d_X, DType::BF16, 8192, R), t2(s_xhat, DType::BF16, 8192, R)
                                };
                                pl->add_tpc(isa_hc_fuse, t0, std::array<uint32_t, 2>{eps_u, 0u}, 4u * R, 24, prev_s, prev_t, s0);
                                if (path == 1) {
                                    pl->add_mme(m_hcd, s_xhat, d_wd[i], s_hcd, 0, s0, tpc_sigs(4u * R), s1);
                                    pl->add_mme(m_hci, s_xhat, d_wi[i], s_rawinj, 0, -1, 0u, s1);
                                    const uint32_t m1_sigs = m_hcd.signal_count + m_hci.signal_count;
                                    std::array<DirectTpcTensor, 6> ts = {
                                        t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                                    };
                                    pl->add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, s1, m1_sigs, s2);
                                    pl->add_mme(m_hcu, s_hcu, d_wu[i], s_hcup, 0, s2, tpc_sigs(R), s3);
                                    std::array<DirectTpcTensor, 6> t1c = {
                                        t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                                        t2(s_rawinj, DType::F32, 4, R), dmy,
                                        t2(s_xin, DType::BF16, 2048, R), t2(s_alpha, DType::F32, 4, R)
                                    };
                                    pl->add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u | (1u << 2)},
                                                16u * R, 24, s3, m_hcu.signal_count, s4);
                                } else if (path == 2) {
                                    pl->add_mme(m_hcd, s_xhat, d_wd[i], s_hcd, 0, s0, tpc_sigs(4u * R), s1);
                                    std::array<DirectTpcTensor, 6> ts = {
                                        t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                                    };
                                    pl->add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, s1, m_hcd.signal_count, s2);
                                    pl->add_mme(m_hcu, s_hcu, d_wu[i], s_hcup, 0, s2, tpc_sigs(R), s3);
                                    std::array<DirectTpcTensor, 6> t2a = {
                                        t2(s_xhat, DType::BF16, 8192, R), t2(d_wi[i], DType::BF16, 8192, 4),
                                        dmy, dmy, t2(s_alpha, DType::F32, 4, R), dmy
                                    };
                                    pl->add_tpc(isa_hc_fuse, t2a, std::array<uint32_t, 2>{eps_u, 2u | (R << 8)},
                                                R, 24, s2, tpc_sigs(R), s3);
                                    std::array<DirectTpcTensor, 6> t1c = {
                                        t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                                        dmy, dmy, t2(s_xin, DType::BF16, 2048, R), dmy
                                    };
                                    pl->add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u},
                                                16u * R, 24, s3, m_hcu.signal_count + tpc_sigs(R), s4);
                                } else {
                                    pl->add_mme(m_hcd, s_xhat, d_wd[i], s_hcd, 0, s0, tpc_sigs(4u * R), s1);
                                    std::array<DirectTpcTensor, 6> ts = {
                                        t2(s_hcd, DType::BF16, 256, R), dmy, dmy, dmy, t2(s_hcu, DType::BF16, 256, R), dmy
                                    };
                                    pl->add_tpc(isa_hc_norm, ts, std::array<uint32_t, 2>{eps_u, 1u}, R, 24, s1, m_hcd.signal_count, s2);
                                    pl->add_mme(m_hcu, s_hcu, d_wu[i], s_hcup, 0, s2, tpc_sigs(R), s3);
                                    std::array<DirectTpcTensor, 6> t2b = {
                                        t2(s_xhat, DType::BF16, 8192, R), t2(d_wi[i], DType::BF16, 8192, 4),
                                        dmy, dmy, t2(s_rawinj, DType::F32, 64, 4), dmy
                                    };
                                    pl->add_tpc(isa_hc_fuse, t2b, std::array<uint32_t, 2>{eps_u, 2u | 4u | (R << 8)},
                                                4, 24, s2, tpc_sigs(R), s3);
                                    std::array<DirectTpcTensor, 6> t1c = {
                                        t2(s_xhat, DType::BF16, 8192, R), t2(s_hcup, DType::BF16, 8192, R),
                                        t2(s_rawinj, DType::F32, 64, 4), dmy,
                                        t2(s_xin, DType::BF16, 2048, R), t2(s_alpha, DType::F32, 4, R)
                                    };
                                    pl->add_tpc(isa_hc_fuse, t1c, std::array<uint32_t, 2>{eps_u, 1u | (2u << 2)},
                                                16u * R, 24, s3, m_hcu.signal_count + 4u, s4);
                                }
                                prev_s = s4; prev_t = tpc_sigs(16u * R);
                            }
                        }
                        pl->prepare();
                        ptrs.push_back(pl.get());
                        plans.push_back(std::move(pl));
                    }
                    double tot_us = bench_chain_median_us(rt, ptrs);
                    double per_call = tot_us / double(kCalls);
                    double ms80 = tot_us / 1000.0;
                    if (path == 0) {
                        base_us = per_call;
                        std::printf("    %-40s  %6.2f us/call   %5.3f ms/80\n", labels[path], per_call, ms80);
                    } else {
                        std::printf("    %-40s  %6.2f us/call   %5.3f ms/80  (%.2fx, saved %.3f ms/80)\n",
                                    labels[path], per_call, ms80, base_us / per_call, (base_us - per_call) * 80.0 / 1000.0);
                    }
                    std::fflush(stdout);
                }
            }
            arena.reset(m0);
        }

        std::printf("\n=========================================================================================\n");
        std::printf("PARITY SUMMARY: %d PASS, %d FAIL\n", total_pass, total_fail);
        std::printf("=========================================================================================\n");
        return (total_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL ERROR: %s\n", e.what());
        return 2;
    }
}
