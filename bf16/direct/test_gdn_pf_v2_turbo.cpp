// SPDX-License-Identifier: Apache-2.0
// Silicon Parity + Per-Stage Micro-Benchmark for Qwen4 GDN Prefill v2 (Chunkwise-128) on Gaudi2 Card 1 ONLY!
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_gdn_pf_v2.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;
using namespace qwen4_bf16;

namespace {

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

struct Metrics {
    double rel_l2 = 0.0;
    double cos_sim = 0.0;
    double max_abs = 0.0;
    size_t n_nan = 0;
};

Metrics compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0, den = 0, dot = 0, nr = 0, ng = 0, ma = 0;
    size_t n_nan = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ++n_nan; continue; }
        double r = ref[i], g = got[i], d = g - r;
        num += d * d; den += r * r;
        dot += r * g; nr += r * r; ng += g * g;
        ma = std::max(ma, std::abs(d));
    }
    Metrics m;
    m.rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    m.cos_sim = dot / std::sqrt(std::max(nr * ng, 1e-30));
    m.max_abs = ma;
    m.n_nan = n_nan;
    return m;
}

// Exact FP32 CPU sequential token-by-token GDN recurrence (gold reference!)
void cpu_gdn_ref(uint32_t R, bool is_reset,
                 const std::vector<uint16_t>& qkv_raw,    // [R, 8192] BF16
                 const std::vector<float>& conv_w,        // [4, 8192] F32
                 const std::vector<uint16_t>& hist_in,    // [3, 8192] BF16
                 const std::vector<float>& ab_in,         // [R, 64] F32
                 const std::vector<float>& neg_exp_a,     // [32] F32
                 const std::vector<float>& dt_bias,       // [32] F32
                 const std::vector<uint16_t>& z_in,       // [R, 4096] BF16
                 const std::vector<float>& norm_w,        // [128] F32
                 const std::vector<float>& S_in,          // [32, 128, 128] F32
                 std::vector<float>& S_out,               // [32, 128, 128] F32
                 std::vector<uint16_t>& hist_out,         // [3, 8192] BF16
                 std::vector<float>& out_f32) {           // [R, 4096] F32 (after BF16 rounding)
    constexpr uint32_t C = 8192;
    constexpr uint32_t H = 32;
    constexpr uint32_t D = 128;
    const float q_scale = 1.0f / std::sqrt(128.0f);
    const float eps = 1e-6f;

    // 1. Causal Conv1d (k=4) + SiLU in exact FP32 (matching fused v2!)
    std::vector<float> qkv_silu(size_t(R) * C, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int tap = 0; tap < 4; ++tap) {
                int src_r = int(r) - (3 - tap);
                float xv = 0.0f;
                if (src_r >= 0) {
                    xv = bf16_to_f32(qkv_raw[size_t(src_r) * C + c]);
                } else if (!is_reset) {
                    int h_idx = src_r + 3;  // -3->0, -2->1, -1->2
                    xv = bf16_to_f32(hist_in[size_t(h_idx) * C + c]);
                }
                acc += xv * conv_w[size_t(tap) * C + c];
            }
            float silu = acc / (1.0f + std::exp(-acc));
            qkv_silu[size_t(r) * C + c] = silu;
        }
    }

    hist_out.resize(3 * C);
    for (int t = 0; t < 3; ++t) {
        const uint32_t sr = R - 3 + uint32_t(t);
        std::memcpy(&hist_out[size_t(t) * C], &qkv_raw[size_t(sr) * C], C * sizeof(uint16_t));
    }

    // 2. Exact token-by-token recurrence across 32 heads
    S_out.assign(size_t(H) * D * D, 0.0f);
    if (!is_reset) S_out = S_in;
    out_f32.assign(size_t(R) * H * D, 0.0f);

    std::vector<float> q(D), k(D), v(D), kv_mem(D), delta(D), o(D);
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t h_kv = h >> 1;
        float* Sh = &S_out[size_t(h) * D * D];  // [D_k, D_v]
        for (uint32_t r = 0; r < R; ++r) {
            const float* row = &qkv_silu[size_t(r) * C];
            // L2 norm Q & K
            double sq = 0, sk = 0;
            for (uint32_t d = 0; d < D; ++d) {
                float qv = row[h_kv * D + d];
                float kv = row[2048 + h_kv * D + d];
                sq += double(qv) * qv;
                sk += double(kv) * kv;
            }
            float rq = float(1.0 / std::sqrt(sq + double(eps))) * q_scale;
            float rk = float(1.0 / std::sqrt(sk + double(eps)));
            for (uint32_t d = 0; d < D; ++d) {
                q[d] = row[h_kv * D + d] * rq;
                k[d] = row[2048 + h_kv * D + d] * rk;
                v[d] = row[4096 + h * D + d];
            }
            // g, beta
            float a = ab_in[size_t(r) * 64 + h] + dt_bias[h];
            float sp = (a > 20.0f) ? a : std::log1p(std::exp(a));
            float g = neg_exp_a[h] * sp;
            float decay = std::exp(g);
            float b = ab_in[size_t(r) * 64 + 32 + h];
            float beta = 1.0f / (1.0f + std::exp(-b));

            // S *= decay
            for (uint32_t i = 0; i < D * D; ++i) Sh[i] *= decay;
            // kv_mem = S^T @ k
            for (uint32_t dv = 0; dv < D; ++dv) {
                double acc = 0.0;
                for (uint32_t dk = 0; dk < D; ++dk) acc += double(Sh[dk * D + dv]) * k[dk];
                kv_mem[dv] = float(acc);
                delta[dv] = (v[dv] - kv_mem[dv]) * beta;
            }
            // S += outer(k, delta)
            for (uint32_t dk = 0; dk < D; ++dk) {
                float kd = k[dk];
                for (uint32_t dv = 0; dv < D; ++dv) Sh[dk * D + dv] += kd * delta[dv];
            }
            // o = S^T @ q
            double osq = 0.0;
            for (uint32_t dv = 0; dv < D; ++dv) {
                double acc = 0.0;
                for (uint32_t dk = 0; dk < D; ++dk) acc += double(Sh[dk * D + dv]) * q[dk];
                o[dv] = float(acc);
                osq += acc * acc;
            }
            // Qwen4RMSNormGated (sigmoid) -> BF16
            float rrms = float(1.0 / std::sqrt(osq / 128.0 + double(eps)));
            for (uint32_t dv = 0; dv < D; ++dv) {
                float zv = bf16_to_f32(z_in[size_t(r) * 4096 + h * D + dv]);
                float gate = 1.0f / (1.0f + std::exp(-zv));
                float y = o[dv] * rrms * norm_w[dv] * gate;
                out_f32[size_t(r) * 4096 + h * D + dv] = bf16_to_f32(f32_to_bf16(y));
            }
        }
    }
}

double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    constexpr int kMod = 1;
    assert_allowed_module_id(kMod);
    ModuleFileLock lock(kMod);

    DeviceSession session(qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json"), kMod);
    const synDeviceId dev_id = session.id();

    {
        DirectRuntime rt(dev_id);
        Qwen4GdnPrefillV2 gdn(rt, qwen4_direct::bf16_path("kernels/build_gdnv2_turbo"));

        const uint64_t sram_work = rt.sram_base() + 7ull * 1024ull * 1024ull;
        const uint64_t sram_avail = rt.sram_size() - 7ull * 1024ull * 1024ull;
        std::printf("Card 1 ready: sram_base=0x%lx sram_size=%.1f MiB work_avail=%.1f MiB\n",
                    (unsigned long)rt.sram_base(), double(rt.sram_size()) / (1024.0 * 1024.0),
                    double(sram_avail) / (1024.0 * 1024.0));

        // Allocate device buffers for max R = 1024
        constexpr uint32_t kMaxR = 1024;
        DeviceMem d_qkv(dev_id, size_t(kMaxR) * 8192 * 2);
        DeviceMem d_cw(dev_id, 4 * 8192 * 4);
        DeviceMem d_cb(dev_id, 8192 * 4);
        DeviceMem d_hist_in(dev_id, 3 * 8192 * 2);
        DeviceMem d_hist_out(dev_id, 3 * 8192 * 2);
        DeviceMem d_ab(dev_id, size_t(kMaxR) * 64 * 4);
        DeviceMem d_negA(dev_id, 32 * 4);
        DeviceMem d_dtb(dev_id, 32 * 4);
        DeviceMem d_z(dev_id, size_t(kMaxR) * 4096 * 2);
        DeviceMem d_nw(dev_id, 128 * 4);
        DeviceMem d_Sin(dev_id, 32 * 128 * 128 * 4);
        DeviceMem d_Sout(dev_id, 32 * 128 * 128 * 4);
        DeviceMem d_out(dev_id, size_t(kMaxR) * 4096 * 2);
        DeviceMem d_dummy(dev_id, 4096);
        DeviceMem d_scratch(dev_id, Qwen4GdnPrefillV2::required_hbm_scratch_bytes(kMaxR));

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::uniform_real_distribution<float> ud_a(-1.5f, 0.5f);
        std::uniform_real_distribution<float> ud_b(-1.0f, 1.0f);

        std::vector<uint16_t> h_qkv(size_t(kMaxR) * 8192);
        for (auto& x : h_qkv) x = f32_to_bf16(nd(rng));
        std::vector<float> h_cw(4 * 8192);
        for (auto& x : h_cw) x = nd(rng) * 0.4f;
        std::vector<uint16_t> h_hist_in(3 * 8192);
        for (auto& x : h_hist_in) x = f32_to_bf16(nd(rng));
        std::vector<float> h_ab(size_t(kMaxR) * 64);
        for (uint32_t r = 0; r < kMaxR; ++r) {
            for (uint32_t h = 0; h < 32; ++h) {
                h_ab[size_t(r) * 64 + h]      = ud_a(rng);
                h_ab[size_t(r) * 64 + 32 + h] = ud_b(rng);
            }
        }
        std::vector<float> h_negA(32), h_dtb(32);
        for (uint32_t h = 0; h < 32; ++h) {
            h_negA[h] = -std::exp(-2.0f + 0.1f * float(h % 16));  // realistic Qwen4 decay spectrum
            h_dtb[h]  = -0.5f + 0.05f * float(h);
        }
        std::vector<uint16_t> h_z(size_t(kMaxR) * 4096);
        for (auto& x : h_z) x = f32_to_bf16(nd(rng));
        std::vector<float> h_nw(128);
        for (auto& x : h_nw) x = 1.0f + nd(rng) * 0.2f;
        std::vector<float> h_Sin(32 * 128 * 128);
        for (auto& x : h_Sin) x = nd(rng) * 0.3f;

        rt.upload_sync(h_qkv.data(), d_qkv.addr(), h_qkv.size() * 2);
        rt.upload_sync(h_cw.data(), d_cw.addr(), h_cw.size() * 4);
        rt.upload_sync(h_hist_in.data(), d_hist_in.addr(), h_hist_in.size() * 2);
        rt.upload_sync(h_ab.data(), d_ab.addr(), h_ab.size() * 4);
        rt.upload_sync(h_negA.data(), d_negA.addr(), h_negA.size() * 4);
        rt.upload_sync(h_dtb.data(), d_dtb.addr(), h_dtb.size() * 4);
        rt.upload_sync(h_z.data(), d_z.addr(), h_z.size() * 2);
        rt.upload_sync(h_nw.data(), d_nw.addr(), h_nw.size() * 4);
        rt.upload_sync(h_Sin.data(), d_Sin.addr(), h_Sin.size() * 4);

        Qwen4GdnPrefillV2::IOAddrs io{};
        io.qkv_raw   = d_qkv.addr();
        io.conv_w    = d_cw.addr();
        io.conv_b    = d_cb.addr();
        io.hist_in   = d_hist_in.addr();
        io.hist_out  = d_hist_out.addr();
        io.ab_in     = d_ab.addr();
        io.neg_exp_a = d_negA.addr();
        io.dt_bias   = d_dtb.addr();
        io.z_in      = d_z.addr();
        io.norm_w    = d_nw.addr();
        io.state_in  = d_Sin.addr();
        io.state_out = d_Sout.addr();
        io.out_bf16  = d_out.addr();
        io.dummy     = d_dummy.addr();

        struct Case {
            uint32_t R;
            bool is_reset;
            Qwen4GdnPrefillV2::Precision prec;
            const char* name;
            bool ab_precomp = false;
            bool host_code  = false;
        };
        const std::vector<Case> cases = {
            {512,  false, Qwen4GdnPrefillV2::Precision::F32,         "R=512  reset=0 F32 (HBM-ECB)   ", false, false},
            {512,  false, Qwen4GdnPrefillV2::Precision::F32,         "R=512  reset=0 F32 (host_code) ", false, true},
            {512,  false, Qwen4GdnPrefillV2::Precision::F32,         "R=512  reset=0 F32 (ab_precomp)", true,  false},
            {512,  false, Qwen4GdnPrefillV2::Precision::HybridF32St, "R=512  reset=0 HybridF32St     ", false, false},
            {512,  false, Qwen4GdnPrefillV2::Precision::FastBF16,    "R=512  reset=0 FastBF16        ", false, false},
            {512,  true,  Qwen4GdnPrefillV2::Precision::F32,         "R=512  reset=1 F32             ", false, false},
            {512,  true,  Qwen4GdnPrefillV2::Precision::FastBF16,    "R=512  reset=1 FastBF16        ", false, false},
            {1024, false, Qwen4GdnPrefillV2::Precision::F32,         "R=1024 reset=0 F32 (HBM-ECB)   ", false, false},
            {1024, false, Qwen4GdnPrefillV2::Precision::F32,         "R=1024 reset=0 F32 (ab_precomp)", true,  false},
            {1024, false, Qwen4GdnPrefillV2::Precision::HybridF32St, "R=1024 reset=0 HybridF32St     ", false, false},
            {1024, false, Qwen4GdnPrefillV2::Precision::FastBF16,    "R=1024 reset=0 FastBF16        ", false, false},
        };

        // Precompute CPU refs for (512,0), (512,1), (1024,0)
        std::vector<float> ref_S_512_0, ref_O_512_0, ref_S_512_1, ref_O_512_1, ref_S_1024_0, ref_O_1024_0;
        std::vector<uint16_t> ref_H_512_0, ref_H_512_1, ref_H_1024_0;
        std::printf("Computing exact FP32 CPU references...\n");
        cpu_gdn_ref(512,  false, h_qkv, h_cw, h_hist_in, h_ab, h_negA, h_dtb, h_z, h_nw, h_Sin, ref_S_512_0,  ref_H_512_0,  ref_O_512_0);
        cpu_gdn_ref(512,  true,  h_qkv, h_cw, h_hist_in, h_ab, h_negA, h_dtb, h_z, h_nw, h_Sin, ref_S_512_1,  ref_H_512_1,  ref_O_512_1);
        cpu_gdn_ref(1024, false, h_qkv, h_cw, h_hist_in, h_ab, h_negA, h_dtb, h_z, h_nw, h_Sin, ref_S_1024_0, ref_H_1024_0, ref_O_1024_0);

        std::printf("\n=== GDN Prefill v2 End-to-End Parity & Latency on Gaudi2 Card 1 ===\n");
        bool all_pass = true;
        for (const auto& c : cases) {
            Qwen4GdnPrefillV2::Options opt{};
            opt.R = c.R;
            opt.precision = c.prec;
            opt.is_reset = c.is_reset;
            opt.ab_precomputed = c.ab_precomp;

            if (c.ab_precomp) {
                // Pre-populate s_gcum/s_beta/s_bexp in SRAM once (as in_proj_qkv overlap does in qwen4_model!)
                DirectPlan pl_ab(rt);
                pl_ab.set_host_code(false);
                gdn.append_ab_gcum(pl_ab, io, sram_work, opt, -1, 0u, -1);
                pl_ab.prepare();
                pl_ab.run();
            }

            DirectPlan pl(rt);
            pl.set_host_code(c.host_code);  // Compare HBM-ECB vs host_code!
            int sob = 0;
            gdn.append_gdn_core(pl, io, sram_work, d_scratch.addr(), opt, sob, -1, 0u, -1);
            pl.prepare();

            // Warmup + parity run
            pl.run();
            std::vector<float> got_S(32 * 128 * 128);
            std::vector<uint16_t> got_O_bf(size_t(c.R) * 4096);
            std::vector<uint16_t> got_H(3 * 8192);
            rt.download_sync(d_Sout.addr(), got_S.data(), got_S.size() * 4);
            rt.download_sync(d_out.addr(), got_O_bf.data(), got_O_bf.size() * 2);
            rt.download_sync(d_hist_out.addr(), got_H.data(), got_H.size() * 2);

            std::vector<float> got_O(got_O_bf.size());
            for (size_t i = 0; i < got_O.size(); ++i) got_O[i] = bf16_to_f32(got_O_bf[i]);

            const auto& ref_S = (c.R == 1024) ? ref_S_1024_0 : (c.is_reset ? ref_S_512_1 : ref_S_512_0);
            const auto& ref_O = (c.R == 1024) ? ref_O_1024_0 : (c.is_reset ? ref_O_512_1 : ref_O_512_0);
            const auto& ref_H = (c.R == 1024) ? ref_H_1024_0 : (c.is_reset ? ref_H_512_1 : ref_H_512_0);

            auto mS = compare_f32(ref_S, got_S);
            auto mO = compare_f32(ref_O, got_O);
            bool hist_ok = (got_H == ref_H);

            // Timed benchmark (5 warmup + 40 timed runs)
            for (int i = 0; i < 5; ++i) pl.run();
            std::vector<double> ts;
            for (int i = 0; i < 40; ++i) ts.push_back(pl.run());
            double med = median_us(ts);
            double per_tok_30L = (med * 30.0) / double(c.R);  // us/tok across all 30 GDN layers!

            bool ok = (mS.n_nan == 0 && mO.n_nan == 0 && hist_ok && mO.cos_sim >= 0.9999);
            if (c.prec != Qwen4GdnPrefillV2::Precision::FastBF16) {
                ok = ok && (mS.rel_l2 < 1e-4) && (mO.rel_l2 < 3.5e-3);
            }
            if (!ok) all_pass = false;
            std::printf("  [%s] %s | med=%6.1f us (30L=%5.2f us/tok) | S_rel=%.2e cos=%.6f | O_rel=%.2e cos=%.6f | hist=%s | sobs=%d stages=%zu\n",
                        ok ? "PASS" : "FAIL", c.name, med, per_tok_30L,
                        mS.rel_l2, mS.cos_sim, mO.rel_l2, mO.cos_sim, hist_ok ? "EXACT" : "DIFF",
                        sob, pl.stage_count());
            if (!ok && c.R == 512 && c.prec == Qwen4GdnPrefillV2::Precision::F32) {
                for (uint32_t ch = 0; ch < 4; ++ch) {
                    double n0 = 0, d0 = 0, n1 = 0, d1 = 0;
                    for (uint32_t t = 0; t < 64; ++t) {
                        for (uint32_t j = 0; j < 4096; ++j) {
                            double r = ref_O[size_t(ch * 128 + t) * 4096 + j], g = got_O[size_t(ch * 128 + t) * 4096 + j];
                            n0 += (g - r) * (g - r); d0 += r * r;
                            double r2 = ref_O[size_t(ch * 128 + 64 + t) * 4096 + j], g2 = got_O[size_t(ch * 128 + 64 + t) * 4096 + j];
                            n1 += (g2 - r2) * (g2 - r2); d1 += r2 * r2;
                        }
                    }
                    std::printf("    ch=%u: lo64_rel=%.3e hi64_rel=%.3e\n", ch, std::sqrt(n0 / std::max(d0, 1e-30)), std::sqrt(n1 / std::max(d1, 1e-30)));
                }
                for (uint32_t h = 0; h < 4; ++h) {
                    double ns = 0, ds = 0;
                    for (uint32_t i = 0; i < 128 * 128; ++i) {
                        double r = ref_S[h * 16384 + i], g = got_S[h * 16384 + i];
                        ns += (g - r) * (g - r); ds += r * r;
                    }
                    std::printf("    S head=%u: rel=%.3e (ref0=%.5f got0=%.5f)\n", h, std::sqrt(ns / std::max(ds, 1e-30)), ref_S[h * 16384], got_S[h * 16384]);
                }
                // Check first few tokens of ch=1 head=0 vs ref
                for (uint32_t t : {0u, 1u, 63u, 64u, 127u}) {
                    uint32_t r = 128 + t;
                    double n = 0, d = 0;
                    for (uint32_t j = 0; j < 128; ++j) {
                        double rf = ref_O[size_t(r) * 4096 + j], gf = got_O[size_t(r) * 4096 + j];
                        n += (gf - rf) * (gf - rf); d += rf * rf;
                    }
                    std::printf("    ch=1 h=0 t=%3u: rel=%.3e (ref[0]=%.5f got[0]=%.5f)\n",
                                t, std::sqrt(n / std::max(d, 1e-30)),
                                ref_O[size_t(r) * 4096], got_O[size_t(r) * 4096]);
                }
            }
        }

        // ==================== Per-Stage Micro-Profile @ R = 512 ====================
        std::printf("\n=== Per-Stage Micro-Profile @ R = 512 (N = 4, C = 128) ===\n");
        auto t1 = [](uint64_t a, DType dt, uint32_t d0) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
        };
        auto t2 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
        };
        auto t3 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
        };
        auto t4 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4;
            t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
        };
        const DirectTpcTensor dum = t1(io.dummy, DType::F32, 64);
        uint32_t eps_u = 0; float eps_f = 1e-6f; std::memcpy(&eps_u, &eps_f, 4);

        auto bench_plan = [&](const char* label, auto&& build_fn) {
            DirectPlan pl(rt);
            pl.set_host_code(false);
            build_fn(pl);
            pl.prepare();
            for (int i = 0; i < 5; ++i) pl.run();
            std::vector<double> ts;
            for (int i = 0; i < 30; ++i) ts.push_back(pl.run());
            std::printf("  %-34s : %6.1f us\n", label, median_us(ts));
        };

        const uint64_t s0  = sram_work;
        const uint64_t s4  = s0 + 4ull * 1024 * 1024;
        const uint64_t s8  = s0 + 8ull * 1024 * 1024;
        const uint64_t s16 = s0 + 16ull * 1024 * 1024;
        const uint64_t s24 = s0 + 24ull * 1024 * 1024;
        const uint64_t s28 = s0 + 28ull * 1024 * 1024;
        const uint64_t s32 = s0 + 32ull * 1024 * 1024;

        bench_plan("TPC ab_gcum (grid=128, ->SRAM)", [&](DirectPlan& pl) {
            Qwen4GdnPrefillV2::Options o{};
            o.R = 512;
            gdn.append_ab_gcum(pl, io, s32, o, -1, 0u, -1);
        });
        bench_plan("TPC conv_l2 (F32->SRAM, grid=256)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tc = {
                t2(io.qkv_raw, DType::BF16, 8192, 512), t2(io.conv_w, DType::F32, 8192, 4),
                t2(io.hist_in, DType::BF16, 8192, 3),
                t3(s32 + 65536, DType::F32, 128, 32, 4), t3(s32 + 131072, DType::F32, 128, 32, 4),
                t1(io.conv_b, DType::F32, 8192), dum, dum, dum,
                t4(s0, DType::F32, 128, 128, 16, 4), t4(s4, DType::F32, 128, 128, 16, 4),
                t4(s8, DType::F32, 128, 128, 32, 4), t4(s16, DType::F32, 128, 128, 32, 4),
                t2(io.hist_out, DType::BF16, 8192, 3), dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 0u};
            pl.add_tpc(gdn.isa_conv_l2(), tc, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("TPC conv_l2 (BF16->SRAM, grid=256)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tc = {
                t2(io.qkv_raw, DType::BF16, 8192, 512), t2(io.conv_w, DType::F32, 8192, 4),
                t2(io.hist_in, DType::BF16, 8192, 3),
                t3(s32 + 65536, DType::F32, 128, 32, 4), t3(s32 + 131072, DType::F32, 128, 32, 4),
                t1(io.conv_b, DType::F32, 8192), dum, dum, dum,
                t4(s0, DType::BF16, 128, 128, 16, 4), t4(s4, DType::BF16, 128, 128, 16, 4),
                t4(s8, DType::BF16, 128, 128, 32, 4), t4(s16, DType::BF16, 128, 128, 32, 4),
                t2(io.hist_out, DType::BF16, 8192, 3), dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 64u | 128u};
            pl.add_tpc(gdn.isa_conv_l2(true), tc, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("MME kkt B64 (F32, SRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_kkt(4, false), s4, s4, s24, 0, -1, 0u, -1);
        });
        bench_plan("TPC tril32 (grid=256, 8K VLM)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tt = {
                t4(s24, DType::F32, 128, 128, 16, 4), t3(s32, DType::F32, 128, 32, 4),
                t3(s32 + 65536, DType::F32, 128, 32, 4), dum, dum, dum, dum, dum, dum,
                t3(s0, DType::F32, 32, 32, 256), t3(s0 + 1048576, DType::F32, 32, 32, 256),
                t3(s0 + 2097152, DType::F32, 32, 32, 256), t3(s4, DType::F32, 64, 64, 128),
                dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 1u};
            pl.add_tpc(gdn.isa_tril32(), tt, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("MME dbl32 B256 x2 (F32, SRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_dbl32(4), s0 + 2097152, s0, s24, 0, -1, 0u, 0);
            pl.add_mme(gdn.mme_dbl32(4), s0 + 1048576, s24, s24 + 1048576, 0, 0, gdn.mme_dbl32(4).signal_count, -1);
        });
        bench_plan("TPC pack64 (grid=256, SRAM)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tp = {
                t3(s0, DType::F32, 32, 32, 256), t3(s0 + 1048576, DType::F32, 32, 32, 256),
                t3(s24 + 1048576, DType::F32, 32, 32, 256), dum, dum, dum, dum, dum, dum,
                t3(s24 + 2097152, DType::F32, 64, 64, 128), t3(s28, DType::F32, 64, 64, 128),
                dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 2u | (0u << 3)};
            pl.add_tpc(gdn.isa_pack(), tp, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("MME dbl64 B128 x2 (F32, SRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_dbl64(4), s4, s24 + 2097152, s0, 0, -1, 0u, 0);
            pl.add_mme(gdn.mme_dbl64(4), s28, s0, s24, 0, 0, gdn.mme_dbl64(4).signal_count, -1);
        });
        bench_plan("TPC pack128 (F32->SRAM, grid=256)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tp = {
                t3(s24 + 2097152, DType::F32, 64, 64, 128), t3(s28, DType::F32, 64, 64, 128),
                t3(s24, DType::F32, 64, 64, 128), dum, dum, dum, dum, dum, dum,
                t3(s0, DType::F32, 128, 128, 128), dum, dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 2u | (1u << 3)};
            pl.add_tpc(gdn.isa_pack(), tp, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("MME lu B128 x2 (F32, SRAMxSRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_lu(4, false), s0, s8, d_scratch.addr() + 8388608ull, 0, -1, 0u, 0);
            pl.add_mme(gdn.mme_lu(4, false), s0, s16, d_scratch.addr() + 16777216ull, 0, -1, 0u, -1);
        });
        bench_plan("TPC prep_qk (F32->HBM, grid=256)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tp = {
                t4(s0, DType::F32, 128, 128, 16, 4), t4(s4, DType::F32, 128, 128, 16, 4),
                dum, t3(s32, DType::F32, 128, 32, 4), dum, dum, dum, dum, dum,
                t4(d_scratch.addr() + 25165824ull, DType::F32, 128, 128, 32, 4),
                t4(d_scratch.addr() + 33554432ull, DType::F32, 128, 128, 32, 4),
                dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 2u | (2u << 3)};
            pl.add_tpc(gdn.isa_prep(), tp, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("TPC prep_qkd (F32->HBM, grid=384)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tp = {
                dum, dum, t4(s24, DType::F32, 128, 128, 16, 4), t3(s32, DType::F32, 128, 32, 4),
                dum, dum, dum, dum, dum, dum, dum,
                t4(d_scratch.addr() + 41943040ull, DType::F32, 128, 128, 32, 4),
                dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 4u, 2u | (3u << 3)};
            pl.add_tpc(gdn.isa_prep(), tp, sr, 384u, 24u, -1, 0u, -1);
        });
        bench_plan("MME ws B32 (F32, HBMxSRAM->SRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_ws(false), d_scratch.addr() + 16777216ull, s0, s4, 0, -1, 0u, -1);
        });
        bench_plan("MME kvn B32 (F32, HBMxSRAM->SRAM)", [&](DirectPlan& pl) {
            pl.add_mme(gdn.mme_kvn(false), d_scratch.addr() + 33554432ull, s0, s4, 0, -1, 0u, -1);
        });
        bench_plan("TPC comb v_new (grid=256, F32)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> tv = {
                t3(d_scratch.addr() + 8388608ull, DType::F32, 128, 128, 32), t3(s4, DType::F32, 128, 128, 32),
                dum, dum, dum, dum, dum, dum, dum, t3(s8, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 0u, 3u | (0u << 3)};
            pl.add_tpc(gdn.isa_comb(), tv, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("TPC comb S_update (grid=256, SRAM)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> ts = {
                dum, dum, t3(s0, DType::F32, 128, 128, 32), t3(s32, DType::F32, 128, 32, 4),
                t3(s4, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum,
                t3(s0, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 0u, 3u | (1u << 3)};
            pl.add_tpc(gdn.isa_comb(), ts, sr, 256u, 24u, -1, 0u, -1);
        });
        bench_plan("TPC comb out_norm (grid=256)", [&](DirectPlan& pl) {
            std::array<DirectTpcTensor, 16> to = {
                dum, dum, dum, dum, dum, t3(s0, DType::F32, 128, 128, 32), t3(s4, DType::F32, 128, 128, 32),
                t2(io.z_in, DType::BF16, 4096, 512), t1(io.norm_w, DType::F32, 128),
                dum, dum, t2(io.out_bf16, DType::BF16, 4096, 512), dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {eps_u, eps_u, 0u, 3u | (2u << 3)};
            pl.add_tpc(gdn.isa_comb(), to, sr, 256u, 24u, -1, 0u, -1);
        });

        std::printf("\nOVERALL: %s\n", all_pass ? "ALL PASS" : "SOME FAILED");
        if (!all_pass) return 1;
    }

    return 0;
}
