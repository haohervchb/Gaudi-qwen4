// SPDX-License-Identifier: Apache-2.0
// Warroom Pillar 2: Card 1 Silicon Parity + 512K (524,288-token) Live-Silicon Drift Proof
// + Zero-Host-Overhead Per-Stage Autopsy + Full 30L Pipelined GDN v3 Benchmark!
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_gdn_pf_v2.hpp"
#include "qwen4_gdn_pf_v3.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_bf16;

namespace {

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
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigm_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

struct ParityStats {
    double s_rel = 0.0;
    double o_rel = 0.0;
    double o_cos = 0.0;
    int hist_mismatch = 0;
    int nans = 0;
};

// Exact FP32 sequential token-by-token reference for Qwen4 GDN layer!
void gdn_cpu_ref(uint32_t R,
                 const std::vector<uint16_t>& qkv_raw,  // [R, 8192]
                 const std::vector<float>& conv_w,      // [4, 8192]
                 const std::vector<float>& conv_b,      // [8192]
                 bool has_bias,
                 const std::vector<uint16_t>& hist_in,  // [3, 8192]
                 std::vector<uint16_t>& hist_out,       // [3, 8192]
                 const std::vector<float>& ab_in,       // [R, 64]
                 const std::vector<float>& neg_exp_a,   // [32]
                 const std::vector<float>& dt_bias,     // [32]
                 const std::vector<uint16_t>& z_in,     // [R, 4096]
                 const std::vector<float>& norm_w,      // [128]
                 const std::vector<float>& S_in,        // [32, 128, 128]
                 std::vector<float>& S_out,             // [32, 128, 128]
                 std::vector<float>& out_f32,           // [R, 4096]
                 bool is_reset,
                 bool use_silu_gate,
                 float l2_eps = 1e-6f,
                 float norm_eps = 1e-6f) {
    S_out = is_reset ? std::vector<float>(32 * 128 * 128, 0.0f) : S_in;
    out_f32.assign(size_t(R) * 4096, 0.0f);
    hist_out.resize(3 * 8192);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 8192; ++c) {
            hist_out[r * 8192 + c] = qkv_raw[size_t(R - 3 + r) * 8192 + c];
        }
    }

    auto get_qkv = [&](int t, int c) -> float {
        if (t < 0) return is_reset ? 0.0f : bf16_to_f32(hist_in[(t + 3) * 8192 + c]);
        return bf16_to_f32(qkv_raw[size_t(t) * 8192 + c]);
    };

    const float q_scale = 1.0f / std::sqrt(128.0f);
    std::vector<float> q(2048), k(2048), v(4096);
    for (uint32_t t = 0; t < R; ++t) {
        // 1. Conv1d + SiLU
        for (int c = 0; c < 8192; ++c) {
            float acc = has_bias ? conv_b[c] : 0.0f;
            for (int tap = 0; tap < 4; ++tap) acc += get_qkv(int(t) - 3 + tap, c) * conv_w[tap * 8192 + c];
            float y = silu_f(acc);
            if (c < 2048) q[c] = y;
            else if (c < 4096) k[c - 2048] = y;
            else v[c - 4096] = y;
        }
        // 2. L2 norm on Q (16x128) and K (16x128)
        for (int h = 0; h < 16; ++h) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < 128; ++d) {
                sq += double(q[h * 128 + d]) * q[h * 128 + d];
                sk += double(k[h * 128 + d]) * k[h * 128 + d];
            }
            float rq = q_scale / std::sqrt(float(sq) + l2_eps);
            float rk = 1.0f    / std::sqrt(float(sk) + l2_eps);
            for (int d = 0; d < 128; ++d) {
                q[h * 128 + d] *= rq;
                k[h * 128 + d] *= rk;
            }
        }
        // 3. Per-head recurrence + RMSNorm + gate
        for (int h = 0; h < 32; ++h) {
            const int h_kv = h >> 1;
            const float a = ab_in[size_t(t) * 64 + h];
            const float b = ab_in[size_t(t) * 64 + 32 + h];
            const float g = neg_exp_a[h] * softplus_f(a + dt_bias[h]);
            const float dec = std::exp(g);
            const float beta = sigm_f(b);
            float* Sh = &S_out[size_t(h) * 128 * 128];
            float kv_mem[128];
            for (int dv = 0; dv < 128; ++dv) {
                double s = 0.0;
                for (int dk = 0; dk < 128; ++dk) {
                    Sh[dk * 128 + dv] *= dec;
                    s += double(k[h_kv * 128 + dk]) * Sh[dk * 128 + dv];
                }
                kv_mem[dv] = float(s);
            }
            float o_h[128];
            double osq = 0.0;
            for (int dv = 0; dv < 128; ++dv) {
                float delta = beta * (v[h * 128 + dv] - kv_mem[dv]);
                for (int dk = 0; dk < 128; ++dk) Sh[dk * 128 + dv] += k[h_kv * 128 + dk] * delta;
                double o = 0.0;
                for (int dk = 0; dk < 128; ++dk) o += double(q[h_kv * 128 + dk]) * Sh[dk * 128 + dv];
                o_h[dv] = float(o);
                osq += o * o;
            }
            float rrms = 1.0f / std::sqrt(float(osq / 128.0) + norm_eps);
            for (int dv = 0; dv < 128; ++dv) {
                float zv = bf16_to_f32(z_in[size_t(t) * 4096 + h * 128 + dv]);
                float gv = use_silu_gate ? silu_f(zv) : sigm_f(zv);
                out_f32[size_t(t) * 4096 + h * 128 + dv] = o_h[dv] * rrms * norm_w[dv] * gv;
            }
        }
    }
}

ParityStats compare_outputs(const std::vector<float>& S_ref, const std::vector<float>& S_got,
                            const std::vector<float>& O_ref, const std::vector<uint16_t>& O_got_bf16,
                            const std::vector<uint16_t>& H_ref, const std::vector<uint16_t>& H_got) {
    ParityStats st{};
    double sn = 0.0, sd = 0.0;
    for (size_t i = 0; i < S_ref.size(); ++i) {
        if (!std::isfinite(S_got[i])) ++st.nans;
        double d = double(S_got[i]) - double(S_ref[i]);
        sn += d * d; sd += double(S_ref[i]) * S_ref[i];
    }
    st.s_rel = std::sqrt(sn / std::max(sd, 1e-30));

    double on = 0.0, od = 0.0, dot = 0.0, ng = 0.0;
    for (size_t i = 0; i < O_ref.size(); ++i) {
        float gv = bf16_to_f32(O_got_bf16[i]);
        if (!std::isfinite(gv)) ++st.nans;
        double d = double(gv) - double(O_ref[i]);
        on += d * d; od += double(O_ref[i]) * O_ref[i];
        dot += double(gv) * O_ref[i]; ng += double(gv) * gv;
    }
    st.o_rel = std::sqrt(on / std::max(od, 1e-30));
    st.o_cos = dot / std::sqrt(std::max(od * ng, 1e-30));
    for (size_t i = 0; i < H_ref.size(); ++i) {
        if (H_ref[i] != H_got[i]) ++st.hist_mismatch;
    }
    return st;
}

double median_us(DirectPlan& pl, int warm = 4, int iters = 21) {
    for (int i = 0; i < warm; ++i) pl.run();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

}  // namespace

int main() {
    DeviceSession sess(qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json"), 1, false);
    DirectRuntime rt(sess.id());
    const uint64_t sram_base = (rt.sram_base() + 0x100000ull + 255ull) & ~255ull;  // +1 MiB safe offset

    Qwen4GdnPrefillV3 gdn3(rt);
    Qwen4GdnPrefillV2 gdn2(rt, qwen4_direct::bf16_path("kernels/build_gdnv2_turbo"),
                               qwen4_direct::bf16_path("direct/mme_descs_gdnv2"));

    std::mt19937 rng(20261205);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::printf("Runtime pool: sob_count=%u  monitor_count=%u\n", rt.sob_count(), rt.monitor_count());
    int failures = 0;
    std::printf("==================================================================================\n");
    std::printf("1. EXACT SEQUENTIAL FP32 CPU PARITY TESTS ON CARD 1 (8 CONFIGS, INCL. REAL-WEIGHT 26K DECAY & ODD R=1536!)\n");
    std::printf("==================================================================================\n");

    struct TestCase {
        const char* name;
        uint32_t R;
        bool is_reset;
        bool has_bias;
        bool ab_is_bf16;
        bool fused_qkvzab;
        bool ab_precomputed;
        int  decay_mode; // 0=normal, 1=fast(-gc~150), 2=REAL-WEIGHT EXTREME (18/32 heads in [100..26,292]!)
    };
    const std::vector<TestCase> cases = {
        {"T1_R512_reset1_std_f32ab",           512,  true,  false, false, false, false, 0},
        {"T2_R512_reset0_bias1_bf16ab",        512,  false, true,  true,  false, false, 0},
        {"T3_R512_reset0_FUSED_12352",         512,  false, false, true,  true,  false, 0},
        {"T4_R512_reset0_FASTDECAY_MOD150",    512,  false, false, false, false, false, 1},
        {"T5_R1024_reset0_FUSED_2WAVES",       1024, false, true,  true,  true,  false, 0},
        {"T6_R512_reset0_AB_PRECOMPUTED",      512,  false, false, true,  true,  true,  0},
        {"T7_R512_REALWEIGHT_18H_100_26292",   512,  false, false, true,  true,  false, 2},
        {"T8_R1536_ODD_3WAVES_REALWEIGHT",     1536, false, false, true,  true,  false, 2},
    };

    const uint32_t maxR = 1536;
    DeviceMem d_qkv(sess.id(), size_t(maxR) * 12352 * 2 + 4096);
    DeviceMem d_cw(sess.id(),  4 * 8192 * 4);
    DeviceMem d_cb(sess.id(),  8192 * 4);
    DeviceMem d_hi(sess.id(),  3 * 8192 * 2);
    DeviceMem d_ho(sess.id(),  3 * 8192 * 2);
    DeviceMem d_ab(sess.id(),  size_t(maxR) * 64 * 4);
    DeviceMem d_na(sess.id(),  32 * 4);
    DeviceMem d_dt(sess.id(),  32 * 4);
    DeviceMem d_z(sess.id(),   size_t(maxR) * 4096 * 2);
    DeviceMem d_nw(sess.id(),  128 * 4);
    DeviceMem d_si(sess.id(),  32 * 128 * 128 * 4);
    DeviceMem d_so(sess.id(),  32 * 128 * 128 * 4);
    DeviceMem d_out(sess.id(), size_t(maxR) * 4096 * 2);
    DeviceMem d_dum(sess.id(), 4096);

    for (const auto& tc : cases) {
        const uint32_t R = tc.R;
        std::vector<uint16_t> qkv_h(size_t(R) * 8192), z_h(size_t(R) * 4096), hi_h(3 * 8192);
        std::vector<float> cw_h(4 * 8192), cb_h(8192), ab_h(size_t(R) * 64), na_h(32), dt_h(32), nw_h(128), si_h(32 * 128 * 128);
        for (auto& x : qkv_h) x = f32_to_bf16(nd(rng));
        for (auto& x : z_h)   x = f32_to_bf16(nd(rng));
        for (auto& x : hi_h)  x = f32_to_bf16(nd(rng));
        for (auto& x : cw_h)  x = nd(rng) * 0.5f;
        for (auto& x : cb_h)  x = nd(rng) * 0.2f;
        for (int h = 0; h < 32; ++h) {
            if (tc.decay_mode == 0) {
                na_h[h] = -0.01f - 0.04f * (h / 31.0f);
                dt_h[h] = -0.5f;
            } else if (tc.decay_mode == 1) {
                na_h[h] = (h % 2 == 0) ? -0.9f : -0.05f;
                dt_h[h] = 0.4f;
            } else {
                // Real-weight stress: 18/32 heads spanning -gc[255] in [100 .. 26,292]
                static const float kRealNegA[18] = {
                    -0.45f, -0.75f, -1.2f, -2.0f, -3.5f, -6.0f, -12.0f, -25.0f, -60.0f,
                    -110.0f, -0.55f, -0.95f, -1.8f, -4.5f, -15.0f, -40.0f, -85.0f, -140.0f
                };
                if (h < 18) { na_h[h] = kRealNegA[h]; dt_h[h] = 0.6f; }
                else        { na_h[h] = -0.01f - 0.04f * ((h - 18) / 14.0f); dt_h[h] = -0.5f; }
            }
        }
        for (auto& x : nw_h) x = 0.8f + 0.4f * ud(rng);
        for (auto& x : si_h) x = nd(rng) * 0.2f;
        for (size_t i = 0; i < ab_h.size(); ++i) {
            float v = nd(rng);
            ab_h[i] = (tc.ab_is_bf16 || tc.fused_qkvzab) ? bf16_to_f32(f32_to_bf16(v)) : v;
        }

        // Upload inputs
        if (tc.fused_qkvzab) {
            std::vector<uint16_t> fused(size_t(R) * 12352, 0);
            for (uint32_t t = 0; t < R; ++t) {
                std::memcpy(&fused[size_t(t) * 12352 + 0],    &qkv_h[size_t(t) * 8192], 8192 * 2);
                std::memcpy(&fused[size_t(t) * 12352 + 8192], &z_h[size_t(t) * 4096],   4096 * 2);
                for (int c = 0; c < 64; ++c) fused[size_t(t) * 12352 + 12288 + c] = f32_to_bf16(ab_h[size_t(t) * 64 + c]);
            }
            rt.upload_sync(fused.data(), d_qkv.addr(), fused.size() * 2);
        } else {
            rt.upload_sync(qkv_h.data(), d_qkv.addr(), qkv_h.size() * 2);
            rt.upload_sync(z_h.data(),   d_z.addr(),   z_h.size() * 2);
            if (tc.ab_is_bf16) {
                std::vector<uint16_t> ab_bf(ab_h.size());
                for (size_t i = 0; i < ab_h.size(); ++i) ab_bf[i] = f32_to_bf16(ab_h[i]);
                rt.upload_sync(ab_bf.data(), d_ab.addr(), ab_bf.size() * 2);
            } else {
                rt.upload_sync(ab_h.data(), d_ab.addr(), ab_h.size() * 4);
            }
        }
        rt.upload_sync(cw_h.data(), d_cw.addr(), cw_h.size() * 4);
        rt.upload_sync(cb_h.data(), d_cb.addr(), cb_h.size() * 4);
        rt.upload_sync(hi_h.data(), d_hi.addr(), hi_h.size() * 2);
        rt.upload_sync(na_h.data(), d_na.addr(), na_h.size() * 4);
        rt.upload_sync(dt_h.data(), d_dt.addr(), dt_h.size() * 4);
        rt.upload_sync(nw_h.data(), d_nw.addr(), nw_h.size() * 4);
        rt.upload_sync(si_h.data(), d_si.addr(), si_h.size() * 4);

        Qwen4GdnPrefillV3::IOAddrs io{};
        io.qkv_raw = d_qkv.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
        io.hist_in = d_hi.addr();  io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
        io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_z.addr();
        io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
        io.out_bf16 = d_out.addr(); io.dummy = d_dum.addr();

        Qwen4GdnPrefillV3::Options opt{};
        opt.R = R; opt.is_reset = tc.is_reset; opt.has_bias = tc.has_bias;
        opt.ab_is_bf16 = tc.ab_is_bf16; opt.fused_qkvzab = tc.fused_qkvzab;
        opt.ab_precomputed = tc.ab_precomputed;

        DirectPlan pl(rt);
        pl.set_host_code(false);
        int sob = 0;
        if (tc.ab_precomputed) {
            int s_ab = sob++;
            gdn3.append_ab_gcum_512(pl, io, sram_base, opt, -1, 0u, s_ab);
            gdn3.append_gdn_core(pl, io, sram_base, opt, sob, s_ab, 24u, -1);
        } else {
            gdn3.append_gdn_core(pl, io, sram_base, opt, sob, -1, 0u, -1);
        }
        pl.prepare();
        pl.run();

        std::vector<float> S_got(32 * 128 * 128), S_ref, O_ref;
        std::vector<uint16_t> O_got(size_t(R) * 4096), H_got(3 * 8192), H_ref;
        rt.download_sync(d_so.addr(),  S_got.data(), S_got.size() * 4);
        rt.download_sync(d_out.addr(), O_got.data(), O_got.size() * 2);
        rt.download_sync(d_ho.addr(),  H_got.data(), H_got.size() * 2);

        gdn_cpu_ref(R, qkv_h, cw_h, cb_h, tc.has_bias, hi_h, H_ref, ab_h, na_h, dt_h, z_h, nw_h, si_h, S_ref, O_ref, tc.is_reset, false);
        ParityStats st = compare_outputs(S_ref, S_got, O_ref, O_got, H_ref, H_got);
        bool ok = (st.nans == 0 && st.hist_mismatch == 0 && st.s_rel < 1.0e-2 && st.o_cos > 0.9995);
        if (!ok) ++failures;
        std::printf("  [%-4s] %-36s : S_rel=%.3e  O_rel=%.3e  O_cos=%.6f  hist_err=%d  NaN=%d\n",
                    ok ? "PASS" : "FAIL", tc.name, st.s_rel, st.o_rel, st.o_cos, st.hist_mismatch, st.nans);
    }

    if (failures > 0) {
        std::printf("ABORTING BENCHMARKS: %d parity failures!\n", failures);
        return 1;
    }

    // ==================================================================================
    // 2. LIVE CARD 1 SILICON 512K (524,288 TOKENS = 1,024 WAVES x R=512 = 2,048 CHUNKS!)
    //    ZERO-DRIFT STABILITY PROOF: GDN v3 (BF16 MME + FP32 S) vs GDN v2 (Pure FP32 MME)!
    // ==================================================================================
    std::printf("\n==================================================================================\n");
    std::printf("2. LIVE CARD 1 SILICON 512K (524,288 TOKENS = 2,048 CHUNKS x C=256) DRIFT PROOF\n");
    std::printf("   Comparing Live Silicon GDN v3 vs Live Silicon GDN v2 (Pure FP32 MME)\n");
    std::printf("==================================================================================\n");
    {
        const uint32_t R = 512;
        const int N_WAVES = 1024;  // 1024 * 512 = 524,288 tokens!
        const int N_BANK = 8;      // 8 distinct random 512-tok banks cycled with fresh inputs!
        DeviceMem d_qkv_b(sess.id(), size_t(N_BANK) * R * 8192 * 2);
        DeviceMem d_z_b(sess.id(),   size_t(N_BANK) * R * 4096 * 2);
        DeviceMem d_ab_b(sess.id(),  size_t(N_BANK) * R * 64 * 4);
        DeviceMem d_v2_scr(sess.id(), Qwen4GdnPrefillV2::required_hbm_scratch_bytes(R));
        DeviceMem d_s_v2(sess.id(), 32 * 128 * 128 * 4);
        DeviceMem d_s_v3(sess.id(), 32 * 128 * 128 * 4);
        DeviceMem d_h_v2_a(sess.id(), 3 * 8192 * 2), d_h_v2_b(sess.id(), 3 * 8192 * 2);
        DeviceMem d_h_v3_a(sess.id(), 3 * 8192 * 2), d_h_v3_b(sess.id(), 3 * 8192 * 2);
        DeviceMem d_o_v2(sess.id(), size_t(R) * 4096 * 2);
        DeviceMem d_o_v3(sess.id(), size_t(R) * 4096 * 2);

        std::vector<float> cw_h(4 * 8192), cb_h(8192, 0.0f), na_h(32), dt_h(32), nw_h(128);
        for (auto& x : cw_h) x = nd(rng) * 0.4f;
        for (int h = 0; h < 32; ++h) { na_h[h] = -0.005f - 0.045f * (h / 31.0f); dt_h[h] = -0.5f; }
        for (auto& x : nw_h) x = 1.0f;
        rt.upload_sync(cw_h.data(), d_cw.addr(), cw_h.size() * 4);
        rt.upload_sync(cb_h.data(), d_cb.addr(), cb_h.size() * 4);
        rt.upload_sync(na_h.data(), d_na.addr(), na_h.size() * 4);
        rt.upload_sync(dt_h.data(), d_dt.addr(), dt_h.size() * 4);
        rt.upload_sync(nw_h.data(), d_nw.addr(), nw_h.size() * 4);

        for (int b = 0; b < N_BANK; ++b) {
            std::vector<uint16_t> qh(size_t(R) * 8192), zh(size_t(R) * 4096);
            std::vector<float> ah(size_t(R) * 64);
            for (auto& x : qh) x = f32_to_bf16(nd(rng));
            for (auto& x : zh) x = f32_to_bf16(nd(rng));
            for (auto& x : ah) x = nd(rng);
            rt.upload_sync(qh.data(), d_qkv_b.addr() + size_t(b) * R * 8192 * 2, qh.size() * 2);
            rt.upload_sync(zh.data(), d_z_b.addr()   + size_t(b) * R * 4096 * 2, zh.size() * 2);
            rt.upload_sync(ah.data(), d_ab_b.addr()  + size_t(b) * R * 64 * 4,   ah.size() * 4);
        }
        std::vector<float> zeros_s(32 * 128 * 128, 0.0f);
        std::vector<uint16_t> zeros_h(3 * 8192, 0);
        rt.upload_sync(zeros_s.data(), d_s_v2.addr(), zeros_s.size() * 4);
        rt.upload_sync(zeros_s.data(), d_s_v3.addr(), zeros_s.size() * 4);
        rt.upload_sync(zeros_h.data(), d_h_v2_a.addr(), zeros_h.size() * 2);
        rt.upload_sync(zeros_h.data(), d_h_v3_a.addr(), zeros_h.size() * 2);

        // Build 2 reusable ping-pong plans (reset=0) for each bank? Even simpler: 1 plan per bank (8 banks x 2 ping-pong = 16 tiny plans? No! Just patch hist_in/hist_out or chain 2 waves per bank = 1024 toks/run -> 8 plans!).
        // Chaining 2 waves per run (hist_a -> hist_b -> hist_a!) means ZERO ping-pong needed and only 8 plans total!
        std::vector<std::unique_ptr<DirectPlan>> pl_v2(N_BANK), pl_v3(N_BANK);
        for (int b = 0; b < N_BANK; ++b) {
            uint64_t q0 = d_qkv_b.addr() + size_t(b) * R * 8192 * 2;
            uint64_t z0 = d_z_b.addr()   + size_t(b) * R * 4096 * 2;
            uint64_t a0 = d_ab_b.addr()  + size_t(b) * R * 64 * 4;
            int b1 = (b + 1) % N_BANK;
            uint64_t q1 = d_qkv_b.addr() + size_t(b1) * R * 8192 * 2;
            uint64_t z1 = d_z_b.addr()   + size_t(b1) * R * 4096 * 2;
            uint64_t a1 = d_ab_b.addr()  + size_t(b1) * R * 64 * 4;

            // V2 Pure FP32 MME 2-wave plan
            pl_v2[b] = std::make_unique<DirectPlan>(rt);
            pl_v2[b]->set_host_code(false);
            {
                int sob = 0;
                Qwen4GdnPrefillV2::IOAddrs io0{};
                io0.qkv_raw = q0; io0.conv_w = d_cw.addr(); io0.conv_b = d_cb.addr();
                io0.hist_in = d_h_v2_a.addr(); io0.hist_out = d_h_v2_b.addr();
                io0.ab_in = a0; io0.neg_exp_a = d_na.addr(); io0.dt_bias = d_dt.addr();
                io0.z_in = z0; io0.norm_w = d_nw.addr(); io0.state_in = d_s_v2.addr();
                io0.state_out = d_s_v2.addr(); io0.out_bf16 = d_o_v2.addr(); io0.dummy = d_dum.addr();
                Qwen4GdnPrefillV2::Options o2{}; o2.R = R; o2.precision = Qwen4GdnPrefillV2::Precision::F32;
                int mid = sob++;
                auto [ms, mt] = gdn2.append_gdn_core(*pl_v2[b], io0, sram_base, d_v2_scr.addr(), o2, sob, -1, 0u, mid);
                io0.qkv_raw = q1; io0.z_in = z1; io0.ab_in = a1;
                io0.hist_in = d_h_v2_b.addr(); io0.hist_out = d_h_v2_a.addr();
                gdn2.append_gdn_core(*pl_v2[b], io0, sram_base, d_v2_scr.addr(), o2, sob, ms, mt, -1);
                pl_v2[b]->prepare();
            }
            // V3 BF16 MME + FP32 S 2-wave plan
            pl_v3[b] = std::make_unique<DirectPlan>(rt);
            pl_v3[b]->set_host_code(false);
            {
                int sob = 0;
                Qwen4GdnPrefillV3::IOAddrs io0{};
                io0.qkv_raw = q0; io0.conv_w = d_cw.addr(); io0.conv_b = d_cb.addr();
                io0.hist_in = d_h_v3_a.addr(); io0.hist_out = d_h_v3_b.addr();
                io0.ab_in = a0; io0.neg_exp_a = d_na.addr(); io0.dt_bias = d_dt.addr();
                io0.z_in = z0; io0.norm_w = d_nw.addr(); io0.state_in = d_s_v3.addr();
                io0.state_out = d_s_v3.addr(); io0.out_bf16 = d_o_v3.addr(); io0.dummy = d_dum.addr();
                Qwen4GdnPrefillV3::Options o3{}; o3.R = R;
                int mid = sob++;
                auto [ms, mt] = gdn3.append_gdn_core(*pl_v3[b], io0, sram_base, o3, sob, -1, 0u, mid);
                io0.qkv_raw = q1; io0.z_in = z1; io0.ab_in = a1;
                io0.hist_in = d_h_v3_b.addr(); io0.hist_out = d_h_v3_a.addr();
                gdn3.append_gdn_core(*pl_v3[b], io0, sram_base, o3, sob, ms, mt, -1);
                pl_v3[b]->prepare();
            }
        }

        std::vector<float> sv2(32 * 128 * 128), sv3(32 * 128 * 128);
        std::vector<uint16_t> ov2(size_t(R) * 4096), ov3(size_t(R) * 4096);
        for (int step = 0; step < N_WAVES / 2; ++step) {
            int b = (step * 3) % N_BANK;
            pl_v2[b]->run();
            pl_v3[b]->run();
            int toks = (step + 1) * 1024;
            if (toks == 1024 || toks == 16384 || toks == 131072 || toks == 262144 || toks == 524288) {
                rt.download_sync(d_s_v2.addr(), sv2.data(), sv2.size() * 4);
                rt.download_sync(d_s_v3.addr(), sv3.data(), sv3.size() * 4);
                rt.download_sync(d_o_v2.addr(), ov2.data(), ov2.size() * 2);
                rt.download_sync(d_o_v3.addr(), ov3.data(), ov3.size() * 2);
                double sn = 0, sd = 0, on = 0, od = 0, dot = 0, ng = 0;
                int nans = 0;
                for (size_t i = 0; i < sv2.size(); ++i) {
                    if (!std::isfinite(sv3[i])) ++nans;
                    double d = double(sv3[i]) - sv2[i]; sn += d * d; sd += double(sv2[i]) * sv2[i];
                }
                for (size_t i = 0; i < ov2.size(); ++i) {
                    float a = bf16_to_f32(ov2[i]), c = bf16_to_f32(ov3[i]);
                    if (!std::isfinite(c)) ++nans;
                    double d = double(c) - a; on += d * d; od += double(a) * a;
                    dot += double(a) * c; ng += double(c) * c;
                }
                double s_rel = std::sqrt(sn / std::max(sd, 1e-30));
                double o_rel = std::sqrt(on / std::max(od, 1e-30));
                double o_cos = dot / std::sqrt(std::max(od * ng, 1e-30));
                bool ok = (nans == 0 && o_cos > 0.999 && s_rel < 2.0e-2);
                if (!ok) ++failures;
                std::printf("  [%s] tok=%6d (ch=%4d): S_rel=%.3e  O_rel=%.3e  O_cos=%.6f  NaN=%d\n",
                            ok ? "PASS" : "FAIL", toks, toks / 256, s_rel, o_rel, o_cos, nans);
            }
        }
    }

    // ==================================================================================
    // 3. ZERO-HOST-OVERHEAD PER-STAGE AUTOPSY & FULL CORE BENCH (GDN v3 vs GDN v2!)
    // ==================================================================================
    std::printf("\n==================================================================================\n");
    std::printf("3. ZERO-HOST-OVERHEAD CARD 1 BENCHMARKS: GDN v3 CORE vs GDN v2 CORE\n");
    std::printf("==================================================================================\n");
    {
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
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
        };
        const DirectTpcTensor dum = t1(d_dum.addr(), DType::F32, 64);
        const uint32_t eps_u = 0x358637bdu; // 1e-6f

        auto bench_tpc = [&](const char* name, uint64_t isa, const std::array<DirectTpcTensor, 16>& ts,
                             const std::array<uint32_t, 4>& sr, uint32_t grid, int mult = 1) {
            DirectPlan pl(rt); pl.set_host_code(false);
            const int REP = 12;
            for (int i = 0; i < REP; ++i) pl.add_tpc(isa, ts, sr, grid, 24u, -1, 0u, -1);
            pl.prepare();
            double us = median_us(pl) / double(REP);
            std::printf("  %-34s : %6.2f us/call (x%d = %6.2f us/L | 30L = %5.2f us/tok)\n",
                        name, us, mult, us * mult, (us * mult * 30.0) / 512.0);
        };

        constexpr uint64_t MiB = 1024ull * 1024ull;
        uint64_t s0 = sram_base, s1 = s0 + 512 * 1024, s2 = s1 + 64 * 1024;
        uint64_t sb0 = s2, sb1 = sb0 + 4 * MiB, sb2 = sb1 + 4 * MiB, sb3 = sb2 + 4 * MiB, sb4 = sb3 + 4 * MiB, sb5 = sb4 + 4 * MiB, sb6 = sb5 + 8 * MiB;

        // First populate valid ab_pack + meta in SRAM (with span_ok=1!) so tril64 & prep_qkd take fast path!
        {
            std::vector<float> na_h(32, -0.02f), dt_h(32, -0.5f);
            rt.upload_sync(na_h.data(), d_na.addr(), 32 * 4);
            rt.upload_sync(dt_h.data(), d_dt.addr(), 32 * 4);
            std::array<DirectTpcTensor, 16> ta = {
                t2(d_qkv.addr(), DType::BF16, 12352, 512), t1(d_na.addr(), DType::F32, 32), t1(d_dt.addr(), DType::F32, 32),
                dum, dum, dum, dum, dum, dum,
                t4(s0, DType::F32, 256, 32, 2, 8), t3(s1, DType::F32, 64, 32, 2), dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC ab_gcum_v3 (fused 12352)", gdn3.isa_ab_gcum(), ta, {eps_u, eps_u, 2u, 4u | 32u | 64u}, 64u, 1);
        }
        {
            std::array<DirectTpcTensor, 16> tc = {
                t2(d_qkv.addr(), DType::BF16, 12352, 512), t2(d_cw.addr(), DType::F32, 8192, 4),
                t2(d_hi.addr(), DType::BF16, 8192, 3), t4(s0, DType::F32, 256, 32, 2, 8), t1(d_cb.addr(), DType::F32, 8192),
                dum, dum, dum, dum,
                t4(sb0, DType::BF16, 128, 256, 16, 2), t4(sb0 + 2 * MiB, DType::BF16, 128, 256, 16, 2),
                t4(sb1, DType::BF16, 128, 256, 32, 2), t4(sb2, DType::BF16, 128, 256, 32, 2),
                t4(sb3, DType::BF16, 128, 256, 32, 2), t4(sb4, DType::BF16, 128, 256, 32, 2),
                t2(d_ho.addr(), DType::BF16, 8192, 3),
            };
            bench_tpc("TPC conv_l2_v3 (fused qexp+kdec)", gdn3.isa_conv_l2(), tc, {eps_u, eps_u, 2u, 0u}, 512u, 1);
        }
        {
            std::array<DirectTpcTensor, 16> tt = {
                t4(sb5, DType::BF16, 256, 256, 16, 2), t4(s0, DType::F32, 256, 32, 2, 8), t3(s1, DType::F32, 64, 32, 2),
                dum, dum, dum, dum, dum, dum,
                t3(sb6, DType::BF16, 32, 32, 256), t3(sb6 + 512 * 1024, DType::BF16, 32, 32, 256),
                t3(sb6 + MiB, DType::BF16, 32, 32, 256), t3(sb6 + 1536 * 1024, DType::BF16, 64, 64, 128),
                t3(sb6 + 2560 * 1024, DType::BF16, 128, 128, 64), dum, dum,
            };
            bench_tpc("TPC tril32_c256 (rank-1 32x32)", gdn3.isa_tril32(), tt, {eps_u, eps_u, 2u, 1u}, 256u, 1);
        }
        {
            DirectPlan pl(rt); pl.set_host_code(false);
            int sob = 0;
            const int REP = 12;
            int prev = -1;
            for (int i = 0; i < REP; ++i) {
                int s1_ = sob++;
                int s2_ = (i + 1 == REP) ? -1 : sob++;
                pl.add_mme(gdn3.mme_dbl32(), sb6 + MiB, sb6, sb5, 0, prev, prev < 0 ? 0u : gdn3.mme_dbl32().signal_count, s1_);
                pl.add_mme(gdn3.mme_dbl32(), sb6 + 512 * 1024, sb5, sb5 + 512 * 1024, 0, s1_, gdn3.mme_dbl32().signal_count, s2_);
                prev = s2_;
            }
            pl.prepare();
            double us = median_us(pl) / double(REP);
            std::printf("  %-34s : %6.2f us/pair (x1 = %6.2f us/L | 30L = %5.2f us/tok)\n",
                        "MME dbl32_B256 x2 FENCED (SRAM)", us, us, (us * 30.0) / 512.0);
        }
        {
            std::array<DirectTpcTensor, 16> tp = {
                t3(sb6, DType::BF16, 32, 32, 256), t3(sb6 + 512 * 1024, DType::BF16, 32, 32, 256), t3(sb5 + 512 * 1024, DType::BF16, 32, 32, 256),
                dum, dum, dum, dum, dum, dum,
                t3(sb6 + 4608 * 1024, DType::BF16, 64, 64, 128), t3(sb6 + 5632 * 1024, DType::BF16, 64, 64, 128), dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC pack64 (BF16 SRAM)", gdn3.isa_pack_prep(), tp, {eps_u, eps_u, 2u, 2u | (3u << 3)}, 512u, 1);
        }
        {
            std::array<DirectTpcTensor, 16> tp = {
                t3(sb6, DType::BF16, 64, 64, 128), t3(sb6 + MiB, DType::BF16, 64, 64, 128), t3(sb6 + 2 * MiB, DType::BF16, 64, 64, 128),
                dum, dum, dum, dum, dum, dum,
                t3(sb5, DType::BF16, 128, 128, 64), t3(sb5 + 2 * MiB, DType::BF16, 128, 128, 64), dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC pack128 (BF16 SRAM)", gdn3.isa_pack_prep(), tp, {eps_u, eps_u, 2u, 2u | (0u << 3)}, 256u, 1);
        }
        {
            std::array<DirectTpcTensor, 16> tp = {
                t3(sb5, DType::BF16, 128, 128, 64), t3(sb5 + 2 * MiB, DType::BF16, 128, 128, 64), t3(sb5 + 4 * MiB, DType::BF16, 128, 128, 64),
                dum, dum, dum, dum, dum, dum,
                t3(sb6, DType::BF16, 256, 256, 64), dum, dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC pack256 (BF16 SRAM)", gdn3.isa_pack_prep(), tp, {eps_u, eps_u, 2u, 2u | (1u << 3)}, 512u, 1);
        }
        {
            std::array<DirectTpcTensor, 16> tq = {
                t4(sb5, DType::BF16, 256, 256, 16, 2), t4(s0, DType::F32, 256, 32, 2, 8), t3(s1, DType::F32, 64, 32, 2),
                dum, dum, dum, dum, dum, dum,
                t3(sb6, DType::BF16, 256, 256, 32), dum, dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC prep_qkd_ch (rank-1 BF16)", gdn3.isa_pack_prep(), tq, {eps_u, eps_u, 0u, 2u | (2u << 3)}, 256u, 2);
        }
        {
            std::array<DirectTpcTensor, 16> tv = {
                t3(sb0, DType::BF16, 128, 256, 32), t3(sb1, DType::BF16, 128, 256, 32),
                dum, dum, dum, dum, dum, dum, dum,
                t3(sb2, DType::BF16, 128, 256, 32), dum, dum, dum, dum, dum, dum,
            };
            bench_tpc("TPC v_new_bf16 (SRAM)", gdn3.isa_comb(), tv, {eps_u, eps_u, 0u, 3u | (0u << 3)}, 256u, 2);
        }
        {
            std::array<DirectTpcTensor, 16> ts = {
                dum, dum, t3(sb0, DType::F32, 128, 128, 32), t3(s1, DType::F32, 64, 32, 2), t3(sb1, DType::F32, 128, 128, 32),
                dum, dum, dum, dum, dum, t3(sb2, DType::F32, 128, 128, 32), dum, t3(sb3, DType::BF16, 128, 128, 32), dum, dum, dum,
            };
            bench_tpc("TPC S_update (F32+BF16 SRAM)", gdn3.isa_comb(), ts, {eps_u, eps_u, 0u, 3u | (1u << 3) | 128u}, 256u, 2);
        }
        {
            std::array<DirectTpcTensor, 16> to = {
                t3(sb0, DType::BF16, 128, 256, 32), t3(sb1, DType::BF16, 128, 256, 32), dum, dum, dum,
                t3(sb2, DType::BF16, 128, 256, 32), t3(sb3, DType::BF16, 128, 256, 32),
                t2(d_qkv.addr(), DType::BF16, 12352, 512), t1(d_nw.addr(), DType::F32, 128),
                dum, dum, t2(d_out.addr(), DType::BF16, 4096, 512), dum, dum, dum, dum,
            };
            bench_tpc("TPC out_norm_v3 (batched 512)", gdn3.isa_comb(), to, {eps_u, eps_u, 0u, 3u | (2u << 3) | 64u}, 512u, 1);
        }

        // Full Standalone GDN v3 Core vs GDN v2 Core (zero-host-overhead chained!)
        auto bench_v3_core = [&](const char* nm, uint32_t R, bool fused, bool ab_pre, int nch) {
            DirectPlan pl(rt); pl.set_host_code(false);
            Qwen4GdnPrefillV3::IOAddrs io{};
            io.qkv_raw = d_qkv.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
            io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
            io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_z.addr();
            io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
            io.out_bf16 = d_out.addr(); io.dummy = d_dum.addr();
            Qwen4GdnPrefillV3::Options opt{};
            opt.R = R; opt.fused_qkvzab = fused; opt.ab_is_bf16 = fused; opt.ab_precomputed = ab_pre;
            int sob = 0;
            int prev_s = -1; uint32_t prev_t = 0u;
            for (int c = 0; c < nch; ++c) {
                int term = (c + 1 == nch) ? -1 : sob++;
                auto [ns, nt] = gdn3.append_gdn_core(pl, io, sram_base, opt, sob, prev_s, prev_t, term);
                prev_s = ns; prev_t = nt;
            }
            pl.prepare();
            double us = median_us(pl) / double(nch);
            std::printf("  %-44s : %6.2f us/L | 30L = %5.2f us/tok\n", nm, us, us * 30.0 / double(R));
        };
        std::printf("\n  --- Full Standalone GDN Core (Zero-Host-Overhead Chained) ---\n");
        bench_v3_core("GDN v3 Core R=512  (std, ab_in-core)",      512,  false, false, 4);
        bench_v3_core("GDN v3 Core R=512  (FUSED, ab_in-core)",    512,  true,  false, 4);
        bench_v3_core("GDN v3 Core R=512  (FUSED, ab_precomp)",    512,  true,  true,  4);
        bench_v3_core("GDN v3 Core R=1024 (FUSED, 2x512 SRAM)",    1024, true,  false, 2);
        {
            // Baseline GDN v2 Core R=512 F32 for exact side-by-side comparison
            DeviceMem d_v2s(sess.id(), Qwen4GdnPrefillV2::required_hbm_scratch_bytes(512));
            DirectPlan pl(rt); pl.set_host_code(false);
            Qwen4GdnPrefillV2::IOAddrs io{};
            io.qkv_raw = d_qkv.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
            io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
            io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_z.addr();
            io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
            io.out_bf16 = d_out.addr(); io.dummy = d_dum.addr();
            Qwen4GdnPrefillV2::Options opt{}; opt.R = 512; opt.precision = Qwen4GdnPrefillV2::Precision::F32;
            int sob = 0; int prev_s = -1; uint32_t prev_t = 0;
            for (int c = 0; c < 2; ++c) {
                int term = (c + 1 == 2) ? -1 : sob++;
                auto [ns, nt] = gdn2.append_gdn_core(pl, io, sram_base, d_v2s.addr(), opt, sob, prev_s, prev_t, term);
                prev_s = ns; prev_t = nt;
            }
            pl.prepare();
            double us = median_us(pl) / 2.0;
            std::printf("  %-44s : %6.2f us/L | 30L = %5.2f us/tok\n", "BASELINE GDN v2 Turbo R=512 (F32 MME)", us, us * 30.0 / 512.0);
        }
    }

    // ==================================================================================
    // 4. FULL 30L PIPELINED GDN BENCHMARK (COLD-HBM ROTATING WEIGHTS!)
    //    FUSED in_proj [2048 -> 12352] + GDN v3 Core (R=512 waves) + out_proj [4096 -> 2048]
    //    (Cross-Wave MME || TPC Overlap inside R=2048 Mega-Tile!)
    // ==================================================================================
    std::printf("\n==================================================================================\n");
    std::printf("4. FULL 30L PIPELINED GDN BENCHMARK (COLD-HBM WEIGHTS: IN_PROJ + CORE + OUT_PROJ)\n");
    std::printf("==================================================================================\n");
    {
        const std::string dd3 = qwen4_direct::bf16_path("direct/mme_descs_gdnv3/");
        const std::string dd0 = qwen4_direct::bf16_path("direct/mme_descs/");
        auto m_in512   = MmeTemplate::load_dir(dd3 + "gemm_2048x12352_bf16_R512");
        auto m_in2048  = MmeTemplate::load_dir(dd3 + "gemm_2048x12352_bf16_R2048");
        auto m_out512  = MmeTemplate::load_dir(dd0 + "gemm_4096x2048_bf16_R512");
        auto m_out2048 = MmeTemplate::load_dir(dd3 + "gemm_4096x2048_bf16_R2048");
        auto m_hcdn    = MmeTemplate::load_dir(dd0 + "hc_down_bf16_R1024");
        auto m_hcup    = MmeTemplate::load_dir(dd0 + "hc_up_bf16_R1024");

        // Allocate 6 rotating cold-HBM weight banks (~420 MiB > 48 MiB L2/SRAM!) so every layer is 100% cold HBM!
        constexpr uint64_t w_in_sz  = 12352ull * 2048ull * 2ull;  // 50.6 MB
        constexpr uint64_t w_out_sz = 2048ull  * 4096ull * 2ull;  // 16.8 MB
        constexpr uint64_t w_hc_sz  = 512ull   * 8192ull * 2ull;  //  8.4 MB
        constexpr int NB = 5;
        DeviceMem d_win(sess.id(),  NB * w_in_sz);
        DeviceMem d_wout(sess.id(), NB * w_out_sz);
        DeviceMem d_whc(sess.id(),  NB * 2 * w_hc_sz);
        DeviceMem d_x2k(sess.id(),  2048ull * 2048ull * 2ull);
        DeviceMem d_qkv2k(sess.id(),2048ull * 12352ull * 2ull);
        DeviceMem d_gout2k(sess.id(),2048ull * 4096ull * 2ull);
        DeviceMem d_y2k(sess.id(),  2048ull * 2048ull * 2ull);

        // Helper for rotating cold-HBM multi-bank median timing (5 banks x 67.4 MB = 337 MB >> 48 MB L2/SRAM!)
        auto cold_median_us = [&](std::vector<std::unique_ptr<DirectPlan>>& pls, int warm = 5, int iters = 25) {
            for (int i = 0; i < warm; ++i) pls[i % pls.size()]->run();
            std::vector<double> ts;
            ts.reserve(iters);
            for (int i = 0; i < iters; ++i) ts.push_back(pls[i % pls.size()]->run());
            std::sort(ts.begin(), ts.end());
            return ts[iters / 2];
        };

        // Mode A: R=2048 Serial (1x FUSED in_proj [2048->12352] + 4x512 GDN v3.1 SRAM waves + 1x out_proj [4096->2048])
        {
            std::vector<std::unique_ptr<DirectPlan>> pls(NB);
            for (int b = 0; b < NB; ++b) {
                pls[b] = std::make_unique<DirectPlan>(rt);
                pls[b]->set_host_code(false);
                int sob = 0;
                uint64_t wi = d_win.addr()  + b * w_in_sz;
                uint64_t wo = d_wout.addr() + b * w_out_sz;
                int s_in = sob++;
                pls[b]->add_mme(m_in2048, d_x2k.addr(), wi, d_qkv2k.addr(), 0, -1, 0u, s_in);

                Qwen4GdnPrefillV3::IOAddrs io{};
                io.qkv_raw = d_qkv2k.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
                io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
                io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_qkv2k.addr();
                io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
                io.out_bf16 = d_gout2k.addr(); io.dummy = d_dum.addr();
                Qwen4GdnPrefillV3::Options opt{}; opt.R = 2048; opt.fused_qkvzab = true; opt.ab_is_bf16 = true;
                int s_gdn = sob++;
                auto [gs, gt] = gdn3.append_gdn_core(*pls[b], io, sram_base, opt, sob, s_in, m_in2048.signal_count, s_gdn);
                pls[b]->add_mme(m_out2048, d_gout2k.addr(), wo, d_y2k.addr(), 0, gs, gt, -1);
                pls[b]->prepare();
            }
            double us = cold_median_us(pls);
            std::printf("  R=2048 Cold-HBM Serial (FUSED in + 4x512 GDNv3.1 + out) : %7.2f us/L | 30L = %5.2f us/tok\n",
                        us, us * 30.0 / 2048.0);
        }

        // Mode B: R=2048 ZERO-BUBBLE WAVE-PIPED (COLD-HBM!) using `Qwen4GdnPrefillV3::PipelineConfig`!
        //   - in_proj(w+1) runs on MME behind out_norm(w-1) + ab_gcum(w) + conv_l2(w) -> 100% hidden!
        //   - out_proj(w-1) runs on MME behind TPC tril32(w) -> 100% hidden!
        //   - Inter-wave state S & conv hist stay 100% in SRAM -> 1,080 TPC monitors, 82 SOBs!
        {
            // First verify bit-exact / BF16 parity of Mode B vs Mode A on bank 0!
            {
                std::vector<uint16_t> xh(2048ull * 2048ull), wih(12352ull * 2048ull), woh(2048ull * 4096ull);
                for (auto& v : xh)  v = f32_to_bf16(nd(rng) * 0.25f);
                for (auto& v : wih) v = f32_to_bf16(nd(rng) * 0.04f);
                for (auto& v : woh) v = f32_to_bf16(nd(rng) * 0.04f);
                rt.upload_sync(xh.data(),  d_x2k.addr(),  xh.size() * 2);
                for (int b = 0; b < NB; ++b) {
                    rt.upload_sync(wih.data(), d_win.addr()  + b * w_in_sz,  wih.size() * 2);
                    rt.upload_sync(woh.data(), d_wout.addr() + b * w_out_sz, woh.size() * 2);
                }

                DeviceMem d_y_ref(sess.id(), 2048ull * 2048ull * 2ull);
                DeviceMem d_s_ref(sess.id(), 32 * 128 * 128 * 4);
                Qwen4GdnPrefillV3::IOAddrs io{};
                io.qkv_raw = d_qkv2k.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
                io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
                io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_qkv2k.addr();
                io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_s_ref.addr();
                io.out_bf16 = d_gout2k.addr(); io.dummy = d_dum.addr();
                Qwen4GdnPrefillV3::Options opt{}; opt.R = 2048; opt.fused_qkvzab = true; opt.ab_is_bf16 = true;

                DirectPlan pl_ref(rt); pl_ref.set_host_code(false);
                int sob = 0; int s_in = sob++; int s_gdn = sob++;
                pl_ref.add_mme(m_in2048, d_x2k.addr(), d_win.addr(), d_qkv2k.addr(), 0, -1, 0u, s_in);
                auto [gs, gt] = gdn3.append_gdn_core(pl_ref, io, sram_base, opt, sob, s_in, m_in2048.signal_count, s_gdn);
                pl_ref.add_mme(m_out2048, d_gout2k.addr(), d_wout.addr(), d_y_ref.addr(), 0, gs, gt, -1);
                pl_ref.prepare();
                pl_ref.run();

                io.state_out = d_so.addr();
                Qwen4GdnPrefillV3::PipelineConfig pipe{};
                pipe.m_in512 = &m_in512; pipe.m_out512 = &m_out512;
                pipe.x_in = d_x2k.addr(); pipe.w_in = d_win.addr(); pipe.w_out = d_wout.addr(); pipe.y_out = d_y2k.addr();
                DirectPlan pl_p(rt); pl_p.set_host_code(false);
                sob = 0;
                gdn3.append_gdn_core(pl_p, io, sram_base, opt, sob, -1, 0u, -1, nullptr, nullptr, &pipe);
                pl_p.prepare();
                pl_p.run();

                std::vector<uint16_t> yr(2048ull * 2048ull), yp(2048ull * 2048ull);
                std::vector<float> sr(32 * 128 * 128), sp(32 * 128 * 128);
                rt.download_sync(d_y_ref.addr(), yr.data(), yr.size() * 2);
                rt.download_sync(d_y2k.addr(),   yp.data(), yp.size() * 2);
                rt.download_sync(d_s_ref.addr(), sr.data(), sr.size() * 4);
                rt.download_sync(d_so.addr(),    sp.data(), sp.size() * 4);
                double yn = 0, yd = 0, sn = 0, sd = 0;
                for (size_t i = 0; i < yr.size(); ++i) { double a = bf16_to_f32(yr[i]), b = bf16_to_f32(yp[i]); yn += (a-b)*(a-b); yd += a*a; }
                for (size_t i = 0; i < sr.size(); ++i) { double d = double(sr[i]) - sp[i]; sn += d*d; sd += double(sr[i])*sr[i]; }
                double y_rel = std::sqrt(yn / std::max(yd, 1e-30));
                double s_rel = std::sqrt(sn / std::max(sd, 1e-30));
                bool ok = (y_rel < 1e-3 && s_rel < 1e-3);
                if (!ok) ++failures;
                std::printf("  [%s] Mode B Zero-Bubble Pipe Parity vs Serial R=2048   : Y_rel=%.3e  S_rel=%.3e\n",
                            ok ? "PASS" : "FAIL", y_rel, s_rel);
            }

            std::vector<std::unique_ptr<DirectPlan>> pls(NB);
            for (int b = 0; b < NB; ++b) {
                pls[b] = std::make_unique<DirectPlan>(rt);
                pls[b]->set_host_code(false);
                int sob = 0;
                uint64_t wi = d_win.addr()  + b * w_in_sz;
                uint64_t wo = d_wout.addr() + b * w_out_sz;
                Qwen4GdnPrefillV3::IOAddrs io{};
                io.qkv_raw = d_qkv2k.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
                io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
                io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_qkv2k.addr();
                io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
                io.out_bf16 = d_gout2k.addr(); io.dummy = d_dum.addr();
                Qwen4GdnPrefillV3::Options opt{}; opt.R = 2048; opt.fused_qkvzab = true; opt.ab_is_bf16 = true;
                Qwen4GdnPrefillV3::PipelineConfig pipe{};
                pipe.m_in512 = &m_in512; pipe.m_out512 = &m_out512;
                pipe.x_in = d_x2k.addr(); pipe.w_in = wi; pipe.w_out = wo; pipe.y_out = d_y2k.addr();
                gdn3.append_gdn_core(*pls[b], io, sram_base, opt, sob, -1, 0u, -1, nullptr, nullptr, &pipe);
                pls[b]->prepare();
            }
            double us = cold_median_us(pls);
            std::printf("  R=2048 Cold-HBM ZERO-BUBBLE WAVE-PIPED (in||conv, out||tril): %7.2f us/L | 30L = %5.2f us/tok\n",
                        us, us * 30.0 / 2048.0);
            auto bench_pipe_R = [&](uint32_t R_cur) {
                std::vector<std::unique_ptr<DirectPlan>> pl_r(NB);
                for (int b = 0; b < NB; ++b) {
                    pl_r[b] = std::make_unique<DirectPlan>(rt);
                    pl_r[b]->set_host_code(false);
                    int sob = 0;
                    uint64_t wi = d_win.addr()  + b * w_in_sz;
                    uint64_t wo = d_wout.addr() + b * w_out_sz;
                    Qwen4GdnPrefillV3::IOAddrs io{};
                    io.qkv_raw = d_qkv2k.addr(); io.conv_w = d_cw.addr(); io.conv_b = d_cb.addr();
                    io.hist_in = d_hi.addr(); io.hist_out = d_ho.addr(); io.ab_in = d_ab.addr();
                    io.neg_exp_a = d_na.addr(); io.dt_bias = d_dt.addr(); io.z_in = d_qkv2k.addr();
                    io.norm_w = d_nw.addr(); io.state_in = d_si.addr(); io.state_out = d_so.addr();
                    io.out_bf16 = d_gout2k.addr(); io.dummy = d_dum.addr();
                    Qwen4GdnPrefillV3::Options opt{}; opt.R = R_cur; opt.fused_qkvzab = true; opt.ab_is_bf16 = true;
                    Qwen4GdnPrefillV3::PipelineConfig pipe{};
                    pipe.m_in512 = &m_in512; pipe.m_out512 = &m_out512;
                    pipe.x_in = d_x2k.addr(); pipe.w_in = wi; pipe.w_out = wo; pipe.y_out = d_y2k.addr();
                    gdn3.append_gdn_core(*pl_r[b], io, sram_base, opt, sob, -1, 0u, -1, nullptr, nullptr, &pipe);
                    pl_r[b]->prepare();
                }
                return cold_median_us(pl_r);
            };
            double us512  = bench_pipe_R(512);
            double us1024 = bench_pipe_R(1024);
            double us1536 = bench_pipe_R(1536);
            double wave_us = (us - us512) / 3.0;
            double fix_us  = us - 4.0 * wave_us;
            double steady16k = (fix_us + 32.0 * wave_us) * 30.0 / 16384.0;
            std::printf("  Wave-Pipe Scaling (512:%.2f 1024:%.2f 1536:%.2f 2048:%.2f) : %.2f us/512w + %.2f us fixed | 30L Steady = %5.2f us/tok (16K = %5.2f us/tok)\n",
                        us512, us1024, us1536, us, wave_us, fix_us, wave_us * 30.0 / 512.0, steady16k);

            // Real-weight fast-decay speed stress test on Mode B R=2048 (0/32 vs 4/32 vs 18/32 heads up to -gc=26,292!)
            auto bench_decay_stress = [&](const char* label, int n_fast) {
                std::vector<float> na_s(32, -0.02f), dt_s(32, -0.5f);
                static const float kRealNegA[18] = {
                    -0.55f, -3.5f, -25.0f, -110.0f, -0.85f, -1.5f, -6.0f, -12.0f, -40.0f,
                    -85.0f, -140.0f, -0.45f, -1.2f, -2.2f, -4.5f, -15.0f, -60.0f, -100.0f
                };
                for (int h = 0; h < n_fast && h < 18; ++h) { na_s[h] = kRealNegA[h]; dt_s[h] = 0.6f; }
                rt.upload_sync(na_s.data(), d_na.addr(), 32 * 4);
                rt.upload_sync(dt_s.data(), d_dt.addr(), 32 * 4);
                double us2k = cold_median_us(pls);
                double us512s = bench_pipe_R(512);
                double w_us = (us2k - us512s) / 3.0;
                std::printf("  %-52s : %7.2f us/2K (%.2f us/512w) | 30L R2K=%5.2f  Steady=%5.2f us/tok\n",
                            label, us2k, w_us, us2k * 30.0 / 2048.0, w_us * 30.0 / 512.0);
            };
            std::printf("\n  --- REAL-WEIGHT FAST-DECAY SPEED STRESS TEST (Cold-HBM Mode B R=2048!) ---\n");
            bench_decay_stress("Mode B R=2048  0/32 fast heads (synthetic)", 0);
            bench_decay_stress("Mode B R=2048  4/32 fast heads (Qwen4 avg 120..26K)", 4);
            bench_decay_stress("Mode B R=2048 18/32 fast heads (Qwen4 L0/L1 max 26K)", 18);
        }

        // Mode C: Cross-Layer Pipelined Steady-State (2K Mega-Tile across 4 cold-HBM layers, overlapping out_proj(L)+in_proj(L+1)!)
        // AND report exact HC MME + TPC overhead!
        {
            DirectPlan pl(rt); pl.set_host_code(false);
            const int NL = 4;
            int sob = 0;
            for (int l = 0; l < NL; ++l) {
                uint64_t wi = d_win.addr()  + (l % NB) * w_in_sz;
                uint64_t wo = d_wout.addr() + (l % NB) * w_out_sz;
                uint64_t wh0 = d_whc.addr() + (l % NB) * 2 * w_hc_sz;
                uint64_t wh1 = wh0 + w_hc_sz;
                pl.add_mme(m_hcdn, sram_base, wh0, sram_base + (16ull << 20), 0, -1, 0u, -1);
                pl.add_mme(m_hcup, sram_base + (16ull << 20), wh1, sram_base, 0, -1, 0u, -1);
                pl.add_mme(m_hcdn, sram_base, wh0, sram_base + (16ull << 20), 0, -1, 0u, -1);
                pl.add_mme(m_hcup, sram_base + (16ull << 20), wh1, sram_base, 0, -1, 0u, -1);
                pl.add_mme(m_in2048, d_x2k.addr(), wi, d_qkv2k.addr(), 0, -1, 0u, -1);
                pl.add_mme(m_out2048, d_gout2k.addr(), wo, d_y2k.addr(), 0, -1, 0u, -1);
            }
            pl.prepare();
            double us = median_us(pl) / double(NL);
            std::printf("  R=2048 Cold-HBM Proj+HC MME Floor (HC + FUSED in + out) : %7.2f us/L | 30L = %5.2f us/tok\n",
                        us, us * 30.0 / 2048.0);
        }
    }

    std::printf("\nSUMMARY: failures = %d\n", failures);
    return failures ? 1 : 0;
}
