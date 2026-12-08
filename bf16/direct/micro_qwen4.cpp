// SPDX-License-Identifier: Apache-2.0
// Fast 0.3s-startup Gaudi2 Card 4 Micro-Profiler for Qwen4-35B-A3B BF16 Direct-SCAL kernels & MME templates.
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

DirectTpcTensor t1(uint64_t a, DType dt, uint32_t d0) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; t.strides[0] = 1; return t;
}
DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2;
    t.sizes[0] = d0; t.sizes[1] = d1; t.strides[0] = 1; t.strides[1] = d0; return t;
}
DirectTpcTensor t3(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    t.strides[0] = 1; t.strides[1] = d0; t.strides[2] = d0 * d1; return t;
}
DirectTpcTensor t4_co(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t nc, uint32_t H) {
    DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = nc; t.sizes[3] = H; t.sizes[4] = 1;
    t.strides[0] = 1; t.strides[1] = d0; t.strides[2] = H * d1 * d0; t.strides[3] = d1 * d0; return t;
}
uint32_t f32_bits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

double bench_plan(DirectPlan& pl, int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) pl.run();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) pl.run();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    return us;
}

}  // namespace

int main() {
    assert_allowed_module_id(4);
    ModuleFileLock lock(4);

    DeviceSession sess(qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json"), 4, false);
    DirectRuntime rt(sess.id());

    const std::string kdir = qwen4_direct::bf16_path("kernels/build/");
    const std::string mdir = qwen4_direct::bf16_path("direct/mme_descs/");

    auto load_isa = [&](const char* f) { return rt.load_tpc_elf(kdir + f); };
    auto load_mme = [&](const char* n) { return MmeTemplate::load_dir(mdir + n); };

    const uint64_t isa_gdn_l2   = load_isa("qwen4_gdn_pf_l2.o");
    const uint64_t isa_gdn_tril = load_isa("qwen4_gdn_pf_tril.o");
    const uint64_t isa_gdn_prep = load_isa("qwen4_gdn_pf_prep.o");
    const uint64_t isa_gdn_comb = load_isa("qwen4_gdn_pf_comb.o");
    const uint64_t isa_gdn_conv = load_isa("qwen4_gdn_conv.o");
    const uint64_t isa_gdn_dec  = load_isa("qwen4_gdn_decode.o");
    const uint64_t isa_moe_rt   = load_isa("qwen4_moe_route.o");
    const uint64_t isa_moe_ex   = load_isa("qwen4_moe_exec.o");
    const uint64_t isa_moe_bat  = load_isa("qwen4_moe_batched.o");
    const uint64_t isa_hc_ne    = load_isa("qwen4_hc_norm_elem.o");
    const uint64_t isa_hc_col   = load_isa("qwen4_hc_collapse.o");
    const uint64_t isa_gqa_sm   = load_isa("qwen4_gqa_pf_softmax.o");
    const uint64_t isa_gqa_pv   = load_isa("qwen4_gqa_pf_pv_d256.o");
    const uint64_t isa_qsa_topk = load_isa("qwen4_qsa_topk.o");
    const uint64_t isa_gqa_dir  = load_isa("qwen4_gqa_dec_direct.o");

    DeviceMem arena(sess.id(), 512ull << 20);  // 512 MiB zeroed HBM
    {
        std::vector<uint8_t> z(16ull << 20, 0);
        for (uint64_t off = 0; off < (256ull << 20); off += z.size()) {
            rt.upload_sync(z.data(), arena.addr() + off, z.size());
        }
    }
    const uint64_t base = arena.addr();
    const uint64_t sram = rt.sram_base();
    const uint64_t A0 = base + (0ull << 20);
    const uint64_t A1 = base + (32ull << 20);
    const uint64_t A2 = base + (64ull << 20);
    const uint64_t A3 = base + (96ull << 20);
    const uint64_t A4 = base + (128ull << 20);
    const uint64_t A5 = base + (160ull << 20);
    const uint64_t A6 = base + (192ull << 20);
    const uint64_t A7 = base + (224ull << 20);
    const uint64_t dum = base + (250ull << 20);
    const uint32_t eps_u = f32_bits(1e-6f);

    const bool sprint_only = (std::getenv("QWEN4_MICRO_SPRINT") != nullptr);
    if (!sprint_only) {
    std::printf("=== [1] GDN 512-tok (nc=8) Component Breakdown (us per 512-tok tile, x120 = T=2048 total ms) ===\n");
    {
        // MME shapes: F32 vs BF16
        for (const char* nm : {
            "gdn_kkt_bf16_f32_B128", "gdn_kkt_f32_B128",
            "gdn_lu_f32_B256", "gdn_lu_bf16_f32_B256",
            "gdn_ws_f32_B32", "gdn_ws_bf16_f32_B32",
            "gdn_lu_f32_B32", "gdn_lu_bf16_f32_B32",
            "gdn_kvn_f32_B32", "gdn_kvn_bf16_f32_B32",
            "gemm_2048x8192_bf16_R512", "gemm_2048x4096_bf16_R512", "gemm_4096x2048_bf16_R512",
            "hc_down_bf16_R512", "hc_up_bf16_R512"
        }) {
            auto tm = load_mme(nm);
            DirectPlan pl(rt); pl.set_host_code(true);
            pl.add_mme(tm, A0, A1, A2, 0, -1, 0, -1);
            pl.prepare();
            double us = bench_plan(pl);
            std::printf("  MME %-28s (descs=%zu, sig=%u): %7.1f us  (x120=%.1f ms)\n",
                        nm, tm.descs.size(), tm.signal_count, us, us * 0.12);
        }

        // GDN TPC kernels (nc=8 -> 256 items)
        {
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 14> tl = {
                t2(A0, DType::BF16, 8192, 512), t2(A1, DType::F32, 32, 512), t2(A2, DType::F32, 32, 512),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t4_co(A3, DType::BF16, 128, 64, 8, 16), t4_co(A4, DType::BF16, 128, 64, 8, 16),
                t3(A5, DType::F32, 64, 8, 32), t4_co(A6, DType::F32, 128, 64, 8, 32), t4_co(A7, DType::F32, 128, 64, 8, 32)
            };
            std::array<uint32_t, 4> sl = {eps_u, eps_u, 0u, 0u};
            pl.add_tpc(isa_gdn_l2, tl, sl, 256, 24, -1, 0, -1);
            pl.prepare();
            double us = bench_plan(pl);
            std::printf("  TPC gdn_pf_l2   (nc=8, 256 items): %7.1f us  (x120=%.1f ms)\n", us, us * 0.12);
        }
        {
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 14> tt = {
                t4_co(A0, DType::F32, 64, 64, 8, 16), t3(A1, DType::F32, 64, 8, 32), t2(A2, DType::F32, 32, 512),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t4_co(A3, DType::F32, 64, 64, 8, 32),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> st = {eps_u, eps_u, 0u, 1u | 8u};
            pl.add_tpc(isa_gdn_tril, tt, st, 256, 24, -1, 0, -1);
            pl.prepare();
            double us = bench_plan(pl);
            std::printf("  TPC gdn_pf_tril (nc=8, 256 items): %7.1f us  (x120=%.1f ms)\n", us, us * 0.12);
        }
        {
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 14> tp = {
                t4_co(A0, DType::BF16, 128, 64, 8, 16), t4_co(A1, DType::BF16, 128, 64, 8, 16),
                t4_co(A2, DType::F32, 64, 64, 8, 16), t3(A3, DType::F32, 64, 8, 32),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t4_co(A4, DType::F32, 128, 64, 8, 32), t4_co(A5, DType::F32, 128, 64, 8, 32), t4_co(A6, DType::F32, 64, 64, 8, 32),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> sp = {eps_u, eps_u, 0u, 2u};
            pl.add_tpc(isa_gdn_prep, tp, sp, 256, 24, -1, 0, -1);
            pl.prepare();
            double us = bench_plan(pl);
            std::printf("  TPC gdn_pf_prep (nc=8, 256 items): %7.1f us  (x120=%.1f ms)\n", us, us * 0.12);
        }
        {
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 14> tc = {
                t4_co(A0, DType::F32, 128, 64, 8, 32), t3(sram, DType::F32, 128, 64, 32),
                t3(A1, DType::F32, 128, 128, 32), t3(A2, DType::F32, 64, 8, 32),
                t3(sram + (2ull<<20), DType::F32, 128, 128, 32),
                t3(sram + (4ull<<20), DType::F32, 128, 64, 32),
                t3(sram + (6ull<<20), DType::F32, 128, 64, 32),
                t2(A3, DType::BF16, 4096, 512), t1(A4, DType::F32, 128),
                t3(sram + (8ull<<20), DType::F32, 128, 64, 32),
                t3(A1, DType::F32, 128, 128, 32), t2(A5, DType::BF16, 4096, 512),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> s1 = {eps_u, eps_u, 0u, 3u | (1u << 3)};
            pl.add_tpc(isa_gdn_comb, tc, s1, 32, 24, -1, 0, -1);
            pl.prepare();
            double u1 = bench_plan(pl);

            DirectPlan pl2(rt); pl2.set_host_code(true);
            std::array<uint32_t, 4> s2 = {eps_u, eps_u, 0u, 3u | (2u << 3)};
            pl2.add_tpc(isa_gdn_comb, tc, s2, 32, 24, -1, 0, -1);
            pl2.prepare();
            double u2 = bench_plan(pl2);
            std::printf("  TPC gdn_pf_comb sub1(vnew)=%5.1f us, sub2(state+out)=%5.1f us  (8x=%.1f us, x120=%.1f ms)\n",
                        u1, u2, 8.0 * (u1 + u2), 8.0 * (u1 + u2) * 0.12);
        }
        {
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 6> tc = {
                t2(A0, DType::BF16, 8192, 512), t2(A1, DType::F32, 8192, 4), t2(A2, DType::BF16, 8192, 3),
                t1(dum, DType::F32, 64), t2(A3, DType::BF16, 8192, 512), t2(A2, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> sc = {512u, 0u};
            pl.add_tpc(isa_gdn_conv, tc, sc, 64, 24, -1, 0, -1);
            pl.prepare();
            double us = bench_plan(pl);
            std::printf("  TPC gdn_conv (R=512, 64 items)  : %7.1f us  (x120=%.1f ms)\n", us, us * 0.12);
        }
        // Test SRAM-resident gdn_pf_l2 (A0/A1/A2/outputs in SRAM!) and gdn_pf_tril in SRAM!
        {
            const uint64_t s_qkv  = sram;
            const uint64_t s_g    = s_qkv  + (8ull << 20);
            const uint64_t s_b    = s_g    + (1ull << 20);
            const uint64_t s_qs   = s_b    + (1ull << 20);
            const uint64_t s_kn   = s_qs   + (2ull << 20);
            const uint64_t s_gc   = s_kn   + (2ull << 20);
            const uint64_t s_vb   = s_gc   + (1ull << 20);
            const uint64_t s_kbe  = s_vb   + (8ull << 20);
            const uint64_t s_linv = s_kbe  + (8ull << 20);
            DirectPlan pl(rt); pl.set_host_code(true);
            std::array<DirectTpcTensor, 14> tl = {
                t2(s_qkv, DType::BF16, 8192, 512), t2(s_g, DType::F32, 32, 512), t2(s_b, DType::F32, 32, 512),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t4_co(s_qs, DType::BF16, 128, 64, 8, 16), t4_co(s_kn, DType::BF16, 128, 64, 8, 16),
                t3(s_gc, DType::F32, 64, 8, 32), t4_co(s_vb, DType::F32, 128, 64, 8, 32), t4_co(s_kbe, DType::F32, 128, 64, 8, 32)
            };
            std::array<uint32_t, 4> sl = {eps_u, eps_u, 0u, 0u};
            pl.add_tpc(isa_gdn_l2, tl, sl, 256, 24, -1, 0, -1);
            pl.prepare();
            double us_l2s = bench_plan(pl);

            DirectPlan pl2(rt); pl2.set_host_code(true);
            std::array<DirectTpcTensor, 14> tt = {
                t4_co(s_qs, DType::F32, 64, 64, 8, 16), t3(s_gc, DType::F32, 64, 8, 32), t2(s_b, DType::F32, 32, 512),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t4_co(s_linv, DType::F32, 64, 64, 8, 32),
                t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> st = {eps_u, eps_u, 0u, 1u | 8u};
            pl2.add_tpc(isa_gdn_tril, tt, st, 256, 24, -1, 0, -1);
            pl2.prepare();
            double us_trs = bench_plan(pl2);

            DirectPlan pl3(rt); pl3.set_host_code(true);
            std::array<DirectTpcTensor, 6> tc = {
                t2(s_qkv, DType::BF16, 8192, 512), t2(A1, DType::F32, 8192, 4), t2(A2, DType::BF16, 8192, 3),
                t1(dum, DType::F32, 64), t2(s_vb, DType::BF16, 8192, 512), t2(A2, DType::BF16, 8192, 3)
            };
            std::array<uint32_t, 2> sc = {512u, 0u};
            pl3.add_tpc(isa_gdn_conv, tc, sc, 64, 24, -1, 0, -1);
            pl3.prepare();
            double us_cs = bench_plan(pl3);
            std::printf("  SRAM-test: l2=%6.1f us (x120=%.1f ms) | tril=%6.1f us (x120=%.1f ms) | conv=%6.1f us (x120=%.1f ms)\n",
                        us_l2s, us_l2s * 0.12, us_trs, us_trs * 0.12, us_cs, us_cs * 0.12);
        }
    }

    std::printf("\n=== [2] MoE 16-Expert Stage Breakdown (cap=64 & cap=128, us for 16 experts, x16 = 256 experts) ===\n");
    {
        // Populate valid bin_meta for 16 bins (cnt = cap, tok_id = (b*17 + m) % 4096)
        for (uint32_t cap : {32u, 64u, 128u}) {
            std::vector<int32_t> bm(16u * (2u + cap), 0);
            std::vector<float> bw(16u * cap, 0.125f);
            for (uint32_t b = 0; b < 16u; ++b) {
                bm[b * (2u + cap) + 0] = int32_t(b);
                bm[b * (2u + cap) + 1] = int32_t(cap);
                for (uint32_t m = 0; m < cap; ++m) bm[b * (2u + cap) + 2 + m] = int32_t((b * 131 + m) % 4096);
            }
            rt.upload_sync(bm.data(), A6, bm.size() * 4);
            rt.upload_sync(bw.data(), A7, bw.size() * 4);

            auto m_gu = load_mme(("gemm_2048x1024_bf16_R" + std::to_string(cap)).c_str());
            auto m_dn = load_mme(("gemm_512x2048_bf16_R" + std::to_string(cap)).c_str());

            // 16x MME gu solo vs pair
            DirectPlan p_gu(rt), p_gu_p(rt), p_dn(rt), p_dn_p(rt), p_ga(rt), p_sw(rt), p_sc_ser(rt), p_sc_fifo(rt);
            for (auto* p : {&p_gu, &p_gu_p, &p_dn, &p_dn_p, &p_ga, &p_sw, &p_sc_ser, &p_sc_fifo}) p->set_host_code(true);
            for (int i = 0; i < 16; ++i) {
                uint64_t wgu = A1 + uint64_t(i) * 4194304ull;
                uint64_t wdn = A2 + uint64_t(i) * 2097152ull;
                p_gu.add_mme(m_gu, sram, wgu, sram + (4ull<<20), 0, -1, 0, -1);
                p_dn.add_mme(m_dn, sram, wdn, sram + (4ull<<20), 0, -1, 0, -1);
            }
            for (int p = 0; p < 8; ++p) {
                p_gu_p.add_mme_pair(m_gu, sram, A1 + uint64_t(2*p)*4194304ull, sram + (4ull<<20),
                                          sram, A1 + uint64_t(2*p+1)*4194304ull, sram + (6ull<<20), -1, 0, -1);
                p_dn_p.add_mme_pair(m_dn, sram, A2 + uint64_t(2*p)*2097152ull, sram + (4ull<<20),
                                          sram, A2 + uint64_t(2*p+1)*2097152ull, sram + (6ull<<20), -1, 0, -1);
            }
            for (int i = 0; i < 16; ++i) {
                std::array<DirectTpcTensor, 8> tg = {
                    t2(A0, DType::BF16, 2048, 4096), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(A6, DType::I32, 2 + cap, 16), t1(dum, DType::F32, 64), t2(sram, DType::BF16, 2048, cap),
                    t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                };
                std::array<uint32_t, 4> sg = {uint32_t(i), 0u, 0u, 1u};
                p_ga.add_tpc(isa_moe_ex, tg, sg, cap, 24, -1, 0, -1);

                std::array<DirectTpcTensor, 8> tw = {
                    t2(sram, DType::BF16, 1024, cap), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(A6, DType::I32, 2 + cap, 16), t1(dum, DType::F32, 64), t2(sram + (2ull<<20), DType::BF16, 512, cap),
                    t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                };
                std::array<uint32_t, 4> sw = {uint32_t(i), 0u, 0u, 2u | 8u};
                p_sw.add_tpc(isa_moe_ex, tw, sw, cap, 24, -1, 0, -1);

                std::array<DirectTpcTensor, 8> ts = {
                    t2(sram, DType::BF16, 2048, cap), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(A6, DType::I32, 2 + cap, 16), t2(A7, DType::F32, cap, 16), t2(A3, DType::F32, 2048, 4096),
                    t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                };
                std::array<uint32_t, 4> ss = {uint32_t(i), 0u, 0u, 3u};
                p_sc_ser.add_tpc(isa_moe_ex, ts, ss, cap, 24, i == 0 ? -1 : (i - 1), i == 0 ? 0u : 24u, i < 15 ? i : -1);
                p_sc_fifo.add_tpc(isa_moe_ex, ts, ss, cap, 24, -1, 0, -1);
            }
            for (auto* p : {&p_gu, &p_gu_p, &p_dn, &p_dn_p, &p_ga, &p_sw, &p_sc_ser, &p_sc_fifo}) p->prepare();
            DirectPlan p_sw1(rt); p_sw1.set_host_code(true);
            {
                std::array<DirectTpcTensor, 8> tw1 = {
                    t2(sram, DType::BF16, 1024, 16 * cap), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(sram + (4ull<<20), DType::BF16, 512, 16 * cap),
                    t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                };
                std::array<uint32_t, 4> sw1 = {0u, 0u, 0u, 2u};
                p_sw1.add_tpc(isa_moe_ex, tw1, sw1, 16 * cap, 24, -1, 0, -1);
                p_sw1.prepare();
            }
            std::printf("  cap=%-3u (16 exp): ga=%5.1f  gu=%5.1f  sw16=%5.1f(sw1=%5.1f)  dn=%5.1f  sc_ser=%5.1f  sc_nosob=%5.1f us\n",
                        cap, bench_plan(p_ga), bench_plan(p_gu), bench_plan(p_sw), bench_plan(p_sw1),
                        bench_plan(p_dn), bench_plan(p_sc_ser), bench_plan(p_sc_fifo));
        }
    }

    std::printf("\n=== [3] QSA Sparse Prefill (R=512 @ pos=4096 & 16384): TPC vs MME ===\n");
    {
        for (uint32_t pos : {3584u, 15872u}) {
            DirectPlan p_tk(rt); p_tk.set_host_code(true);
            std::array<DirectTpcTensor, 10> tk = {
                t3(A0, DType::BF16, 128, 4, 512), t2(A1, DType::BF16, 128, 32768),
                t1(dum, DType::I16, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t2(A2, DType::I32, 512, 512), t2(A3, DType::I32, 4, 512),
                t1(dum, DType::I16, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> sk = {eps_u, pos, 512u, 2u};
            p_tk.add_tpc(isa_qsa_topk, tk, sk, 512, 24, -1, 0, -1);
            p_tk.prepare();
            double us_tk = bench_plan(p_tk, 2, 5);

            DirectPlan p_gq(rt); p_gq.set_host_code(true);
            std::array<DirectTpcTensor, 10> tg = {
                t3(A4, DType::BF16, 256, 16, 512), t3(A5, DType::BF16, 256, 32768, 2), t3(A6, DType::BF16, 256, 32768, 2),
                t2(A3, DType::I32, 4, 512), t2(A2, DType::I32, 512, 512), t2(A0, DType::BF16, 4096, 512),
                t2(A7, DType::BF16, 4096, 512), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 3> sg = {f32_bits(0.0625f), 1u, 0u | 8u};
            p_gq.add_tpc(isa_gqa_dir, tg, sg, 1024, 24, -1, 0, -1);
            p_gq.prepare();
            double us_gq = bench_plan(p_gq, 2, 5);

            auto m_qsa = load_mme("qsa_score_f32_Q256_Nb1024");
            DirectPlan p_mq(rt); p_mq.set_host_code(true);
            p_mq.add_mme(m_qsa, A0, A1, A4, 0, -1, 0, -1);
            p_mq.prepare();
            double us_mq = bench_plan(p_mq, 3, 15);

            DirectPlan p_tkp(rt); p_tkp.set_host_code(true);
            const uint32_t nblk = (pos + 512u) / 4u;
            std::array<DirectTpcTensor, 10> tkp = {
                t3(A4, DType::F32, nblk, 4, 512), t2(A1, DType::BF16, 128, 32768),
                t1(dum, DType::I16, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t2(A2, DType::I32, 512, 512), t2(A3, DType::I32, 4, 512),
                t1(dum, DType::I16, 64), t1(dum, DType::F32, 64)
            };
            std::array<uint32_t, 4> skp = {eps_u, pos, 512u, 2u | 4u};  // precomp_dots=1!
            p_tkp.add_tpc(isa_qsa_topk, tkp, skp, 512, 24, -1, 0, -1);
            p_tkp.prepare();
            double us_tkp = bench_plan(p_tkp, 2, 5);

            std::printf("  pos=%-5u: qsa_topk_tpc=%6.1f us | qsa_topk_precomp=%6.1f us | gqa_dec_direct_sparse=%7.1f us | mme_qsa=%5.1f us\n",
                        pos, us_tk, us_tkp, us_gq, us_mq);
        }
    }

    std::printf("\n=== [4] Decode R=1 Sub-Stage Breakdown (us per layer, x30 GDN / x40 MoE) ===\n");
    {
        auto m_rt1 = load_mme("moe_router_f32_R1");
        auto m_qkv1 = load_mme("gemm_2048x8192_bf16_R1");
        auto m_z1   = load_mme("gemm_2048x4096_bf16_R1");
        auto m_o1   = load_mme("gemm_4096x2048_bf16_R1");
        auto m_hcd1 = load_mme("hc_down_bf16_R1");
        auto m_hcu1 = load_mme("hc_up_bf16_R1");

        // Compare route sub 0+1 vs sub 2 (r1_fused)
        DirectPlan p_r01(rt), p_r2(rt);
        p_r01.set_host_code(true); p_r2.set_host_code(true);
        std::array<DirectTpcTensor, 8> tr0 = {
            t2(A0, DType::F32, 256, 1), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
            t2(A1, DType::I32, 3, 8), t2(A2, DType::F32, 1, 8),
            t2(A3, DType::I32, 8, 1), t2(A4, DType::F32, 8, 1), t1(A5, DType::I32, 64)
        };
        std::array<DirectTpcTensor, 8> tr1 = {
            t2(A3, DType::I32, 8, 1), t2(A4, DType::F32, 8, 1), t1(dum, DType::F32, 64),
            t2(A1, DType::I32, 3, 8), t2(A2, DType::F32, 1, 8),
            t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t1(A5, DType::I32, 64)
        };
        std::array<uint32_t, 4> s0 = {0u, 0u, 1u, 0u};
        std::array<uint32_t, 4> s1 = {1u, 8u, 1u, 1u << 3};
        std::array<uint32_t, 4> s2 = {1u, 8u, 1u, 2u << 3};
        p_r01.add_tpc(isa_moe_rt, tr0, s0, 1, 24, -1, 0, 0);
        p_r01.add_tpc(isa_moe_rt, tr1, s1, 1, 24, 0, 1, -1);
        p_r01.prepare();
        p_r2.add_tpc(isa_moe_rt, tr0, s2, 1, 24, -1, 0, -1);
        p_r2.prepare();

        DirectPlan p_gd(rt); p_gd.set_host_code(true);
        std::array<DirectTpcTensor, 9> tgd = {
            t2(A0, DType::BF16, 8192, 1), t2(A1, DType::BF16, 4096, 1),
            t2(A2, DType::F32, 32, 1), t2(A3, DType::F32, 32, 1),
            t1(A4, DType::F32, 128), t3(A5, DType::F32, 128, 128, 32),
            t3(A5, DType::F32, 128, 128, 32), t2(A6, DType::BF16, 4096, 1), t1(dum, DType::F32, 64)
        };
        std::array<uint32_t, 4> sgd = {eps_u, eps_u, 1u, 0u};
        p_gd.add_tpc(isa_gdn_dec, tgd, sgd, 32, 24, -1, 0, -1);
        p_gd.prepare();

        auto time_m = [&](const MmeTemplate& tm) {
            DirectPlan pl(rt); pl.set_host_code(true);
            pl.add_mme(tm, A0, A1, A2, 0, -1, 0, -1);
            pl.prepare();
            return bench_plan(pl);
        };
        std::printf("  R=1 route(sub0+1)=%5.1f us vs r1_fused(sub2)=%5.1f us (40L delta=%.2f ms)\n",
                    bench_plan(p_r01), bench_plan(p_r2), (bench_plan(p_r01) - bench_plan(p_r2)) * 0.04);
        std::printf("  R=1 gdn_decode=%5.1f us | qkv=%5.1f | z=%5.1f | o=%5.1f | hcd=%5.1f | hcu=%5.1f | rt=%5.1f\n",
                    bench_plan(p_gd), time_m(m_qkv1), time_m(m_z1), time_m(m_o1),
                    time_m(m_hcd1), time_m(m_hcu1), time_m(m_rt1));

        // 8x R=1 MoE breakdown
        auto m_gu1 = load_mme("gemm_2048x1024_bf16_R1");
        auto m_dn1 = load_mme("gemm_512x2048_bf16_R1");
        DirectPlan p8_gu(rt), p8_gup(rt), p8_dn(rt), p8_dnp(rt), p8_sc_ser(rt), p8_sc_nosob(rt);
        for (auto* p : {&p8_gu, &p8_gup, &p8_dn, &p8_dnp, &p8_sc_ser, &p8_sc_nosob}) p->set_host_code(true);
        for (int i = 0; i < 8; ++i) {
            p8_gu.add_mme(m_gu1, A0, A1 + uint64_t(i)*4194304ull, sram, 0, -1, 0, -1);
            p8_dn.add_mme(m_dn1, sram, A2 + uint64_t(i)*2097152ull, sram + (1ull<<20), 0, -1, 0, -1);
            std::array<DirectTpcTensor, 8> ts = {
                t2(sram, DType::BF16, 2048, 1), t2(A4, DType::F32, 8, 1),
                t1(dum, DType::F32, 64), t1(dum, DType::I32, 64), t1(dum, DType::F32, 64),
                t2(A3, DType::F32, 2048, 1), t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
            };
            std::array<uint32_t, 4> ss = {uint32_t(i), 0u, 0u, 3u | 8u};
            p8_sc_ser.add_tpc(isa_moe_ex, ts, ss, 16, 24, i == 0 ? -1 : (i - 1), i == 0 ? 0u : 16u, i < 7 ? i : -1);
            p8_sc_nosob.add_tpc(isa_moe_ex, ts, ss, 16, 24, -1, 0, -1);
        }
        for (int p = 0; p < 4; ++p) {
            p8_gup.add_mme_pair(m_gu1, A0, A1 + uint64_t(2*p)*4194304ull, sram,
                                       A0, A1 + uint64_t(2*p+1)*4194304ull, sram + 65536, -1, 0, -1);
            p8_dnp.add_mme_pair(m_dn1, sram, A2 + uint64_t(2*p)*2097152ull, sram + (1ull<<20),
                                       sram, A2 + uint64_t(2*p+1)*2097152ull, sram + (1ull<<20) + 65536, -1, 0, -1);
        }
        for (auto* p : {&p8_gu, &p8_gup, &p8_dn, &p8_dnp, &p8_sc_ser, &p8_sc_nosob}) p->prepare();
        std::printf("  R=1 8-exp: gu=%5.1f(pair=%5.1f)  dn=%5.1f(pair=%5.1f)  sc_ser=%5.1f  sc_nosob=%5.1f us\n",
                    bench_plan(p8_gu), bench_plan(p8_gup), bench_plan(p8_dn), bench_plan(p8_dnp),
                    bench_plan(p8_sc_ser), bench_plan(p8_sc_nosob));
    }

    std::printf("\n=== [5] Pass #2 Targeted Roofline Probes (HC, MLP1K, DenseGQA, Decode R=1/R=8) ===\n");
    {
        // 5a. HC sub-stages at R=1, R=8, R=512, R=1024 (SRAM X_hat/hc_up vs HBM, do_alpha=1 vs do_alpha=0 + MME hc_inj)
        for (uint32_t R : {1u, 8u, 512u, 1024u}) {
            const uint64_t s_xh = sram + (8ull << 20);
            const uint64_t s_hu = s_xh + uint64_t(R) * 8192ull * 2ull;
            const uint64_t s_hd = sram + (1ull << 20);
            const uint64_t s_al = sram + (2ull << 20);
            DirectPlan p_n(rt), p_s(rt), p_c1(rt), p_c0(rt), p_inj_tpc(rt);
            for (auto* p : {&p_n, &p_s, &p_c1, &p_c0, &p_inj_tpc}) p->set_host_code(true);
            {
                std::array<DirectTpcTensor, 6> tn = {
                    t2(A0, DType::BF16, 8192, R), t1(A1, DType::F32, 8192),
                    t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(s_xh, DType::BF16, 8192, R), t1(dum, DType::F32, 64)
                };
                std::array<uint32_t, 2> sn = {eps_u, 0u};
                p_n.add_tpc(isa_hc_ne, tn, sn, 4u * R, 24, -1, 0, -1);
                p_n.prepare();
            }
            {
                std::array<DirectTpcTensor, 6> ts = {
                    t2(s_hd, DType::BF16, 256, R), t1(dum, DType::F32, 64),
                    t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(s_hd + 1048576ull, DType::BF16, 256, R), t1(dum, DType::F32, 64)
                };
                std::array<uint32_t, 2> ss = {eps_u, 1u};
                p_s.add_tpc(isa_hc_ne, ts, ss, R, 24, -1, 0, -1);
                p_s.prepare();
            }
            {
                std::array<DirectTpcTensor, 6> tc = {
                    t2(s_xh, DType::BF16, 8192, R), t2(s_hu, DType::BF16, 8192, R),
                    t2(A2, DType::BF16, 8192, 4), t1(dum, DType::F32, 64),
                    t2(A3, DType::BF16, 2048, R), t2(s_al, DType::F32, 4, R)
                };
                std::array<uint32_t, 2> s1 = {eps_u, 2u | 8u};
                std::array<uint32_t, 2> s0 = {eps_u, 2u};
                p_c1.add_tpc(isa_hc_col, tc, s1, R, 24, -1, 0, -1); p_c1.prepare();
                p_c0.add_tpc(isa_hc_col, tc, s0, R, 24, -1, 0, -1); p_c0.prepare();
            }
            {
                std::array<DirectTpcTensor, 6> ti = {
                    t2(A0, DType::BF16, 8192, R), t2(s_hd, DType::BF16, 2048, R),
                    t2(s_al, DType::F32, 4, R), t1(dum, DType::F32, 64),
                    t2(A0, DType::BF16, 8192, R), t1(dum, DType::F32, 64)
                };
                std::array<uint32_t, 2> si = {eps_u, 3u};
                p_inj_tpc.add_tpc(isa_hc_ne, ti, si, 4u * R, 24, -1, 0, -1); p_inj_tpc.prepare();
            }
            auto m_hcd = load_mme(("hc_down_bf16_R" + std::to_string(R)).c_str());
            auto m_hcu = load_mme(("hc_up_bf16_R"   + std::to_string(R)).c_str());
            DirectPlan pd(rt), pu(rt); pd.set_host_code(true); pu.set_host_code(true);
            pd.add_mme(m_hcd, s_xh, A1, s_hd, 0, -1, 0, -1); pd.prepare();
            pu.add_mme(m_hcu, s_hd, A2, s_hu, 0, -1, 0, -1); pu.prepare();
            double us_minj = -1.0;
            if (R <= 512u) {
                auto m_inj = load_mme(("hc_inj_f32_R" + std::to_string(R)).c_str());
                DirectPlan pm(rt); pm.set_host_code(true);
                pm.add_mme(m_inj, s_xh, A2, s_al, 0, -1, 0, -1); pm.prepare();
                us_minj = bench_plan(pm);
            }
            std::printf("  HC R=%-4u: norm=%5.1f  down=%5.1f  silu=%5.1f  up=%5.1f  col(a=1)=%5.1f  col(a=0)=%5.1f  mme_inj=%5.1f  res_inj=%5.1f us\n",
                        R, bench_plan(p_n), bench_plan(pd), bench_plan(p_s), bench_plan(pu),
                        bench_plan(p_c1), bench_plan(p_c0), us_minj, bench_plan(p_inj_tpc));
        }

        // 5b. MLP-Prep R=1024 remaining ops (router, sh_gu, swiglu, sh_dn, moe_route)
        {
            const uint32_t R1k = 1024u;
            auto m_rt  = load_mme("moe_router_f32_R1024");
            auto m_gu  = load_mme("gemm_2048x1024_bf16_R1024");
            auto m_dn  = load_mme("gemm_512x2048_bf16_R1024");
            auto time_m = [&](const MmeTemplate& tm, uint64_t a, uint64_t b, uint64_t c) {
                DirectPlan pl(rt); pl.set_host_code(true);
                pl.add_mme(tm, a, b, c, 0, -1, 0, -1); pl.prepare();
                return bench_plan(pl);
            };
            DirectPlan p_sw(rt), p_r0(rt); p_sw.set_host_code(true); p_r0.set_host_code(true);
            std::array<DirectTpcTensor, 8> tw = {
                t2(sram + (2ull<<20), DType::BF16, 1024, R1k), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(sram + (4ull<<20), DType::BF16, 512, R1k),
                t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
            };
            std::array<uint32_t, 4> sw = {0u, 0u, 0u, 2u};
            p_sw.add_tpc(isa_moe_ex, tw, sw, R1k, 24, -1, 0, -1); p_sw.prepare();
            std::array<DirectTpcTensor, 8> tr0 = {
                t2(sram + (1ull<<20), DType::F32, 256, R1k), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                t1(dum, DType::I32, 64), t1(dum, DType::F32, 64),
                t2(A3, DType::I32, 8, R1k), t2(A4, DType::F32, 8, R1k), t1(dum, DType::I32, 64)
            };
            std::array<uint32_t, 4> sr0 = {0u, 0u, R1k, 0u};
            p_r0.add_tpc(isa_moe_rt, tr0, sr0, R1k, 24, -1, 0, -1); p_r0.prepare();
            std::printf("  MLP1K    : router=%5.1f  sh_gu=%5.1f  sh_sw=%5.1f  sh_dn=%5.1f  route24=%5.1f us (x80 = T=2048 ms)\n",
                        time_m(m_rt, A0, A1, sram + (1ull<<20)),
                        time_m(m_gu, A0, A2, sram + (2ull<<20)),
                        bench_plan(p_sw),
                        time_m(m_dn, sram + (4ull<<20), A5, A6),
                        bench_plan(p_r0));
        }

        // 5c. Dense FlashGQA Q512_K256: 8-tile HBM oacc sequential vs SRAM oacc overlapped (gqa_qk(t+1) || pf_pv(t)!)
        {
            auto m_qk = load_mme("gqa_qk_f32_Q512_K256");
            auto m_pv = load_mme("gqa_pv_f32_Q512_K256");
            const uint32_t sc_u = f32_bits(0.0625f);
            constexpr uint64_t tt_b = 2ull * 256ull * 256ull * 2ull;  // 256 KiB
            // SRAM layout: s_q(4M), s_s(8M), s_p(4M), s_pv(8M), s_oacc(8M), s_m/l/a(96K) = 32.1 MiB!
            const uint64_t sb0 = sram + (7ull << 20);
            const uint64_t sq  = sb0;
            const uint64_t ss  = sq + (4ull << 20);
            const uint64_t sp  = ss + (8ull << 20);
            const uint64_t spv = sp + (4ull << 20);
            const uint64_t soa = spv + (8ull << 20);
            const uint64_t sm  = soa + (8ull << 20);
            const uint64_t sl  = sm + 32768ull;
            const uint64_t sal = sl + 32768ull;

            auto build_8tile = [&](bool use_sram_oacc, bool overlap) {
                auto pl = std::make_unique<DirectPlan>(rt);
                pl->set_host_code(true);
                const uint64_t oa = use_sram_oacc ? soa : A4;
                const uint64_t ma = use_sram_oacc ? sm  : A5;
                const uint64_t la = use_sram_oacc ? sl  : (A5 + 65536ull);
                const uint64_t aa = use_sram_oacc ? sal : (A5 + 131072ull);
                const uint64_t qa = use_sram_oacc ? sq  : A0;
                auto emit_sm = [&](uint32_t t, int wsob, uint32_t wtgt, int ssob) {
                    std::array<DirectTpcTensor, 10> tsm = {
                        t3(ss, DType::F32, 256, 4096, 2), t1(A6, DType::I32, 512),
                        t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t3(sp, DType::BF16, 256, 4096, 2), t3(ma, DType::F32, 1, 4096, 2),
                        t3(la, DType::F32, 1, 4096, 2), t3(aa, DType::F32, 1, 4096, 2)
                    };
                    std::array<uint32_t, 3> ssm = {sc_u, t * 256u, 3u | (t == 0 ? 8u : 0u)};
                    pl->add_tpc(isa_gqa_sm, tsm, ssm, 2048, 24, wsob, wtgt, ssob);
                };
                auto emit_pv = [&](uint32_t t, int wsob, int ssob) {
                    std::array<DirectTpcTensor, 10> tpv = {
                        t3(spv, DType::F32, 256, 4096, 2), t3(oa, DType::F32, 256, 4096, 2),
                        t3(aa, DType::F32, 1, 4096, 2), t3(la, DType::F32, 1, 4096, 2),
                        t1(dum, DType::F32, 64), t2(A2, DType::BF16, 4096, 512), t2(A3, DType::BF16, 4096, 512),
                        t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
                    };
                    std::array<uint32_t, 3> spv_s = {sc_u, 0u, 4u | (t == 0 ? 8u : 0u) | (t == 7 ? 16u : 0u)};
                    pl->add_tpc(isa_gqa_pv, tpv, spv_s, 2048, 24, wsob, m_pv.signal_count, ssob);
                };
                if (!overlap) {
                    int sob = 0;
                    for (uint32_t t = 0; t < 8u; ++t) {
                        const int sqk = sob++, ssm = sob++, spvm = sob++, spvt = (t == 7u ? -1 : sob++);
                        pl->add_mme(m_qk, qa, A1 + t * tt_b, ss, 0, t == 0 ? -1 : (sqk - 1), t == 0 ? 0u : 24u, sqk);
                        emit_sm(t, sqk, m_qk.signal_count, ssm);
                        pl->add_mme(m_pv, sp, A7 + t * tt_b, spv, 0, ssm, 24u, spvm);
                        emit_pv(t, spvm, spvt);
                    }
                } else {
                    pl->add_mme(m_qk, qa, A1, ss, 0, -1, 0u, 1);
                    emit_sm(0u, 1, m_qk.signal_count, 2);
                    pl->add_mme(m_pv, sp, A7, spv, 0, 2, 24u, 3);
                    for (uint32_t t = 1u; t < 8u; ++t) {
                        const int prev_pv = int(3u * t);
                        const int sob_sm  = int(3u * t + 1u);
                        const int sob_p   = int(3u * t + 2u);
                        const int sob_pv  = int(3u * t + 3u);
                        pl->add_mme(m_qk, qa, A1 + t * tt_b, ss, 0, -1, 0u, sob_sm);
                        emit_pv(t - 1u, prev_pv, sob_sm);
                        emit_sm(t, sob_sm, 24u + m_qk.signal_count, sob_p);
                        pl->add_mme(m_pv, sp, A7 + t * tt_b, spv, 0, sob_p, 24u, sob_pv);
                    }
                    emit_pv(7u, 24, -1);
                }
                pl->prepare();
                return pl;
            };
            auto p_hbm_ser  = build_8tile(false, false);
            auto p_sram_ser = build_8tile(true,  false);
            auto p_sram_ov  = build_8tile(true,  true);
            std::printf("  DenseGQA Q512 8-tile: hbm_ser=%6.1f  sram_ser=%6.1f  sram_ov=%6.1f us\n",
                        bench_plan(*p_hbm_ser), bench_plan(*p_sram_ser), bench_plan(*p_sram_ov));
        }

        // 5d. Decode R=8 routing (sub=1 vs sub=3+4) & MoE 30-expert cap=8 vs cap=2 vs cap=1 (solo vs pair)
        {
            std::vector<int32_t> tidx(64);
            std::vector<float> tw(64, 0.125f);
            for (int i = 0; i < 64; ++i) tidx[i] = (i * 7) % 256;
            rt.upload_sync(tidx.data(), A0, 64 * 4);
            rt.upload_sync(tw.data(),   A1, 64 * 4);

            DirectPlan p_sub1(rt), p_sub34(rt);
            p_sub1.set_host_code(true); p_sub34.set_host_code(true);
            {
                std::array<DirectTpcTensor, 8> t1v = {
                    t2(A0, DType::I32, 8, 8), t2(A1, DType::F32, 8, 8), t1(dum, DType::F32, 64),
                    t2(A2, DType::I32, 10, 64), t2(A3, DType::F32, 8, 64),
                    t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t1(A4, DType::I32, 256)
                };
                std::array<uint32_t, 4> s1 = {8u, 64u, 8u, 0u | (1u << 3)};
                p_sub1.add_tpc(isa_moe_rt, t1v, s1, 1, 1, -1, 0, -1); p_sub1.prepare();
            }
            {
                std::array<DirectTpcTensor, 8> t3v = {
                    t1(A0, DType::I32, 64), t1(A1, DType::F32, 64), t1(dum, DType::F32, 64),
                    t2(A2, DType::I32, 10, 256), t2(A3, DType::F32, 8, 256),
                    t1(A5, DType::I32, 256), t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                };
                std::array<uint32_t, 4> s3 = {8u, 256u, 8u, 0u | (3u << 3)};
                p_sub34.add_tpc(isa_moe_rt, t3v, s3, 256, 24, -1, 0, 0);
                std::array<DirectTpcTensor, 8> t4v = {
                    t1(A5, DType::I32, 256), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t1(dum, DType::I32, 64), t1(dum, DType::F32, 64),
                    t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t1(A4, DType::I32, 513)
                };
                std::array<uint32_t, 4> s4 = {8u, 256u, 8u, 0u | (1u << 6)};  // sub 4!
                p_sub34.add_tpc(isa_moe_rt, t4v, s4, 1, 1, 0, 24u, -1);
                p_sub34.prepare();
            }
            std::printf("  R=8 Plan : sub1(1tpc)=%5.1f us vs sub3+4(24tpc)=%5.1f us (40L delta=%.2f ms)\n",
                        bench_plan(p_sub1), bench_plan(p_sub34), (bench_plan(p_sub1) - bench_plan(p_sub34)) * 0.04);

            for (uint32_t cap : {1u, 2u, 4u, 8u}) {
                auto m_gu = load_mme(("gemm_2048x1024_bf16_R" + std::to_string(cap)).c_str());
                auto m_dn = load_mme(("gemm_512x2048_bf16_R"  + std::to_string(cap)).c_str());
                DirectPlan p_solo(rt), p_pair(rt);
                p_solo.set_host_code(true); p_pair.set_host_code(true);
                const uint32_t K = 30u;
                for (uint32_t i = 0; i < K; ++i) {
                    p_solo.add_mme(m_gu, sram, A1 + uint64_t(i % 16)*4194304ull, sram + (2ull<<20), 0, -1, 0, 0);
                }
                for (uint32_t i = 0; i < K; ++i) {
                    p_solo.add_mme(m_dn, sram + (4ull<<20), A2 + uint64_t(i % 16)*2097152ull, sram + (6ull<<20), 0, i == 0 ? 0 : -1, i == 0 ? K * m_gu.signal_count : 0u, -1);
                }
                for (uint32_t p = 0; p < K / 2; ++p) {
                    p_pair.add_mme_pair(m_gu, sram, A1 + uint64_t((2*p)%16)*4194304ull, sram + (2ull<<20),
                                              sram, A1 + uint64_t((2*p+1)%16)*4194304ull, sram + (3ull<<20), -1, 0, 0);
                }
                for (uint32_t p = 0; p < K / 2; ++p) {
                    p_pair.add_mme_pair(m_dn, sram + (4ull<<20), A2 + uint64_t((2*p)%16)*2097152ull, sram + (6ull<<20),
                                              sram + (4ull<<20), A2 + uint64_t((2*p+1)%16)*2097152ull, sram + (7ull<<20),
                                              p == 0 ? 0 : -1, p == 0 ? K * m_gu.signal_count : 0u, -1);
                }
                p_solo.prepare(); p_pair.prepare();
                std::printf("  R=8 30-exp MME cap=%u: solo=%5.1f us (40L=%.2f ms) | pair=%5.1f us (40L=%.2f ms)\n",
                            cap, bench_plan(p_solo), bench_plan(p_solo) * 0.04,
                            bench_plan(p_pair), bench_plan(p_pair) * 0.04);
            }
        }
        // =====================================================================
        // [6] War Room: Prefill MoE Ping-Pong + Solo/Pair(16..512), DenseGQA, GDN SRAM-S
        // =====================================================================
        std::printf("\n[6] War Room Micro-Profile (MoE Ping-Pong + DenseGQA + GDN SRAM-S)\n");
        {
            // 6a. DenseGQA Q512_K256 per-stage breakdown (1 tile vs 8 tiles)
            auto m_qk = load_mme("gqa_qk_f32_Q512_K256");
            auto m_pv = load_mme("gqa_pv_f32_Q512_K256");
            const uint32_t sc_u = f32_bits(0.0625f);
            const uint64_t sb0 = sram + (7ull << 20);
            const uint64_t sq = sb0, ss = sq + (4ull<<20), sp = ss + (8ull<<20), spv = sp + (4ull<<20);
            const uint64_t soa = spv + (8ull<<20), sm = soa + (8ull<<20), sl = sm + 32768ull, sal = sl + 32768ull;
            DirectPlan p_sm1(rt), p_pv1(rt);
            p_sm1.set_host_code(true); p_pv1.set_host_code(true);
            {
                std::array<DirectTpcTensor, 10> tsm = {
                    t3(ss, DType::F32, 256, 4096, 2), t1(A6, DType::I32, 512),
                    t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                    t3(sp, DType::BF16, 256, 4096, 2), t3(sm, DType::F32, 1, 4096, 2),
                    t3(sl, DType::F32, 1, 4096, 2), t3(sal, DType::F32, 1, 4096, 2)
                };
                std::array<uint32_t, 3> ssm = {sc_u, 0u, 3u | 8u | 16u};
                p_sm1.add_tpc(isa_gqa_sm, tsm, ssm, 2048, 24, -1, 0, -1); p_sm1.prepare();
            }
            {
                std::array<DirectTpcTensor, 10> tpv = {
                    t3(spv, DType::F32, 256, 4096, 2), t3(soa, DType::F32, 256, 4096, 2),
                    t3(sal, DType::F32, 1, 4096, 2), t3(sl, DType::F32, 1, 4096, 2),
                    t1(dum, DType::F32, 64), t2(A2, DType::BF16, 4096, 512), t2(A3, DType::BF16, 4096, 512),
                    t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
                };
                std::array<uint32_t, 3> spv_s = {sc_u, 0u, 4u | 8u};
                p_pv1.add_tpc(isa_gqa_pv, tpv, spv_s, 2048, 24, -1, 0, -1); p_pv1.prepare();
            }
            auto time_m6 = [&](const MmeTemplate& mt, uint64_t a, uint64_t b, uint64_t c) {
                DirectPlan p(rt); p.set_host_code(true);
                p.add_mme(mt, a, b, c, 0, -1, 0, -1); p.prepare();
                return bench_plan(p);
            };
            const double t_mqk = time_m6(m_qk, sq, A1, ss);
            const double t_sm1 = bench_plan(p_sm1);
            const double t_mpv = time_m6(m_pv, sp, A7, spv);
            const double t_pv1 = bench_plan(p_pv1);
            std::printf("  DenseGQA Q512_K256 1-tile: mme_qk=%5.1f  tpc_sm=%5.1f  mme_pv=%5.1f  tpc_pv=%5.1f us (x200 @ 2K = %.1f ms)\n",
                        t_mqk, t_sm1, t_mpv, t_pv1, 0.2 * (t_mqk + t_sm1 + t_mpv + t_pv1 - 4*12.0));

            // 6b. Prefill MoE cap in {16, 32, 64, 128, 256, 512}: solo vs pair MME + Ping-Pong vs Serial wave!
            const uint32_t R_pf = 4096u;
            // Fill valid bin_meta & tok_slots in HBM A4, A5
            {
                std::vector<int32_t> bm_h(128u * 514u, 0);
                for (uint32_t b = 0; b < 128u; ++b) {
                    bm_h[b * 514u + 0] = int32_t(b);
                    bm_h[b * 514u + 1] = 16;
                    for (uint32_t s = 0; s < 512u; ++s) bm_h[b * 514u + 2 + s] = int32_t((b * 13u + s) % R_pf);
                }
                rt.upload_sync(bm_h.data(), A4, bm_h.size() * 4ull);
                std::vector<int32_t> ts_h(R_pf * 8u, -1);
                for (uint32_t r = 0; r < R_pf; ++r) { ts_h[r * 8u + 0] = int32_t(r % 256u); ts_h[r * 8u + 1] = int32_t((r + 37u) % 256u); }
                rt.upload_sync(ts_h.data(), A5, ts_h.size() * 4ull);
            }
            struct CapCfg { uint32_t cap; uint32_t K; };
            for (auto [cap, K] : std::vector<CapCfg>{{16, 64}, {32, 32}, {64, 32}, {128, 20}, {256, 16}, {512, 10}}) {
                auto m_gu = load_mme(("gemm_2048x1024_bf16_R" + std::to_string(cap)).c_str());
                auto m_dn = load_mme(("gemm_512x2048_bf16_R"  + std::to_string(cap)).c_str());
                const uint64_t sb = sram + (7ull << 20);
                const uint32_t rows = K * cap;
                const uint64_t s_xt = sb;
                const uint64_t s_gu = s_xt + uint64_t(rows) * 2048ull * 2ull;
                const uint64_t s_h  = s_gu + uint64_t(rows) * 1024ull * 2ull;

                // Solo vs Pair pure MME (gu + dn)
                auto make_mme_only = [&](bool use_pair) {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    pl->set_host_code(true);
                    if (use_pair) {
                        for (uint32_t p = 0; p < K / 2; ++p) {
                            const uint32_t i0 = 2 * p, i1 = 2 * p + 1;
                            pl->add_mme_pair(m_gu, s_xt + uint64_t(i0)*cap*4096, A1 + uint64_t(i0%16)*4194304ull, s_gu + uint64_t(i0)*cap*2048,
                                                   s_xt + uint64_t(i1)*cap*4096, A1 + uint64_t(i1%16)*4194304ull, s_gu + uint64_t(i1)*cap*2048, -1, 0, 0);
                        }
                        for (uint32_t p = 0; p < K / 2; ++p) {
                            const uint32_t i0 = 2 * p, i1 = 2 * p + 1;
                            pl->add_mme_pair(m_dn, s_h + uint64_t(i0)*cap*1024, A2 + uint64_t(i0%16)*2097152ull, s_xt + uint64_t(i0)*cap*4096,
                                                   s_h + uint64_t(i1)*cap*1024, A2 + uint64_t(i1%16)*2097152ull, s_xt + uint64_t(i1)*cap*4096,
                                                   p == 0 ? 0 : -1, p == 0 ? K * m_gu.signal_count : 0u, -1);
                        }
                    } else {
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_gu, s_xt + uint64_t(i)*cap*4096, A1 + uint64_t(i%16)*4194304ull, s_gu + uint64_t(i)*cap*2048, 0, -1, 0, 0);
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_dn, s_h + uint64_t(i)*cap*1024, A2 + uint64_t(i%16)*2097152ull, s_xt + uint64_t(i)*cap*4096, 0,
                                        i == 0 ? 0 : -1, i == 0 ? K * m_gu.signal_count : 0u, -1);
                    }
                    pl->prepare(); return pl;
                };
                auto p_msolo = make_mme_only(false);
                auto p_mpair = make_mme_only(true);

                // Full wave: 1-bank serial vs 2-bank Ping-Pong (K/2 + K/2 overlapped MME || TPC!)
                const bool pair_ok = (cap <= 64u);
                auto make_full_serial = [&]() {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    pl->set_host_code(true);
                    std::array<DirectTpcTensor, 8> tg = {
                        t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t2(dum, DType::I32, 8, R_pf),
                        t2(A4, DType::I32, 2 + cap, 128), t1(dum, DType::F32, 64),
                        t2(s_xt, DType::BF16, 2048, rows), t2(A5, DType::I32, 8, R_pf), t1(dum, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sg = {0u, K, cap, 5u};
                    pl->add_tpc(isa_moe_bat, tg, sg, rows, 24, -1, 0, 0);
                    if (pair_ok) {
                        for (uint32_t p = 0; p < K/2; ++p)
                            pl->add_mme_pair(m_gu, s_xt+uint64_t(2*p)*cap*4096, A1+uint64_t((2*p)%16)*4194304ull, s_gu+uint64_t(2*p)*cap*2048,
                                                   s_xt+uint64_t(2*p+1)*cap*4096, A1+uint64_t((2*p+1)%16)*4194304ull, s_gu+uint64_t(2*p+1)*cap*2048,
                                                   p==0?0:-1, p==0?24u:0u, 1);
                    } else {
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_gu, s_xt+uint64_t(i)*cap*4096, A1+uint64_t(i%16)*4194304ull, s_gu+uint64_t(i)*cap*2048, 0, i==0?0:-1, i==0?24u:0u, 1);
                    }
                    std::array<DirectTpcTensor, 8> tw = {
                        t2(s_gu, DType::BF16, 1024, rows), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(s_h, DType::BF16, 512, rows),
                        t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                    };
                    std::array<uint32_t, 4> sw = {0u, 0u, 0u, 2u};
                    pl->add_tpc(isa_moe_ex, tw, sw, rows, 24, 1, K * m_gu.signal_count, 2);
                    if (pair_ok) {
                        for (uint32_t p = 0; p < K/2; ++p)
                            pl->add_mme_pair(m_dn, s_h+uint64_t(2*p)*cap*1024, A2+uint64_t((2*p)%16)*2097152ull, s_xt+uint64_t(2*p)*cap*4096,
                                                   s_h+uint64_t(2*p+1)*cap*1024, A2+uint64_t((2*p+1)%16)*2097152ull, s_xt+uint64_t(2*p+1)*cap*4096,
                                                   p==0?2:-1, p==0?24u:0u, 3);
                    } else {
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_dn, s_h+uint64_t(i)*cap*1024, A2+uint64_t(i%16)*2097152ull, s_xt+uint64_t(i)*cap*4096, 0, i==0?2:-1, i==0?24u:0u, 3);
                    }
                    std::array<DirectTpcTensor, 8> t6 = {
                        t2(s_xt, DType::BF16, 2048, rows), t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::BF16, 2048),
                        t2(A5, DType::I32, 8, R_pf), t2(A6, DType::F32, 8, R_pf), t2(A7, DType::BF16, 2048, R_pf),
                        t2(A3, DType::F32, 2048, R_pf), t2(A7, DType::BF16, 2048, R_pf)
                    };
                    std::array<uint32_t, 4> s6 = {R_pf, 1u, 0u, 6u};
                    pl->add_tpc(isa_moe_bat, t6, s6, R_pf, 24, 3, K * m_dn.signal_count, -1);
                    pl->prepare(); return pl;
                };
                // 2-bank Ping-Pong: split K into Kh = K/2 (Bank A) + Kh = K/2 (Bank B), SAME total SRAM!
                auto make_full_pingpong = [&]() {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    pl->set_host_code(true);
                    const uint32_t Kh = K / 2u;
                    const uint32_t rh = Kh * cap;
                    const uint64_t bank_b = uint64_t(rh) * 7168ull;  // 7 KiB/row!
                    const uint64_t xtA = sb,           guA = xtA + uint64_t(rh)*4096, hA = guA + uint64_t(rh)*2048;
                    const uint64_t xtB = sb + bank_b,  guB = xtB + uint64_t(rh)*4096, hB = guB + uint64_t(rh)*2048;
                    auto emit_ga = [&](uint32_t b0, uint64_t xt, int wsob, uint32_t wtgt, int ssob) {
                        std::array<DirectTpcTensor, 8> tg = {
                            t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t2(dum, DType::I32, 8, R_pf),
                            t2(A4, DType::I32, 2 + cap, 128), t1(dum, DType::F32, 64),
                            t2(xt, DType::BF16, 2048, rh), t2(A5, DType::I32, 8, R_pf), t1(dum, DType::I32, 64)
                        };
                        std::array<uint32_t, 4> sg = {b0, Kh, cap, 5u};
                        pl->add_tpc(isa_moe_bat, tg, sg, rh, 24, wsob, wtgt, ssob);
                    };
                    auto emit_gu = [&](uint32_t off, uint64_t xt, uint64_t gu, int wsob, uint32_t wtgt, int ssob) {
                        if (pair_ok && (Kh & 1) == 0) {
                            for (uint32_t p = 0; p < Kh/2; ++p)
                                pl->add_mme_pair(m_gu, xt+uint64_t(2*p)*cap*4096, A1+uint64_t((off+2*p)%16)*4194304ull, gu+uint64_t(2*p)*cap*2048,
                                                       xt+uint64_t(2*p+1)*cap*4096, A1+uint64_t((off+2*p+1)%16)*4194304ull, gu+uint64_t(2*p+1)*cap*2048,
                                                       p==0?wsob:-1, p==0?wtgt:0u, ssob);
                        } else {
                            for (uint32_t i = 0; i < Kh; ++i)
                                pl->add_mme(m_gu, xt+uint64_t(i)*cap*4096, A1+uint64_t((off+i)%16)*4194304ull, gu+uint64_t(i)*cap*2048, 0,
                                            i==0?wsob:-1, i==0?wtgt:0u, ssob);
                        }
                    };
                    auto emit_sw = [&](uint64_t gu, uint64_t h, int wsob, uint32_t wtgt, int ssob) {
                        std::array<DirectTpcTensor, 8> tw = {
                            t2(gu, DType::BF16, 1024, rh), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(h, DType::BF16, 512, rh),
                            t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                        };
                        std::array<uint32_t, 4> sw = {0u, 0u, 0u, 2u};
                        pl->add_tpc(isa_moe_ex, tw, sw, rh, 24, wsob, wtgt, ssob);
                    };
                    auto emit_dn = [&](uint32_t off, uint64_t h, uint64_t dn, int wsob, uint32_t wtgt, int ssob) {
                        if (pair_ok && (Kh & 1) == 0) {
                            for (uint32_t p = 0; p < Kh/2; ++p)
                                pl->add_mme_pair(m_dn, h+uint64_t(2*p)*cap*1024, A2+uint64_t((off+2*p)%16)*2097152ull, dn+uint64_t(2*p)*cap*4096,
                                                       h+uint64_t(2*p+1)*cap*1024, A2+uint64_t((off+2*p+1)%16)*2097152ull, dn+uint64_t(2*p+1)*cap*4096,
                                                       p==0?wsob:-1, p==0?wtgt:0u, ssob);
                        } else {
                            for (uint32_t i = 0; i < Kh; ++i)
                                pl->add_mme(m_dn, h+uint64_t(i)*cap*1024, A2+uint64_t((off+i)%16)*2097152ull, dn+uint64_t(i)*cap*4096, 0,
                                            i==0?wsob:-1, i==0?wtgt:0u, ssob);
                        }
                    };
                    auto emit_sc = [&](uint64_t dn, int wsob, uint32_t wtgt, int ssob) {
                        std::array<DirectTpcTensor, 8> t6 = {
                            t2(dn, DType::BF16, 2048, rh), t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::BF16, 2048),
                            t2(A5, DType::I32, 8, R_pf), t2(A6, DType::F32, 8, R_pf), t2(A7, DType::BF16, 2048, R_pf),
                            t2(A3, DType::F32, 2048, R_pf), t2(A7, DType::BF16, 2048, R_pf)
                        };
                        std::array<uint32_t, 4> s6 = {R_pf, 1u, 0u, 6u};
                        pl->add_tpc(isa_moe_bat, t6, s6, R_pf, 24, wsob, wtgt, ssob);
                    };
                    // Strictly monotonic Ping-Pong!
                    // SOB 0: gaA | SOB 1: gaB | SOB 2: guA | SOB 3: guB | SOB 4: swA | SOB 5: swB | SOB 6: dnA | SOB 7: dnB
                    emit_ga(0,  xtA, -1, 0,  0);
                    emit_ga(Kh, xtB, -1, 0,  1);
                    emit_gu(0,  xtA, guA, 0, 24u, 2);
                    emit_gu(Kh, xtB, guB, 1, 24u, 3);
                    emit_sw(guA, hA, 2, Kh * m_gu.signal_count, 4);
                    emit_sw(guB, hB, 3, Kh * m_gu.signal_count, 5);
                    emit_dn(0,  hA, xtA, 4, 24u, 6);
                    emit_dn(Kh, hB, xtB, 5, 24u, 7);
                    emit_sc(xtA, 6, Kh * m_dn.signal_count, -1);
                    emit_sc(xtB, 7, Kh * m_dn.signal_count, -1);
                    pl->prepare(); return pl;
                };
                auto p_ser = make_full_serial();
                auto p_pp  = make_full_pingpong();
                const double t_ms = bench_plan(*p_msolo), t_mp = bench_plan(*p_mpair);
                const double t_sr = bench_plan(*p_ser),   t_pp = bench_plan(*p_pp);
                std::printf("  MoE cap=%-3u K=%-2u (rows=%4u): mme_solo=%6.1f  mme_pair=%6.1f | full_ser=%6.1f  pingpong=%6.1f us (%.2fx)\n",
                            cap, K, rows, t_ms, t_mp, t_sr, t_pp, t_sr / t_pp);
            }

            // 6c. GDN 8-chunk loop: HBM S vs SRAM S (2 MiB @ sram+40M!)
            {
                auto m_ws32  = load_mme("gdn_ws_f32_B32");
                auto m_lu32  = load_mme("gdn_lu_f32_B32");
                auto m_kvn32 = load_mme("gdn_kvn_f32_B32");
                auto isa_comb = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build/qwen4_gdn_pf_comb.o"));
                const uint32_t eps_u = f32_bits(1e-6f);
                const uint64_t sb = sram + (7ull << 20);
                const uint64_t s_gcum = sb;
                const uint64_t s_ws   = sb + 65536ull;
                const uint64_t s_qS   = s_ws   + (1ull<<20);
                const uint64_t s_vn   = s_qS   + (1ull<<20);
                const uint64_t s_qkv  = s_vn   + (1ull<<20);
                const uint64_t s_kvn  = s_qkv  + (1ull<<20);
                const uint64_t s_S    = sram + (40ull << 20);  // 2 MiB SRAM S!
                auto make_gdn8 = [&](bool sram_s) {
                    auto pl = std::make_unique<DirectPlan>(rt);
                    pl->set_host_code(true);
                    int sob = 0, prev_sob = -1; uint32_t prev_tgt = 0;
                    for (uint32_t ch = 0; ch < 8u; ++ch) {
                        const uint64_t s_in  = (sram_s && ch > 0) ? s_S : A6;
                        const uint64_t s_out = (sram_s && ch < 7) ? s_S : A6;
                        const int sws = sob++, svn = sob++, skvn = sob++, sst = (ch == 7 ? -1 : sob++);
                        pl->add_mme(m_ws32, A0 + ch * (1ull<<20), s_in, s_ws, 0, prev_sob, prev_tgt, sws);
                        pl->add_mme(m_ws32, A1 + ch * (1ull<<20), s_in, s_qS, 0, -1, 0, skvn);
                        std::array<DirectTpcTensor, 14> tv = {
                            t4_co(A2, DType::F32, 128, 64, 8, 32), t3(s_ws, DType::F32, 128, 64, 32),
                            t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t3(s_vn, DType::F32, 128, 64, 32),
                            t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
                        };
                        std::array<uint32_t, 4> sv = {eps_u, eps_u, ch, 3u | (1u << 3)};
                        pl->add_tpc(isa_comb, tv, sv, 32, 24, sws, m_ws32.signal_count, svn);
                        pl->add_mme(m_lu32,  A3 + ch * (512ull<<10), s_vn, s_qkv, 0, svn, 24u, skvn);
                        pl->add_mme(m_kvn32, A4 + ch * (1ull<<20),   s_vn, s_kvn, 0, -1,  0u,  skvn);
                        std::array<DirectTpcTensor, 14> tc2 = {
                            t4_co(A2, DType::F32, 128, 64, 8, 32), t3(s_ws, DType::F32, 128, 64, 32),
                            t3(s_in, DType::F32, 128, 128, 32), t3(s_gcum, DType::F32, 64, 8, 32),
                            t3(s_kvn, DType::F32, 128, 128, 32), t3(s_qS, DType::F32, 128, 64, 32),
                            t3(s_qkv, DType::F32, 128, 64, 32), t2(A5, DType::BF16, 4096, 512), t1(A7, DType::F32, 128),
                            t3(s_vn, DType::F32, 128, 64, 32), t3(s_out, DType::F32, 128, 128, 32),
                            t2(A7 + 4096ull, DType::BF16, 4096, 512), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
                        };
                        std::array<uint32_t, 4> sc2 = {eps_u, eps_u, ch, 3u | (2u << 3)};
                        const uint32_t kt = m_ws32.signal_count + m_lu32.signal_count + m_kvn32.signal_count;
                        pl->add_tpc(isa_comb, tc2, sc2, 32, 24, skvn, kt, sst);
                        prev_sob = sst; prev_tgt = 24u;
                    }
                    pl->prepare(); return pl;
                };
                auto p_hbms = make_gdn8(false), p_srams = make_gdn8(true);
                const double th = bench_plan(*p_hbms), ts = bench_plan(*p_srams);
                std::printf("  GDN 8-chunk loop: hbm_S=%6.1f  sram_S=%6.1f us (120-tile @ 2K delta=%.2f ms, 4K delta=%.2f ms)\n",
                            th, ts, (th - ts) * 0.12, (th - ts) * 0.24);
            }
            // 6d. Single-Scatter Ping-Pong MoE (dn -> HBM, ZERO scatter inside wave!) + 1 fused Mode 6 finalize!
            {
                const uint32_t R_pf = 4096u;
                for (auto [cap, K] : std::vector<CapCfg>{{16, 64}, {64, 32}, {128, 20}, {256, 16}, {512, 10}}) {
                    auto m_gu = load_mme(("gemm_2048x1024_bf16_R" + std::to_string(cap)).c_str());
                    auto m_dn = load_mme(("gemm_512x2048_bf16_R"  + std::to_string(cap)).c_str());
                    const uint64_t sb = sram + (7ull << 20);
                    const uint32_t rows = K * cap;
                    const uint64_t s_xt = sb;
                    const uint64_t s_gu = s_xt + uint64_t(rows) * 4096ull;
                    const uint64_t s_h  = s_gu + uint64_t(rows) * 2048ull;
                    const uint64_t h_dn = A3;  // HBM d_mega_dn_all_!

                    auto make_nosc_serial = [&]() {
                        auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                        std::array<DirectTpcTensor, 8> tg = {
                            t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t2(dum, DType::I32, 8, R_pf),
                            t2(A4, DType::I32, 2 + cap, 128), t1(dum, DType::F32, 64),
                            t2(s_xt, DType::BF16, 2048, rows), t2(A5, DType::I32, 8, R_pf), t1(dum, DType::I32, 64)
                        };
                        std::array<uint32_t, 4> sg = {0u, K, cap, 5u | (1u << 4)};  // skip_zero_pad!
                        pl->add_tpc(isa_moe_bat, tg, sg, rows, 24, -1, 0, 0);
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_gu, s_xt + uint64_t(i)*cap*4096, A1 + uint64_t(i%16)*4194304ull, s_gu + uint64_t(i)*cap*2048, 0, i==0?0:-1, i==0?24u:0u, 1);
                        std::array<DirectTpcTensor, 8> tw = {
                            t2(s_gu, DType::BF16, 1024, rows), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(s_h, DType::BF16, 512, rows),
                            t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                        };
                        std::array<uint32_t, 4> sw = {0u, 0u, 0u, 2u};
                        pl->add_tpc(isa_moe_ex, tw, sw, rows, 24, 1, K * m_gu.signal_count, 2);
                        for (uint32_t i = 0; i < K; ++i)
                            pl->add_mme(m_dn, s_h + uint64_t(i)*cap*1024, A2 + uint64_t(i%16)*2097152ull, h_dn + uint64_t(i)*cap*4096, 0, i==0?2:-1, i==0?24u:0u, -1);
                        pl->prepare(); return pl;
                    };
                    auto make_nosc_pingpong = [&]() {
                        auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                        const uint32_t Ka = K / 2u, Kb = K - Ka;
                        const uint32_t ra = Ka * cap, rb = Kb * cap;
                        const uint64_t xtA = sb, guA = xtA + uint64_t(ra)*4096, hA = guA + uint64_t(ra)*2048;
                        const uint64_t xtB = hA + uint64_t(ra)*1024, guB = xtB + uint64_t(rb)*4096, hB = guB + uint64_t(rb)*2048;
                        std::array<DirectTpcTensor, 8> tgA = {
                            t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t2(dum, DType::I32, 8, R_pf),
                            t2(A4, DType::I32, 2 + cap, 128), t1(dum, DType::F32, 64),
                            t2(xtA, DType::BF16, 2048, ra), t2(A5, DType::I32, 8, R_pf), t1(dum, DType::I32, 64)
                        };
                        std::array<DirectTpcTensor, 8> tgB = tgA; tgB[5] = t2(xtB, DType::BF16, 2048, rb);
                        std::array<uint32_t, 4> sgA = {0u, Ka, cap, 5u | (1u << 4)};
                        std::array<uint32_t, 4> sgB = {Ka, Kb, cap, 5u | (1u << 4)};
                        pl->add_tpc(isa_moe_bat, tgA, sgA, ra, 24, -1, 0, 0);
                        pl->add_tpc(isa_moe_bat, tgB, sgB, rb, 24, -1, 0, 1);
                        for (uint32_t i = 0; i < Ka; ++i)
                            pl->add_mme(m_gu, xtA + uint64_t(i)*cap*4096, A1 + uint64_t(i%16)*4194304ull, guA + uint64_t(i)*cap*2048, 0, i==0?0:-1, i==0?24u:0u, 2);
                        for (uint32_t i = 0; i < Kb; ++i)
                            pl->add_mme(m_gu, xtB + uint64_t(i)*cap*4096, A1 + uint64_t((Ka+i)%16)*4194304ull, guB + uint64_t(i)*cap*2048, 0, i==0?1:-1, i==0?24u:0u, 3);
                        std::array<DirectTpcTensor, 8> twA = {
                            t2(guA, DType::BF16, 1024, ra), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(hA, DType::BF16, 512, ra),
                            t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                        };
                        std::array<DirectTpcTensor, 8> twB = twA; twB[0] = t2(guB, DType::BF16, 1024, rb); twB[5] = t2(hB, DType::BF16, 512, rb);
                        std::array<uint32_t, 4> sw = {0u, 0u, 0u, 2u};
                        pl->add_tpc(isa_moe_ex, twA, sw, ra, 24, 2, Ka * m_gu.signal_count, 4);
                        pl->add_tpc(isa_moe_ex, twB, sw, rb, 24, 3, Kb * m_gu.signal_count, 5);
                        for (uint32_t i = 0; i < Ka; ++i)
                            pl->add_mme(m_dn, hA + uint64_t(i)*cap*1024, A2 + uint64_t(i%16)*2097152ull, h_dn + uint64_t(i)*cap*4096, 0, i==0?4:-1, i==0?24u:0u, -1);
                        for (uint32_t i = 0; i < Kb; ++i)
                            pl->add_mme(m_dn, hB + uint64_t(i)*cap*1024, A2 + uint64_t((Ka+i)%16)*2097152ull, h_dn + uint64_t(Ka+i)*cap*4096, 0, i==0?5:-1, i==0?24u:0u, -1);
                        pl->prepare(); return pl;
                    };
                    auto p_ns = make_nosc_serial(), p_np = make_nosc_pingpong();
                    const double t_ns = bench_plan(*p_ns), t_np = bench_plan(*p_np);
                    std::printf("  NoScatter MoE cap=%-3u K=%-2u (rows=%4u): ser=%5.1f  pingpong=%5.1f us (vs old scatter_ser: 2.0-2.6x!)\n",
                                cap, K, rows, t_ns, t_np);
                }
                // Time ONE single fused Mode 6 (is_first_wave=1 | do_finalize=1) for R=2048 & R=4096!
                for (uint32_t Rf : {2048u, 4096u}) {
                    DirectPlan pf(rt); pf.set_host_code(true);
                    std::array<DirectTpcTensor, 8> t6 = {
                        t2(A3, DType::BF16, 2048, 65536), t2(A0, DType::BF16, 2048, Rf), t1(dum, DType::BF16, 2048),
                        t2(A5, DType::I32, 8, Rf), t2(A6, DType::F32, 8, Rf), t2(sram + (7ull<<20), DType::BF16, 2048, Rf),
                        t2(dum, DType::F32, 64, 1), t2(A7, DType::BF16, 2048, Rf)
                    };
                    std::array<uint32_t, 4> s6 = {Rf, 1u, 0u, 6u | (1u << 3) | (1u << 5)};
                    pf.add_tpc(isa_moe_bat, t6, s6, Rf, 24, -1, 0, -1); pf.prepare();
                    std::printf("  Single Fused Mode 6 (is_first=1|fin=1) R=%-4u: %5.1f us (x40L = %.2f ms!)\n",
                                Rf, bench_plan(pf), bench_plan(pf) * 0.04);
                }
            }

            // 6e. Dense FlashGQA 2048-tok 1-layer comparison: Q512_K512 (10 tiles) vs Q256_K1024 (12 tiles) vs Q128_K2048 (16 single-pass!)
            {
                auto time_dense = [&](const char* lbl, uint32_t Rq, uint32_t Ck, uint32_t n_tiles_1layer) {
                    const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
                    auto mq = load_mme(("gqa_qk_f32" + tag).c_str());
                    auto mp = load_mme(("gqa_pv_f32" + tag).c_str());
                    const uint64_t sb = sram + (7ull << 20);
                    const uint64_t sq  = sb;
                    const uint64_t ss  = sq + uint64_t(2u * 8u * Rq * 256u * 2u);
                    const uint64_t sp  = ss + uint64_t(2u * 8u * Rq * Ck * 4u);
                    const uint64_t spv = (Ck == 512u && Rq == 512u) ? ss : (sp + uint64_t(2u * 8u * Rq * Ck * 2u));
                    const uint64_t soa = sp + uint64_t(2u * 8u * Rq * Ck * 2u) + ((Ck == 512u && Rq == 512u) ? 0ull : uint64_t(2u * 8u * Rq * 256u * 4u));
                    const uint64_t sm  = soa + uint64_t(2u * 8u * Rq * 256u * 4u);
                    const uint64_t sl  = sm + 32768ull, sal = sl + 32768ull;
                    DirectPlan p1(rt); p1.set_host_code(true);
                    p1.add_mme(mq, sq, A1, ss, 0, -1, 0, 0);
                    std::array<DirectTpcTensor, 10> tsm = {
                        t3(ss, DType::F32, Ck, 8u * Rq, 2), t1(A6, DType::I32, Rq),
                        t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t3(sp, DType::BF16, Ck, 8u * Rq, 2), t3(sm, DType::F32, 1, 8u * Rq, 2),
                        t3(sl, DType::F32, 1, 8u * Rq, 2), t3(sal, DType::F32, 1, 8u * Rq, 2)
                    };
                    std::array<uint32_t, 3> ssm = {sc_u, 0u, 3u | 8u | 16u};
                    p1.add_tpc(isa_gqa_sm, tsm, ssm, 4u * Rq, 24, 0, mq.signal_count, 1);
                    p1.add_mme(mp, sp, A7, spv, 0, 1, 24u, 2);
                    std::array<DirectTpcTensor, 10> tpv = {
                        t3(spv, DType::F32, 256, 8u * Rq, 2), t3(soa, DType::F32, 256, 8u * Rq, 2),
                        t3(sal, DType::F32, 1, 8u * Rq, 2), t3(sl, DType::F32, 1, 8u * Rq, 2),
                        t1(dum, DType::F32, 64), t2(A2, DType::BF16, 4096, Rq), t2(A3, DType::BF16, 4096, Rq),
                        t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64)
                    };
                    std::array<uint32_t, 3> spv_s = {sc_u, 0u, 4u | 8u | 16u};
                    p1.add_tpc(isa_gqa_pv, tpv, spv_s, 4u * Rq, 24, 2, mp.signal_count, -1);
                    p1.prepare();
                    const double t1u = bench_plan(p1);
                    std::printf("  DenseGQA %-10s: 1-tile=%5.1f us (minus launch ~%5.1f us) x %2u tiles x 10L = ~%5.2f ms\n",
                                lbl, t1u, std::max(1.0, t1u - 12.0), n_tiles_1layer, 0.01 * n_tiles_1layer * std::max(1.0, t1u - 12.0));
                };
                time_dense("Q512_K256",  512,  256, 20);
                time_dense("Q512_K512",  512,  512, 10);
                time_dense("Q256_K1024", 256, 1024, 12);
                time_dense("Q128_K2048", 128, 2048, 16);
            }
        }
        (void)isa_moe_bat;
    }
    }  // !sprint_only

    // =========================================================================
    // [7] Overnight 25K Prefill & 300+ Decode Sprint Probes!
    // =========================================================================
    if (sprint_only || std::getenv("QWEN4_MICRO_ALL") != nullptr) {
        std::printf("\n=== [7a] Fused vs Separate MME Projections (R = 1, 8, 512, 1024) ===\n");
        auto time_mme_list = [&](const std::vector<std::string>& names) -> double {
            DirectPlan pl(rt); pl.set_host_code(true);
            for (size_t i = 0; i < names.size(); ++i) {
                auto tm = load_mme(names[i].c_str());
                pl.add_mme(tm, A0, A1 + uint64_t(i) * (32ull << 20), A2 + uint64_t(i) * (16ull << 20), 0, -1, 0, -1);
            }
            pl.prepare();
            return bench_plan(pl, 5, 40);
        };
        for (uint32_t R : {1u, 8u, 512u}) {
            const std::string rs = "_R" + std::to_string(R);
            const double t_gdn_sep  = time_mme_list({"gemm_2048x8192_bf16" + rs, "gemm_2048x4096_bf16" + rs, "gdn_ab_f32" + rs});
            const double t_gdn_12k  = time_mme_list({"gemm_2048x12288_bf16" + rs, "gdn_ab_f32" + rs});
            const double t_gdn_full = time_mme_list({"gemm_2048x12352_bf16" + rs});
            const double t_att_sep  = time_mme_list({"gemm_2048x8192_bf16" + rs, "gemm_2048x1024_bf16" + rs, "gemm_2048x640_bf16" + rs});
            const double t_att_9k   = time_mme_list({"gemm_2048x9216_bf16" + rs, "gemm_2048x640_bf16" + rs});
            const double t_att_full = time_mme_list({"gemm_2048x9856_bf16" + rs});
            const double t_moe_sep  = time_mme_list({"moe_router_f32" + rs, "gemm_2048x1024_bf16" + rs});
            const double t_moe_fus  = time_mme_list({"gemm_2048x1280_bf16" + rs});
            const double t_ple_sep  = time_mme_list({"gemm_2048x8192_bf16" + rs, "gemm_2048x2048_bf16" + rs});
            const double t_ple_fus  = time_mme_list({"gemm_2048x10240_bf16" + rs});
            std::printf("  R=%-4u GDN : sep=%6.1f  12288+ab=%6.1f  fused12352=%6.1f us (save=%.1f us, x480@8K=%.2f ms)\n",
                        R, t_gdn_sep, t_gdn_12k, t_gdn_full, t_gdn_sep - t_gdn_full, (t_gdn_sep - t_gdn_full) * 0.48);
            std::printf("  R=%-4u ATTN: sep=%6.1f  9216+640=%6.1f  fused9856 =%6.1f us (save=%.1f us, x160@8K=%.2f ms)\n",
                        R, t_att_sep, t_att_9k, t_att_full, t_att_sep - t_att_full, (t_att_sep - t_att_full) * 0.16);
            std::printf("  R=%-4u MoE : sep=%6.1f  fused1280=%6.1f us (save=%.1f us, x40@dec=%.2f ms, x640@8K=%.2f ms)\n",
                        R, t_moe_sep, t_moe_fus, t_moe_sep - t_moe_fus, (t_moe_sep - t_moe_fus) * 0.04, (t_moe_sep - t_moe_fus) * 0.64);
            std::printf("  R=%-4u PLE : sep=%6.1f  fused10240=%6.1f us (save=%.1f us)\n",
                        R, t_ple_sep, t_ple_fus, t_ple_sep - t_ple_fus);
        }
        {
            const double t_moe1k_sep = time_mme_list({"moe_router_f32_R1024", "gemm_2048x1024_bf16_R1024"});
            const double t_moe1k_fus = time_mme_list({"gemm_2048x1280_bf16_R1024"});
            std::printf("  R=1024 MoE : sep=%6.1f  fused1280=%6.1f us (save=%.1f us, x320@8K=%.2f ms)\n",
                        t_moe1k_sep, t_moe1k_fus, t_moe1k_sep - t_moe1k_fus, (t_moe1k_sep - t_moe1k_fus) * 0.32);
        }

        std::printf("\n=== [7b] hc_collapse (do_alpha=1 vs 0) + hc_inj_f32 MME (R = 512, 1024) ===\n");
        for (uint32_t R : {512u, 1024u}) {
            const uint64_t sb = sram + (7ull << 20);
            const uint64_t s_xh = sb;
            const uint64_t s_up = sb + uint64_t(R) * 8192ull * 2ull;
            const uint64_t s_al = s_up + uint64_t(R) * 8192ull * 2ull;
            auto time_col = [&](bool do_alpha) {
                DirectPlan pl(rt); pl.set_host_code(true);
                std::array<DirectTpcTensor, 6> tc = {
                    t2(s_xh, DType::BF16, 8192, R), t2(s_up, DType::BF16, 8192, R),
                    t2(A1, DType::BF16, 8192, 4), t1(dum, DType::F32, 64),
                    t2(A2, DType::BF16, 2048, R), t2(A3, DType::F32, 4, R),
                };
                std::array<uint32_t, 2> sc = {eps_u, 2u | (do_alpha ? 8u : 0u)};
                pl.add_tpc(isa_hc_col, tc, sc, R, 24, -1, 0, -1);
                pl.prepare();
                return bench_plan(pl);
            };
            auto m_inj = load_mme(("hc_inj_f32_R" + std::to_string(R)).c_str());
            DirectPlan pinj(rt); pinj.set_host_code(true);
            pinj.add_mme(m_inj, s_xh, A1, s_al, 0, -1, 0, -1);
            pinj.prepare();
            const double t_a1 = time_col(true), t_a0 = time_col(false), t_mi = bench_plan(pinj);
            // Also time overlapped: hc_inj_f32 MME || hc_collapse(do_alpha=0) TPC!
            DirectPlan pov(rt); pov.set_host_code(true);
            pov.add_mme(m_inj, s_xh, A1, s_al, 0, -1, 0, -1);
            {
                std::array<DirectTpcTensor, 6> tc = {
                    t2(s_xh, DType::BF16, 8192, R), t2(s_up, DType::BF16, 8192, R),
                    t2(A1, DType::BF16, 8192, 4), t1(dum, DType::F32, 64),
                    t2(A2, DType::BF16, 2048, R), t2(A3, DType::F32, 4, R),
                };
                std::array<uint32_t, 2> sc = {eps_u, 2u};
                pov.add_tpc(isa_hc_col, tc, sc, R, 24, -1, 0, -1);
            }
            pov.prepare();
            const double t_ov = bench_plan(pov);
            std::printf("  R=%-4u hc_collapse(a=1)=%6.1f  (a=0)=%6.1f  hc_inj_mme=%6.1f  overlapped=%6.1f us (pot save=%.1f us)\n",
                        R, t_a1, t_a0, t_mi, t_ov, t_a1 - t_ov);
        }

        std::printf("\n=== [7c] Continuous Multi-Wave Dual-Bank Ping-Pong MoE (W=4 waves fused vs 4 chained!) & Pair check ===\n");
        {
            struct MWCase { uint32_t cap; uint32_t K; uint32_t W; };
            for (auto [cap, K, W] : std::vector<MWCase>{{128, 48, 4}, {256, 24, 4}, {512, 12, 4}, {512, 12, 8}}) {
                auto m_gu = load_mme(("gemm_2048x1024_bf16_R" + std::to_string(cap)).c_str());
                auto m_dn = load_mme(("gemm_512x2048_bf16_R"  + std::to_string(cap)).c_str());
                const uint32_t Ka = K / 2u, Kb = K - Ka;
                const uint32_t ra = Ka * cap, rb = Kb * cap;
                const uint64_t sb = sram + (7ull << 20);
                // 6 KiB/row SRAM (s_swA = s_gaA, s_swB = s_gaB!)
                const uint64_t gaA = sb;
                const uint64_t guA = gaA + uint64_t(ra) * 4096ull;
                const uint64_t gaB = guA + uint64_t(ra) * 2048ull;
                const uint64_t guB = gaB + uint64_t(rb) * 4096ull;
                const uint64_t h_dn = A3;
                const uint32_t R_pf = 8192u;

                // Helper to build 1 single-wave plan
                auto make_1wave = [&](bool use_pair) {
                    auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                    std::array<DirectTpcTensor, 8> tgA = {
                        t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t1(dum, DType::I32, 64),
                        t2(A4, DType::I32, 2 + cap, 256), t1(dum, DType::F32, 64),
                        t2(gaA, DType::BF16, 2048, ra), t1(dum, DType::I32, 64), t1(dum, DType::I32, 64)
                    };
                    auto tgB = tgA; tgB[5] = t2(gaB, DType::BF16, 2048, rb);
                    const std::array<uint32_t, 4> sgA = {0u, Ka, cap, 5u | 16u};
                    const std::array<uint32_t, 4> sgB = {Ka, Kb, cap, 5u | 16u};
                    pl->add_tpc(isa_moe_bat, tgA, sgA, ra, 24, -1, 0, 0);
                    pl->add_tpc(isa_moe_bat, tgB, sgB, rb, 24, -1, 0, 1);
                    auto emit_mme = [&](const MmeTemplate& mt, uint64_t a_base, uint64_t a_str,
                                        uint64_t b_base, uint64_t b_str, uint64_t c_base, uint64_t c_str,
                                        uint32_t cnt, int w_sob, uint32_t w_tgt, int s_sob) {
                        if (use_pair) {
                            for (uint32_t i = 0; i < cnt; i += 2) {
                                if (i + 1 < cnt) {
                                    pl->add_mme_pair(mt,
                                        a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                        a_base + uint64_t(i+1)*a_str, b_base + uint64_t((i+1)%16)*b_str, c_base + uint64_t(i+1)*c_str,
                                        i==0 ? w_sob : -1, i==0 ? w_tgt : 0u, s_sob);
                                } else {
                                    pl->add_mme(mt, a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                                0, i==0 ? w_sob : -1, i==0 ? w_tgt : 0u, s_sob);
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < cnt; ++i) {
                                pl->add_mme(mt, a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                            0, i==0 ? w_sob : -1, i==0 ? w_tgt : 0u, s_sob);
                            }
                        }
                    };
                    emit_mme(m_gu, gaA, uint64_t(cap)*4096, A1, 4194304ull, guA, uint64_t(cap)*2048, Ka, 0, 24u, 2);
                    emit_mme(m_gu, gaB, uint64_t(cap)*4096, A1, 4194304ull, guB, uint64_t(cap)*2048, Kb, 1, 24u, 4);
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(guA, DType::BF16, 1024, ra), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(gaA, DType::BF16, 512, ra),
                        t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                    };
                    auto twB = twA; twB[0] = t2(guB, DType::BF16, 1024, rb); twB[5] = t2(gaB, DType::BF16, 512, rb);
                    const std::array<uint32_t, 4> sw0 = {0u, 0u, 0u, 2u};
                    pl->add_tpc(isa_moe_ex, twA, sw0, ra, 24, 2, Ka * m_gu.signal_count, 3);
                    pl->add_tpc(isa_moe_ex, twB, sw0, rb, 24, 4, Kb * m_gu.signal_count, 5);
                    emit_mme(m_dn, gaA, uint64_t(cap)*1024, A2, 2097152ull, h_dn, uint64_t(cap)*4096, Ka, 3, 24u, -1);
                    emit_mme(m_dn, gaB, uint64_t(cap)*1024, A2, 2097152ull, h_dn + uint64_t(ra)*4096, uint64_t(cap)*4096, Kb, 5, 24u, -1);
                    pl->prepare(); return pl;
                };

                // Continuous Multi-Wave Dual-Bank Ping-Pong plan (STRICT Bipartite-FIFO SOB theorem!!):
                // Each half-wave h in [0 .. 2*W-1] owns Bank b = h & 1!
                // TPC FIFO: ga(0), ga(1), sw(0), ga(2), sw(1), ga(3), sw(2), ..., sw(2W-2), sw(2W-1)
                // MME FIFO: gu(0), gu(1), dn(0), gu(2), dn(1), gu(3), dn(2), ..., dn(2W-2), dn(2W-1)
                // Wait rules (100% strictly monotonic Bipartite-FIFO!):
                //   ga(h) waits on dn(h-2) [MME->TPC, releases Bank b!]  (if h >= 2)
                //   gu(h) waits on ga(h)   [TPC->MME]
                //   sw(h) waits on gu(h)   [MME->TPC]
                //   dn(h) waits on sw(h)   [TPC->MME]
                // Check FIFO order of waits on BOTH engines:
                //   TPC waits on MME SOBs: [none, none], gu(0), dn(0), gu(1), dn(1), gu(2), dn(2), ... -> STRICT MME FIFO ORDER!!
                //   MME waits on TPC SOBs: ga(0), ga(1), sw(0), ga(2), sw(1), ga(3), sw(2), ... -> STRICT TPC FIFO ORDER!!
                auto make_multiwave = [&](bool use_pair) {
                    auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                    const uint32_t H = 2u * W;  // total half-waves (each uses 4 SOBs: ga, gu, sw, dn -> 8*W SOBs <= 126!)
                    std::vector<int> s_ga(H), s_gu(H), s_sw(H), s_dn(H);
                    int sob = 0;
                    for (uint32_t h = 0; h < H; ++h) {
                        s_ga[h] = sob++; s_gu[h] = sob++; s_sw[h] = sob++;
                        s_dn[h] = (h + 2u < H) ? sob++ : -1;
                    }
                    auto emit_ga = [&](uint32_t h) {
                        const uint32_t b = h & 1u;
                        const uint32_t Kh = b ? Kb : Ka;
                        const uint32_t rh = Kh * cap;
                        const uint64_t gab = b ? gaB : gaA;
                        std::array<DirectTpcTensor, 8> tg = {
                            t2(A0, DType::BF16, 2048, R_pf), t1(dum, DType::I32, 64), t1(dum, DType::I32, 64),
                            t2(A4, DType::I32, 2 + cap, 256), t1(dum, DType::F32, 64),
                            t2(gab, DType::BF16, 2048, rh), t1(dum, DType::I32, 64), t1(dum, DType::I32, 64)
                        };
                        const int w_sob = (h >= 2u) ? s_dn[h - 2u] : -1;
                        const uint32_t w_tgt = (h >= 2u) ? (Kh * m_dn.signal_count) : 0u;
                        const std::array<uint32_t, 4> sgh = {0u, Kh, cap, 5u | 16u};
                        pl->add_tpc(isa_moe_bat, tg, sgh, rh, 24, w_sob, w_tgt, s_ga[h]);
                    };
                    auto emit_sw = [&](uint32_t h) {
                        const uint32_t b = h & 1u;
                        const uint32_t Kh = b ? Kb : Ka;
                        const uint32_t rh = Kh * cap;
                        const uint64_t gab = b ? gaB : gaA;
                        const uint64_t gub = b ? guB : guA;
                        std::array<DirectTpcTensor, 8> tw = {
                            t2(gub, DType::BF16, 1024, rh), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                            t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(gab, DType::BF16, 512, rh),
                            t1(dum, DType::F32, 64), t1(dum, DType::I32, 64)
                        };
                        const std::array<uint32_t, 4> swh = {0u, 0u, 0u, 2u};
                        pl->add_tpc(isa_moe_ex, tw, swh, rh, 24, s_gu[h], Kh * m_gu.signal_count, s_sw[h]);
                    };
                    auto emit_mme_half = [&](const MmeTemplate& mt, uint32_t h, bool is_dn) {
                        const uint32_t b = h & 1u;
                        const uint32_t Kh = b ? Kb : Ka;
                        const uint64_t gab = b ? gaB : gaA;
                        const uint64_t gub = b ? guB : guA;
                        const uint64_t a_base = gab;
                        const uint64_t a_str  = is_dn ? (uint64_t(cap) * 1024ull) : (uint64_t(cap) * 4096ull);
                        const uint64_t b_base = is_dn ? A2 : A1;
                        const uint64_t b_str  = is_dn ? 2097152ull : 4194304ull;
                        const uint64_t c_base = is_dn ? (h_dn + uint64_t((h % 4u) * ra) * 4096ull) : gub;
                        const uint64_t c_str  = is_dn ? (uint64_t(cap) * 4096ull) : (uint64_t(cap) * 2048ull);
                        const int w_sob = is_dn ? s_sw[h] : s_ga[h];
                        const int s_sob = is_dn ? s_dn[h] : s_gu[h];
                        if (use_pair) {
                            for (uint32_t i = 0; i < Kh; i += 2) {
                                if (i + 1 < Kh) {
                                    pl->add_mme_pair(mt,
                                        a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                        a_base + uint64_t(i+1)*a_str, b_base + uint64_t((i+1)%16)*b_str, c_base + uint64_t(i+1)*c_str,
                                        i==0 ? w_sob : -1, i==0 ? 24u : 0u, s_sob);
                                } else {
                                    pl->add_mme(mt, a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                                0, i==0 ? w_sob : -1, i==0 ? 24u : 0u, s_sob);
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < Kh; ++i) {
                                pl->add_mme(mt, a_base + uint64_t(i)*a_str, b_base + uint64_t(i%16)*b_str, c_base + uint64_t(i)*c_str,
                                            0, i==0 ? w_sob : -1, i==0 ? 24u : 0u, s_sob);
                            }
                        }
                    };
                    // Emit in EXACT Bipartite-FIFO order on BOTH engines!
                    emit_ga(0); emit_ga(1);
                    emit_mme_half(m_gu, 0, false); emit_mme_half(m_gu, 1, false);
                    for (uint32_t h = 0; h + 2u < H; ++h) {
                        emit_sw(h);
                        emit_mme_half(m_dn, h, true);
                        emit_ga(h + 2u);
                        emit_mme_half(m_gu, h + 2u, false);
                    }
                    emit_sw(H - 2u); emit_mme_half(m_dn, H - 2u, true);
                    emit_sw(H - 1u); emit_mme_half(m_dn, H - 1u, true);
                    pl->prepare(); return pl;
                };

                std::vector<std::unique_ptr<DirectPlan>> ch_s_own, ch_p_own;
                std::vector<DirectPlan*> ch_s, ch_p;
                for (uint32_t w = 0; w < W; ++w) {
                    ch_s_own.push_back(make_1wave(false)); ch_s.push_back(ch_s_own.back().get());
                    ch_p_own.push_back(make_1wave(true));  ch_p.push_back(ch_p_own.back().get());
                }
                auto mw_s = make_multiwave(false);
                auto mw_p = make_multiwave(true);
                auto bench_ch = [&](std::vector<DirectPlan*>& ch) {
                    for (int i = 0; i < 5; ++i) rt.run_chain(ch);
                    auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 20; ++i) rt.run_chain(ch);
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
                };
                const double t_chs = bench_ch(ch_s), t_chp = bench_ch(ch_p);
                const double t_mws = bench_plan(*mw_s, 5, 20), t_mwp = bench_plan(*mw_p, 5, 20);
                std::printf("  cap=%-3u K=%-2u W=%u (%5u rows): chain_s=%6.1f  chain_p=%6.1f  CONT_MW_s=%6.1f (%.2fx!)  CONT_MW_p=%6.1f (%.2fx!) us\n",
                            cap, K, W, W * K * cap, t_chs, t_chp, t_mws, t_chs / t_mws, t_mwp, t_chs / t_mwp);
            }
        }

        std::printf("\n=== [7d] QSA Scoring MME vs TPC TopK (Nb = 8192, 16384, 32768; Q128 vs Q256) ===\n");
        {
            DeviceMem qdots(sess.id(), 256ull << 20);  // 2 x 128 MiB!
            for (auto [qsub, nb] : std::vector<std::pair<uint32_t, uint32_t>>{
                     {256, 8192}, {256, 16384}, {128, 32768}, {256, 32768}}) {
                const uint32_t nsub = 512u / qsub;
                const uint64_t bank_b = (nb == 32768u && qsub == 256u) ? (128ull << 20) : (64ull << 20);
                auto mq = load_mme(("qsa_score_f32_Q" + std::to_string(qsub) + "_Nb" + std::to_string(nb)).c_str());
                // MME-only (nsub launches)
                DirectPlan pm(rt); pm.set_host_code(true);
                for (uint32_t st = 0; st < nsub; ++st)
                    pm.add_mme(mq, A0 + uint64_t(st)*qsub*1024ull, A1, qdots.addr() + uint64_t(st&1u)*bank_b, 0, -1, 0, -1);
                pm.prepare();
                // TPC-only (nsub launches, pos_start = nb*4 - 512 -> full visible blocks!)
                DirectPlan pt(rt); pt.set_host_code(true);
                for (uint32_t st = 0; st < nsub; ++st) {
                    const uint32_t q_off = st * qsub;
                    std::array<DirectTpcTensor, 10> tk = {
                        t3(qdots.addr() + uint64_t(st&1u)*bank_b, DType::F32, nb, 4, qsub),
                        t2(A1, DType::BF16, 128, 32768),
                        t1(dum, DType::I16, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t2(A2 + uint64_t(q_off)*512*4, DType::I32, 512, qsub),
                        t2(A3 + uint64_t(q_off)*4*4,   DType::I32, 4,   qsub),
                        t1(dum, DType::I16, 64), t1(dum, DType::F32, 64),
                    };
                    const std::array<uint32_t, 4> sk = {eps_u, nb * 4u - 512u + q_off, qsub, 2u | 4u};
                    pt.add_tpc(isa_qsa_topk, tk, sk, qsub, 24, -1, 0, -1);
                }
                pt.prepare();
                // Ping-Pong overlapped MME || TPC!
                DirectPlan pp(rt); pp.set_host_code(true);
                int sob = 0;
                std::array<int, 2> bd = {-1, -1};
                for (uint32_t st = 0; st < nsub; ++st) {
                    const uint32_t b = st & 1u, q_off = st * qsub;
                    const int sm = sob++, stk = (st + 2u < nsub) ? sob++ : -1;
                    pp.add_mme(mq, A0 + uint64_t(q_off)*1024ull, A1, qdots.addr() + uint64_t(b)*bank_b,
                               0, bd[b], bd[b] >= 0 ? 24u : 0u, sm);
                    std::array<DirectTpcTensor, 10> tk = {
                        t3(qdots.addr() + uint64_t(b)*bank_b, DType::F32, nb, 4, qsub),
                        t2(A1, DType::BF16, 128, 32768),
                        t1(dum, DType::I16, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t2(A2 + uint64_t(q_off)*512*4, DType::I32, 512, qsub),
                        t2(A3 + uint64_t(q_off)*4*4,   DType::I32, 4,   qsub),
                        t1(dum, DType::I16, 64), t1(dum, DType::F32, 64),
                    };
                    const std::array<uint32_t, 4> sk = {eps_u, nb * 4u - 512u + q_off, qsub, 2u | 4u};
                    pp.add_tpc(isa_qsa_topk, tk, sk, qsub, 24, sm, mq.signal_count, stk);
                    bd[b] = stk;
                }
                pp.prepare();
                const double tm = bench_plan(pm, 3, 15), tt = bench_plan(pt, 3, 15), tp = bench_plan(pp, 3, 15);
                std::printf("  QSA Q=%-3u Nb=%-5u (nsub=%u): MME_only=%6.1f  TPC_only=%6.1f  PINGPONG=%6.1f us (x160/10L=%.2f ms)\n",
                            qsub, nb, nsub, tm, tt, tp, tp * 0.16);
            }
        }

        std::printf("\n=== [7e] Decode R=1 & R=8 Cold-HBM MoE Anatomy (host_code, Mode5, gu/sw/dn, Mode6 split_c, hc_inj, patch) ===\n");
        {
            // Cold-HBM 384 MiB expert weight pool (64 experts x 6 MiB -> > L2/LLC, cold DRAM on every layer!)
            DeviceMem exp_pool(sess.id(), 384ull << 20);
            const uint64_t w_base = exp_pool.addr();
            const uint64_t s0 = rt.sram_base();
            const uint64_t s_xt = s0;
            const uint64_t s_gu = s_xt + (1ull << 20);
            const uint64_t s_h  = s_gu + (1ull << 20);
            const uint64_t s_dn = s_h  + (1ull << 20);
            const uint64_t s_bo = s_dn + (1ull << 20);
            const uint64_t s_al = s_bo + (64ull << 10);
            const uint64_t s_bm = s_al + (64ull << 10);
            const uint64_t s_tw = s_bm + (64ull << 10);
            const uint64_t s_ts = s_tw + (64ull << 10);
            const uint64_t s_ti = s_ts + (64ull << 10);
            const uint64_t s_bi = s_ti + (64ull << 10);
            // Seed valid bin_meta, topk_idx, tok_slots, bin_ids for R=8, K=30, cap=8
            {
                std::vector<int32_t> bm(256 * 10, 0), ti(64, 0), ts(64, 0), bi(30, 0);
                for (int r = 0; r < 8; ++r)
                    for (int k = 0; k < 8; ++k) {
                        int e = (r * 3 + k) % 30;
                        ti[r * 8 + k] = e;
                        int cnt = bm[e * 10 + 1];
                        bm[e * 10 + 0] = e;
                        if (cnt < 8) { bm[e * 10 + 2 + cnt] = r; bm[e * 10 + 1] = cnt + 1; ts[r * 8 + k] = e * 8 + cnt; }
                    }
                for (int i = 0; i < 30; ++i) bi[i] = i;
                rt.upload_sync(bm.data(), s_bm, bm.size() * 4);
                rt.upload_sync(ti.data(), s_ti, ti.size() * 4);
                rt.upload_sync(ts.data(), s_ts, ts.size() * 4);
                rt.upload_sync(bi.data(), s_bi, bi.size() * 4);
            }
            const auto m_gu1 = load_mme("gemm_2048x1024_bf16_R1");
            const auto m_dn1 = load_mme("gemm_512x2048_bf16_R1");
            const auto m_gu8 = load_mme("gemm_2048x1024_bf16_R8");
            const auto m_dn8 = load_mme("gemm_512x2048_bf16_R8");

            // 1. R=1 (K=8, cap=1) Cold-HBM: HBM_ECB vs HOST_ECB, 1-plan vs 4-chain, with/without hc_res_inject
            auto make_r1 = [&](bool host_code, bool use_2b, bool with_m7, bool with_hc, int chain_n, bool with_tags) {
                auto pl = std::make_unique<DirectPlan>(rt);
                pl->set_host_code(host_code);
                int sob = 0, prev_s = -1; uint32_t prev_t = 0;
                for (int c = 0; c < chain_n; ++c) {
                    const bool last = (c == chain_n - 1);
                    const uint64_t lo = w_base + uint64_t((c & 3) * 8) * 6291456ull;
                    auto eg = [&](int i) { return lo + uint64_t(i) * 6291456ull; };
                    auto ed = [&](int i) { return eg(i) + 4194304ull; };
                    auto sg = [&](int i) { return s_gu + uint64_t(i) * 2048ull; };
                    auto sh = [&](int i) { return s_h  + uint64_t(i) * 1024ull; };
                    auto sd = [&](int i) { return s_dn + uint64_t(i) * 4096ull; };
                    auto pt = [&](int idx) -> std::array<int, 4> { return with_tags ? std::array<int, 4>{-1, idx, -1, -1} : std::array<int, 4>{-1, -1, -1, -1}; };
                    const int s_guA = sob++, s_guB = use_2b ? sob++ : -1;
                    const int s_swA = sob++, s_swB = use_2b ? sob++ : -1;
                    const int s_dn_all = (with_m7 || !last) ? sob++ : -1;
                    const int s_m7 = (with_hc || (!last && with_m7)) ? sob++ : -1;
                    const int s_hc = (!last && with_hc) ? sob++ : -1;
                    const int Ka = use_2b ? 4 : 8;
                    for (int p = 0; p < Ka / 2; ++p)
                        pl->add_mme_pair(m_gu1, s_xt, eg(2*p), sg(2*p), s_xt, eg(2*p+1), sg(2*p+1),
                                         p == 0 ? prev_s : -1, p == 0 ? prev_t : 0u, s_guA, pt(4*p), pt(4*p+2));
                    if (use_2b)
                        for (int p = 2; p < 4; ++p)
                            pl->add_mme_pair(m_gu1, s_xt, eg(2*p), sg(2*p), s_xt, eg(2*p+1), sg(2*p+1),
                                             -1, 0u, s_guB, pt(4*p), pt(4*p+2));
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(sg(0), DType::BF16, 1024, Ka), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(sh(0), DType::BF16, 512, Ka),
                        t1(dum, DType::F32, 64), t1(dum, DType::I32, 64),
                    };
                    const std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl->add_tpc(isa_moe_ex, twA, sw, Ka, 24, s_guA, uint32_t(Ka) * m_gu1.signal_count, s_swA);
                    if (use_2b) {
                        std::array<DirectTpcTensor, 8> twB = twA;
                        twB[0] = t2(sg(4), DType::BF16, 1024, 4); twB[5] = t2(sh(4), DType::BF16, 512, 4);
                        pl->add_tpc(isa_moe_ex, twB, sw, 4, 24, s_guB, 4u * m_gu1.signal_count, s_swB);
                    }
                    for (int p = 0; p < Ka / 2; ++p)
                        pl->add_mme_pair(m_dn1, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                         p == 0 ? s_swA : -1, p == 0 ? uint32_t(Ka) : 0u, s_dn_all, pt(4*p+1), pt(4*p+3));
                    if (use_2b)
                        for (int p = 2; p < 4; ++p)
                            pl->add_mme_pair(m_dn1, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                             p == 2 ? s_swB : -1, p == 2 ? 4u : 0u, s_dn_all, pt(4*p+1), pt(4*p+3));
                    prev_s = s_dn_all; prev_t = 8u * m_dn1.signal_count;
                    if (with_m7) {
                        std::array<DirectTpcTensor, 8> t7 = {
                            t2(s_dn, DType::BF16, 2048, 8), t2(s_tw, DType::F32, 8, 1), t2(s_xt, DType::BF16, 2048, 1),
                            t1(A1, DType::BF16, 2048), t2(s_bo, DType::BF16, 2048, 1), t2(s_bo, DType::BF16, 2048, 1),
                            t1(dum, DType::F32, 64), t1(dum, DType::I32, 64),
                        };
                        const std::array<uint32_t, 4> s7 = {0, 0, 0, 7};
                        pl->add_tpc(isa_moe_bat, t7, s7, 16, 24, prev_s, prev_t, s_m7);
                        prev_s = s_m7; prev_t = 16u;
                    }
                    if (with_hc) {
                        std::array<DirectTpcTensor, 6> ti = {
                            t2(A0, DType::BF16, 8192, 1), t2(s_bo, DType::BF16, 2048, 1), t2(s_al, DType::F32, 4, 1),
                            t1(dum, DType::F32, 64), t2(A0, DType::BF16, 8192, 1), t1(dum, DType::F32, 64),
                        };
                        const std::array<uint32_t, 2> si = {eps_u, 3u};
                        pl->add_tpc(isa_hc_ne, ti, si, 4, 24, prev_s, prev_t, s_hc);
                        prev_s = s_hc; prev_t = 4u;
                    }
                }
                pl->prepare(); return pl;
            };
            auto p1_hbm4 = make_r1(false, true,  true,  false, 4, false);
            auto p1_hbm1 = make_r1(false, true,  true,  false, 1, false);
            auto p1_hc1  = make_r1(true,  true,  true,  false, 1, true);
            auto p1_full = make_r1(true,  true,  true,  true,  1, true);
            auto p1_1b   = make_r1(true,  false, true,  true,  1, true);
            std::printf("  R=1 K=8: HBM_4chain=%.1f  HBM_1plan=%.1f  HOST_1plan=%.1f  HOST+hc_inj(2b)=%.1f  HOST+hc_inj(1b)=%.1f us/L\n",
                        bench_plan(*p1_hbm4, 5, 30) / 4.0, bench_plan(*p1_hbm1, 5, 30),
                        bench_plan(*p1_hc1, 5, 30), bench_plan(*p1_full, 5, 30), bench_plan(*p1_1b, 5, 30));

            // 2. R=8 (K=30, cap=8) Cold-HBM: individual stages + full plan (HBM_ECB vs HOST_ECB, 1-bank vs 2-bank)!
            auto make_r8_m5 = [&](bool skip_pad) {
                auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                std::array<DirectTpcTensor, 8> tg = {
                    t2(s_xt, DType::BF16, 2048, 8), t1(s_bi, DType::I32, 30), t2(s_ti, DType::I32, 8, 8),
                    t2(s_bm, DType::I32, 10, 256), t1(dum, DType::F32, 64), t2(s_xt, DType::BF16, 2048, 240),
                    t2(s_ts, DType::I32, 8, 8), t1(dum, DType::I32, 64),
                };
                const std::array<uint32_t, 4> sg = {0u, 30u, 8u, 5u | (1u << 3) | (skip_pad ? (1u << 4) : 0u) | (1u << 5)};
                pl->add_tpc(isa_moe_bat, tg, sg, 240, 24, -1, 0u, -1);
                pl->prepare(); return pl;
            };
            auto make_r8_m6 = [&](uint32_t split_c) {
                auto pl = std::make_unique<DirectPlan>(rt); pl->set_host_code(true);
                std::array<DirectTpcTensor, 8> t6 = {
                    t2(s_dn, DType::BF16, 2048, 240), t2(s_xt, DType::BF16, 2048, 8), t1(A1, DType::BF16, 2048),
                    t2(s_ts, DType::I32, 8, 8), t2(s_tw, DType::F32, 8, 8), t2(s_bo, DType::BF16, 2048, 8),
                    t2(A2, DType::F32, 2048, 8), t2(s_bo, DType::BF16, 2048, 8),
                };
                const std::array<uint32_t, 4> s6 = {8u, split_c, 0u, 6u | (1u << 3) | (1u << 5)};
                pl->add_tpc(isa_moe_bat, t6, s6, 8u * split_c, 24, -1, 0u, -1);
                pl->prepare(); return pl;
            };
            auto make_r8_core = [&](bool host_code, bool use_2b, bool with_m56hc, int chain_n, bool with_tags) {
                auto pl = std::make_unique<DirectPlan>(rt);
                pl->set_host_code(host_code);
                int sob = 0, prev_s = -1; uint32_t prev_t = 0;
                for (int c = 0; c < chain_n; ++c) {
                    const bool last = (c == chain_n - 1);
                    const uint64_t lo = w_base + uint64_t((c & 1) * 30) * 6291456ull;
                    auto eg = [&](int i) { return lo + uint64_t(i) * 6291456ull; };
                    auto ed = [&](int i) { return eg(i) + 4194304ull; };
                    auto xt = [&](int i) { return s_xt + uint64_t(i) * 8ull * 4096ull; };
                    auto sg = [&](int i) { return s_gu + uint64_t(i) * 8ull * 2048ull; };
                    auto sh = [&](int i) { return s_h  + uint64_t(i) * 8ull * 1024ull; };
                    auto sd = [&](int i) { return s_dn + uint64_t(i) * 8ull * 4096ull; };
                    auto pt = [&](int idx) -> std::array<int, 4> { return with_tags ? std::array<int, 4>{-1, idx, -1, -1} : std::array<int, 4>{-1, -1, -1, -1}; };
                    const int s_ga = with_m56hc ? sob++ : -1;
                    if (with_m56hc) {
                        std::array<DirectTpcTensor, 8> tg = {
                            t2(s_xt, DType::BF16, 2048, 8), t1(s_bi, DType::I32, 30), t2(s_ti, DType::I32, 8, 8),
                            t2(s_bm, DType::I32, 10, 256), t1(dum, DType::F32, 64), t2(s_xt, DType::BF16, 2048, 240),
                            t2(s_ts, DType::I32, 8, 8), t1(dum, DType::I32, 64),
                        };
                        const std::array<uint32_t, 4> sg5 = {0u, 30u, 8u, 5u | (1u << 3) | (1u << 4) | (1u << 5)};
                        pl->add_tpc(isa_moe_bat, tg, sg5, 240, 24, prev_s, prev_t, s_ga);
                        prev_s = s_ga; prev_t = 24u;
                    }
                    const int Ka = use_2b ? 14 : 30;
                    const int Kb = 30 - Ka;
                    const int s_guA = sob++, s_guB = use_2b ? sob++ : -1;
                    const int s_swA = sob++, s_swB = use_2b ? sob++ : -1;
                    const int s_dn_all = (with_m56hc || !last) ? sob++ : -1;
                    for (int p = 0; p < Ka / 2; ++p)
                        pl->add_mme_pair(m_gu8, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                         p == 0 ? prev_s : -1, p == 0 ? prev_t : 0u, s_guA, pt(4*p), pt(4*p+2));
                    if (use_2b)
                        for (int p = Ka / 2; p < 15; ++p)
                            pl->add_mme_pair(m_gu8, xt(2*p), eg(2*p), sg(2*p), xt(2*p+1), eg(2*p+1), sg(2*p+1),
                                             -1, 0u, s_guB, pt(4*p), pt(4*p+2));
                    std::array<DirectTpcTensor, 8> twA = {
                        t2(sg(0), DType::BF16, 1024, uint32_t(Ka) * 8u), t1(dum, DType::F32, 64), t1(dum, DType::F32, 64),
                        t1(dum, DType::I32, 64), t1(dum, DType::F32, 64), t2(sh(0), DType::BF16, 512, uint32_t(Ka) * 8u),
                        t1(dum, DType::F32, 64), t1(dum, DType::I32, 64),
                    };
                    const std::array<uint32_t, 4> sw = {0, 0, 0, 2};
                    pl->add_tpc(isa_moe_ex, twA, sw, uint32_t(Ka) * 8u, 24, s_guA, uint32_t(Ka) * m_gu8.signal_count, s_swA);
                    if (use_2b) {
                        std::array<DirectTpcTensor, 8> twB = twA;
                        twB[0] = t2(sg(Ka), DType::BF16, 1024, uint32_t(Kb) * 8u);
                        twB[5] = t2(sh(Ka), DType::BF16, 512,  uint32_t(Kb) * 8u);
                        pl->add_tpc(isa_moe_ex, twB, sw, uint32_t(Kb) * 8u, 24, s_guB, uint32_t(Kb) * m_gu8.signal_count, s_swB);
                    }
                    for (int p = 0; p < Ka / 2; ++p)
                        pl->add_mme_pair(m_dn8, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                         p == 0 ? s_swA : -1, p == 0 ? 24u : 0u, s_dn_all, pt(4*p+1), pt(4*p+3));
                    if (use_2b)
                        for (int p = Ka / 2; p < 15; ++p)
                            pl->add_mme_pair(m_dn8, sh(2*p), ed(2*p), sd(2*p), sh(2*p+1), ed(2*p+1), sd(2*p+1),
                                             p == Ka / 2 ? s_swB : -1, p == Ka / 2 ? 24u : 0u, s_dn_all, pt(4*p+1), pt(4*p+3));
                    prev_s = s_dn_all; prev_t = 30u * m_dn8.signal_count;
                    if (with_m56hc) {
                        const int s_m6 = sob++;
                        const int s_hc = last ? -1 : sob++;
                        std::array<DirectTpcTensor, 8> t6 = {
                            t2(s_dn, DType::BF16, 2048, 240), t2(s_xt, DType::BF16, 2048, 8), t1(A1, DType::BF16, 2048),
                            t2(s_ts, DType::I32, 8, 8), t2(s_tw, DType::F32, 8, 8), t2(s_bo, DType::BF16, 2048, 8),
                            t2(A2, DType::F32, 2048, 8), t2(s_bo, DType::BF16, 2048, 8),
                        };
                        const std::array<uint32_t, 4> s6 = {8u, 1u, 0u, 6u | (1u << 3) | (1u << 5)};
                        pl->add_tpc(isa_moe_bat, t6, s6, 8, 24, prev_s, prev_t, s_m6);
                        std::array<DirectTpcTensor, 6> ti = {
                            t2(A0, DType::BF16, 8192, 8), t2(s_bo, DType::BF16, 2048, 8), t2(s_al, DType::F32, 4, 8),
                            t1(dum, DType::F32, 64), t2(A0, DType::BF16, 8192, 8), t1(dum, DType::F32, 64),
                        };
                        const std::array<uint32_t, 2> si = {eps_u, 3u};
                        pl->add_tpc(isa_hc_ne, ti, si, 32, 24, s_m6, 8u, s_hc);
                        prev_s = s_hc; prev_t = 24u;
                    }
                }
                pl->prepare(); return pl;
            };
            auto m5_0 = make_r8_m5(false), m5_1 = make_r8_m5(true);
            auto m6_1 = make_r8_m6(1), m6_2 = make_r8_m6(2), m6_4 = make_r8_m6(4);
            auto r8_hbm2 = make_r8_core(false, true,  false, 2, false);
            auto r8_hbm1 = make_r8_core(false, true,  false, 1, false);
            auto r8_hc1  = make_r8_core(true,  true,  false, 1, true);
            auto r8_full_hbm = make_r8_core(false, true, true, 1, true);
            auto r8_full_hc  = make_r8_core(true,  true, true, 1, true);
            auto r8_full_1b  = make_r8_core(true,  false,true, 1, true);
            // Time 60x patch_addr CPU overhead
            auto tp0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 200; ++it) {
                for (int i = 0; i < 60; ++i) r8_full_hc->patch_addr(i, w_base + uint64_t(i) * 4096ull);
            }
            const double patch60_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / 200.0;
            std::printf("  R=8 K=30 stages: Mode5(zero)=%.1f  Mode5(skip)=%.1f  Mode6(sc1)=%.1f  Mode6(sc2)=%.1f  Mode6(sc4)=%.1f  patch60=%.1f us\n",
                        bench_plan(*m5_0, 5, 30), bench_plan(*m5_1, 5, 30),
                        bench_plan(*m6_1, 5, 30), bench_plan(*m6_2, 5, 30), bench_plan(*m6_4, 5, 30), patch60_us);
            std::printf("  R=8 K=30 core  : HBM_2ch=%.1f  HBM_1pl=%.1f  HOST_1pl=%.1f | FULL HBM=%.1f  HOST(2b)=%.1f  HOST(1b)=%.1f us/L\n",
                        bench_plan(*r8_hbm2, 5, 20) / 2.0, bench_plan(*r8_hbm1, 5, 20), bench_plan(*r8_hc1, 5, 20),
                        bench_plan(*r8_full_hbm, 5, 20), bench_plan(*r8_full_hc, 5, 20), bench_plan(*r8_full_1b, 5, 20));
        }
    }
    return 0;
}
