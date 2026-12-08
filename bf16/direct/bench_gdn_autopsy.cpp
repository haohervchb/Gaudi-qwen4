// SPDX-License-Identifier: Apache-2.0
// Step 1 Warroom Micro-Autopsy: Zero-Host-Overhead (10x-20x chained in-plan) exact on-device timings
// for EVERY GDN v2 Core stage (F32 vs BF16, SRAM vs HBM, R=512 & R=1024) + GDN Projections & HC on Card 1!
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_gdn_pf_v2.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_bf16;

namespace {
constexpr int kTargetModuleId      = 1;
const std::string kScalCfgPath = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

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
inline uint32_t f32_bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

double bench_med(DirectPlan& pl, int warm = 5, int iters = 25) {
    for (int i = 0; i < warm; ++i) pl.run();
    std::vector<double> ts; ts.reserve(iters);
    for (int i = 0; i < iters; ++i) ts.push_back(pl.run());
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}
} // namespace

int main() {
    DeviceSession sess(kScalCfgPath, kTargetModuleId, false);
    DirectRuntime rt(sess.id());
    const uint64_t sbase = rt.sram_base() + 2ull * 1024 * 1024;
    printf("[AUTOPSY] Card 1 ready: SRAM base=0x%llx avail=%.1f MiB sob=%u\n",
           (unsigned long long)sbase, double(rt.sram_size() - 2ull * 1024 * 1024) / (1024.0 * 1024.0), rt.sob_count());

    Qwen4GdnPrefillV2 gdn(rt,
        qwen4_direct::bf16_path("kernels/build_gdnv2_turbo"),
        qwen4_direct::bf16_path("direct/mme_descs_gdnv2"));

    const std::string mdir = qwen4_direct::bf16_path("direct/mme_descs/");
    auto ld_mme = [&](const std::string& n) { return MmeTemplate::load_dir(mdir + n); };

    DeviceMem d_hbm(sess.id(), 512ull * 1024 * 1024);
    DeviceMem d_wgt(sess.id(), 256ull * 1024 * 1024);
    DeviceMem d_dum(sess.id(), 65536);

    const uint64_t h0 = d_hbm.addr();
    const uint64_t h32 = h0 + 32ull * 1024 * 1024;
    const uint64_t h64 = h0 + 64ull * 1024 * 1024;
    const uint64_t h96 = h0 + 96ull * 1024 * 1024;
    const uint64_t h128 = h0 + 128ull * 1024 * 1024;
    const uint64_t h192 = h0 + 192ull * 1024 * 1024;

    const uint64_t s0  = sbase;
    const uint64_t s4  = s0 + 4ull * 1024 * 1024;
    const uint64_t s8  = s0 + 8ull * 1024 * 1024;
    const uint64_t s16 = s0 + 16ull * 1024 * 1024;
    const uint64_t s24 = s0 + 24ull * 1024 * 1024;
    const uint64_t s28 = s0 + 28ull * 1024 * 1024;
    const uint64_t s32 = s0 + 32ull * 1024 * 1024;
    const uint32_t eps_u = f32_bits(1e-6f);
    const DirectTpcTensor dum = t1(d_dum.addr(), DType::F32, 64);

    // 1. Measure exact per-stage on-device times (N_REP = 16 back-to-back chained via SOB -> ZERO host sync!)
    printf("\n=== 1. ZERO-HOST-OVERHEAD PER-STAGE GDN v2 AUTOPSY (16x chained, R=512 N=4 & R=1024 N=8) ===\n");
    constexpr int REP = 16;

    auto bench_tpc_rep = [&](const char* name, uint32_t R_tok, auto emit_one) {
        DirectPlan pl(rt);
        pl.set_host_code(false);
        for (int i = 0; i < REP; ++i) {
            int w = (i == 0) ? -1 : (i - 1);
            uint32_t wt = (i == 0) ? 0u : 24u;
            int s = (i + 1 < REP) ? i : -1;
            emit_one(pl, w, wt, s);
        }
        pl.prepare();
        double us = bench_med(pl, 5, 25) / double(REP);
        printf("  %-44s : %6.2f us/L  | 30L = %5.2f us/tok\n", name, us, us * 30.0 / double(R_tok));
    };

    auto bench_mme_rep = [&](const char* name, uint32_t R_tok, const MmeTemplate& m, uint64_t a, uint64_t b, uint64_t c, int mult = 1) {
        DirectPlan pl(rt);
        pl.set_host_code(false);
        int sob = 0;
        for (int i = 0; i < REP; ++i) {
            for (int k = 0; k < mult; ++k) {
                int w = (sob == 0) ? -1 : (sob - 1);
                uint32_t wt = (sob == 0) ? 0u : m.signal_count;
                int s = (i == REP - 1 && k == mult - 1) ? -1 : sob++;
                pl.add_mme(m, a, b, c, 0, w, wt, s);
            }
        }
        pl.prepare();
        double us = bench_med(pl, 5, 25) / double(REP);
        printf("  %-44s : %6.2f us/L  | 30L = %5.2f us/tok\n", name, us, us * 30.0 / double(R_tok));
    };

    // R = 512 (N = 4, 100% SRAM Phase 1)
    bench_tpc_rep("R=512  TPC ab_gcum (grid=128 ->SRAM)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> ta = {
            t2(h0, DType::F32, 64, 512), t1(h32, DType::F32, 32), t1(h32 + 256, DType::F32, 32),
            dum, dum, dum, dum, dum, dum,
            t3(s32, DType::F32, 128, 32, 4), t3(s32 + 65536, DType::F32, 128, 32, 4), t3(s32 + 131072, DType::F32, 128, 32, 4),
            dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_ab_gcum(), ta, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 4u}, 128u, 24u, w, wt, s);
    });
    bench_tpc_rep("R=512  TPC conv_l2 F32 ->SRAM (grid=256)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tc = {
            t2(h0, DType::BF16, 8192, 512), t2(h32, DType::F32, 8192, 4), t2(h32 + 131072, DType::BF16, 8192, 3),
            t3(s32 + 65536, DType::F32, 128, 32, 4), t3(s32 + 131072, DType::F32, 128, 32, 4), dum, dum, dum, dum,
            t4(s0, DType::F32, 128, 128, 16, 4), t4(s4, DType::F32, 128, 128, 16, 4),
            t4(s8, DType::F32, 128, 128, 32, 4), t4(s16, DType::F32, 128, 128, 32, 4),
            t2(h32 + 262144, DType::BF16, 8192, 3), dum, dum,
        };
        pl.add_tpc(gdn.isa_conv_l2(false), tc, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 0u}, 256u, 24u, w, wt, s);
    });
    bench_tpc_rep("R=512  TPC conv_l2 BF16 ->SRAM (grid=256)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tc = {
            t2(h0, DType::BF16, 8192, 512), t2(h32, DType::F32, 8192, 4), t2(h32 + 131072, DType::BF16, 8192, 3),
            t3(s32 + 65536, DType::F32, 128, 32, 4), t3(s32 + 131072, DType::F32, 128, 32, 4), dum, dum, dum, dum,
            t4(s0, DType::BF16, 128, 128, 16, 4), t4(s4, DType::BF16, 128, 128, 16, 4),
            t4(s8, DType::BF16, 128, 128, 32, 4), t4(s16, DType::BF16, 128, 128, 32, 4),
            t2(h32 + 262144, DType::BF16, 8192, 3), dum, dum,
        };
        pl.add_tpc(gdn.isa_conv_l2(true), tc, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 64u | 128u}, 256u, 24u, w, wt, s);
    });
    bench_mme_rep("R=512  MME kkt+qkt B64 F32 (SRAM)", 512, gdn.mme_kkt(4, false), s4, s4, s24, 2);
    bench_mme_rep("R=512  MME kkt+qkt B64 BF16->F32 (SRAM)", 512, gdn.mme_kkt(4, true), s4, s4, s24, 2);
    bench_tpc_rep("R=512  TPC tril32 (grid=256, SRAM)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tt = {
            t4(s24, DType::F32, 128, 128, 16, 4), t3(s32, DType::F32, 128, 32, 4), t3(s32 + 65536, DType::F32, 128, 32, 4),
            dum, dum, dum, dum, dum, dum,
            t3(s0, DType::F32, 32, 32, 256), t3(s0 + 1048576, DType::F32, 32, 32, 256),
            t3(s0 + 2097152, DType::F32, 32, 32, 256), t3(s4, DType::F32, 64, 64, 128), dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_tril32(), tt, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 1u}, 256u, 24u, w, wt, s);
    });
    bench_mme_rep("R=512  MME dbl32 B256 x2 F32 (SRAM)", 512, gdn.mme_dbl32(4), s0, s0 + 1048576, s24, 2);
    bench_tpc_rep("R=512  TPC pack64 (grid=256, SRAM)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tp = {
            t3(s0, DType::F32, 32, 32, 256), t3(s0 + 1048576, DType::F32, 32, 32, 256), t3(s24, DType::F32, 32, 32, 256),
            dum, dum, dum, dum, dum, dum,
            t3(s24 + 2097152, DType::F32, 64, 64, 128), t3(s28, DType::F32, 64, 64, 128), dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_pack(), tp, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 2u}, 256u, 24u, w, wt, s);
    });
    bench_mme_rep("R=512  MME dbl64 B128 x2 F32 (SRAM)", 512, gdn.mme_dbl64(4), s4, s28, s0, 2);
    bench_tpc_rep("R=512  TPC pack128 F32->SRAM (grid=256)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tp = {
            t3(s24 + 2097152, DType::F32, 64, 64, 128), t3(s28, DType::F32, 64, 64, 128), t3(s24, DType::F32, 64, 64, 128),
            dum, dum, dum, dum, dum, dum, t3(s0, DType::F32, 128, 128, 128), dum, dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_pack(), tp, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 2u | (1u << 3)}, 256u, 24u, w, wt, s);
    });
    bench_mme_rep("R=512  MME lu B128 x2 F32 (SRAM->HBM)", 512, gdn.mme_lu(4, false), s0, s8, h64, 2);
    bench_mme_rep("R=512  MME lu B128 x2 BF16->F32 (SRAM->HBM)", 512, gdn.mme_lu(4, true), s0, s8, h64, 2);
    bench_mme_rep("R=512  MME lu B128 x2 BF16->F32 (SRAM->SRAM)", 512, gdn.mme_lu(4, true), s0, s8, s16, 2);
    bench_tpc_rep("R=512  TPC prep_qk F32->HBM (grid=256)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tp = {
            t4(s0, DType::F32, 128, 128, 16, 4), t4(s4, DType::F32, 128, 128, 16, 4), dum, t3(s32, DType::F32, 128, 32, 4),
            dum, dum, dum, dum, dum, t4(h64, DType::F32, 128, 128, 32, 4), t4(h96, DType::F32, 128, 128, 32, 4),
            dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_prep(false), tp, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 2u | (2u << 3)}, 256u, 24u, w, wt, s);
    });
    bench_tpc_rep("R=512  TPC prep_qkd BF16->HBM (grid=256)", 512, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tp = {
            dum, dum, t4(s24, DType::F32, 128, 128, 16, 4), t3(s32, DType::F32, 128, 32, 4),
            dum, dum, dum, dum, dum, dum, dum, t4(h128, DType::BF16, 128, 128, 32, 4), dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_prep(true), tp, std::array<uint32_t, 4>{eps_u, eps_u, 4u, 2u | (3u << 3) | 32u}, 256u, 24u, w, wt, s);
    });
    // Phase 2 per-chunk (reported x4 for R=512)
    bench_mme_rep("1ch    MME ws B32 F32 (SRAMxSRAM->SRAM)", 128, gdn.mme_ws(false), s0, s4, s8, 1);
    bench_mme_rep("1ch    MME ws B32 BF16->F32 (SRAMxSRAM->SRAM)", 128, gdn.mme_ws(true), s0, s4, s8, 1);
    bench_mme_rep("1ch    MME ws B32 F32 (HBMxSRAM->SRAM)", 128, gdn.mme_ws(false), h64, s4, s8, 1);
    bench_mme_rep("1ch    MME kvn B32 F32 (SRAMxSRAM->SRAM)", 128, gdn.mme_kvn(false), s0, s4, s8, 1);
    bench_mme_rep("1ch    MME kvn B32 BF16->F32 (SRAMxSRAM->SRAM)", 128, gdn.mme_kvn(true), s0, s4, s8, 1);
    bench_tpc_rep("1ch    TPC v_new F32 (SRAM->SRAM)", 128, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tv = {
            t3(s0, DType::F32, 128, 128, 32), t3(s4, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum, dum,
            t3(s8, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_comb(), tv, std::array<uint32_t, 4>{eps_u, eps_u, 0u, 3u}, 256u, 24u, w, wt, s);
    });
    bench_tpc_rep("1ch    TPC v_new BF16 (HBM+SRAM->SRAM)", 128, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> tv = {
            t3(h64, DType::F32, 128, 128, 32), t3(s4, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum, dum,
            t3(s8, DType::BF16, 128, 128, 32), dum, dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_comb(), tv, std::array<uint32_t, 4>{eps_u, eps_u, 0u, 3u | 64u}, 256u, 24u, w, wt, s);
    });
    bench_tpc_rep("1ch    TPC S_update F32 (SRAM->SRAM)", 128, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> ts = {
            dum, dum, t3(s0, DType::F32, 128, 128, 32), t3(s32, DType::F32, 128, 32, 4), t3(s4, DType::F32, 128, 128, 32),
            dum, dum, dum, dum, dum, t3(s0, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_comb(), ts, std::array<uint32_t, 4>{eps_u, eps_u, 0u, 3u | (1u << 3)}, 256u, 24u, w, wt, s);
    });
    bench_tpc_rep("1ch    TPC out_norm (SRAM->HBM)", 128, [&](DirectPlan& pl, int w, uint32_t wt, int s) {
        std::array<DirectTpcTensor, 16> to = {
            dum, dum, dum, dum, dum, t3(s0, DType::F32, 128, 128, 32), t3(s4, DType::F32, 128, 128, 32),
            t2(h0, DType::BF16, 4096, 512), t1(h32, DType::F32, 128), dum, dum, t2(h192, DType::BF16, 4096, 512),
            dum, dum, dum, dum,
        };
        pl.add_tpc(gdn.isa_comb(), to, std::array<uint32_t, 4>{eps_u, eps_u, 0u, 3u | (2u << 3)}, 256u, 24u, w, wt, s);
    });

    // 2. Full GDN v2 Core (2x chained @ R=512, 1x @ R=1024)
    printf("\n=== 2. GDN v2 CORE ===\n");
    for (uint32_t R : {512u, 1024u}) {
        for (int pm = 0; pm < 3; ++pm) {
            const char* pname = (pm == 0) ? "F32" : (pm == 1 ? "HybridF32St" : "FastBF16");
            Qwen4GdnPrefillV2::IOAddrs io{};
            io.qkv_raw = h0; io.conv_w = h32; io.conv_b = d_dum.addr();
            io.hist_in = h32 + 131072; io.hist_out = h32 + 262144;
            io.ab_in = h32 + 524288; io.neg_exp_a = h32 + 1048576; io.dt_bias = h32 + 1048832;
            io.z_in = h32 + 2097152; io.norm_w = h32 + 1049088;
            io.state_in = h32 + 16777216; io.state_out = h32 + 16777216;
            io.out_bf16 = h192; io.dummy = d_dum.addr();
            Qwen4GdnPrefillV2::Options opt{};
            opt.R = R; opt.ab_precomputed = true;
            opt.precision = static_cast<Qwen4GdnPrefillV2::Precision>(pm);

            DirectPlan pl(rt); pl.set_host_code(false);
            int sob = 0, w = -1; uint32_t wt = 0;
            const int NCH = (R == 512u) ? 2 : 1;
            for (int c = 0; c < NCH; ++c) {
                int sig = (c + 1 < NCH) ? sob++ : -1;
                auto [fs, ft] = gdn.append_gdn_core(pl, io, sbase, h64, opt, sob, w, wt, sig);
                w = fs; wt = ft;
            }
            pl.prepare();
            double us = bench_med(pl, 3, 15) / double(NCH);
            printf("  [GDN v2 Core R=%4u %-11s] %6.2f us/L  | 30L = %5.2f us/tok\n", R, pname, us, us * 30.0 / double(R));
        }
    }

    // 3. Cold-HBM GDN Projections & HC GEMMs (4x rotating weight banks = 192 MiB >> 48 MiB L2!)
    printf("\n=== 3. COLD-HBM GDN PROJECTIONS & HC MME BENCHMARKS ===\n");
    auto bench_proj = [&](const char* name, uint32_t R_tok, const std::string& mname, uint64_t a, uint64_t w_stride, uint64_t c) {
        auto m = ld_mme(mname);
        DirectPlan pl(rt); pl.set_host_code(false);
        const int nrot = 4, reps = 8;
        int sob = 0;
        for (int i = 0; i < reps; ++i) {
            int w = (i == 0) ? -1 : (sob - 1);
            uint32_t wt = (i == 0) ? 0u : m.signal_count;
            int s = (i + 1 < reps) ? sob++ : -1;
            pl.add_mme(m, a, d_wgt.addr() + uint64_t(i % nrot) * w_stride, c, 0, w, wt, s);
        }
        pl.prepare();
        double us = bench_med(pl, 3, 20) / double(reps);
        printf("  %-44s : %6.2f us/L  | 30L = %5.2f us/tok\n", name, us, us * 30.0 / double(R_tok));
    };

    const uint64_t ws64 = 64ull * 1024 * 1024;
    bench_proj("R=512  in_proj_qkv   (2048->8192) COLD",   512, "gemm_2048x8192_bf16_R512",  h0, ws64, h64);
    bench_proj("R=512  in_proj_z     (2048->4096) COLD",   512, "gemm_2048x4096_bf16_R512",  h0, ws64, h64);
    bench_proj("R=512  in_proj_ab    (2048->64)   COLD",   512, "gdn_ab_f32_R512",           h0, ws64, h64);
    bench_proj("R=512  FUSED qkv+z+ab(2048->12352)COLD",   512, "gemm_2048x12352_bf16_R512", h0, ws64, h64);
    bench_proj("R=512  out_proj      (4096->2048) COLD",   512, "gemm_4096x2048_bf16_R512",  h0, ws64, h64);
    bench_proj("R=512  hc_down       (8192->512)  COLD",   512, "hc_down_bf16_R512",         s0, ws64, s16);
    bench_proj("R=512  hc_up         (512->8192)  COLD",   512, "hc_up_bf16_R512",           s16, ws64, s0);
    bench_proj("R=512  hc_inj        (8192->4)    COLD",   512, "hc_inj_f32_R512",           s0, ws64, s24);

    bench_proj("R=1024 in_proj_qkv   (2048->8192) COLD",  1024, "gemm_2048x8192_bf16_R1024", h0, ws64, h64);
    bench_proj("R=1024 in_proj_z     (2048->4096) COLD",  1024, "gemm_2048x4096_bf16_R1024", h0, ws64, h64);
    bench_proj("R=1024 in_proj_ab    (2048->64)   COLD",  1024, "gdn_ab_f32_R1024",          h0, ws64, h64);
    bench_proj("R=1024 out_proj      (4096->2048) COLD",  1024, "gemm_4096x2048_bf16_R1024", h0, ws64, h64);
    bench_proj("R=1024 hc_down       (8192->512)  COLD",  1024, "hc_down_bf16_R1024",        s0, ws64, s16);
    bench_proj("R=1024 hc_up         (512->8192)  COLD",  1024, "hc_up_bf16_R1024",          s16, ws64, s0);
    bench_proj("R=1024 hc_inj        (8192->4)    COLD",  1024, "hc_inj_f32_R1024",          s0, ws64, s24);

    return 0;
}
