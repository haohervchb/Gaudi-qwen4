// SPDX-License-Identifier: Apache-2.0
// Prefill-V5 Zero-Runtime-Compile Production Helpers (Tracks 1 & 3):
//   - PfV5Scratch: Immortal per-runtime HBM + pinned HostMem scratch for V5-TURBO GDN,
//     V5 MoE 4K/8K, and lazy 8K Hybrid Mega-Chunk buffers.
//   - V5ScatterPool16T: Idle-sleeping 16-thread AVX-512 compact histogram + scatter pool
//     emitting packed uint32 (tok16 | wt_bf16<<16) + 4-int slot_hdr.
//   - V5MoeProfileCache: Pre-compiled canonical mixed-cap primary plans + fixed residual
//     overflow plans + shared finalize plan (ZERO runtime DirectPlan::prepare(), 100%
//     mathematical fit guarantee across all routing distributions at T=4096 and T=8192).
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_sram.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4_direct {
namespace pf_v5 {

using ep4_direct::DType;
using ep4_direct::DeviceMem;
using ep4_direct::DirectPlan;
using ep4_direct::DirectRuntime;
using ep4_direct::DirectTpcTensor;
using ep4_direct::HostMem;
using ep4_direct::MmeTemplate;

inline constexpr uint32_t kH        = Qwen4Dims::H;          // 2048
inline constexpr uint32_t kHcDim    = Qwen4Dims::HC_DIM;     // 8192
inline constexpr uint32_t kMoeE     = Qwen4Dims::MOE_E;      // 256
inline constexpr uint32_t kMoeTopk  = Qwen4Dims::MOE_TOPK;   // 8
inline constexpr uint32_t kMoeI     = Qwen4Dims::MOE_I;      // 512
inline constexpr uint32_t kMoe2I    = Qwen4Dims::MOE_2I;     // 1024
inline constexpr uint32_t kMaxSlots = 512u;
inline constexpr uint32_t kHdrRows  = kMaxSlots / 8u;        // 64 rows x 64 ints = 16 KiB
inline constexpr size_t   kHdrBytes = size_t(kHdrRows) * 64u * 4u;
inline constexpr uint32_t kResSlotBase = 352u;               // Primary: [0..351], Residual: [352..511] (160 slots)
inline constexpr uint32_t kMaxSb    = 12u;
inline constexpr uint32_t kMaxGrpsPerPlan = 48u;
inline constexpr uint32_t kResDnBase16k   = 163840u;         // Primary 16K d_dn_all rows [0..163839]
inline constexpr uint32_t kMaxDnRows16k   = 245760u;         // Primary + up to 22x7=154x512 residual rows (960 MiB HBM, 960 KiB SRAM hs)

inline bool pf_v11_moe_pair_enabled() noexcept {
    static const bool en = []() {
        const char* ev = std::getenv("QWEN4_PF_V11_MOE_PAIR");
        return (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
    }();
    return en;
}

inline bool pf_v11_moe_pair_cap_ok(uint32_t cap) noexcept {
    return cap == 16u || cap == 32u || cap == 48u || cap == 64u ||
           cap == 80u || cap == 96u || cap == 112u || cap == 128u;
}

inline DirectTpcTensor t1d(uint64_t a, DType dt, uint32_t d0) { return {a, dt, 1u, {d0, 1, 1, 1, 1}}; }
inline DirectTpcTensor t2d(uint64_t a, DType dt, uint32_t d0, uint32_t d1) { return {a, dt, 2u, {d0, d1, 1, 1, 1}}; }

struct SobBookV5 {
    static constexpr int kRing = 120;
    std::array<uint32_t, kRing> cnt{};
    int cur = 0;
    int alloc() noexcept { int s = cur; cur = (cur + 1) % kRing; return s; }
    void add(int id, uint32_t n) noexcept { if (id >= 0) cnt[size_t(id)] += n; }
    uint32_t get(int id) const noexcept { return (id >= 0) ? cnt[size_t(id)] : 0u; }
};

inline void add_tpc_v5(DirectPlan& pl, SobBookV5& sb, uint64_t isa,
                       std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
                       uint32_t work, uint32_t max_tpcs, int ws, int ss,
                       std::span<const int> addr_tags = {}, std::span<const int> srf_tags = {},
                       uint32_t tpc_cmd = 0xfu) {
    pl.add_tpc(isa, ts, srfs, work, max_tpcs, ws, sb.get(ws), ss, tpc_cmd, addr_tags, srf_tags);
    sb.add(ss, std::min(work, max_tpcs));
}

inline void add_mme_v5(DirectPlan& pl, SobBookV5& sb, const MmeTemplate& tmpl,
                       uint64_t a, uint64_t b, uint64_t c, int ws, int ss,
                       std::array<int, 4> tags = {-1, -1, -1, -1}) {
    pl.add_mme(tmpl, a, b, c, 0, ws, sb.get(ws), ss, tags);
    sb.add(ss, tmpl.signal_count);
}

inline void add_mme_pair_v5(DirectPlan& pl, SobBookV5& sb, const MmeTemplate& tmpl,
                            uint64_t a0, uint64_t b0, uint64_t c0,
                            uint64_t a1, uint64_t b1, uint64_t c1,
                            int ws, int ss,
                            std::array<int, 4> tags0 = {-1, -1, -1, -1},
                            std::array<int, 4> tags1 = {-1, -1, -1, -1}) {
    pl.add_mme_pair(tmpl, a0, b0, c0, a1, b1, c1, ws, sb.get(ws), ss, tags0, tags1);
    sb.add(ss, tmpl.signal_count * 2u);
}

// =============================================================================
// 1. Immortal Per-Runtime V5 Shared HBM + Pinned Host Scratch
// =============================================================================
struct PfV5Scratch {
    // Track 1: V5-TURBO GDN double-buffered HBM scratch (~104 MiB) + Track 3 MoE HBM scratch (~30 MiB)
    DeviceMem base_arena;
    uint64_t  h_kd[2]         = {};
    uint64_t  h_qq[2]         = {};
    uint64_t  h_oo[2]         = {};
    uint64_t  d_gnbf          = 0;
    uint64_t  d_gnf8          = 0;
    uint64_t  d_gns           = 0;
    uint64_t  d_shg           = 0;   // float[8192] precomputed sh_gate_sig
    uint64_t  d_hbm_compact   = 0;   // 512 KiB HBM compact hdr+mw
    uint64_t  d_s13_bf16_hbm  = 0;
    uint64_t  d_s2_bf16_hbm   = 0;
    uint64_t  d_x_pool_hbm    = 0;
    uint64_t  d_gu_raw_hbm    = 0;
    uint64_t  d_hq_tile_hbm   = 0;
    uint64_t  d_out_raw_hbm   = 0;

    // Pinned 512 KiB host DMA buffer for HBM-meta compact upload (zero memcpy!)
    HostMem   h_compact_pin;

    // Lazy V5 Multi-Tile FP8 Indexer HBM survivor buffers (64 MiB total, allocated once on first >32K ctx!)
    static constexpr uint32_t kIdxSurvCap = 16384u;
    DeviceMem idx_surv_arena;
    uint64_t  d_surv_pid      = 0;
    uint64_t  d_surv_psc      = 0;

    // Lazy 8K Hybrid Mega-Chunk HBM buffers (~636 MiB total incl. 8K QSA Mega-Chunk, allocated once on first >=8192!)
    bool      has_8k          = false;
    DeviceMem arena_8k;
    uint64_t  x_a_8k          = 0;
    uint64_t  x_b_8k          = 0;
    uint64_t  alpha1_8k       = 0;
    uint64_t  alpha2_8k       = 0;
    uint64_t  mlp_in_8k       = 0;
    uint64_t  mlp_f8_8k       = 0;
    uint64_t  mlp_s_8k        = 0;
    uint64_t  sh_act_8k       = 0;
    uint64_t  sh_out_8k       = 0;
    uint64_t  moe_out_8k      = 0;
    uint64_t  q_grp_8k        = 0;
    uint64_t  idx_q_8k        = 0;
    uint64_t  qkvg_8k         = 0;
    uint64_t  attn_gated_8k   = 0;
    uint64_t  blk_ids_8k      = 0;
    uint64_t  pos_8k          = 0;
    uint64_t  ple_e_h1        = 0;

    // Lazy 16K Mega-Batch No-Scatter MoE HBM buffers (~1.42 GiB total, allocated once on first >=16384!)
    bool      has_16k         = false;
    DeviceMem arena_16k;
    uint64_t  x_a_16k         = 0;
    uint64_t  x_b_16k         = 0;
    uint64_t  alpha2_16k      = 0;
    uint64_t  mlp_in_16k      = 0;
    uint64_t  mlp_f8_16k      = 0;
    uint64_t  mlp_s_16k       = 0;
    uint64_t  sh_act_16k      = 0;
    uint64_t  sh_out_16k      = 0;
    uint64_t  moe_out_16k     = 0;
    uint64_t  ple_e_16k       = 0;  // 64 MiB: 16384 x 2048 BF16 (4 x 4K contiguous!)
    uint64_t  d_dn_all_16k    = 0;  // 768 MiB: kMaxDnRows16k x 2048 BF16
    uint64_t  d_compact_16k   = 0;  // 1 MiB: 16 KiB hdr + 512 KiB mw + 512 KiB red_meta (CONTIGUOUS for 1 single upload!)
    uint64_t  d_red_meta_16k  = 0;  // d_compact_16k + kHdrBytes + 131072*4
    uint64_t  pos_16k_m1      = 0;  // 32 KiB: positions[8192..16383] for Mega-Half 1 QSA (0 per-layer uploads!)
    HostMem   h_compact_16k_pin;    // 1.1 MiB pinned host DMA buffer (hdr + mw + red_meta in 1 shot!)

    // Per-layer zero-patch HBM-resident plan & address cache for V5 Phase-2 `g1_mega`, `Q8-S16K-HBM`,
    // and 8K per-layer per-half HBM-resident GDN (30L x 2H) & QSA_C (10L x 2H x 2 modes)!
    struct Gdn8kCached {
        std::unique_ptr<DirectPlan> p0;
        std::unique_ptr<DirectPlan> p1;
        std::unique_ptr<DirectPlan> p2;
        std::unique_ptr<DirectPlan> p3;
        uint64_t last_cs  = 0ull;
        uint64_t last_rs  = 0ull;
        uint64_t last_tap = 0ull;
        bool     sram_moe = false;
        bool     c256     = false;
    };
    struct QsaA8kCached {
        std::unique_ptr<DirectPlan> p;
        uint64_t last_k  = 0ull;
        uint64_t last_v  = 0ull;
        uint64_t last_rk = 0ull;
        uint64_t last_ck = 0ull;
        uint64_t last_ck_b = 0ull;
        uint64_t last_uck_f8 = 0ull;
        uint64_t last_uck_bf = 0ull;
    };
    struct Gdn4kCached {
        std::unique_ptr<DirectPlan> p0;
        std::unique_ptr<DirectPlan> p1;
        std::unique_ptr<DirectPlan> p2;
        std::unique_ptr<DirectPlan> p3;
        uint64_t last_xin  = 0ull;
        uint64_t last_xout = 0ull;
        uint64_t last_tki  = 0ull;
        uint64_t last_cs   = 0ull;
        uint64_t last_rs   = 0ull;
        uint64_t last_tap  = 0ull;
        int      pre_mode  = -1;
        bool     hc1_comb  = false;
        bool     sram_moe  = false;
        bool     c256      = false;
    };
    struct QsaC4kCached {
        std::unique_ptr<DirectPlan> p;
        uint64_t last_xin  = 0ull;
        uint64_t last_xout = 0ull;
        uint64_t last_tki  = 0ull;
        int      pre_mode  = -1;
    };
    struct GdnShortCached {
        std::unique_ptr<DirectPlan> p;
        uint64_t last_xin  = 0ull;
        uint64_t last_xout = 0ull;
        uint64_t last_tki  = 0ull;
        uint64_t last_cs   = 0ull;
        uint64_t last_rs   = 0ull;
        uint64_t last_tap  = 0ull;
        int      pre_mode  = -1;
        int      out_mode  = -1;
        bool     hc1_comb  = false;
        uint32_t last_srf0 = UINT32_MAX;
        uint32_t last_srf1 = UINT32_MAX;
        uint32_t last_srf5 = UINT32_MAX;
    };
    struct QsaCShortCached {
        std::unique_ptr<DirectPlan> p;
        uint64_t last_xin  = 0ull;
        uint64_t last_xout = 0ull;
        uint64_t last_tki  = 0ull;
        int      pre_mode  = -1;
    };
    std::array<std::array<Gdn8kCached, 6>, Qwen4Dims::NUM_LAYERS>                gdn_8k_pl{};
    std::array<Gdn4kCached, Qwen4Dims::NUM_LAYERS>                               gdn_4k_pl{};
    std::array<std::array<GdnShortCached, Qwen4Dims::NUM_LAYERS>, 3>             gdn_short_pl{};
    std::array<std::array<std::array<std::unique_ptr<DirectPlan>, 2>, 6>, 10>    qsa_c_8k_pl{};
    std::array<QsaC4kCached, 10>                                                 qsa_c_4k_pl{};
    std::array<std::array<QsaCShortCached, 10>, 3>                               qsa_c_short_pl{};
    std::array<std::array<std::unordered_map<uint32_t, QsaA8kCached>, 6>, 10>    qsa_a_8k_pl{};
    std::array<std::unique_ptr<DirectPlan>, Qwen4Dims::NUM_LAYERS>               pre8_pl{};
    std::array<std::unique_ptr<DirectPlan>, Qwen4Dims::NUM_LAYERS>               pre16_pl{};
    uint64_t                                                                     ple16_v11_last_conv[2] = {};
    struct V9WaveLastKv {
        uint64_t k     = 0ull;
        uint64_t v     = 0ull;
        uint32_t w_off = UINT32_MAX;
    };
    struct V9SfLast {
        uint64_t ck       = 0ull;
        uint32_t real_len = UINT32_MAX;
    };
    struct V11C2lLast {
        uint64_t ck        = 0ull;
        uint32_t n_vis_max = UINT32_MAX;
        uint32_t real_len  = UINT32_MAX;
    };
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>>   q8_plans;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> last_qsa_g1_kv;
    std::unordered_map<uint64_t, uint64_t>                      last_qsa_q8_ck;
    std::unordered_map<uint64_t, V9WaveLastKv>                  v9_wave_last_kv;
    std::unordered_map<uint64_t, V9SfLast>                      v9_sf_last;
    std::unordered_map<uint64_t, V11C2lLast>                    v11_c2l_last;
    std::array<uint8_t, 10>                                     ug_skip_rem{};
    uint64_t                                                    ple8_v11_last_conv = 0ull;

    void init_base(DirectRuntime& rt) {
        if (base_arena.addr() != 0ull) return;
        uint64_t off = 0ull;
        auto pm = [&](uint64_t bytes) -> uint64_t {
            const uint64_t p = align_up(off, 4096ull);
            off = align_up(p + bytes, 4096ull);
            return p;
        };
        const uint64_t o_kd0  = pm(16ull << 20);
        const uint64_t o_kd1  = pm(16ull << 20);
        const uint64_t o_qq0  = pm(16ull << 20);
        const uint64_t o_qq1  = pm(16ull << 20);
        const uint64_t o_oo0  = pm( 8ull << 20);
        const uint64_t o_oo1  = pm( 8ull << 20);
        const uint64_t o_gnbf = pm(32ull << 20);
        const uint64_t o_gnf8 = pm(16ull << 20);
        const uint64_t o_gns  = pm(4096ull * 4ull);
        const uint64_t o_shg  = pm(8192ull * 4ull);
        const uint64_t o_cmp  = pm(512ull << 10);
        const uint64_t o_s13  = pm(uint64_t(kMoeE) * kMoe2I * 2ull);
        const uint64_t o_s2   = pm(uint64_t(kMoeE) * kH * 2ull);
        const uint64_t o_xp   = pm(2ull * 1600ull * kH);
        const uint64_t o_gu   = pm(2ull * 1600ull * kMoe2I * 2ull);
        const uint64_t o_hq   = pm(2ull * 1600ull * kMoeI);
        const uint64_t o_out  = pm(2ull * 1600ull * kH * 2ull);

        base_arena = DeviceMem(rt.device_id(), size_t(off));
        const uint64_t b = base_arena.addr();
        h_kd[0] = b + o_kd0; h_kd[1] = b + o_kd1;
        h_qq[0] = b + o_qq0; h_qq[1] = b + o_qq1;
        h_oo[0] = b + o_oo0; h_oo[1] = b + o_oo1;
        d_gnbf = b + o_gnbf; d_gnf8 = b + o_gnf8; d_gns = b + o_gns; d_shg = b + o_shg;
        d_hbm_compact  = b + o_cmp;
        d_s13_bf16_hbm = b + o_s13;
        d_s2_bf16_hbm  = b + o_s2;
        d_x_pool_hbm   = b + o_xp;
        d_gu_raw_hbm   = b + o_gu;
        d_hq_tile_hbm  = b + o_hq;
        d_out_raw_hbm  = b + o_out;

        h_compact_pin = HostMem(rt.device_id(), 512ull << 10);
        std::memset(h_compact_pin.data(), 0, 512ull << 10);
    }

    void ensure_idx_surv(DirectRuntime& rt) {
        if (d_surv_pid != 0ull) return;
        const uint64_t one = align_up(uint64_t(kIdxSurvCap) * 512ull * 4ull + 65536ull, 4096ull);
        idx_surv_arena = DeviceMem(rt.device_id(), size_t(2ull * one));
        d_surv_pid = idx_surv_arena.addr();
        d_surv_psc = d_surv_pid + one;
    }

    void ensure_8k(DirectRuntime& rt) {
        if (has_8k) return;
        uint64_t off = 0ull;
        auto pm = [&](uint64_t bytes) -> uint64_t {
            const uint64_t p = align_up(off, 4096ull);
            off = align_up(p + bytes, 4096ull);
            return p;
        };
        constexpr uint64_t T8 = 8192ull;
        const uint64_t o_xa  = pm(T8 * kHcDim * 2ull);
        const uint64_t o_xb  = pm(T8 * kHcDim * 2ull);
        const uint64_t o_a1  = pm(T8 * 4ull * 4ull);
        const uint64_t o_a2  = pm(T8 * 4ull * 4ull);
        const uint64_t o_mi  = pm(T8 * kH * 2ull);
        const uint64_t o_mf8 = pm(T8 * kH);
        const uint64_t o_ms  = pm(T8 * 4ull);
        const uint64_t o_sa  = pm(T8 * Qwen4Dims::MOE_SH_I * 2ull);
        const uint64_t o_so  = pm(T8 * kH * 2ull);
        const uint64_t o_mo  = pm(T8 * kH * 2ull);
        const uint64_t o_qg  = pm(T8 * Qwen4Dims::QSA_GRP * Qwen4Dims::QSA_D * Qwen4Dims::QSA_HKV);
        const uint64_t o_iq  = pm(T8 * Qwen4Dims::QSA_IDX_HQ * Qwen4Dims::QSA_IDX_D);
        const uint64_t o_qk  = pm(T8 * Qwen4Dims::QSA_QKV_G_DIM * 2ull);
        const uint64_t o_ag  = pm(T8 * Qwen4Dims::QSA_Q_DIM * 2ull);
        const uint64_t o_bi  = pm(T8 * Qwen4Dims::QSA_IDX_BLOCKS * 4ull);
        const uint64_t o_ps  = pm(T8 * 4ull);
        const uint64_t o_pl1 = pm(4096ull * kH * 2ull);

        arena_8k = DeviceMem(rt.device_id(), size_t(off));
        const uint64_t b = arena_8k.addr();
        x_a_8k        = b + o_xa;
        x_b_8k        = b + o_xb;
        alpha1_8k     = b + o_a1;
        alpha2_8k     = b + o_a2;
        mlp_in_8k     = b + o_mi;
        mlp_f8_8k     = b + o_mf8;
        mlp_s_8k      = b + o_ms;
        sh_act_8k     = b + o_sa;
        sh_out_8k     = b + o_so;
        moe_out_8k    = b + o_mo;
        q_grp_8k      = b + o_qg;
        idx_q_8k      = b + o_iq;
        qkvg_8k       = b + o_qk;
        attn_gated_8k = b + o_ag;
        blk_ids_8k    = b + o_bi;
        pos_8k        = b + o_ps;
        ple_e_h1      = b + o_pl1;
        has_8k        = true;
    }

    void ensure_16k(DirectRuntime& rt) {
        if (has_16k) return;
        ensure_8k(rt);
        uint64_t off = 0ull;
        auto pm = [&](uint64_t bytes) -> uint64_t {
            const uint64_t p = align_up(off, 4096ull);
            off = align_up(p + bytes, 4096ull);
            return p;
        };
        constexpr uint64_t T16 = 16384ull;
        constexpr uint64_t kCompact16kBytes = uint64_t(kHdrBytes) + T16 * kMoeTopk * 4ull + T16 * kMoeTopk * 4ull;
        const uint64_t o_xa  = pm(T16 * kHcDim * 2ull);
        const uint64_t o_xb  = pm(T16 * kHcDim * 2ull);
        const uint64_t o_a2  = pm(T16 * 4ull * 4ull);
        const uint64_t o_mi  = pm(T16 * kH * 2ull);
        const uint64_t o_mf8 = pm(T16 * kH);
        const uint64_t o_ms  = pm(T16 * 4ull);
        const uint64_t o_sa  = pm(T16 * Qwen4Dims::MOE_SH_I * 2ull);
        const uint64_t o_so  = pm(T16 * kH * 2ull);
        const uint64_t o_mo  = pm(T16 * kH * 2ull);
        const uint64_t o_ple = pm(T16 * kH * 2ull);
        const uint64_t o_dn  = pm(uint64_t(kMaxDnRows16k) * kH * 2ull);
        const uint64_t o_cmp = pm(kCompact16kBytes);
        const uint64_t o_pm1 = pm(8192ull * 4ull);

        arena_16k = DeviceMem(rt.device_id(), size_t(off));
        const uint64_t b = arena_16k.addr();
        x_a_16k        = b + o_xa;
        x_b_16k        = b + o_xb;
        alpha2_16k     = b + o_a2;
        mlp_in_16k     = b + o_mi;
        mlp_f8_16k     = b + o_mf8;
        mlp_s_16k      = b + o_ms;
        sh_act_16k     = b + o_sa;
        sh_out_16k     = b + o_so;
        moe_out_16k    = b + o_mo;
        ple_e_16k      = b + o_ple;
        d_dn_all_16k   = b + o_dn;
        d_compact_16k  = b + o_cmp;
        d_red_meta_16k = d_compact_16k + uint64_t(kHdrBytes) + T16 * kMoeTopk * 4ull;
        pos_16k_m1     = b + o_pm1;

        const size_t pin_sz = size_t(align_up(kCompact16kBytes, 4096ull));
        h_compact_16k_pin = HostMem(rt.device_id(), pin_sz);
        std::memset(h_compact_16k_pin.data(), 0, pin_sz);
        has_16k = true;
    }
};

inline PfV5Scratch& get_pf_v5_scratch(DirectRuntime& rt) {
    static std::mutex mu;
    static auto* cache = new std::unordered_map<const DirectRuntime*, std::unique_ptr<PfV5Scratch>>();
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache->find(&rt);
    if (it != cache->end()) return *it->second;
    auto sc = std::make_unique<PfV5Scratch>();
    sc->init_base(rt);
    auto [ins, _] = cache->emplace(&rt, std::move(sc));
    return *ins->second;
}

// =============================================================================
// 2. Idle-Friendly 16-Thread AVX-512 Compact Histogram + Scatter Pool
// =============================================================================
struct V5ScatterJob {
    const int32_t*  tids_ptr = nullptr;
    const float*    twts_ptr = nullptr;
    uint32_t        T_c = 0u, n_chunks = 0u, n_assign = 0u;
    const uint16_t* exp_first_chk = nullptr;
    const uint16_t* chunk_len     = nullptr;
    const uint16_t* chunk_eid     = nullptr;
    uint32_t*       chunk_dst_ptr[512] = {};
    int32_t*        chunk_hdr_ptr[512] = {};
    uint32_t        chunk_flat_off[512] = {};
    uint32_t        chunk_row_off[512]  = {};
    uint32_t        chunk_dn_base[512]  = {};  // 16K No-Scatter: global row base in d_dn_all_16k & s_hs_all
    uint32_t*       red_meta_ptr = nullptr;    // 16K No-Scatter: [8, 16384] packed (dn_row << 8) | eid
};

class V5ScatterPool16T {
public:
    static constexpr uint32_t kNumHelpers = 16u;
    static constexpr uint32_t kMaxP1Items = 4096u;  // 8192 * 8 / 16 = 4096 items/thread
    V5ScatterJob job{};

    V5ScatterPool16T() {
        for (uint32_t w = 0u; w < kNumHelpers; ++w) {
            workers_[w] = std::thread([this, tid = w]() { worker_loop(tid); });
        }
    }
    ~V5ScatterPool16T() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    void activate() {
        std::lock_guard<std::mutex> lk(mu_);
        active_depth_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
    }
    void deactivate() {
        std::lock_guard<std::mutex> lk(mu_);
        active_depth_.fetch_sub(1, std::memory_order_release);
    }

    void zero_loc_cnt() noexcept {
        std::memset(loc_cnt_, 0, sizeof(loc_cnt_));
    }
    uint32_t* loc_cnt_row(uint32_t tid) noexcept { return loc_cnt_[tid]; }
    void launch_hist(const int32_t* tp, uint32_t n_assign) noexcept {
        job.tids_ptr = tp;
        job.n_assign = n_assign;
        mode_.store(1u, std::memory_order_relaxed);
        ++host_epoch_;
        epoch_.store(host_epoch_, std::memory_order_release);
    }
    // Split 8K histogram: threads 0..7 own Half 0 [0..n/2), threads 8..15 own Half 1 [n/2..n)
    // matching `run_slice()`'s exact 16-thread token partitioning!
    void launch_hist_h0(const int32_t* tp, uint32_t n_assign) noexcept {
        job.tids_ptr = tp;
        job.n_assign = n_assign;
        mode_.store(3u, std::memory_order_relaxed);
        ++host_epoch_;
        epoch_.store(host_epoch_, std::memory_order_release);
    }
    void launch_hist_h1(const int32_t* tp, uint32_t n_assign) noexcept {
        job.tids_ptr = tp;
        job.n_assign = n_assign;
        mode_.store(4u, std::memory_order_relaxed);
        ++host_epoch_;
        epoch_.store(host_epoch_, std::memory_order_release);
    }
    void launch_scatter() noexcept {
        mode_.store(2u, std::memory_order_relaxed);
        ++host_epoch_;
        epoch_.store(host_epoch_, std::memory_order_release);
    }
    void wait() noexcept {
        const uint64_t tgt = host_epoch_;
        for (uint32_t t = 0u; t < kNumHelpers; ++t) {
            while (done_all_[t].v.load(std::memory_order_acquire) < tgt) {
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#endif
            }
        }
    }

    // Overlapped 2-Pass Zero-False-Sharing 8K Scatter:
    //   1) `launch_hist_p1_h0`: threads 0..7 run hist(H0) + local 16-bucket Pass-1 during Half-1 GPU (~550 us free!).
    //   2) `launch_p1_h1`: threads 8..15 run local 16-bucket Pass-1 for H1 in parallel with `select_and_pack()`.
    //   3) `launch_p2_scatter`: all 16 threads run disjoint-expert Pass-2 (~10.8 us!) overlapped with `patch_plan_range`.
    void launch_hist_p1_h0(const int32_t* tp, const float* tw, uint32_t T_full) noexcept {
        p1_tids_ = tp;
        p1_twts_ = tw;
        p1_Tc_   = T_full;
        ++host_ep_h0_;
        ep_h0_.store(host_ep_h0_, std::memory_order_release);
    }
    void wait_h0() noexcept {
        const uint64_t tgt = host_ep_h0_;
        for (uint32_t t = 0u; t < (kNumHelpers / 2u); ++t) {
            while (done_h0_[t].v.load(std::memory_order_acquire) < tgt) {
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#endif
            }
        }
    }
    void prep_p1_h1(const int32_t* tp, const float* tw, uint32_t T_full, bool split15 = false) noexcept {
        p1_tids_    = tp;
        p1_twts_    = tw;
        p1_Tc_      = T_full;
        p1_split15_ = split15;
    }
    void launch_p1_h1_one(uint32_t tid) noexcept {
        const uint64_t nxt = ++host_ep_h1_slot_[tid];
        ep_h1_slot_[tid].v.store(nxt, std::memory_order_release);
    }
    void wait_h1_range(uint32_t tid_lo, uint32_t tid_hi) noexcept {
        for (uint32_t t = tid_lo; t < tid_hi; ++t) {
            const uint64_t tgt = host_ep_h1_slot_[t];
            while (done_h1_[t].v.load(std::memory_order_acquire) < tgt) {
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#endif
            }
        }
    }
    void launch_p1_h1(const int32_t* tp, const float* tw, uint32_t T_full) noexcept {
        prep_p1_h1(tp, tw, T_full, false);
        for (uint32_t t = (kNumHelpers / 2u); t < kNumHelpers; ++t) launch_p1_h1_one(t);
    }
    void wait_h1() noexcept {
        wait_h1_range(kNumHelpers / 2u, kNumHelpers);
        if (p1_split15_) wait_h1_range(7u, 8u);
    }
    void launch_p2_scatter() noexcept {
        mode_.store(5u, std::memory_order_relaxed);
        ++host_epoch_;
        epoch_.store(host_epoch_, std::memory_order_release);
    }
    void reduce_hist(uint32_t* out_cnt, bool include_extra16 = false) noexcept {
        const uint32_t n_src = include_extra16 ? (kNumHelpers + 1u) : kNumHelpers;
#if defined(__AVX512F__)
        for (uint32_t e = 0u; e < kMoeE; e += 16u) {
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t t = 0u; t < n_src; ++t) {
                if (t < kNumHelpers) _mm512_store_si512(pref_cnt_[t] + e, acc);
                acc = _mm512_add_epi32(acc, _mm512_load_si512(loc_cnt_[t] + e));
            }
            _mm512_storeu_si512(out_cnt + e, acc);
        }
#else
        for (uint32_t e = 0u; e < kMoeE; ++e) {
            uint32_t acc = 0u;
            for (uint32_t t = 0u; t < n_src; ++t) {
                if (t < kNumHelpers) pref_cnt_[t][e] = acc;
                acc += loc_cnt_[t][e];
            }
            out_cnt[e] = acc;
        }
#endif
    }

private:
    void run_hist(uint32_t tid) noexcept {
        uint32_t* lc = loc_cnt_[tid];
        std::memset(lc, 0, kMoeE * sizeof(uint32_t));
        const uint32_t T_c = job.n_assign / kMoeTopk;
        const uint32_t lo  = ((T_c * tid) / kNumHelpers) * kMoeTopk;
        const uint32_t hi  = ((T_c * (tid + 1u)) / kNumHelpers) * kMoeTopk;
        const int32_t* tp  = job.tids_ptr;
        uint32_t i = lo;
        for (; i + 3u < hi; i += 4u) {
            ++lc[uint32_t(tp[i + 0u]) & 255u];
            ++lc[uint32_t(tp[i + 1u]) & 255u];
            ++lc[uint32_t(tp[i + 2u]) & 255u];
            ++lc[uint32_t(tp[i + 3u]) & 255u];
        }
        for (; i < hi; ++i) ++lc[uint32_t(tp[i]) & 255u];
    }

    void run_slice(const V5ScatterJob& J, uint32_t tid) const noexcept {
        // 1) Write disjoint expert chunk headers + O(1) exact disjoint 3-band splits
        //    (Band 0: threads 0..4 = [0, 5*T_c/16), Band 1: threads 5..10 = [5*T_c/16, 11*T_c/16),
        //     Band 2: threads 11..15 = [11*T_c/16, T_c) -> 100% disjoint-owner deterministic ScatterAdd!)
        constexpr uint32_t kExpSlice = kMoeE / kNumHelpers;  // 16 experts/thread
        const uint32_t e_lo = tid * kExpSlice;
        const uint32_t e_hi = e_lo + kExpSlice;
        for (uint32_t e = e_lo; e < e_hi; ++e) {
            const uint32_t ci_a = J.exp_first_chk[e];
            const uint32_t ci_b = (e + 1u < kMoeE) ? uint32_t(J.exp_first_chk[e + 1u]) : J.n_chunks;
            if (ci_a == ci_b) continue;
            const uint32_t p1 = pref_cnt_[5][e];
            const uint32_t p2 = pref_cnt_[11][e];
            uint32_t g0 = 0u;
            for (uint32_t ci = ci_a; ci < ci_b; ++ci) {
                const uint32_t nm  = J.chunk_len[ci];
                const uint32_t sp1 = (p1 <= g0) ? 0u : ((p1 >= g0 + nm) ? nm : (p1 - g0));
                const uint32_t sp2 = (p2 <= g0) ? 0u : ((p2 >= g0 + nm) ? nm : (p2 - g0));
                int32_t* hdr = J.chunk_hdr_ptr[ci];
                hdr[0] = static_cast<int32_t>(J.chunk_eid[ci]);
                hdr[1] = static_cast<int32_t>(nm);
                hdr[2] = static_cast<int32_t>(J.chunk_flat_off[ci]);
                hdr[3] = static_cast<int32_t>(J.chunk_row_off[ci]);
                hdr[4] = J.red_meta_ptr ? static_cast<int32_t>(J.chunk_dn_base[ci]) : static_cast<int32_t>(sp1);
                hdr[5] = static_cast<int32_t>(sp2);
                g0 += nm;
            }
        }

        // 2) Token-striped L1D-hot scatter: thread `tid` owns ONLY tokens [t_lo .. t_hi) (16x less read traffic!)
        //    and writes into exact disjoint per-thread prefix slots [pref_cnt_[tid][e] ..), preserving exact ascending token order!
        uint16_t  cur_ci[kMoeE];
        uint16_t  rem[kMoeE];
        uint32_t* dst[kMoeE];
        uint32_t  cur_dn[kMoeE];
        const uint32_t* lc = loc_cnt_[tid];
        const uint32_t* pf = pref_cnt_[tid];
        const bool write_red = (J.red_meta_ptr != nullptr);
        for (uint32_t e = 0u; e < kMoeE; ++e) {
            if (lc[e] == 0u) continue;
            uint32_t off = pf[e];
            uint16_t ci  = J.exp_first_chk[e];
            while (off >= J.chunk_len[ci]) {
                off -= J.chunk_len[ci];
                ++ci;
            }
            cur_ci[e] = ci;
            rem[e]    = static_cast<uint16_t>(J.chunk_len[ci] - off);
            dst[e]    = J.chunk_dst_ptr[ci] + off;
            if (write_red) cur_dn[e] = J.chunk_dn_base[ci] + off;
        }

        const int32_t*  tids = J.tids_ptr;
        const uint32_t* twu  = reinterpret_cast<const uint32_t*>(J.twts_ptr);
        const uint32_t  t_lo = (J.T_c * tid) / kNumHelpers;
        const uint32_t  t_hi = (J.T_c * (tid + 1u)) / kNumHelpers;

        if (write_red) {
            uint32_t* rmeta = J.red_meta_ptr;
            for (uint32_t t = t_lo; t < t_hi; ++t) {
                const size_t base = size_t(t) * kMoeTopk;
                for (uint32_t k = 0u; k < kMoeTopk; ++k) {
                    const uint32_t e = uint32_t(tids[base + k]) & 255u;
                    if (__builtin_expect(rem[e] == 0u, 0)) {
                        const uint16_t nci = cur_ci[e] + 1u;
                        cur_ci[e] = nci;
                        rem[e]    = J.chunk_len[nci];
                        dst[e]    = J.chunk_dst_ptr[nci];
                        cur_dn[e] = J.chunk_dn_base[nci];
                    }
                    --rem[e];
                    uint32_t w = twu[base + k];
                    w += 0x7fffu + ((w >> 16) & 1u);
                    *dst[e]++ = (w & 0xffff0000u) | t;
                    rmeta[base + k] = (cur_dn[e]++ << 8) | e;
                }
            }
        } else {
            for (uint32_t t = t_lo; t < t_hi; ++t) {
                const size_t base = size_t(t) * kMoeTopk;
                for (uint32_t k = 0u; k < kMoeTopk; ++k) {
                    const uint32_t e = uint32_t(tids[base + k]) & 255u;
                    if (__builtin_expect(rem[e] == 0u, 0)) {
                        const uint16_t nci = cur_ci[e] + 1u;
                        cur_ci[e] = nci;
                        rem[e]    = J.chunk_len[nci];
                        dst[e]    = J.chunk_dst_ptr[nci];
                    }
                    --rem[e];
                    uint32_t w = twu[base + k];
                    w += 0x7fffu + ((w >> 16) & 1u);
                    *dst[e]++ = (w & 0xffff0000u) | t;
                }
            }
        }
    }

    void run_p1_bucket_range(uint32_t buf_idx, uint32_t t_lo, uint32_t t_hi, bool do_hist) noexcept {
        const int32_t*  tids = p1_tids_;
        const uint32_t* twu  = reinterpret_cast<const uint32_t*>(p1_twts_);
        uint32_t* lc = loc_cnt_[buf_idx];
        if (do_hist) {
            std::memset(lc, 0, kMoeE * sizeof(uint32_t));
            const uint32_t lo = t_lo * kMoeTopk;
            const uint32_t hi = t_hi * kMoeTopk;
            uint32_t i = lo;
            for (; i + 3u < hi; i += 4u) {
                ++lc[uint32_t(tids[i + 0u]) & 255u];
                ++lc[uint32_t(tids[i + 1u]) & 255u];
                ++lc[uint32_t(tids[i + 2u]) & 255u];
                ++lc[uint32_t(tids[i + 3u]) & 255u];
            }
            for (; i < hi; ++i) ++lc[uint32_t(tids[i]) & 255u];
        }
        uint32_t bo[16];
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            bo[b] = acc;
            b_off_[buf_idx][b] = acc;
            const uint32_t* lcb = lc + (b << 4);
            uint32_t s = 0u;
            for (uint32_t le = 0u; le < 16u; ++le) s += lcb[le];
            acc += s;
        }
        b_off_[buf_idx][16] = acc;
        uint32_t* bmw = bufs_[buf_idx].mw;
        uint8_t*  ble = bufs_[buf_idx].le;
        for (uint32_t t = t_lo; t < t_hi; ++t) {
            const size_t base = size_t(t) * kMoeTopk;
            for (uint32_t k = 0u; k < kMoeTopk; ++k) {
                const uint32_t e   = uint32_t(tids[base + k]) & 255u;
                const uint32_t idx = bo[e >> 4]++;
                uint32_t wv = twu[base + k];
                wv += 0x7fffu + ((wv >> 16) & 1u);
                bmw[idx] = (wv & 0xffff0000u) | t;
                ble[idx] = uint8_t(e & 15u);
            }
        }
    }

    void run_p1_bucket(uint32_t tid, bool do_hist) noexcept {
        const uint32_t T_c  = p1_Tc_;
        const uint32_t t_lo = (T_c * tid) / kNumHelpers;
        const uint32_t t_hi = (T_c * (tid + 1u)) / kNumHelpers;
        if (!do_hist && p1_split15_) {
            if (tid == 15u) {
                run_p1_bucket_range(15u, t_lo, (t_lo + t_hi) >> 1, false);
                return;
            }
            if (tid == 7u) {
                const uint32_t lo15 = (T_c * 15u) / kNumHelpers;
                run_p1_bucket_range(16u, (lo15 + T_c) >> 1, T_c, false);
                return;
            }
        }
        run_p1_bucket_range(tid, t_lo, t_hi, do_hist);
    }

    void run_p2_slice(const V5ScatterJob& J, uint32_t tid) const noexcept {
        constexpr uint32_t kExpSlice = kMoeE / kNumHelpers;  // 16 experts/thread
        const uint32_t e_lo = tid * kExpSlice;
        uint16_t  cur_ci[kExpSlice];
        uint16_t  rem[kExpSlice];
        uint32_t* dst[kExpSlice];
        for (uint32_t le = 0u; le < kExpSlice; ++le) {
            const uint32_t e    = e_lo + le;
            const uint32_t ci_a = J.exp_first_chk[e];
            const uint32_t ci_b = (e + 1u < kMoeE) ? uint32_t(J.exp_first_chk[e + 1u]) : J.n_chunks;
            if (ci_a == ci_b) {
                cur_ci[le] = 0u;
                rem[le]    = 0u;
                dst[le]    = nullptr;
                continue;
            }
            const uint32_t p1 = pref_cnt_[5][e];
            const uint32_t p2 = pref_cnt_[11][e];
            uint32_t g0 = 0u;
            for (uint32_t ci = ci_a; ci < ci_b; ++ci) {
                const uint32_t nm  = J.chunk_len[ci];
                const uint32_t sp1 = (p1 <= g0) ? 0u : ((p1 >= g0 + nm) ? nm : (p1 - g0));
                const uint32_t sp2 = (p2 <= g0) ? 0u : ((p2 >= g0 + nm) ? nm : (p2 - g0));
                int32_t* hdr = J.chunk_hdr_ptr[ci];
                hdr[0] = static_cast<int32_t>(J.chunk_eid[ci]);
                hdr[1] = static_cast<int32_t>(nm);
                hdr[2] = static_cast<int32_t>(J.chunk_flat_off[ci]);
                hdr[3] = static_cast<int32_t>(J.chunk_row_off[ci]);
                hdr[4] = static_cast<int32_t>(sp1);
                hdr[5] = static_cast<int32_t>(sp2);
                g0 += nm;
            }
            cur_ci[le] = static_cast<uint16_t>(ci_a);
            rem[le]    = J.chunk_len[ci_a];
            dst[le]    = J.chunk_dst_ptr[ci_a];
        }
        // Zero-false-sharing disjoint-expert Pass-2 copy in exact ascending src=0..15 (or 0..16 w/ split15) token order!
        const uint32_t n_src = p1_split15_ ? (kNumHelpers + 1u) : kNumHelpers;
        for (uint32_t src = 0u; src < n_src; ++src) {
            const uint32_t lo = b_off_[src][tid];
            const uint32_t hi = b_off_[src][tid + 1u];
            const uint32_t* smw = bufs_[src].mw;
            const uint8_t*  sle = bufs_[src].le;
            for (uint32_t i = lo; i < hi; ++i) {
                const uint32_t le = sle[i];
                if (__builtin_expect(rem[le] == 0u, 0)) {
                    const uint16_t nci = cur_ci[le] + 1u;
                    cur_ci[le] = nci;
                    rem[le]    = J.chunk_len[nci];
                    dst[le]    = J.chunk_dst_ptr[nci];
                }
                --rem[le];
                *dst[le]++ = smw[i];
            }
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0ull, seen_h0 = 0ull, seen_h1 = 0ull;
        const bool is_h0 = (tid < (kNumHelpers / 2u));
        for (;;) {
            if (active_depth_.load(std::memory_order_acquire) == 0) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return stop_ || active_depth_.load(std::memory_order_relaxed) > 0 ||
                           epoch_.load(std::memory_order_relaxed) != seen ||
                           (is_h0 && ep_h0_.load(std::memory_order_relaxed) != seen_h0) ||
                           (ep_h1_slot_[tid].v.load(std::memory_order_relaxed) != seen_h1);
                });
                if (stop_) return;
            }
            bool did = false;
            if (is_h0) {
                const uint64_t ch0 = ep_h0_.load(std::memory_order_acquire);
                if (ch0 != seen_h0) {
                    seen_h0 = ch0;
                    run_p1_bucket(tid, /*do_hist=*/true);
                    done_h0_[tid].v.store(seen_h0, std::memory_order_release);
                    did = true;
                }
            }
            {
                const uint64_t ch1 = ep_h1_slot_[tid].v.load(std::memory_order_acquire);
                if (ch1 != seen_h1) {
                    seen_h1 = ch1;
                    run_p1_bucket(tid, /*do_hist=*/false);
                    done_h1_[tid].v.store(seen_h1, std::memory_order_release);
                    did = true;
                }
            }
            const uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur != seen) {
                seen = cur;
                const uint32_t m = mode_.load(std::memory_order_relaxed);
                if (m == 1u)      run_hist(tid);
                else if (m == 3u) { if (is_h0)  run_hist(tid); }
                else if (m == 4u) { if (!is_h0) run_hist(tid); }
                else if (m == 5u) run_p2_slice(job, tid);
                else              run_slice(job, tid);
                done_all_[tid].v.store(seen, std::memory_order_release);
                did = true;
            }
            if (!did) {
#if defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#endif
            }
        }
    }

    struct alignas(64) PadFlag { std::atomic<uint64_t> v{0ull}; };
    struct alignas(64) BucketBuf {
        uint32_t mw[kMaxP1Items];
        uint8_t  le[kMaxP1Items];
    };

    alignas(64) uint32_t loc_cnt_[kNumHelpers + 1u][kMoeE]{};
    alignas(64) uint32_t pref_cnt_[kNumHelpers][kMoeE]{};
    alignas(64) uint32_t b_off_[kNumHelpers + 1u][17]{};
    BucketBuf               bufs_[kNumHelpers + 1u]{};
    const int32_t*          p1_tids_    = nullptr;
    const float*            p1_twts_    = nullptr;
    uint32_t                p1_Tc_      = 0u;
    bool                    p1_split15_ = false;
    std::mutex              mu_;
    std::condition_variable cv_;
    bool                    stop_ = false;
    alignas(64) std::atomic<int>      active_depth_{0};
    alignas(64) std::atomic<uint64_t> epoch_{0ull};
    alignas(64) std::atomic<uint64_t> ep_h0_{0ull};
    PadFlag                 ep_h1_slot_[kNumHelpers]{};
    alignas(64) std::atomic<uint32_t> mode_{0u};
    uint64_t                host_epoch_ = 0ull;
    uint64_t                host_ep_h0_ = 0ull;
    uint64_t                host_ep_h1_slot_[kNumHelpers]{};
    PadFlag                 done_all_[kNumHelpers]{};
    PadFlag                 done_h0_[kNumHelpers]{};
    PadFlag                 done_h1_[kNumHelpers]{};
    std::array<std::thread, kNumHelpers> workers_;
};

inline V5ScatterPool16T& get_v5_scatter_pool() {
    static V5ScatterPool16T pool;
    return pool;
}

// =============================================================================
// 3. V5 MoE 48 MiB SRAM Arena (4K br=1328 x_sram & 8K br=1452/1512)
// =============================================================================
struct V5MoeArena {
    uint32_t T_c        = 0u;
    uint32_t bank_rows  = 0u;
    uint64_t hs_bank_b  = 0ull;
    uint64_t s_moe_acc  = 0ull;
    uint64_t s_x_sram   = 0ull;  // SRAM at 4K, HBM mlp_f8_8k at 8K
    uint64_t s_s13_bf   = 0ull;  // SRAM at 4K, HBM at 8K
    uint64_t s_s2_bf    = 0ull;  // SRAM at 4K, HBM at 8K
    uint64_t s_xs       = 0ull;
    uint64_t s_hdr      = 0ull;
    uint64_t s_mw       = 0ull;
    uint64_t s_hs_pool  = 0ull;
    uint64_t s_x[2]     = {};
    uint64_t s_gu[2]    = {};
    uint64_t s_hq[2]    = {};
    uint64_t s_out[2]   = {};
    uint64_t s_hs_all   = 0ull;  // 16K No-Scatter: global SRAM hs_all [kMaxDnRows16k]
    uint64_t d_dn_all   = 0ull;  // 16K No-Scatter: HBM W2 raw output [kMaxDnRows16k, 2048] BF16
    uint64_t d_red_meta = 0ull;  // 16K No-Scatter: HBM red_meta [8, 16384] I32
    bool     no_scatter = false;

    uint64_t hs_bank(int b4) const noexcept { return s_hs_pool + uint64_t(b4 & 3) * hs_bank_b; }

    static V5MoeArena build_compact(uint64_t sram_base, uint64_t sram_bytes, uint32_t T_c) {
        V5MoeArena A{};
        A.T_c       = T_c;
        A.bank_rows = 1328u;
        const uint32_t n_mw_pad = T_c * kMoeTopk;
        SramBumpAllocator sa(sram_base + Qwen4Dims::SRAM_RESERVED_BOTTOM, sram_base + sram_bytes, "v5_moe_compact");
        A.s_moe_acc = sa.alloc("moe_acc", uint64_t(A.T_c) * kH * 2ull);
        A.s_x_sram  = sa.alloc("x_sram",  uint64_t(A.T_c) * kH);
        A.s_s13_bf  = sa.alloc("s13_bf",  uint64_t(kMoeE) * kMoe2I * 2ull);
        A.s_s2_bf   = sa.alloc("s2_bf",   uint64_t(kMoeE) * kH * 2ull);
        A.s_xs      = sa.alloc("xs",      uint64_t(A.T_c) * 4ull);
        A.s_hdr     = sa.alloc("hdr",     kHdrBytes);
        A.s_mw      = sa.alloc("mw",      uint64_t(n_mw_pad) * 4ull);
        A.hs_bank_b = align_up(uint64_t(A.bank_rows) * 4ull, 256ull);
        A.s_hs_pool = sa.alloc("hs_pool", 4ull * A.hs_bank_b);
        A.s_x[0]    = sa.alloc("x0",      uint64_t(A.bank_rows) * kH);
        A.s_x[1]    = sa.alloc("x1",      uint64_t(A.bank_rows) * kH);
        A.s_gu[0]   = sa.alloc("gu0",     uint64_t(A.bank_rows) * kMoe2I * 2ull);
        A.s_gu[1]   = sa.alloc("gu1",     uint64_t(A.bank_rows) * kMoe2I * 2ull);
        A.s_hq[0]   = sa.alloc("hq0",     uint64_t(A.bank_rows) * kMoeI);
        A.s_hq[1]   = sa.alloc("hq1",     uint64_t(A.bank_rows) * kMoeI);
        A.s_out[0]  = sa.alloc("out0",    uint64_t(A.bank_rows) * kH * 2ull);
        A.s_out[1]  = sa.alloc("out1",    uint64_t(A.bank_rows) * kH * 2ull);
        return A;
    }

    static V5MoeArena build_4k(uint64_t sram_base, uint64_t sram_bytes) {
        return build_compact(sram_base, sram_bytes, 4096u);
    }

    static bool pf_v10_moe_sram_gu_enabled() noexcept {
        static const bool en = []() {
            const char* ev = std::getenv("QWEN4_PF_V10_MOE_SRAM_GU");
            return (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
        }();
        return en;
    }

    static V5MoeArena build_8k(uint64_t sram_base, uint64_t sram_bytes, const PfV5Scratch& sc, uint32_t br) {
        V5MoeArena A{};
        A.T_c       = 8192u;
        A.bank_rows = br;
        const bool gu_sram  = (br <= 1056u);
        const bool hq1_sram = (br <= 1452u);
        constexpr uint32_t n_mw_pad = 8192u * kMoeTopk;  // 65536
        SramBumpAllocator sa(sram_base + Qwen4Dims::SRAM_RESERVED_BOTTOM, sram_base + sram_bytes, "v5_moe_8k");
        // Shared bottom layout (identical for br=1056, 1452 & 1512 so ONE p_pre_moe_8k works!)
        A.s_moe_acc = sa.alloc("moe_acc", uint64_t(A.T_c) * kH * 2ull);
        A.s_xs      = sa.alloc("xs",      uint64_t(A.T_c) * 4ull);
        A.s_hdr     = sa.alloc("hdr",     kHdrBytes);
        A.s_mw      = sa.alloc("mw",      uint64_t(n_mw_pad) * 4ull);
        A.s_x_sram  = sc.mlp_f8_8k;
        A.s_s13_bf  = sc.d_s13_bf16_hbm;
        A.s_s2_bf   = sc.d_s2_bf16_hbm;
        A.hs_bank_b = align_up(uint64_t(br) * 4ull, 256ull);
        A.s_hs_pool = sa.alloc("hs_pool", 4ull * A.hs_bank_b);
        A.s_x[0]    = sa.alloc("x0",      uint64_t(br) * kH);
        A.s_x[1]    = sc.d_x_pool_hbm + 1600ull * kH;
        A.s_gu[0]   = gu_sram ? sa.alloc("gu0", uint64_t(br) * kMoe2I * 2ull)
                              : sc.d_gu_raw_hbm;
        A.s_gu[1]   = gu_sram ? sa.alloc("gu1", uint64_t(br) * kMoe2I * 2ull)
                              : (sc.d_gu_raw_hbm + 1600ull * kMoe2I * 2ull);
        A.s_hq[0]   = sa.alloc("hq0",     uint64_t(br) * kMoeI);
        A.s_hq[1]   = hq1_sram ? sa.alloc("hq1", uint64_t(br) * kMoeI)
                               : (sc.d_hq_tile_hbm + 1600ull * kMoeI);
        A.s_out[0]  = sa.alloc("out0",    uint64_t(br) * kH * 2ull);
        A.s_out[1]  = sa.alloc("out1",    uint64_t(br) * kH * 2ull);
        return A;
    }

    static V5MoeArena build_16k(uint64_t sram_base, uint64_t sram_bytes, const PfV5Scratch& sc,
                                uint32_t br = 3840u, uint64_t red_meta_addr = 0ull) {
        V5MoeArena A{};
        A.T_c        = 16384u;
        A.bank_rows  = br;
        A.no_scatter = true;
        constexpr uint32_t n_mw_pad = 16384u * kMoeTopk;  // 131072
        SramBumpAllocator sa(sram_base + Qwen4Dims::SRAM_RESERVED_BOTTOM, sram_base + sram_bytes, "v11_moe_16k");
        // 100%-SRAM for scales, metadata, hs_all, x[0..1], gu[0..1], hq[0..1] (36.77 MiB <= 47.9 MiB!)
        A.s_s13_bf   = sa.alloc("s13_bf",  uint64_t(kMoeE) * kMoe2I * 2ull);
        A.s_s2_bf    = sa.alloc("s2_bf",   uint64_t(kMoeE) * kH * 2ull);
        A.s_xs       = sa.alloc("xs",      uint64_t(A.T_c) * 4ull);
        A.s_hdr      = sa.alloc("hdr",     kHdrBytes);
        A.s_mw       = sa.alloc("mw",      uint64_t(n_mw_pad) * 4ull);
        A.s_hs_all   = sa.alloc("hs_all",  uint64_t(kMaxDnRows16k) * 4ull);
        A.s_x[0]     = sa.alloc("x0",      uint64_t(br) * kH);
        A.s_x[1]     = sa.alloc("x1",      uint64_t(br) * kH);
        A.s_gu[0]    = sa.alloc("gu0",     uint64_t(br) * kMoe2I * 2ull);
        A.s_gu[1]    = sa.alloc("gu1",     uint64_t(br) * kMoe2I * 2ull);
        A.s_hq[0]    = sa.alloc("hq0",     uint64_t(br) * kMoeI);
        A.s_hq[1]    = sa.alloc("hq1",     uint64_t(br) * kMoeI);
        A.s_x_sram   = sc.mlp_f8_16k;
        A.d_dn_all   = sc.d_dn_all_16k;
        A.d_red_meta = (red_meta_addr != 0ull) ? red_meta_addr : sc.d_red_meta_16k;
        A.s_moe_acc  = sc.moe_out_16k;  // unused (no clear_acc / no RMW)
        return A;
    }
};

// =============================================================================
// 4. Pre-Compiled Zero-Compile Canonical Multi-Cap Profile Engine (4K & 8K)
// =============================================================================
struct V5MoeGroup {
    uint32_t slot0 = 0u, cnt = 0u;
};

struct V5MoeProfilePlan {
    std::string label;
    uint32_t    bank_rows   = 0u;
    uint32_t    total_slots = 0u;
    uint32_t    sum_caps    = 0u;
    uint32_t    sort_cost   = 0u;
    std::vector<uint16_t> caps_desc;     // sorted descending [0..total_slots-1]
    std::vector<uint16_t> desc_to_slot;  // maps descending-cap rank -> packed slot_id in sram_hdr [0..total_slots-1]
    std::vector<uint16_t> slot_cap;      // [slot_id] -> cap
    std::vector<uint16_t> slot_row_off;  // [slot_id] -> row_off within its bank
    std::vector<uint32_t> slot_dn_base;  // [slot_id] -> global row base in d_dn_all_16k (16K No-Scatter)
    std::vector<V5MoeGroup> groups;
    std::vector<std::pair<uint32_t, uint32_t>> plan_grp_ranges;  // [g_beg, g_end) per primary plan
    V5MoeArena arena{};
    std::vector<uint16_t> full_cap;
    std::vector<uint16_t> full_ro;
    std::vector<uint32_t> full_dn;
    // Shared prefix plans [0..N-2] + lazy tail plan (last_nofin vs last_0res) -> eliminates 2x duplication & unused profiles!
    std::vector<std::unique_ptr<DirectPlan>> prefix_plans;
    std::unique_ptr<DirectPlan> last_nofin;
    std::unique_ptr<DirectPlan> last_0res;
    std::vector<DirectPlan*> plans;       // without fin (used when R.res != nullptr)
    std::vector<DirectPlan*> plans_0res;  // with fused fin on last plan (99% zero-res fast path!)
};

struct V5MoeResPlan {
    uint32_t n_groups    = 0u;
    uint32_t total_slots = 0u;
    uint32_t cap         = 0u;
    uint32_t slots_per_g = 0u;
    std::vector<uint16_t> slot_row_off;  // indexed by [0..total_slots-1] (global slot = kResSlotBase + idx)
    std::vector<uint32_t> slot_dn_base;  // 16K No-Scatter: global row base in d_dn_all_16k
    V5MoeArena arena{};
    std::vector<V5MoeGroup> groups;
    std::vector<uint16_t> full_cap;
    std::vector<uint16_t> full_ro;
    std::vector<uint32_t> full_dn;
    std::unique_ptr<DirectPlan> plan;
    std::unique_ptr<DirectPlan> plan_nofin;  // V8 P1 (4K): without fin epilogue when s_moe_acc stays in SRAM!
};

struct V5MoeKernels {
    uint64_t gather     = 0ull;
    uint64_t swsc       = 0ull;
    uint64_t fin        = 0ull;
    uint32_t max_sb     = kMaxSb;
    uint64_t swsc_16k   = 0ull;
    uint64_t reduce_16k = 0ull;
};

class V5MoeProfileCache {
public:
    using MmeGetter = std::function<const MmeTemplate&(const std::string&)>;

    void init(DirectRuntime& rt,
              const MmeGetter& get_mme,
              const V5MoeKernels& kb,
              const PfV5Scratch& sc,
              uint32_t T_c,
              uint64_t hdr_in_addr,
              uint64_t mw_in_addr,
              uint64_t sh_out_addr,
              uint64_t moe_out_addr,
              uint64_t dummy_addr,
              uint64_t dummy_w13_addr,
              uint64_t dummy_w2_addr) {
        if (ready_) return;
        rt_             = &rt;
        get_mme_        = get_mme;
        kb_             = kb;
        dummy_addr_     = dummy_addr;
        dummy_w13_addr_ = dummy_w13_addr;
        dummy_w2_addr_  = dummy_w2_addr;
        T_c_         = T_c;
        hdr_in_addr_ = hdr_in_addr;
        mw_in_addr_  = mw_in_addr;
        sh_out_addr_ = sh_out_addr;
        moe_out_addr_= moe_out_addr;
        const bool use_sram_gu_8k = (T_c == 8192u) && V5MoeArena::pf_v10_moe_sram_gu_enabled();
        const bool is_16k_ns      = (T_c == 16384u);
        res_cap_     = (T_c <= 512u) ? 32u : ((T_c == 1024u) ? 64u : ((T_c <= 4096u) ? 128u : (is_16k_ns ? 512u : 256u)));
        res_per_g_   = (T_c <= 1024u) ? 12u : ((T_c <= 4096u) ? 10u : (is_16k_ns ? 7u : (use_sram_gu_8k ? 4u : 5u)));

        // 1. Build tight canonical mixed-cap curves covering uniform, lognormal, and Zipf distributions
        struct CurveSpec { const char* name; int kind; double param; double scale; uint32_t n_med; uint32_t n_sm; bool drop_tiny; uint16_t min_T; uint16_t max_T; };
        // kind: 0=uniform, 1=lognorm, 2=zipf
        static const bool v7_ext_profs = []() {
            const char* ev = std::getenv("QWEN4_PF_V7_MOE_PROFS");
            if (!ev || !ev[0]) return true;
            return std::strcmp(ev, "0") != 0;
        }();
        static constexpr CurveSpec kSpecs[] = {
            // Compact scaled profiles for padded 4K (2.6K..3.5K) and padded 8K (4.1K..7.5K) chunks -> saves 25-40% MoE GPU!
            {"LN0.6_58", 1, 0.60, 0.580, 4,  4, false, 4096, 8192},
            {"Z0.70_58", 2, 0.70, 0.580, 4,  4, false, 4096, 8192},
            {"LN0.6_72", 1, 0.60, 0.720, 4,  4, false, 4096, 8192},
            {"Z0.70_72", 2, 0.70, 0.720, 4,  4, false, 4096, 8192},
            {"LN0.6_85", 1, 0.60, 0.850, 4,  6, false, 4096, 8192},
            {"Z0.70_85", 2, 0.70, 0.850, 4,  6, false, 4096, 8192},
            {"FlatT",    0, 0.00, 1.000, 0,  0, false, 4096, 16384},
            {"Flat",     0, 0.00, 1.000, 4,  4, false, 4096, 16384},
            {"LN0.2",    1, 0.20, 1.015, 6,  6, false, 4096, 16384},
            {"LN0.3T",   1, 0.30, 1.005, 2,  2, false, 4096, 16384},
            {"LN0.4",    1, 0.40, 1.015, 6,  8, false, 4096, 16384},
            {"LN0.5T",   1, 0.50, 1.005, 2,  2, false, 4096, 16384},
            {"LN0.6",    1, 0.60, 1.020, 8,  8, false, 4096, 16384},
            {"LN0.8",    1, 0.80, 1.020, 8, 10, false, 4096, 16384},
            {"LN1.0",    1, 1.00, 1.020, 8, 10, false, 4096, 16384},
            {"LN1.25",   1, 1.25, 1.025, 8, 12, false, 4096, 16384},
            {"LN1.55",   1, 1.55, 1.025, 8, 12, false, 4096, 16384},
            {"LN1.90",   1, 1.90, 1.030, 8, 14, false, 4096, 16384},
            {"Z0.45",    2, 0.45, 1.015, 6,  8, false, 4096, 16384},
            {"Z0.55T",   2, 0.55, 1.005, 2,  2, false, 4096, 16384},
            {"Z0.70",    2, 0.70, 1.020, 8,  8, false, 4096, 16384},
            {"Z0.90",    2, 0.90, 1.020, 8, 10, false, 4096, 16384},
            {"Z1.10",    2, 1.10, 1.025, 8, 12, false, 4096, 16384},
            {"Z1.35",    2, 1.35, 1.030, 8, 14, false, 4096, 16384},
            {"LN2.20",   1, 2.20, 1.035, 8, 14, false, 16384, 16384},
            {"Z1.65",    2, 1.65, 1.035, 8, 14, false, 16384, 16384},
        };
        // Short-T (`T_c in {512, 1024, 2048}`): weight-BW roofline means minimizing active slot count
        // (via `drop_tiny` + zero-slack tight profiles) directly cuts GPU latency!
        static constexpr CurveSpec kSpecsShort[] = {
            {"S_LN0.8_56d", 1, 0.80, 0.565, 0,  0, true,  512,  512},
            {"S_LN1.1_56d", 1, 1.10, 0.565, 0,  0, true,  512,  512},
            {"S_LN1.4_56d", 1, 1.40, 0.565, 2,  0, true,  512,  512},
            {"S_Z0.90_56d", 2, 0.90, 0.565, 0,  0, true,  512,  512},
            {"S_LN0.6_58",  1, 0.60, 0.585, 0,  0, false, 512, 2048},
            {"S_LN0.9_58",  1, 0.90, 0.585, 2,  2, false, 512, 2048},
            {"S_Z0.80_58",  2, 0.80, 0.585, 2,  2, false, 512, 2048},
            {"S_LN0.7_72d", 1, 0.70, 0.720, 0,  0, true,  512,  512},
            {"S_LN1.0_72d", 1, 1.00, 0.720, 0,  0, true,  512,  512},
            {"S_LN0.6_72",  1, 0.60, 0.720, 0,  0, false, 512, 2048},
            {"S_LN0.9_72",  1, 0.90, 0.720, 2,  2, false, 512, 2048},
            {"S_LN0.6_86",  1, 0.60, 0.860, 0,  0, false, 512, 2048},
            {"S_LN0.9_86",  1, 0.90, 0.860, 2,  2, false, 512, 2048},
            {"S_FlatT",     0, 0.00, 1.000, 0,  0, false, 512, 2048},
            {"S_LN0.4T",    1, 0.40, 1.005, 0,  0, false, 512, 2048},
            {"S_LN0.6T",    1, 0.60, 1.010, 0,  0, false, 512, 2048},
            {"S_LN0.8T",    1, 0.80, 1.015, 2,  2, false, 512, 2048},
            {"S_LN1.0",     1, 1.00, 1.020, 4,  4, false, 512, 2048},
            {"S_LN1.30",    1, 1.30, 1.025, 6,  6, false, 512, 2048},
            {"S_LN1.55",    1, 1.55, 1.025, 8, 12, false, 512, 2048},
            {"S_LN1.90",    1, 1.90, 1.030, 8, 14, false, 512, 2048},
            {"S_Z0.65T",    2, 0.65, 1.010, 0,  0, false, 512, 2048},
            {"S_Z0.90",     2, 0.90, 1.020, 4,  4, false, 512, 2048},
            {"S_Z1.20",     2, 1.20, 1.025, 6,  8, false, 512, 2048},
            {"S_Z1.35",     2, 1.35, 1.030, 8, 14, false, 512, 2048},
            {"S_Z1.55",     2, 1.55, 1.035, 10, 14, false, 512, 2048},
        };
        static constexpr CurveSpec kSpecsShortV7Ext[] = {
            // Tight T=288 drop_tiny ladder (126..217 slots across scale 0.565/0.660/0.720 -> minimizes empty MMEs!)
            {"S_LN1.7_56d",  1, 1.70, 0.565,  0,  0, true,   512,  512},
            {"S_LN1.25_56d", 1, 1.25, 0.565,  0,  0, true,   512,  512},
            {"S_LN0.95_56d", 1, 0.95, 0.565,  0,  0, true,   512,  512},
            {"S_LN1.4_66d",  1, 1.40, 0.660,  0,  0, true,   512,  512},
            {"S_LN1.3_66d",  1, 1.30, 0.660,  0,  0, true,   512,  512},
            {"S_LN1.2_66d",  1, 1.20, 0.660,  0,  0, true,   512,  512},
            {"S_LN1.5_72d",  1, 1.50, 0.720,  0,  0, true,   512,  512},
            {"S_LN1.3_72d",  1, 1.30, 0.720,  0,  0, true,   512,  512},
            {"S_Z1.15_56d",  2, 1.15, 0.565,  0,  0, true,   512,  512},
            // High-skew / high-slot profiles for 1K & 2K (eliminates L0 REAL & PROSE residual spills!)
            {"S_LN1.40_xs",  1, 1.40, 1.035, 16, 20, false, 1024, 2048},
            {"S_LN2.20",     1, 2.20, 1.050, 16, 20, false, 1024, 2048},
            {"S_Z1.65",      2, 1.65, 1.050, 16, 20, false, 1024, 2048},
            {"S_Z2.00",      2, 2.00, 1.080, 20, 22, false, 1024, 2048},
        };

        const uint64_t red_meta_a = is_16k_ns ? (mw_in_addr + uint64_t(T_c) * kMoeTopk * 4ull) : 0ull;
        auto add_spec = [&](const CurveSpec& sp) {
            if (T_c < sp.min_T || T_c > sp.max_T) return;
            const uint32_t mcap = is_16k_ns ? 2048u : 1024u;
            auto caps = make_curve_caps(T_c, sp.kind, sp.param, sp.scale, sp.n_med, sp.n_sm, mcap, sp.drop_tiny);
            if (caps.size() > kResSlotBase) caps.resize(kResSlotBase);
            uint32_t sc_sum = 0u;
            for (uint16_t c : caps) sc_sum += c;
            if (is_16k_ns && sc_sum > kResDnBase16k) return;
            V5MoeArena A{};
            if (T_c <= 4096u) {
                A = V5MoeArena::build_compact(rt.sram_base(), rt.sram_size(), T_c);
            } else if (is_16k_ns) {
                A = V5MoeArena::build_16k(rt.sram_base(), rt.sram_size(), sc, 3840u, red_meta_a);
            } else {
                const uint32_t br = use_sram_gu_8k ? 1056u : ((sc_sum <= 46u * 1452u) ? 1452u : 1512u);
                A = V5MoeArena::build_8k(rt.sram_base(), rt.sram_size(), sc, br);
            }
            profiles_.push_back(build_primary_profile(
                rt, get_mme, kb, A, sp.name, caps, dummy_addr, dummy_w13_addr, dummy_w2_addr));
        };
        if (T_c <= 2048u) {
            for (const auto& sp : kSpecsShort) add_spec(sp);
            if (v7_ext_profs) for (const auto& sp : kSpecsShortV7Ext) add_spec(sp);
        } else {
            // Keep canonical kSpecs unchanged for T_c >= 4096 to preserve 100% bit-exact BF16 RMW order (cos=1.000000)!
            for (const auto& sp : kSpecs) add_spec(sp);
        }
        // Sort profiles ascending by `sort_cost` (weight-BW floor aware for short-T, exact `sum_caps` for 4K/8K)
        // so select_and_pack() breaks on the FIRST zero-residual fit!
        std::stable_sort(profiles_.begin(), profiles_.end(),
                         [](const V5MoeProfilePlan& a, const V5MoeProfilePlan& b) {
                             return a.sort_cost < b.sort_cost;
                         });

        // 2. Build pre-compiled fixed-slot residual plans (slot0 = kResSlotBase = 352, up to 160 slots!)
        const V5MoeArena A_res = (T_c <= 4096u)
            ? V5MoeArena::build_compact(rt.sram_base(), rt.sram_size(), T_c)
            : (is_16k_ns ? V5MoeArena::build_16k(rt.sram_base(), rt.sram_size(), sc, 3840u, red_meta_a)
                         : V5MoeArena::build_8k(rt.sram_base(), rt.sram_size(), sc, use_sram_gu_8k ? 1056u : 1512u));
        std::vector<uint32_t> res_gs;
        if (T_c <= 1024u)      res_gs = {1u, 2u, 4u, 8u, 12u};
        else if (T_c <= 4096u) res_gs = {1u, 2u, 4u, 8u, 12u, 16u};
        else if (is_16k_ns)    res_gs = {1u, 2u, 4u, 8u, 14u, 22u};
        else if (use_sram_gu_8k) res_gs = {1u, 2u, 4u, 8u, 16u, 40u};
        else                   res_gs = {1u, 2u, 4u, 8u, 16u, 32u};
        for (uint32_t ng : res_gs) {
            residuals_.push_back(build_residual_plan(
                rt, get_mme, kb, A_res, ng, res_cap_, res_per_g_, dummy_addr, dummy_w13_addr, dummy_w2_addr));
        }

        // 3. Store A_res for lazy `fin_plan_` compilation (only compiled if ever requested!)
        fin_arena_ = A_res;
        ready_ = true;
    }

    bool ready() const noexcept { return ready_; }
    uint32_t chunk_size() const noexcept { return T_c_; }
    size_t count_plans(size_t* out_primary = nullptr, size_t* out_0res = nullptr, size_t* out_res = nullptr) const noexcept {
        size_t np = 0u, n0 = 0u, nr = 0u;
        for (const auto& p : profiles_) {
            np += p.prefix_plans.size() + (p.last_nofin ? 1u : 0u);
            if (p.last_0res) ++n0;
        }
        for (const auto& r : residuals_) {
            if (r.plan) ++nr;
            if (r.plan_nofin) ++nr;
        }
        if (out_primary) *out_primary = np;
        if (out_0res)    *out_0res    = n0;
        if (out_res)     *out_res     = nr;
        return np + n0 + nr + (fin_plan_ ? 1u : 0u);
    }

    bool needs_build(const auto& R, bool want_0res, bool want_res_nofin = false) const noexcept {
        const auto& P = profiles_[R.profile_idx];
        if (want_0res ? P.plans_0res.empty() : P.plans.empty()) return true;
        if (R.res != nullptr) {
            const size_t ri = static_cast<size_t>(R.res - residuals_.data());
            const auto& RP = residuals_[ri];
            if (want_res_nofin && T_c_ == 4096u) {
                if (!RP.plan_nofin) return true;
            } else {
                if (!RP.plan) return true;
            }
        }
        return false;
    }

    void ensure_pack_plans(const auto& R, bool want_0res, bool want_res_nofin = false) {
        auto& P = profiles_[R.profile_idx];
        const size_t n_pl = P.plan_grp_ranges.size();
        if (want_0res ? P.plans_0res.empty() : P.plans.empty()) {
            if (n_pl > 1u && P.prefix_plans.empty()) {
                build_wave_plan_core(*rt_, get_mme_, kb_, P.arena, P.groups, P.full_cap, P.full_ro, P.full_dn,
                                     /*do_stage_compact=*/true, /*append_fin=*/false,
                                     dummy_addr_, dummy_w13_addr_, dummy_w2_addr_,
                                     P.prefix_plans, nullptr, kBuildPrefixOnly);
            }
            if (want_0res) {
                if (!P.last_0res) {
                    std::vector<std::unique_ptr<DirectPlan>> tmp;
                    build_wave_plan_core(*rt_, get_mme_, kb_, P.arena, P.groups, P.full_cap, P.full_ro, P.full_dn,
                                         /*do_stage_compact=*/true, /*append_fin=*/true,
                                         dummy_addr_, dummy_w13_addr_, dummy_w2_addr_,
                                         tmp, nullptr, uint32_t(n_pl - 1u));
                    P.last_0res = std::move(tmp[0]);
                }
                P.plans_0res.clear();
                P.plans_0res.reserve(n_pl);
                for (auto& pp : P.prefix_plans) P.plans_0res.push_back(pp.get());
                P.plans_0res.push_back(P.last_0res.get());
            } else {
                if (!P.last_nofin) {
                    std::vector<std::unique_ptr<DirectPlan>> tmp;
                    build_wave_plan_core(*rt_, get_mme_, kb_, P.arena, P.groups, P.full_cap, P.full_ro, P.full_dn,
                                         /*do_stage_compact=*/true, /*append_fin=*/false,
                                         dummy_addr_, dummy_w13_addr_, dummy_w2_addr_,
                                         tmp, nullptr, uint32_t(n_pl - 1u));
                    P.last_nofin = std::move(tmp[0]);
                }
                P.plans.clear();
                P.plans.reserve(n_pl);
                for (auto& pp : P.prefix_plans) P.plans.push_back(pp.get());
                P.plans.push_back(P.last_nofin.get());
            }
        }
        if (R.res != nullptr) {
            const size_t ri = static_cast<size_t>(R.res - residuals_.data());
            auto& RP = residuals_[ri];
            if (want_res_nofin && T_c_ == 4096u) {
                if (!RP.plan_nofin) {
                    std::vector<std::unique_ptr<DirectPlan>> tmp;
                    build_wave_plan_core(*rt_, get_mme_, kb_, RP.arena, RP.groups, RP.full_cap, RP.full_ro, RP.full_dn,
                                         /*do_stage_compact=*/false, /*append_fin=*/false,
                                         dummy_addr_, dummy_w13_addr_, dummy_w2_addr_, tmp);
                    RP.plan_nofin = std::move(tmp[0]);
                }
            } else if (!RP.plan) {
                std::vector<std::unique_ptr<DirectPlan>> tmp;
                build_wave_plan_core(*rt_, get_mme_, kb_, RP.arena, RP.groups, RP.full_cap, RP.full_ro, RP.full_dn,
                                     /*do_stage_compact=*/false, /*append_fin=*/true,
                                     dummy_addr_, dummy_w13_addr_, dummy_w2_addr_, tmp);
                RP.plan = std::move(tmp[0]);
            }
        }
    }

    struct PackResult {
        bool               ok          = false;
        size_t             profile_idx = 0;
        const V5MoeProfilePlan* primary = nullptr;
        const V5MoeResPlan*     res     = nullptr;  // nullptr when 0 residual!
        DirectPlan*             fin     = nullptr;
        uint32_t           n_chunks    = 0u;
        uint32_t           used_p_slots = 0u;
        uint32_t           used_r_slots = 0u;
        // Per-slot expert IDs for patching (primary: [0..primary->total_slots-1], res: [0..res->total_slots-1])
        std::array<uint16_t, kMaxSlots> slot_eid{};
    };

    // Fast (< 4 us) selector + compact V5ScatterJob builder.
    // Returns PackResult; populates `pool_job` & clears unused `h_hdr` slots to {0,0,0,0}.
    PackResult select_and_pack(const uint16_t* cnt,
                               const int32_t* tids_ptr,
                               const float* twts_ptr,
                               int32_t* h_hdr,
                               uint32_t* h_mw,
                               V5ScatterJob& pool_job,
                               uint16_t exp_first_chk[kMoeE],
                               uint16_t chunk_len[512],
                               uint16_t chunk_eid[512],
                               int* layer_hint_pi = nullptr,
                               uint32_t T_real = 0u,
                               uint32_t* h_red_meta = nullptr) noexcept {
        PackResult R{};
        if (!ready_) return R;

        // Sort active experts descending ONCE (~1.2 us) -> O(K) linear merge across all 14 profiles (~5 us total vs 137 us heap!)
        uint32_t sorted_e[kMoeE];
        uint32_t n_act = 0u;
        for (uint32_t e = 0u; e < kMoeE; ++e) {
            if (cnt[e] > 0u) sorted_e[n_act++] = (uint32_t(cnt[e]) << 8) | e;
        }
        std::sort(sorted_e, sorted_e + n_act, std::greater<uint32_t>());

        auto ov_insert = [](uint32_t* ov, uint32_t& ov_n, uint32_t val) noexcept {
            // Keep tiny overflow array sorted descending (typically 0..6 entries)
            uint32_t pos = ov_n;
            while (pos > 0u && ov[pos - 1u] < val) {
                ov[pos] = ov[pos - 1u];
                --pos;
            }
            ov[pos] = val;
            ++ov_n;
        };

        const uint32_t eff_T_chk    = (T_real > 0u && T_real < T_c_) ? T_real : T_c_;
        const uint32_t total_assign = eff_T_chk * kMoeTopk;

        auto eval_profile_bounded = [&](size_t pi, uint32_t lim, uint32_t& out_res_chunks) noexcept -> bool {
            const auto& P = profiles_[pi];
            const uint32_t n_sl = P.total_slots;
            if (lim != UINT32_MAX) {
                // Exact O(1) slot-count lower bound: even with 0 splits, >= n_act - n_sl items spill.
                if (n_act > n_sl && (n_act - n_sl) > lim) return false;
                // Exact O(1) volume lower bound: deficit tokens require >= ceil(def / res_cap_) chunks.
                if (total_assign > P.sum_caps) {
                    const uint64_t def = uint64_t(total_assign) - uint64_t(P.sum_caps);
                    if (def > uint64_t(lim) * uint64_t(res_cap_)) return false;
                }
            }
            const uint64_t max_splits = (lim == UINT32_MAX)
                ? UINT64_MAX
                : (uint64_t(n_sl) + uint64_t(lim) - uint64_t(n_act));
            const uint64_t waste_lim = (lim == UINT32_MAX)
                ? UINT64_MAX
                : (uint64_t(P.sum_caps) + uint64_t(lim) * uint64_t(res_cap_) - uint64_t(total_assign));

            uint32_t ov[256];
            uint32_t ov_h = 0u, ov_t = 0u;
            uint32_t si = 0u;
            uint64_t splits = 0ull;
            uint64_t waste  = 0ull;
            const uint16_t* caps = P.caps_desc.data();
            for (uint32_t rank = 0u; rank < n_sl; ++rank) {
                uint32_t top;
                if (ov_h < ov_t && (si >= n_act || ov[ov_h] >= sorted_e[si])) {
                    top = ov[ov_h++];
                } else if (si < n_act) {
                    top = sorted_e[si++];
                } else {
                    break;
                }
                const uint32_t rem = top >> 8;
                const uint32_t cap = caps[rank];
                if (rem > cap) {
                    if (++splits > max_splits) return false;
                    const uint32_t nrem = ((rem - cap) << 8) | (top & 255u);
                    // Insert into ov[ov_h..ov_t] sorted descending
                    if (ov_t < 256u) {
                        uint32_t len = ov_t - ov_h;
                        ov_insert(ov + ov_h, len, nrem);
                        ov_t = ov_h + len;
                    } else {
                        // Compact & insert
                        const uint32_t len0 = ov_t - ov_h;
                        std::memmove(ov, ov + ov_h, len0 * sizeof(uint32_t));
                        ov_h = 0u; ov_t = len0;
                        if (ov_t < 256u) ov_insert(ov, ov_t, nrem);
                    }
                } else if (rem < cap) {
                    waste += uint64_t(cap - rem);
                    if (waste > waste_lim) return false;
                }
            }
            uint32_t rc = 0u;
            for (uint32_t i = ov_h; i < ov_t; ++i) {
                const uint32_t rem = ov[i] >> 8;
                rc += (rem + res_cap_ - 1u) / res_cap_;
            }
            for (uint32_t i = si; i < n_act; ++i) {
                const uint32_t rem = sorted_e[i] >> 8;
                rc += (rem + res_cap_ - 1u) / res_cap_;
            }
            if (rc > lim) return false;
            out_res_chunks = rc;
            return true;
        };

        // 100% deterministic, history-independent, strictly optimal branch-and-bound scan:
        // Profiles are sorted ascending by sum_caps; tie-breaking strictly minimizes (rc, pi),
        // which is equivalent to minimizing (rc, rows, pi). Seeding from layer_hint_pi ONLY
        // tightens the branch-and-bound ceiling `lim` and provably never changes the chosen `best_pi`.
        size_t best_pi = 0;
        uint32_t best_rc = UINT32_MAX;
        const size_t n_prof = profiles_.size();
        auto try_pi = [&](size_t pi) noexcept {
            uint32_t lim = UINT32_MAX;
            if (best_rc != UINT32_MAX) {
                if (pi < best_pi) {
                    lim = best_rc;
                } else {
                    if (best_rc == 0u) return;
                    lim = best_rc - 1u;
                }
            }
            uint32_t rc = 0u;
            if (eval_profile_bounded(pi, lim, rc)) {
                best_rc = rc;
                best_pi = pi;
            }
        };
        int hint_pi = -1;
        if (layer_hint_pi && *layer_hint_pi >= 0 && size_t(*layer_hint_pi) < n_prof) {
            hint_pi = *layer_hint_pi;
            try_pi(size_t(hint_pi));
        }
        for (size_t pi = 0u; pi < n_prof; ++pi) {
            if (int(pi) == hint_pi) continue;
            if (best_rc == 0u && pi > best_pi) break;
            if (profiles_[pi].sum_caps < total_assign) continue;
            try_pi(pi);
        }
        if (best_rc > 0u) {
            for (size_t pi = 0u; pi < n_prof; ++pi) {
                if (int(pi) == hint_pi) continue;
                if (profiles_[pi].sum_caps >= total_assign) continue;
                try_pi(pi);
            }
        }
        last_profile_idx_ = best_pi;
        if (layer_hint_pi) *layer_hint_pi = int(best_pi);

        const auto& P = profiles_[best_pi];
        const V5MoeResPlan* RP = nullptr;
        if (best_rc > 0u) {
            for (const auto& r : residuals_) {
                if (r.total_slots >= best_rc) { RP = &r; break; }
            }
            if (!RP) {
                R.ok = false;
                return R;
            }
        }

        // Materialize exact chunk-to-slot assignment using the same O(K) linear merge!
        // V10 W2-1: avoid 16 KiB full PCIe WC memset; write ONLY unused active slots to {eid=-1, nm=0} below!
        R.slot_eid.fill(0u);

        struct ExpChunk { uint16_t slot_id; uint16_t nm; uint16_t row_off; uint32_t dn_base; };
        uint8_t  exp_nchk[kMoeE]{};
        ExpChunk exp_chks[kMoeE][32];

        uint32_t ov[128];
        uint32_t ov_h = 0u, ov_t = 0u;
        uint32_t si = 0u;
        uint32_t used_p = 0u;
        for (uint32_t rank = 0u; rank < P.total_slots; ++rank) {
            uint32_t top;
            if (ov_h < ov_t && (si >= n_act || ov[ov_h] >= sorted_e[si])) {
                top = ov[ov_h++];
            } else if (si < n_act) {
                top = sorted_e[si++];
            } else {
                break;
            }
            const uint32_t rem = top >> 8;
            const uint32_t e   = top & 255u;
            const uint16_t cap = P.caps_desc[rank];
            const uint16_t sl  = P.desc_to_slot[rank];
            const uint16_t nm  = static_cast<uint16_t>(std::min<uint32_t>(rem, cap));
            if (exp_nchk[e] >= 32u) { R.ok = false; return R; }
            const uint32_t dnb = (sl < P.slot_dn_base.size()) ? P.slot_dn_base[sl] : 0u;
            exp_chks[e][exp_nchk[e]++] = {sl, nm, P.slot_row_off[sl], dnb};
            R.slot_eid[sl] = static_cast<uint16_t>(e);
            ++used_p;
            if (rem > cap) {
                const uint32_t nrem = ((rem - cap) << 8) | e;
                if (ov_t < 128u) {
                    uint32_t len = ov_t - ov_h;
                    ov_insert(ov + ov_h, len, nrem);
                    ov_t = ov_h + len;
                } else {
                    const uint32_t len0 = ov_t - ov_h;
                    std::memmove(ov, ov + ov_h, len0 * sizeof(uint32_t));
                    ov_h = 0u; ov_t = len0;
                    if (ov_t < 128u) ov_insert(ov, ov_t, nrem);
                }
            }
        }

        uint32_t used_r = 0u;
        auto drain_res = [&](uint32_t item) -> bool {
            uint32_t rem = item >> 8;
            const uint32_t e = item & 255u;
            while (rem > 0u) {
                if (used_r >= RP->total_slots || exp_nchk[e] >= 32u) return false;
                const uint16_t nm = static_cast<uint16_t>(std::min<uint32_t>(rem, res_cap_));
                const uint16_t sl = static_cast<uint16_t>(kResSlotBase + used_r);
                const uint32_t dnb = (used_r < RP->slot_dn_base.size()) ? RP->slot_dn_base[used_r] : 0u;
                exp_chks[e][exp_nchk[e]++] = {sl, nm, RP->slot_row_off[used_r], dnb};
                R.slot_eid[sl] = static_cast<uint16_t>(e);
                ++used_r;
                rem -= nm;
            }
            return true;
        };
        if (ov_h < ov_t || si < n_act) {
            if (!RP) { R.ok = false; return R; }
            for (uint32_t i = ov_h; i < ov_t; ++i) if (!drain_res(ov[i])) { R.ok = false; return R; }
            for (uint32_t i = si;   i < n_act; ++i) if (!drain_res(sorted_e[i])) { R.ok = false; return R; }
        }

        // Sparse unused-slot invalidation (8 bytes/unused slot vs 16,384 B full PCIe memset!)
        for (uint32_t rank = used_p; rank < P.total_slots; ++rank) {
            const uint32_t sl = P.desc_to_slot[rank];
            int32_t* hdr = h_hdr + size_t(sl >> 3) * 64u + size_t(sl & 7u) * 8u;
            hdr[0] = -1;
            hdr[1] = 0;
        }
        if (RP) {
            for (uint32_t ri = used_r; ri < RP->total_slots; ++ri) {
                const uint32_t sl = kResSlotBase + ri;
                int32_t* hdr = h_hdr + size_t(sl >> 3) * 64u + size_t(sl & 7u) * 8u;
                hdr[0] = -1;
                hdr[1] = 0;
            }
        }

        // Flatten per-expert chunks into V5ScatterJob (experts grouped contiguously for 16T AVX-512!)
        uint32_t ci = 0u;
        uint32_t flat_cursor = 0u;
        for (uint32_t e = 0u; e < kMoeE; ++e) {
            exp_first_chk[e] = static_cast<uint16_t>(ci);
            for (uint8_t j = 0u; j < exp_nchk[e]; ++j) {
                if (ci >= 512u) { R.ok = false; return R; }
                const auto& ec = exp_chks[e][j];
                chunk_eid[ci] = static_cast<uint16_t>(e);
                chunk_len[ci] = ec.nm;
                pool_job.chunk_flat_off[ci] = flat_cursor;
                pool_job.chunk_row_off[ci]  = ec.row_off;
                pool_job.chunk_dn_base[ci]  = ec.dn_base;
                pool_job.chunk_dst_ptr[ci]  = h_mw + flat_cursor;
                pool_job.chunk_hdr_ptr[ci]  = h_hdr + size_t(ec.slot_id >> 3) * 64u + size_t(ec.slot_id & 7u) * 8u;
                flat_cursor += ec.nm;
                ++ci;
            }
        }
        const uint32_t eff_T = (T_real > 0u && T_real < T_c_) ? T_real : T_c_;
        pool_job.tids_ptr      = tids_ptr;
        pool_job.twts_ptr      = twts_ptr;
        pool_job.T_c           = eff_T;
        pool_job.n_chunks      = ci;
        pool_job.n_assign      = eff_T * kMoeTopk;
        pool_job.exp_first_chk = exp_first_chk;
        pool_job.chunk_len     = chunk_len;
        pool_job.chunk_eid     = chunk_eid;
        pool_job.red_meta_ptr  = h_red_meta;

        R.ok           = true;
        R.profile_idx  = best_pi;
        R.primary      = &P;
        R.res          = RP;
        R.fin          = fin_plan_.get();
        R.n_chunks     = ci;
        R.used_p_slots = used_p;
        R.used_r_slots = used_r;
        return R;
    }

private:
    static std::vector<uint16_t> make_curve_caps(uint32_t T_c, int kind, double param,
                                                 double scale, uint32_t n_med, uint32_t n_sm,
                                                 uint32_t max_cap = 1024u, bool drop_tiny = false) {
        static constexpr uint16_t kValidFull[] = {
            4,8,16,32,48,64,80,96,112,128,144,160,176,192,224,256,288,320,352,384,416,448,480,512,
            576,640,704,768,832,896,960,1024,1152,1280,1408,1536,1792,2048
        };
        const size_t v_beg = (T_c <= 2048u) ? 0u : 2u;  // include m4, m8 for small-T (256..2048)!
        const uint32_t N = T_c * kMoeTopk;
        std::array<double, kMoeE> avg{};
        const int n_draws = (kind == 1) ? 64 : 1;
        std::mt19937 rng(42u + uint32_t(kind * 100) + uint32_t(param * 100.0));
        std::normal_distribution<double> nd(0.0, (kind == 1) ? param : 1.0);
        std::array<double, kMoeE> w{};
        std::array<uint32_t, kMoeE> c{};
        for (int d = 0; d < n_draws; ++d) {
            double sw = 0.0;
            for (uint32_t i = 0u; i < kMoeE; ++i) {
                if (kind == 0)      w[i] = 1.0;
                else if (kind == 1) w[i] = std::exp(nd(rng));
                else                w[i] = 1.0 / std::pow(double(i + 4u), param);
                sw += w[i];
            }
            uint32_t sum_c = 0u;
            for (uint32_t i = 0u; i < kMoeE; ++i) {
                c[i] = static_cast<uint32_t>(std::llround(double(N) * w[i] / sw));
                sum_c += c[i];
            }
            if (sum_c < N) c[0] += (N - sum_c);
            else if (sum_c > N && c[0] > sum_c - N) c[0] -= (sum_c - N);
            std::sort(c.begin(), c.end(), std::greater<uint32_t>());
            for (uint32_t i = 0u; i < kMoeE; ++i) avg[i] += double(c[i]) / double(n_draws);
        }

        std::vector<uint16_t> caps;
        caps.reserve(340);
        for (uint32_t i = 0u; i < kMoeE; ++i) {
            const double val = avg[i] * scale;
            if (drop_tiny && val < 2.2) continue;
            uint32_t rem = static_cast<uint32_t>(std::ceil(val));
            while (rem > max_cap) {
                caps.push_back(static_cast<uint16_t>(max_cap));
                rem -= max_cap;
            }
            if (rem > 0u) {
                uint16_t vc = static_cast<uint16_t>(max_cap);
                for (size_t vi = v_beg; vi < sizeof(kValidFull) / sizeof(kValidFull[0]); ++vi) {
                    if (kValidFull[vi] >= rem && kValidFull[vi] <= max_cap) { vc = kValidFull[vi]; break; }
                }
                caps.push_back(vc);
            }
        }
        const uint16_t c_med = (T_c <= 512u) ? 8u : ((T_c <= 1024u) ? 16u : ((T_c <= 4096u) ? 32u : 64u));
        const uint16_t c_sm  = (T_c <= 512u) ? 4u : ((T_c <= 1024u) ?  8u : ((T_c <= 4096u) ? 16u : 32u));
        for (uint32_t i = 0u; i < n_med; ++i) caps.push_back(c_med);
        for (uint32_t i = 0u; i < n_sm;  ++i) caps.push_back(c_sm);
        std::sort(caps.begin(), caps.end(), std::greater<uint16_t>());
        return caps;
    }

    static inline int pack_grp(uint32_t st, uint32_t cn) noexcept {
        return static_cast<int>((cn << 16) | st);
    }

    static constexpr uint32_t kBuildAll        = UINT32_MAX;
    static constexpr uint32_t kBuildPrefixOnly = UINT32_MAX - 1u;
    static constexpr uint32_t kBuildRangesOnly = UINT32_MAX - 2u;

    void build_wave_plan_core(DirectRuntime& rt,
                              const MmeGetter& get_mme,
                              const V5MoeKernels& kb,
                              const V5MoeArena& A,
                              const std::vector<V5MoeGroup>& groups,
                              const std::vector<uint16_t>& slot_cap_full,
                              const std::vector<uint16_t>& slot_row_off_full,
                              const std::vector<uint32_t>& slot_dn_base_full,
                              bool do_stage_compact,
                              bool append_fin,
                              uint64_t dummy_addr,
                              uint64_t dummy_w13_addr,
                              uint64_t dummy_w2_addr,
                              std::vector<std::unique_ptr<DirectPlan>>& out_plans,
                              std::vector<std::pair<uint32_t, uint32_t>>* out_ranges = nullptr,
                              uint32_t build_mode = kBuildAll) {
        const uint32_t total_G  = static_cast<uint32_t>(groups.size());
        const uint32_t n_assign = T_c_ * kMoeTopk;
        const uint32_t n_mw_vecs = (n_assign + 63u) / 64u;
        const uint32_t n_mw_pad  = n_mw_vecs * 64u;
        const int stage_pack = static_cast<int>((kHdrRows << 16) | n_mw_vecs);

        // Split-Flush pipeline (8K & 4K): small Plan 0 (12 groups -> flushes in ~16 us behind
        // Pass-2 scatter!), then Plan 1..k patch + PDMA flush 100% hidden behind Plan 0's GPU execution!
        static const bool split_4k = []() {
            const char* ev = std::getenv("QWEN4_PF_V5_MOE_4K_SPLIT");
            if (!ev || !ev[0]) return true;
            return std::strcmp(ev, "0") != 0;
        }();
        static const uint32_t short_split = []() -> uint32_t {
            const char* ev = std::getenv("QWEN4_PF_V7_SHORT_SPLIT");
            if (!ev || !ev[0]) return 4u;
            return static_cast<uint32_t>(std::strtoul(ev, nullptr, 10));
        }();
        static const uint32_t split_8k_cfg = []() -> uint32_t {
            const char* ev = std::getenv("QWEN4_PF_V10_MOE_8K_SPLIT");
            if (!ev || !ev[0]) return 6u;
            return static_cast<uint32_t>(std::strtoul(ev, nullptr, 10));
        }();
        uint32_t first_chunk = kMaxGrpsPerPlan;
        if (T_c_ <= 2048u) {
            first_chunk = (do_stage_compact && short_split > 0u && total_G > short_split + 2u) ? short_split : kMaxGrpsPerPlan;
        } else if (do_stage_compact && (T_c_ == 8192u || T_c_ == 16384u) && total_G > 14u) {
            if (split_8k_cfg > 0u && total_G <= split_8k_cfg + kMaxGrpsPerPlan) {
                first_chunk = split_8k_cfg;
            } else if (total_G <= 2u * kMaxGrpsPerPlan) {
                // V10 W2-3 (br=1056, total_G ~ 62..74): keep EXACTLY 2 plans (Plan 0 ~ 18..26 grps, Plan 1 <= 46 grps)!
                first_chunk = std::min<uint32_t>(kMaxGrpsPerPlan, std::max<uint32_t>(18u, total_G - 46u));
            } else {
                first_chunk = kMaxGrpsPerPlan;
            }
        } else if (do_stage_compact && split_4k && total_G > 14u) {
            first_chunk = 12u;
        }
        uint32_t pl_idx = 0u;
        for (uint32_t g_beg = 0u; g_beg < total_G; ++pl_idx) {
            const uint32_t step  = (g_beg == 0u) ? first_chunk : kMaxGrpsPerPlan;
            const uint32_t g_end = std::min(total_G, g_beg + step);
            if (out_ranges) out_ranges->push_back({g_beg, g_end});
            if (build_mode == kBuildRangesOnly) {
                g_beg = g_end;
                continue;
            }
            if (build_mode == kBuildPrefixOnly && g_end == total_G) {
                break;
            }
            if (build_mode != kBuildAll && build_mode != kBuildPrefixOnly && pl_idx != build_mode) {
                g_beg = g_end;
                continue;
            }
            const uint32_t G     = g_end - g_beg;
            const bool is_first_pl = do_stage_compact && (g_beg == 0u);
            const bool is_last_fin = append_fin && (g_end == total_G);

            static const bool use_v5_moe_hc = []() {
                const char* ev = std::getenv("QWEN4_PF_V5_MOE_HOST_CODE");
                return (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
            }();
            static const bool use_v10_p0_hc = []() {
                const char* ev = std::getenv("QWEN4_PF_V10_MOE_P0_HC");
                return (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
            }();
            auto p = std::make_unique<DirectPlan>(rt);
            // Keep Plan 0 HBM-resident by default (PCIe ECB fetch adds +156 us/L GPU penalty);
            // smaller split_8k_cfg=6 shrinks Plan 0 flush while Plan 1..k hide behind Plan 0 GPU.
            p->set_host_code(is_first_pl ? (use_v5_moe_hc || use_v10_p0_hc) : use_v5_moe_hc);
            SobBookV5 sb;

            auto add_gather_op = [&](uint32_t flags, int bank_x, int s0_a, int sa_a, int sb_a, int ws, int ss) {
                const std::array<DirectTpcTensor, 13> ts = {
                    t2d(dummy_addr,  DType::F32,  kMoe2I, kMoeE),
                    t2d(dummy_addr,  DType::F32,  kH,     kMoeE),
                    t2d(hdr_in_addr_,DType::I32,  64u,    kHdrRows),
                    t1d(mw_in_addr_, DType::I32,  n_mw_pad),
                    t2d(A.s_x_sram,  DType::F8,   kH,     T_c_),
                    t1d(dummy_addr,  DType::F32,  T_c_),
                    t2d(A.s_x[bank_x], DType::F8, kH,     A.bank_rows),
                    t2d(A.s_s13_bf,  DType::BF16, kMoe2I, kMoeE),
                    t2d(A.s_s2_bf,   DType::BF16, kH,     kMoeE),
                    t1d(A.s_xs,      DType::F32,  T_c_),
                    t2d(A.s_moe_acc, DType::BF16, kH,     T_c_),
                    t2d(A.s_hdr,     DType::I32,  64u,    kHdrRows),
                    t1d(A.s_mw,      DType::I32,  n_mw_pad),
                };
                const std::array<uint32_t, 5> srfs = {
                    (24u << 16) | flags, A.bank_rows, uint32_t(s0_a), uint32_t(sa_a), uint32_t(sb_a)
                };
                add_tpc_v5(*p, sb, kb.gather, ts, srfs, 24u, 24u, ws, ss);
            };

            auto add_swsc_op = [&](int s0_a, int sa_a, int sb_a, int bank, bool do_gath,
                                   int hs_wr_b, int hs_rd_b, int ws, int ss) {
                static const uint32_t swsc_cmd = []() {
                    const char* e = std::getenv("QWEN4_PF_V5_MOE_CMD");
                    return (e && *e) ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 0x0u;
                }();
                if (A.no_scatter) {
                    const uint32_t flags = (24u << 16) | (do_gath ? 0x400u : 0u);
                    const std::array<DirectTpcTensor, 9> ts = {
                        t2d(A.s_s13_bf,    DType::BF16, kMoe2I, kMoeE),
                        t2d(A.s_hdr,       DType::I32,  64u,    kHdrRows),
                        t1d(A.s_mw,        DType::I32,  n_mw_pad),
                        t2d(A.s_x_sram,    DType::F8,   kH,     T_c_),
                        t1d(A.s_xs,        DType::F32,  T_c_),
                        t2d(A.s_x[bank],   DType::F8,   kH,     A.bank_rows),
                        t2d(A.s_gu[bank],  DType::BF16, kMoe2I, A.bank_rows),
                        t2d(A.s_hq[bank],  DType::F8,   kMoeI,  A.bank_rows),
                        t1d(A.s_hs_all,    DType::I32,  kMaxDnRows16k),
                    };
                    const std::array<uint32_t, 4> srfs = {flags, uint32_t(s0_a), uint32_t(sa_a), 0u};
                    add_tpc_v5(*p, sb, kb.swsc_16k, ts, srfs, 24u, 24u, ws, ss, {}, {}, /*tpc_cmd=*/swsc_cmd);
                    return;
                }
                const uint32_t flags = (24u << 16) | (do_gath ? 0x400u : 0u) | 1u;
                const std::array<DirectTpcTensor, 13> ts = {
                    t2d(A.s_s13_bf, DType::BF16, kMoe2I, kMoeE),
                    t2d(A.s_s2_bf,  DType::BF16, kH,     kMoeE),
                    t2d(A.s_hdr,    DType::I32,  64u,    kHdrRows),
                    t1d(A.s_mw,     DType::I32,  n_mw_pad),
                    t2d(A.s_x_sram, DType::F8,   kH,     T_c_),
                    t1d(A.s_xs,     DType::F32,  T_c_),
                    t2d(A.s_x[bank], DType::F8,  kH,     A.bank_rows),
                    t1d(A.hs_bank(hs_rd_b), DType::I32,  A.bank_rows),
                    t2d(A.s_gu[bank],  DType::BF16, kMoe2I, A.bank_rows),
                    t2d(A.s_hq[bank],  DType::F8,   kMoeI,  A.bank_rows),
                    t1d(A.hs_bank(hs_wr_b), DType::I32,  A.bank_rows),
                    t2d(A.s_out[bank], DType::BF16, kH,     A.bank_rows),
                    t2d(A.s_moe_acc,   DType::BF16, kH,     T_c_),
                };
                const std::array<uint32_t, 5> srfs = {flags, 0u, uint32_t(s0_a), uint32_t(sa_a), uint32_t(sb_a)};
                add_tpc_v5(*p, sb, kb.swsc, ts, srfs, 24u, 24u, ws, ss, {}, {}, /*tpc_cmd=*/swsc_cmd);
            };

            auto add_tail_rmw_op = [&](int slot_a, int bank, int hs_rd_b, int ws, int ss) {
                const uint32_t flags = (24u << 16) | 1u;
                const std::array<DirectTpcTensor, 9> ts = {
                    t1d(dummy_addr, DType::F32, kH),
                    t2d(A.s_s2_bf,  DType::BF16, kH, kMoeE),
                    t2d(A.s_hdr,    DType::I32,  64u, kHdrRows),
                    t1d(dummy_addr, DType::F32,  T_c_),
                    t2d(sh_out_addr_, DType::BF16, kH, T_c_),
                    t1d(A.hs_bank(hs_rd_b), DType::I32, A.bank_rows),
                    t2d(A.s_out[bank], DType::BF16, kH, A.bank_rows),
                    t2d(A.s_moe_acc,   DType::BF16, kH, T_c_),
                    t2d(moe_out_addr_, DType::BF16, kH, T_c_),
                };
                const std::array<uint32_t, 4> srfs = {flags, 0u, uint32_t(slot_a), 0u};
                add_tpc_v5(*p, sb, kb.fin, ts, srfs, 24u, 24u, ws, ss);
            };

            const bool use_pair_1eng = pf_v11_moe_pair_enabled();
            auto w2_out_addr = [&](int bank, uint32_t sl) -> uint64_t {
                if (A.no_scatter) return A.d_dn_all + uint64_t(slot_dn_base_full[sl]) * kH * 2ull;
                return A.s_out[bank] + uint64_t(slot_row_off_full[sl]) * kH * 2ull;
            };
            auto emit_w13 = [&](uint32_t g_abs, int bank, int ws, int ss) {
                const auto& Gv = groups[g_abs];
                for (uint32_t bi = 0u; bi < Gv.cnt; ) {
                    const uint32_t sl0  = Gv.slot0 + bi;
                    const uint32_t cap0 = slot_cap_full[sl0];
                    const uint32_t r0   = slot_row_off_full[sl0];
                    if (use_pair_1eng && bi + 1u < Gv.cnt &&
                        slot_cap_full[sl0 + 1u] == cap0 && pf_v11_moe_pair_cap_ok(cap0)) {
                        const uint32_t sl1 = sl0 + 1u;
                        const uint32_t r1  = slot_row_off_full[sl1];
                        const auto& w13_1e = get_mme("moe_w13_f8_m" + std::to_string(cap0) + "_1eng");
                        add_mme_pair_v5(*p, sb, w13_1e,
                                        A.s_x[bank]  + uint64_t(r0) * kH,
                                        dummy_w13_addr,
                                        A.s_gu[bank] + uint64_t(r0) * kMoe2I * 2ull,
                                        A.s_x[bank]  + uint64_t(r1) * kH,
                                        dummy_w13_addr,
                                        A.s_gu[bank] + uint64_t(r1) * kMoe2I * 2ull,
                                        (bi == 0u) ? ws : -1, ss,
                                        {-1, int(1000u + sl0), -1, -1},
                                        {-1, int(1000u + sl1), -1, -1});
                        bi += 2u;
                    } else {
                        const auto& w13_t = get_mme("moe_w13_f8_m" + std::to_string(cap0));
                        add_mme_v5(*p, sb, w13_t,
                                   A.s_x[bank]  + uint64_t(r0) * kH,
                                   dummy_w13_addr,
                                   A.s_gu[bank] + uint64_t(r0) * kMoe2I * 2ull,
                                   (bi == 0u) ? ws : -1, ss,
                                   {-1, int(1000u + sl0), -1, -1});
                        bi += 1u;
                    }
                }
            };
            auto emit_w2 = [&](uint32_t g_abs, int bank, int ws, int ss) {
                const auto& Gv = groups[g_abs];
                for (uint32_t bi = 0u; bi < Gv.cnt; ) {
                    const uint32_t sl0  = Gv.slot0 + bi;
                    const uint32_t cap0 = slot_cap_full[sl0];
                    const uint32_t r0   = slot_row_off_full[sl0];
                    if (use_pair_1eng && bi + 1u < Gv.cnt &&
                        slot_cap_full[sl0 + 1u] == cap0 && pf_v11_moe_pair_cap_ok(cap0)) {
                        const uint32_t sl1 = sl0 + 1u;
                        const uint32_t r1  = slot_row_off_full[sl1];
                        const auto& w2_1e  = get_mme("moe_w2_f8_m" + std::to_string(cap0) + "_1eng");
                        add_mme_pair_v5(*p, sb, w2_1e,
                                        A.s_hq[bank] + uint64_t(r0) * kMoeI,
                                        dummy_w2_addr,
                                        w2_out_addr(bank, sl0),
                                        A.s_hq[bank] + uint64_t(r1) * kMoeI,
                                        dummy_w2_addr,
                                        w2_out_addr(bank, sl1),
                                        (bi == 0u) ? ws : -1, ss,
                                        {-1, int(2000u + sl0), -1, -1},
                                        {-1, int(2000u + sl1), -1, -1});
                        bi += 2u;
                    } else {
                        const auto& w2_t = get_mme("moe_w2_f8_m" + std::to_string(cap0));
                        add_mme_v5(*p, sb, w2_t,
                                   A.s_hq[bank] + uint64_t(r0) * kMoeI,
                                   dummy_w2_addr,
                                   w2_out_addr(bank, sl0),
                                   (bi == 0u) ? ws : -1, ss,
                                   {-1, int(2000u + sl0), -1, -1});
                        bi += 1u;
                    }
                }
            };
            auto emit_w2_w13_interl = [&](uint32_t g_w2, uint32_t g_w13, int bank, int ws, int ss) {
                const auto& Gw2  = groups[g_w2];
                const auto& Gw13 = groups[g_w13];
                uint32_t i2 = 0u, i13 = 0u;
                bool first_mme = true;
                while (i2 < Gw2.cnt || i13 < Gw13.cnt) {
                    if (i2 < Gw2.cnt) {
                        const uint32_t sl0  = Gw2.slot0 + i2;
                        const uint32_t cap0 = slot_cap_full[sl0];
                        const uint32_t r0   = slot_row_off_full[sl0];
                        if (use_pair_1eng && i2 + 1u < Gw2.cnt &&
                            slot_cap_full[sl0 + 1u] == cap0 && pf_v11_moe_pair_cap_ok(cap0)) {
                            const uint32_t sl1 = sl0 + 1u;
                            const uint32_t r1  = slot_row_off_full[sl1];
                            const auto& w2_1e  = get_mme("moe_w2_f8_m" + std::to_string(cap0) + "_1eng");
                            add_mme_pair_v5(*p, sb, w2_1e,
                                            A.s_hq[bank] + uint64_t(r0) * kMoeI,
                                            dummy_w2_addr,
                                            w2_out_addr(bank, sl0),
                                            A.s_hq[bank] + uint64_t(r1) * kMoeI,
                                            dummy_w2_addr,
                                            w2_out_addr(bank, sl1),
                                            first_mme ? ws : -1, ss,
                                            {-1, int(2000u + sl0), -1, -1},
                                            {-1, int(2000u + sl1), -1, -1});
                            i2 += 2u;
                        } else {
                            const auto& w2_t = get_mme("moe_w2_f8_m" + std::to_string(cap0));
                            add_mme_v5(*p, sb, w2_t,
                                       A.s_hq[bank] + uint64_t(r0) * kMoeI,
                                       dummy_w2_addr,
                                       w2_out_addr(bank, sl0),
                                       first_mme ? ws : -1, ss,
                                       {-1, int(2000u + sl0), -1, -1});
                            i2 += 1u;
                        }
                        first_mme = false;
                    }
                    if (i13 < Gw13.cnt) {
                        const uint32_t sl0  = Gw13.slot0 + i13;
                        const uint32_t cap0 = slot_cap_full[sl0];
                        const uint32_t r0   = slot_row_off_full[sl0];
                        if (use_pair_1eng && i13 + 1u < Gw13.cnt &&
                            slot_cap_full[sl0 + 1u] == cap0 && pf_v11_moe_pair_cap_ok(cap0)) {
                            const uint32_t sl1 = sl0 + 1u;
                            const uint32_t r1  = slot_row_off_full[sl1];
                            const auto& w13_1e = get_mme("moe_w13_f8_m" + std::to_string(cap0) + "_1eng");
                            add_mme_pair_v5(*p, sb, w13_1e,
                                            A.s_x[bank]  + uint64_t(r0) * kH,
                                            dummy_w13_addr,
                                            A.s_gu[bank] + uint64_t(r0) * kMoe2I * 2ull,
                                            A.s_x[bank]  + uint64_t(r1) * kH,
                                            dummy_w13_addr,
                                            A.s_gu[bank] + uint64_t(r1) * kMoe2I * 2ull,
                                            first_mme ? ws : -1, ss,
                                            {-1, int(1000u + sl0), -1, -1},
                                            {-1, int(1000u + sl1), -1, -1});
                            i13 += 2u;
                        } else {
                            const auto& w13_t = get_mme("moe_w13_f8_m" + std::to_string(cap0));
                            add_mme_v5(*p, sb, w13_t,
                                       A.s_x[bank]  + uint64_t(r0) * kH,
                                       dummy_w13_addr,
                                       A.s_gu[bank] + uint64_t(r0) * kMoe2I * 2ull,
                                       first_mme ? ws : -1, ss,
                                       {-1, int(1000u + sl0), -1, -1});
                            i13 += 1u;
                        }
                        first_mme = false;
                    }
                }
            };

            const int g0p = pack_grp(groups[g_beg].slot0, groups[g_beg].cnt);
            const int g1p = (G >= 2u) ? pack_grp(groups[g_beg + 1u].slot0, groups[g_beg + 1u].cnt) : -1;
            const int s_g0 = sb.alloc();

            auto add_fin_epilogue_op = [&](int ws, int ss) {
                if (A.no_scatter) {
                    const std::array<DirectTpcTensor, 6> ts = {
                        t2d(A.d_red_meta,  DType::I32,  kMoeTopk,      T_c_),
                        t1d(A.s_hs_all,    DType::I32,  kMaxDnRows16k),
                        t2d(A.s_s2_bf,     DType::BF16, kH,            kMoeE),
                        t2d(A.d_dn_all,    DType::BF16, kH,            kMaxDnRows16k),
                        t2d(sh_out_addr_,  DType::BF16, kH,            T_c_),
                        t2d(moe_out_addr_, DType::BF16, kH,            T_c_),
                    };
                    const std::array<uint32_t, 1> srfs = {T_c_};
                    add_tpc_v5(*p, sb, kb.reduce_16k, ts, srfs, T_c_, 24u, ws, ss, {}, {}, 0xfu);
                    return;
                }
                const uint32_t flags = (24u << 16) | 0x100u | 1u;  // add_sh=1, sh_fp8=0
                const std::array<DirectTpcTensor, 9> ts = {
                    t1d(dummy_addr,  DType::F32,  kH),
                    t2d(A.s_s2_bf,   DType::BF16, kH, kMoeE),
                    t2d(A.s_hdr,     DType::I32,  64u, kHdrRows),
                    t1d(dummy_addr,  DType::F32,  T_c_),
                    t2d(sh_out_addr_,DType::BF16, kH, T_c_),
                    t1d(A.hs_bank(0),DType::I32,  A.bank_rows),
                    t2d(A.s_out[0],  DType::BF16, kH, A.bank_rows),
                    t2d(A.s_moe_acc, DType::BF16, kH, T_c_),
                    t2d(moe_out_addr_, DType::BF16, kH, T_c_),
                };
                const std::array<uint32_t, 4> srfs = {flags, 0u, uint32_t(-1), T_c_};
                const std::array<int, 4> srf_tags  = {-1, 3000, -1, 3001};
                add_tpc_v5(*p, sb, kb.fin, ts, srfs, 24u, 24u, ws, ss, {}, srf_tags);
            };

            if (G == 1u) {
                if (is_first_pl) {
                    add_gather_op(0x800u | 0x2000u | 0x4000u, 0, stage_pack, g0p, -1, -1, s_g0);
                } else {
                    add_gather_op(0x2000u, 0, 0, g0p, -1, -1, s_g0);
                }
                const int s_m0 = sb.alloc(), s_sw0 = sb.alloc(), s_w2 = sb.alloc();
                const int s_fin = is_last_fin ? sb.alloc() : -1;
                emit_w13(g_beg, 0, s_g0, s_m0);
                add_swsc_op(-1, g0p, -1, 0, false, 0, 0, s_m0, s_sw0);
                if (A.no_scatter) {
                    emit_w2(g_beg, 0, s_sw0, is_last_fin ? s_w2 : -1);
                    if (is_last_fin) add_fin_epilogue_op(s_w2, -1);
                } else {
                    emit_w2(g_beg, 0, s_sw0, s_w2);
                    add_tail_rmw_op(g0p, 0, 0, s_w2, s_fin);
                    if (is_last_fin) add_fin_epilogue_op(s_fin, -1);
                }
            } else {
                const int s_mme_b[2] = {sb.alloc(), sb.alloc()};
                const int s_sw_b[2]  = {sb.alloc(), sb.alloc()};
                const int s_penult   = sb.alloc(), s_last_w2 = sb.alloc();
                const int s_g1       = sb.alloc();
                if (is_first_pl) {
                    add_gather_op(0x800u | 0x2000u | 0x4000u, 0, stage_pack, g0p, -1, -1, s_g0);
                } else {
                    add_gather_op(0x2000u, 0, 0, g0p, -1, -1, s_g0);
                }
                emit_w13(g_beg + 0u, 0, s_g0, s_mme_b[0]);
                add_gather_op(0x2000u, 1, 0, g1p, -1, s_g0, s_g1);
                emit_w13(g_beg + 1u, 1, s_g1, s_mme_b[1]);

                for (uint32_t g = 0u; g < G; ++g) {
                    const uint32_t ga = g_beg + g;
                    const int b = int(g & 1u);
                    const bool has_p2 = (g + 2u < G);
                    const int sa_a = pack_grp(groups[ga].slot0, groups[ga].cnt);
                    const int sb_a = (!A.no_scatter && g >= 2u) ? pack_grp(groups[ga - 2u].slot0, groups[ga - 2u].cnt) : -1;
                    const int s0_a = has_p2 ? pack_grp(groups[ga + 2u].slot0, groups[ga + 2u].cnt) : -1;
                    add_swsc_op(s0_a, sa_a, sb_a, b, has_p2, int(g & 3u),
                                (g >= 2u) ? int((g - 2u) & 3u) : 0, s_mme_b[b], s_sw_b[b]);
                    int sig_mme = -1;
                    if (has_p2) {
                        sig_mme = s_mme_b[b];
                        emit_w2_w13_interl(ga, ga + 2u, b, s_sw_b[b], sig_mme);
                    } else {
                        if (A.no_scatter) sig_mme = is_last_fin ? s_last_w2 : -1;
                        else              sig_mme = (g + 2u == G) ? s_penult : s_last_w2;
                        emit_w2(ga, b, s_sw_b[b], sig_mme);
                    }
                }
                if (A.no_scatter) {
                    if (is_last_fin) add_fin_epilogue_op(s_last_w2, -1);
                } else {
                    const uint32_t gp = g_beg + G - 2u, gl = g_beg + G - 1u;
                    const int s_fin = is_last_fin ? sb.alloc() : -1;
                    add_tail_rmw_op(pack_grp(groups[gp].slot0, groups[gp].cnt), int((G - 2u) & 1u),
                                    int((G - 2u) & 3u), s_penult, s_last_w2);
                    add_tail_rmw_op(pack_grp(groups[gl].slot0, groups[gl].cnt), int((G - 1u) & 1u),
                                    int((G - 1u) & 3u), s_last_w2, s_fin);
                    if (is_last_fin) add_fin_epilogue_op(s_fin, -1);
                }
            }

            p->prepare();
            p->pin_shadow();
            out_plans.push_back(std::move(p));
            g_beg = g_end;
        }
    }

    V5MoeProfilePlan build_primary_profile(DirectRuntime& rt,
                                           const MmeGetter& get_mme,
                                           const V5MoeKernels& kb,
                                           const V5MoeArena& A,
                                           const char* label,
                                           const std::vector<uint16_t>& caps_desc,
                                           uint64_t dummy_addr,
                                           uint64_t dummy_w13_addr,
                                           uint64_t dummy_w2_addr) {
        V5MoeProfilePlan P{};
        P.label       = label;
        P.bank_rows   = A.bank_rows;
        P.total_slots = static_cast<uint32_t>(caps_desc.size());
        P.caps_desc   = caps_desc;
        for (uint16_t c : caps_desc) {
            P.sum_caps  += c;
            P.sort_cost += (T_c_ <= 2048u) ? std::max<uint32_t>(c, 64u) : uint32_t(c);
        }

        // LPT bin-pack descending caps into balanced groups (<= max_sb slots & <= A.bank_rows rows!)
        const uint32_t max_sb = std::clamp<uint32_t>(kb.max_sb, 1u, 64u);
        uint32_t n_g = std::max<uint32_t>((P.total_slots + max_sb - 1u) / max_sb,
                                          (P.sum_caps + A.bank_rows - 1u) / A.bank_rows);
        if (n_g < 2u) n_g = 2u;
        std::vector<uint32_t> g_rem(192, 0u), g_cnt(192, max_sb), g_load(192, 0x00ffffffu);
        std::array<std::array<uint16_t, 64>, 192> g_items{};
        for (uint32_t g = 0u; g < n_g; ++g) { g_rem[g] = A.bank_rows; g_cnt[g] = 0u; g_load[g] = 0u; }

        for (uint32_t rank = 0u; rank < P.total_slots; ++rank) {
            const uint32_t cap = caps_desc[rank];
            uint32_t best_g = UINT32_MAX, best_ld = UINT32_MAX;
            for (uint32_t g = 0u; g < n_g; ++g) {
                if (g_cnt[g] < max_sb && g_rem[g] >= cap && g_load[g] < best_ld) {
                    best_ld = g_load[g];
                    best_g  = g;
                }
            }
            if (best_g == UINT32_MAX) {
                best_g = n_g++;
                g_rem[best_g] = A.bank_rows; g_cnt[best_g] = 0u; g_load[best_g] = 0u;
            }
            g_items[best_g][g_cnt[best_g]++] = static_cast<uint16_t>(rank);
            g_rem[best_g]  -= cap;
            g_load[best_g] += cap;
        }

        // Put 4 lightest groups at [0, 1, G-2, G-1] (zero-extra-group light head/tail!)
        std::vector<uint32_t> g_ord;
        for (uint32_t g = 0u; g < n_g; ++g) if (g_cnt[g] > 0u) g_ord.push_back(g);
        if (g_ord.size() >= 6u) {
            std::sort(g_ord.begin(), g_ord.end(), [&](uint32_t a, uint32_t b) { return g_load[a] < g_load[b]; });
            std::vector<uint32_t> tmp(g_ord.size());
            tmp[0] = g_ord[0]; tmp[1] = g_ord[1];
            for (size_t k = 4; k < g_ord.size(); ++k) tmp[k - 2] = g_ord[k];
            tmp[g_ord.size() - 2] = g_ord[2]; tmp[g_ord.size() - 1] = g_ord[3];
            g_ord = std::move(tmp);
        }

        P.desc_to_slot.assign(P.total_slots, 0u);
        P.slot_cap.assign(P.total_slots, 0u);
        P.slot_row_off.assign(P.total_slots, 0u);
        P.slot_dn_base.assign(P.total_slots, 0u);
        std::vector<uint16_t> full_cap(kMaxSlots, 0u), full_ro(kMaxSlots, 0u);
        std::vector<uint32_t> full_dn(kMaxSlots, 0u);
        uint32_t sl_cur = 0u;
        uint32_t dn_cur = 0u;
        for (uint32_t g : g_ord) {
            // Sort slots within each group descending by cap so identical small caps are adjacent for add_mme_pair!
            std::sort(g_items[g].begin(), g_items[g].begin() + g_cnt[g],
                      [&](uint16_t a, uint16_t b) { return caps_desc[a] > caps_desc[b]; });
            P.groups.push_back({sl_cur, g_cnt[g]});
            uint32_t ro = 0u;
            for (uint32_t j = 0u; j < g_cnt[g]; ++j) {
                const uint16_t rank = g_items[g][j];
                const uint32_t sl   = sl_cur + j;
                const uint16_t cap  = caps_desc[rank];
                P.desc_to_slot[rank] = static_cast<uint16_t>(sl);
                P.slot_cap[sl]       = cap;
                P.slot_row_off[sl]   = static_cast<uint16_t>(ro);
                P.slot_dn_base[sl]   = dn_cur;
                full_cap[sl]         = cap;
                full_ro[sl]          = static_cast<uint16_t>(ro);
                full_dn[sl]          = dn_cur;
                ro += cap;
                dn_cur += cap;
            }
            sl_cur += g_cnt[g];
        }

        P.arena    = A;
        P.full_cap = std::move(full_cap);
        P.full_ro  = std::move(full_ro);
        P.full_dn  = std::move(full_dn);
        // Compute plan group partition ranges ONLY; compile DirectPlans lazily on first select_and_pack hit!
        std::vector<std::unique_ptr<DirectPlan>> empty_tmp;
        build_wave_plan_core(rt, get_mme, kb, P.arena, P.groups, P.full_cap, P.full_ro, P.full_dn,
                             /*do_stage_compact=*/true, /*append_fin=*/false,
                             dummy_addr, dummy_w13_addr, dummy_w2_addr, empty_tmp, &P.plan_grp_ranges,
                             kBuildRangesOnly);
        return P;
    }

    V5MoeResPlan build_residual_plan(DirectRuntime& /*rt*/,
                                     const MmeGetter& /*get_mme*/,
                                     const V5MoeKernels& /*kb*/,
                                     const V5MoeArena& A,
                                     uint32_t n_groups,
                                     uint32_t cap,
                                     uint32_t slots_per_g,
                                     uint64_t /*dummy_addr*/,
                                     uint64_t /*dummy_w13_addr*/,
                                     uint64_t /*dummy_w2_addr*/) {
        V5MoeResPlan RP{};
        RP.n_groups    = n_groups;
        RP.cap         = cap;
        RP.slots_per_g = slots_per_g;
        RP.total_slots = n_groups * slots_per_g;
        RP.slot_row_off.assign(RP.total_slots, 0u);
        RP.slot_dn_base.assign(RP.total_slots, 0u);
        RP.arena = A;

        RP.groups.clear();
        RP.full_cap.assign(kMaxSlots, 0u);
        RP.full_ro.assign(kMaxSlots, 0u);
        RP.full_dn.assign(kMaxSlots, 0u);
        for (uint32_t g = 0u; g < n_groups; ++g) {
            const uint32_t sl0 = kResSlotBase + g * slots_per_g;
            RP.groups.push_back({sl0, slots_per_g});
            for (uint32_t j = 0u; j < slots_per_g; ++j) {
                const uint32_t idx = g * slots_per_g + j;
                const uint16_t ro  = static_cast<uint16_t>(j * cap);
                const uint32_t dnb = kResDnBase16k + idx * cap;
                RP.slot_row_off[idx] = ro;
                RP.slot_dn_base[idx] = dnb;
                RP.full_cap[sl0 + j] = static_cast<uint16_t>(cap);
                RP.full_ro[sl0 + j]  = ro;
                RP.full_dn[sl0 + j]  = dnb;
            }
        }
        return RP;
    }

    std::unique_ptr<DirectPlan> build_fin_only_plan(DirectRuntime& rt,
                                                    const V5MoeKernels& kb,
                                                    const V5MoeArena& A,
                                                    uint64_t dummy_addr) {
        static const bool use_v5_moe_hc = []() {
            const char* ev = std::getenv("QWEN4_PF_V5_MOE_HOST_CODE");
            return (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
        }();
        auto p = std::make_unique<DirectPlan>(rt);
        p->set_host_code(use_v5_moe_hc);
        SobBookV5 sb;
        if (A.no_scatter) {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.d_red_meta,  DType::I32,  kMoeTopk,      T_c_),
                t1d(A.s_hs_all,    DType::I32,  kMaxDnRows16k),
                t2d(A.s_s2_bf,     DType::BF16, kH,            kMoeE),
                t2d(A.d_dn_all,    DType::BF16, kH,            kMaxDnRows16k),
                t2d(sh_out_addr_,  DType::BF16, kH,            T_c_),
                t2d(moe_out_addr_, DType::BF16, kH,            T_c_),
            };
            const std::array<uint32_t, 1> srfs = {T_c_};
            add_tpc_v5(*p, sb, kb.reduce_16k, ts, srfs, T_c_, 24u, -1, -1, {}, {}, 0xfu);
            p->prepare();
            return p;
        }
        const uint32_t flags = (24u << 16) | 0x100u | 1u;  // add_sh=1, sh_fp8=0
        const std::array<DirectTpcTensor, 9> ts = {
            t1d(dummy_addr,  DType::F32,  kH),
            t2d(A.s_s2_bf,   DType::BF16, kH, kMoeE),
            t2d(A.s_hdr,     DType::I32,  64u, kHdrRows),
            t1d(dummy_addr,  DType::F32,  T_c_),
            t2d(sh_out_addr_,DType::BF16, kH, T_c_),
            t1d(A.hs_bank(0),DType::I32,  A.bank_rows),
            t2d(A.s_out[0],  DType::BF16, kH, A.bank_rows),
            t2d(A.s_moe_acc, DType::BF16, kH, T_c_),
            t2d(moe_out_addr_, DType::BF16, kH, T_c_),
        };
        const std::array<uint32_t, 4> srfs = {flags, 0u, uint32_t(-1), T_c_};
        add_tpc_v5(*p, sb, kb.fin, ts, srfs, 24u, 24u, -1, -1);
        p->prepare();
        return p;
    }

    DirectRuntime* rt_            = nullptr;
    MmeGetter      get_mme_{};
    V5MoeKernels   kb_{};
    uint64_t       dummy_addr_     = 0ull;
    uint64_t       dummy_w13_addr_ = 0ull;
    uint64_t       dummy_w2_addr_  = 0ull;
    V5MoeArena     fin_arena_{};
    bool     ready_        = false;
    uint32_t T_c_          = 0u;
    uint32_t res_cap_      = 128u;
    uint32_t res_per_g_    = 10u;
    uint64_t hdr_in_addr_  = 0ull;
    uint64_t mw_in_addr_   = 0ull;
    uint64_t sh_out_addr_  = 0ull;
    uint64_t moe_out_addr_ = 0ull;
    size_t   last_profile_idx_ = 2u;  // LN0.4 typical starting point
    std::vector<V5MoeProfilePlan> profiles_;
    std::vector<V5MoeResPlan>     residuals_;
    std::unique_ptr<DirectPlan>   fin_plan_;
};

}  // namespace pf_v5
}  // namespace qwen4_direct
