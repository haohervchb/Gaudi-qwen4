// SPDX-License-Identifier: Apache-2.0
// Explicit 48 MiB Gaudi2 SRAM Arena Allocators for Qwen4-35B-A3B-FP8 (1-GPU Direct-SCAL Engine).
//
// Guarantees:
//   - Bottom 64 KiB (0x10000) reserved for SCAL (usable arena: [sram_base + 0x10000, sram_base + 0x03000000)).
//   - Every allocation is strictly 256-byte aligned.
//   - Hard `assert_no_overlap()` verifies zero illegal overlaps & strict 48 MiB fit across every live phase.
//   - Decode mode keeps 4-stream HC residual (`x_res [T, 8192]`) & core activations PERSISTENT across ALL 40 layers
//     (zero HCCL on 1-GPU!).
//   - Prefill mode keeps GDN state `S [32, 128, 128]` F32 (2.0 MiB) SRAM-resident alongside chunk-64/128 WY ping-pong
//     tiles, aliased with QSA FlashGQA tiles, 1-plan 2-bank FP8 MoE (m_max=128/256), and Dense projection tiles.
#pragma once

#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4_direct {

inline constexpr uint64_t align_up(uint64_t v, uint64_t a = Qwen4Dims::SRAM_ALIGN) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

struct SramRegion {
    std::string name;
    std::string phase;
    uint64_t addr = 0;
    uint64_t bytes = 0;
    uint64_t end() const noexcept { return addr + bytes; }
};

class SramBumpAllocator {
public:
    SramBumpAllocator(uint64_t base, uint64_t limit, std::string phase)
        : base_(base), cur_(base), limit_(limit), phase_(std::move(phase)) {}

    uint64_t alloc(const std::string& name, uint64_t bytes, uint64_t align = Qwen4Dims::SRAM_ALIGN) {
        const uint64_t aligned = align_up(cur_, align);
        const uint64_t next = aligned + bytes;
        if (next > limit_) {
            std::ostringstream oss;
            oss << "qwen4_sram: SRAM overflow in phase '" << phase_ << "' allocating '" << name << "' ("
                << (double(bytes) / double(1ull << 20)) << " MiB): need "
                << (double(next - base_) / double(1ull << 20)) << " MiB > capacity "
                << (double(limit_ - base_) / double(1ull << 20)) << " MiB";
            throw std::runtime_error(oss.str());
        }
        regions_.push_back({name, phase_, aligned, bytes});
        cur_ = next;
        return aligned;
    }

    uint64_t cursor() const noexcept { return cur_; }
    uint64_t aligned_cursor(uint64_t align = Qwen4Dims::SRAM_ALIGN) const noexcept { return align_up(cur_, align); }
    uint64_t used() const noexcept { return cur_ - base_; }
    const std::vector<SramRegion>& regions() const noexcept { return regions_; }

private:
    uint64_t base_;
    uint64_t cur_;
    uint64_t limit_;
    std::string phase_;
    std::vector<SramRegion> regions_;
};

inline void assert_no_overlap(const std::vector<SramRegion>& regions,
                              uint64_t usable_base,
                              uint64_t usable_size,
                              const char* label) {
    if (regions.empty()) return;
    std::vector<SramRegion> sorted = regions;
    std::sort(sorted.begin(), sorted.end(), [](const SramRegion& a, const SramRegion& b) {
        if (a.addr != b.addr) return a.addr < b.addr;
        return a.end() < b.end();
    });
    const uint64_t usable_end = usable_base + usable_size;
    for (size_t i = 0; i < sorted.size(); ++i) {
        if ((sorted[i].addr % Qwen4Dims::SRAM_ALIGN) != 0ull) {
            throw std::runtime_error(std::string(label) + ": unaligned region '" + sorted[i].name + "'");
        }
        if (sorted[i].bytes == 0ull) {
            throw std::runtime_error(std::string(label) + ": zero-byte region '" + sorted[i].name + "'");
        }
        if (sorted[i].addr < usable_base || sorted[i].end() > usable_end) {
            throw std::runtime_error(std::string(label) + ": out-of-bounds region '" + sorted[i].name + "'");
        }
        if (i > 0 && sorted[i].addr < sorted[i - 1].end()) {
            throw std::runtime_error(std::string(label) + ": illegal overlap between '" + sorted[i - 1].name +
                                     "' and '" + sorted[i].name + "'");
        }
    }
}

// =============================================================================
// 1. Decode & Speculative-Verify 48 MiB SRAM Layout (T in 1..64)
// =============================================================================
struct Qwen4DecodeSramLayout {
    uint64_t sram_base = 0;
    uint64_t sram_size = Qwen4Dims::GAUDI2_SRAM_BYTES;
    uint64_t sram_reserved_bytes = Qwen4Dims::SRAM_RESERVED_BOTTOM;
    uint64_t usable_base = 0;
    uint64_t phase_base = 0;

    uint32_t T = 1;
    uint32_t qsa_w_tile = 2048;       // active QSA KV tile width (buffer sized >= 2176 for QSA_MAX_SEL=2051!)
    uint32_t qsa_w_buf = 2176;        // 17 * 128 >= QSA_MAX_SEL (2051)
    uint32_t qsa_idx_w = 2048;        // indexer scoring block width
    uint32_t moe_cap = 64;            // 1-plan FP8 MoE per-expert tile cap
    uint32_t moe_pool_rows = 1024;    // pre-gathered x_pool rows
    uint32_t moe_slab_slots = 256;    // max slab slots for sram_meta / sram_wt
    uint32_t lm_vocab_tile = Qwen4Dims::LM_HEAD_TILE_4;  // 62080 (4 tiles) or 24832 (10 tiles)

    // ---- Persistent Region (survives across ALL 40 layers — 1-GPU has ZERO HCCL!) ----
    uint64_t x_res = 0;         // BF16 [T, 8192]   (4-stream Hyper-Connection residual!)
    uint64_t x_norm = 0;        // BF16 [T, 8192]
    uint64_t x_norm_f8 = 0;     // F8   [T, 8192]
    uint64_t x_norm_s = 0;      // F32  [T]
    uint64_t hc_lowrank = 0;    // BF16 [T, 256]
    uint64_t hc_lowrank_f8 = 0; // F8   [T, 256]
    uint64_t hc_lowrank_s = 0;  // F32  [T]
    uint64_t hc_alpha = 0;      // F32  [T, 4]
    uint64_t u_in = 0;          // BF16 [T, 2048]
    uint64_t u_in_f8 = 0;       // F8   [T, 2048]
    uint64_t u_in_s = 0;        // F32  [T]
    uint64_t block_out = 0;     // BF16 [T, 2048]

    // ---- Aliased Phase-A: Attention / GDN / PLE / QSA (starts at phase_base) ----
    // GDN + PLE buffers
    uint64_t qkvz_buf = 0;      // BF16 [T, 12288]  (Q=2048, K=2048, V=4096, Z=4096)
    uint64_t ab_buf = 0;        // BF16 [T, 64]     (alpha[32] + beta[32])
    uint64_t gdn_out = 0;       // BF16 [T, 4096]
    uint64_t gdn_out_f8 = 0;    // F8   [T, 4096]
    uint64_t gdn_out_s = 0;     // F32  [T]
    uint64_t ple_k = 0;         // BF16 [T, 8192]
    uint64_t ple_v = 0;         // BF16 [T, 2048]
    uint64_t ple_gate = 0;      // BF16 [T, 2048]

    // QSA buffers (disjoint from GDN+PLE within Phase-A too — zero intra-phase aliasing risk!)
    uint64_t qsa_qkvg = 0;       // BF16 [T, 9216]   (Q=4096, K=512, V=512, G=4096)
    uint64_t qsa_idx_qk = 0;     // BF16 [T, 640]    (idx_q=512, idx_k=128)
    uint64_t qsa_idx_scores = 0; // F32  [T * 4, qsa_idx_w]
    uint64_t qsa_topk = 0;       // I32  [T, QSA_MAX_SEL]
    uint64_t qsa_k_tile = 0;     // BF16 [2, qsa_w_buf, 256]
    uint64_t qsa_v_tile = 0;     // BF16 [2, qsa_w_buf, 256]
    uint64_t qsa_scores = 0;     // F32  [2, T * 8, qsa_w_buf]
    uint64_t qsa_probs = 0;      // BF16 [2, T * 8, qsa_w_buf]
    uint64_t qsa_pv_f32 = 0;     // F32  [2, T * 8, 256]
    uint64_t qsa_o_acc = 0;      // F32  [2, T * 8, 256]
    uint64_t qsa_m = 0;          // F32  [2, T * 8]
    uint64_t qsa_l = 0;          // F32  [2, T * 8]
    uint64_t qsa_alpha = 0;      // F32  [2, T * 8]
    uint64_t qsa_o_bf16 = 0;     // BF16 [T, 4096]
    uint64_t qsa_o_f8 = 0;       // F8   [T, 4096]
    uint64_t qsa_o_s = 0;        // F32  [T]

    // ---- Aliased Phase-B: MoE + Shared Expert (starts at phase_base, aliases Phase-A!) ----
    uint64_t router_logits = 0;  // F32  [T, 256]
    uint64_t topk_ids = 0;       // I32  [T, 8]
    uint64_t topk_wts = 0;       // F32  [T, 8]
    uint64_t sh_gu = 0;          // BF16 [T, 1024]
    uint64_t sh_act = 0;         // BF16 [T, 512]
    uint64_t sh_act_f8 = 0;      // F8   [T, 512]
    uint64_t sh_act_s = 0;       // F32  [T]
    uint64_t sh_out = 0;         // BF16 [T, 2048]
    uint64_t moe_acc_f32 = 0;    // F32  [T, 2048]

    // 2-bank ping-pong 1-plan FP8 MoE arena (matching ep4/direct zero-bubble schedule!)
    uint64_t x_pool = 0;          // F8   [moe_pool_rows, 2048]
    uint64_t xs_pool = 0;         // F32  [moe_pool_rows, 64] (256B/row)
    uint64_t hs_pool = 0;         // F32  [moe_pool_rows, 64] (256B/row)
    uint64_t gu_raw[2] = {0, 0};  // BF16 [moe_cap, 1024] x 2
    uint64_t hq_tile[2] = {0, 0}; // F8   [moe_cap, 512]  x 2
    uint64_t out_raw[2] = {0, 0}; // BF16 [moe_cap, 2048] x 2
    uint64_t sram_meta = 0;       // I32  [moe_slab_slots, 256] (1024B/slot)
    uint64_t sram_wt = 0;         // F32  [moe_slab_slots, 256] (1024B/slot)

    // Small-T 24-TPC FP8 GEMV decode scratch (co-resident with Phase-B!)
    uint64_t moe_plan1 = 0;       // I32  [1 + 2 * T * 8]
    uint64_t moe_plan2 = 0;       // I32  [1 + 2 * T * 8]
    uint64_t moe_slot_w = 0;      // F32  [T * 8]
    uint64_t moe_gemv_y = 0;      // F32  [T * 8, 2048]

    // ---- Aliased Phase-C: LM Head (starts at phase_base, aliases Phase-A & Phase-B!) ----
    uint64_t lm_logits = 0;           // F32/BF16 [T, lm_vocab_tile] (bank 0)
    uint64_t lm_logits_bank[2] = {0, 0}; // double-buffered BF16/F32 [T, lm_vocab_tile] x 2
    uint64_t lm_top_val = 0;          // F32  [T, 64]
    uint64_t lm_top_idx = 0;          // I32  [T, 64]

    // ---- Accounting & Regions ----
    uint64_t persist_bytes = 0;
    uint64_t phase_a_peak = 0;
    uint64_t phase_b_peak = 0;
    uint64_t phase_c_peak = 0;
    uint64_t total_peak = 0;

    std::vector<SramRegion> persist_regions;
    std::vector<SramRegion> phase_a_regions;
    std::vector<SramRegion> phase_b_regions;
    std::vector<SramRegion> phase_c_regions;

    static Qwen4DecodeSramLayout build(uint64_t sram_base_,
                                       uint32_t T_,
                                       uint32_t qsa_w_tile_ = 2048u,
                                       uint32_t lm_vocab_tile_ = Qwen4Dims::LM_HEAD_TILE_4,
                                       uint64_t sram_size_ = Qwen4Dims::GAUDI2_SRAM_BYTES) {
        if (T_ == 0u || T_ > 64u) {
            throw std::invalid_argument("Qwen4DecodeSramLayout::build: T must be in [1, 64]");
        }
        if (qsa_w_tile_ == 0u || (qsa_w_tile_ % 128u) != 0u) {
            throw std::invalid_argument("Qwen4DecodeSramLayout::build: qsa_w_tile must be a positive multiple of 128");
        }
        const uint64_t cap = std::min(sram_size_, Qwen4Dims::GAUDI2_SRAM_BYTES);
        const uint64_t limit = sram_base_ + cap;

        Qwen4DecodeSramLayout L;
        L.sram_base = sram_base_;
        L.sram_size = cap;
        L.sram_reserved_bytes = Qwen4Dims::SRAM_RESERVED_BOTTOM;
        L.usable_base = sram_base_ + L.sram_reserved_bytes;
        L.T = T_;
        L.qsa_w_tile = qsa_w_tile_;
        L.qsa_w_buf = std::max<uint32_t>(qsa_w_tile_, 2176u);  // >= QSA_MAX_SEL (2051), multiple of 128
        L.qsa_idx_w = 2048u;
        L.moe_cap = 64u;
        L.moe_pool_rows = (T_ <= 16u) ? 512u : 1536u;
        L.moe_slab_slots = 256u;
        L.lm_vocab_tile = lm_vocab_tile_;

        // 1. Persistent across all 40 layers
        SramBumpAllocator per(L.usable_base, limit, "decode_persist");
        L.x_res         = per.alloc("x_res",         uint64_t(T_) * Qwen4Dims::HC_DIM * 2ull);
        L.x_norm        = per.alloc("x_norm",        uint64_t(T_) * Qwen4Dims::HC_DIM * 2ull);
        L.x_norm_f8     = per.alloc("x_norm_f8",     uint64_t(T_) * Qwen4Dims::HC_DIM * 1ull);
        L.x_norm_s      = per.alloc("x_norm_s",      uint64_t(T_) * 4ull);
        L.hc_lowrank    = per.alloc("hc_lowrank",    uint64_t(T_) * Qwen4Dims::HC_LOWRANK * 2ull);
        L.hc_lowrank_f8 = per.alloc("hc_lowrank_f8", uint64_t(T_) * Qwen4Dims::HC_LOWRANK * 1ull);
        L.hc_lowrank_s  = per.alloc("hc_lowrank_s",  uint64_t(T_) * 4ull);
        L.hc_alpha      = per.alloc("hc_alpha",      uint64_t(T_) * Qwen4Dims::HC_COUNT * 4ull);
        L.u_in          = per.alloc("u_in",          uint64_t(T_) * Qwen4Dims::H * 2ull);
        L.u_in_f8       = per.alloc("u_in_f8",       uint64_t(T_) * Qwen4Dims::H * 1ull);
        L.u_in_s        = per.alloc("u_in_s",        uint64_t(T_) * 4ull);
        L.block_out     = per.alloc("block_out",     uint64_t(T_) * Qwen4Dims::H * 2ull);

        L.phase_base = per.aligned_cursor();
        L.persist_bytes = L.phase_base - sram_base_;
        L.persist_regions = per.regions();

        // 2. Phase-A: Attention / GDN / PLE / QSA
        SramBumpAllocator pa(L.phase_base, limit, "decode_phase_a");
        L.qkvz_buf       = pa.alloc("qkvz_buf",       uint64_t(T_) * Qwen4Dims::GDN_QKVZ_DIM * 2ull);
        L.ab_buf         = pa.alloc("ab_buf",         uint64_t(T_) * Qwen4Dims::GDN_AB_DIM * 2ull);
        L.gdn_out        = pa.alloc("gdn_out",        uint64_t(T_) * Qwen4Dims::GDN_OUT_IN_DIM * 2ull);
        L.gdn_out_f8     = pa.alloc("gdn_out_f8",     uint64_t(T_) * Qwen4Dims::GDN_OUT_IN_DIM * 1ull);
        L.gdn_out_s      = pa.alloc("gdn_out_s",      uint64_t(T_) * 4ull);
        L.ple_k          = pa.alloc("ple_k",          uint64_t(T_) * Qwen4Dims::PLE_K_DIM * 2ull);
        L.ple_v          = pa.alloc("ple_v",          uint64_t(T_) * Qwen4Dims::PLE_V_DIM * 2ull);
        L.ple_gate       = pa.alloc("ple_gate",       uint64_t(T_) * Qwen4Dims::PLE_EMBED_DIM * 2ull);

        L.qsa_qkvg       = pa.alloc("qsa_qkvg",       uint64_t(T_) * Qwen4Dims::QSA_QKV_G_DIM * 2ull);
        L.qsa_idx_qk     = pa.alloc("qsa_idx_qk",     uint64_t(T_) * Qwen4Dims::QSA_IDX_QK_DIM * 2ull);
        L.qsa_idx_scores = pa.alloc("qsa_idx_scores", uint64_t(T_) * Qwen4Dims::QSA_IDX_HQ * L.qsa_idx_w * 4ull);
        L.qsa_topk       = pa.alloc("qsa_topk",       uint64_t(T_) * Qwen4Dims::QSA_MAX_SEL * 4ull);
        L.qsa_k_tile     = pa.alloc("qsa_k_tile",     uint64_t(Qwen4Dims::QSA_HKV) * L.qsa_w_buf * Qwen4Dims::QSA_D * 2ull);
        L.qsa_v_tile     = pa.alloc("qsa_v_tile",     uint64_t(Qwen4Dims::QSA_HKV) * L.qsa_w_buf * Qwen4Dims::QSA_D * 2ull);
        const uint64_t qsa_rows = uint64_t(Qwen4Dims::QSA_HKV) * T_ * Qwen4Dims::QSA_GRP;  // 16 * T
        L.qsa_scores     = pa.alloc("qsa_scores",     qsa_rows * L.qsa_w_buf * 4ull);
        L.qsa_probs      = pa.alloc("qsa_probs",      qsa_rows * L.qsa_w_buf * 2ull);
        L.qsa_pv_f32     = pa.alloc("qsa_pv_f32",     qsa_rows * Qwen4Dims::QSA_D * 4ull);
        L.qsa_o_acc      = pa.alloc("qsa_o_acc",      qsa_rows * Qwen4Dims::QSA_D * 4ull);
        L.qsa_m          = pa.alloc("qsa_m",          qsa_rows * 4ull);
        L.qsa_l          = pa.alloc("qsa_l",          qsa_rows * 4ull);
        L.qsa_alpha      = pa.alloc("qsa_alpha",      qsa_rows * 4ull);
        L.qsa_o_bf16     = pa.alloc("qsa_o_bf16",     uint64_t(T_) * Qwen4Dims::QSA_Q_DIM * 2ull);
        L.qsa_o_f8       = pa.alloc("qsa_o_f8",       uint64_t(T_) * Qwen4Dims::QSA_Q_DIM * 1ull);
        L.qsa_o_s        = pa.alloc("qsa_o_s",        uint64_t(T_) * 4ull);
        L.phase_a_peak = pa.aligned_cursor() - sram_base_;
        L.phase_a_regions = L.persist_regions;
        L.phase_a_regions.insert(L.phase_a_regions.end(), pa.regions().begin(), pa.regions().end());

        // 3. Phase-B: MoE + Shared Expert (aliases Phase-A!)
        SramBumpAllocator pb(L.phase_base, limit, "decode_phase_b");
        const uint64_t S_slots = uint64_t(T_) * Qwen4Dims::MOE_TOPK;
        L.router_logits = pb.alloc("router_logits", uint64_t(T_) * Qwen4Dims::MOE_E * 4ull);
        L.topk_ids      = pb.alloc("topk_ids",      S_slots * 4ull);
        L.topk_wts      = pb.alloc("topk_wts",      S_slots * 4ull);
        L.sh_gu         = pb.alloc("sh_gu",         uint64_t(T_) * Qwen4Dims::MOE_SH_2I * 2ull);
        L.sh_act        = pb.alloc("sh_act",        uint64_t(T_) * Qwen4Dims::MOE_SH_I * 2ull);
        L.sh_act_f8     = pb.alloc("sh_act_f8",     uint64_t(T_) * Qwen4Dims::MOE_SH_I * 1ull);
        L.sh_act_s      = pb.alloc("sh_act_s",      uint64_t(T_) * 4ull);
        L.sh_out        = pb.alloc("sh_out",        uint64_t(T_) * Qwen4Dims::H * 2ull);
        L.moe_acc_f32   = pb.alloc("moe_acc_f32",   uint64_t(T_) * Qwen4Dims::H * 4ull);

        L.x_pool        = pb.alloc("x_pool",        uint64_t(L.moe_pool_rows) * Qwen4Dims::H * 1ull);
        L.xs_pool       = pb.alloc("xs_pool",       uint64_t(L.moe_pool_rows) * 256ull);
        L.hs_pool       = pb.alloc("hs_pool",       uint64_t(L.moe_pool_rows) * 256ull);
        L.gu_raw[0]     = pb.alloc("gu_raw0",       uint64_t(L.moe_cap) * Qwen4Dims::MOE_2I * 2ull);
        L.gu_raw[1]     = pb.alloc("gu_raw1",       uint64_t(L.moe_cap) * Qwen4Dims::MOE_2I * 2ull);
        L.hq_tile[0]    = pb.alloc("hq_tile0",      uint64_t(L.moe_cap) * Qwen4Dims::MOE_I * 1ull);
        L.hq_tile[1]    = pb.alloc("hq_tile1",      uint64_t(L.moe_cap) * Qwen4Dims::MOE_I * 1ull);
        L.out_raw[0]    = pb.alloc("out_raw0",      uint64_t(L.moe_cap) * Qwen4Dims::H * 2ull);
        L.out_raw[1]    = pb.alloc("out_raw1",      uint64_t(L.moe_cap) * Qwen4Dims::H * 2ull);
        L.sram_meta     = pb.alloc("sram_meta",     uint64_t(L.moe_slab_slots) * 1024ull);
        L.sram_wt       = pb.alloc("sram_wt",       uint64_t(L.moe_slab_slots) * 1024ull);

        L.moe_plan1     = pb.alloc("moe_plan1",     (1ull + 2ull * S_slots) * 4ull);
        L.moe_plan2     = pb.alloc("moe_plan2",     (1ull + 2ull * S_slots) * 4ull);
        L.moe_slot_w    = pb.alloc("moe_slot_w",    S_slots * 4ull);
        L.moe_gemv_y    = pb.alloc("moe_gemv_y",    S_slots * Qwen4Dims::H * 4ull);

        L.phase_b_peak = pb.aligned_cursor() - sram_base_;
        L.phase_b_regions = L.persist_regions;
        L.phase_b_regions.insert(L.phase_b_regions.end(), pb.regions().begin(), pb.regions().end());

        // 4. Phase-C: LM Head (aliases Phase-A & Phase-B!)
        SramBumpAllocator pc(L.phase_base, limit, "decode_phase_c");
        const uint64_t lm_tile_bytes = uint64_t(T_) * L.lm_vocab_tile * 4ull;  // sized for F32 or BF16!
        L.lm_logits_bank[0] = pc.alloc("lm_logits0", lm_tile_bytes);
        L.lm_logits_bank[1] = pc.alloc("lm_logits1", lm_tile_bytes);
        L.lm_logits         = L.lm_logits_bank[0];
        L.lm_top_val        = pc.alloc("lm_top_val", uint64_t(T_) * 64ull * 4ull);
        L.lm_top_idx        = pc.alloc("lm_top_idx", uint64_t(T_) * 64ull * 4ull);
        L.phase_c_peak = pc.aligned_cursor() - sram_base_;
        L.phase_c_regions = L.persist_regions;
        L.phase_c_regions.insert(L.phase_c_regions.end(), pc.regions().begin(), pc.regions().end());

        L.total_peak = std::max({L.phase_a_peak, L.phase_b_peak, L.phase_c_peak});
        L.validate();
        return L;
    }

    void validate() const {
        const uint64_t usable_size = sram_size - sram_reserved_bytes;
        assert_no_overlap(persist_regions, usable_base, usable_size, "Qwen4DecodeSram::Persist");
        assert_no_overlap(phase_a_regions, usable_base, usable_size, "Qwen4DecodeSram::PhaseA(Attn/GDN/PLE/QSA)");
        assert_no_overlap(phase_b_regions, usable_base, usable_size, "Qwen4DecodeSram::PhaseB(MoE+Shared)");
        assert_no_overlap(phase_c_regions, usable_base, usable_size, "Qwen4DecodeSram::PhaseC(LMHead)");
        if (total_peak > sram_size || total_peak > Qwen4Dims::GAUDI2_SRAM_BYTES) {
            throw std::runtime_error("Qwen4DecodeSramLayout::validate: peak exceeds 48 MiB Gaudi2 SRAM");
        }
    }

    std::string report() const {
        auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "DecodeSRAM[T=" << std::setw(2) << T
            << ", W=" << qsa_w_tile << ", LM=" << lm_vocab_tile << "]: "
            << "persist=" << std::setw(5) << mib(persist_bytes) << " MiB, "
            << "A(Attn/GDN/QSA)=" << std::setw(5) << mib(phase_a_peak) << " MiB, "
            << "B(MoE)=" << std::setw(5) << mib(phase_b_peak) << " MiB, "
            << "C(LM)=" << std::setw(5) << mib(phase_c_peak) << " MiB | "
            << "PEAK=" << std::setw(5) << mib(total_peak) << " / " << mib(sram_size)
            << " MiB (headroom=" << std::setw(5) << mib(sram_size - total_peak) << " MiB)";
        return oss.str();
    }
};

// =============================================================================
// 2. Prefill 48 MiB SRAM Layout (T in {128, 256, 512, 1024, 2048})
// =============================================================================
struct Qwen4PrefillSramLayout {
    uint64_t sram_base = 0;
    uint64_t sram_size = Qwen4Dims::GAUDI2_SRAM_BYTES;
    uint64_t sram_reserved_bytes = Qwen4Dims::SRAM_RESERVED_BOTTOM;
    uint64_t usable_base = 0;

    uint32_t T = 512;
    uint32_t gdn_chunk = 64;          // 64 or 128 tokens per WY chunk
    uint32_t qsa_q_tile = 128;        // tokens per FlashGQA Q-tile (B=2 -> 128*8 = 1024 head-rows/KV head)
    uint32_t qsa_kv_tile = 512;       // keys per FlashGQA KV-tile
    uint32_t moe_m_max = 256;         // 128 or 256 tokens/expert in 1-plan FP8 MoE
    uint32_t moe_pool_rows = 4096;    // pre-gathered x_pool rows per plan wave
    uint32_t moe_slab_slots = 256;    // max slab slots for sram_meta / sram_wt
    uint32_t proj_tile = 512;         // tokens per Dense / HC / PLE projection tile

    // ---- Phase A1: SRAM-Resident GDN State S [32, 128, 128] F32 + Chunk-64/128 WY Ping-Pong ----
    uint64_t gdn_state_s = 0;          // F32  [32, 128, 128] = 2.00 MiB (RESIDENT across all chunks!)
    uint64_t gdn_state_bf16 = 0;       // BF16 [32, 128, 128] = 1.00 MiB (BF16 shadow for MME w@S / q@S)
    uint64_t k_tile[2] = {0, 0};       // BF16 [32, C, 128] x 2
    uint64_t q_tile[2] = {0, 0};       // BF16 [32, C, 128] x 2
    uint64_t v_tile[2] = {0, 0};       // BF16 [32, C, 128] x 2
    uint64_t a_inv[2] = {0, 0};        // F32  [32, C, C]   x 2 (strict lower-tri (I+L)^{-1})
    uint64_t a_inv_bf16[2] = {0, 0};   // BF16 [32, C, C]   x 2
    uint64_t u_tile[2] = {0, 0};       // F32  [32, C, 128] x 2 (A @ v_beta)
    uint64_t w_tile[2] = {0, 0};       // BF16 [32, C, 128] x 2 (A @ k_beta)
    uint64_t ws_tile[2] = {0, 0};      // F32  [32, C, 128] x 2 (w @ S & v_new = u - ws)
    uint64_t o_tile[2] = {0, 0};       // F32  [32, C, 128] x 2 (q @ S + qk @ v_new)
    uint64_t qk_tile[2] = {0, 0};      // F32  [32, C, C]   x 2 (causal q @ k^T)
    uint64_t qk_bf16[2] = {0, 0};      // BF16 [32, C, C]   x 2
    uint64_t kv_tile = 0;              // F32  [32, 128, 128] = 2.00 MiB (k^T @ v_new state delta)
    uint64_t g_tile[2] = {0, 0};       // F32  [32, C]      x 2 (log decay cumsum)
    uint64_t beta_tile[2] = {0, 0};    // F32  [32, C]      x 2

    // ---- Phase A2: Aliased QSA Prefill Attention Tiles (starts at usable_base!) ----
    uint64_t qsa_q_buf = 0;                // BF16 [2, qsa_q_tile * 8, 256]
    uint64_t qsa_k_buf[2] = {0, 0};        // BF16 [2, qsa_kv_tile, 256] x 2
    uint64_t qsa_v_buf[2] = {0, 0};        // BF16 [2, qsa_kv_tile, 256] x 2
    uint64_t qsa_scores_tile[2] = {0, 0};  // F32  [2, qsa_q_tile * 8, qsa_kv_tile] x 2
    uint64_t qsa_probs_tile[2] = {0, 0};   // BF16 [2, qsa_q_tile * 8, qsa_kv_tile] x 2
    uint64_t qsa_pv_tile[2] = {0, 0};      // F32  [2, qsa_q_tile * 8, 256] x 2
    uint64_t qsa_o_acc = 0;                // F32  [2, qsa_q_tile * 8, 256]
    uint64_t qsa_o_out = 0;                // BF16 [2, qsa_q_tile * 8, 256]
    uint64_t qsa_m = 0;                    // F32  [2, qsa_q_tile * 8]
    uint64_t qsa_l = 0;                    // F32  [2, qsa_q_tile * 8]
    uint64_t qsa_alpha[2] = {0, 0};        // F32  [2, qsa_q_tile * 8] x 2
    uint64_t qsa_idx_q = 0;                // BF16 [qsa_q_tile * 4, 128]
    uint64_t qsa_idx_k = 0;                // BF16 [2048, 128]
    uint64_t qsa_idx_scores = 0;           // F32  [qsa_q_tile * 4, 2048]
    uint64_t qsa_topk = 0;                 // I32  [qsa_q_tile, QSA_MAX_SEL]

    // ---- Phase B: Aliased 1-Plan HBM-FP8 MoE + Shared Expert Arena (starts at usable_base!) ----
    uint64_t x_pool = 0;          // F8   [moe_pool_rows, 2048]
    uint64_t xs_pool = 0;         // F32  [moe_pool_rows, 64] (256B/row)
    uint64_t hs_pool = 0;         // F32  [moe_pool_rows, 64] (256B/row)
    uint64_t gu_raw[2] = {0, 0};  // BF16 [moe_m_max, 1024] x 2
    uint64_t hq_tile[2] = {0, 0}; // F8   [moe_m_max, 512]  x 2
    uint64_t out_raw[2] = {0, 0}; // BF16 [moe_m_max, 2048] x 2
    uint64_t sram_meta = 0;       // I32  [moe_slab_slots, 256] (1024B/slot)
    uint64_t sram_wt = 0;         // F32  [moe_slab_slots, 256] (1024B/slot)
    uint64_t moe_acc_f32 = 0;     // F32  [T, 2048] (full-T SRAM F32 accumulator — 0 HBM atomics!)
    uint64_t router_logits = 0;   // F32  [T, 256]
    uint64_t topk_ids = 0;        // I32  [T, 8]
    uint64_t topk_wts = 0;        // F32  [T, 8]
    uint64_t sh_gu = 0;           // BF16 [proj_tile, 1024]
    uint64_t sh_act = 0;          // BF16 [proj_tile, 512]
    uint64_t sh_act_f8 = 0;       // F8   [proj_tile, 512]
    uint64_t sh_act_s = 0;        // F32  [proj_tile]
    uint64_t sh_out = 0;          // BF16 [proj_tile, 2048]

    // ---- Phase D: Aliased Dense / HC / PLE Projection Tile Arena (starts at usable_base!) ----
    uint64_t pf_x_res = 0;        // BF16 [proj_tile, 8192]
    uint64_t pf_x_norm = 0;       // BF16 [proj_tile, 8192]
    uint64_t pf_x_norm_f8 = 0;    // F8   [proj_tile, 8192]
    uint64_t pf_x_norm_s = 0;     // F32  [proj_tile]
    uint64_t pf_u_in = 0;         // BF16 [proj_tile, 2048]
    uint64_t pf_u_in_f8 = 0;      // F8   [proj_tile, 2048]
    uint64_t pf_u_in_s = 0;       // F32  [proj_tile]
    uint64_t pf_qkvz = 0;         // BF16 [proj_tile, 12288] (covers GDN qkvz / QSA qkvg / PLE k)
    uint64_t pf_ab = 0;           // BF16 [proj_tile, 64]
    uint64_t pf_hc_lowrank = 0;   // BF16 [proj_tile, 256]
    uint64_t pf_block_out = 0;    // BF16 [proj_tile, 2048]

    // ---- Accounting & Regions ----
    uint64_t gdn_peak = 0;
    uint64_t qsa_peak = 0;
    uint64_t moe_peak = 0;
    uint64_t dense_peak = 0;
    uint64_t total_peak = 0;

    std::vector<SramRegion> gdn_regions;
    std::vector<SramRegion> qsa_regions;
    std::vector<SramRegion> moe_regions;
    std::vector<SramRegion> dense_regions;

    static Qwen4PrefillSramLayout build(uint64_t sram_base_,
                                        uint32_t T_,
                                        uint32_t gdn_chunk_ = 64u,
                                        uint32_t moe_m_max_ = 256u,
                                        uint32_t qsa_q_tile_ = 128u,
                                        uint32_t qsa_kv_tile_ = 512u,
                                        uint64_t sram_size_ = Qwen4Dims::GAUDI2_SRAM_BYTES) {
        if (T_ == 0u || (T_ % 64u) != 0u) {
            throw std::invalid_argument("Qwen4PrefillSramLayout::build: T must be a positive multiple of 64");
        }
        if (gdn_chunk_ != 64u && gdn_chunk_ != 128u) {
            throw std::invalid_argument("Qwen4PrefillSramLayout::build: gdn_chunk must be 64 or 128");
        }
        if (moe_m_max_ != 128u && moe_m_max_ != 256u) {
            throw std::invalid_argument("Qwen4PrefillSramLayout::build: moe_m_max must be 128 or 256");
        }
        const uint64_t cap = std::min(sram_size_, Qwen4Dims::GAUDI2_SRAM_BYTES);
        const uint64_t limit = sram_base_ + cap;

        Qwen4PrefillSramLayout L;
        L.sram_base = sram_base_;
        L.sram_size = cap;
        L.sram_reserved_bytes = Qwen4Dims::SRAM_RESERVED_BOTTOM;
        L.usable_base = sram_base_ + L.sram_reserved_bytes;
        L.T = T_;
        L.gdn_chunk = gdn_chunk_;
        L.qsa_q_tile = std::min(qsa_q_tile_, T_);
        L.qsa_kv_tile = qsa_kv_tile_;
        L.moe_m_max = moe_m_max_;
        L.moe_pool_rows = std::min<uint32_t>(std::max<uint32_t>(T_ * Qwen4Dims::MOE_TOPK, 1024u), 6144u);
        L.moe_slab_slots = 256u;
        L.proj_tile = std::min<uint32_t>(T_, 512u);

        // ---- Phase A1: GDN Chunk-64/128 WY + Resident State S [32, 128, 128] F32 ----
        SramBumpAllocator g(L.usable_base, limit, "prefill_gdn_wy");
        const uint64_t C = L.gdn_chunk;
        const uint64_t hv_c_d = uint64_t(Qwen4Dims::GDN_HV) * C * Qwen4Dims::GDN_D;
        const uint64_t hv_c_c = uint64_t(Qwen4Dims::GDN_HV) * C * C;
        const uint64_t state_elems = uint64_t(Qwen4Dims::GDN_HV) * Qwen4Dims::GDN_D * Qwen4Dims::GDN_D;
        L.gdn_state_s    = g.alloc("gdn_state_s",    state_elems * 4ull);  // 2.00 MiB F32
        L.gdn_state_bf16 = g.alloc("gdn_state_bf16", state_elems * 2ull);  // 1.00 MiB BF16
        for (int b = 0; b < 2; ++b) {
            const std::string s = std::to_string(b);
            L.k_tile[b]     = g.alloc("k_tile"     + s, hv_c_d * 2ull);
            L.q_tile[b]     = g.alloc("q_tile"     + s, hv_c_d * 2ull);
            L.v_tile[b]     = g.alloc("v_tile"     + s, hv_c_d * 2ull);
            L.a_inv[b]      = g.alloc("a_inv"      + s, hv_c_c * 4ull);
            L.a_inv_bf16[b] = g.alloc("a_inv_bf16" + s, hv_c_c * 2ull);
            L.u_tile[b]     = g.alloc("u_tile"     + s, hv_c_d * 4ull);
            L.w_tile[b]     = g.alloc("w_tile"     + s, hv_c_d * 2ull);
            L.ws_tile[b]    = g.alloc("ws_tile"    + s, hv_c_d * 4ull);
            L.o_tile[b]     = g.alloc("o_tile"     + s, hv_c_d * 4ull);
            L.qk_tile[b]    = g.alloc("qk_tile"    + s, hv_c_c * 4ull);
            L.qk_bf16[b]    = g.alloc("qk_bf16"    + s, hv_c_c * 2ull);
            L.g_tile[b]     = g.alloc("g_tile"     + s, uint64_t(Qwen4Dims::GDN_HV) * C * 4ull);
            L.beta_tile[b]  = g.alloc("beta_tile"  + s, uint64_t(Qwen4Dims::GDN_HV) * C * 4ull);
        }
        L.kv_tile = g.alloc("kv_tile", state_elems * 4ull);  // 2.00 MiB F32
        L.gdn_peak = g.aligned_cursor() - sram_base_;
        L.gdn_regions = g.regions();

        // ---- Phase A2: QSA Prefill FlashGQA Tiles (aliases GDN!) ----
        SramBumpAllocator q(L.usable_base, limit, "prefill_qsa_attn");
        const uint64_t q_rows = uint64_t(Qwen4Dims::QSA_HKV) * L.qsa_q_tile * Qwen4Dims::QSA_GRP;  // 16 * q_tile
        const uint64_t kv_elems = uint64_t(Qwen4Dims::QSA_HKV) * L.qsa_kv_tile * Qwen4Dims::QSA_D;
        L.qsa_q_buf = q.alloc("qsa_q_tile", q_rows * Qwen4Dims::QSA_D * 2ull);
        for (int b = 0; b < 2; ++b) {
            const std::string s = std::to_string(b);
            L.qsa_k_buf[b]       = q.alloc("qsa_k_tile"      + s, kv_elems * 2ull);
            L.qsa_v_buf[b]       = q.alloc("qsa_v_tile"      + s, kv_elems * 2ull);
            L.qsa_scores_tile[b] = q.alloc("qsa_scores_tile" + s, q_rows * L.qsa_kv_tile * 4ull);
            L.qsa_probs_tile[b]  = q.alloc("qsa_probs_tile"  + s, q_rows * L.qsa_kv_tile * 2ull);
            L.qsa_pv_tile[b]     = q.alloc("qsa_pv_tile"     + s, q_rows * Qwen4Dims::QSA_D * 4ull);
            L.qsa_alpha[b]       = q.alloc("qsa_alpha"       + s, q_rows * 4ull);
        }
        L.qsa_o_acc      = q.alloc("qsa_o_acc",      q_rows * Qwen4Dims::QSA_D * 4ull);
        L.qsa_o_out      = q.alloc("qsa_o_out",      q_rows * Qwen4Dims::QSA_D * 2ull);
        L.qsa_m          = q.alloc("qsa_m",          q_rows * 4ull);
        L.qsa_l          = q.alloc("qsa_l",          q_rows * 4ull);
        L.qsa_idx_q      = q.alloc("qsa_idx_q",      uint64_t(L.qsa_q_tile) * Qwen4Dims::QSA_IDX_HQ * Qwen4Dims::QSA_IDX_D * 2ull);
        L.qsa_idx_k      = q.alloc("qsa_idx_k",      2048ull * Qwen4Dims::QSA_IDX_D * 2ull);
        L.qsa_idx_scores = q.alloc("qsa_idx_scores", uint64_t(L.qsa_q_tile) * Qwen4Dims::QSA_IDX_HQ * 2048ull * 4ull);
        L.qsa_topk       = q.alloc("qsa_topk",       uint64_t(L.qsa_q_tile) * Qwen4Dims::QSA_MAX_SEL * 4ull);
        L.qsa_peak = q.aligned_cursor() - sram_base_;
        L.qsa_regions = q.regions();

        // ---- Phase B: 1-Plan HBM-FP8 MoE 2-Bank Ping-Pong + Shared Expert (aliases Phase A!) ----
        SramBumpAllocator m(L.usable_base, limit, "prefill_fp8_moe");
        L.x_pool        = m.alloc("x_pool",        uint64_t(L.moe_pool_rows) * Qwen4Dims::H * 1ull);
        L.xs_pool       = m.alloc("xs_pool",       uint64_t(L.moe_pool_rows) * 256ull);
        L.hs_pool       = m.alloc("hs_pool",       uint64_t(L.moe_pool_rows) * 256ull);
        L.gu_raw[0]     = m.alloc("gu_raw0",       uint64_t(L.moe_m_max) * Qwen4Dims::MOE_2I * 2ull);
        L.gu_raw[1]     = m.alloc("gu_raw1",       uint64_t(L.moe_m_max) * Qwen4Dims::MOE_2I * 2ull);
        L.hq_tile[0]    = m.alloc("hq_tile0",      uint64_t(L.moe_m_max) * Qwen4Dims::MOE_I * 1ull);
        L.hq_tile[1]    = m.alloc("hq_tile1",      uint64_t(L.moe_m_max) * Qwen4Dims::MOE_I * 1ull);
        L.out_raw[0]    = m.alloc("out_raw0",      uint64_t(L.moe_m_max) * Qwen4Dims::H * 2ull);
        L.out_raw[1]    = m.alloc("out_raw1",      uint64_t(L.moe_m_max) * Qwen4Dims::H * 2ull);
        L.sram_meta     = m.alloc("sram_meta",     uint64_t(L.moe_slab_slots) * 1024ull);
        L.sram_wt       = m.alloc("sram_wt",       uint64_t(L.moe_slab_slots) * 1024ull);
        L.moe_acc_f32   = m.alloc("moe_acc_f32",   uint64_t(T_) * Qwen4Dims::H * 4ull);
        L.router_logits = m.alloc("router_logits", uint64_t(T_) * Qwen4Dims::MOE_E * 4ull);
        L.topk_ids      = m.alloc("topk_ids",      uint64_t(T_) * Qwen4Dims::MOE_TOPK * 4ull);
        L.topk_wts      = m.alloc("topk_wts",      uint64_t(T_) * Qwen4Dims::MOE_TOPK * 4ull);
        L.sh_gu         = m.alloc("sh_gu",         uint64_t(L.proj_tile) * Qwen4Dims::MOE_SH_2I * 2ull);
        L.sh_act        = m.alloc("sh_act",        uint64_t(L.proj_tile) * Qwen4Dims::MOE_SH_I * 2ull);
        L.sh_act_f8     = m.alloc("sh_act_f8",     uint64_t(L.proj_tile) * Qwen4Dims::MOE_SH_I * 1ull);
        L.sh_act_s      = m.alloc("sh_act_s",      uint64_t(L.proj_tile) * 4ull);
        L.sh_out        = m.alloc("sh_out",        uint64_t(L.proj_tile) * Qwen4Dims::H * 2ull);
        L.moe_peak = m.aligned_cursor() - sram_base_;
        L.moe_regions = m.regions();

        // ---- Phase D: Dense / HC / PLE Projection Tile Arena (aliases Phases A & B!) ----
        SramBumpAllocator d(L.usable_base, limit, "prefill_dense_tile");
        L.pf_x_res      = d.alloc("pf_x_res",      uint64_t(L.proj_tile) * Qwen4Dims::HC_DIM * 2ull);
        L.pf_x_norm     = d.alloc("pf_x_norm",     uint64_t(L.proj_tile) * Qwen4Dims::HC_DIM * 2ull);
        L.pf_x_norm_f8  = d.alloc("pf_x_norm_f8",  uint64_t(L.proj_tile) * Qwen4Dims::HC_DIM * 1ull);
        L.pf_x_norm_s   = d.alloc("pf_x_norm_s",   uint64_t(L.proj_tile) * 4ull);
        L.pf_u_in       = d.alloc("pf_u_in",       uint64_t(L.proj_tile) * Qwen4Dims::H * 2ull);
        L.pf_u_in_f8    = d.alloc("pf_u_in_f8",    uint64_t(L.proj_tile) * Qwen4Dims::H * 1ull);
        L.pf_u_in_s     = d.alloc("pf_u_in_s",     uint64_t(L.proj_tile) * 4ull);
        L.pf_qkvz       = d.alloc("pf_qkvz",       uint64_t(L.proj_tile) * Qwen4Dims::GDN_QKVZ_DIM * 2ull);
        L.pf_ab         = d.alloc("pf_ab",         uint64_t(L.proj_tile) * Qwen4Dims::GDN_AB_DIM * 2ull);
        L.pf_hc_lowrank = d.alloc("pf_hc_lowrank", uint64_t(L.proj_tile) * Qwen4Dims::HC_LOWRANK * 2ull);
        L.pf_block_out  = d.alloc("pf_block_out",  uint64_t(L.proj_tile) * Qwen4Dims::H * 2ull);
        L.dense_peak = d.aligned_cursor() - sram_base_;
        L.dense_regions = d.regions();

        L.total_peak = std::max({L.gdn_peak, L.qsa_peak, L.moe_peak, L.dense_peak});
        L.validate();
        return L;
    }

    void validate() const {
        const uint64_t usable_size = sram_size - sram_reserved_bytes;
        assert_no_overlap(gdn_regions,   usable_base, usable_size, "Qwen4PrefillSram::PhaseA1(GDN-WY)");
        assert_no_overlap(qsa_regions,   usable_base, usable_size, "Qwen4PrefillSram::PhaseA2(QSA-Attn)");
        assert_no_overlap(moe_regions,   usable_base, usable_size, "Qwen4PrefillSram::PhaseB(FP8-MoE)");
        assert_no_overlap(dense_regions, usable_base, usable_size, "Qwen4PrefillSram::PhaseD(DenseTile)");
        if (total_peak > sram_size || total_peak > Qwen4Dims::GAUDI2_SRAM_BYTES) {
            throw std::runtime_error("Qwen4PrefillSramLayout::validate: peak exceeds 48 MiB Gaudi2 SRAM");
        }
    }

    std::string report() const {
        auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "PrefillSRAM[T=" << std::setw(4) << T
            << ", C=" << std::setw(3) << gdn_chunk
            << ", Mmax=" << std::setw(3) << moe_m_max << "]: "
            << "GDN=" << std::setw(5) << mib(gdn_peak) << " MiB, "
            << "QSA=" << std::setw(5) << mib(qsa_peak) << " MiB, "
            << "MoE=" << std::setw(5) << mib(moe_peak) << " MiB, "
            << "Dense=" << std::setw(5) << mib(dense_peak) << " MiB | "
            << "PEAK=" << std::setw(5) << mib(total_peak) << " / " << mib(sram_size)
            << " MiB (headroom=" << std::setw(5) << mib(sram_size - total_peak) << " MiB)";
        return oss.str();
    }
};

}  // namespace qwen4_direct
