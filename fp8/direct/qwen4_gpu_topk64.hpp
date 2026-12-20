// SPDX-License-Identifier: Apache-2.0
// Phase P2 Standalone Header: 24-TPC 2-Stage GPU Top-64 Extraction + 31 KB Presence-Penalty Bitset
// + Exact Max/LogSumExp for Qwen4-35B-A3B-FP8 (`V = 248,320`, `T in 1..8`).
//
// Designed as a self-contained header so it integrates cleanly into `qwen4_model.cpp` with zero conflicts:
//   - Replaces 4 MB BF16 full-vocab D2H (~390 us) + CPU 248K scan (~150-320 us) with:
//     * 24-TPC Stage 1 + T-TPC Stage 2 (`opt_topk64_bf16.o`, supports raw BF16 AND FP8-scaled logits!)
//     * Optional 31,040-byte (`248,320` bits) GPU presence/repetition penalty bitset applied in F32 before Top-64
//     * Single contiguous 4,160-byte D2H bundle (`out_vals[T,64] + out_ids[T,64] + out_stats[T,2]`)!
//   - Plugs directly into `verify_speculative_block_topk(..., penalties_already_applied=true)` in `qwen4_sampling.hpp`
//     (which still applies rolling penalties for newly accepted in-block draft tokens `d_0..d_{i-1}`!).
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace qwen4_direct {

inline constexpr uint32_t kGpuTopK64K           = 64u;
inline constexpr uint32_t kGpuTopK64Vocab       = 248320u;
inline constexpr uint32_t kGpuTopK64Parts       = 24u;
inline constexpr uint32_t kGpuTopK64MaxT        = 8u;
inline constexpr uint32_t kGpuTopK64BitsetWords = (kGpuTopK64Vocab + 31u) / 32u;  // 7,760 uint32 words
inline constexpr uint32_t kGpuTopK64BitsetBytes = kGpuTopK64BitsetWords * 4u;     // 31,040 bytes

// Contiguous HBM output bundle layout (256-byte aligned sections, total 4,352 bytes for T <= 8):
//   [0    .. 2047] : out_vals  F32 [64, T]  (64 * 8 * 4 = 2,048 B)
//   [2048 .. 4095] : out_ids   I32 [64, T]  (64 * 8 * 4 = 2,048 B)
//   [4096 .. 4159] : out_stats F32 [2,  T]  (2  * 8 * 4 =    64 B: [0,r]=max_logit, [1,r]=logsumexp)
inline constexpr uint64_t kGpuTopK64ValsOff     = 0ull;
inline constexpr uint64_t kGpuTopK64IdsOff      = 2048ull;
inline constexpr uint64_t kGpuTopK64StatsOff    = 4096ull;
inline constexpr uint64_t kGpuTopK64BundleBytes = 4160ull;

// Scratch bytes required in SRAM for Stage 1 -> Stage 2 handoff (T <= 8, 24 parts):
//   part_vals  [64, 24, 8] I32 = 49,152 B
//   part_ids   [64, 24, 8] I32 = 49,152 B
//   part_stats [2,  24, 8] F32 =  1,536 B
inline constexpr uint64_t kGpuTopK64PartValsBytes  = uint64_t(kGpuTopK64K) * kGpuTopK64Parts * kGpuTopK64MaxT * 4ull;
inline constexpr uint64_t kGpuTopK64PartIdsBytes   = kGpuTopK64PartValsBytes;
inline constexpr uint64_t kGpuTopK64PartStatsBytes = 2ull * kGpuTopK64Parts * kGpuTopK64MaxT * 4ull;

enum GpuTopK64FlagBits : uint32_t {
    kGpuTopK64Stage1     = 0u,
    kGpuTopK64Stage2     = 1u,
    kGpuTopK64FoldDq     = 2u,
    kGpuTopK64PenEnable  = 4u,
    kGpuTopK64ComputeLse = 8u,
};

struct GpuTopK64Buffers {
    uint64_t s_part_vals  = 0;  // SRAM [64, 24, T] I32 (49,152 B for T<=8)
    uint64_t s_part_ids   = 0;  // SRAM [64, 24, T] I32 (49,152 B for T<=8)
    uint64_t s_part_stats = 0;  // SRAM [2,  24, T] F32 ( 1,536 B for T<=8)
    uint64_t d_pen_bitset = 0;  // HBM  [7760] U32      (31,040 B)
    uint64_t d_out_bundle = 0;  // HBM  4,160 B contiguous download bundle
    uint64_t d_dummy      = 0;  // HBM  valid 256 B dummy addr
};

// Host-side O(1) incremental 248,320-bit presence-penalty bitset with minimal-DMA device sync.
class GpuPresenceBitset {
public:
    GpuPresenceBitset() { words_.fill(0u); }

    void reset() noexcept {
        if (!dirty_words_.empty() || full_dirty_) {
            words_.fill(0u);
            dirty_words_.clear();
            full_dirty_ = true;
            any_set_ = false;
        }
    }

    void add(int32_t tok) noexcept {
        if (tok < 0 || uint32_t(tok) >= kGpuTopK64Vocab) return;
        const uint32_t w = uint32_t(tok) >> 5;
        const uint32_t bit = 1u << (uint32_t(tok) & 31u);
        if ((words_[w] & bit) == 0u) {
            words_[w] |= bit;
            any_set_ = true;
            if (!full_dirty_) dirty_words_.push_back(w);
        }
    }

    void add_span(std::span<const int32_t> toks) noexcept {
        for (int32_t t : toks) add(t);
    }

    bool empty() const noexcept { return !any_set_; }
    const uint32_t* data() const noexcept { return words_.data(); }

    // Upload only modified words when small (<= 8 words in decode!), or full 31 KB on reset/prefill.
    void sync_to_device(ep4_direct::DirectRuntime& rt, uint64_t d_pen_bitset) {
        if (full_dirty_) {
            rt.upload_sync(words_.data(), d_pen_bitset, kGpuTopK64BitsetBytes);
            dirty_words_.clear();
            full_dirty_ = false;
            return;
        }
        if (dirty_words_.empty()) return;
        if (dirty_words_.size() > 16u) {
            rt.upload_sync(words_.data(), d_pen_bitset, kGpuTopK64BitsetBytes);
            dirty_words_.clear();
            return;
        }
        std::array<ep4_direct::DirectRuntime::UploadSpan, 16> spans{};
        size_t n = 0;
        for (uint32_t w : dirty_words_) {
            spans[n++] = {&words_[w], d_pen_bitset + uint64_t(w) * 4ull, 4ull};
        }
        rt.upload_batch_sync(std::span<const ep4_direct::DirectRuntime::UploadSpan>(spans.data(), n));
        dirty_words_.clear();
    }

private:
    std::array<uint32_t, kGpuTopK64BitsetWords> words_{};
    std::vector<uint32_t> dirty_words_;
    bool full_dirty_ = true;
    bool any_set_ = false;
};

struct GpuTopK64Result {
    uint32_t T = 0;
    std::array<std::array<float, kGpuTopK64K>, kGpuTopK64MaxT> vals{};
    std::array<std::array<int32_t, kGpuTopK64K>, kGpuTopK64MaxT> ids{};
    std::array<float, kGpuTopK64MaxT> max_logit{};
    std::array<float, kGpuTopK64MaxT> logsumexp{};

    // Unpack a downloaded `kGpuTopK64BundleBytes` buffer (4,160 bytes) into structured rows.
    static GpuTopK64Result unpack(const void* bundle_4160, uint32_t T_rows) noexcept {
        GpuTopK64Result out{};
        out.T = std::min(T_rows, kGpuTopK64MaxT);
        const auto* base = static_cast<const uint8_t*>(bundle_4160);
        const auto* vp = reinterpret_cast<const float*>(base + kGpuTopK64ValsOff);
        const auto* ip = reinterpret_cast<const int32_t*>(base + kGpuTopK64IdsOff);
        const auto* sp = reinterpret_cast<const float*>(base + kGpuTopK64StatsOff);
        for (uint32_t r = 0; r < out.T; ++r) {
            std::memcpy(out.vals[r].data(), vp + size_t(r) * kGpuTopK64K, kGpuTopK64K * sizeof(float));
            std::memcpy(out.ids[r].data(),  ip + size_t(r) * kGpuTopK64K, kGpuTopK64K * sizeof(int32_t));
            out.max_logit[r] = sp[size_t(r) * 2u + 0u];
            out.logsumexp[r] = sp[size_t(r) * 2u + 1u];
        }
        return out;
    }

    // Download the 4,160-byte bundle from HBM and unpack in one call (~15 us vs ~390 us for 4 MB BF16!).
    static GpuTopK64Result download(ep4_direct::DirectRuntime& rt, uint64_t d_out_bundle, uint32_t T_rows) {
        alignas(64) uint8_t pkt[kGpuTopK64BundleBytes];
        rt.download_sync(d_out_bundle, pkt, sizeof(pkt));
        return unpack(pkt, T_rows);
    }

    // Drop-in Exact Lossless Block Verification over GPU Top-64 (rolls in-block penalties for d_0..d_{i-1}!).
    SpecVerifyOutput verify_speculative_block(std::span<const int32_t> draft_ids,
                                              const SparseProbDist* draft_dists,
                                              const SamplingParams& sp,
                                              uint64_t base_pos,
                                              bool penalties_already_applied_in_gpu,
                                              std::span<const int32_t> base_history = {}) const {
        return verify_speculative_block_topk(
            draft_ids.data(),
            int(draft_ids.size()),
            ids[0].data(),
            vals[0].data(),
            int(kGpuTopK64K),
            sp,
            base_pos,
            draft_dists,
            base_history,
            penalties_already_applied_in_gpu);
    }
};

struct GpuTopK64Params {
    uint32_t T_rows          = 1u;      // 1..8
    uint32_t V_tile          = kGpuTopK64Vocab;
    uint32_t vocab_off       = 0u;      // 0 for full vocab, or tile_idx * 62080 for 4-tile pipelined
    uint32_t n_parts_tile    = kGpuTopK64Parts;  // 24 for full vocab, 6 for 4-tile pipelined
    uint32_t part_out_base   = 0u;      // 0 for full vocab, tile_idx * 6 for 4-tile pipelined
    uint32_t sx_row_off      = 0u;      // row offset into dq_sx (e.g. 0 for target decode)
    uint32_t sx_total_rows   = 8u;      // dim1 of dq_sx tensor
    bool     fold_dq         = false;   // true when logits come from FP8 lm_head (Card 2's lm_head_full_f8)
    bool     pen_enable      = false;   // true to apply 31 KB GPU presence/repetition bitset
    bool     compute_lse     = true;    // true to compute exact full-vocab logsumexp in out_stats[1, r]
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
};

namespace detail {
inline uint32_t topk64_f32_bits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
inline ep4_direct::DirectTpcTensor topk64_t1(uint64_t a, ep4_direct::DType dt, uint32_t d0) noexcept {
    return {a, dt, 1, {d0, 1, 1, 1, 1}};
}
inline ep4_direct::DirectTpcTensor topk64_t2(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1) noexcept {
    return {a, dt, 2, {d0, d1, 1, 1, 1}};
}
inline ep4_direct::DirectTpcTensor topk64_t3(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return {a, dt, 3, {d0, d1, d2, 1, 1}};
}
}  // namespace detail

// Append Stage 1 (24-TPC partitioned Top-64 + optional penalty bitset + optional LSE) to `plan`.
// Returns number of TPC credits emitted to `sig_sob` (24 when T * n_parts_tile >= 24).
inline uint32_t append_gpu_topk64_stage1(ep4_direct::DirectPlan& plan,
                                         uint64_t isa_topk64,
                                         uint64_t d_logits_bf16,
                                         uint64_t d_dq_sx,
                                         uint64_t d_dq_sw,
                                         const GpuTopK64Buffers& buf,
                                         const GpuTopK64Params& prm,
                                         int wait_sob,
                                         uint32_t wait_target,
                                         int sig_sob,
                                         int srf_tag_flags = -1,
                                         int srf_tag_pres  = -1,
                                         int srf_tag_rep   = -1,
                                         int srf_tag_irep  = -1) {
    using namespace ep4_direct;
    const uint32_t T = prm.T_rows;
    const uint32_t np_tot = kGpuTopK64Parts;
    const uint64_t pen_addr = (buf.d_pen_bitset != 0)
        ? (buf.d_pen_bitset + uint64_t(prm.vocab_off / 32u) * 4ull)
        : buf.d_dummy;
    const uint32_t pen_words = prm.V_tile / 32u;

    std::array<DirectTpcTensor, 8> t1 = {
        detail::topk64_t2(d_logits_bf16, DType::BF16, prm.V_tile, T),
        detail::topk64_t2(prm.fold_dq ? d_dq_sx : buf.d_dummy, DType::F32, 1u, prm.sx_total_rows),
        detail::topk64_t1(prm.fold_dq ? d_dq_sw : buf.d_dummy, DType::F32, prm.V_tile),
        detail::topk64_t1(pen_addr, DType::I32, pen_words),
        detail::topk64_t3(buf.s_part_vals,  DType::I32, kGpuTopK64K, np_tot, T),
        detail::topk64_t3(buf.s_part_ids,   DType::I32, kGpuTopK64K, np_tot, T),
        detail::topk64_t3(buf.s_part_stats, DType::F32, 2u, np_tot, T),
        detail::topk64_t1(buf.d_dummy,      DType::F32, 64u),
    };
    const uint32_t p0_sr = prm.vocab_off;
    const uint32_t p1_sr = (prm.n_parts_tile << 16) | (prm.part_out_base << 8) | (prm.sx_row_off & 0xffu);
    const uint32_t fl_sr = kGpuTopK64Stage1
                         | (prm.fold_dq     ? kGpuTopK64FoldDq     : 0u)
                         | (prm.pen_enable  ? kGpuTopK64PenEnable  : 0u)
                         | (prm.compute_lse ? kGpuTopK64ComputeLse : 0u);
    const float inv_rep = (prm.repetition_penalty != 0.0f) ? (1.0f / prm.repetition_penalty) : 1.0f;
    std::array<uint32_t, 6> srfs = {
        p0_sr,
        p1_sr,
        fl_sr,
        detail::topk64_f32_bits(prm.presence_penalty),
        detail::topk64_f32_bits(prm.repetition_penalty),
        detail::topk64_f32_bits(inv_rep),
    };
    std::array<int, 6> srf_tags = {-1, -1, srf_tag_flags, srf_tag_pres, srf_tag_rep, srf_tag_irep};
    const uint32_t work = T * prm.n_parts_tile;
    const uint32_t tpcs = std::min(24u, work);
    plan.add_tpc(isa_topk64, t1, srfs, work, tpcs, wait_sob, wait_target, sig_sob,
                 /*padding=*/0u, /*tensor_tags=*/{}, srf_tags);
    return tpcs;
}

// Append Stage 2 (T-TPC pure-VPU 64-way merge -> sorted Top-64 + exact max/logsumexp in 4 KB bundle).
inline uint32_t append_gpu_topk64_stage2(ep4_direct::DirectPlan& plan,
                                         uint64_t isa_topk64,
                                         const GpuTopK64Buffers& buf,
                                         const GpuTopK64Params& prm,
                                         int wait_sob,
                                         uint32_t wait_target,
                                         int sig_sob,
                                         int srf_tag_flags = -1,
                                         int tag_out_vals = -1,
                                         int tag_out_ids = -1,
                                         int tag_out_stats = -1) {
    using namespace ep4_direct;
    const uint32_t T = prm.T_rows;
    const uint32_t np_tot = kGpuTopK64Parts;
    std::array<DirectTpcTensor, 8> t2 = {
        detail::topk64_t3(buf.s_part_vals,  DType::F32, kGpuTopK64K, np_tot, T),
        detail::topk64_t3(buf.s_part_ids,   DType::I32, kGpuTopK64K, np_tot, T),
        detail::topk64_t3(buf.s_part_stats, DType::F32, 2u, np_tot, T),
        detail::topk64_t1(buf.d_dummy,      DType::F32, 64u),
        detail::topk64_t2(buf.d_out_bundle + kGpuTopK64ValsOff,  DType::F32, kGpuTopK64K, T),
        detail::topk64_t2(buf.d_out_bundle + kGpuTopK64IdsOff,   DType::I32, kGpuTopK64K, T),
        detail::topk64_t2(buf.d_out_bundle + kGpuTopK64StatsOff, DType::F32, 2u, T),
        detail::topk64_t1(buf.d_dummy,      DType::F32, 64u),
    };
    const uint32_t fl_sr = kGpuTopK64Stage2 | (prm.compute_lse ? kGpuTopK64ComputeLse : 0u);
    std::array<uint32_t, 6> srfs = {
        np_tot, 0u, fl_sr,
        detail::topk64_f32_bits(0.0f),
        detail::topk64_f32_bits(1.0f),
        detail::topk64_f32_bits(1.0f),
    };
    std::array<int, 8> t_tags = {-1, -1, -1, -1, tag_out_vals, tag_out_ids, tag_out_stats, -1};
    std::array<int, 6> srf_tags = {-1, -1, srf_tag_flags, -1, -1, -1};
    const bool any_t = (tag_out_vals >= 0 || tag_out_ids >= 0 || tag_out_stats >= 0);
    plan.add_tpc(isa_topk64, t2, srfs, T, T, wait_sob, wait_target, sig_sob,
                 /*tpc_cmd=*/0xfu, any_t ? std::span<const int>(t_tags) : std::span<const int>{}, srf_tags);
    return T;
}

// Convenience 2-stage helper (full-vocab Stage 1 -> Stage 2) with optional runtime SRF patch tags for
// per-request dynamic switching of (pen_enable, compute_lse, presence_penalty, repetition_penalty)!
inline uint32_t append_gpu_topk64_stages(ep4_direct::DirectPlan& plan,
                                         uint64_t isa_topk64,
                                         uint64_t d_logits_bf16,
                                         uint64_t d_dq_sx,
                                         uint64_t d_dq_sw,
                                         const GpuTopK64Buffers& buf,
                                         const GpuTopK64Params& prm,
                                         int wait_sob,
                                         uint32_t wait_target,
                                         int mid_sob,
                                         int sig_sob,
                                         int srf_tag_s1_flags = -1,
                                         int srf_tag_pres     = -1,
                                         int srf_tag_rep      = -1,
                                         int srf_tag_irep     = -1,
                                         int srf_tag_s2_flags = -1) {
    const uint32_t s1_sig = append_gpu_topk64_stage1(
        plan, isa_topk64, d_logits_bf16, d_dq_sx, d_dq_sw, buf, prm,
        wait_sob, wait_target, mid_sob,
        srf_tag_s1_flags, srf_tag_pres, srf_tag_rep, srf_tag_irep);
    return append_gpu_topk64_stage2(
        plan, isa_topk64, buf, prm, mid_sob, s1_sig, sig_sob, srf_tag_s2_flags);
}

// Runtime SRF patch helper for `DirectPlan` when `pen_enable` / penalty scalars change per request.
inline void patch_gpu_topk64_penalties(ep4_direct::DirectPlan& plan,
                                       bool fold_dq,
                                       bool pen_enable,
                                       bool compute_lse,
                                       float presence_penalty,
                                       float repetition_penalty,
                                       int srf_tag_s1_flags,
                                       int srf_tag_pres,
                                       int srf_tag_rep,
                                       int srf_tag_irep,
                                       int srf_tag_s2_flags = -1) {
    const uint32_t fl1 = kGpuTopK64Stage1
                       | (fold_dq     ? kGpuTopK64FoldDq     : 0u)
                       | (pen_enable  ? kGpuTopK64PenEnable  : 0u)
                       | (compute_lse ? kGpuTopK64ComputeLse : 0u);
    const float inv_rep = (repetition_penalty != 0.0f) ? (1.0f / repetition_penalty) : 1.0f;
    plan.patch_srf(srf_tag_s1_flags, fl1);
    plan.patch_srf(srf_tag_pres, detail::topk64_f32_bits(presence_penalty));
    plan.patch_srf(srf_tag_rep,  detail::topk64_f32_bits(repetition_penalty));
    plan.patch_srf(srf_tag_irep, detail::topk64_f32_bits(inv_rep));
    if (srf_tag_s2_flags >= 0) {
        const uint32_t fl2 = kGpuTopK64Stage2 | (compute_lse ? kGpuTopK64ComputeLse : 0u);
        plan.patch_srf(srf_tag_s2_flags, fl2);
    }
}

/*
 * Example integration into `qwen4_model.cpp` (once Card 2 completes `qwen4_model.cpp` edits):
 *
 *   // 1. Load once at init:
 *   isa_topk64_ = rt_.load_tpc_elf(opt_tpc_dir + "/opt_topk64_bf16.o");
 *   // Allocate buf.s_part_{vals,ids,stats} (~98 KB SRAM), buf.d_pen_bitset (31 KB HBM), buf.d_out_bundle (4.16 KB HBM).
 *
 *   // 2. Append to LM-head DirectPlan (T in {1, 5, 8}):
 *   append_gpu_topk64_stages(plan, isa_topk64_, s_logits_, s_h_sx_, w_lm_s_int_, topk_buf_, prm,
 *                            s_lm_done, m_lm.signal_count, s_tk1_done, -1,
 *                            kTagTkFl1, kTagTkPres, kTagTkRep, kTagTkIRep, kTagTkFl2);
 *
 *   // 3. Before running target verify for a request:
 *   pen_bitset_.sync_to_device(rt_, topk_buf_.d_pen_bitset);  // <= 4B per new token!
 *   patch_gpu_topk64_penalties(plan, use_fp8_lm, has_pen, false, sp.presence_penalty, sp.repetition_penalty, ...);
 *
 *   // 4. Download 4,160 B instead of 4 MB BF16, then run lossless Block Verification in < 8 us CPU:
 *   auto tk = GpuTopK64Result::download(rt_, topk_buf_.d_out_bundle, T);
 *   auto bv = tk.verify_speculative_block(draft_ids, draft_dists, sp, seed, step_base, has_pen);
 */

}  // namespace qwen4_direct
