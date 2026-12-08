// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels for MME Union-Sparse QSA Prefill (D = 256, 16Q/2KV, Ck = 256):
//   - Mode 0 (`qwen4_qsa_pf_gather.o`, Q4_QSAPF_MODE_MASK=0x01):
//       24-TPC vectorized gather of U_pad = 64 * n_tiles unique 4-token KV blocks from HBM [256, cap, 2]
//       directly into contiguous tile-major SRAM buffers s_k_gath / s_v_gath [256, 256, 2, n_tiles],
//       simultaneously expanding s_tok_pos [256, n_tiles] I32 and load-balanced copying q_pos [Rq],
//       q_blk_mask [64, Rq] U32, and optional Q slice (flat [256,16,R_tot] or grouped [256,8,R_tot,2])
//       into SRAM s_q_slice [256, 8, Rq, 2]. Supports Rq in {32, 64, 128, 256} and NaN-safe tail guard.
//   - Mode 1 (`qwen4_qsa_pf_mask_softmax.o`, Q4_QSAPF_MODE_MASK=0x02):
//       24-TPC 4-row-interleaved exact union-sparse + causal online softmax on MME QK tile
//       s_in [256, 8*Rq, 2] F32 -> p_out [256, 8*Rq, 2] BF16 + m_state/l_state/alpha_out [1, 8*Rq, 2] F32.
//       Features:
//         - Exact 64-bit block bitmask (m_lo, m_hi) AND exact causal s_tok_pos <= q_pos
//         - Fast full-tile skip when (m_lo | m_hi) == 0 AND 128-col half-tile skip when m_lo == 0 or m_hi == 0
//         - Zero-stall DM_F32_QUAD_TO_BF16_LINEAR + LUT-free degree-4 minimax exp2 (small_vlm = 0, .text < 32 KiB)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_QSAPF_MODE_MASK
#define Q4_QSAPF_MODE_MASK 0x03
#endif

#if (Q4_QSAPF_MODE_MASK & 0x02)
// 5 KiB VLM for Mode 1 (4-row x 256-col online softmax + hoisted tile tok_pos + mn/lp state)
__local__ float64 qsapf_s[4][4];
__local__ int64   qsapf_tp[4];
__local__ float64 qsapf_mn[4];
__local__ float64 qsapf_lp[4];
#elif (Q4_QSAPF_MODE_MASK & 0x08)
// 42 KiB VLM for Mode 3 (supports Ck in {256, 512, 1024, 2048} -> up to 8 x 256-key sub-tiles, <= 80 KiB Large-VLM!)
__local__ float64 qsapf_s[4][32];
__local__ int64   qsapf_tp[32];
__local__ float64 qsapf_mn[4];
__local__ float64 qsapf_lp[4];
#endif

#if (Q4_QSAPF_MODE_MASK & 0x0A)

// 2-way interleaved LUT-free degree-4 biased exp2(X) for X <= 0 using mul+add_imm (ZERO mov.f32 clones!)
#define QSAPF_EXP2_2(X0, X1, O0, O1) do {                                                               \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                  \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                   \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    (O0) = p0_ * as_float64(n0_ << 23);                                                                 \
    (O1) = p1_ * as_float64(n1_ << 23);                                                                 \
} while (0)

// 2-way interleaved linear pack of 2 FP32 pairs -> 2 linear bfloat128 (zero VPU stalls AND zero VRF spills!)
#define QSAPF_PAIR2_TO_BF16_LINEAR(a0, a1, b0, b1, oa, ob) do {                                         \
    const bfloat128 sa0_ = v_convert_f32_to_bf16_b((a0), 0, SW_RHNE, *((const bfloat128*)&(a0)));       \
    const bfloat128 sa1_ = v_convert_f32_to_bf16_b((a1), 0, SW_RHNE, *((const bfloat128*)&(a1)));       \
    const bfloat128 sb0_ = v_convert_f32_to_bf16_b((b0), 0, SW_RHNE, *((const bfloat128*)&(b0)));       \
    const bfloat128 sb1_ = v_convert_f32_to_bf16_b((b1), 0, SW_RHNE, *((const bfloat128*)&(b1)));       \
    bfloat128 pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_0 | SW_STRIDE_2, sa0_);                               \
    bfloat128 pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_0 | SW_STRIDE_2, sa1_);                               \
    bfloat128 pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_0 | SW_STRIDE_2, sb0_);                               \
    bfloat128 pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_0 | SW_STRIDE_2, sb1_);                               \
    pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_1 | SW_STRIDE_2, pa0_);                                         \
    pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_1 | SW_STRIDE_2, pa1_);                                         \
    pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_1 | SW_STRIDE_2, pb0_);                                         \
    pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_1 | SW_STRIDE_2, pb1_);                                         \
    bfloat128 qa0_ = v_bf16_mov_dual_group_pack_b(pa0_, SW_PACK21, pa0_);                               \
    const bfloat128 qa1_ = v_bf16_mov_dual_group_pack_b(pa1_, SW_PACK21, pa1_);                         \
    bfloat128 qb0_ = v_bf16_mov_dual_group_pack_b(pb0_, SW_PACK21, pb0_);                               \
    const bfloat128 qb1_ = v_bf16_mov_dual_group_pack_b(pb1_, SW_PACK21, pb1_);                         \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qa0_);                          \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qb0_);                          \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qa0_);                          \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qb0_);                          \
    (oa) = qa0_; (ob) = qb0_;                                                                           \
} while (0)

// 4-way interleaved LUT-free degree-4 biased exp2(X) for X <= 0 using mul+add_imm (ZERO mov.f32 clones!)
#define QSAPF_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                               \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const float64 t2_ = v_f32_max_b((X2) + 127.0f, 0.0f);                                               \
    const float64 t3_ = v_f32_max_b((X3) + 127.0f, 0.0f);                                               \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                  \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                   \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                   \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    (O0) = p0_ * as_float64(n0_ << 23); (O1) = p1_ * as_float64(n1_ << 23);                             \
    (O2) = p2_ * as_float64(n2_ << 23); (O3) = p3_ * as_float64(n3_ << 23);                             \
} while (0)

#define QSAPF_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_));   \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_));                      \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh4, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh4, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh4, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh4, 0, a3_));                                          \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh2, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh2, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh2, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh2, 0, a3_));                                          \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh1, 0, a0_));                                         \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh1, 0, a1_));                                         \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh1, 0, a2_));                                         \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh1, 0, a3_));                                         \
} while (0)

#define QSAPF_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                     \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                     \
} while (0)
#endif

// =============================================================================
// Mode 0: qwen4_qsa_pf_gather.o
//   Tensors (12):
//     in0  k_cache       [256, cap, 2] BF16 (HBM)
//     in1  v_cache       [256, cap, 2] BF16 (HBM)
//     in2  u_blk_ids     [U_pad] I32        (PCIe host or HBM; -1 = padding)
//     in3  q_pos_in      [Rq] I32           (PCIe host or HBM)
//     in4  q_blk_mask_in [64, Rq] U32       (PCIe host or HBM; 64 U32s = 32 tiles x 2 words)
//     in5  q_in          [256, 16, R_tot] (q_mode==1) or [256, 8, R_tot, 2] (q_mode==2) BF16
//     out0 s_k_gath      [256, 256, 2, n_tiles] BF16 (SRAM)
//     out1 s_v_gath      [256, 256, 2, n_tiles] BF16 (SRAM)
//     out2 s_tok_pos     [256, n_tiles] I32 (SRAM)
//     out3 s_q_slice     [256, 8, Rq, 2] BF16 (SRAM)
//     out4 s_q_pos       [Rq] I32 (SRAM)
//     out5 s_q_blk_mask  [64, Rq] U32 (SRAM)
//   SRFs (4):
//     S0 int Rq           (32, 64, 128, or 256)
//     S1 int q_off        (starting query index inside q_in; 0 when flat slice ptr is patched)
//     S2 int cfg_word     (bits 0..7 = q_mode, bits 8..15 = n_tiles in [1..16])
//     S3 int max_q_pos    (max valid query token pos; tokens > max_q_pos are zeroed in s_k/s_v)
//   Grid: dim 1 = u in [0 .. 64 * n_tiles)
// =============================================================================
#if (Q4_QSAPF_MODE_MASK & 0x01)
void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    int Rq, int q_off, int cfg_word, int max_q_pos)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const bfloat128 z_bf = (bfloat128)0;
    const int q_mode  = cfg_word & 0xff;
    const int n_tiles = (cfg_word >> 8) & 0xff;
    int tile_shift = (cfg_word >> 16) & 0xf;
    if (tile_shift == 0) tile_shift = 6;
    const int tile_blk_mask = (1 << tile_shift) - 1;

    // 1. Exact load-balanced per-query copy across all 24 TPCs for ANY Rq in {16..512} and Ck in {256..2048}!
    if (q_mode != 3) {
        const int u_pad = n_tiles << tile_shift;
        const int q_lo = (start[1] * Rq + u_pad - 1) / u_pad;
        const int q_hi_raw = (end[1] * Rq + u_pad - 1) / u_pad;
        const int q_hi = (q_hi_raw > Rq) ? Rq : q_hi_raw;

#pragma nounroll
        for (int q = q_lo; q < q_hi; ++q) {
            const uint64 mv = v_u32_ld_tnsr_b((int5){0, q, 0, 0, 0}, in4);
            v_u32_st_tnsr((int5){0, q, 0, 0, 0}, out5, mv);

            if (q_mode != 4) {
                const int qp = s_i32_ld_g((__global__ int*)gen_addr((int5){q, 0, 0, 0, 0}, in3));
                s_i32_st_g((__global__ int*)gen_addr((int5){q, 0, 0, 0, 0}, out4), qp);
            }

            if (q_mode == 1) {
                const int qr = q_off + q;
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
                    const int hbase = kvg << 3;
#pragma nounroll
                    for (int h = 0; h < 8; ++h) {
                        const int hg = hbase + h;
                        const bfloat128 qlo = v_bf16_ld_tnsr_b((int5){0,   hg, qr, 0, 0}, in5);
                        const bfloat128 qhi = v_bf16_ld_tnsr_b((int5){128, hg, qr, 0, 0}, in5);
                        v_bf16_st_tnsr((int5){0,   h, q, kvg, 0}, out3, qlo);
                        v_bf16_st_tnsr((int5){128, h, q, kvg, 0}, out3, qhi);
                    }
                }
            } else if (q_mode == 2) {
                const int qr = q_off + q;
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
#pragma nounroll
                    for (int h = 0; h < 8; ++h) {
                        const bfloat128 qlo = v_bf16_ld_tnsr_b((int5){0,   h, qr, kvg, 0}, in5);
                        const bfloat128 qhi = v_bf16_ld_tnsr_b((int5){128, h, qr, kvg, 0}, in5);
                        v_bf16_st_tnsr((int5){0,   h, q, kvg, 0}, out3, qlo);
                        v_bf16_st_tnsr((int5){128, h, q, kvg, 0}, out3, qhi);
                    }
                }
            }
        }
    }

    // 2. Vectorized 4-token KV block gather + exact token position expansion into SRAM!
#pragma nounroll
    for (int u = start[1]; u < end[1]; ++u) {
        const int tile = u >> tile_shift;
        const int tok0 = (u & tile_blk_mask) << 2;
        const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, in2));

        if (b >= 0) {
            const int pos0 = b << 2;
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 0, tile, 0, 0, 0}, out2), pos0 + 0);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 1, tile, 0, 0, 0}, out2), pos0 + 1);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 2, tile, 0, 0, 0}, out2), pos0 + 2);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 3, tile, 0, 0, 0}, out2), pos0 + 3);

            if (pos0 + 3 <= max_q_pos) {
                for (int kvg = 0; kvg < 2; ++kvg) {
                    const bfloat128 k0l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 0, kvg, 0, 0}, in0);
                    const bfloat128 k0h = v_bf16_ld_tnsr_b((int5){128, pos0 + 0, kvg, 0, 0}, in0);
                    const bfloat128 k1l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 1, kvg, 0, 0}, in0);
                    const bfloat128 k1h = v_bf16_ld_tnsr_b((int5){128, pos0 + 1, kvg, 0, 0}, in0);
                    const bfloat128 k2l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 2, kvg, 0, 0}, in0);
                    const bfloat128 k2h = v_bf16_ld_tnsr_b((int5){128, pos0 + 2, kvg, 0, 0}, in0);
                    const bfloat128 k3l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 3, kvg, 0, 0}, in0);
                    const bfloat128 k3h = v_bf16_ld_tnsr_b((int5){128, pos0 + 3, kvg, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){0,   tok0 + 0, kvg, tile, 0}, out0, k0l);
                    v_bf16_st_tnsr((int5){128, tok0 + 0, kvg, tile, 0}, out0, k0h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 1, kvg, tile, 0}, out0, k1l);
                    v_bf16_st_tnsr((int5){128, tok0 + 1, kvg, tile, 0}, out0, k1h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 2, kvg, tile, 0}, out0, k2l);
                    v_bf16_st_tnsr((int5){128, tok0 + 2, kvg, tile, 0}, out0, k2h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 3, kvg, tile, 0}, out0, k3l);
                    v_bf16_st_tnsr((int5){128, tok0 + 3, kvg, tile, 0}, out0, k3h);

                    const bfloat128 v0l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 0, kvg, 0, 0}, in1);
                    const bfloat128 v0h = v_bf16_ld_tnsr_b((int5){128, pos0 + 0, kvg, 0, 0}, in1);
                    const bfloat128 v1l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 1, kvg, 0, 0}, in1);
                    const bfloat128 v1h = v_bf16_ld_tnsr_b((int5){128, pos0 + 1, kvg, 0, 0}, in1);
                    const bfloat128 v2l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 2, kvg, 0, 0}, in1);
                    const bfloat128 v2h = v_bf16_ld_tnsr_b((int5){128, pos0 + 2, kvg, 0, 0}, in1);
                    const bfloat128 v3l = v_bf16_ld_tnsr_b((int5){0,   pos0 + 3, kvg, 0, 0}, in1);
                    const bfloat128 v3h = v_bf16_ld_tnsr_b((int5){128, pos0 + 3, kvg, 0, 0}, in1);
                    v_bf16_st_tnsr((int5){0,   tok0 + 0, kvg, tile, 0}, out1, v0l);
                    v_bf16_st_tnsr((int5){128, tok0 + 0, kvg, tile, 0}, out1, v0h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 1, kvg, tile, 0}, out1, v1l);
                    v_bf16_st_tnsr((int5){128, tok0 + 1, kvg, tile, 0}, out1, v1h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 2, kvg, tile, 0}, out1, v2l);
                    v_bf16_st_tnsr((int5){128, tok0 + 2, kvg, tile, 0}, out1, v2h);
                    v_bf16_st_tnsr((int5){0,   tok0 + 3, kvg, tile, 0}, out1, v3l);
                    v_bf16_st_tnsr((int5){128, tok0 + 3, kvg, tile, 0}, out1, v3h);
                }
            } else {
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
#pragma nounroll
                    for (int j = 0; j < 4; ++j) {
                        if (pos0 + j <= max_q_pos) {
                            v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out0, v_bf16_ld_tnsr_b((int5){0,   pos0 + j, kvg, 0, 0}, in0));
                            v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out0, v_bf16_ld_tnsr_b((int5){128, pos0 + j, kvg, 0, 0}, in0));
                            v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out1, v_bf16_ld_tnsr_b((int5){0,   pos0 + j, kvg, 0, 0}, in1));
                            v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out1, v_bf16_ld_tnsr_b((int5){128, pos0 + j, kvg, 0, 0}, in1));
                        } else {
                            v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out0, z_bf);
                            v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out0, z_bf);
                            v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out1, z_bf);
                            v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out1, z_bf);
                        }
                    }
                }
            }
        } else {
            const int sentinel = 0x7ffffff0;
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 0, tile, 0, 0, 0}, out2), sentinel);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 1, tile, 0, 0, 0}, out2), sentinel);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 2, tile, 0, 0, 0}, out2), sentinel);
            s_i32_st_g((__global__ int*)gen_addr((int5){tok0 + 3, tile, 0, 0, 0}, out2), sentinel);

#pragma nounroll
            for (int kvg = 0; kvg < 2; ++kvg) {
#pragma nounroll
                for (int j = 0; j < 4; ++j) {
                    v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out0, z_bf);
                    v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out0, z_bf);
                    v_bf16_st_tnsr((int5){0,   tok0 + j, kvg, tile, 0}, out1, z_bf);
                    v_bf16_st_tnsr((int5){128, tok0 + j, kvg, tile, 0}, out1, z_bf);
                }
            }
        }
    }
}
#endif

// =============================================================================
// Mode 1: qwen4_qsa_pf_mask_softmax.o
//   Tensors (8):
//     in0  s_in          [256, 8*Rq, 2] F32   (SRAM — MME QK output for current tile)
//     in1  s_q_pos       [Rq] I32             (SRAM — exact query token positions)
//     in2  s_tok_pos     [256, n_tiles] I32   (SRAM — exact KV token positions or 0x7ffffff0)
//     in3  s_q_blk_mask  [64, Rq] U32         (SRAM — 2 U32 words per tile per query)
//     out0 p_out         [256, 8*Rq, 2] BF16  (SRAM — masked softmax weights for MME PV)
//     out1 m_state       [1, 8*Rq, 2] F32     (SRAM — running log2 max)
//     out2 l_state       [1, 8*Rq, 2] F32     (SRAM — running denom)
//     out3 alpha_out     [1, 8*Rq, 2] F32     (SRAM — exp2(m_old - m_new) rescale factor)
//   SRFs (3):
//     S0 float scale     (0.0625f = 1 / sqrt(256))
//     S1 int   tile_idx  (0 .. 15, indexes s_tok_pos[:, tile_idx])
//     S2 int   flags     (bit 0 = is_first, bit 1 = mask_hi16 [+32 word offset in s_q_blk_mask])
//   Grid: dim 1 = g in [0 .. 4 * Rq)
// =============================================================================
#if (Q4_QSAPF_MODE_MASK & 0x02)
void main(
    tensor in0, tensor in1, tensor in2, tensor in3,
    tensor out0, tensor out1, tensor out2, tensor out3,
    float scale, int tile_idx, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();

    const int Rows = get_dim_size(in0, 1);
    const int n_rg = Rows >> 2;
    const int is_first = flags & 1;
    const int mask_hi16 = (flags >> 1) & 1;
    const int w_lo = (tile_idx << 1) + (mask_hi16 << 5);
    const int w_hi = w_lo + 1;

    const float kl = scale * 1.4426950408889634f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const bfloat128 z_bf = (bfloat128)0;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8 = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    const uint64 sub_blk = raw_lid >> 2;
    const uint64 blk_bit_lo = (uint64)1u << sub_blk;
    const uint64 blk_bit_hi = (uint64)1u << (sub_blk + 16u);

    // Hoist the 4 token-position vectors for this tile into VLM (frees 4 VRF registers!)
    qsapf_tp[0] = v_i32_ld_tnsr_b((int5){0,   tile_idx, 0, 0, 0}, in2);
    qsapf_tp[1] = v_i32_ld_tnsr_b((int5){64,  tile_idx, 0, 0, 0}, in2);
    qsapf_tp[2] = v_i32_ld_tnsr_b((int5){128, tile_idx, 0, 0, 0}, in2);
    qsapf_tp[3] = v_i32_ld_tnsr_b((int5){192, tile_idx, 0, 0, 0}, in2);

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int kvg = (g >= n_rg) ? 1 : 0;
        const int rg  = (g >= n_rg) ? (g - n_rg) : g;
        const int r0 = rg << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        const int q_idx = rg >> 1;

        const unsigned int m_lo = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_lo, q_idx, 0, 0, 0}, in3));
        const unsigned int m_hi = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_hi, q_idx, 0, 0, 0}, in3));

        // Fast skip when query q selected zero blocks in this 64-block tile!
        if ((m_lo | m_hi) == 0u) {
            v_bf16_st_tnsr((int5){0,   r0, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r0, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0,   r1, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r1, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0,   r2, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r2, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0,   r3, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r3, kvg, 0, 0}, out0, z_bf);
            if (is_first) {
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out3), 0.0f);
            } else {
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out3), 1.0f);
            }
            continue;
        }

        const int qp = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
        float64 bm0 = neg_m, bm1 = neg_m, bm2 = neg_m, bm3 = neg_m;

        // Pass 1 (with 128-col half-tile skip when m_lo == 0 or m_hi == 0!)
        // Invalid/future lanes are masked to neg_m (-1e30f) -> exp2(-1e30f - mn) == exact 0.0f in Pass 2!
        if (m_lo != 0u) {
            {
                const bool64 ok0 = v_u32_cmp_neq_b(((uint64)m_lo & blk_bit_lo), 0u) & v_i32_cmp_leq_b(qsapf_tp[0], qp);
                const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                qsapf_s[0][0] = x0; qsapf_s[1][0] = x1; qsapf_s[2][0] = x2; qsapf_s[3][0] = x3;
                bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
            }
            {
                const bool64 ok1 = v_u32_cmp_neq_b(((uint64)m_lo & blk_bit_hi), 0u) & v_i32_cmp_leq_b(qsapf_tp[1], qp);
                const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){64, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                qsapf_s[0][1] = x0; qsapf_s[1][1] = x1; qsapf_s[2][1] = x2; qsapf_s[3][1] = x3;
                bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
            }
        }
        if (m_hi != 0u) {
            {
                const bool64 ok2 = v_u32_cmp_neq_b(((uint64)m_hi & blk_bit_lo), 0u) & v_i32_cmp_leq_b(qsapf_tp[2], qp);
                const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){128, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){128, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){128, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){128, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                qsapf_s[0][2] = x0; qsapf_s[1][2] = x1; qsapf_s[2][2] = x2; qsapf_s[3][2] = x3;
                bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
            }
            {
                const bool64 ok3 = v_u32_cmp_neq_b(((uint64)m_hi & blk_bit_hi), 0u) & v_i32_cmp_leq_b(qsapf_tp[3], qp);
                const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){192, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){192, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){192, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){192, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                qsapf_s[0][3] = x0; qsapf_s[1][3] = x1; qsapf_s[2][3] = x2; qsapf_s[3][3] = x3;
                bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
            }
        }

        float64 mt0, mt1, mt2, mt3;
        QSAPF_RMAX4(bm0, bm1, bm2, bm3, mt0, mt1, mt2, mt3);

        float64 mn0 = mt0, mn1 = mt1, mn2 = mt2, mn3 = mt3;
        float64 lp0 = z0,  lp1 = z0,  lp2 = z0,  lp3 = z0;
        float64 al0 = z0,  al1 = z0,  al2 = z0,  al3 = z0;
        if (!is_first) {
            const float64 mo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out1));
            const float64 mo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out1));
            const float64 mo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out1));
            const float64 mo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out1));
            const float64 lo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out2));
            const float64 lo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out2));
            const float64 lo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out2));
            const float64 lo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out2));
            mn0 = v_f32_max_b(mo0, mt0); mn1 = v_f32_max_b(mo1, mt1);
            mn2 = v_f32_max_b(mo2, mt2); mn3 = v_f32_max_b(mo3, mt3);
            QSAPF_EXP2_4(mo0 - mn0, mo1 - mn1, mo2 - mn2, mo3 - mn3, al0, al1, al2, al3);
            lp0 = lo0 * al0; lp1 = lo1 * al1; lp2 = lo2 * al2; lp3 = lo3 * al3;
        }
        qsapf_mn[0] = mn0; qsapf_mn[1] = mn1; qsapf_mn[2] = mn2; qsapf_mn[3] = mn3;
        qsapf_lp[0] = lp0; qsapf_lp[1] = lp1; qsapf_lp[2] = lp2; qsapf_lp[3] = lp3;
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out1, mn0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out1, mn1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out1, mn2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out1, mn3, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out3, al0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out3, al1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out3, al2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out3, al3, 0, 0);

        // Pass 2: 2-row-at-a-time exp2 + zero-spill 2-way BF16 pack + half-tile skip!
        float64 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
        if (m_lo != 0u) {
            float64 a0, b0, a1, b1;
            const float64 m0_ = qsapf_mn[0], m1_ = qsapf_mn[1];
            QSAPF_EXP2_4(qsapf_s[0][0] - m0_, qsapf_s[0][1] - m0_,
                         qsapf_s[1][0] - m1_, qsapf_s[1][1] - m1_, a0, b0, a1, b1);
            s0 += a0 + b0; s1 += a1 + b1;
            bfloat128 p0, p1;
            QSAPF_PAIR2_TO_BF16_LINEAR(a0, b0, a1, b1, p0, p1);
            v_bf16_st_tnsr((int5){0, r0, kvg, 0, 0}, out0, p0);
            v_bf16_st_tnsr((int5){0, r1, kvg, 0, 0}, out0, p1);

            float64 a2, b2, a3, b3;
            const float64 m2_ = qsapf_mn[2], m3_ = qsapf_mn[3];
            QSAPF_EXP2_4(qsapf_s[2][0] - m2_, qsapf_s[2][1] - m2_,
                         qsapf_s[3][0] - m3_, qsapf_s[3][1] - m3_, a2, b2, a3, b3);
            s2 += a2 + b2; s3 += a3 + b3;
            bfloat128 p2, p3;
            QSAPF_PAIR2_TO_BF16_LINEAR(a2, b2, a3, b3, p2, p3);
            v_bf16_st_tnsr((int5){0, r2, kvg, 0, 0}, out0, p2);
            v_bf16_st_tnsr((int5){0, r3, kvg, 0, 0}, out0, p3);
        } else {
            v_bf16_st_tnsr((int5){0, r0, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0, r1, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0, r2, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){0, r3, kvg, 0, 0}, out0, z_bf);
        }
        if (m_hi != 0u) {
            float64 a0, b0, a1, b1;
            const float64 m0_ = qsapf_mn[0], m1_ = qsapf_mn[1];
            QSAPF_EXP2_4(qsapf_s[0][2] - m0_, qsapf_s[0][3] - m0_,
                         qsapf_s[1][2] - m1_, qsapf_s[1][3] - m1_, a0, b0, a1, b1);
            s0 += a0 + b0; s1 += a1 + b1;
            bfloat128 p0, p1;
            QSAPF_PAIR2_TO_BF16_LINEAR(a0, b0, a1, b1, p0, p1);
            v_bf16_st_tnsr((int5){128, r0, kvg, 0, 0}, out0, p0);
            v_bf16_st_tnsr((int5){128, r1, kvg, 0, 0}, out0, p1);

            float64 a2, b2, a3, b3;
            const float64 m2_ = qsapf_mn[2], m3_ = qsapf_mn[3];
            QSAPF_EXP2_4(qsapf_s[2][2] - m2_, qsapf_s[2][3] - m2_,
                         qsapf_s[3][2] - m3_, qsapf_s[3][3] - m3_, a2, b2, a3, b3);
            s2 += a2 + b2; s3 += a3 + b3;
            bfloat128 p2, p3;
            QSAPF_PAIR2_TO_BF16_LINEAR(a2, b2, a3, b3, p2, p3);
            v_bf16_st_tnsr((int5){128, r2, kvg, 0, 0}, out0, p2);
            v_bf16_st_tnsr((int5){128, r3, kvg, 0, 0}, out0, p3);
        } else {
            v_bf16_st_tnsr((int5){128, r0, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r1, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r2, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){128, r3, kvg, 0, 0}, out0, z_bf);
        }

        float64 rs0, rs1, rs2, rs3;
        QSAPF_RSUM4(s0, s1, s2, s3, rs0, rs1, rs2, rs3);
        const float64 nl0 = qsapf_lp[0] + rs0, nl1 = qsapf_lp[1] + rs1, nl2 = qsapf_lp[2] + rs2, nl3 = qsapf_lp[3] + rs3;
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out2, nl0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out2, nl1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out2, nl2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out2, nl3, 0, 0);
    }
}
#endif

// =============================================================================
// Mode 2: qwen4_qsa_pf_tpc_fast.o (Q4_QSAPF_MODE_MASK=0x04)
//   Ultra-fast 24-TPC Block-64 Butterfly + BF16-Acc32 PV Worst-Case Sparse QSA FlashGQA (D = 256, 16Q / 2KV).
//   Eliminates the 14.07 ms gqa_dec_direct cliff on uncorrelated/scattered 16K-131K prompts!
//   Key techniques:
//     - Full 64-key Block-64 online softmax (8x fewer softmax rescalings, 100% 64-lane vector utilization!)
//     - Single-op `v_bf16_mul_acc32_b` + `v_bf16_mac_acc32_b` QK dots + 1-op Group 0+1 butterfly reduce (`grp_bit`)
//     - 128-MAC/cycle `v_bf16_mac_acc32_b` PV accumulation with zero-copy DG0..3 Group-0 `p_bf` packing + `k_perm` V load!
//     - Total VLM = 54 KiB <= 80 KiB Large-VLM (`small_vlm == 0`), `.text < 32 KiB`, LUT-free degree-4 exp2 & sigmoid!
//   Tensors (7):
//     in0  q_in       [256, 16, R] (flat, flags&2==0) or [256, 8, R, 2] (grouped, flags&2!=0) BF16
//     in1  k_cache    [256, cap, 2] BF16
//     in2  v_cache    [256, cap, 2] BF16
//     in3  tail_meta  [4, R] I32 ([0]=n_blocks, [1]=tail_start, [2]=tail_cnt, [3]=total_toks)
//     in4  top_blocks [512, R] I32
//     in5  gate_in    [4096, R] BF16 (unread if flags&1 != 0)
//     out0 o_bf16     [4096, R] BF16
//   SRFs (2):
//     S0 float scale  (0.0625f = 1 / sqrt(256))
//     S1 int   flags  (bit 0 = skip_gate, bit 1 = q_grouped)
//   Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item - 2*r)
// =============================================================================
#if (Q4_QSAPF_MODE_MASK & 0x04)

__local__ bfloat128 tpc_q_lo[8];    //  2 KiB
__local__ bfloat128 tpc_q_hi[8];    //  2 KiB
__local__ bfloat128 tpc_kv_lo[64];  // 16 KiB (64 K lo then reused for 64 V lo in k_perm order!)
__local__ bfloat128 tpc_kv_hi[64];  // 16 KiB (64 K hi then reused for 64 V hi in k_perm order!)
__local__ float64   tpc_oe[2][8];   //  4 KiB ([0]=D0..127, [1]=D128..255 even F32)
__local__ float64   tpc_oo[2][8];   //  4 KiB ([0]=D0..127, [1]=D128..255 odd F32)
__local__ float64   tpc_m[8];       //  2 KiB
__local__ float64   tpc_l[8];       //  2 KiB
__local__ bfloat128 tpc_p_bf[8];    //  2 KiB (DG0..3 Group 0 hold p[0..15], [16..31], [32..47], [48..63]!)
__local__ float64   tpc_oct_a[8];   //  2 KiB
__local__ float64   tpc_oct_b[8];   //  2 KiB
__local__ float64   tpc_s[8];       //  2 KiB  (Total = 56 KiB <= 80 KiB Large-VLM!)

#define TPCF_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const float64 t2_ = v_f32_max_b((X2) + 127.0f, 0.0f);                                               \
    const float64 t3_ = v_f32_max_b((X3) + 127.0f, 0.0f);                                               \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                  \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                   \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                   \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    (O0) = p0_ * as_float64(n0_ << 23); (O1) = p1_ * as_float64(n1_ << 23);                             \
    (O2) = p2_ * as_float64(n2_ << 23); (O3) = p3_ * as_float64(n3_ << 23);                             \
} while (0)

#define TPCF_SIGMOID4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                          \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 87.0f);                                 \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 87.0f);                                 \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 87.0f);                                 \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 87.0f);                                 \
    const float64 t0_ = xc0_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t1_ = xc1_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t2_ = xc2_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t3_ = xc3_ * -1.4426950408889634f + 127.0f;                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p1_ = f1_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p2_ = f2_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p3_ = f3_ * 0.0555041087f + 0.2402265070f;                                                  \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    const float64 d0_ = p0_ * as_float64(n0_ << 23) + 1.0f;                                             \
    const float64 d1_ = p1_ * as_float64(n1_ << 23) + 1.0f;                                             \
    const float64 d2_ = p2_ * as_float64(n2_ << 23) + 1.0f;                                             \
    const float64 d3_ = p3_ * as_float64(n3_ << 23) + 1.0f;                                             \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                   \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                   \
    (O0) = e0_ * (nd0_ * e0_ + 2.0f); (O1) = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    (O2) = e2_ * (nd2_ * e2_ + 2.0f); (O3) = e3_ * (nd3_ * e3_ + 2.0f);                                 \
} while (0)

#define TPCF_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_));   \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_));                      \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m4, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m4, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m4, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m4, 0, a3_));                                           \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m2, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m2, 0, a3_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m1, 0, a2_));                                          \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m1, 0, a3_));                                          \
} while (0)

#define TPCF_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, m4, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m4, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m4, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m4, 0, a3_);                                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m2, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m2, 0, a3_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
    (O2) = a2_ + v_f32_shuffle_b(a2_, m1, 0, a2_);                                                      \
    (O3) = a3_ + v_f32_shuffle_b(a3_, m1, 0, a3_);                                                      \
} while (0)

// 2-Head x 4-KV D=256 Dot-Product using 1-op v_bf16_mul_acc32_b + v_bf16_mac_acc32_b!
static inline float64_pair_t tpcf_dot4_2h_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi,
    int kbase)
{
    float128 p0a = v_bf16_mul_acc32_b(qa_lo, tpc_kv_lo[kbase + 0], 0);
    float128 p0b = v_bf16_mul_acc32_b(qb_lo, tpc_kv_lo[kbase + 0], 0);
    p0a          = v_bf16_mac_acc32_b(qa_hi, tpc_kv_hi[kbase + 0], p0a, 0);
    p0b          = v_bf16_mac_acc32_b(qb_hi, tpc_kv_hi[kbase + 0], p0b, 0);

    float128 p1a = v_bf16_mul_acc32_b(qa_lo, tpc_kv_lo[kbase + 1], 0);
    float128 p1b = v_bf16_mul_acc32_b(qb_lo, tpc_kv_lo[kbase + 1], 0);
    p1a          = v_bf16_mac_acc32_b(qa_hi, tpc_kv_hi[kbase + 1], p1a, 0);
    p1b          = v_bf16_mac_acc32_b(qb_hi, tpc_kv_hi[kbase + 1], p1b, 0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1b);

    float128 p2a = v_bf16_mul_acc32_b(qa_lo, tpc_kv_lo[kbase + 2], 0);
    float128 p2b = v_bf16_mul_acc32_b(qb_lo, tpc_kv_lo[kbase + 2], 0);
    p2a          = v_bf16_mac_acc32_b(qa_hi, tpc_kv_hi[kbase + 2], p2a, 0);
    p2b          = v_bf16_mac_acc32_b(qb_hi, tpc_kv_hi[kbase + 2], p2b, 0);

    float128 p3a = v_bf16_mul_acc32_b(qa_lo, tpc_kv_lo[kbase + 3], 0);
    float128 p3b = v_bf16_mul_acc32_b(qb_lo, tpc_kv_lo[kbase + 3], 0);
    p3a          = v_bf16_mac_acc32_b(qa_hi, tpc_kv_hi[kbase + 3], p3a, 0);
    p3b          = v_bf16_mac_acc32_b(qb_hi, tpc_kv_hi[kbase + 3], p3b, 0);

    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d3b);

    const float64 ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), a0a);
    const float64 ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), a0b);
    const float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), a1a);
    const float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), a1b);
    float64_pair_t res = {ua + va, ub + vb};
    return res;
}

static inline float64 tpcf_combine_oct(float64 q0, float64 q1, int64 lane_bit3) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit3, 0, q0, q1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit3, 0, q1, q0);
    return t0 + v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
}

// 1-op Group-0+1 Gaudi2 shuffle combine using bit 5 (grp_bit) in mask!
static inline float64 tpcf_combine_shuf(float64 a0, float64 a1, int64 lane_bit, uchar256 mask_g01) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit, 0, a0, a1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit, 0, a1, a0);
    return t0 + v_f32_shuffle_b(t1, mask_g01, 0, t1);
}

static inline float64_pair_t tpcf_reduce_oct8_2(
    const __local__ float64* oa, const __local__ float64* ob,
    int64 lane_bit2, int64 lane_bit1, int64 lane_bit0,
    uchar256 mg4, uchar256 mg2, uchar256 mg1)
{
    const float64 ha0 = tpcf_combine_shuf(oa[0], oa[1], lane_bit2, mg4);
    const float64 hb0 = tpcf_combine_shuf(ob[0], ob[1], lane_bit2, mg4);
    const float64 ha1 = tpcf_combine_shuf(oa[2], oa[3], lane_bit2, mg4);
    const float64 hb1 = tpcf_combine_shuf(ob[2], ob[3], lane_bit2, mg4);
    const float64 ha2 = tpcf_combine_shuf(oa[4], oa[5], lane_bit2, mg4);
    const float64 hb2 = tpcf_combine_shuf(ob[4], ob[5], lane_bit2, mg4);
    const float64 ha3 = tpcf_combine_shuf(oa[6], oa[7], lane_bit2, mg4);
    const float64 hb3 = tpcf_combine_shuf(ob[6], ob[7], lane_bit2, mg4);
    const float64 va0 = tpcf_combine_shuf(ha0, ha1, lane_bit1, mg2);
    const float64 vb0 = tpcf_combine_shuf(hb0, hb1, lane_bit1, mg2);
    const float64 va1 = tpcf_combine_shuf(ha2, ha3, lane_bit1, mg2);
    const float64 vb1 = tpcf_combine_shuf(hb2, hb3, lane_bit1, mg2);
    const float64 sa  = tpcf_combine_shuf(va0, va1, lane_bit0, mg1);
    const float64 sb  = tpcf_combine_shuf(vb0, vb1, lane_bit0, mg1);
    float64_pair_t r = {sa, sb};
    return r;
}

// 4-way interleaved pack of 4 x 64 F32 weights into DG0..3 Group 0 (0 VPU stalls!)
#define TPCF_PACK4_DG_G0(P0, P1, P2, P3, O0, O1, O2, O3) do {                                           \
    const bfloat128 s0_ = v_convert_f32_to_bf16_b((P0), 0, SW_RHNE, *((const bfloat128*)&(P0)));        \
    const bfloat128 s1_ = v_convert_f32_to_bf16_b((P1), 0, SW_RHNE, *((const bfloat128*)&(P1)));        \
    const bfloat128 s2_ = v_convert_f32_to_bf16_b((P2), 0, SW_RHNE, *((const bfloat128*)&(P2)));        \
    const bfloat128 s3_ = v_convert_f32_to_bf16_b((P3), 0, SW_RHNE, *((const bfloat128*)&(P3)));        \
    bfloat128 p0_ = v_bf16_pack_b(s0_, SW_GROUP_0 | SW_STRIDE_2, s0_);                                  \
    bfloat128 p1_ = v_bf16_pack_b(s1_, SW_GROUP_0 | SW_STRIDE_2, s1_);                                  \
    bfloat128 p2_ = v_bf16_pack_b(s2_, SW_GROUP_0 | SW_STRIDE_2, s2_);                                  \
    bfloat128 p3_ = v_bf16_pack_b(s3_, SW_GROUP_0 | SW_STRIDE_2, s3_);                                  \
    (O0) = v_bf16_pack_b(s0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                           \
    (O1) = v_bf16_pack_b(s1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                           \
    (O2) = v_bf16_pack_b(s2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                           \
    (O3) = v_bf16_pack_b(s3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                           \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
    tensor out0,
    float scale, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int skip_gate = flags & 1;
    const int q_grouped = flags & 2;
    const int R_dim = get_dim_size(in3, 1);
    const float kl = scale * 1.44269504088896341f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const bfloat128 z_bf = (bfloat128)0;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8 = raw_lid & 7u;
    const uint64 grp_bit = (raw_lid & 8u) << 2; // Gaudi2 shuffle bit 5 selects Group 0 vs Group 1!
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const int64 lane_bit2 = as_int64(raw_lid & 4u);
    const int64 lane_bit1 = as_int64(raw_lid & 2u);
    const int64 lane_bit0 = as_int64(raw_lid & 1u);

    // Exact 64-key butterfly lane->key bijection (sel_eq avoids LLVM bitreverse ISel crash!)
    int64 k_perm = as_int64((raw_lid >> 4) & 3u);
    k_perm = v_i32_sel_eq_i32_b(lane_bit3, 0, k_perm, k_perm + 4);
    k_perm = v_i32_sel_eq_i32_b(lane_bit2, 0, k_perm, k_perm + 8);
    k_perm = v_i32_sel_eq_i32_b(lane_bit1, 0, k_perm, k_perm + 16);
    k_perm = v_i32_sel_eq_i32_b(lane_bit0, 0, k_perm, k_perm + 32);

    // Group-0-only masks for RMAX2/RSUM2 (after DM_SWAP_GRP)
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    // Group-0+1 masks for 1-op butterfly combine_shuf!
    const uint64 cg4_u = ((lanes8 ^ 4u) | grp_bit | 0x80u) * 0x01010101u;
    const uint64 cg2_u = ((lanes8 ^ 2u) | grp_bit | 0x80u) * 0x01010101u;
    const uint64 cg1_u = ((lanes8 ^ 1u) | grp_bit | 0x80u) * 0x01010101u;
    const uchar256 mg4 = *((const uchar256*)&cg4_u);
    const uchar256 mg2 = *((const uchar256*)&cg2_u);
    const uchar256 mg1 = *((const uchar256*)&cg1_u);

    int sl_arr[64];

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int kvg = (item >= R_dim) ? 1 : 0;
        const int r   = (item >= R_dim) ? (item - R_dim) : item;
        const int h_base = kvg << 3;

        const int n_blocks   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in3));
        const int tail_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in3));
        const int total_toks = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, in3));
        const int blk_toks   = n_blocks << 2;

        if (total_toks <= 0) {
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int col = (h_base + h) << 8;
                v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, out0, z_bf);
            }
            continue;
        }

        // Load 8 Q heads (D=256) into VLM & zero F32 accumulators
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            if (q_grouped == 0) {
                tpc_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h_base + h, r, 0, 0}, in0);
                tpc_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h_base + h, r, 0, 0}, in0);
            } else {
                tpc_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h, r, kvg, 0}, in0);
                tpc_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h, r, kvg, 0}, in0);
            }
            tpc_oe[0][h] = z0; tpc_oo[0][h] = z0;
            tpc_oe[1][h] = z0; tpc_oo[1][h] = z0;
            tpc_m[h] = neg_m;
            tpc_l[h] = z0;
        }

        // Block-64 main sparse KV loop (only <= 33 iterations for 2051 tokens!)
#pragma nounroll
        for (int t = 0; t < total_toks; t += 64) {
            int tile_len = total_toks - t;
            if (tile_len > 64) tile_len = 64;

            // 1. Resolve up to 64 KV token slots (16 scalar block loads on fast path!)
            if (tile_len == 64 && t + 64 <= blk_toks) {
                const int b_base = t >> 2;
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){b_base + k, r, 0, 0, 0}, in4)) << 2;
                    const int j = k << 2;
                    sl_arr[j + 0] = pos0 + 0;
                    sl_arr[j + 1] = pos0 + 1;
                    sl_arr[j + 2] = pos0 + 2;
                    sl_arr[j + 3] = pos0 + 3;
                }
            } else {
                int safe_sl = tail_start;
#pragma nounroll
                for (int j = 0; j < 64; ++j) {
                    if (j < tile_len) {
                        const int idx = t + j;
                        int sl;
                        if (idx < blk_toks) {
                            const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){idx >> 2, r, 0, 0, 0}, in4));
                            sl = (b << 2) + (idx & 3);
                        } else {
                            sl = tail_start + (idx - blk_toks);
                        }
                        if (j == 0) safe_sl = sl;
                        sl_arr[j] = sl;
                    } else {
                        sl_arr[j] = safe_sl;
                    }
                }
            }

            // 2. Load 64 D=256 K vectors into VLM (contiguous 4-token blocks, 16-reg parallel VRF batch!)
#pragma nounroll
            for (int b = 0; b < 8; ++b) {
                const int kb = b << 3;
                const int s0 = sl_arr[kb + 0], s1 = sl_arr[kb + 1], s2 = sl_arr[kb + 2], s3 = sl_arr[kb + 3];
                const int s4 = sl_arr[kb + 4], s5 = sl_arr[kb + 5], s6 = sl_arr[kb + 6], s7 = sl_arr[kb + 7];
                const bfloat128 k0l = v_bf16_ld_tnsr_b((int5){0,   s0, kvg, 0, 0}, in1);
                const bfloat128 k0h = v_bf16_ld_tnsr_b((int5){128, s0, kvg, 0, 0}, in1);
                const bfloat128 k1l = v_bf16_ld_tnsr_b((int5){0,   s1, kvg, 0, 0}, in1);
                const bfloat128 k1h = v_bf16_ld_tnsr_b((int5){128, s1, kvg, 0, 0}, in1);
                const bfloat128 k2l = v_bf16_ld_tnsr_b((int5){0,   s2, kvg, 0, 0}, in1);
                const bfloat128 k2h = v_bf16_ld_tnsr_b((int5){128, s2, kvg, 0, 0}, in1);
                const bfloat128 k3l = v_bf16_ld_tnsr_b((int5){0,   s3, kvg, 0, 0}, in1);
                const bfloat128 k3h = v_bf16_ld_tnsr_b((int5){128, s3, kvg, 0, 0}, in1);
                const bfloat128 k4l = v_bf16_ld_tnsr_b((int5){0,   s4, kvg, 0, 0}, in1);
                const bfloat128 k4h = v_bf16_ld_tnsr_b((int5){128, s4, kvg, 0, 0}, in1);
                const bfloat128 k5l = v_bf16_ld_tnsr_b((int5){0,   s5, kvg, 0, 0}, in1);
                const bfloat128 k5h = v_bf16_ld_tnsr_b((int5){128, s5, kvg, 0, 0}, in1);
                const bfloat128 k6l = v_bf16_ld_tnsr_b((int5){0,   s6, kvg, 0, 0}, in1);
                const bfloat128 k6h = v_bf16_ld_tnsr_b((int5){128, s6, kvg, 0, 0}, in1);
                const bfloat128 k7l = v_bf16_ld_tnsr_b((int5){0,   s7, kvg, 0, 0}, in1);
                const bfloat128 k7h = v_bf16_ld_tnsr_b((int5){128, s7, kvg, 0, 0}, in1);
                tpc_kv_lo[kb + 7] = k7l; tpc_kv_hi[kb + 7] = k7h;
                tpc_kv_lo[kb + 6] = k6l; tpc_kv_hi[kb + 6] = k6h;
                tpc_kv_lo[kb + 5] = k5l; tpc_kv_hi[kb + 5] = k5h;
                tpc_kv_lo[kb + 4] = k4l; tpc_kv_hi[kb + 4] = k4h;
                tpc_kv_lo[kb + 3] = k3l; tpc_kv_hi[kb + 3] = k3h;
                tpc_kv_lo[kb + 2] = k2l; tpc_kv_hi[kb + 2] = k2h;
                tpc_kv_lo[kb + 1] = k1l; tpc_kv_hi[kb + 1] = k1h;
                tpc_kv_lo[kb + 0] = k0l; tpc_kv_hi[kb + 0] = k0h;
            }

            // 3a. Q @ K^T (branchless 64-key butterfly transpose-reduce across all 8 heads!)
            const bool64 mask_r = v_i32_cmp_less_b(k_perm, tile_len);
#pragma nounroll
            for (int hg = 0; hg < 4; ++hg) {
                const int h0 = hg << 1;
                const bfloat128 qa_lo = tpc_q_lo[h0 + 0], qa_hi = tpc_q_hi[h0 + 0];
                const bfloat128 qb_lo = tpc_q_lo[h0 + 1], qb_hi = tpc_q_hi[h0 + 1];

#pragma nounroll
                for (int b = 0; b < 8; ++b) {
                    const int kb = b << 3;
                    const float64_pair_t qa = tpcf_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb);
                    const float64_pair_t qb = tpcf_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb + 4);
                    tpc_oct_a[b] = tpcf_combine_oct(qa.v1, qb.v1, lane_bit3);
                    tpc_oct_b[b] = tpcf_combine_oct(qa.v2, qb.v2, lane_bit3);
                }

                const float64_pair_t sp = tpcf_reduce_oct8_2(tpc_oct_a, tpc_oct_b, lane_bit2, lane_bit1, lane_bit0, mg4, mg2, mg1);
                tpc_s[h0 + 0] = v_f32_mov_vb(sp.v1 * kl, 0, neg_m, mask_r, 0);
                tpc_s[h0 + 1] = v_f32_mov_vb(sp.v2 * kl, 0, neg_m, mask_r, 0);
            }

            // 3b. 4-Way Interleaved Block-64 Online Softmax + 4-Way DG0..3 Group-0 BF16 Pack (ZERO VPU stalls!)
#pragma nounroll
            for (int g = 0; g < 2; ++g) {
                const int h0 = g << 2;
                const float64 s0 = tpc_s[h0 + 0], s1 = tpc_s[h0 + 1], s2 = tpc_s[h0 + 2], s3 = tpc_s[h0 + 3];
                float64 mb0, mb1, mb2, mb3;
                TPCF_RMAX4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);

                const float64 om0 = tpc_m[h0 + 0], om1 = tpc_m[h0 + 1], om2 = tpc_m[h0 + 2], om3 = tpc_m[h0 + 3];
                const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
                tpc_m[h0 + 0] = nm0; tpc_m[h0 + 1] = nm1; tpc_m[h0 + 2] = nm2; tpc_m[h0 + 3] = nm3;

                float64 a0, a1, a2, a3;
                TPCF_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);

                float64 p0, p1, p2, p3;
                TPCF_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
                p0 = v_f32_mov_vb(p0, 0, z0, mask_r, 0);
                p1 = v_f32_mov_vb(p1, 0, z0, mask_r, 0);
                p2 = v_f32_mov_vb(p2, 0, z0, mask_r, 0);
                p3 = v_f32_mov_vb(p3, 0, z0, mask_r, 0);

                float64 lb0, lb1, lb2, lb3;
                TPCF_RSUM4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
                tpc_l[h0 + 0] = v_f32_mac_b(tpc_l[h0 + 0], a0, lb0);
                tpc_l[h0 + 1] = v_f32_mac_b(tpc_l[h0 + 1], a1, lb1);
                tpc_l[h0 + 2] = v_f32_mac_b(tpc_l[h0 + 2], a2, lb2);
                tpc_l[h0 + 3] = v_f32_mac_b(tpc_l[h0 + 3], a3, lb3);

                tpc_oe[0][h0 + 0] *= a0; tpc_oo[0][h0 + 0] *= a0;
                tpc_oe[1][h0 + 0] *= a0; tpc_oo[1][h0 + 0] *= a0;
                tpc_oe[0][h0 + 1] *= a1; tpc_oo[0][h0 + 1] *= a1;
                tpc_oe[1][h0 + 1] *= a1; tpc_oo[1][h0 + 1] *= a1;
                tpc_oe[0][h0 + 2] *= a2; tpc_oo[0][h0 + 2] *= a2;
                tpc_oe[1][h0 + 2] *= a2; tpc_oo[1][h0 + 2] *= a2;
                tpc_oe[0][h0 + 3] *= a3; tpc_oo[0][h0 + 3] *= a3;
                tpc_oe[1][h0 + 3] *= a3; tpc_oo[1][h0 + 3] *= a3;

                bfloat128 pf0, pf1, pf2, pf3;
                TPCF_PACK4_DG_G0(p0, p1, p2, p3, pf0, pf1, pf2, pf3);
                tpc_p_bf[h0 + 0] = pf0; tpc_p_bf[h0 + 1] = pf1;
                tpc_p_bf[h0 + 2] = pf2; tpc_p_bf[h0 + 3] = pf3;
            }

            // 4. Load 64 D=256 V vectors in CONTIGUOUS 4-token QSA block order -> store to inv_k_perm VLM slots!
            const int bitrev3[8] = {0, 4, 2, 6, 1, 5, 3, 7};
#pragma nounroll
            for (int b = 0; b < 8; ++b) {
                const int kb = b << 3;
                const int br = bitrev3[b];
                const int s0 = sl_arr[kb + 0], s1 = sl_arr[kb + 1], s2 = sl_arr[kb + 2], s3 = sl_arr[kb + 3];
                const int s4 = sl_arr[kb + 4], s5 = sl_arr[kb + 5], s6 = sl_arr[kb + 6], s7 = sl_arr[kb + 7];
                const bfloat128 v0l = v_bf16_ld_tnsr_b((int5){0,   s0, kvg, 0, 0}, in2);
                const bfloat128 v0h = v_bf16_ld_tnsr_b((int5){128, s0, kvg, 0, 0}, in2);
                const bfloat128 v1l = v_bf16_ld_tnsr_b((int5){0,   s1, kvg, 0, 0}, in2);
                const bfloat128 v1h = v_bf16_ld_tnsr_b((int5){128, s1, kvg, 0, 0}, in2);
                const bfloat128 v2l = v_bf16_ld_tnsr_b((int5){0,   s2, kvg, 0, 0}, in2);
                const bfloat128 v2h = v_bf16_ld_tnsr_b((int5){128, s2, kvg, 0, 0}, in2);
                const bfloat128 v3l = v_bf16_ld_tnsr_b((int5){0,   s3, kvg, 0, 0}, in2);
                const bfloat128 v3h = v_bf16_ld_tnsr_b((int5){128, s3, kvg, 0, 0}, in2);
                const bfloat128 v4l = v_bf16_ld_tnsr_b((int5){0,   s4, kvg, 0, 0}, in2);
                const bfloat128 v4h = v_bf16_ld_tnsr_b((int5){128, s4, kvg, 0, 0}, in2);
                const bfloat128 v5l = v_bf16_ld_tnsr_b((int5){0,   s5, kvg, 0, 0}, in2);
                const bfloat128 v5h = v_bf16_ld_tnsr_b((int5){128, s5, kvg, 0, 0}, in2);
                const bfloat128 v6l = v_bf16_ld_tnsr_b((int5){0,   s6, kvg, 0, 0}, in2);
                const bfloat128 v6h = v_bf16_ld_tnsr_b((int5){128, s6, kvg, 0, 0}, in2);
                const bfloat128 v7l = v_bf16_ld_tnsr_b((int5){0,   s7, kvg, 0, 0}, in2);
                const bfloat128 v7h = v_bf16_ld_tnsr_b((int5){128, s7, kvg, 0, 0}, in2);
                tpc_kv_lo[56 + br] = v7l; tpc_kv_hi[56 + br] = v7h;
                tpc_kv_lo[40 + br] = v6l; tpc_kv_hi[40 + br] = v6h;
                tpc_kv_lo[24 + br] = v5l; tpc_kv_hi[24 + br] = v5h;
                tpc_kv_lo[8  + br] = v4l; tpc_kv_hi[8  + br] = v4h;
                tpc_kv_lo[48 + br] = v3l; tpc_kv_hi[48 + br] = v3h;
                tpc_kv_lo[32 + br] = v2l; tpc_kv_hi[32 + br] = v2h;
                tpc_kv_lo[16 + br] = v1l; tpc_kv_hi[16 + br] = v1h;
                tpc_kv_lo[0  + br] = v0l; tpc_kv_hi[0  + br] = v0h;
            }

            // 5. 128-MAC/cycle v_bf16_mac_acc32_b PV Accumulation (2 passes x 4 heads x BOTH D-halves, ZERO spills!)
#pragma nounroll
            for (int g = 0; g < 2; ++g) {
                const int h0 = g << 2;
                float128 o0l = {tpc_oe[0][h0 + 0], tpc_oo[0][h0 + 0]};
                float128 o0h = {tpc_oe[1][h0 + 0], tpc_oo[1][h0 + 0]};
                float128 o1l = {tpc_oe[0][h0 + 1], tpc_oo[0][h0 + 1]};
                float128 o1h = {tpc_oe[1][h0 + 1], tpc_oo[1][h0 + 1]};
                float128 o2l = {tpc_oe[0][h0 + 2], tpc_oo[0][h0 + 2]};
                float128 o2h = {tpc_oe[1][h0 + 2], tpc_oo[1][h0 + 2]};
                float128 o3l = {tpc_oe[0][h0 + 3], tpc_oo[0][h0 + 3]};
                float128 o3h = {tpc_oe[1][h0 + 3], tpc_oo[1][h0 + 3]};
                bfloat128 p0 = tpc_p_bf[h0 + 0], p1 = tpc_p_bf[h0 + 1];
                bfloat128 p2 = tpc_p_bf[h0 + 2], p3 = tpc_p_bf[h0 + 3];

#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const int kbase = dg << 4;
                    const bfloat128 d0 = v_bf16_mov_dual_group_all_b(p0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p0);
                    const bfloat128 d1 = v_bf16_mov_dual_group_all_b(p1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p1);
                    const bfloat128 d2 = v_bf16_mov_dual_group_all_b(p2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p2);
                    const bfloat128 d3 = v_bf16_mov_dual_group_all_b(p3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p3);
                    p0 = v_bf16_mov_dual_group_all_b(p0, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p0);
                    p1 = v_bf16_mov_dual_group_all_b(p1, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p1);
                    p2 = v_bf16_mov_dual_group_all_b(p2, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p2);
                    p3 = v_bf16_mov_dual_group_all_b(p3, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p3);

#pragma nounroll
                    for (int ll = 0; ll < 16; ll += 2) {
                        const bfloat128 vl0 = tpc_kv_lo[kbase + ll + 0];
                        const bfloat128 vh0 = tpc_kv_hi[kbase + ll + 0];
                        const uchar256 bm0 = (unsigned char)(0x80u | (unsigned int)(ll + 0));
                        const bfloat128 w0 = v_bf16_shuffle_b(d0, bm0, 0, d0);
                        const bfloat128 w1 = v_bf16_shuffle_b(d1, bm0, 0, d1);
                        const bfloat128 w2 = v_bf16_shuffle_b(d2, bm0, 0, d2);
                        const bfloat128 w3 = v_bf16_shuffle_b(d3, bm0, 0, d3);
                        o0l = v_bf16_mac_acc32_b(w0, vl0, o0l, 0); o0h = v_bf16_mac_acc32_b(w0, vh0, o0h, 0);
                        o1l = v_bf16_mac_acc32_b(w1, vl0, o1l, 0); o1h = v_bf16_mac_acc32_b(w1, vh0, o1h, 0);
                        o2l = v_bf16_mac_acc32_b(w2, vl0, o2l, 0); o2h = v_bf16_mac_acc32_b(w2, vh0, o2h, 0);
                        o3l = v_bf16_mac_acc32_b(w3, vl0, o3l, 0); o3h = v_bf16_mac_acc32_b(w3, vh0, o3h, 0);

                        const bfloat128 vl1 = tpc_kv_lo[kbase + ll + 1];
                        const bfloat128 vh1 = tpc_kv_hi[kbase + ll + 1];
                        const uchar256 bm1 = (unsigned char)(0x80u | (unsigned int)(ll + 1));
                        const bfloat128 u0 = v_bf16_shuffle_b(d0, bm1, 0, d0);
                        const bfloat128 u1 = v_bf16_shuffle_b(d1, bm1, 0, d1);
                        const bfloat128 u2 = v_bf16_shuffle_b(d2, bm1, 0, d2);
                        const bfloat128 u3 = v_bf16_shuffle_b(d3, bm1, 0, d3);
                        o0l = v_bf16_mac_acc32_b(u0, vl1, o0l, 0); o0h = v_bf16_mac_acc32_b(u0, vh1, o0h, 0);
                        o1l = v_bf16_mac_acc32_b(u1, vl1, o1l, 0); o1h = v_bf16_mac_acc32_b(u1, vh1, o1h, 0);
                        o2l = v_bf16_mac_acc32_b(u2, vl1, o2l, 0); o2h = v_bf16_mac_acc32_b(u2, vh1, o2h, 0);
                        o3l = v_bf16_mac_acc32_b(u3, vl1, o3l, 0); o3h = v_bf16_mac_acc32_b(u3, vh1, o3h, 0);
                    }
                }

                tpc_oe[0][h0 + 0] = o0l.v1; tpc_oo[0][h0 + 0] = o0l.v2;
                tpc_oe[1][h0 + 0] = o0h.v1; tpc_oo[1][h0 + 0] = o0h.v2;
                tpc_oe[0][h0 + 1] = o1l.v1; tpc_oo[0][h0 + 1] = o1l.v2;
                tpc_oe[1][h0 + 1] = o1h.v1; tpc_oo[1][h0 + 1] = o1h.v2;
                tpc_oe[0][h0 + 2] = o2l.v1; tpc_oo[0][h0 + 2] = o2l.v2;
                tpc_oe[1][h0 + 2] = o2h.v1; tpc_oo[1][h0 + 2] = o2h.v2;
                tpc_oe[0][h0 + 3] = o3l.v1; tpc_oo[0][h0 + 3] = o3l.v2;
                tpc_oe[1][h0 + 3] = o3h.v1; tpc_oo[1][h0 + 3] = o3h.v2;
            }
        }

        // 6. Finalize 8 heads: / l * sigmoid(gate) -> o_bf16 [4096, R]
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const float64 il = dm_rcp(v_f32_max_b(tpc_l[h], 1.0e-30f));
            float64 e0 = tpc_oe[0][h] * il;
            float64 o0 = tpc_oo[0][h] * il;
            float64 e1 = tpc_oe[1][h] * il;
            float64 o1 = tpc_oo[1][h] * il;
            const int col = (h_base + h) << 8;
            if (skip_gate == 0) {
                const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, in5));
                const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, in5));
                float64 s0, s1, s2, s3;
                TPCF_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
                e0 *= s0; o0 *= s1; e1 *= s2; o1 *= s3;
            }
            v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){e0, o0}));
            v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){e1, o1}));
        }
    }
}
#endif


// =============================================================================
// Mode 3: qwen4_qsa_pf_fused_step.o (Q4_QSAPF_MODE_MASK=0x08)
//   Fused 24-TPC Double-Buffered FlashGQA Tile Step:
//     Phase A (`do_pv`):      pf_pv(t_prev): s_oacc = is_pv_first ? s_pv : (s_oacc * s_alpha_prev + s_pv)
//                             + optional finalization (`is_pv_final`): / s_l * sigmoid(gate) -> o_bf16 [4096, Rq]
//     Phase B (`do_sm`):      mask_softmax(t_cur): exact 64-bit block bitmask + causal s_tok_pos <= q_pos,
//                             half-tile & full-tile skip, updates s_m/s_l/s_alpha_cur & writes s_p [256, 8*Rq, 2] BF16.
//   Supports full Jchen DirectAttnCore 2-stage MME/TPC overlap (`QK(t+1) + PV(t-1) || tile_step(t)`)!
//   Tensors (13):
//     in0  s_s           [256, 8*Rq, 2] F32   (SRAM — current MME QK output s_s[cur])
//     in1  s_q_pos       [Rq] I32             (SRAM — exact query token positions)
//     in2  s_tok_pos     [256, n_tiles] I32   (SRAM — exact KV token positions or 0x7ffffff0)
//     in3  s_q_blk_mask  [64, Rq] U32         (SRAM — 2 U32 words per tile per query)
//     in4  s_pv_prev     [256, 8*Rq, 2] F32   (SRAM — previous MME PV output s_pv[prev_pv])
//     in5  s_alpha_prev  [1, 8*Rq, 2] F32     (SRAM — previous rescale alpha; may alias out3 safely!)
//     in6  gate_in       [4096, Rq] BF16      (HBM — unread unless is_pv_final && !skip_gate)
//     out0 s_p           [256, 8*Rq, 2] BF16  (SRAM — current softmax probs s_p[cur])
//     out1 s_m           [1, 8*Rq, 2] F32     (SRAM — running log2 max)
//     out2 s_l           [1, 8*Rq, 2] F32     (SRAM — running denom)
//     out3 s_alpha_cur   [1, 8*Rq, 2] F32     (SRAM — current rescale alpha s_alpha[cur])
//     out4 s_oacc        [256, 8*Rq, 2] F32   (SRAM/HBM — running PV accumulator)
//     out5 o_bf16        [4096, Rq] BF16      (HBM — written only when is_pv_final)
//   SRFs (3):
//     S0 float scale     (0.0625f = 1 / sqrt(256))
//     S1 int   tile_idx  (0 .. 15, for do_sm)
//     S2 int   flags     (0x01=is_sm_first, 0x02=mask_hi16, 0x04=do_pv, 0x08=is_pv_first,
//                         0x10=do_sm, 0x20=is_pv_final, 0x40=skip_gate)
//   Grid: dim 1 = g in [0 .. 4 * Rq)  (4 Q-heads per item; balanced across 24 TPCs for Rq in {16..512}!)
// =============================================================================
#if (Q4_QSAPF_MODE_MASK & 0x08)

#define QSAPF_SIGMOID4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 87.0f);                                 \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 87.0f);                                 \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 87.0f);                                 \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 87.0f);                                 \
    const float64 t0_ = xc0_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t1_ = xc1_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t2_ = xc2_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t3_ = xc3_ * -1.4426950408889634f + 127.0f;                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p1_ = f1_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p2_ = f2_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p3_ = f3_ * 0.0555041087f + 0.2402265070f;                                                  \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    const float64 d0_ = p0_ * as_float64(n0_ << 23) + 1.0f;                                             \
    const float64 d1_ = p1_ * as_float64(n1_ << 23) + 1.0f;                                             \
    const float64 d2_ = p2_ * as_float64(n2_ << 23) + 1.0f;                                             \
    const float64 d3_ = p3_ * as_float64(n3_ << 23) + 1.0f;                                             \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                   \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                   \
    (O0) = e0_ * (nd0_ * e0_ + 2.0f); (O1) = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    (O2) = e2_ * (nd2_ * e2_ + 2.0f); (O3) = e3_ * (nd3_ * e3_ + 2.0f);                                 \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    float scale, int tile_idx, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Rows = get_dim_size(in4, 1);
    const int n_rg = Rows >> 2;
    const int is_sm_first = flags & 1;
    const int mask_hi16   = flags & 2;
    const int do_pv       = flags & 4;
    const int is_pv_first = flags & 8;
    const int do_sm       = flags & 16;
    const int is_pv_final = flags & 32;
    const int skip_gate   = flags & 64;

    const int n_sub = get_dim_size(in0, 0) >> 8; // 1 (Ck=256), 2 (Ck=512), 4 (Ck=1024), 8 (Ck=2048)
    const int base_w = ((tile_idx * n_sub) << 1) + (mask_hi16 ? 32 : 0);

    const float kl = scale * 1.4426950408889634f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const bfloat128 z_bf = (bfloat128)0;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8 = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    const uint64 sub_blk = raw_lid >> 2;
    const uint64 blk_bit_lo = (uint64)1u << sub_blk;
    const uint64 blk_bit_hi = (uint64)1u << (sub_blk + 16u);

    if (do_sm != 0) {
#pragma nounroll
        for (int sub = 0; sub < n_sub; ++sub) {
            const int cb = sub << 8;
            const int tb = sub << 2;
            qsapf_tp[tb + 0] = v_i32_ld_tnsr_b((int5){cb + 0,   tile_idx, 0, 0, 0}, in2);
            qsapf_tp[tb + 1] = v_i32_ld_tnsr_b((int5){cb + 64,  tile_idx, 0, 0, 0}, in2);
            qsapf_tp[tb + 2] = v_i32_ld_tnsr_b((int5){cb + 128, tile_idx, 0, 0, 0}, in2);
            qsapf_tp[tb + 3] = v_i32_ld_tnsr_b((int5){cb + 192, tile_idx, 0, 0, 0}, in2);
        }
    }

    unsigned int mlo_arr[8];
    unsigned int mhi_arr[8];

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int kvg = (g >= n_rg) ? 1 : 0;
        const int rg  = (g >= n_rg) ? (g - n_rg) : g;
        const int r0 = rg << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        const int q_idx = rg >> 1;

        // -----------------------------------------------------------------
        // Phase A: PV accumulate for previous tile (reads in5 BEFORE Phase B writes out3!)
        // -----------------------------------------------------------------
        if (do_pv != 0) {
            const int h_base = (kvg << 3) + (r0 & 7);
#pragma nounroll
            for (int h = 0; h < 4; ++h) {
                const int ri = r0 + h;
                float64 o0 = v_f32_ld_tnsr_b((int5){0,   ri, kvg, 0, 0}, in4);
                float64 o1 = v_f32_ld_tnsr_b((int5){64,  ri, kvg, 0, 0}, in4);
                float64 o2 = v_f32_ld_tnsr_b((int5){128, ri, kvg, 0, 0}, in4);
                float64 o3 = v_f32_ld_tnsr_b((int5){192, ri, kvg, 0, 0}, in4);
                if (is_pv_first == 0) {
                    const float64 al = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, ri, kvg, 0, 0}, in5));
                    const float64 a0 = v_f32_ld_tnsr_b((int5){0,   ri, kvg, 0, 0}, out4);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){64,  ri, kvg, 0, 0}, out4);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){128, ri, kvg, 0, 0}, out4);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){192, ri, kvg, 0, 0}, out4);
                    o0 = v_f32_mac_b(a0, al, o0);
                    o1 = v_f32_mac_b(a1, al, o1);
                    o2 = v_f32_mac_b(a2, al, o2);
                    o3 = v_f32_mac_b(a3, al, o3);
                }
                if (is_pv_final == 0) {
                    v_f32_st_tnsr((int5){0,   ri, kvg, 0, 0}, out4, o0);
                    v_f32_st_tnsr((int5){64,  ri, kvg, 0, 0}, out4, o1);
                    v_f32_st_tnsr((int5){128, ri, kvg, 0, 0}, out4, o2);
                    v_f32_st_tnsr((int5){192, ri, kvg, 0, 0}, out4, o3);
                } else {
                    const float lv = s_f32_ld_g((__global__ float*)gen_addr((int5){0, ri, kvg, 0, 0}, out2));
                    const float64 inv_l = dm_rcp(v_f32_max_b((float64)lv, 1.0e-30f));
                    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
                    const int col = (h_base + h) << 8;
                    if (skip_gate == 0) {
                        const float128 g0 = convert_bfloat128_to_float128(
                            v_bf16_ld_tnsr_b((int5){col,       q_idx, 0, 0, 0}, in6), SW_LINEAR);
                        const float128 g1 = convert_bfloat128_to_float128(
                            v_bf16_ld_tnsr_b((int5){col + 128, q_idx, 0, 0, 0}, in6), SW_LINEAR);
                        float64 sg0, sg1, sg2, sg3;
                        QSAPF_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, sg0, sg1, sg2, sg3);
                        o0 *= sg0; o1 *= sg1; o2 *= sg2; o3 *= sg3;
                    }
                    bfloat128 bf_lo, bf_hi;
                    QSAPF_PAIR2_TO_BF16_LINEAR(o0, o1, o2, o3, bf_lo, bf_hi);
                    v_bf16_st_tnsr((int5){col,       q_idx, 0, 0, 0}, out5, bf_lo);
                    v_bf16_st_tnsr((int5){col + 128, q_idx, 0, 0, 0}, out5, bf_hi);
                }
            }
        }

        // -----------------------------------------------------------------
        // Phase B: Masked online softmax for current tile (Ck in {256, 512, 1024, 2048}!)
        // -----------------------------------------------------------------
        if (do_sm == 0) continue;

        unsigned int any_nz = 0u;
#pragma nounroll
        for (int sub = 0; sub < n_sub; ++sub) {
            const int wl = base_w + (sub << 1);
            const unsigned int ml = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){wl + 0, q_idx, 0, 0, 0}, in3));
            const unsigned int mh = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){wl + 1, q_idx, 0, 0, 0}, in3));
            mlo_arr[sub] = ml;
            mhi_arr[sub] = mh;
            any_nz |= (ml | mh);
        }

        if (any_nz == 0u) {
#pragma nounroll
            for (int sub = 0; sub < n_sub; ++sub) {
                const int cb = sub << 8;
                v_bf16_st_tnsr((int5){cb + 0,   r0, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r0, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0,   r1, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r1, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0,   r2, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r2, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0,   r3, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r3, kvg, 0, 0}, out0, z_bf);
            }
            if (is_sm_first != 0) {
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out1), -1.0e30f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out2), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out3), 0.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out3), 0.0f);
            } else {
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out3), 1.0f);
                s_f32_st_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out3), 1.0f);
            }
            continue;
        }

        const int qp = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
        float64 bm0 = neg_m, bm1 = neg_m, bm2 = neg_m, bm3 = neg_m;

#pragma nounroll
        for (int sub = 0; sub < n_sub; ++sub) {
            const unsigned int m_lo = mlo_arr[sub];
            const unsigned int m_hi = mhi_arr[sub];
            const int cb = sub << 8;
            const int tb = sub << 2;
            if (m_lo != 0u) {
                {
                    const bool64 ok0 = v_u32_cmp_neq_b(((uint64)m_lo & blk_bit_lo), 0u) & v_i32_cmp_leq_b(qsapf_tp[tb + 0], qp);
                    const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 0, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                    const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 0, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                    const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 0, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                    const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 0, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok0, 0);
                    qsapf_s[0][tb + 0] = x0; qsapf_s[1][tb + 0] = x1; qsapf_s[2][tb + 0] = x2; qsapf_s[3][tb + 0] = x3;
                    bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                    bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
                }
                {
                    const bool64 ok1 = v_u32_cmp_neq_b(((uint64)m_lo & blk_bit_hi), 0u) & v_i32_cmp_leq_b(qsapf_tp[tb + 1], qp);
                    const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 64, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                    const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 64, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                    const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 64, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                    const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 64, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok1, 0);
                    qsapf_s[0][tb + 1] = x0; qsapf_s[1][tb + 1] = x1; qsapf_s[2][tb + 1] = x2; qsapf_s[3][tb + 1] = x3;
                    bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                    bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
                }
            }
            if (m_hi != 0u) {
                {
                    const bool64 ok2 = v_u32_cmp_neq_b(((uint64)m_hi & blk_bit_lo), 0u) & v_i32_cmp_leq_b(qsapf_tp[tb + 2], qp);
                    const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 128, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                    const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 128, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                    const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 128, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                    const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 128, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok2, 0);
                    qsapf_s[0][tb + 2] = x0; qsapf_s[1][tb + 2] = x1; qsapf_s[2][tb + 2] = x2; qsapf_s[3][tb + 2] = x3;
                    bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                    bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
                }
                {
                    const bool64 ok3 = v_u32_cmp_neq_b(((uint64)m_hi & blk_bit_hi), 0u) & v_i32_cmp_leq_b(qsapf_tp[tb + 3], qp);
                    const float64 x0 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 192, r0, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                    const float64 x1 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 192, r1, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                    const float64 x2 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 192, r2, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                    const float64 x3 = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){cb + 192, r3, kvg, 0, 0}, in0) * kl, 0, neg_m, ok3, 0);
                    qsapf_s[0][tb + 3] = x0; qsapf_s[1][tb + 3] = x1; qsapf_s[2][tb + 3] = x2; qsapf_s[3][tb + 3] = x3;
                    bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                    bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
                }
            }
        }

        float64 mt0, mt1, mt2, mt3;
        QSAPF_RMAX4(bm0, bm1, bm2, bm3, mt0, mt1, mt2, mt3);

        float64 mn0 = mt0, mn1 = mt1, mn2 = mt2, mn3 = mt3;
        float64 lp0 = z0,  lp1 = z0,  lp2 = z0,  lp3 = z0;
        float64 al0 = z0,  al1 = z0,  al2 = z0,  al3 = z0;
        if (is_sm_first == 0) {
            const float64 mo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out1));
            const float64 mo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out1));
            const float64 mo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out1));
            const float64 mo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out1));
            const float64 lo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out2));
            const float64 lo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out2));
            const float64 lo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out2));
            const float64 lo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out2));
            mn0 = v_f32_max_b(mo0, mt0); mn1 = v_f32_max_b(mo1, mt1);
            mn2 = v_f32_max_b(mo2, mt2); mn3 = v_f32_max_b(mo3, mt3);
            QSAPF_EXP2_4(mo0 - mn0, mo1 - mn1, mo2 - mn2, mo3 - mn3, al0, al1, al2, al3);
            lp0 = lo0 * al0; lp1 = lo1 * al1; lp2 = lo2 * al2; lp3 = lo3 * al3;
        }
        qsapf_mn[0] = mn0; qsapf_mn[1] = mn1; qsapf_mn[2] = mn2; qsapf_mn[3] = mn3;
        qsapf_lp[0] = lp0; qsapf_lp[1] = lp1; qsapf_lp[2] = lp2; qsapf_lp[3] = lp3;
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out1, mn0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out1, mn1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out1, mn2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out1, mn3, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out3, al0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out3, al1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out3, al2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out3, al3, 0, 0);

        float64 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma nounroll
        for (int sub = 0; sub < n_sub; ++sub) {
            const unsigned int m_lo = mlo_arr[sub];
            const unsigned int m_hi = mhi_arr[sub];
            const int cb = sub << 8;
            const int tb = sub << 2;
            if (m_lo != 0u) {
                float64 a0, b0, a1, b1;
                const float64 m0_ = qsapf_mn[0], m1_ = qsapf_mn[1];
                QSAPF_EXP2_4(qsapf_s[0][tb + 0] - m0_, qsapf_s[0][tb + 1] - m0_,
                             qsapf_s[1][tb + 0] - m1_, qsapf_s[1][tb + 1] - m1_, a0, b0, a1, b1);
                s0 += a0 + b0; s1 += a1 + b1;
                bfloat128 p0, p1;
                QSAPF_PAIR2_TO_BF16_LINEAR(a0, b0, a1, b1, p0, p1);
                v_bf16_st_tnsr((int5){cb + 0, r0, kvg, 0, 0}, out0, p0);
                v_bf16_st_tnsr((int5){cb + 0, r1, kvg, 0, 0}, out0, p1);

                float64 a2, b2, a3, b3;
                const float64 m2_ = qsapf_mn[2], m3_ = qsapf_mn[3];
                QSAPF_EXP2_4(qsapf_s[2][tb + 0] - m2_, qsapf_s[2][tb + 1] - m2_,
                             qsapf_s[3][tb + 0] - m3_, qsapf_s[3][tb + 1] - m3_, a2, b2, a3, b3);
                s2 += a2 + b2; s3 += a3 + b3;
                bfloat128 p2, p3;
                QSAPF_PAIR2_TO_BF16_LINEAR(a2, b2, a3, b3, p2, p3);
                v_bf16_st_tnsr((int5){cb + 0, r2, kvg, 0, 0}, out0, p2);
                v_bf16_st_tnsr((int5){cb + 0, r3, kvg, 0, 0}, out0, p3);
            } else {
                v_bf16_st_tnsr((int5){cb + 0, r0, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0, r1, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0, r2, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 0, r3, kvg, 0, 0}, out0, z_bf);
            }
            if (m_hi != 0u) {
                float64 a0, b0, a1, b1;
                const float64 m0_ = qsapf_mn[0], m1_ = qsapf_mn[1];
                QSAPF_EXP2_4(qsapf_s[0][tb + 2] - m0_, qsapf_s[0][tb + 3] - m0_,
                             qsapf_s[1][tb + 2] - m1_, qsapf_s[1][tb + 3] - m1_, a0, b0, a1, b1);
                s0 += a0 + b0; s1 += a1 + b1;
                bfloat128 p0, p1;
                QSAPF_PAIR2_TO_BF16_LINEAR(a0, b0, a1, b1, p0, p1);
                v_bf16_st_tnsr((int5){cb + 128, r0, kvg, 0, 0}, out0, p0);
                v_bf16_st_tnsr((int5){cb + 128, r1, kvg, 0, 0}, out0, p1);

                float64 a2, b2, a3, b3;
                const float64 m2_ = qsapf_mn[2], m3_ = qsapf_mn[3];
                QSAPF_EXP2_4(qsapf_s[2][tb + 2] - m2_, qsapf_s[2][tb + 3] - m2_,
                             qsapf_s[3][tb + 2] - m3_, qsapf_s[3][tb + 3] - m3_, a2, b2, a3, b3);
                s2 += a2 + b2; s3 += a3 + b3;
                bfloat128 p2, p3;
                QSAPF_PAIR2_TO_BF16_LINEAR(a2, b2, a3, b3, p2, p3);
                v_bf16_st_tnsr((int5){cb + 128, r2, kvg, 0, 0}, out0, p2);
                v_bf16_st_tnsr((int5){cb + 128, r3, kvg, 0, 0}, out0, p3);
            } else {
                v_bf16_st_tnsr((int5){cb + 128, r0, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r1, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r2, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r3, kvg, 0, 0}, out0, z_bf);
            }
        }

        float64 rs0, rs1, rs2, rs3;
        QSAPF_RSUM4(s0, s1, s2, s3, rs0, rs1, rs2, rs3);
        const float64 nl0 = qsapf_lp[0] + rs0, nl1 = qsapf_lp[1] + rs1, nl2 = qsapf_lp[2] + rs2, nl3 = qsapf_lp[3] + rs3;
        v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out2, nl0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out2, nl1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out2, nl2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out2, nl3, 0, 0);
    }
}
#endif
