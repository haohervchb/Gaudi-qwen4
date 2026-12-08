// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Full Attention QK-Norm/Partial-RoPE/KV-Scatter + QSA Weight-Free Indexer
//   (100% LUT-free, small_vlm = 0, 80 KiB Large-VLM, ZERO STU->SLD hazards!).
//
// Modes (`flags & 3`):
//   - Mode 0 (qsa_qknorm_rope_kv):
//       Given q_gate [8192, R] BF16 (interleaved [Q_h(256), Gate_h(256)] x 16), kv [1024, R] BF16
//       ([0:512]=K 2x256, [512:1024]=V 2x256), q_norm_eff [256] F32, k_norm_eff [256] F32,
//       cos_tab/sin_tab [32, max_pos] F32, pos_start:
//         - Extracts Q [256, 16, R] (or group-major [256, 8, R, 2] when flags & 4) with RMSNorm + 64-dim NeoX RoPE on [0:64]
//         - Extracts Gate [4096, R] BF16 contiguously
//         - Normalizes + 64-dim NeoX RoPE on K [256, 2], scatters K & V into k_cache/v_cache at slot = pos_start + r
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 1 (qsa_idx_q_and_kblock):
//       Given idx_qk [640, R] BF16 ([0:512]=q_idx 4x128, [512:640]=k_raw 128), idx_q_norm [128] F32,
//       idx_k_norm [128] F32, cos_tab/sin_tab [32, max_pos] F32, pos_start, k_tail_in [128, 3] BF16:
//         - Computes q_idx_out [128, 4, R] BF16 (RMSNorm + 64-dim NeoX RoPE on [0:64] at pos = pos_start + r)
//         - Maintains 4-token non-overlapping compression blocks: when (pos & 3) == 3, block g = pos >> 2 completes:
//           FP32 mean of [4g..4g+3] -> BF16 -> RMSNorm(idx_k_norm) -> BF16 -> 64-dim NeoX RoPE at pos = 4g -> k_comp_cache[:, g]
//         - Row r == R - 1 updates k_tail_out [128, 3] BF16 for (pos_start + R) % 4 remainder!
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 2 (qsa_score_and_topk):
//       Weight-free QSA indexer scoring & exact ascending top-512 block selector (100% LUT-free, hardware ST_TNSR_SQZ!):
//         - Exact causal score s_{r, g} = 128^-0.5 * sum_{h=0..3} ReLU(dot(q_idx[r,h], k_comp[g]))
//           from either direct BF16 q_idx + k_comp_cache (flags & 4 == 0) OR pre-computed MME dots [L_blk, 4, R] F32 (flags & 4 != 0).
//         - sub_mode = (flags >> 3) & 3:
//             0: Fused 1-dispatch score + fused shift=13 radix + 8-unrolled Radix-2 + hardware ST_TNSR_SQZ emit (<= 32,768 blks in 64 KiB VLM!)
//             1: Score-only -> stores order-preserving U16 keys to scores_u16_out [L_blk, R] (for > 131K context Stage 1!)
//             2: Top-512-only -> scores_u16_in [L_blk, R] -> top_blocks [512, R] (VLM-cached <= 32,768 blks, HBM-streamed > 32,768!)
//         - Emits top_blocks [512, R] I32 (strictly ascending, -1 padded) + tail_meta [4, R] I32:
//           [0]=n_sel_blocks (<=512), [1]=tail_start (4*n_vis), [2]=tail_cnt ((pos+1)&3), [3]=total_attended (<=2051).
//       Grid: dim 1 = r in [0 .. R).
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0 in0   M0: q_gate [8192, R] BF16   | M1: idx_qk [640, R] BF16    | M2: q_idx [128,4,R] BF16 or dots [L_blk,4,R] F32
//   1 in1   M0: kv [1024, R] BF16       | M1: idx_q_norm [128] F32    | M2: k_comp_cache [128, max_blk] BF16
//   2 in2   M0: q_norm_eff [256] F32    | M1: idx_k_norm [128] F32    | M2: scores_u16_in [L_blk, R] U16 (sub==2 only)
//   3 in3   M0: k_norm_eff [256] F32    | M1: k_tail_in [128, 3] BF16 | M2: dummy
//   4 in4   M0/1: cos_tab [32, max_pos] F32                           | M2: dummy
//   5 in5   M0/1: sin_tab [32, max_pos] F32                           | M2: dummy
//   6 out0  M0: q_out [256,16,R] or [256,8,R,2] BF16 | M1: q_idx_out [128,4,R] BF16 | M2: top_blocks [512, R] I32
//   7 out1  M0: gate_out [4096, R] BF16 | M1: k_comp_cache [128, max_blk] BF16      | M2: tail_meta [4, R] I32
//   8 out2  M0: k_cache [256, cap, 2] BF16 | M1: k_tail_out [128, 3] BF16           | M2: scores_u16_out [L_blk, R] U16 (sub==1)
//   9 out3  M0: v_cache [256, cap, 2] BF16 | M1/2: dummy
//
// Scalar SRFs (4):
//   S0 float eps        (e.g. 1e-6f)
//   S1 int   pos_start  (global position of token r = 0)
//   S2 int   R_srf      (Mode 1 total R; <= 0 -> get_dim_size(in0, 1))
//   S3 int   flags      (bits 0..1: mode [0..2];
//                        Mode 0: bit 2 = q_grp_major;
//                        Mode 2: bit 2 = precomp_dots, bits 3..4 = sub_mode [0=fused_vlm, 1=score_hbm, 2=topk_hbm])
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_QSA_MODE_MASK
#define Q4_QSA_MODE_MASK 0x07
#endif

#if (Q4_QSA_MODE_MASK & 0x04)
// 64 KiB Large-VLM (<= 80 KiB, small_vlm = 0! Hardware ST_TNSR_SQZ eliminates qsa_out[8]!)
#define QSA_VLM_TILES 256
__local__ ushort128 qsa_kbuf[QSA_VLM_TILES];
#endif

#if (Q4_QSA_MODE_MASK & 0x03)
// 64-dim NeoX partial RoPE on [0:64] in 2 vector ops (cos64 = [cos32, cos32], sin_s = [-sin32, +sin32]).
static inline float64 qsa_rope64(float64 x0, float64 cos64, float64 sin_s) {
    const float64 x_sw = v_f32_mov_dual_group_all_b(x0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, x0);
    return v_f32_mac_b(x_sw, sin_s, x0 * cos64);
}

static inline float64_pair_t qsa_load_rope64(tensor cos_tab, tensor sin_tab, int pos, int max_pos, int64 lane64) {
    int p = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, cos_tab, 31, 0, 0, (float64)1.0f);
    const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, sin_tab, 31, 0, 0, (float64)0.0f);
    const float64 c64 = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, c32);
    const float64 s64 = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, s32);
    float64_pair_t res;
    res.v1 = c64;
    res.v2 = v_f32_sel_less_i32_b(lane64, 32, -s64, s64);
    return res;
}
#endif

#if (Q4_QSA_MODE_MASK & 0x01)
typedef struct {
    bfloat128 lo;
    bfloat128 hi;
} qsa_bf128_pair_t;

// Overflow-safe D=256 RMSNorm + BF16 round + 64-dim NeoX partial RoPE on [0:64] (leaves [64:256] unrotated).
static inline qsa_bf128_pair_t qsa_norm_rope_d256(
    float64 x0, float64 x1, float64 x2, float64 x3,
    float64 w0, float64 w1, float64 w2, float64 w3,
    float64 cos64, float64 sin_s, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(
        v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)),
        v_f32_max_b(v_f32_abs_b(x2), v_f32_abs_b(x3))));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc, s2 = x2 * sc, s3 = x3 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, v_f32_mac_b(s1, s1, v_f32_mac_b(s2, s2, s3 * s3)));
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 256.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w1);
    const float64 n2 = dm_bf16_round64((s2 * rrms) * w2);
    const float64 n3 = dm_bf16_round64((s3 * rrms) * w3);

    const float64 r0 = qsa_rope64(n0, cos64, sin_s);
    qsa_bf128_pair_t res;
    res.lo = dm_f32_pair_to_bf16_linear(r0, n1);
    res.hi = dm_f32_pair_to_bf16_linear(n2, n3);
    return res;
}
#endif

#if (Q4_QSA_MODE_MASK & 0x02)
// Overflow-safe D=128 RMSNorm + BF16 round + 64-dim NeoX partial RoPE on [0:64] (leaves [64:128] unrotated).
static inline bfloat128 qsa_norm_rope_d128(
    float64 x0, float64 x1,
    float64 w0, float64 w1,
    float64 cos64, float64 sin_s, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, s1 * s1);
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 128.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w1);
    const float64 r0 = qsa_rope64(n0, cos64, sin_s);
    return dm_f32_pair_to_bf16_linear(r0, n1);
}
#endif

#if (Q4_QSA_MODE_MASK & 0x04)
// 2-tile interleaved linear pack of two FP32 pairs -> two linear bfloat128s (0 VPU stalls, 0 shuffles!).
#define QSA_F32_PAIR2_TO_BF16_LINEAR(a0, a1, b0, b1, oa, ob) do {                                               \
    const bfloat128 sa0_ = v_convert_f32_to_bf16_b((a0), 0, SW_RHNE, *((const bfloat128*)&(a0)));               \
    const bfloat128 sa1_ = v_convert_f32_to_bf16_b((a1), 0, SW_RHNE, *((const bfloat128*)&(a1)));               \
    const bfloat128 sb0_ = v_convert_f32_to_bf16_b((b0), 0, SW_RHNE, *((const bfloat128*)&(b0)));               \
    const bfloat128 sb1_ = v_convert_f32_to_bf16_b((b1), 0, SW_RHNE, *((const bfloat128*)&(b1)));               \
    bfloat128 pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_0 | SW_STRIDE_2, sa0_);                                       \
    bfloat128 pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_0 | SW_STRIDE_2, sa1_);                                       \
    bfloat128 pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_0 | SW_STRIDE_2, sb0_);                                       \
    bfloat128 pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_0 | SW_STRIDE_2, sb1_);                                       \
    pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_1 | SW_STRIDE_2, pa0_);                                                 \
    pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_1 | SW_STRIDE_2, pa1_);                                                 \
    pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_1 | SW_STRIDE_2, pb0_);                                                 \
    pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_1 | SW_STRIDE_2, pb1_);                                                 \
    bfloat128 qa0_ = v_bf16_mov_dual_group_pack_b(pa0_, SW_PACK21, pa0_);                                       \
    const bfloat128 qa1_ = v_bf16_mov_dual_group_pack_b(pa1_, SW_PACK21, pa1_);                                 \
    bfloat128 qb0_ = v_bf16_mov_dual_group_pack_b(pb0_, SW_PACK21, pb0_);                                       \
    const bfloat128 qb1_ = v_bf16_mov_dual_group_pack_b(pb1_, SW_PACK21, pb1_);                                 \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qa0_);                                  \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qb0_);                                  \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qa0_);                                  \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qb0_);                                  \
    (oa) = qa0_; (ob) = qb0_;                                                                                   \
} while (0)

// Non-negative BF16 -> order-preserving U16 key (ReLU scores >= +0.0f always have sign bit 0 -> exact b | 0x8000u!).
static inline ushort128 qsa_nonneg_bf16_to_u16_key(bfloat128 b) {
    return (*((const ushort128*)&b)) | (unsigned short)0x8000u;
}

static inline int64 qsa_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

#define QSA_SUM_BCAST3(V0, V1, V2, M4, M2, M1) do {                                                             \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                            \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                            \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                            \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                            \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                            \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                            \
    (V0) += v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                               \
    (V1) += v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                               \
    (V2) += v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                               \
    (V0) += v_i32_shuffle_b((V0), (M4), 0, 0);                                                                  \
    (V1) += v_i32_shuffle_b((V1), (M4), 0, 0);                                                                  \
    (V2) += v_i32_shuffle_b((V2), (M4), 0, 0);                                                                  \
    (V0) += v_i32_shuffle_b((V0), (M2), 0, 0);                                                                  \
    (V1) += v_i32_shuffle_b((V1), (M2), 0, 0);                                                                  \
    (V2) += v_i32_shuffle_b((V2), (M2), 0, 0);                                                                  \
    (V0) += v_i32_shuffle_b((V0), (M1), 0, 0);                                                                  \
    (V1) += v_i32_shuffle_b((V1), (M1), 0, 0);                                                                  \
    (V2) += v_i32_shuffle_b((V2), (M1), 0, 0);                                                                  \
} while (0)

static inline int64 qsa_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 wide = convert_short128_to_int128(v, 0);
    return qsa_sum_i32(wide.v1 + wide.v2, m4, m2, m1);
}

static inline ushort128 qsa_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

#define QSA_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                                  \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                                  \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define QSA_SHUF_U16(X, MAP)                                                                                    \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

// 2-tile interleaved exact lowest-column tie-breaking (hides 6-cycle shuffle latency by 2x!).
#define QSA_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do {                                                  \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0);                                     \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0);                                     \
    ushort128 psa_ = eqca_, psb_ = eqcb_;                                                                       \
    const ushort128 sa2_  = QSA_SHUF_U16(psa_, sh_r2);                                                          \
    const ushort128 sb2_  = QSA_SHUF_U16(psb_, sh_r2);                                                          \
    psa_ = v_u16_add_vb(psa_, sa2_,  0, psa_, p_ge1, 0);                                                        \
    psb_ = v_u16_add_vb(psb_, sb2_,  0, psb_, p_ge1, 0);                                                        \
    const ushort128 sa4_  = QSA_SHUF_U16(psa_, sh_r4);                                                          \
    const ushort128 sb4_  = QSA_SHUF_U16(psb_, sh_r4);                                                          \
    psa_ = v_u16_add_vb(psa_, sa4_,  0, psa_, p_ge2, 0);                                                        \
    psb_ = v_u16_add_vb(psb_, sb4_,  0, psb_, p_ge2, 0);                                                        \
    const ushort128 sa8_  = QSA_SHUF_U16(psa_, sh_r8);                                                          \
    const ushort128 sb8_  = QSA_SHUF_U16(psb_, sh_r8);                                                          \
    psa_ = v_u16_add_vb(psa_, sa8_,  0, psa_, p_ge4, 0);                                                        \
    psb_ = v_u16_add_vb(psb_, sb8_,  0, psb_, p_ge4, 0);                                                        \
    const ushort128 sa16_ = QSA_SHUF_U16(psa_, sh_r16);                                                         \
    const ushort128 sb16_ = QSA_SHUF_U16(psb_, sh_r16);                                                         \
    psa_ = v_u16_add_vb(psa_, sa16_, 0, psa_, p_ge8, 0);                                                        \
    psb_ = v_u16_add_vb(psb_, sb16_, 0, psb_, p_ge8, 0);                                                        \
    const ushort128 gtota_ = QSA_SHUF_U16(psa_, sh_bcast15);                                                    \
    const ushort128 gtotb_ = QSA_SHUF_U16(psb_, sh_bcast15);                                                    \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0);                             \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0);                             \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1);                                                        \
    psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1);                                                        \
    ushort128 dgta_ = gtota_ + gswa_;                                                                           \
    ushort128 dgtb_ = gtotb_ + gswb_;                                                                           \
    dgta_ += QSA_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    dgtb_ += QSA_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    dgta_ += QSA_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                             \
    dgtb_ += QSA_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                             \
    psa_ += QSA_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                              \
    psb_ += QSA_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                              \
    const ushort128 pseqa_ = psa_ - eqca_;                                                                      \
    const ushort128 pseqb_ = psb_ - eqcb_;                                                                      \
    const ushort128 toteqa_ = QSA_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                            \
    const ushort128 toteqb_ = QSA_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                            \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v));                                             \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16);                                 \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v));                                             \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16);                                 \
} while (0)

// Rotating hardware squeeze-store macros (counters 0..3 prevent scalar reset overtaking prior row SW_FLUSH!).
#define QSA_SQZ_RESET(CID) do {                                                                                 \
    if ((CID) == 0)      reset_sqz_cntr(0, 0);                                                                  \
    else if ((CID) == 1) reset_sqz_cntr(1, 0);                                                                  \
    else if ((CID) == 2) reset_sqz_cntr(2, 0);                                                                  \
    else                 reset_sqz_cntr(3, 0);                                                                  \
} while (0)

#define QSA_SQZ_ST4(CID, COORD, TNSR, V0, B0, V1, B1, V2, B2, V3, B3) do {                                      \
    if ((CID) == 0) {                                                                                           \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (V0), 0, (B0), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (V1), 0, (B1), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (V2), 0, (B2), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (V3), 0, (B3), 0);                                                \
    } else if ((CID) == 1) {                                                                                    \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (V0), 0, (B0), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (V1), 0, (B1), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (V2), 0, (B2), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (V3), 0, (B3), 0);                                                \
    } else if ((CID) == 2) {                                                                                    \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (V0), 0, (B0), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (V1), 0, (B1), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (V2), 0, (B2), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (V3), 0, (B3), 0);                                                \
    } else {                                                                                                    \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (V0), 0, (B0), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (V1), 0, (B1), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (V2), 0, (B2), 0);                                                \
        v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (V3), 0, (B3), 0);                                                \
    }                                                                                                           \
} while (0)

#define QSA_SQZ_FLUSH(CID, COORD, TNSR) do {                                                                    \
    if ((CID) == 0)      v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0);              \
    else if ((CID) == 1) v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0);              \
    else if ((CID) == 2) v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0);              \
    else                 v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0);              \
} while (0)

// Compute single 128-block precomp_dots=1 tile (used only for odd/tail tile; hot path is 2-tile unrolled!).
static inline ushort128 qsa_score_tile_dots(int r, int g0, int n_vis, tensor in0, ushort128 lane_u16) {
    const float inv_sqrt128 = 0.08838834764831845f;
    const int rem = n_vis - g0;
    const int rem_lo = (rem > 64) ? 64 : rem;
    const int rem_hi = (rem > 64) ? ((rem - 64 > 64) ? 64 : (rem - 64)) : 0;
    const float64 zf = 0.0f;
    float64 s_lo = 0.0f, s_hi = 0.0f;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const float64 d0 = (rem_lo >= 64)
            ? v_f32_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
            : v_f32_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, rem_lo - 1, 0, SW_L0CS, zf);
        s_lo += v_f32_max_b(d0, 0.0f);
        if (rem_hi > 0) {
            const float64 d1 = (rem_hi >= 64)
                ? v_f32_ld_tnsr_b((int5){g0 + 64, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
                : v_f32_ld_tnsr_partial_b((int5){g0 + 64, h, r, 0, 0}, in0, rem_hi - 1, 0, SW_L0CS, zf);
            s_hi += v_f32_max_b(d1, 0.0f);
        }
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, s_lo, s_hi);
    ushort128 u = qsa_nonneg_bf16_to_u16_key(dm_f32_pair_to_bf16_linear(sc.v1, sc.v2));
    if (rem < 128) {
        u = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem, u, (ushort128)0u);
    }
    return u;
}

// Direct BF16 TPC scoring for 128-block tile: q_idx [128, 4, R] @ k_comp_cache [128, max_blk].
static inline ushort128 qsa_score_tile_bf16(
    int g0, int n_vis, tensor in1,
    bfloat128 q0, bfloat128 q1, bfloat128 q2, bfloat128 q3,
    int64 i_lanes, ushort128 lane_u16, uchar256 m4, uchar256 m2, uchar256 m1)
{
    const float inv_sqrt128 = 0.08838834764831845f;
    const int rem = n_vis - g0;
    const int lim = (rem < 128) ? rem : 128;
    const float128 z128 = {0};
    float64 s_lo = 0.0f, s_hi = 0.0f;
#pragma nounroll
    for (int j = 0; j < lim; ++j) {
        const bfloat128 kc = v_bf16_ld_tnsr_b((int5){0, g0 + j, 0, 0, 0}, in1);
        const float128 p0 = v_bf16_mac_acc32_b(q0, kc, z128, 0);
        const float128 p1 = v_bf16_mac_acc32_b(q1, kc, z128, 0);
        const float128 p2 = v_bf16_mac_acc32_b(q2, kc, z128, 0);
        const float128 p3 = v_bf16_mac_acc32_b(q3, kc, z128, 0);
        float64 a0 = p0.v1 + p0.v2, a1 = p1.v1 + p1.v2;
        float64 a2 = p2.v1 + p2.v2, a3 = p3.v1 + p3.v2;
        a0 += v_f32_mov_dual_group_all_b(a0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a1 += v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a2 += v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a3 += v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a0 += v_f32_mov_dual_group_all_b(a0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a1 += v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a2 += v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a3 += v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a0 += v_f32_mov_group_b(a0, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a1 += v_f32_mov_group_b(a1, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a2 += v_f32_mov_group_b(a2, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a3 += v_f32_mov_group_b(a3, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a0 += v_f32_shuffle_b(a0, m4, 0, 0); a1 += v_f32_shuffle_b(a1, m4, 0, 0);
        a2 += v_f32_shuffle_b(a2, m4, 0, 0); a3 += v_f32_shuffle_b(a3, m4, 0, 0);
        a0 += v_f32_shuffle_b(a0, m2, 0, 0); a1 += v_f32_shuffle_b(a1, m2, 0, 0);
        a2 += v_f32_shuffle_b(a2, m2, 0, 0); a3 += v_f32_shuffle_b(a3, m2, 0, 0);
        a0 += v_f32_shuffle_b(a0, m1, 0, 0); a1 += v_f32_shuffle_b(a1, m1, 0, 0);
        a2 += v_f32_shuffle_b(a2, m1, 0, 0); a3 += v_f32_shuffle_b(a3, m1, 0, 0);
        const float64 sc = (v_f32_max_b(a0, 0.0f) + v_f32_max_b(a1, 0.0f)
                          + v_f32_max_b(a2, 0.0f) + v_f32_max_b(a3, 0.0f)) * inv_sqrt128;
        if (j < 64) s_lo = v_f32_sel_eq_i32_b(i_lanes, j,      sc, s_lo);
        else        s_hi = v_f32_sel_eq_i32_b(i_lanes, j - 64, sc, s_hi);
    }
    ushort128 u = qsa_nonneg_bf16_to_u16_key(dm_f32_pair_to_bf16_linear(s_lo, s_hi));
    if (rem < 128) {
        u = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem, u, (ushort128)0u);
    }
    return u;
}
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float eps, int pos_start, int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 3;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 i_lanes = as_int64(u_lanes);
    (void)mode; (void)eps; (void)pos_start; (void)R_srf; (void)u_lanes; (void)i_lanes;

#if (Q4_QSA_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: qsa_qknorm_rope_kv (16 Q / 2 KV, D = 256, 64-dim NeoX partial RoPE) ----
        const int q_grp_major = (flags >> 2) & 1;
        const int max_pos = get_dim_size(in4, 1);

        // Cache q_norm_eff[256] and k_norm_eff[256] ONCE in VRF
        const float64 qw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in2);
        const float64 qw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in2);
        const float64 qw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in2);
        const float64 qw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in2);
        const float64 kw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in3);
        const float64 kw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in3);
        const float64 kw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in3);
        const float64 kw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in3);

        for (int r = start[1]; r < end[1]; ++r) {
            const int pos = pos_start + r;
            const float64_pair_t cs = qsa_load_rope64(in4, in5, pos, max_pos, i_lanes);
            const float64 cos64 = cs.v1, sin_s = cs.v2;

            // 1. Extract 16 interleaved [Q_h(256), Gate_h(256)] heads
#pragma nounroll
            for (int h = 0; h < 16; ++h) {
                const int q_col = h << 9;          // h * 512
                const int g_col = q_col + 256;
                const float128 ql0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col,       r, 0, 0, 0}, in0), SW_LINEAR);
                const float128 ql1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col + 128, r, 0, 0, 0}, in0), SW_LINEAR);
                const qsa_bf128_pair_t qo = qsa_norm_rope_d256(
                    ql0.v1, ql0.v2, ql1.v1, ql1.v2, qw0, qw1, qw2, qw3, cos64, sin_s, eps);
                if (q_grp_major) {
                    v_bf16_st_tnsr((int5){0,   h & 7, r, h >> 3, 0}, out0, qo.lo);
                    v_bf16_st_tnsr((int5){128, h & 7, r, h >> 3, 0}, out0, qo.hi);
                } else {
                    v_bf16_st_tnsr((int5){0,   h, r, 0, 0}, out0, qo.lo);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, out0, qo.hi);
                }
                // Copy Gate_h(256) contiguously into gate_out [4096, R]
                const int go_col = h << 8;
                v_bf16_st_tnsr((int5){go_col,       r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){g_col,       r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){go_col + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){g_col + 128, r, 0, 0, 0}, in0));
            }

            // 2. K-Norm + 64-dim NeoX RoPE & KV Scatter for 2 KV heads at slot = pos
#pragma nounroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k_col = kh << 8;
                const int v_col = 512 + k_col;
                const float128 kl0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col,       r, 0, 0, 0}, in1), SW_LINEAR);
                const float128 kl1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col + 128, r, 0, 0, 0}, in1), SW_LINEAR);
                const qsa_bf128_pair_t ko = qsa_norm_rope_d256(
                    kl0.v1, kl0.v2, kl1.v1, kl1.v2, kw0, kw1, kw2, kw3, cos64, sin_s, eps);
                v_bf16_st_tnsr((int5){0,   pos, kh, 0, 0}, out2, ko.lo);
                v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, out2, ko.hi);
                v_bf16_st_tnsr((int5){0,   pos, kh, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){v_col,       r, 0, 0, 0}, in1));
                v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){v_col + 128, r, 0, 0, 0}, in1));
            }
        }
        return;
    }
#endif

#if (Q4_QSA_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: qsa_idx_q_and_kblock (4x128 q_idx + 4-token non-overlapping K-block compressor) ----
        const int R = (R_srf > 0) ? R_srf : get_dim_size(in0, 1);
        const int max_pos = get_dim_size(in4, 1);
        const float64 qw0 = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in1);
        const float64 qw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in1);
        const float64 kw0 = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
        const float64 kw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);

        for (int r = start[1]; r < end[1]; ++r) {
            const int pos = pos_start + r;
            const float64_pair_t cs = qsa_load_rope64(in4, in5, pos, max_pos, i_lanes);
            const float64 cos64 = cs.v1, sin_s = cs.v2;

            // 1. q_idx_out [128, 4, R] BF16 (norm + 64-dim NeoX partial RoPE at pos)
#pragma nounroll
            for (int h = 0; h < 4; ++h) {
                const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in0), SW_LINEAR);
                v_bf16_st_tnsr((int5){0, h, r, 0, 0}, out0,
                               qsa_norm_rope_d128(qf.v1, qf.v2, qw0, qw1, cos64, sin_s, eps));
            }

            // 2. Complete 4-token compression block g = pos >> 2 whenever (pos & 3) == 3
            if ((pos & 3) == 3) {
                const int g = pos >> 2;
                const int base_p = g << 2;
                float64 sum0 = 0.0f, sum1 = 0.0f;
#pragma nounroll
                for (int m = 0; m < 4; ++m) {
                    const int gp = base_p + m;
                    const bfloat128 kb = (gp < pos_start)
                        ? v_bf16_ld_tnsr_b((int5){0,   m,              0, 0, 0}, in3)
                        : v_bf16_ld_tnsr_b((int5){512, gp - pos_start, 0, 0, 0}, in0);
                    const float128 kf = convert_bfloat128_to_float128(kb, SW_LINEAR);
                    sum0 += kf.v1;
                    sum1 += kf.v2;
                }
                // FP32 mean -> BF16 -> idx_k_norm -> BF16 -> 64-dim NeoX RoPE at pos = 4*g
                const float64 m0 = dm_bf16_round64(sum0 * 0.25f);
                const float64 m1 = dm_bf16_round64(sum1 * 0.25f);
                const float64_pair_t cb = qsa_load_rope64(in4, in5, base_p, max_pos, i_lanes);
                v_bf16_st_tnsr((int5){0, g, 0, 0, 0}, out1,
                               qsa_norm_rope_d128(m0, m1, kw0, kw1, cb.v1, cb.v2, eps));
            }

            // 3. Final row updates k_tail_out [128, 3] for (pos_start + R) % 4 remainder
            if (r == R - 1) {
                const int end_pos = pos_start + R;
                const int rem = end_pos & 3;
                const int tail_base = end_pos - rem;
#pragma nounroll
                for (int m = 0; m < rem; ++m) {
                    const int gp = tail_base + m;
                    const bfloat128 kb = (gp < pos_start)
                        ? v_bf16_ld_tnsr_b((int5){0,   m,              0, 0, 0}, in3)
                        : v_bf16_ld_tnsr_b((int5){512, gp - pos_start, 0, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){0, m, 0, 0, 0}, out2, kb);
                }
            }
        }
        return;
    }
#endif

#if (Q4_QSA_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: qsa_score_and_topk (2-tile SW_L0CS ingest + 8-unrolled Radix-2 + hardware ST_TNSR_SQZ!) ----
        const int precomp_dots = (flags >> 2) & 1;
        const int sub_mode     = (flags >> 3) & 3;  // 0=fused VLM (<=32768 blks), 1=score->HBM, 2=topk<-HBM
        const float inv_sqrt128 = 0.08838834764831845f;

        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
        const bool128 p_ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
        const bool128 p_ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
        const bool128 p_ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
        const bool128 p_ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
        const uchar256 sh_r2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
        const uchar256 sh_r4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 sh_r8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 sh_r16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 z16 = (ushort128)0u;
        const float64 zf = 0.0f;
        int sqz_id = 0;

        for (int r = start[1]; r < end[1]; ++r) {
            const int pos = pos_start + r;
            const int n_vis = (pos + 1) >> 2;
            const int tail_start = n_vis << 2;
            const int tail_cnt = (pos + 1) & 3;
            const int n_sel = (n_vis < 512) ? n_vis : 512;
            const int total_att = (n_sel << 2) + tail_cnt;

            if (sub_mode != 1) {
                int64 tm = (int64)n_sel;
                tm = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)tail_start, tm);
                tm = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)tail_cnt,   tm);
                tm = v_i32_sel_eq_i32_b(i_lanes, 3, (int64)total_att,  tm);
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, tm, 3, 0);

                // Fast dense path when n_vis <= 512: all blocks [0..n_vis-1] selected!
                if (n_vis <= 512) {
#pragma nounroll
                    for (int k = 0; k < 8; ++k) {
                        const int64 idx = i_lanes + (k << 6);
                        const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                        v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
                    }
                    continue;
                }
            }

            const int tiles = (n_vis + 127) >> 7;
            const int eff_tiles = (sub_mode == 0 && tiles > QSA_VLM_TILES) ? QSA_VLM_TILES : tiles;
            const int eff_n_vis = (n_vis < (eff_tiles << 7)) ? n_vis : (eff_tiles << 7);
            const int full_tiles = eff_n_vis >> 7;
            const int rem = eff_n_vis & 127;
            const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
            const int use_vlm = (sub_mode == 0) || (sub_mode == 2 && tiles <= QSA_VLM_TILES);

            // ---- Stage 1: Score ingest (or HBM U16 cache) + Fused Top-Bits Radix Count ----
            short128 f1a = 0, f2a = 0, f3a = 0;
            short128 f1b = 0, f2b = 0, f3b = 0;

            if (sub_mode == 0 || sub_mode == 1) {
                const int s_full = (sub_mode == 1) ? (n_vis >> 7) : full_tiles;
                const int s_tot  = (sub_mode == 1) ? tiles : eff_tiles;
                const ushort128 tr1_13 = (ushort128)0xa000u;
                const ushort128 tr2_13 = (ushort128)0xc000u;
                const ushort128 tr3_13 = (ushort128)0xe000u;

                if (precomp_dots) {
                    // 2-tile unrolled SW_L0CS HBM streaming of dots [L_blk, 4, R] F32 (8+ loads in flight, 0 shuffles!)
                    int t = 0;
#pragma loop_unroll(1)
                    for (; t + 1 < s_full; t += 2) {
                        const int g0 = t << 7;
                        const float64 d0a = v_f32_ld_tnsr_b((int5){g0,       0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d0b = v_f32_ld_tnsr_b((int5){g0 + 64,  0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d0c = v_f32_ld_tnsr_b((int5){g0 + 128, 0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d0d = v_f32_ld_tnsr_b((int5){g0 + 192, 0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d1a = v_f32_ld_tnsr_b((int5){g0,       1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d1b = v_f32_ld_tnsr_b((int5){g0 + 64,  1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d1c = v_f32_ld_tnsr_b((int5){g0 + 128, 1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d1d = v_f32_ld_tnsr_b((int5){g0 + 192, 1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        float64 s0_lo = v_f32_max_b(d0a, 0.0f) + v_f32_max_b(d1a, 0.0f);
                        float64 s0_hi = v_f32_max_b(d0b, 0.0f) + v_f32_max_b(d1b, 0.0f);
                        float64 s1_lo = v_f32_max_b(d0c, 0.0f) + v_f32_max_b(d1c, 0.0f);
                        float64 s1_hi = v_f32_max_b(d0d, 0.0f) + v_f32_max_b(d1d, 0.0f);
                        const float64 d2a = v_f32_ld_tnsr_b((int5){g0,       2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d2b = v_f32_ld_tnsr_b((int5){g0 + 64,  2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d2c = v_f32_ld_tnsr_b((int5){g0 + 128, 2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d2d = v_f32_ld_tnsr_b((int5){g0 + 192, 2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d3a = v_f32_ld_tnsr_b((int5){g0,       3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d3b = v_f32_ld_tnsr_b((int5){g0 + 64,  3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d3c = v_f32_ld_tnsr_b((int5){g0 + 128, 3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        const float64 d3d = v_f32_ld_tnsr_b((int5){g0 + 192, 3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
                        s0_lo += v_f32_max_b(d2a, 0.0f) + v_f32_max_b(d3a, 0.0f);
                        s0_hi += v_f32_max_b(d2b, 0.0f) + v_f32_max_b(d3b, 0.0f);
                        s1_lo += v_f32_max_b(d2c, 0.0f) + v_f32_max_b(d3c, 0.0f);
                        s1_hi += v_f32_max_b(d2d, 0.0f) + v_f32_max_b(d3d, 0.0f);
                        const float128 sc0 = v_f32_mul_x2_svv_b(inv_sqrt128, s0_lo, s0_hi);
                        const float128 sc1 = v_f32_mul_x2_svv_b(inv_sqrt128, s1_lo, s1_hi);
                        bfloat128 bf0, bf1;
                        QSA_F32_PAIR2_TO_BF16_LINEAR(sc0.v1, sc0.v2, sc1.v1, sc1.v2, bf0, bf1);
                        const ushort128 u0 = qsa_nonneg_bf16_to_u16_key(bf0);
                        const ushort128 u1 = qsa_nonneg_bf16_to_u16_key(bf1);
                        if (sub_mode == 1) {
                            v_u16_st_tnsr((int5){g0,       r, 0, 0, 0}, out2, u0);
                            v_u16_st_tnsr((int5){g0 + 128, r, 0, 0, 0}, out2, u1);
                        } else {
                            qsa_kbuf[t + 0] = u0;
                            qsa_kbuf[t + 1] = u1;
                            f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_13), 0);
                            f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_13), 0);
                            f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_13), 0);
                            f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_13), 0);
                            f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_13), 0);
                            f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_13), 0);
                        }
                    }
#pragma loop_unroll(1)
                    for (; t < s_tot; ++t) {
                        const ushort128 u = qsa_score_tile_dots(r, t << 7, n_vis, in0, lane_u16);
                        if (sub_mode == 1) {
                            v_u16_st_tnsr((int5){t << 7, r, 0, 0, 0}, out2, u);
                        } else {
                            qsa_kbuf[t] = u;
                            bool128 p1 = v_u16_cmp_geq_b(u, tr1_13);
                            bool128 p2 = v_u16_cmp_geq_b(u, tr2_13);
                            bool128 p3 = v_u16_cmp_geq_b(u, tr3_13);
                            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
                            f1a = v_i16_add_vb(f1a, 1, 0, f1a, p1, 0);
                            f2a = v_i16_add_vb(f2a, 1, 0, f2a, p2, 0);
                            f3a = v_i16_add_vb(f3a, 1, 0, f3a, p3, 0);
                        }
                    }
                } else {
                    const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){0, 0, r, 0, 0}, in0);
                    const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){0, 1, r, 0, 0}, in0);
                    const bfloat128 q2 = v_bf16_ld_tnsr_b((int5){0, 2, r, 0, 0}, in0);
                    const bfloat128 q3 = v_bf16_ld_tnsr_b((int5){0, 3, r, 0, 0}, in0);
#pragma nounroll
                    for (int t = 0; t < s_tot; ++t) {
                        const ushort128 u = qsa_score_tile_bf16(
                            t << 7, n_vis, in1, q0, q1, q2, q3, i_lanes, lane_u16, m4, m2, m1);
                        if (sub_mode == 1) {
                            v_u16_st_tnsr((int5){t << 7, r, 0, 0, 0}, out2, u);
                        } else {
                            qsa_kbuf[t] = u;
                            bool128 p1 = v_u16_cmp_geq_b(u, tr1_13);
                            bool128 p2 = v_u16_cmp_geq_b(u, tr2_13);
                            bool128 p3 = v_u16_cmp_geq_b(u, tr3_13);
                            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
                            f1a = v_i16_add_vb(f1a, 1, 0, f1a, p1, 0);
                            f2a = v_i16_add_vb(f2a, 1, 0, f2a, p2, 0);
                            f3a = v_i16_add_vb(f3a, 1, 0, f3a, p3, 0);
                        }
                    }
                }
                if (sub_mode == 1) continue;
            } else if (use_vlm) {
                // sub_mode == 2 with <= 32,768 blocks: cache scores_u16_in ONCE into 64 KiB VLM + fuse shift=14!
                const ushort128 tr1_14 = (ushort128)0x4000u;
                const ushort128 tr2_14 = (ushort128)0x8000u;
                const ushort128 tr3_14 = (ushort128)0xc000u;
#pragma loop_unroll(1)
                for (int t = 0; t < eff_tiles; ++t) {
                    const ushort128 b = v_u16_ld_tnsr_b((int5){t << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                    qsa_kbuf[t] = b;
                    bool128 p1 = v_u16_cmp_geq_b(b, tr1_14);
                    bool128 p2 = v_u16_cmp_geq_b(b, tr2_14);
                    bool128 p3 = v_u16_cmp_geq_b(b, tr3_14);
                    if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
                    f1a = v_i16_add_vb(f1a, 1, 0, f1a, p1, 0);
                    f2a = v_i16_add_vb(f2a, 1, 0, f2a, p2, 0);
                    f3a = v_i16_add_vb(f3a, 1, 0, f3a, p3, 0);
                }
            }

            // ---- Stage 2: Exact 512th-Largest Threshold Search ----
            uint64 threshold = 0;
            if (use_vlm) {
                const int128 w1 = convert_short128_to_int128(f1a + f1b, 0);
                const int128 w2 = convert_short128_to_int128(f2a + f2b, 0);
                const int128 w3 = convert_short128_to_int128(f3a + f3b, 0);
                int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
                QSA_SUM_BCAST3(s1, s2, s3, m4, m2, m1);

                int top_bit;
                if (sub_mode == 0) {
                    // Valid ReLU scores are always >= 0x8000u (bit 15 == 1) and bits 14..13 were fused above!
                    threshold = (uint64)0x8000u;
                    threshold = v_u32_sel_geq_i32_b(s1, 512, (uint64)0xa000u, threshold);
                    threshold = v_u32_sel_geq_i32_b(s2, 512, (uint64)0xc000u, threshold);
                    threshold = v_u32_sel_geq_i32_b(s3, 512, (uint64)0xe000u, threshold);
                    top_bit = 12;
                } else {
                    threshold = v_u32_sel_geq_i32_b(s1, 512, (uint64)0x4000u, threshold);
                    threshold = v_u32_sel_geq_i32_b(s2, 512, (uint64)0x8000u, threshold);
                    threshold = v_u32_sel_geq_i32_b(s3, 512, (uint64)0xc000u, threshold);
                    top_bit = 13;
                }

                // 8-tile unrolled 4-accumulator Radix-2 in VLM (2.0 VPU cycles/tile — 32% fewer ops than Radix-4!)
#pragma loop_unroll(1)
                for (int bit = top_bit; bit >= 0; --bit) {
                    const uint64 cand = threshold | ((uint64)1u << bit);
                    const ushort128 tr = qsa_bcast_u16(cand);
                    short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    int tile = 0;
#pragma loop_unroll(1)
                    for (; tile + 7 < full_tiles; tile += 8) {
                        const ushort128 k0 = qsa_kbuf[tile + 0];
                        const ushort128 k1 = qsa_kbuf[tile + 1];
                        const ushort128 k2 = qsa_kbuf[tile + 2];
                        const ushort128 k3 = qsa_kbuf[tile + 3];
                        c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, tr), 0);
                        c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, tr), 0);
                        c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, tr), 0);
                        c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, tr), 0);
                        const ushort128 k4 = qsa_kbuf[tile + 4];
                        const ushort128 k5 = qsa_kbuf[tile + 5];
                        const ushort128 k6 = qsa_kbuf[tile + 6];
                        const ushort128 k7 = qsa_kbuf[tile + 7];
                        c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k4, tr), 0);
                        c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k5, tr), 0);
                        c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k6, tr), 0);
                        c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k7, tr), 0);
                    }
#pragma loop_unroll(1)
                    for (; tile < full_tiles; ++tile) {
                        c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa_kbuf[tile], tr), 0);
                    }
                    if (rem) {
                        c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa_kbuf[full_tiles], tr) & rem_ok, 0);
                    }
                    const int64 cnt = qsa_sum16((c0 + c1) + (c2 + c3), m4, m2, m1);
                    threshold = v_u32_sel_geq_i32_b(cnt, 512, cand, threshold);
                }
            } else {
                // > 131K context HBM streaming (sub_mode == 2, tiles > 256): compact Radix-4 (HBM-BW bound!)
#pragma loop_unroll(1)
                for (int shift = 14; shift >= 0; shift -= 2) {
                    const uint64 t1_32 = threshold | ((uint64)1u << shift);
                    const uint64 t2_32 = threshold | ((uint64)2u << shift);
                    const uint64 t3_32 = threshold | ((uint64)3u << shift);
                    const ushort128 tr1 = qsa_bcast_u16(t1_32);
                    const ushort128 tr2 = qsa_bcast_u16(t2_32);
                    const ushort128 tr3 = qsa_bcast_u16(t3_32);
                    short128 c1a = 0, c2a = 0, c3a = 0;
#pragma loop_unroll(1)
                    for (int tile = 0; tile < eff_tiles; ++tile) {
                        const ushort128 k = v_u16_ld_tnsr_b((int5){tile << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                        bool128 p1 = v_u16_cmp_geq_b(k, tr1);
                        bool128 p2 = v_u16_cmp_geq_b(k, tr2);
                        bool128 p3 = v_u16_cmp_geq_b(k, tr3);
                        if (tile == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
                        c1a = v_i16_add_vb(c1a, 1, 0, c1a, p1, 0);
                        c2a = v_i16_add_vb(c2a, 1, 0, c2a, p2, 0);
                        c3a = v_i16_add_vb(c3a, 1, 0, c3a, p3, 0);
                    }
                    threshold = v_u32_sel_geq_i32_b(qsa_sum16(c1a, m4, m2, m1), 512, t1_32, threshold);
                    threshold = v_u32_sel_geq_i32_b(qsa_sum16(c2a, m4, m2, m1), 512, t2_32, threshold);
                    threshold = v_u32_sel_geq_i32_b(qsa_sum16(c3a, m4, m2, m1), 512, t3_32, threshold);
                }
            }

            // ---- Stage 3a: 4-unrolled count of strictly-greater blocks -> exact rem_eq = 512 - n_gt ----
            const ushort128 th16 = qsa_bcast_u16(threshold);
            short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            int ct = 0;
            if (use_vlm) {
#pragma loop_unroll(1)
                for (; ct + 3 < full_tiles; ct += 4) {
                    g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa_kbuf[ct + 0], th16), 0);
                    g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(qsa_kbuf[ct + 1], th16), 0);
                    g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(qsa_kbuf[ct + 2], th16), 0);
                    g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(qsa_kbuf[ct + 3], th16), 0);
                }
#pragma loop_unroll(1)
                for (; ct < full_tiles; ++ct) {
                    g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa_kbuf[ct], th16), 0);
                }
                if (rem) {
                    g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa_kbuf[full_tiles], th16) & rem_ok, 0);
                }
            } else {
#pragma loop_unroll(1)
                for (; ct < eff_tiles; ++ct) {
                    const ushort128 k = v_u16_ld_tnsr_b((int5){ct << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                    bool128 pg = v_u16_cmp_grt_b(k, th16);
                    if (ct == full_tiles) pg &= rem_ok;
                    g0 = v_i16_add_vb(g0, 1, 0, g0, pg, 0);
                }
            }
            const int64 gt_sum = qsa_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
            const uint64 rem_eq_32 = (uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0);
            ushort128 rem_eq_v = qsa_bcast_u16(rem_eq_32);

            // ---- Stage 3b: Unified 2-tile interleaved exact tie-break + Hardware ST_TNSR_SQZ! ----
            const int cid = sqz_id++ & 3;
            const int5 dst_c = (int5){0, r, 0, 0, 0};
            QSA_SQZ_RESET(cid);
#pragma loop_unroll(1)
            for (int et = 0; et < eff_tiles; et += 2) {
                const ushort128 kva = use_vlm
                    ? qsa_kbuf[et]
                    : v_u16_ld_tnsr_b((int5){et << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                bool128 igta = v_u16_cmp_grt_b(kva, th16);
                bool128 ieqa = v_u16_cmp_eq_b(kva, th16);
                bool128 igtb = (bool128)0;
                bool128 ieqb = (bool128)0;
                if (et + 1 < full_tiles) {
                    const ushort128 kvb = use_vlm
                        ? qsa_kbuf[et + 1]
                        : v_u16_ld_tnsr_b((int5){(et + 1) << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                    igtb = v_u16_cmp_grt_b(kvb, th16);
                    ieqb = v_u16_cmp_eq_b(kvb, th16);
                } else {
                    if (et == full_tiles) {
                        igta &= rem_ok;
                        ieqa &= rem_ok;
                    } else if (et + 1 < eff_tiles) {
                        const ushort128 kvb = use_vlm
                            ? qsa_kbuf[et + 1]
                            : v_u16_ld_tnsr_b((int5){(et + 1) << 7, r, 0, 0, 0}, in2, SW_L0CS, z16, 1, 0);
                        igtb = v_u16_cmp_grt_b(kvb, th16) & rem_ok;
                        ieqb = v_u16_cmp_eq_b(kvb, th16) & rem_ok;
                    }
                }
                bool128 tka, tkb;
                QSA_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const short128 m16a = v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0);
                const short128 m16b = v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0);
                const int128 m32a = convert_short128_to_int128(m16a, SW_LINEAR);
                const int128 m32b = convert_short128_to_int128(m16b, SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m32a.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m32a.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&m32b.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&m32b.v2), (char256)0);
                const int base = et << 7;
                QSA_SQZ_ST4(cid, dst_c, out0,
                            i_lanes + base,       b0,
                            i_lanes + base + 64,  b1,
                            i_lanes + base + 128, b2,
                            i_lanes + base + 192, b3);
            }
            QSA_SQZ_FLUSH(cid, dst_c, out0);
        }
        return;
    }
#endif
}
