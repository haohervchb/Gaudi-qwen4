// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL 2-Level Coarse-to-Fine 500K QSA Indexer Kernels (`Mode::COARSE_2L`, 100% On-Chip SRAM!)
//   - S = 16 blocks/superblock -> 131,072 blocks (524,288 tokens) = 8,192 superblocks (`k_super` = 2 MiB)!
//   - Supports BOTH M = 1,024 (16,384 fine blocks, 98.7-99.9% Top-8 recall) AND M = 512 (8,192 fine blocks, ~3.4-3.8 us/tok!)
//   - L1-I$-co-resident 2-stage exact fine Top-512 (`OP 4` ~10 KiB + `OP 6` ~17 KiB = ~27 KiB < 32 KiB L1-I$ -> 0 I$ thrash!):
//       * OP 4 samples 16 strided vectors -> 1-pass streaming Filter-SQZ -> s_surv[4096, sub_rows] (~900-1,250 survivors!).
//       * OP 6 runs unified 100%-exact 15-bit Radix-2 + C2_EXACT_TAKE2 on ~8-11 survivor vectors (with exact fallback!).
//
// OPs (-DQSA5C_OP):
//   0 = qsa500k_kblk_pool16      : Mean-pool k_blk[128, Nb] -> k_super[128, N_sb] BF16
//   1 = qsa500k_coarse_reduce64  : Fast BF16-acc reduce s_coarse[Nt_c, 4, Rq] -> s_sb_key[Nt_c, n_grp]
//   2 = qsa500k_coarse_top1024   : Forced sinks [0..3] + local tail + Exact Radix-2 Top-M (M in {512, 1024}) -> s_sb_ids[M, n_grp]
//   3 = qsa500k_gather_fine16    : P5 2-stage pipelined gather M superblocks (16*M fine blocks) HBM -> SRAM s_k_fine
//   4 = qsa500k_fine_top512_remap: Compact L1-I$ Strided-Sample Filter-SQZ -> s_surv[4096, sub_rows] + s_surv_cnt
//   5 = qsa500k_c2l_finalize     : 24-TPC aligned 256B burst copy s_tmp_tb[512, Rq] -> PCIe tb + tm!
//   6 = qsa500k_fine_surv_top512 : Compact L1-I$ Unified Exact Top-512 on ~8-11 survivor vectors (with exact fallback) -> s_tmp_tb!
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef QSA5C_OP
#define QSA5C_OP 0
#endif

#if (QSA5C_OP == 2 || QSA5C_OP == 4 || QSA5C_OP == 6)
static inline int64 c2_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}
static inline int64 c2_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 w = convert_short128_to_int128(v, 0);
    return c2_sum_i32(w.v1 + w.v2, m4, m2, m1);
}
static inline ushort128 c2_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}
static inline void __attribute__((unused)) c2_sqz_drain4(void) {
    int drain = 0;
#pragma nounroll
    for (int sp = 0; sp < 48; ++sp) {
        drain ^= s_i32_mov_sqz_lo(0) ^ s_i32_mov_sqz_lo(1)
               ^ s_i32_mov_sqz_lo(2) ^ s_i32_mov_sqz_lo(3);
    }
    if (drain == 0x7fffffff) (void)s_i32_mov_sqz_lo(0);
}
static inline void __attribute__((unused)) c2_sqz_reset4(int cb) {
    if      (cb == 0) reset_sqz_cntr(0, 0);
    else if (cb == 1) reset_sqz_cntr(1, 0);
    else if (cb == 2) reset_sqz_cntr(2, 0);
    else              reset_sqz_cntr(3, 0);
}
static inline void __attribute__((unused)) c2_sqz_emit4(
    int cb, int5 dst_c, tensor out_t,
    int64 v0, bool256 b0, int64 v1, bool256 b1, int64 v2, bool256 b2, int64 v3, bool256 b3)
{
    if (cb == 0) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v3, 0, b3, 0);
    } else if (cb == 1) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v3, 0, b3, 0);
    } else if (cb == 2) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v3, 0, b3, 0);
    } else {
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v3, 0, b3, 0);
    }
}
static inline void __attribute__((unused)) c2_sqz_flush4(int cb, int5 dst_c, tensor out_t) {
    if      (cb == 0) v_i32_st_tnsr_sqz(dst_c, out_t, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 1) v_i32_st_tnsr_sqz(dst_c, out_t, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 2) v_i32_st_tnsr_sqz(dst_c, out_t, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
    else              v_i32_st_tnsr_sqz(dst_c, out_t, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
}

#define C2_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(*((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define C2_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define C2_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do { \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0); \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0); \
    ushort128 psa_ = eqca_, psb_ = eqcb_; \
    psa_ = v_u16_add_vb(psa_, C2_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0); \
    psb_ = v_u16_add_vb(psb_, C2_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0); \
    psa_ = v_u16_add_vb(psa_, C2_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0); \
    psb_ = v_u16_add_vb(psb_, C2_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0); \
    psa_ = v_u16_add_vb(psa_, C2_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0); \
    psb_ = v_u16_add_vb(psb_, C2_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0); \
    psa_ = v_u16_add_vb(psa_, C2_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0); \
    psb_ = v_u16_add_vb(psb_, C2_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0); \
    const ushort128 gtota_ = C2_SHUF_U16(psa_, sh_bcast15), gtotb_ = C2_SHUF_U16(psb_, sh_bcast15); \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1); psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1); \
    ushort128 dgta_ = gtota_ + gswa_, dgtb_ = gtotb_ + gswb_; \
    dgta_ += C2_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); dgtb_ += C2_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgta_ += C2_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); dgtb_ += C2_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    psa_ += C2_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); psb_ += C2_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseqa_ = psa_ - eqca_, pseqb_ = psb_ - eqcb_; \
    const ushort128 toteqa_ = C2_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    const ushort128 toteqb_ = C2_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16); \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16); \
} while (0)
#endif

// =============================================================================
// OP 0: qsa500k_kblk_pool16 — Mean-pool k_blk[128, Nb] BF16 -> k_super[128, N_sb] BF16
// =============================================================================
#if (QSA5C_OP == 0)
void main(tensor in0, tensor out0, int nb_blocks) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int sb_lo = start[1];
    const int sb_hi = end[1];
    if (sb_lo >= sb_hi) return;

    const float64 z0 = 0.0f;
    const float64 inv16 = (float64)0.0625f;

#pragma nounroll
    for (int sb = sb_lo; sb < sb_hi; ++sb) {
        const int b0 = sb << 4;
        if (b0 + 16 <= nb_blocks) {
            float128 acc = {z0, z0};
#pragma nounroll
            for (int k = 0; k < 16; k += 4) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, b0 + k + 0, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, b0 + k + 1, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, b0 + k + 2, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, b0 + k + 3, 0, 0, 0}, in0, SW_L0CS);
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v2);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v3);
                acc = v_f32_add_x2_b(acc, f0.v1 + f1.v1, f0.v2 + f1.v2);
                acc = v_f32_add_x2_b(acc, f2.v1 + f3.v1, f2.v2 + f3.v2);
            }
            const float128 avg = v_f32_mul_x2_b(acc, inv16, inv16);
            v_bf16_st_tnsr((int5){0, sb, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(avg));
        } else if (b0 < nb_blocks) {
            const int cnt = nb_blocks - b0;
            float128 acc = {z0, z0};
#pragma nounroll
            for (int k = 0; k < cnt; ++k) {
                const bfloat128 v = v_bf16_ld_tnsr_b((int5){0, b0 + k, 0, 0, 0}, in0, SW_L0CS);
                const float64_pair_t f = v_convert_bf16_to_f32_all_b(v);
                acc = v_f32_add_x2_b(acc, f.v1, f.v2);
            }
            const float64 invc = (float64)(1.0f / (float)cnt);
            const float128 avg = v_f32_mul_x2_b(acc, invc, invc);
            v_bf16_st_tnsr((int5){0, sb, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(avg));
        } else {
            v_bf16_st_tnsr((int5){0, sb, 0, 0, 0}, out0, (bfloat128)0);
        }
    }
}

// =============================================================================
// OP 1: qsa500k_coarse_reduce64 — Fast 2x-Unrolled BF16-Acc Reduce s_coarse[Nt_c, 4, Rq] -> s_sb_key[Nt_c, n_grp]
// =============================================================================
#elif (QSA5C_OP == 1)
void main(tensor in0, tensor out0, int qgrp) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int t_lo = start[1];
    const int t_hi = end[1];
    if (t_lo >= t_hi) return;

    const int nt_c   = get_dim_size(in0, 0);
    const int n_v128 = nt_c >> 7;
    const bfloat128 z_bf  = (bfloat128)0;
    const float64 z0      = 0.0f;
    const float64 k_invq  = (float64)(1.0f / (float)qgrp);
    const float64 k_wmax  = (float64)0.25f;

#pragma nounroll
    for (int t = t_lo; t < t_hi; ++t) {
        const int g   = t / n_v128;
        const int v   = t - g * n_v128;
        const int col = v << 7;
        const int r0  = g * qgrp;

        int5 c0 = {col, 0, r0, 0, 0};
        int5 c1 = {col, 1, r0, 0, 0};
        int5 c2 = {col, 2, r0, 0, 0};
        int5 c3 = {col, 3, r0, 0, 0};

        float128  sum_p  = {z0, z0};
        bfloat128 max_bf = z_bf;

#pragma loop_unroll(1)
        for (int q8 = 0; q8 < qgrp; q8 += 8) {
            bfloat128 s8a = z_bf, s8b = z_bf;
#pragma loop_unroll(1)
            for (int k = 0; k < 8; k += 2) {
                const int ra = r0 + q8 + k;
                const int rb = ra + 1;
                c0[2] = ra; c1[2] = ra; c2[2] = ra; c3[2] = ra;
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf);
                c0[2] = rb; c1[2] = rb; c2[2] = rb; c3[2] = rb;
                const bfloat128 b0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf);
                const bfloat128 b1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf);
                const bfloat128 b2 = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf);
                const bfloat128 b3 = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf);
                const bfloat128 sca = v_bf16_add_b(v_bf16_add_b(a0, a1), v_bf16_add_b(a2, a3));
                const bfloat128 scb = v_bf16_add_b(v_bf16_add_b(b0, b1), v_bf16_add_b(b2, b3));
                s8a    = v_bf16_add_b(s8a, sca);
                s8b    = v_bf16_add_b(s8b, scb);
                max_bf = v_bf16_max_b(max_bf, v_bf16_max_b(sca, scb));
            }
            const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_add_b(s8a, s8b));
            sum_p = v_f32_add_x2_b(sum_p, fa.v1, fa.v2);
        }

        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(max_bf);
        const float128 mean_p = v_f32_mul_x2_b(sum_p, k_invq, k_invq);
        const float128 hyb    = v_f32_mac_x2_b((float128){mf.v1, mf.v2}, k_wmax, k_wmax, mean_p, 0);
        v_bf16_st_tnsr((int5){col, g, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(hyb));
    }
}

// =============================================================================
// OP 2: qsa500k_coarse_top1024 — Exact 100%-Vector Radix-2 Top-M superblocks (M = get_dim_size(out0, 0) in {512, 1024}!)
// =============================================================================
#elif (QSA5C_OP == 2)
__local__ ushort128 c2_sbk[64]; // 16 KiB VLM (up to Nt_c = 8192 superblocks = 524,288 tokens!)

void main(tensor in0, tensor out0, int pos_start, int nb_blocks, int qgrp) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int nt_c    = get_dim_size(in0, 0);
    const int m_super = get_dim_size(out0, 0);  // 512 or 1024
    const int loc_cnt = 32; // pin 4 sinks [0..3] + 32 local superblocks (2,048 tokens) -> +32 dynamic slots for M=1024!

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 lane_1b = read_lane_id_1b_b();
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
    const ushort128 z16   = (ushort128)0u;
    const ushort128 k_sign = (ushort128)(unsigned short)0x8000u;
    const ushort128 k_max  = (ushort128)(unsigned short)0xffffu;
    const ushort128 tr1_13 = (ushort128)(unsigned short)0xa000u;
    const ushort128 tr2_13 = (ushort128)(unsigned short)0xc000u;
    const ushort128 tr3_13 = (ushort128)(unsigned short)0xe000u;

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int max_pos_g = pos_start + g * qgrp + (qgrp - 1);
        int max_vis_blk = (max_pos_g + 1) >> 2;
        if (max_vis_blk > nb_blocks) max_vis_blk = nb_blocks;
        int n_vis_sb = (max_vis_blk + 15) >> 4;
        if (n_vis_sb > nt_c) n_vis_sb = nt_c;

        if (n_vis_sb <= m_super) {
            const int n_k64 = m_super >> 6;
#pragma nounroll
            for (int k = 0; k < n_k64; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis_sb, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, g, 0, 0, 0}, out0, v);
            }
            continue;
        }

        const int loc_lo_sb = (n_vis_sb > loc_cnt) ? (n_vis_sb - loc_cnt) : 0;
        const int n_v = (n_vis_sb + 127) >> 7;
        const ushort128 v_nvis = (ushort128)(unsigned short)n_vis_sb;
        const ushort128 v_loc  = (ushort128)(unsigned short)loc_lo_sb;

        short128 f1a = 0, f2a = 0, f3a = 0;
#pragma loop_unroll(1)
        for (int v = 0; v < n_v; ++v) {
            const int base = v << 7;
            const bfloat128 raw = v_bf16_ld_tnsr_b((int5){base, g, 0, 0, 0}, in0, SW_L0CS);
            ushort128 k = (*((const ushort128*)&raw)) | k_sign;
            k = v_u16_min_b(k, (ushort128)(unsigned short)0xfffeu);
            const ushort128 sb_id = lane_u16 + (unsigned short)base;
            const bool128 is_sink = v_u16_cmp_less_b(sb_id, (unsigned short)4u);
            const bool128 is_loc  = v_u16_cmp_geq_b(sb_id, v_loc);
            const bool128 is_vis  = v_u16_cmp_less_b(sb_id, v_nvis);
            k = v_u16_mov_vb(k_max, 0, k, is_sink | is_loc, 0);
            k = v_u16_mov_vb(k, 0, z16, is_vis, 0);
            c2_sbk[v] = k;
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(k, tr1_13), 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(k, tr2_13), 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(k, tr3_13), 0);
        }

        uint64 threshold = (uint64)0x8000u;
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f1a, m4, m2, m1), m_super, (uint64)0xa000u, threshold);
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f2a, m4, m2, m1), m_super, (uint64)0xc000u, threshold);
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f3a, m4, m2, m1), m_super, (uint64)0xe000u, threshold);

#pragma loop_unroll(1)
        for (int bit = 12; bit >= 0; --bit) {
            const uint64 cand = threshold | ((uint64)1u << bit);
            const ushort128 tr = c2_bcast_u16(cand);
            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int v = 0;
#pragma loop_unroll(1)
            for (; v + 7 < n_v; v += 8) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2_sbk[v + 0], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(c2_sbk[v + 1], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(c2_sbk[v + 2], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(c2_sbk[v + 3], tr), 0);
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2_sbk[v + 4], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(c2_sbk[v + 5], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(c2_sbk[v + 6], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(c2_sbk[v + 7], tr), 0);
            }
            for (; v < n_v; ++v) c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2_sbk[v], tr), 0);
            threshold = v_u32_sel_geq_i32_b(c2_sum16((c0 + c1) + (c2 + c3), m4, m2, m1), m_super, cand, threshold);
        }

        const ushort128 th16 = c2_bcast_u16(threshold);
        short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        int cv = 0;
#pragma loop_unroll(1)
        for (; cv + 3 < n_v; cv += 4) {
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(c2_sbk[cv + 0], th16), 0);
            g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(c2_sbk[cv + 1], th16), 0);
            g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(c2_sbk[cv + 2], th16), 0);
            g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(c2_sbk[cv + 3], th16), 0);
        }
        for (; cv < n_v; ++cv) g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(c2_sbk[cv], th16), 0);
        const int64 gt_sum = c2_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
        ushort128 rem_eq_v = c2_bcast_u16((uint64)v_i32_max_b((int64)m_super - gt_sum, (int64)0));

        if (g > start[1]) c2_sqz_drain4();
        const int5 dst_c = (int5){0, g, 0, 0, 0};
        reset_sqz_cntr(0, 0);

        const int n_p2 = n_v & ~1;
#pragma loop_unroll(1)
        for (int v = 0; v < n_p2; v += 2) {
            const ushort128 kva = c2_sbk[v];
            const ushort128 kvb = c2_sbk[v + 1];
            const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            const bool128 igtb = v_u16_cmp_grt_b(kvb, th16), ieqb = v_u16_cmp_eq_b(kvb, th16);
            bool128 tka, tkb;
            C2_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
            const int64 gbase = (int64)(v << 7);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 0,   0, b0, 0);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 64,  0, b1, 0);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 128, 0, b2, 0);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 192, 0, b3, 0);
        }
        if (n_p2 < n_v) {
            const ushort128 kva = c2_sbk[n_p2];
            const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            bool128 tka, tkb;
            C2_EXACT_TAKE2(igta, ieqa, (bool128)0, (bool128)0, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const int64 gbase = (int64)(n_p2 << 7);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 0,  0, b0, 0);
            v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + gbase + 64, 0, b1, 0);
        }
        v_i32_st_tnsr_sqz(dst_c, out0, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
    }
}

// =============================================================================
// OP 3: qsa500k_gather_fine16 — P5 2-Stage Pipelined Gather M Superblocks (16*M Blocks) HBM -> SRAM
// =============================================================================
#elif (QSA5C_OP == 3)
void main(tensor in0, tensor in1, tensor out0, int grp_idx, int nb_blocks) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int si_lo = start[1];
    const int si_hi = end[1];
    if (si_lo >= si_hi) return;

    cache_invalidate(SW_D);
    const bfloat128 z_bf = (bfloat128)0;

    int sb_cur = s_i32_ld_g((__global__ int*)gen_addr((int5){si_lo, grp_idx, 0, 0, 0}, in1));

#pragma nounroll
    for (int si = si_lo; si < si_hi; ++si) {
        const int sb_nxt = (si + 1 < si_hi)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){si + 1, grp_idx, 0, 0, 0}, in1))
            : -1;
        const int b0   = sb_cur << 4;
        const int dst0 = si << 4;

        if (sb_cur >= 0 && b0 + 16 <= nb_blocks) {
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, b0 + 0, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, b0 + 1, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, b0 + 2, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, b0 + 3, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 b4 = v_bf16_ld_tnsr_b((int5){0, b0 + 4, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 b5 = v_bf16_ld_tnsr_b((int5){0, b0 + 5, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 b6 = v_bf16_ld_tnsr_b((int5){0, b0 + 6, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 b7 = v_bf16_ld_tnsr_b((int5){0, b0 + 7, 0, 0, 0}, in0, SW_L0CS);
            v_bf16_st_tnsr((int5){0, dst0 + 0, 0, 0, 0}, out0, a0);
            v_bf16_st_tnsr((int5){0, dst0 + 1, 0, 0, 0}, out0, a1);
            v_bf16_st_tnsr((int5){0, dst0 + 2, 0, 0, 0}, out0, a2);
            v_bf16_st_tnsr((int5){0, dst0 + 3, 0, 0, 0}, out0, a3);
            a0 = v_bf16_ld_tnsr_b((int5){0, b0 + 8,  0, 0, 0}, in0, SW_L0CS);
            a1 = v_bf16_ld_tnsr_b((int5){0, b0 + 9,  0, 0, 0}, in0, SW_L0CS);
            a2 = v_bf16_ld_tnsr_b((int5){0, b0 + 10, 0, 0, 0}, in0, SW_L0CS);
            a3 = v_bf16_ld_tnsr_b((int5){0, b0 + 11, 0, 0, 0}, in0, SW_L0CS);
            v_bf16_st_tnsr((int5){0, dst0 + 4, 0, 0, 0}, out0, b4);
            v_bf16_st_tnsr((int5){0, dst0 + 5, 0, 0, 0}, out0, b5);
            v_bf16_st_tnsr((int5){0, dst0 + 6, 0, 0, 0}, out0, b6);
            v_bf16_st_tnsr((int5){0, dst0 + 7, 0, 0, 0}, out0, b7);
            b4 = v_bf16_ld_tnsr_b((int5){0, b0 + 12, 0, 0, 0}, in0, SW_L0CS);
            b5 = v_bf16_ld_tnsr_b((int5){0, b0 + 13, 0, 0, 0}, in0, SW_L0CS);
            b6 = v_bf16_ld_tnsr_b((int5){0, b0 + 14, 0, 0, 0}, in0, SW_L0CS);
            b7 = v_bf16_ld_tnsr_b((int5){0, b0 + 15, 0, 0, 0}, in0, SW_L0CS);
            v_bf16_st_tnsr((int5){0, dst0 + 8,  0, 0, 0}, out0, a0);
            v_bf16_st_tnsr((int5){0, dst0 + 9,  0, 0, 0}, out0, a1);
            v_bf16_st_tnsr((int5){0, dst0 + 10, 0, 0, 0}, out0, a2);
            v_bf16_st_tnsr((int5){0, dst0 + 11, 0, 0, 0}, out0, a3);
            v_bf16_st_tnsr((int5){0, dst0 + 12, 0, 0, 0}, out0, b4);
            v_bf16_st_tnsr((int5){0, dst0 + 13, 0, 0, 0}, out0, b5);
            v_bf16_st_tnsr((int5){0, dst0 + 14, 0, 0, 0}, out0, b6);
            v_bf16_st_tnsr((int5){0, dst0 + 15, 0, 0, 0}, out0, b7);
        } else {
#pragma nounroll
            for (int k = 0; k < 16; ++k) {
                const bfloat128 v = (sb_cur >= 0 && b0 + k < nb_blocks)
                    ? v_bf16_ld_tnsr_b((int5){0, b0 + k, 0, 0, 0}, in0, SW_L0CS)
                    : z_bf;
                v_bf16_st_tnsr((int5){0, dst0 + k, 0, 0, 0}, out0, v);
            }
        }
        sb_cur = sb_nxt;
    }
}

// =============================================================================
// OP 4: qsa500k_fine_top512_remap (Compact L1-I$ ~10 KiB Stage 4a: Strided-Sample Filter-SQZ -> s_surv!)
//   Supports ANY m_super = get_dim_size(in1, 0) in {512, 1024} and ANY sub_rows = get_dim_size(in0, 2) in {64, 128}!
// =============================================================================
#elif (QSA5C_OP == 4)
__local__ ushort128 c2_smp[16];  // 4 KiB VLM (2,048 sampled keys)
__local__ int64     c2_sb64[16]; // 4 KiB VLM (up to 1,024 pre-shifted sb << 4 superblock IDs)

void main(tensor in0, tensor in1, tensor out0, tensor out1, int pos_start, int grp_idx, int sub_row0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    cache_invalidate(SW_D);
    const int m_super   = get_dim_size(in1, 0); // 512 or 1024
    const int n_sb64    = m_super >> 6;         // 8 or 16
    const int bsearch_n = (m_super <= 512) ? 10 : 11; // guarantees lo == hi even at lo=0, hi=1!
    const int n_smp     = (m_super <= 512) ? 8 : 16;     // 1024 sample blks (M=512) or 2048 (M=1024)
    const int smp_off   = (m_super <= 512) ? 3 : 4;      // skips sink v=0!
    const int smp_rank  = (m_super <= 512) ? 112 : 128;  // ~900-1150 survivors, 0 underflows, 0 overflows!

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16 = read_lane_id_2b_b();
    const ushort128 z16      = (ushort128)0u;
    const bfloat128 z_bf     = (bfloat128)0;
    const ushort128 k_sign   = (ushort128)(unsigned short)0x8000u;
    const ushort128 tr1_13   = (ushort128)(unsigned short)0xa000u;
    const ushort128 tr2_13   = (ushort128)(unsigned short)0xc000u;
    const ushort128 tr3_13   = (ushort128)(unsigned short)0xe000u;

    const uint64   dg_id    = u_lanes >> 4;
    const uint64   sh0123_u = (dg_id        | 0x80u) * 0x01010101u;
    const uint64   sh4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 sh_0123  = *((const uchar256*)&sh0123_u);
    const uchar256 sh_4567  = *((const uchar256*)&sh4567_u);
    const bool64   is_g0_32 = v_u32_cmp_eq_b(u_lanes & 8u, 0u);
    const uint64   sub16_u  = u_lanes & 15u;

#pragma nounroll
    for (int k = 0; k < n_sb64; ++k) {
        c2_sb64[k] = v_i32_ld_tnsr_b((int5){k << 6, grp_idx, 0, 0, 0}, in1, SW_L0CS) << 4;
    }

    int sqz_bank = 0;

#pragma nounroll
    for (int ql = start[1]; ql < end[1]; ++ql) {
        const int r     = sub_row0 + ql;
        const int pos   = pos_start + r;
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= 512) {
            v_i32_st_tnsr_partial((int5){0, ql, 0, 0, 0}, out1, (int64)0, 1, 0);
            continue;
        }

        int lo = 0, hi = m_super;
#pragma nounroll
        for (int st = 0; st < bsearch_n; ++st) {
            const int mid = (lo + hi) >> 1;
            const int sb  = s_i32_ld_g((__global__ int*)gen_addr((int5){mid, grp_idx, 0, 0, 0}, in1));
            if (sb >= 0 && ((sb << 4) + 16) <= n_vis) lo = mid + 1;
            else                                      hi = mid;
        }
        int n_valid_fine = lo << 4;
        if (lo < m_super) {
            const int sb = s_i32_ld_g((__global__ int*)gen_addr((int5){lo, grp_idx, 0, 0, 0}, in1));
            if (sb >= 0 && (sb << 4) < n_vis) {
                int add = n_vis - (sb << 4);
                if (add > 16) add = 16;
                n_valid_fine += add;
            }
        }
        if (n_valid_fine > (m_super << 4)) n_valid_fine = m_super << 4;
        const int full_tiles = n_valid_fine >> 7;
        const int rem        = n_valid_fine & 127;
        const int eff_tiles  = (n_valid_fine + 127) >> 7;

        int5 c0 = {0, 0, ql, 0, 0};
        int5 c1 = {0, 1, ql, 0, 0};
        int5 c2 = {0, 2, ql, 0, 0};
        int5 c3 = {0, 3, ql, 0, 0};

        // Step 1: Strided 1/8 sample (8 vecs for M=512, 16 vecs for M=1024; skips sink v=0!) -> 13-bit floor tau16!
        uint64 th_s_v = (uint64)0x8000u;
        if (eff_tiles > 32) {
            short128 f1a = 0, f2a = 0, f3a = 0;
#pragma loop_unroll(1)
            for (int s = 0; s < n_smp; ++s) {
                const int v = (s << 3) + smp_off;
                ushort128 u = z16;
                if (v < eff_tiles) {
                    const int g0 = v << 7;
                    c0[0] = g0; c1[0] = g0; c2[0] = g0; c3[0] = g0;
                    const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf);
                    const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf);
                    const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf);
                    const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf);
                    const bfloat128 sa = v_bf16_add_b(v_bf16_add_b(a0, a1), v_bf16_add_b(a2, a3));
                    u = (*((const ushort128*)&sa)) | k_sign;
                    if (v == full_tiles && rem > 0)
                        u = v_u16_mov_vb(u, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);
                }
                c2_smp[s] = u;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u, tr1_13), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u, tr2_13), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u, tr3_13), 0);
            }
            th_s_v = v_u32_sel_geq_i32_b(c2_sum16(f1a, m4, m2, m1), smp_rank, (uint64)0xa000u, th_s_v);
            th_s_v = v_u32_sel_geq_i32_b(c2_sum16(f2a, m4, m2, m1), smp_rank, (uint64)0xc000u, th_s_v);
            th_s_v = v_u32_sel_geq_i32_b(c2_sum16(f3a, m4, m2, m1), smp_rank, (uint64)0xe000u, th_s_v);
#pragma loop_unroll(1)
            for (int bit = 12; bit >= 2; --bit) {
                const uint64 cand = th_s_v | ((uint64)1u << bit);
                const ushort128 tr = c2_bcast_u16(cand);
                short128 c0s = 0, c1s = 0, c2s = 0, c3s = 0;
#pragma loop_unroll(1)
                for (int s = 0; s < n_smp; s += 8) {
                    c0s = v_i16_add_vb(c0s, 1, 0, c0s, v_u16_cmp_geq_b(c2_smp[s + 0], tr), 0);
                    c1s = v_i16_add_vb(c1s, 1, 0, c1s, v_u16_cmp_geq_b(c2_smp[s + 1], tr), 0);
                    c2s = v_i16_add_vb(c2s, 1, 0, c2s, v_u16_cmp_geq_b(c2_smp[s + 2], tr), 0);
                    c3s = v_i16_add_vb(c3s, 1, 0, c3s, v_u16_cmp_geq_b(c2_smp[s + 3], tr), 0);
                    c0s = v_i16_add_vb(c0s, 1, 0, c0s, v_u16_cmp_geq_b(c2_smp[s + 4], tr), 0);
                    c1s = v_i16_add_vb(c1s, 1, 0, c1s, v_u16_cmp_geq_b(c2_smp[s + 5], tr), 0);
                    c2s = v_i16_add_vb(c2s, 1, 0, c2s, v_u16_cmp_geq_b(c2_smp[s + 6], tr), 0);
                    c3s = v_i16_add_vb(c3s, 1, 0, c3s, v_u16_cmp_geq_b(c2_smp[s + 7], tr), 0);
                }
                th_s_v = v_u32_sel_geq_i32_b(c2_sum16((c0s + c1s) + (c2s + c3s), m4, m2, m1), smp_rank, cand, th_s_v);
            }
        }
        const ushort128 tau16    = c2_bcast_u16(th_s_v);
        const ushort128 tau_hi16 = c2_bcast_u16(v_u32_min_b(th_s_v + 128u, (uint64)0xffffu));

        // Step 2: 2-Bank Ping-Pong Branchless Stream -> pack (key15<<17)|blk17 -> SQZ s_surv[4096, ql]!
        // Row i+2 reuses bank (i&1) >5,000 cycles after Row i flushed -> zero drain stalls, zero branches in hot loop!
        const int cb = (sqz_bank++) & 1;
        const int5 dst_surv = (int5){0, ql, 0, 0, 0};
        const int n_q4 = (full_tiles >> 1) & ~3;
        short128 cnt_a = 0, cnt_b = 0, hi_a = 0, hi_b = 0, drop_cnt = 0;

#define C2_FILT_HOT(BANK_ID) do { \
    reset_sqz_cntr((BANK_ID), 0); \
    _Pragma("loop_unroll(1)") \
    for (int k_ = 0; k_ < n_q4; k_ += 4) { \
        int64 sb_rot_ = c2_sb64[k_ >> 2]; \
        _Pragma("loop_unroll(1)") \
        for (int sub_ = 0; sub_ < 4; ++sub_) { \
            const int g0_ = (k_ + sub_) << 8; \
            c0[0] = g0_; c1[0] = g0_; c2[0] = g0_; c3[0] = g0_; \
            const bfloat128 a0_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf); \
            const bfloat128 a1_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf); \
            const bfloat128 a2_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf); \
            const bfloat128 a3_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf); \
            c0[0] = g0_ + 128; c1[0] = g0_ + 128; c2[0] = g0_ + 128; c3[0] = g0_ + 128; \
            const bfloat128 b0_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf); \
            const bfloat128 b1_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf); \
            const bfloat128 b2_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf); \
            const bfloat128 b3_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf); \
            const bfloat128 sa_ = v_bf16_add_b(v_bf16_add_b(a0_, a1_), v_bf16_add_b(a2_, a3_)); \
            const bfloat128 sb_ = v_bf16_add_b(v_bf16_add_b(b0_, b1_), v_bf16_add_b(b2_, b3_)); \
            const ushort128 u0_ = (*((const ushort128*)&sa_)) | k_sign; \
            const ushort128 u1_ = (*((const ushort128*)&sb_)) | k_sign; \
            const bool128 pa_ = v_u16_cmp_geq_b(u0_, tau16); \
            const bool128 pb_ = v_u16_cmp_geq_b(u1_, tau16); \
            const short128 ct_ = cnt_a + cnt_b; \
            const bool128 ok_e_ = v_i16_cmp_less_b(ct_, (short128)30); \
            const bool128 pa_e_ = pa_ & ok_e_; \
            const bool128 pb_e_ = pb_ & ok_e_; \
            drop_cnt = v_i16_add_vb(drop_cnt, 1, 0, drop_cnt, (pa_ | pb_) & v_i16_cmp_geq_b(ct_, (short128)30), 0); \
            cnt_a = v_i16_add_vb(cnt_a, 1, 0, cnt_a, pa_, 0); \
            cnt_b = v_i16_add_vb(cnt_b, 1, 0, cnt_b, pb_, 0); \
            hi_a  = v_i16_add_vb(hi_a,  1, 0, hi_a,  v_u16_cmp_geq_b(u0_, tau_hi16), 0); \
            hi_b  = v_i16_add_vb(hi_b,  1, 0, hi_b,  v_u16_cmp_geq_b(u1_, tau_hi16), 0); \
            const uint128 kua_ = convert_ushort128_to_uint128(v_u16_mov_vb(u0_, 0, z16, pa_e_, 0), SW_LINEAR); \
            const uint128 kub_ = convert_ushort128_to_uint128(v_u16_mov_vb(u1_, 0, z16, pb_e_, 0), SW_LINEAR); \
            const int64 m0_ = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kua_.v1, 0u), 0); \
            const int64 m1_ = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kua_.v2, 0u), 0); \
            const int64 m2_ = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kub_.v1, 0u), 0); \
            const int64 m3_ = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kub_.v2, 0u), 0); \
            const bool256 b0m_ = v_i8_cmp_neq_b(*((const char256*)&m0_), (char256)0); \
            const bool256 b1m_ = v_i8_cmp_neq_b(*((const char256*)&m1_), (char256)0); \
            const bool256 b2m_ = v_i8_cmp_neq_b(*((const char256*)&m2_), (char256)0); \
            const bool256 b3m_ = v_i8_cmp_neq_b(*((const char256*)&m3_), (char256)0); \
            const int64 w_   = v_i32_mov_dual_group_all_b(sb_rot_, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0); \
            const int64 wsw_ = v_i32_mov_group_b(w_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
            const int64 g0v_ = v_i32_mov_vb(w_,   0, wsw_, is_g0_32, 0); \
            const int64 g1v_ = v_i32_mov_vb(wsw_, 0, w_,   is_g0_32, 0); \
            const uint64 id0_ = (uint64)v_i32_shuffle_b(g0v_, sh_0123, 0, 0) | sub16_u; \
            const uint64 id1_ = (uint64)v_i32_shuffle_b(g0v_, sh_4567, 0, 0) | sub16_u; \
            const uint64 id2_ = (uint64)v_i32_shuffle_b(g1v_, sh_0123, 0, 0) | sub16_u; \
            const uint64 id3_ = (uint64)v_i32_shuffle_b(g1v_, sh_4567, 0, 0) | sub16_u; \
            v_i32_st_tnsr_sqz(dst_surv, out0, (BANK_ID), (int64)((kua_.v1 << 17) | id0_), 0, b0m_, 0); \
            v_i32_st_tnsr_sqz(dst_surv, out0, (BANK_ID), (int64)((kua_.v2 << 17) | id1_), 0, b1m_, 0); \
            v_i32_st_tnsr_sqz(dst_surv, out0, (BANK_ID), (int64)((kub_.v1 << 17) | id2_), 0, b2m_, 0); \
            v_i32_st_tnsr_sqz(dst_surv, out0, (BANK_ID), (int64)((kub_.v2 << 17) | id3_), 0, b3m_, 0); \
            sb_rot_ = v_i32_mov_dual_group_all_b(sb_rot_, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0); \
        } \
    } \
} while (0)

        if (cb == 0) { C2_FILT_HOT(0); }
        else         { C2_FILT_HOT(1); }
#undef C2_FILT_HOT

        if ((n_q4 << 1) < eff_tiles) {
            int64 sb_rot = c2_sb64[n_q4 >> 2];
#pragma loop_unroll(1)
            for (int t = n_q4 << 1; t < eff_tiles; t += 2) {
                const int g0 = t << 7;
                c0[0] = g0; c1[0] = g0; c2[0] = g0; c3[0] = g0;
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf);
                const bfloat128 sa = v_bf16_add_b(v_bf16_add_b(a0, a1), v_bf16_add_b(a2, a3));
                ushort128 u0 = (*((const ushort128*)&sa)) | k_sign;
                if (t == full_tiles && rem > 0)
                    u0 = v_u16_mov_vb(u0, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);

                ushort128 u1 = z16;
                if (t + 1 < eff_tiles) {
                    c0[0] = g0 + 128; c1[0] = g0 + 128; c2[0] = g0 + 128; c3[0] = g0 + 128;
                    const bfloat128 b0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), z_bf);
                    const bfloat128 b1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), z_bf);
                    const bfloat128 b2 = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), z_bf);
                    const bfloat128 b3 = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), z_bf);
                    const bfloat128 sb = v_bf16_add_b(v_bf16_add_b(b0, b1), v_bf16_add_b(b2, b3));
                    u1 = (*((const ushort128*)&sb)) | k_sign;
                    if (t + 1 == full_tiles && rem > 0)
                        u1 = v_u16_mov_vb(u1, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);
                }

                const bool128 pa = v_u16_cmp_geq_b(u0, tau16);
                const bool128 pb = v_u16_cmp_geq_b(u1, tau16);
                const short128 ct = cnt_a + cnt_b;
                const bool128 ok_e = v_i16_cmp_less_b(ct, (short128)30);
                const bool128 pa_e = pa & ok_e;
                const bool128 pb_e = pb & ok_e;
                drop_cnt = v_i16_add_vb(drop_cnt, 1, 0, drop_cnt, (pa | pb) & v_i16_cmp_geq_b(ct, (short128)30), 0);
                cnt_a = v_i16_add_vb(cnt_a, 1, 0, cnt_a, pa, 0);
                cnt_b = v_i16_add_vb(cnt_b, 1, 0, cnt_b, pb, 0);
                hi_a  = v_i16_add_vb(hi_a,  1, 0, hi_a,  v_u16_cmp_geq_b(u0, tau_hi16), 0);
                hi_b  = v_i16_add_vb(hi_b,  1, 0, hi_b,  v_u16_cmp_geq_b(u1, tau_hi16), 0);
                const uint128 kua = convert_ushort128_to_uint128(v_u16_mov_vb(u0, 0, z16, pa_e, 0), SW_LINEAR);
                const uint128 kub = convert_ushort128_to_uint128(v_u16_mov_vb(u1, 0, z16, pb_e, 0), SW_LINEAR);
                const int64 m0  = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kua.v1, 0u), 0);
                const int64 m1v = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kua.v2, 0u), 0);
                const int64 m2v = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kub.v1, 0u), 0);
                const int64 m3  = v_i32_mov_vb((int64)-1, 0, (int64)0, v_u32_cmp_neq_b(kub.v2, 0u), 0);
                const bool256 b0m = v_i8_cmp_neq_b(*((const char256*)&m0),  (char256)0);
                const bool256 b1m = v_i8_cmp_neq_b(*((const char256*)&m1v), (char256)0);
                const bool256 b2m = v_i8_cmp_neq_b(*((const char256*)&m2v), (char256)0);
                const bool256 b3m = v_i8_cmp_neq_b(*((const char256*)&m3),  (char256)0);
                const int64 w   = v_i32_mov_dual_group_all_b(sb_rot, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const int64 wsw = v_i32_mov_group_b(w, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const int64 g0v = v_i32_mov_vb(w,   0, wsw, is_g0_32, 0);
                const int64 g1v = v_i32_mov_vb(wsw, 0, w,   is_g0_32, 0);
                const uint64 id0 = (uint64)v_i32_shuffle_b(g0v, sh_0123, 0, 0) | sub16_u;
                const uint64 id1 = (uint64)v_i32_shuffle_b(g0v, sh_4567, 0, 0) | sub16_u;
                const uint64 id2 = (uint64)v_i32_shuffle_b(g1v, sh_0123, 0, 0) | sub16_u;
                const uint64 id3 = (uint64)v_i32_shuffle_b(g1v, sh_4567, 0, 0) | sub16_u;
                c2_sqz_emit4(cb, dst_surv, out0,
                             (int64)((kua.v1 << 17) | id0), b0m,
                             (int64)((kua.v2 << 17) | id1), b1m,
                             (int64)((kub.v1 << 17) | id2), b2m,
                             (int64)((kub.v2 << 17) | id3), b3m);
                sb_rot = v_i32_mov_dual_group_all_b(sb_rot, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
            }
        }
        c2_sqz_flush4(cb, dst_surv, out0);

        const int64 raw_surv = c2_sum16(cnt_a + cnt_b, m4, m2, m1);
        const int64 n_drop   = c2_sum16(drop_cnt, m4, m2, m1);
        int64 meta = v_i32_sel_neq_i32_b(n_drop, (int64)0, (int64)4097, raw_surv);
        meta = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)n_valid_fine, meta);
        meta = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)th_s_v,       meta);
        meta = v_i32_sel_eq_i32_b(i_lanes, 3, c2_sum16(hi_a + hi_b, m4, m2, m1), meta);
        v_i32_st_tnsr_partial((int5){0, ql, 0, 0, 0}, out1, meta, 3, 0);
    }
}

// =============================================================================
// OP 6: qsa500k_fine_surv_top512 (Compact L1-I$ ~17 KiB Stage 4b: Unified Fast + Exact Fallback -> s_tmp_tb!)
//   OP 4 (~11 KiB) + OP 6 (~17 KiB) = ~28 KiB < 32 KiB L1-I$ => ZERO instruction-cache thrashing across waves!
// =============================================================================
#elif (QSA5C_OP == 6)
__local__ ushort128 c2_fk[128];  // 32 KiB VLM (fast path [0..31]; fallback [0..127])
__local__ int64     c2_sb[64];   // 16 KiB VLM (fast path: survivor blk IDs; fallback: [0..15] sb64 << 4)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor out0, int pos_start, int grp_idx, int sub_row0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    cache_invalidate(SW_D);
    const int m_super = get_dim_size(in3, 0);
    const int n_sb64  = m_super >> 6;

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 lane_1b = read_lane_id_1b_b();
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
    const ushort128 z16    = (ushort128)0u;
    const bfloat128 z_bf   = (bfloat128)0;
    const ushort128 k_sign = (ushort128)(unsigned short)0x8000u;
    const ushort128 tr1_13 = (ushort128)(unsigned short)0xa000u;
    const ushort128 tr2_13 = (ushort128)(unsigned short)0xc000u;
    const ushort128 tr3_13 = (ushort128)(unsigned short)0xe000u;
    const int64     mask17 = (int64)0x1ffff;

    const uint64   dg_id    = u_lanes >> 4;
    const uint64   sh0123_u = (dg_id        | 0x80u) * 0x01010101u;
    const uint64   sh4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 sh_0123  = *((const uchar256*)&sh0123_u);
    const uchar256 sh_4567  = *((const uchar256*)&sh4567_u);
    const bool64   is_g0_32 = v_u32_cmp_eq_b(u_lanes & 8u, 0u);
    const int64    sub16    = i_lanes & 15;

    int sqz_bank = 0;

#pragma nounroll
    for (int ql = start[1]; ql < end[1]; ++ql) {
        const int r     = sub_row0 + ql;
        const int pos   = pos_start + r;
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= 512) continue;

        const int n_surv       = s_i32_ld_g((__global__ int*)gen_addr((int5){0, ql, 0, 0, 0}, in1));
        const int n_valid_fine = s_i32_ld_g((__global__ int*)gen_addr((int5){1, ql, 0, 0, 0}, in1));
        const int th_s_sc      = s_i32_ld_g((__global__ int*)gen_addr((int5){2, ql, 0, 0, 0}, in1));
        const int cnt_hi       = s_i32_ld_g((__global__ int*)gen_addr((int5){3, ql, 0, 0, 0}, in1));
        const int is_fast      = (n_surv >= 512 && n_surv <= 4000);
        const int is_narrow    = (is_fast && cnt_hi < 512 && th_s_sc >= 0x8000 && th_s_sc <= 0xff7f);

        const int p1_base  = is_narrow ? th_s_sc : 0x8000;
        const int p1_step  = is_narrow ? 32      : 0x2000;
        const ushort128 p1_t1 = (ushort128)(unsigned short)(p1_base + p1_step);
        const ushort128 p1_t2 = (ushort128)(unsigned short)(p1_base + (p1_step << 1));
        const ushort128 p1_t3 = (ushort128)(unsigned short)(p1_base + p1_step * 3);

        int eff_v = 0;
        short128 f1a = 0, f2a = 0, f3a = 0;

        if (is_fast) {
            const int full_v = n_surv >> 7;
            const int rem    = n_surv & 127;
            eff_v = (n_surv + 127) >> 7;
#pragma loop_unroll(1)
            for (int v = 0; v < eff_v; ++v) {
                const uint64 a0 = (uint64)v_i32_ld_tnsr_b((int5){(v << 7),      ql, 0, 0, 0}, in0, SW_L0CS);
                const uint64 a1 = (uint64)v_i32_ld_tnsr_b((int5){(v << 7) + 64, ql, 0, 0, 0}, in0, SW_L0CS);
                c2_sb[(v << 1) + 0] = (int64)a0 & mask17;
                c2_sb[(v << 1) + 1] = (int64)a1 & mask17;
                const uint128 ku = {(a0 >> 17) | (uint64)0x8000u, (a1 >> 17) | (uint64)0x8000u};
                ushort128 k = convert_uint128_to_ushort128(ku, SW_LINEAR);
                if (v == full_v && rem > 0)
                    k = v_u16_mov_vb(k, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);
                c2_fk[v] = k;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(k, p1_t1), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(k, p1_t2), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(k, p1_t3), 0);
            }
        } else {
            const int full_v = n_valid_fine >> 7;
            const int rem    = n_valid_fine & 127;
            eff_v = (n_valid_fine + 127) >> 7;
#pragma nounroll
            for (int k = 0; k < n_sb64; ++k)
                c2_sb[k] = v_i32_ld_tnsr_b((int5){k << 6, grp_idx, 0, 0, 0}, in3, SW_L0CS) << 4;
#pragma loop_unroll(1)
            for (int t = 0; t < eff_v; ++t) {
                const int g0 = t << 7;
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, 0, ql, 0, 0}, in2, SW_L0CS), z_bf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, 1, ql, 0, 0}, in2, SW_L0CS), z_bf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, 2, ql, 0, 0}, in2, SW_L0CS), z_bf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, 3, ql, 0, 0}, in2, SW_L0CS), z_bf);
                const bfloat128 sa = v_bf16_add_b(v_bf16_add_b(a0, a1), v_bf16_add_b(a2, a3));
                ushort128 u = (*((const ushort128*)&sa)) | k_sign;
                if (t == full_v && rem > 0)
                    u = v_u16_mov_vb(u, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);
                c2_fk[t] = u;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u, tr1_13), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u, tr2_13), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u, tr3_13), 0);
            }
        }

        // Unified Pass 2: 5-bit exact Radix-2 when th_s <= th16 < th_s + 128 (>99% of queries!), else 13-bit exact!
        uint64 threshold = (uint64)(unsigned int)p1_base;
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f1a, m4, m2, m1), 512, (uint64)(unsigned int)(p1_base + p1_step), threshold);
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f2a, m4, m2, m1), 512, (uint64)(unsigned int)(p1_base + (p1_step << 1)), threshold);
        threshold = v_u32_sel_geq_i32_b(c2_sum16(f3a, m4, m2, m1), 512, (uint64)(unsigned int)(p1_base + p1_step * 3), threshold);

        const int start_bit = is_narrow ? 4 : 12;
#pragma loop_unroll(1)
        for (int bit = start_bit; bit >= 0; --bit) {
            const uint64 cand = threshold + ((uint64)1u << bit);
            const ushort128 tr = c2_bcast_u16(cand);
            short128 c0s = 0, c1s = 0, c2s = 0, c3s = 0;
            int v = 0;
#pragma loop_unroll(1)
            for (; v + 3 < eff_v; v += 4) {
                c0s = v_i16_add_vb(c0s, 1, 0, c0s, v_u16_cmp_geq_b(c2_fk[v + 0], tr), 0);
                c1s = v_i16_add_vb(c1s, 1, 0, c1s, v_u16_cmp_geq_b(c2_fk[v + 1], tr), 0);
                c2s = v_i16_add_vb(c2s, 1, 0, c2s, v_u16_cmp_geq_b(c2_fk[v + 2], tr), 0);
                c3s = v_i16_add_vb(c3s, 1, 0, c3s, v_u16_cmp_geq_b(c2_fk[v + 3], tr), 0);
            }
            for (; v < eff_v; ++v) c0s = v_i16_add_vb(c0s, 1, 0, c0s, v_u16_cmp_geq_b(c2_fk[v], tr), 0);
            threshold = v_u32_sel_geq_i32_b(c2_sum16((c0s + c1s) + (c2s + c3s), m4, m2, m1), 512, cand, threshold);
        }

        const ushort128 th16 = c2_bcast_u16(threshold);
        short128 g0s = 0, g1s = 0, g2s = 0, g3s = 0;
        int cv = 0;
#pragma loop_unroll(1)
        for (; cv + 3 < eff_v; cv += 4) {
            g0s = v_i16_add_vb(g0s, 1, 0, g0s, v_u16_cmp_grt_b(c2_fk[cv + 0], th16), 0);
            g1s = v_i16_add_vb(g1s, 1, 0, g1s, v_u16_cmp_grt_b(c2_fk[cv + 1], th16), 0);
            g2s = v_i16_add_vb(g2s, 1, 0, g2s, v_u16_cmp_grt_b(c2_fk[cv + 2], th16), 0);
            g3s = v_i16_add_vb(g3s, 1, 0, g3s, v_u16_cmp_grt_b(c2_fk[cv + 3], th16), 0);
        }
        for (; cv < eff_v; ++cv) g0s = v_i16_add_vb(g0s, 1, 0, g0s, v_u16_cmp_grt_b(c2_fk[cv], th16), 0);
        const int64 gt_sum = c2_sum16((g0s + g1s) + (g2s + g3s), m4, m2, m1);
        ushort128 rem_eq_v = c2_bcast_u16((uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0));

        // Pass 3: 2-Bank Ping-Pong Branchless Fast Path -> s_tmp_tb[0..511, r] (0 drain stalls, 0 cb/is_fast branches!)
        const int cb = (sqz_bank++) & 1;
        const int5 dst_sram = (int5){0, r, 0, 0, 0};

        if (is_fast) {
#define C2_P3_FAST(BANK_ID) do { \
    reset_sqz_cntr((BANK_ID), 0); \
    _Pragma("loop_unroll(1)") \
    for (int v = 0; v < eff_v; v += 2) { \
        const ushort128 kva = c2_fk[v]; \
        const ushort128 kvb = (v + 1 < eff_v) ? c2_fk[v + 1] : z16; \
        const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16); \
        const bool128 igtb = (v + 1 < eff_v) ? v_u16_cmp_grt_b(kvb, th16) : (bool128)0; \
        const bool128 ieqb = (v + 1 < eff_v) ? v_u16_cmp_eq_b(kvb, th16)  : (bool128)0; \
        bool128 tka, tkb; \
        C2_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb); \
        const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR); \
        const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR); \
        const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0); \
        const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0); \
        const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0); \
        const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0); \
        v_i32_st_tnsr_sqz(dst_sram, out0, (BANK_ID), c2_sb[(v << 1) + 0], 0, b0, 0); \
        v_i32_st_tnsr_sqz(dst_sram, out0, (BANK_ID), c2_sb[(v << 1) + 1], 0, b1, 0); \
        v_i32_st_tnsr_sqz(dst_sram, out0, (BANK_ID), (v + 1 < eff_v) ? c2_sb[(v << 1) + 2] : (int64)0, 0, b2, 0); \
        v_i32_st_tnsr_sqz(dst_sram, out0, (BANK_ID), (v + 1 < eff_v) ? c2_sb[(v << 1) + 3] : (int64)0, 0, b3, 0); \
    } \
    v_i32_st_tnsr_sqz(dst_sram, out0, (BANK_ID), (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)
            if (cb == 0) { C2_P3_FAST(0); }
            else         { C2_P3_FAST(1); }
#undef C2_P3_FAST
        } else {
            c2_sqz_reset4(cb);
            int64 sb_rot = c2_sb[0];
#pragma loop_unroll(1)
            for (int v = 0; v < eff_v; v += 2) {
                if ((v & 7) == 0) sb_rot = c2_sb[v >> 3];
                const ushort128 kva = c2_fk[v];
                const ushort128 kvb = (v + 1 < eff_v) ? c2_fk[v + 1] : z16;
                const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
                const bool128 igtb = (v + 1 < eff_v) ? v_u16_cmp_grt_b(kvb, th16) : (bool128)0;
                const bool128 ieqb = (v + 1 < eff_v) ? v_u16_cmp_eq_b(kvb, th16)  : (bool128)0;
                bool128 tka, tkb;
                C2_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
                const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
                const int64 w   = v_i32_mov_dual_group_all_b(sb_rot, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const int64 wsw = v_i32_mov_group_b(w, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const int64 g0v = v_i32_mov_vb(w,   0, wsw, is_g0_32, 0);
                const int64 g1v = v_i32_mov_vb(wsw, 0, w,   is_g0_32, 0);
                const int64 p0  = v_i32_shuffle_b(g0v, sh_0123, 0, 0) | sub16;
                const int64 p1  = v_i32_shuffle_b(g0v, sh_4567, 0, 0) | sub16;
                const int64 p2  = v_i32_shuffle_b(g1v, sh_0123, 0, 0) | sub16;
                const int64 p3  = v_i32_shuffle_b(g1v, sh_4567, 0, 0) | sub16;
                c2_sqz_emit4(cb, dst_sram, out0, p0, b0, p1, b1, p2, b2, p3, b3);
                sb_rot = v_i32_mov_dual_group_all_b(sb_rot, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, 0);
            }
            c2_sqz_flush4(cb, dst_sram, out0);
        }
    }
}

// =============================================================================
// OP 5: qsa500k_c2l_finalize — 24-TPC Aligned 256B Burst Copy s_tmp_tb[512, Rq] -> PCIe tb + tm!
// =============================================================================
#elif (QSA5C_OP == 5)
void main(tensor in0, tensor out0, tensor out1, int pos_start) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 i_lanes = as_int64(read_lane_id_4b_b());

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos        = pos_start + r;
        const int n_vis      = (pos + 1) >> 2;
        const int tail_start = n_vis << 2;
        const int tail_cnt   = (pos + 1) & 3;
        const int n_sel      = (n_vis < 512) ? n_vis : 512;
        const int total_att  = (n_sel << 2) + tail_cnt;

        if (n_vis <= 512) {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
        } else {
            const int64 w0 = v_i32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w1 = v_i32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w2 = v_i32_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w3 = v_i32_ld_tnsr_b((int5){192, r, 0, 0, 0}, in0, SW_L0CS);
            v_i32_st_tnsr((int5){0,   r, 0, 0, 0}, out0, w0);
            v_i32_st_tnsr((int5){64,  r, 0, 0, 0}, out0, w1);
            v_i32_st_tnsr((int5){128, r, 0, 0, 0}, out0, w2);
            v_i32_st_tnsr((int5){192, r, 0, 0, 0}, out0, w3);
            const int64 w4 = v_i32_ld_tnsr_b((int5){256, r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w5 = v_i32_ld_tnsr_b((int5){320, r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w6 = v_i32_ld_tnsr_b((int5){384, r, 0, 0, 0}, in0, SW_L0CS);
            const int64 w7 = v_i32_ld_tnsr_b((int5){448, r, 0, 0, 0}, in0, SW_L0CS);
            v_i32_st_tnsr((int5){256, r, 0, 0, 0}, out0, w4);
            v_i32_st_tnsr((int5){320, r, 0, 0, 0}, out0, w5);
            v_i32_st_tnsr((int5){384, r, 0, 0, 0}, out0, w6);
            v_i32_st_tnsr((int5){448, r, 0, 0, 0}, out0, w7);
        }

        int64 tm = (int64)n_sel;
        tm = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)tail_start, tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)tail_cnt,   tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 3, (int64)total_att,  tm);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, tm, 3, 0);
    }
}
#endif
