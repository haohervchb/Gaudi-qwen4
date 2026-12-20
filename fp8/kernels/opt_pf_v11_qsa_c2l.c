// SPDX-License-Identifier: Apache-2.0
// Prefill v11 Direct-SCAL Gaudi2 TPC-C Kernels:
//   100%-SRAM 2-Level Coarse-to-Fine FP8 500K QSA Indexer (`opt_pf_v11_qsa_c2l_*.o`).
//
// Compile-time split (-DQ4C2L_OP=0..5) so every ELF stays tiny (<< 32 KiB L1I, 0 UND):
//   OP=0: opt_pf_v11_qsa_c2l_pool16.o   — Mean-pool FP8 comp_k_f8[256, NB/2] -> k_super_f8[256, W_c/2] (S=16)
//   OP=1: opt_pf_v11_qsa_c2l_creduce.o  — Reduce FP8-ReLU s_coarse[W_c, 4, Bq_c] -> s_sb_key[W_c, n_cgrp] BF16
//   OP=2: opt_pf_v11_qsa_c2l_ctop.o     — 4 sinks + 40 local tail + Exact Radix-2 Top-M_super -> s_sb_ids[M_super, n_cgrp]
//   OP=3: opt_pf_v11_qsa_c2l_gather16.o — 2-stage pipelined 256B burst gather M_super superblocks HBM -> SRAM s_kfine
//   OP=4: opt_pf_v11_qsa_c2l_tilemax.o  — Reduce Fine FP8-ReLU s_fdots[M_fine, 4, qgrp] -> d_tile_sc[M_fine, n_groups]
//   OP=5: opt_pf_v11_qsa_c2l_select.o   — 100%-VLM Exact Top-K_rem + Global Remap + Local Tail -> Stage-2B metadata!
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4C2L_OP
#define Q4C2L_OP 0
#endif

// =============================================================================
// OP 0: Mean-pool FP8 comp_k_f8 [256, comp_cap/2] -> k_super_f8 [256, W_c/2]
//   2 blocks (128B each) = 1 256B row -> 1 superblock (16 blocks) = 8 x 256B loads!
//   Grid: dim 1 = p in [0 .. W_c / 2) -> each item produces 2 superblocks (256B store!).
// =============================================================================
#if (Q4C2L_OP == 0)

#define C2L_WM_A (SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3)
#define C2L_WM_B (SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3)

static inline minifloat256 c2l_pair_to_f8_clr(bfloat128 b0, bfloat128 b1,
                                              uchar256 shuf_a, uchar256 shuf_b, bool256 pred_m) {
    const minifloat256 t0 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){b0, b1}, SW_CLIP_FP);
    const uchar256 c0 = v_u8_sel_eq_u8_b(*((const uchar256*)&t0), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&t0));
    uchar256 v0u = v_u8_shuffle_b(c0, shuf_a, 0, c0);
    v0u = v_u8_shuffle_vb(c0, shuf_b, 0, v0u, pred_m, 0);
    const minifloat256 v0  = *((const minifloat256*)&v0u);
    const minifloat256 sw0 = v_f8_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, v0);
    const minifloat256 n0  = v_f8_mov_dual_group_all_b(v0,  DM_ALL_MASK, 0, 2, 1, 3, C2L_WM_A, v0);
    return v_f8_mov_dual_group_all_b(sw0, DM_ALL_MASK, 1, 3, 0, 2, C2L_WM_B, n0);
}

static inline bfloat128 c2l_pool16_one(tensor comp_k_f8, int sb, int nb_blocks, bfloat128 zbf, bf16 inv16) {
    const int b0 = sb << 4;
    if (b0 >= nb_blocks) return zbf;
    const int r0 = sb << 3;
    bfloat128 acc0 = zbf, acc1 = zbf;
    if (b0 + 16 <= nb_blocks) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 8; k += 2) {
            const bfloat256 b0v = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){0, r0 + k + 0, 0, 0, 0}, comp_k_f8, SW_L0CS), SW_LINEAR);
            const bfloat256 b1v = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){0, r0 + k + 1, 0, 0, 0}, comp_k_f8, SW_L0CS), SW_LINEAR);
            acc0 += b0v.v1 + b0v.v2;
            acc1 += b1v.v1 + b1v.v2;
        }
        return v_bf16_mul_b(acc0 + acc1, inv16);
    } else {
        const int cnt = nb_blocks - b0;
        const int full_pairs = cnt >> 1;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < full_pairs; ++k) {
            const bfloat256 bv = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){0, r0 + k, 0, 0, 0}, comp_k_f8, SW_L0CS), SW_LINEAR);
            acc0 += bv.v1 + bv.v2;
        }
        if ((cnt & 1) != 0) {
            const bfloat256 bv = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){0, r0 + full_pairs, 0, 0, 0}, comp_k_f8, SW_L0CS), SW_LINEAR);
            acc0 += bv.v1;
        }
        const bf16 invc = (bf16)(1.0f / (float)cnt);
        return v_bf16_mul_b(acc0, invc);
    }
}

void main(tensor comp_k_f8, tensor k_super_f8, int nb_blocks) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uchar256 lid1   = read_lane_id_1b_b();
    const uchar256 jj     = lid1 & (uchar256)63;
    const uchar256 gg     = jj >> 5;
    const uchar256 hh     = (jj >> 4) & (uchar256)1;
    const uchar256 i2     = (jj & (uchar256)15) << 1;
    const uchar256 shuf_a = (uchar256)0x80 | (gg << 5) | i2 | hh;
    const uchar256 shuf_b = (uchar256)0x80 | (((uchar256)1 ^ gg) << 5) | i2 | ((uchar256)1 ^ hh);
    const bool256  pred_m = v_u8_cmp_eq_b(gg ^ hh, (uchar256)1);
    const bfloat128 zbf   = (bfloat128)0;
    const bf16     inv16  = (bf16)0.0625f;

    #pragma clang loop unroll(disable)
    for (int p = start[1]; p < end[1]; ++p) {
        const bfloat128 bf0 = c2l_pool16_one(comp_k_f8, (p << 1) + 0, nb_blocks, zbf, inv16);
        const bfloat128 bf1 = c2l_pool16_one(comp_k_f8, (p << 1) + 1, nb_blocks, zbf, inv16);
        const minifloat256 out_f8 = c2l_pair_to_f8_clr(bf0, bf1, shuf_a, shuf_b, pred_m);
        v_f8_st_tnsr((int5){0, p, 0, 0, 0}, k_super_f8, out_f8);
    }
}

// =============================================================================
// OP 1: Ultra-Fast 4-Query Unrolled Pure-BF16 Max Reduce s_coarse[W_c, 4, Bq_c] -> s_sb_key[W_c, n_cgrp] BF16
//   Caches valid query count per coarse group u (eliminates redundant scalar HBM loads!) and runs at VPU peak!
//   Grid: dim 1 = idx in [0 .. (Bq_c / qgrp) * (W_c / 256)).
// =============================================================================
#elif (Q4C2L_OP == 1)

void main(tensor s_coarse, tensor positions, tensor s_sb_key,
          int cgrp_off, int qgrp, int sub_g, int pre_relu) {
    cache_invalidate(SW_D);
    (void)sub_g;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W_c    = get_dim_size(s_coarse, 0);
    const int nb_grp = W_c >> 8;

    const minifloat256 zf8 = (minifloat256)0;
    const bfloat128    zbf = (bfloat128)0;

    int u = 0, bg = start[1];
    #pragma clang loop unroll(disable)
    while (bg >= nb_grp) { bg -= nb_grp; ++u; }

    int cached_u = -1;
    int valid_cnt = 0;

    #pragma clang loop unroll(disable)
    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int cg   = cgrp_off + u;
        const int b0_l = bg << 8;
        const int r_cg = u * qgrp;

        if (u != cached_u) {
            cached_u = u;
            // Prefix valid scan: in prefill chunks, valid positions are always a prefix [0..valid_cnt)!
            const int p_last = s_i32_ld_g((__global__ int*)gen_addr((int5){r_cg + qgrp - 1, 0, 0, 0, 0}, positions));
            if (p_last >= 0) {
                valid_cnt = qgrp;
            } else {
                int lo = 0, hi = qgrp;
                #pragma clang loop unroll(disable)
                for (int st = 0; st < 11; ++st) {
                    if (lo >= hi) break;
                    const int mid = (lo + hi) >> 1;
                    const int p   = s_i32_ld_g((__global__ int*)gen_addr((int5){r_cg + mid, 0, 0, 0, 0}, positions));
                    if (p >= 0) lo = mid + 1;
                    else        hi = mid;
                }
                valid_cnt = lo;
            }
        }

        bfloat128 m_lo = zbf, m_hi = zbf;
        if (valid_cnt > 0) {
            const int n4 = valid_cnt & ~3;
            if (pre_relu != 0) {
                bfloat128 m_lo2 = zbf, m_hi2 = zbf;
                int5 c0a = {b0_l, 0, r_cg + 0, 0, 0}, c1a = {b0_l, 1, r_cg + 0, 0, 0};
                int5 c2a = {b0_l, 2, r_cg + 0, 0, 0}, c3a = {b0_l, 3, r_cg + 0, 0, 0};
                int5 c0b = {b0_l, 0, r_cg + 1, 0, 0}, c1b = {b0_l, 1, r_cg + 1, 0, 0};
                int5 c2b = {b0_l, 2, r_cg + 1, 0, 0}, c3b = {b0_l, 3, r_cg + 1, 0, 0};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < n4; k += 4) {
                    const bfloat256 a0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, s_coarse), SW_LINEAR); c0a[2] += 2;
                    const bfloat256 a1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, s_coarse), SW_LINEAR); c1a[2] += 2;
                    const bfloat256 a2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, s_coarse), SW_LINEAR); c2a[2] += 2;
                    const bfloat256 a3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, s_coarse), SW_LINEAR); c3a[2] += 2;
                    const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, s_coarse), SW_LINEAR); c0b[2] += 2;
                    const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, s_coarse), SW_LINEAR); c1b[2] += 2;
                    const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, s_coarse), SW_LINEAR); c2b[2] += 2;
                    const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, s_coarse), SW_LINEAR); c3b[2] += 2;
                    m_lo  = v_bf16_max_b(m_lo,  (a0.v1 + a1.v1) + (a2.v1 + a3.v1));
                    m_hi  = v_bf16_max_b(m_hi,  (a0.v2 + a1.v2) + (a2.v2 + a3.v2));
                    m_lo2 = v_bf16_max_b(m_lo2, (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1));
                    m_hi2 = v_bf16_max_b(m_hi2, (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2));

                    const bfloat256 d0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, s_coarse), SW_LINEAR); c0a[2] += 2;
                    const bfloat256 d1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, s_coarse), SW_LINEAR); c1a[2] += 2;
                    const bfloat256 d2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, s_coarse), SW_LINEAR); c2a[2] += 2;
                    const bfloat256 d3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, s_coarse), SW_LINEAR); c3a[2] += 2;
                    const bfloat256 e0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, s_coarse), SW_LINEAR); c0b[2] += 2;
                    const bfloat256 e1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, s_coarse), SW_LINEAR); c1b[2] += 2;
                    const bfloat256 e2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, s_coarse), SW_LINEAR); c2b[2] += 2;
                    const bfloat256 e3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, s_coarse), SW_LINEAR); c3b[2] += 2;
                    m_lo  = v_bf16_max_b(m_lo,  (d0.v1 + d1.v1) + (d2.v1 + d3.v1));
                    m_hi  = v_bf16_max_b(m_hi,  (d0.v2 + d1.v2) + (d2.v2 + d3.v2));
                    m_lo2 = v_bf16_max_b(m_lo2, (e0v.v1 + e1v.v1) + (e2v.v1 + e3v.v1));
                    m_hi2 = v_bf16_max_b(m_hi2, (e0v.v2 + e1v.v2) + (e2v.v2 + e3v.v2));
                }
                m_lo = v_bf16_max_b(m_lo, m_lo2);
                m_hi = v_bf16_max_b(m_hi, m_hi2);
                #pragma clang loop unroll(disable)
                for (int k = n4; k < valid_cnt; ++k) {
                    const int r = r_cg + k;
                    const bfloat256 b0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, s_coarse), SW_LINEAR);
                    const bfloat256 b1 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, s_coarse), SW_LINEAR);
                    const bfloat256 b2 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, s_coarse), SW_LINEAR);
                    const bfloat256 b3 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, s_coarse), SW_LINEAR);
                    m_lo = v_bf16_max_b(m_lo, (b0.v1 + b1.v1) + (b2.v1 + b3.v1));
                    m_hi = v_bf16_max_b(m_hi, (b0.v2 + b1.v2) + (b2.v2 + b3.v2));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < valid_cnt; ++k) {
                    const int r = r_cg + k;
                    const bfloat256 b0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, s_coarse), zf8), SW_LINEAR);
                    const bfloat256 b1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, s_coarse), zf8), SW_LINEAR);
                    const bfloat256 b2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, s_coarse), zf8), SW_LINEAR);
                    const bfloat256 b3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, s_coarse), zf8), SW_LINEAR);
                    m_lo = v_bf16_max_b(m_lo, (b0.v1 + b1.v1) + (b2.v1 + b3.v1));
                    m_hi = v_bf16_max_b(m_hi, (b0.v2 + b1.v2) + (b2.v2 + b3.v2));
                }
            }
        }

        v_bf16_st_tnsr((int5){b0_l +   0, cg, 0, 0, 0}, s_sb_key, m_lo);
        v_bf16_st_tnsr((int5){b0_l + 128, cg, 0, 0, 0}, s_sb_key, m_hi);

        if (++bg == nb_grp) { bg = 0; ++u; }
    }
}

// =============================================================================
// OP 2: Exact 100%-VLM Radix-2 Top-M_super -> strictly ascending s_sb_ids[M_super, n_cgrp]
//   Pins 4 sinks [0..3] + loc_cnt local tail superblocks; handles W_c up to 16,384 (1M ctx)!
//   Grid: dim 1 = cg in [0 .. n_cgrp).
// =============================================================================
#elif (Q4C2L_OP == 2)

__local__ ushort128 c2l_sbk[128];  // 32 KiB VLM (up to 16,384 superblocks = 1M ctx!)

static inline int64 c2l_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}
static inline int64 c2l_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 w = convert_short128_to_int128(v, 0);
    return c2l_sum_i32(w.v1 + w.v2, m4, m2, m1);
}
static inline ushort128 c2l_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

#define C2L_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(*((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define C2L_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define C2L_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do { \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0); \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0); \
    ushort128 psa_ = eqca_, psb_ = eqcb_; \
    psa_ = v_u16_add_vb(psa_, C2L_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0); \
    psb_ = v_u16_add_vb(psb_, C2L_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0); \
    psa_ = v_u16_add_vb(psa_, C2L_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0); \
    psb_ = v_u16_add_vb(psb_, C2L_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0); \
    psa_ = v_u16_add_vb(psa_, C2L_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0); \
    psb_ = v_u16_add_vb(psb_, C2L_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0); \
    psa_ = v_u16_add_vb(psa_, C2L_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0); \
    psb_ = v_u16_add_vb(psb_, C2L_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0); \
    const ushort128 gtota_ = C2L_SHUF_U16(psa_, sh_bcast15), gtotb_ = C2L_SHUF_U16(psb_, sh_bcast15); \
    const ushort128 gswa_  = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    const ushort128 gswb_  = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1); psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1); \
    ushort128 dgta_ = gtota_ + gswa_, dgtb_ = gtotb_ + gswb_; \
    dgta_ += C2L_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); dgtb_ += C2L_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgta_ += C2L_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); dgtb_ += C2L_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    psa_  += C2L_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); psb_  += C2L_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseqa_  = psa_ - eqca_, pseqb_ = psb_ - eqcb_; \
    const ushort128 toteqa_ = C2L_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    const ushort128 toteqb_ = C2L_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16); \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16); \
} while (0)

void main(tensor s_sb_key, tensor positions, tensor s_sb_ids,
          int real_len, int qgrp, int nb_blocks, int loc_cnt) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int nt_c    = get_dim_size(s_sb_key, 0);
    const int m_super = get_dim_size(s_sb_ids, 0);

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8      = u_lanes & 7u;
    const uint64 c4_u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4    = *((const uchar256*)&c4_u);
    const uchar256 m2    = *((const uchar256*)&c2_u);
    const uchar256 m1    = *((const uchar256*)&c1_u);

    const ushort128 lane_u16   = read_lane_id_2b_b();
    const uchar256  lane_1b    = read_lane_id_1b_b();
    const uchar256  grp_b      = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128   is_g0      = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128   p_ge1      = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128   p_ge2      = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128   p_ge4      = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128   p_ge8      = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256  sh_r2      = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256  sh_r4      = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256  sh_r8      = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256  sh_r16     = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256  sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));

    const ushort128 z16    = (ushort128)0u;
    const ushort128 k_sign = (ushort128)(unsigned short)0x8000u;
    const ushort128 k_max  = (ushort128)(unsigned short)0xffffu;
    const ushort128 tr1_13 = (ushort128)(unsigned short)0xa000u;
    const ushort128 tr2_13 = (ushort128)(unsigned short)0xc000u;
    const ushort128 tr3_13 = (ushort128)(unsigned short)0xe000u;
    const char256   z8     = (char256)0;

    int sqz_rot = 0;

    #pragma clang loop unroll(disable)
    for (int cg = start[1]; cg < end[1]; ++cg) {
        const int r0 = cg * qgrp;
        int max_pos = -1;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < qgrp; ++k) {
            const int rq = r0 + k;
            if (rq >= real_len) break;
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){rq, 0, 0, 0, 0}, positions));
            if (p > max_pos) max_pos = p;
        }
        int max_nb = (max_pos >= 0) ? ((max_pos + 4) >> 2) : 0;
        if (max_nb > nb_blocks) max_nb = nb_blocks;
        int n_vis_sb = (max_nb + 15) >> 4;
        if (n_vis_sb > nt_c) n_vis_sb = nt_c;

        if (n_vis_sb <= m_super) {
            const int n_k64 = m_super >> 6;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < n_k64; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v   = v_i32_sel_less_i32_b(idx, n_vis_sb, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, cg, 0, 0, 0}, s_sb_ids, v);
            }
            continue;
        }

        const int loc_lo_sb = (n_vis_sb > loc_cnt) ? (n_vis_sb - loc_cnt) : 0;
        const int n_v       = (n_vis_sb + 127) >> 7;
        const ushort128 v_nvis = (ushort128)(unsigned short)n_vis_sb;
        const ushort128 v_loc  = (ushort128)(unsigned short)loc_lo_sb;

        short128 f1a = 0, f2a = 0, f3a = 0;
        #pragma clang loop unroll(disable)
        for (int v = 0; v < n_v; ++v) {
            const int base = v << 7;
            const bfloat128 raw = v_bf16_ld_tnsr_b((int5){base, cg, 0, 0, 0}, s_sb_key);
            ushort128 k = (*((const ushort128*)&raw)) | k_sign;
            k = v_u16_min_b(k, (ushort128)(unsigned short)0xfffeu);
            const ushort128 sb_id   = lane_u16 + (unsigned short)base;
            const bool128   is_sink = v_u16_cmp_less_b(sb_id, (unsigned short)4u);
            const bool128   is_loc  = v_u16_cmp_geq_b(sb_id, v_loc);
            const bool128   is_vis  = v_u16_cmp_less_b(sb_id, v_nvis);
            k = v_u16_mov_vb(k_max, 0, k, is_sink | is_loc, 0);
            k = v_u16_mov_vb(k, 0, z16, is_vis, 0);
            c2l_sbk[v] = k;
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(k, tr1_13), 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(k, tr2_13), 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(k, tr3_13), 0);
        }

        uint64 threshold = (uint64)0x8000u;
        threshold = v_u32_sel_geq_i32_b(c2l_sum16(f1a, m4, m2, m1), m_super, (uint64)0xa000u, threshold);
        threshold = v_u32_sel_geq_i32_b(c2l_sum16(f2a, m4, m2, m1), m_super, (uint64)0xc000u, threshold);
        threshold = v_u32_sel_geq_i32_b(c2l_sum16(f3a, m4, m2, m1), m_super, (uint64)0xe000u, threshold);

        #pragma clang loop unroll(disable)
        for (int bit = 12; bit >= 0; --bit) {
            const uint64 cand = threshold | ((uint64)1u << bit);
            const ushort128 tr = c2l_bcast_u16(cand);
            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int v = 0;
            #pragma clang loop unroll(disable)
            for (; v + 7 < n_v; v += 8) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2l_sbk[v + 0], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(c2l_sbk[v + 1], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(c2l_sbk[v + 2], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(c2l_sbk[v + 3], tr), 0);
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2l_sbk[v + 4], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(c2l_sbk[v + 5], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(c2l_sbk[v + 6], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(c2l_sbk[v + 7], tr), 0);
            }
            for (; v < n_v; ++v) c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(c2l_sbk[v], tr), 0);
            threshold = v_u32_sel_geq_i32_b(c2l_sum16((c0 + c1) + (c2 + c3), m4, m2, m1), m_super, cand, threshold);
        }

        const ushort128 th16 = c2l_bcast_u16(threshold);
        short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        int cv = 0;
        #pragma clang loop unroll(disable)
        for (; cv + 3 < n_v; cv += 4) {
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(c2l_sbk[cv + 0], th16), 0);
            g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(c2l_sbk[cv + 1], th16), 0);
            g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(c2l_sbk[cv + 2], th16), 0);
            g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(c2l_sbk[cv + 3], th16), 0);
        }
        for (; cv < n_v; ++cv) g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(c2l_sbk[cv], th16), 0);
        const int64 gt_sum = c2l_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
        ushort128 rem_eq_v = c2l_bcast_u16((uint64)v_i32_max_b((int64)m_super - gt_sum, (int64)0));

        const int sid = sqz_rot++ & 3;
        const int5 dst_c = (int5){0, cg, 0, 0, 0};
        if      (sid == 0) reset_sqz_cntr(0, 0);
        else if (sid == 1) reset_sqz_cntr(1, 0);
        else if (sid == 2) reset_sqz_cntr(2, 0);
        else               reset_sqz_cntr(3, 0);

        #define C2L_SQZ_E(VAL, BM) do { \
            if      (sid == 0) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 0, (VAL), 0, (BM), 0); \
            else if (sid == 1) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 1, (VAL), 0, (BM), 0); \
            else if (sid == 2) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 2, (VAL), 0, (BM), 0); \
            else               v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 3, (VAL), 0, (BM), 0); \
        } while (0)

        const int n_p2 = n_v & ~1;
        #pragma clang loop unroll(disable)
        for (int v = 0; v < n_p2; v += 2) {
            const ushort128 kva = c2l_sbk[v], kvb = c2l_sbk[v + 1];
            const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            const bool128 igtb = v_u16_cmp_grt_b(kvb, th16), ieqb = v_u16_cmp_eq_b(kvb, th16);
            bool128 tka, tkb;
            C2L_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), z8);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), z8);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), z8);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), z8);
            const int64 gbase = (int64)(v << 7);
            C2L_SQZ_E(i_lanes + gbase +   0, b0);
            C2L_SQZ_E(i_lanes + gbase +  64, b1);
            C2L_SQZ_E(i_lanes + gbase + 128, b2);
            C2L_SQZ_E(i_lanes + gbase + 192, b3);
        }
        if (n_p2 < n_v) {
            const ushort128 kva = c2l_sbk[n_p2];
            const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            bool128 tka, tkb;
            C2L_EXACT_TAKE2(igta, ieqa, (bool128)0, (bool128)0, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), z8);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), z8);
            const int64 gbase = (int64)(n_p2 << 7);
            C2L_SQZ_E(i_lanes + gbase +  0, b0);
            C2L_SQZ_E(i_lanes + gbase + 64, b1);
        }
        #undef C2L_SQZ_E

        if      (sid == 0) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
        else if (sid == 1) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        else if (sid == 2) v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
        else               v_i32_st_tnsr_sqz(dst_c, s_sb_ids, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
    }
}

// =============================================================================
// OP 3: 2-Stage Pipelined 256B Burst Gather M_super Superblocks HBM -> SRAM
//   comp_k_f8[256, comp_cap/2] F8 (HBM) -> s_kfine_f8[256, M_fine/2] F8 (SRAM)
//   Each superblock = 16 blocks = 8 full 256B contiguous rows!
//   Grid: dim 1 = si in [0 .. M_super).
// =============================================================================
#elif (Q4C2L_OP == 3)

void main(tensor comp_k_f8, tensor s_sb_ids, tensor s_kfine_f8, int cg, int nb_pairs) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int si_lo = start[1], si_hi = end[1];
    if (si_lo >= si_hi) return;

    const minifloat256 zf8 = (minifloat256)0;
    int sb_cur = s_i32_ld_g((__global__ int*)gen_addr((int5){si_lo, cg, 0, 0, 0}, s_sb_ids));

    #pragma clang loop unroll(disable)
    for (int si = si_lo; si < si_hi; ++si) {
        const int sb_nxt = (si + 1 < si_hi)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){si + 1, cg, 0, 0, 0}, s_sb_ids))
            : -1;
        const int r0   = sb_cur << 3;
        const int dst0 = si << 3;

        if (sb_cur >= 0 && r0 + 8 <= nb_pairs) {
            const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, r0 + 0, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, r0 + 1, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, r0 + 2, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, r0 + 3, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0, r0 + 4, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 b1 = v_f8_ld_tnsr_b((int5){0, r0 + 5, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 b2 = v_f8_ld_tnsr_b((int5){0, r0 + 6, 0, 0, 0}, comp_k_f8, SW_L0CS);
            const minifloat256 b3 = v_f8_ld_tnsr_b((int5){0, r0 + 7, 0, 0, 0}, comp_k_f8, SW_L0CS);
            v_f8_st_tnsr((int5){0, dst0 + 0, 0, 0, 0}, s_kfine_f8, a0);
            v_f8_st_tnsr((int5){0, dst0 + 1, 0, 0, 0}, s_kfine_f8, a1);
            v_f8_st_tnsr((int5){0, dst0 + 2, 0, 0, 0}, s_kfine_f8, a2);
            v_f8_st_tnsr((int5){0, dst0 + 3, 0, 0, 0}, s_kfine_f8, a3);
            v_f8_st_tnsr((int5){0, dst0 + 4, 0, 0, 0}, s_kfine_f8, b0);
            v_f8_st_tnsr((int5){0, dst0 + 5, 0, 0, 0}, s_kfine_f8, b1);
            v_f8_st_tnsr((int5){0, dst0 + 6, 0, 0, 0}, s_kfine_f8, b2);
            v_f8_st_tnsr((int5){0, dst0 + 7, 0, 0, 0}, s_kfine_f8, b3);
        } else {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const minifloat256 v = (sb_cur >= 0 && r0 + k < nb_pairs)
                    ? v_f8_ld_tnsr_b((int5){0, r0 + k, 0, 0, 0}, comp_k_f8, SW_L0CS)
                    : zf8;
                v_f8_st_tnsr((int5){0, dst0 + k, 0, 0, 0}, s_kfine_f8, v);
            }
        }
        sb_cur = sb_nxt;
    }
}

// =============================================================================
// OP 4: Reduce Fine FP8-ReLU s_fdots[M_fine, 4, qgrp] -> d_tile_sc[M_fine, n_groups] BF16
//   Uses strictly ascending s_sb_ids[M_super, n_cgrp] for exact causal check!
//   Grid: dim 1 = idx in [0 .. (qgrp / G) * (M_fine / 256)).
// =============================================================================
#elif (Q4C2L_OP == 4)

__local__ int c2ltm_nv[128];
__local__ int c2ltm_lt[128];
__local__ int c2ltm_sbl[16];

void main(tensor s_fdots, tensor positions, tensor s_sb_ids, tensor d_tile_sc,
          int cg, int tile_off, int G, int pre_relu) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int M_fine = get_dim_size(s_fdots, 0);
    const int nb_grp = M_fine >> 8;

    const minifloat256 zf8   = (minifloat256)0;
    const bfloat128    zbf   = (bfloat128)0;
    const bfloat128    n1_bf = (bfloat128)(-1.0f);
    const bfloat128    inv_v = as_bfloat128((short128)(-1));
    const short128     max_s = (short128)0x7F7F;
    const short128     z_s   = (short128)0;
    const short128     m1_s  = (short128)(-1);
    const ushort128    lid16 = read_lane_id_2b_b();

    int u = 0, bg = start[1];
    #pragma clang loop unroll(disable)
    while (bg >= nb_grp) { bg -= nb_grp; ++u; }

    int cached_u = -1, populated_u = -1;
    int n_val = 0, min_nv = 0, max_nv = 0;

    #pragma clang loop unroll(disable)
    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int U    = tile_off + u;
        const int t0_l = u * G;
        const int b0_l = bg << 8;
        const int si0  = bg << 4;

        if (u != cached_u) {
            cached_u = u;
            n_val = 0;
            int min_p = 0x3fffffff, max_p = -1;
            #pragma clang loop unroll(disable)
            for (int lt = 0; lt < G; ++lt) {
                const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){t0_l + lt, 0, 0, 0, 0}, positions));
                if (p >= 0) {
                    if (p < min_p) min_p = p;
                    if (p > max_p) max_p = p;
                    ++n_val;
                }
            }
            min_nv = (n_val > 0) ? ((min_p + 1) >> 2) : 0x3fffffff;
            max_nv = (n_val > 0) ? ((max_p + 1) >> 2) : 0;
        }

        const int sb_lo = s_i32_ld_g((__global__ int*)gen_addr((int5){si0,      cg, 0, 0, 0}, s_sb_ids));
        const int sb_hi = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + 15, cg, 0, 0, 0}, s_sb_ids));

        if (n_val == 0 || sb_lo < 0 || (sb_lo << 4) >= max_nv) {
            v_bf16_st_tnsr((int5){b0_l +   0, U, 0, 0, 0}, d_tile_sc, inv_v);
            v_bf16_st_tnsr((int5){b0_l + 128, U, 0, 0, 0}, d_tile_sc, inv_v);
        } else if (sb_hi >= 0 && ((sb_hi << 4) + 16) <= min_nv) {
            // 97% Fast Path: all 256 blocks causally visible to all queries in tile U!
            bfloat128 m_lo = zbf, m_hi = zbf;
            if (n_val == G && pre_relu != 0) {
                bfloat128 m_lo2 = zbf, m_hi2 = zbf;
                int5 c0a = {b0_l, 0, t0_l + 0, 0, 0}, c1a = {b0_l, 1, t0_l + 0, 0, 0};
                int5 c2a = {b0_l, 2, t0_l + 0, 0, 0}, c3a = {b0_l, 3, t0_l + 0, 0, 0};
                int5 c0b = {b0_l, 0, t0_l + 1, 0, 0}, c1b = {b0_l, 1, t0_l + 1, 0, 0};
                int5 c2b = {b0_l, 2, t0_l + 1, 0, 0}, c3b = {b0_l, 3, t0_l + 1, 0, 0};
                #pragma clang loop unroll(disable)
                for (int k = 0; k < G; k += 4) {
                    const bfloat256 a0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, s_fdots), SW_LINEAR); c0a[2] += 2;
                    const bfloat256 a1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, s_fdots), SW_LINEAR); c1a[2] += 2;
                    const bfloat256 a2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, s_fdots), SW_LINEAR); c2a[2] += 2;
                    const bfloat256 a3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, s_fdots), SW_LINEAR); c3a[2] += 2;
                    const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, s_fdots), SW_LINEAR); c0b[2] += 2;
                    const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, s_fdots), SW_LINEAR); c1b[2] += 2;
                    const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, s_fdots), SW_LINEAR); c2b[2] += 2;
                    const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, s_fdots), SW_LINEAR); c3b[2] += 2;
                    m_lo  = v_bf16_max_b(m_lo,  (a0.v1 + a1.v1) + (a2.v1 + a3.v1));
                    m_hi  = v_bf16_max_b(m_hi,  (a0.v2 + a1.v2) + (a2.v2 + a3.v2));
                    m_lo2 = v_bf16_max_b(m_lo2, (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1));
                    m_hi2 = v_bf16_max_b(m_hi2, (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2));

                    const bfloat256 c0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, s_fdots), SW_LINEAR); c0a[2] += 2;
                    const bfloat256 c1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, s_fdots), SW_LINEAR); c1a[2] += 2;
                    const bfloat256 c2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, s_fdots), SW_LINEAR); c2a[2] += 2;
                    const bfloat256 c3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, s_fdots), SW_LINEAR); c3a[2] += 2;
                    const bfloat256 d0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, s_fdots), SW_LINEAR); c0b[2] += 2;
                    const bfloat256 d1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, s_fdots), SW_LINEAR); c1b[2] += 2;
                    const bfloat256 d2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, s_fdots), SW_LINEAR); c2b[2] += 2;
                    const bfloat256 d3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, s_fdots), SW_LINEAR); c3b[2] += 2;
                    m_lo  = v_bf16_max_b(m_lo,  (c0.v1 + c1.v1) + (c2.v1 + c3.v1));
                    m_hi  = v_bf16_max_b(m_hi,  (c0.v2 + c1.v2) + (c2.v2 + c3.v2));
                    m_lo2 = v_bf16_max_b(m_lo2, (d0v.v1 + d1v.v1) + (d2v.v1 + d3v.v1));
                    m_hi2 = v_bf16_max_b(m_hi2, (d0v.v2 + d1v.v2) + (d2v.v2 + d3v.v2));
                }
                m_lo = v_bf16_max_b(m_lo, m_lo2);
                m_hi = v_bf16_max_b(m_hi, m_hi2);
            } else {
                if (populated_u != u) {
                    int ni = 0;
                    #pragma clang loop unroll(disable)
                    for (int lt = 0; lt < G; ++lt) {
                        const int r = t0_l + lt;
                        const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                        if (p >= 0) { c2ltm_nv[ni] = (p + 1) >> 2; c2ltm_lt[ni] = r; ++ni; }
                    }
                    populated_u = u;
                }
                #pragma clang loop unroll(disable)
                for (int k = 0; k < n_val; ++k) {
                    const int r = c2ltm_lt[k];
                    minifloat256 f0 = v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, s_fdots);
                    minifloat256 f1 = v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, s_fdots);
                    minifloat256 f2 = v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, s_fdots);
                    minifloat256 f3 = v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, s_fdots);
                    if (!pre_relu) {
                        f0 = v_f8_max_b(f0, zf8); f1 = v_f8_max_b(f1, zf8);
                        f2 = v_f8_max_b(f2, zf8); f3 = v_f8_max_b(f3, zf8);
                    }
                    const bfloat256 b0v = convert_minifloat256_to_bfloat256(f0, SW_LINEAR);
                    const bfloat256 b1v = convert_minifloat256_to_bfloat256(f1, SW_LINEAR);
                    const bfloat256 b2v = convert_minifloat256_to_bfloat256(f2, SW_LINEAR);
                    const bfloat256 b3v = convert_minifloat256_to_bfloat256(f3, SW_LINEAR);
                    m_lo = v_bf16_max_b(m_lo, (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1));
                    m_hi = v_bf16_max_b(m_hi, (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2));
                }
            }
            const short128 o_lo = v_i16_min_b(as_short128(m_lo), max_s);
            const short128 o_hi = v_i16_min_b(as_short128(m_hi), max_s);
            v_bf16_st_tnsr((int5){b0_l +   0, U, 0, 0, 0}, d_tile_sc, as_bfloat128(o_lo));
            v_bf16_st_tnsr((int5){b0_l + 128, U, 0, 0, 0}, d_tile_sc, as_bfloat128(o_hi));
        } else {
            // Boundary chunk: strictly ascending superblocks -> valid columns are always a prefix [0..rem_k)!
            if (populated_u != u) {
                int ni = 0;
                #pragma clang loop unroll(disable)
                for (int lt = 0; lt < G; ++lt) {
                    const int r = t0_l + lt;
                    const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                    if (p >= 0) { c2ltm_nv[ni] = (p + 1) >> 2; c2ltm_lt[ni] = r; ++ni; }
                }
                populated_u = u;
            }
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 16; ++j) {
                const int sb = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + j, cg, 0, 0, 0}, s_sb_ids));
                c2ltm_sbl[j] = (sb >= 0) ? (sb << 4) : 0x3fffffff;
            }
            bfloat128 m_lo = n1_bf, m_hi = n1_bf;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < n_val; ++k) {
                const int nv = c2ltm_nv[k];
                int rem_k = 0;
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 16; ++j) {
                    const int gb = c2ltm_sbl[j];
                    if (gb >= nv) break;
                    const int add = nv - gb;
                    rem_k += (add >= 16) ? 16 : add;
                    if (add < 16) break;
                }
                if (rem_k <= 0) continue;
                const int r = c2ltm_lt[k];
                minifloat256 f0 = v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, s_fdots);
                minifloat256 f1 = v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, s_fdots);
                minifloat256 f2 = v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, s_fdots);
                minifloat256 f3 = v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, s_fdots);
                if (!pre_relu) {
                    f0 = v_f8_max_b(f0, zf8); f1 = v_f8_max_b(f1, zf8);
                    f2 = v_f8_max_b(f2, zf8); f3 = v_f8_max_b(f3, zf8);
                }
                const bfloat256 b0v = convert_minifloat256_to_bfloat256(f0, SW_LINEAR);
                const bfloat256 b1v = convert_minifloat256_to_bfloat256(f1, SW_LINEAR);
                const bfloat256 b2v = convert_minifloat256_to_bfloat256(f2, SW_LINEAR);
                const bfloat256 b3v = convert_minifloat256_to_bfloat256(f3, SW_LINEAR);
                bfloat128 slo = (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1);
                bfloat128 shi = (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2);
                if (rem_k < 128) {
                    slo = v_bf16_mov_vb(slo, 0, n1_bf, v_u16_cmp_less_b(lid16, (unsigned short)rem_k), 0);
                    shi = n1_bf;
                } else if (rem_k < 256) {
                    shi = v_bf16_mov_vb(shi, 0, n1_bf, v_u16_cmp_less_b(lid16, (unsigned short)(rem_k - 128)), 0);
                }
                m_lo = v_bf16_max_b(m_lo, slo);
                m_hi = v_bf16_max_b(m_hi, shi);
            }
            const short128 r_lo = as_short128(m_lo), r_hi = as_short128(m_hi);
            const short128 o_lo = v_i16_sel_less_i16_b(r_lo, z_s, m1_s, v_i16_min_b(r_lo, max_s));
            const short128 o_hi = v_i16_sel_less_i16_b(r_hi, z_s, m1_s, v_i16_min_b(r_hi, max_s));
            v_bf16_st_tnsr((int5){b0_l +   0, U, 0, 0, 0}, d_tile_sc, as_bfloat128(o_lo));
            v_bf16_st_tnsr((int5){b0_l + 128, U, 0, 0, 0}, d_tile_sc, as_bfloat128(o_hi));
        }

        if (++bg == nb_grp) { bg = 0; ++u; }
    }
}

// =============================================================================
// OP 5: 100%-VLM Exact Top-K_rem + Global Superblock Remap + Local Tail -> Stage-2B Metadata
//   Tensors (6): d_tile_sc, pos, s_sb_ids, union_blks, valid_lim, work_meta.
//   SRFs (5): tok_off, real_len, G, M_sel, cfg_pack (bits[27:25]=cgrp_sh, bit 24=narrow_raw).
//   Grid: dim 1 = cid in [0 .. 24).
// =============================================================================
#elif (Q4C2L_OP == 5)

#define C2LS_VLM_VECS 128  // 32 KiB VLM -> 100% resident for M_fine <= 16,384 (M_super <= 1024)!

__local__ short128 c2ls_vlm[C2LS_VLM_VECS];
__local__ int      c2ls_nv[128];
__local__ int      c2ls_tc[128];

#define C2LS_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b( \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define C2LS_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define C2LS_PREFIX128(C_IN, EXC_OUT) do { \
    const ushort128 ccap__ = v_u16_min_b((C_IN), (ushort128)2048u); \
    const ushort128 lim__  = (ushort128)4096u; \
    ushort128 ps__ = ccap__; \
    ps__ = v_u16_min_b(v_u16_add_vb(ps__, C2LS_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0), lim__); \
    ps__ = v_u16_min_b(v_u16_add_vb(ps__, C2LS_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0), lim__); \
    ps__ = v_u16_min_b(v_u16_add_vb(ps__, C2LS_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0), lim__); \
    ps__ = v_u16_min_b(v_u16_add_vb(ps__, C2LS_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0), lim__); \
    const ushort128 gtot__ = C2LS_SHUF_U16(ps__, sh_b15); \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    ps__ = v_u16_min_b(v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1), lim__); \
    ushort128 dgt__ = v_u16_min_b(gtot__ + gsw__, lim__); \
    dgt__ = v_u16_min_b(dgt__ + C2LS_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16), lim__); \
    dgt__ = v_u16_min_b(dgt__ + C2LS_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16), lim__); \
    ps__  = v_u16_min_b(ps__  + C2LS_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16), lim__); \
    (EXC_OUT) = ps__ - ccap__; \
} while (0)

#define C2LS_SUM_BCAST1(V, SH4, SH2, SH1) do { \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0); \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0); \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0); \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0); \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0); \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0); \
} while (0)

static inline int64 c2ls_sum128_u16(ushort128 c, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    const uint64 u = as_uint64(c);
    int64 s = (int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16);
    C2LS_SUM_BCAST1(s, sh4, sh2, sh1);
    return s;
}
static inline short128 c2ls_bcast_i32_to_i16(int64 v) {
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_short128(u | (u << 16));
}
static inline ushort128 c2ls_bcast_i32_to_u16(int64 v) {
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_ushort128(u | (u << 16));
}

#define C2LS_SQZ_RESET(SID) do { \
    if ((SID) == 0)      reset_sqz_cntr(0, 0); \
    else if ((SID) == 1) reset_sqz_cntr(1, 0); \
    else if ((SID) == 2) reset_sqz_cntr(2, 0); \
    else                 reset_sqz_cntr(3, 0); \
} while (0)

#define C2LS_SQZ_ST(SID, DST, TNSR, VAL, BM) do { \
    if ((SID) == 0)      v_i32_st_tnsr_sqz((DST), (TNSR), 0, (VAL), 0, (BM), 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (VAL), 0, (BM), 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (VAL), 0, (BM), 0); \
    else                 v_i32_st_tnsr_sqz((DST), (TNSR), 3, (VAL), 0, (BM), 0); \
} while (0)

#define C2LS_SQZ_FLUSH(SID, DST, TNSR) do { \
    if ((SID) == 0)      v_i32_st_tnsr_sqz((DST), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 1) v_i32_st_tnsr_sqz((DST), (TNSR), 1, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else if ((SID) == 2) v_i32_st_tnsr_sqz((DST), (TNSR), 2, (int64)0, SW_FLUSH, (bool256)0, 0); \
    else                 v_i32_st_tnsr_sqz((DST), (TNSR), 3, (int64)0, SW_FLUSH, (bool256)0, 0); \
} while (0)

static inline int64 c2ls_gblk64(tensor s_sb_ids, int si0, int cg, int64 q16, int64 sub16) {
    const int sb0 = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + 0, cg, 0, 0, 0}, s_sb_ids));
    const int sb1 = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + 1, cg, 0, 0, 0}, s_sb_ids));
    const int sb2 = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + 2, cg, 0, 0, 0}, s_sb_ids));
    const int sb3 = s_i32_ld_g((__global__ int*)gen_addr((int5){si0 + 3, cg, 0, 0, 0}, s_sb_ids));
    int64 g = (int64)(sb0 << 4);
    g = v_i32_sel_eq_i32_b(q16, (int64)1, (int64)(sb1 << 4), g);
    g = v_i32_sel_eq_i32_b(q16, (int64)2, (int64)(sb2 << 4), g);
    g = v_i32_sel_eq_i32_b(q16, (int64)3, (int64)(sb3 << 4), g);
    return g | sub16;
}

void main(tensor tile_sc, tensor pos, tensor s_sb_ids, tensor union_blks, tensor valid_lim, tensor work_meta,
          int tok_off, int real_len, int G, int M_sel, int cfg_pack) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int cid    = start[1];
    if (cid >= 24) return;

    const int M_fine     = get_dim_size(tile_sc, 0);
    const int M_super    = get_dim_size(s_sb_ids, 0);
    const int U_cap      = get_dim_size(union_blks, 0);
    const int n_groups   = get_dim_size(union_blks, 1);
    const int B_grp      = cfg_pack & 15;
    const int split_kh   = (cfg_pack >> 4) & 15;
    const int K_blks     = (cfg_pack >> 8) & 0xffff;
    const int narrow_raw = (cfg_pack >> 24) & 1;
    (void)narrow_raw;
    const int cgrp_sh    = (cfg_pack >> 25) & 7;
    int m_budget         = (M_sel <= U_cap) ? M_sel : U_cap;
    if (m_budget < 1) m_budget = 1;
    const int n_wt       = (m_budget + K_blks - 1) / K_blks;
    const int n_pairs    = (n_groups + B_grp - 1) / B_grp;
    const int bsearch_n  = (M_super <= 512) ? 10 : 11;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const int64  q16     = lane_i >> 4;
    const int64  sub16   = lane_i & (int64)15;
    const uint64 l8      = lanes_u & 7u;
    const uint64 sh4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    const uchar256  lane_1b    = read_lane_id_1b_b();
    const ushort128 lane_u16   = read_lane_id_2b_b();
    const uchar256  grp_b      = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128   is_g0      = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128   ge1        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128   ge2        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128   ge4        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128   ge8        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256  sr2        = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256  sr4        = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256  sr8        = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256  sr16       = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256  sh_b15     = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));

    const ushort128 z16    = (ushort128)0u;
    const short128  z_s16  = (short128)0;
    const short128  m1_s16 = (short128)(-1);
    const int64     z_i    = (int64)0;
    const char256   z8     = (char256)0;

    int sqz_rot = 0;

    #pragma clang loop unroll(disable)
    for (int wp = cid; wp < n_pairs; wp += 24) {
        int mt0 = 0, mt1 = 0;

        #pragma clang loop unroll(disable)
        for (int s_slot = 0; s_slot < B_grp; ++s_slot) {
            const int g = wp * B_grp + s_slot;
            if (g >= n_groups) continue;
            const int cg = g >> cgrp_sh;

            int min_nv = 0x3fffffff, max_nb = 0, any_ok = 0;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < G; ++t) {
                const int q_loc = g * G + t;
                int p = -1;
                if (q_loc < real_len) {
                    p = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + q_loc, 0, 0, 0, 0}, pos));
                }
                if (p >= 0) {
                    const int nv = (p + 1) >> 2;
                    const int tc = (p + 1) & 3;
                    const int nb = (p + 4) >> 2;
                    c2ls_nv[t] = nv;
                    c2ls_tc[t] = tc;
                    if (nv < min_nv) min_nv = nv;
                    if (nb > max_nb) max_nb = nb;
                    any_ok = 1;
                } else {
                    c2ls_nv[t] = -1;
                    c2ls_tc[t] = 0;
                }
            }

            if (!any_ok) {
                for (int t0 = 0; t0 < G; t0 += 64) {
                    const int rem_t = G - t0;
                    const int sz = (rem_t >= 64) ? 63 : (rem_t - 1);
                    v_i32_st_tnsr_partial((int5){t0, g, 0, 0, 0}, valid_lim, z_i, sz, 0);
                }
                if (s_slot == 0) mt0 = 0; else mt1 = 0;
                continue;
            }

            int u_cnt = 0, nb_loc0 = min_nv, K_rem = 0;
            if (max_nb <= m_budget) {
                u_cnt = max_nb; nb_loc0 = 0; K_rem = 0;
                #pragma clang loop unroll(disable)
                for (int b = 0; b < max_nb; b += 64) {
                    const int rem_b = max_nb - b;
                    const int sz = (rem_b >= 64) ? 63 : (rem_b - 1);
                    v_i32_st_tnsr_partial((int5){b, g, 0, 0, 0}, union_blks, lane_i + b, sz, 0);
                }
            } else {
                if (nb_loc0 > max_nb) nb_loc0 = max_nb;
                const int n_loc = max_nb - nb_loc0;
                K_rem = m_budget - n_loc;
                if (K_rem < 0) { K_rem = 0; nb_loc0 = max_nb - m_budget; }

                // Binary search strictly ascending s_sb_ids[0..M_super-1, cg] for n_pre_fine = #{k : gblk(k) < nb_loc0}
                int lo_s = 0, hi_s = M_super;
                #pragma clang loop unroll(disable)
                for (int st = 0; st < bsearch_n; ++st) {
                    if (lo_s >= hi_s) break;
                    const int mid = (lo_s + hi_s) >> 1;
                    const int sb  = s_i32_ld_g((__global__ int*)gen_addr((int5){mid, cg, 0, 0, 0}, s_sb_ids));
                    if (sb >= 0 && ((sb << 4) + 16) <= nb_loc0) lo_s = mid + 1;
                    else                                        hi_s = mid;
                }
                int n_pre_fine = lo_s << 4;
                if (lo_s < M_super) {
                    const int sb = s_i32_ld_g((__global__ int*)gen_addr((int5){lo_s, cg, 0, 0, 0}, s_sb_ids));
                    if (sb >= 0 && (sb << 4) < nb_loc0) {
                        int add = nb_loc0 - (sb << 4);
                        if (add > 16) add = 16;
                        n_pre_fine += add;
                    }
                }
                if (n_pre_fine > M_fine) n_pre_fine = M_fine;
                if (n_pre_fine > (C2LS_VLM_VECS << 7)) n_pre_fine = (C2LS_VLM_VECS << 7);
                if (n_pre_fine < K_rem)  K_rem = n_pre_fine;

                u_cnt = K_rem + (max_nb - nb_loc0);
                if (u_cnt > U_cap) u_cnt = U_cap;

                const int sid = sqz_rot++ & 3;
                const int5 dst = (int5){0, g, 0, 0, 0};
                C2LS_SQZ_RESET(sid);

                if (K_rem > 0 && n_pre_fine > 0) {
                    if (n_pre_fine <= K_rem) {
                        const int n_v64 = (n_pre_fine + 63) >> 6;
                        #pragma clang loop unroll(disable)
                        for (int k64 = 0; k64 < n_v64; ++k64) {
                            const int rem_b = n_pre_fine - (k64 << 6);
                            const int64 mv = v_i32_sel_less_i32_b(lane_i, rem_b, (int64)(-1), z_i);
                            const bool256 bm = v_i8_cmp_neq_b(*((const char256*)&mv), z8);
                            const int64 gv = c2ls_gblk64(s_sb_ids, k64 << 2, cg, q16, sub16);
                            C2LS_SQZ_ST(sid, dst, union_blks, gv, bm);
                        }
                    } else {
                        const int nv_act  = (n_pre_fine + 127) >> 7;
                        const int nv_full = n_pre_fine >> 7;
                        const int tail_n  = n_pre_fine & 127;

                        // Exact 5-pass 8-way binary search over full [0x0000 .. 0x7FFF] (8^5 = 32768).
                        // Never clamps at 0x44EF so FP8-143 +Inf/NaN -> 0x7F7F scores converge 100% exact
                        // and Stage-3 squeeze-store is mathematically guaranteed to emit exactly K_rem blocks!
                        int64 lo = (int64)0;
                        int64 hi = (int64)0x7FFF;
                        const int64 krem_v = (int64)K_rem;

                        #pragma clang loop unroll(disable)
                        for (int iter = 0; iter < 5; ++iter) {
                            const int64 span = hi - lo;
                            const int64 q  = v_i32_max_b((span >> 3) + v_i32_sel_eq_i32_b(span & (int64)7, z_i, z_i, (int64)1), (int64)1);
                            const int64 d1 = v_i32_min_b(q,      span);
                            const int64 d2 = v_i32_min_b(d1 + q, span);
                            const int64 d3 = v_i32_min_b(d2 + q, span);
                            const int64 d4 = v_i32_min_b(d3 + q, span);
                            const int64 d5 = v_i32_min_b(d4 + q, span);
                            const int64 d6 = v_i32_min_b(d5 + q, span);
                            const int64 d7 = v_i32_min_b(d6 + q, span);
                            const int64 m1 = lo + d1, m2 = lo + d2, m3 = lo + d3, m4 = lo + d4;
                            const int64 m5 = lo + d5, m6 = lo + d6, m7 = lo + d7;
                            const short128 f1 = c2ls_bcast_i32_to_i16(m1), f2 = c2ls_bcast_i32_to_i16(m2);
                            const short128 f3 = c2ls_bcast_i32_to_i16(m3), f4 = c2ls_bcast_i32_to_i16(m4);
                            const short128 f5 = c2ls_bcast_i32_to_i16(m5), f6 = c2ls_bcast_i32_to_i16(m6);
                            const short128 f7 = c2ls_bcast_i32_to_i16(m7);

                            ushort128 c1 = z16, c2 = z16, c3 = z16, c4 = z16, c5 = z16, c6 = z16, c7 = z16;
                            #define C2LS_ACC_X(XV) do { \
                                c1 = v_u16_add_vb(c1, (unsigned short)1u, 0, c1, v_i16_cmp_geq_b((XV), f1), 0); \
                                c2 = v_u16_add_vb(c2, (unsigned short)1u, 0, c2, v_i16_cmp_geq_b((XV), f2), 0); \
                                c3 = v_u16_add_vb(c3, (unsigned short)1u, 0, c3, v_i16_cmp_geq_b((XV), f3), 0); \
                                c4 = v_u16_add_vb(c4, (unsigned short)1u, 0, c4, v_i16_cmp_geq_b((XV), f4), 0); \
                                c5 = v_u16_add_vb(c5, (unsigned short)1u, 0, c5, v_i16_cmp_geq_b((XV), f5), 0); \
                                c6 = v_u16_add_vb(c6, (unsigned short)1u, 0, c6, v_i16_cmp_geq_b((XV), f6), 0); \
                                c7 = v_u16_add_vb(c7, (unsigned short)1u, 0, c7, v_i16_cmp_geq_b((XV), f7), 0); \
                            } while (0)

                            if (iter == 0) {
                                #pragma clang loop unroll(disable)
                                for (int v = 0; v < nv_act; ++v) {
                                    short128 x = as_short128(v_bf16_ld_tnsr_b((int5){v << 7, g, 0, 0, 0}, tile_sc, SW_L0CS));
                                    x = v_i16_max_b(x, z_s16);
                                    if (v == nv_full) {
                                        x = v_i16_mov_vb(x, 0, m1_s16, v_u16_cmp_less_b(lane_u16, (unsigned short)tail_n), 0);
                                    }
                                    c2ls_vlm[v] = x;
                                    C2LS_ACC_X(x);
                                }
                            } else {
                                #pragma clang loop unroll(disable)
                                for (int v = 0; v < nv_act; ++v) {
                                    const short128 x = c2ls_vlm[v];
                                    C2LS_ACC_X(x);
                                }
                            }
                            #undef C2LS_ACC_X

                            const int64 n1 = c2ls_sum128_u16(c1, sh4, sh2, sh1);
                            const int64 n2 = c2ls_sum128_u16(c2, sh4, sh2, sh1);
                            const int64 n3 = c2ls_sum128_u16(c3, sh4, sh2, sh1);
                            const int64 n4 = c2ls_sum128_u16(c4, sh4, sh2, sh1);
                            const int64 n5 = c2ls_sum128_u16(c5, sh4, sh2, sh1);
                            const int64 n6 = c2ls_sum128_u16(c6, sh4, sh2, sh1);
                            const int64 n7 = c2ls_sum128_u16(c7, sh4, sh2, sh1);

                            const int64 nlo = v_i32_sel_geq_i32_b(n7, krem_v, m7,
                                              v_i32_sel_geq_i32_b(n6, krem_v, m6,
                                              v_i32_sel_geq_i32_b(n5, krem_v, m5,
                                              v_i32_sel_geq_i32_b(n4, krem_v, m4,
                                              v_i32_sel_geq_i32_b(n3, krem_v, m3,
                                              v_i32_sel_geq_i32_b(n2, krem_v, m2,
                                              v_i32_sel_geq_i32_b(n1, krem_v, m1, lo)))))));
                            const int64 nhi = v_i32_sel_geq_i32_b(n7, krem_v, hi,
                                              v_i32_sel_geq_i32_b(n6, krem_v, m7 - 1,
                                              v_i32_sel_geq_i32_b(n5, krem_v, m6 - 1,
                                              v_i32_sel_geq_i32_b(n4, krem_v, m5 - 1,
                                              v_i32_sel_geq_i32_b(n3, krem_v, m4 - 1,
                                              v_i32_sel_geq_i32_b(n2, krem_v, m3 - 1,
                                              v_i32_sel_geq_i32_b(n1, krem_v, m2 - 1, m1 - 1)))))));
                            const int64 olo = lo;
                            lo = v_i32_sel_eq_i32_b(olo, hi, olo, nlo);
                            hi = v_i32_sel_eq_i32_b(olo, hi, hi,  nhi);
                        }
                        const short128 thr_v = c2ls_bcast_i32_to_i16(lo);

                        ushort128 c_gt = z16, c_eq = z16;
                        #pragma clang loop unroll(disable)
                        for (int v = 0; v < nv_act; ++v) {
                            const short128 x = c2ls_vlm[v];
                            c_gt = v_u16_add_vb(c_gt, (unsigned short)1u, 0, c_gt, v_i16_cmp_grt_b(x, thr_v), 0);
                            c_eq = v_u16_add_vb(c_eq, (unsigned short)1u, 0, c_eq, v_i16_cmp_eq_b(x, thr_v),  0);
                        }
                        const int64 n_gt_v       = c2ls_sum128_u16(c_gt, sh4, sh2, sh1);
                        const int64 rem_eq_i     = v_i32_max_b(krem_v - n_gt_v, z_i);
                        const ushort128 rem_eq_u = c2ls_bcast_i32_to_u16(rem_eq_i);
                        ushort128 ps_eq;
                        C2LS_PREFIX128(c_eq, ps_eq);
                        const ushort128 quota16 = v_u16_sel_grt_u16_b(rem_eq_u, ps_eq, rem_eq_u - ps_eq, z16);

                        // Stage 3: Pure-VPU Squeeze-Store with Exact Global Superblock ID Remap!
                        ushort128 seen16 = z16;
                        #pragma clang loop unroll(disable)
                        for (int v = 0; v < nv_act; ++v) {
                            const short128 x   = c2ls_vlm[v];
                            const bool128  igt = v_i16_cmp_grt_b(x, thr_v);
                            const bool128  ieq = v_i16_cmp_eq_b(x, thr_v);
                            const bool128  tk  = v_u16_cmp_less_vb(seen16, quota16, 0, igt, ieq, 0);
                            seen16 = v_u16_add_vb(seen16, (unsigned short)1u, 0, seen16, ieq, 0);
                            const short128 m16 = v_i16_mov_vb(m1_s16, 0, z_s16, tk, 0);
                            const int128   m32 = convert_short128_to_int128(m16, SW_LINEAR);
                            const bool256  bm0 = v_i8_cmp_neq_b(*((const char256*)&m32.v1), z8);
                            const bool256  bm1 = v_i8_cmp_neq_b(*((const char256*)&m32.v2), z8);
                            const int si0 = v << 3;
                            const int64 gv0 = c2ls_gblk64(s_sb_ids, si0 + 0, cg, q16, sub16);
                            const int64 gv1 = c2ls_gblk64(s_sb_ids, si0 + 4, cg, q16, sub16);
                            C2LS_SQZ_ST(sid, dst, union_blks, gv0, bm0);
                            C2LS_SQZ_ST(sid, dst, union_blks, gv1, bm1);
                        }
                    }
                }

                // Append contiguous causal local tail [nb_loc0 .. max_nb) right after K_rem!
                const int n_tail = max_nb - nb_loc0;
                #pragma clang loop unroll(disable)
                for (int b = 0; b < n_tail; b += 64) {
                    const int rem_b = n_tail - b;
                    const int64 mv = v_i32_sel_less_i32_b(lane_i, rem_b, (int64)(-1), z_i);
                    const bool256 bm = v_i8_cmp_neq_b(*((const char256*)&mv), z8);
                    C2LS_SQZ_ST(sid, dst, union_blks, lane_i + (nb_loc0 + b), bm);
                }
                C2LS_SQZ_FLUSH(sid, dst, union_blks);
            }

            // Write exact O(1) valid_lim[0..G-1, g]
            #pragma clang loop unroll(disable)
            for (int t0 = 0; t0 < G; t0 += 64) {
                const int cnt_t = ((G - t0) >= 64) ? 64 : (G - t0);
                int64 vl_v = z_i;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < cnt_t; ++k) {
                    const int nv = c2ls_nv[t0 + k];
                    int vb = K_rem + nv - nb_loc0;
                    if (vb < 0) vb = 0;
                    const int vl = (nv >= 0) ? ((vb << 2) + c2ls_tc[t0 + k]) : 0;
                    vl_v = v_i32_sel_eq_i32_b(lane_i, (int64)k, (int64)vl, vl_v);
                }
                v_i32_st_tnsr_partial((int5){t0, g, 0, 0, 0}, valid_lim, vl_v, cnt_t - 1, 0);
            }

            if (s_slot == 0) mt0 = u_cnt;
            else             mt1 = u_cnt;
        }

        // Write Stage-2B work_meta row(s) directly in SRAM
        if (split_kh != 0) {
            const int g0_s = wp;
            const int w_base = wp * (n_wt << 1);
            #pragma clang loop unroll(disable)
            for (int kh = 0; kh < 2; ++kh) {
                #pragma clang loop unroll(disable)
                for (int kt = 0; kt < n_wt; ++kt) {
                    const int b_start = kt * K_blks;
                    const int fl = (kt == 0 ? 1 : 0) | (kt + 1 == n_wt ? 2 : 0) | (kt == 1 ? 4 : 0) | (kh << 4);
                    int bc0 = mt0 - b_start; if (bc0 < 0) bc0 = 0; if (bc0 > K_blks) bc0 = K_blks;
                    int64 wv = (int64)g0_s;
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)1, (int64)b_start, wv);
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)bc0,     wv);
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)fl,      wv);
                    v_i32_st_tnsr_partial((int5){0, w_base + kh * n_wt + kt, 0, 0, 0}, work_meta, wv, 3, 0);
                }
            }
        } else {
            const int w_base = wp * n_wt;
            #pragma clang loop unroll(disable)
            for (int kt = 0; kt < n_wt; ++kt) {
                const int b_start = kt * K_blks;
                const int fl = (kt == 0 ? 1 : 0) | (kt + 1 == n_wt ? 2 : 0) | (kt == 1 ? 4 : 0);
                const int g0_s = (wp * B_grp + 0 < n_groups) ? (wp * B_grp + 0) : 0;
                const int g1_s = (wp * B_grp + 1 < n_groups) ? (wp * B_grp + 1) : 0;
                int bc0 = mt0 - b_start; if (bc0 < 0) bc0 = 0; if (bc0 > K_blks) bc0 = K_blks;
                int bc1 = mt1 - b_start; if (bc1 < 0) bc1 = 0; if (bc1 > K_blks) bc1 = K_blks;
                int64 wv = (int64)g0_s;
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)1, (int64)b_start, wv);
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)bc0,     wv);
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)fl,      wv);
                if (B_grp > 1) {
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)4, (int64)g1_s,    wv);
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)5, (int64)b_start, wv);
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)6, (int64)bc1,     wv);
                    wv = v_i32_sel_eq_i32_b(lane_i, (int64)7, (int64)fl,      wv);
                }
                v_i32_st_tnsr_partial((int5){0, w_base + kt, 0, 0, 0}, work_meta, wv, (B_grp << 2) - 1, 0);
            }
        }
    }
}

#endif
