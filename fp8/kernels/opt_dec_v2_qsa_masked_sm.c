// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P2-T8 #3 v2):
//   24-TPC W=2048 Exact Per-Token Masked Online Softmax + Pipelined `O_acc *= alpha`!
//   Handles 2048 scores per row in 4 x 512-col passes (16 KiB VLM caches masks/scores -> zero redundant SRAM reads!).
//
// Tensors (8, dim 0 fastest):
//   0 s_f32       F32  [2048, 8*R_mme, 2]
//   1 union_mask  I32  [4096]
//   2 union_meta  I32  [64]
//   3 m_cur       F32  [64, 16*R_mme]
//   4 l_cur       F32  [64, 16*R_mme]
//   5 o_acc       F32  [256, 8*R_mme, 2]
//   6 o_tmp       F32  [256, 8*R_mme, 2]
//   7 p_bf16      BF16 [2048, 8*R_mme, 2]
// SRFs (4): S0 float scale, S1 int tile_id (0 or 1), S2 int T, S3 int R_mme
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int64   qsm_um[8];   // 2 KiB VLM: 512 block masks for this 2048-tok tile
__local__ float64 qsm_s[32];   // 8 KiB VLM: 2048 masked scaled scores for current row

#define QSM_EXP2_2(X0, X1, O0, O1) do {                                                        \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                             \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                             \
    const int64   n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                  \
    const int64   n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                  \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                  \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                  \
    const float64 f20_ = f0_ * f0_, f21_ = f1_ * f1_;                                          \
    const float64 q00_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                        \
    const float64 q01_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                        \
    const float64 q10_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);               \
    const float64 q11_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);               \
    const float64 q20_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);            \
    const float64 q21_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);            \
    const int64   b0_ = n0_ << 23, b1_ = n1_ << 23;                                            \
    (O0) = v_f32_mac_b(v_f32_mac_b(q20_, f20_, q10_), f20_, q00_) * as_float64(b0_);           \
    (O1) = v_f32_mac_b(v_f32_mac_b(q21_, f21_, q11_), f21_, q01_) * as_float64(b1_);           \
} while (0)

static inline int64 qsm_expand4(int64 m64, int q, uchar256 exp4_shf) {
    int64 v;
    if (q == 0)      v = v_i32_mov_dual_group_all_b(m64, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, m64);
    else if (q == 1) v = v_i32_mov_dual_group_all_b(m64, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, m64);
    else if (q == 2) v = v_i32_mov_dual_group_all_b(m64, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, m64);
    else             v = v_i32_mov_dual_group_all_b(m64, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, m64);
    return v_i32_shuffle_b(v, exp4_shf, 0, v);
}

void main(tensor s_f32, tensor union_mask, tensor union_meta,
          tensor m_cur, tensor l_cur, tensor o_acc, tensor o_tmp, tensor p_bf16,
          float scale, int tile_id, int T, int R_mme) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int U       = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, union_meta));
    const int u_base  = tile_id << 9;  // tile_id * 512 blocks
    const int active  = (u_base < U) ? 1 : 0;
    const int v_blks  = active ? ((U - u_base >= 512) ? 512 : (U - u_base)) : 0;
    const int n_vecs  = (v_blks + 15) >> 4;  // active 64-tok vectors (1..32; saves work on sparse Tile 1!)
    const int rows_h  = R_mme << 3;
    const float kl    = scale * 1.44269504088896341f;
    const float64 neg_m = -1.0e30f;
    const float64 zf    = 0.0f;
    const bfloat128 zbf = (bfloat128)0;

    const uint64 lid_u = read_lane_id_4b_b();
    const uint64 exp_u = (((lid_u >> 2) & 7u) | (lid_u & 32u) | 0x80u) * 0x01010101u;
    const uchar256 exp4_shf = *((const uchar256*)&exp_u);

    if (active) {
#pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
            qsm_um[k] = v_i32_ld_tnsr_b((int5){u_base + (k << 6), 0, 0, 0, 0}, union_mask);
        }
    }

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int kh  = (item >= rows_h) ? 1 : 0;
        const int row = (kh == 0) ? item : (item - rows_h);
        const int r   = row >> 3;

        float64 oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
        if (tile_id >= 1 && r < T) {
            oa0 = v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_acc);
            oa1 = v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_acc);
            oa2 = v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_acc);
            oa3 = v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_acc);
            if (tile_id >= 2) {
                oa0 += v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_tmp);
                oa1 += v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_tmp);
                oa2 += v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_tmp);
                oa3 += v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_tmp);
            }
        }

        if (!active || r >= T) {
            if (tile_id == 0 && r < T) {
                v_f32_st_tnsr_partial((int5){0, item, 0, 0, 0}, m_cur, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){0, item, 0, 0, 0}, l_cur, zf, 0, 0);
            }
            if (tile_id >= 2 && r < T) {
                v_f32_st_tnsr((int5){  0, row, kh, 0, 0}, o_acc, oa0);
                v_f32_st_tnsr((int5){ 64, row, kh, 0, 0}, o_acc, oa1);
                v_f32_st_tnsr((int5){128, row, kh, 0, 0}, o_acc, oa2);
                v_f32_st_tnsr((int5){192, row, kh, 0, 0}, o_acc, oa3);
            }
#pragma unroll 4
            for (int c = 0; c < 2048; c += 128) {
                v_bf16_st_tnsr((int5){c, row, kh, 0, 0}, p_bf16, zbf);
            }
            continue;
        }

        const int bit = 1 << r;
        float64 mx_v = neg_m;

        // Pass 1: Load active s_f32 vectors, apply exact per-token mask, track max!
#pragma clang loop unroll(disable)
        for (int vi = 0; vi < n_vecs; ++vi) {
            const int64 um = qsm_um[vi >> 2];
            const bool64 b = v_i32_cmp_neq_b(qsm_expand4(um, vi & 3, exp4_shf) & bit, (int64)0);
            const float64 sv = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){vi << 6, row, kh, 0, 0}, s_f32) * kl, 0, neg_m, b, 0);
            qsm_s[vi] = sv;
            mx_v = v_f32_max_b(mx_v, sv);
        }

        const float64 m_tile = dm_row_max(mx_v);
        float64 m_old = neg_m, l_old = 0.0f;
        if (tile_id >= 1) {
            m_old = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, m_cur), 0);
            l_old = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, l_cur), 0);
        }
        const float64 m_new = v_f32_max_b(m_old, m_tile);
        float64 alpha = 0.0f, dummy_a = 0.0f;
        if (tile_id >= 1) {
            QSM_EXP2_2(m_old - m_new, (float64)-127.0f, alpha, dummy_a);
            (void)dummy_a;
        }

        // Pass 2: 2-way interleaved exp2(s - m_new) with explicit 0 on masked slots, sum L, store P_bf16!
        float64 l_acc0 = 0.0f, l_acc1 = 0.0f;
        const int n_pairs = (n_vecs + 1) >> 1;
#pragma clang loop unroll(disable)
        for (int pi = 0; pi < n_pairs; ++pi) {
            const int v0 = pi << 1;
            const int v1 = v0 + 1;
            const float64 s0 = qsm_s[v0];
            const float64 s1 = (v1 < n_vecs) ? qsm_s[v1] : neg_m;
            const bool64  b0 = v_f32_cmp_grt_b(s0, (float64)-1.0e20f);
            const bool64  b1 = v_f32_cmp_grt_b(s1, (float64)-1.0e20f);
            float64 e0, e1;
            QSM_EXP2_2(s0 - m_new, s1 - m_new, e0, e1);
            const float64 p0 = v_f32_mov_vb(e0, 0, zf, b0, 0);
            const float64 p1 = v_f32_mov_vb(e1, 0, zf, b1, 0);
            l_acc0 += p0;
            l_acc1 += p1;
            v_bf16_st_tnsr((int5){pi << 7, row, kh, 0, 0}, p_bf16, dm_f32_pair_to_bf16_linear(p0, p1));
        }
#pragma clang loop unroll(disable)
        for (int pi = n_pairs; pi < 16; ++pi) {
            v_bf16_st_tnsr((int5){pi << 7, row, kh, 0, 0}, p_bf16, zbf);
        }

        const float64 l_new = v_f32_mac_b(l_old, alpha, dm_row_sum(l_acc0 + l_acc1));
        v_f32_st_tnsr_partial((int5){0, item, 0, 0, 0}, m_cur, m_new, 0, 0);
        v_f32_st_tnsr_partial((int5){0, item, 0, 0, 0}, l_cur, l_new, 0, 0);

        if (tile_id >= 1) {
            v_f32_st_tnsr((int5){  0, row, kh, 0, 0}, o_acc, oa0 * alpha);
            v_f32_st_tnsr((int5){ 64, row, kh, 0, 0}, o_acc, oa1 * alpha);
            v_f32_st_tnsr((int5){128, row, kh, 0, 0}, o_acc, oa2 * alpha);
            v_f32_st_tnsr((int5){192, row, kh, 0, 0}, o_acc, oa3 * alpha);
        }
    }
}
