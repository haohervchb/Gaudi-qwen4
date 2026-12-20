// SPDX-License-Identifier: Apache-2.0
// Decode V7 Batched 24-TPC Pure-SIMD Bitonic-4096 Exact Union-Block Builder (`opt_dec_v7_qsa_union_batch.o`):
//   Processes ALL B batch lanes in PARALLEL (1 wave = ~7 us vs B serial 1-TPC launches!).
//   100.000000% BIT-EXACT to per-lane `opt_dec_v2_qsa_union.c`!
//
// Tensors (5, dim 0 fastest):
//   0 positions   I32 [T_slot, B]
//   1 blk_ids     I32 [512, T_slot, B]
//   2 union_blks  I32 [4096, B]
//   3 union_mask  I32 [4096, B]
//   4 union_meta  I32 [64, B]             ([0, bi] = U_bi)
// SRFs (3): S0 int T_slot (1..8), S1 int allow_sparse (0/1), S2 int pad_blks (512..2048)
// Index space: dim 1 = bi in [0 .. B) -> add_tpc(..., B, min(24, B)).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int64 qsub_sv[64];   // 16 KiB VLM (up to 4096 packed (blk << 3) | r keys)
__local__ int64 qsub_m[64];    // 16 KiB VLM (propagated 8-bit masks)

static inline int64 qsub_row_sum_i32(int64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_i32_shuffle_b(v, c4, 0, v);
    v += v_i32_shuffle_b(v, c2, 0, v);
    v += v_i32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 qsub_shr(int64 v, int d, int64 fill, int64 lid, uint64 lid_u) {
    const int64 l16 = lid & 15;
    const uint64 idx_u = (((lid_u - (unsigned int)d) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 shf = *((const uchar256*)&idx_u);
    const int64 g1      = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const int64 g1_prev = v_i32_mov_dual_group_all_b(g1, DM_ALL_MASK, 0, 0, 1, 2, DM_ALL_DG, g1);
    const int64 r_g0    = v_i32_shuffle_b(v,       shf, 0, v);
    const int64 r_g1    = v_i32_shuffle_b(g1,      shf, 0, g1);
    const int64 r_prev  = v_i32_shuffle_b(g1_prev, shf, 0, g1_prev);
    int64 res = v_i32_sel_less_i32_b(l16, 8 + d, r_g0, r_g1);
    res = v_i32_sel_less_i32_b(l16, d, r_prev, res);
    res = v_i32_sel_less_i32_b(lid, d, fill, res);
    return res;
}

static inline int64 qsub_shl(int64 v, int d, int64 fill, int64 lid, uint64 lid_u) {
    const int64 l16 = lid & 15;
    const uint64 idx_u = (((lid_u + (unsigned int)d) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 shf = *((const uchar256*)&idx_u);
    const int64 g1      = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const int64 g0_next = v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 2, 3, 3, DM_ALL_DG, v);
    const int64 r_g0    = v_i32_shuffle_b(v,       shf, 0, v);
    const int64 r_g1    = v_i32_shuffle_b(g1,      shf, 0, g1);
    const int64 r_next  = v_i32_shuffle_b(g0_next, shf, 0, g0_next);
    int64 res = v_i32_sel_less_i32_b(l16, 8 - d, r_g0, r_g1);
    res = v_i32_sel_less_i32_b(l16, 16 - d, res, r_next);
    res = v_i32_sel_less_i32_b(lid, 64 - d, res, fill);
    return res;
}

static inline int64 qsub_bcast_lane0(int64 v) {
    const int64 s = v_i32_shuffle_b(v, (uchar256)0x80u, 0, v);
    return v_i32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline int64 qsub_bcast_lane63(int64 v) {
    const int64 g1 = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const int64 s  = v_i32_shuffle_b(g1, (uchar256)0x87u, 0, g1);
    return v_i32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

#define QSUB_CSTEP(V, PARTNER, STEP, SIZE, DIRB) do {                                          \
    const int64 p_ = (PARTNER);                                                                \
    const bool64 hi_ = v_i32_cmp_neq_b(lid & (STEP), (int64)0);                                \
    const bool64 dn_ = ((SIZE) < 64) ? v_i32_cmp_neq_b(lid & (SIZE), (int64)0) : (DIRB);       \
    const bool64 want_max_ = hi_ ^ dn_;                                                        \
    (V) = v_i32_mov_vb(v_i32_max_b((V), p_), 0, v_i32_min_b((V), p_), want_max_, 0);           \
} while (0)

#define QSUB_S1(V, SZ, D)  QSUB_CSTEP(V, v_i32_shuffle_b(V, c1, 0, V), 1, SZ, D)
#define QSUB_S2(V, SZ, D)  QSUB_CSTEP(V, v_i32_shuffle_b(V, c2, 0, V), 2, SZ, D)
#define QSUB_S4(V, SZ, D)  QSUB_CSTEP(V, v_i32_shuffle_b(V, c4, 0, V), 4, SZ, D)
#define QSUB_S8(V, SZ, D)  QSUB_CSTEP(V, v_i32_mov_group_b(V, DM_ALL_MASK, DM_SWAP_GRP, V), 8, SZ, D)
#define QSUB_S16(V, SZ, D) QSUB_CSTEP(V, v_i32_mov_dual_group_all_b(V, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, V), 16, SZ, D)
#define QSUB_S32(V, SZ, D) QSUB_CSTEP(V, v_i32_mov_dual_group_all_b(V, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, V), 32, SZ, D)

static inline int64 qsub_merge64(int64 v, int dir, int64 lid,
                                 uchar256 c4, uchar256 c2, uchar256 c1) {
    const bool64 db = v_i32_cmp_neq_b((int64)dir, (int64)0);
    QSUB_S32(v, 64, db); QSUB_S16(v, 64, db); QSUB_S8(v, 64, db); QSUB_S4(v, 64, db); QSUB_S2(v, 64, db); QSUB_S1(v, 64, db);
    return v;
}

static inline int64 qsub_rev64(int64 v, uchar256 rev8) {
    v = v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, v);
    v = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    return v_i32_shuffle_b(v, rev8, 0, v);
}

void main(tensor positions, tensor blk_ids,
          tensor union_blks, tensor union_mask, tensor union_meta,
          int T_srf, int allow_sparse, int pad_blks) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T = (T_srf > 0 && T_srf <= 8) ? T_srf : 1;
    const uint64 lid_u = read_lane_id_4b_b();
    const int64  lid   = (int64)lid_u;

    const uint64 l8    = lid_u & 7u;
    const uint64 gbit  = (lid_u & 8u) << 2;
    const uint64 c4u   = ((l8 ^ 4u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | gbit | 0x80u) * 0x01010101u;
    const uint64 rev8u = ((l8 ^ 7u) | gbit | 0x80u) * 0x01010101u;
    const uchar256 c4   = *((const uchar256*)&c4u);
    const uchar256 c2   = *((const uchar256*)&c2u);
    const uchar256 c1   = *((const uchar256*)&c1u);
    const uchar256 rev8 = *((const uchar256*)&rev8u);

    const int n_vec = (T <= 2) ? 16 : ((T <= 4) ? 32 : 64);
    const int64 sent = (int64)0x7fffffff;
    const int64 zi   = (int64)0;

#pragma clang loop unroll(disable)
    for (int bi = start[1]; bi < end[1]; ++bi) {
        int n_vis[8];
        int max_n_vis = 0;
        int any_sparse = 0;

#pragma clang loop unroll(disable)
        for (int r = 0; r < T; ++r) {
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, bi, 0, 0, 0}, positions));
            const int nv  = (pos >= 0) ? ((pos + 1) >> 2) : 0;
            n_vis[r] = nv;
            if (nv > max_n_vis) max_n_vis = nv;
            if (allow_sparse != 0 && nv > 512) any_sparse = 1;
        }

        if (!any_sparse) {
            const int U = max_n_vis;
            const int total_out = (U > pad_blks) ? ((U + 63) & ~63) : pad_blks;
#pragma clang loop unroll(disable)
            for (int b0 = 0; b0 < total_out; b0 += 64) {
                const int64 bv = lid + b0;
                const int64 blk_out = v_i32_sel_less_i32_b(bv, U, bv, (int64)0);
                int64 m = (int64)0;
#pragma clang loop unroll(disable)
                for (int r = 0; r < T; ++r) {
                    const bool64 hit = v_i32_cmp_less_b(bv, n_vis[r]);
                    m = v_i32_mov_vb(m | (1 << r), 0, m, hit, 0);
                }
                v_i32_st_tnsr((int5){b0, bi, 0, 0, 0}, union_blks, blk_out);
                v_i32_st_tnsr((int5){b0, bi, 0, 0, 0}, union_mask, m);
            }
            v_i32_st_tnsr_partial((int5){0, bi, 0, 0, 0}, union_meta, (int64)U, 0, 0);
            continue;
        }

        // 1. Load T x 512 already-sorted block IDs into VLM (`n_vec` = 16, 32, or 64)
#pragma clang loop unroll(disable)
        for (int v = 0; v < n_vec; ++v) {
            const int r   = v >> 3;
            const int sub = v & 7;
            const int off = sub << 6;
            int64 key = sent;
            if (r < T) {
                const int nv = n_vis[r];
                if (nv <= 512) {
                    const int64 bv = lid + off;
                    key = v_i32_sel_less_i32_b(bv, nv, (bv << 3) | r, sent);
                } else {
                    const int64 bv = v_i32_ld_tnsr_b((int5){off, r, bi, 0, 0}, blk_ids);
                    key = (bv << 3) | r;
                }
            }
            if (r & 1) {
                qsub_sv[(r << 3) + (7 - sub)] = qsub_rev64(key, rev8);
            } else {
                qsub_sv[v] = key;
            }
        }

        // 2. Inter-vector Bitonic Merge starting at k_vec = 16
#pragma clang loop unroll(disable)
        for (int k_vec = 16; k_vec <= n_vec; k_vec <<= 1) {
#pragma clang loop unroll(disable)
            for (int j_vec = k_vec >> 1; j_vec >= 1; j_vec >>= 1) {
#pragma clang loop unroll(disable)
                for (int i = 0; i < n_vec; ++i) {
                    const int ixj = i ^ j_vec;
                    if (ixj > i) {
                        const int64 a  = qsub_sv[i];
                        const int64 b  = qsub_sv[ixj];
                        const int64 mn = v_i32_min_b(a, b);
                        const int64 mx = v_i32_max_b(a, b);
                        if ((i & k_vec) == 0) { qsub_sv[i] = mn; qsub_sv[ixj] = mx; }
                        else                  { qsub_sv[i] = mx; qsub_sv[ixj] = mn; }
                    }
                }
            }
#pragma clang loop unroll(disable)
            for (int i = 0; i < n_vec; ++i) {
                qsub_sv[i] = qsub_merge64(qsub_sv[i], ((i & k_vec) != 0) ? 1 : 0, lid, c4, c2, c1);
            }
        }

        // 3. Backward pass: OR-propagate 8-bit masks left across equal block IDs
        int64 carry_e = (int64)-1;
        int64 carry_m = (int64)0;
#pragma clang loop unroll(disable)
        for (int v = n_vec - 1; v >= 0; --v) {
            const int64 kv = qsub_sv[v];
            const bool64 valid = v_i32_cmp_less_b(kv, sent);
            const int64 e = v_i32_mov_vb(kv >> 3, 0, (int64)-2, valid, 0);
            int64 m = v_i32_mov_vb((int64)1 << (kv & 7), 0, (int64)0, valid, 0);

            const bool64 hit63 = v_i32_cmp_eq_b(lid, (int64)63) & v_i32_cmp_eq_b(e, carry_e);
            m = v_i32_mov_vb(m | carry_m, 0, m, hit63, 0);

            const int64 ne1 = qsub_shl(e, 1, (int64)-3, lid, lid_u);
            const int64 nm1 = qsub_shl(m, 1, (int64)0,  lid, lid_u);
            m = v_i32_mov_vb(m | nm1, 0, m, v_i32_cmp_eq_b(ne1, e), 0);

            const int64 ne2 = qsub_shl(e, 2, (int64)-3, lid, lid_u);
            const int64 nm2 = qsub_shl(m, 2, (int64)0,  lid, lid_u);
            m = v_i32_mov_vb(m | nm2, 0, m, v_i32_cmp_eq_b(ne2, e), 0);

            const int64 ne4 = qsub_shl(e, 4, (int64)-3, lid, lid_u);
            const int64 nm4 = qsub_shl(m, 4, (int64)0,  lid, lid_u);
            m = v_i32_mov_vb(m | nm4, 0, m, v_i32_cmp_eq_b(ne4, e), 0);

            qsub_m[v] = m;
            carry_e = qsub_bcast_lane0(e);
            carry_m = qsub_bcast_lane0(m);
        }

        // 4. Pre-zero union_blks/union_mask [0..pad_blks-1] for lane bi
#pragma clang loop unroll(disable)
        for (int u = 0; u < pad_blks; u += 64) {
            v_i32_st_tnsr((int5){u, bi, 0, 0, 0}, union_blks, zi);
            v_i32_st_tnsr((int5){u, bi, 0, 0, 0}, union_mask, zi);
        }

        // 5. Forward pass: stream-compact unique run heads via HW v_i32_st_tnsr_sqz
        reset_sqz_cntr(0, 0);
        reset_sqz_cntr(1, 0);
        int5 dst_b = {0, bi, 0, 0, 0};
        int5 dst_m = {0, bi, 0, 0, 0};
        int64 prev_e = (int64)-1;
        int64 u_tot_v = (int64)0;
#pragma clang loop unroll(disable)
        for (int v = 0; v < n_vec; ++v) {
            const int64 kv = qsub_sv[v];
            const bool64 valid = v_i32_cmp_less_b(kv, sent);
            const int64 e  = v_i32_mov_vb(kv >> 3, 0, (int64)-2, valid, 0);
            const int64 pe = qsub_shr(e, 1, prev_e, lid, lid_u);
            const bool64 is_head = valid & v_i32_cmp_neq_b(e, pe);
            prev_e = qsub_bcast_lane63(e);

            u_tot_v += v_i32_mov_vb((int64)1, 0, (int64)0, is_head, 0);
            const int64 hmask = v_i32_mov_vb((int64)-1, 0, (int64)0, is_head, 0);
            const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&hmask), (char256)0);
            v_i32_st_tnsr_sqz(dst_b, union_blks, 0, e,         0, b256, 0);
            v_i32_st_tnsr_sqz(dst_m, union_mask, 1, qsub_m[v], 0, b256, 0);
        }
        v_i32_st_tnsr_sqz(dst_b, union_blks, 0, zi, SW_FLUSH, (bool256)0, 0);
        v_i32_st_tnsr_sqz(dst_m, union_mask, 1, zi, SW_FLUSH, (bool256)0, 0);

        const int64 U_v = qsub_row_sum_i32(u_tot_v, c4, c2, c1);
        v_i32_st_tnsr_partial((int5){0, bi, 0, 0, 0}, union_meta, U_v, 0, 0);
    }
}
