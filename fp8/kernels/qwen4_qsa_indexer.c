// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 QSA Exact 32-bit FP32 Top-512 Compressed-4 Block Selector + Token Expansion + Block Bitmask.
//
// 100% Pure-VRF (zero V->S transfers, LUT-free, < 24 KiB L1I-resident):
//   - Unified 2-level exact FP32 Radix-4 threshold (level 0 = Hi16, level 1 = Lo16):
//       * Caches up to 128 tiles (16,384 blocks = 64K ctx) of BOTH hi16 & lo16 in 64 KiB VLM (zero HBM reloads!).
//       * Streams seamlessly from `scores` for `t >= 128` -> supports arbitrary context lengths (128K, 256K+)!
//   - Exact lowest-block-index tie-breaking via parallel 128-lane prefix sum (`QIDX_EXACT_TAKE`).
//   - Dual hardware `v_i32_st_tnsr_sqz` single-pass emission (zero store-to-load hazards!):
//       * Counter A (0/2) emits exact 512 ascending `int32` block IDs into `blk_ids[0..511, r]`.
//       * Counter B (1/3) simultaneously expands each selected block `b` -> `{4b..4b+3}` into `tok_ids[0..2047, r]`,
//         then appends open causal tail `{4*N_vis .. pos}` + `-1` padding up to `2051`.
//   - Optional 1-bit/block bitmask `blk_mask[mask_words, r]` (with open tail block bit set) for MME sparse prefill!
//   - Dense fast path when `N_vis <= 512` (zero radix search!).
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 scores    F32 [N_cap, T]       non-negative ReLU-MQA block scores
//   1 positions I32 [T]              logical query positions `pos[r]`
//   2 blk_ids   I32 [512, T]         selected compressed block IDs (-1 padded if N_vis < 512)
//   3 tok_ids   I32 [2051, T]        expanded token IDs + causal tail (-1 padded up to 2051)
//   4 sel_lens  I32 [T]              exact valid token count per row (<= 2051)
//   5 blk_mask  I32 [mask_words, T]  optional 1-bit/block mask (written iff flags & 1)
// Scalar SRFs (1):
//   S0 int flags (bit 0: write_blk_mask; bit 1: skip_tok_ids)
// Index space: dim 1 = row r in [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define QIDX_CACHE_TILES 128  // 128 * 128 = 16,384 blocks = 64K ctx cached 100% in 64 KiB VLM (32 KiB hi + 32 KiB lo)
#define QIDX_K_BLK       512

__local__ ushort128 qidx_hi_cache[QIDX_CACHE_TILES];  // 32 KiB VLM
__local__ ushort128 qidx_lo_cache[QIDX_CACHE_TILES];  // 32 KiB VLM

typedef struct {
    ushort128 hi;
    ushort128 lo;
} qidx_u16p_t;

static inline ushort128 qidx_pack_u16_lo64(uint64 x) {
    const ushort128 s = *((const ushort128*)&x);
    ushort128 pk = v_u16_pack_b(s, SW_GROUP_0 | SW_STRIDE_2, s);
    pk = v_u16_pack_b(s, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline ushort128 qidx_pack_u16_128(uint64 u0, uint64 u1) {
    ushort128 p0 = qidx_pack_u16_lo64(u0);
    const ushort128 p1 = qidx_pack_u16_lo64(u1);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline uint64 qidx_ld_score64(tensor scores, int row, int b0, int n_vis) {
    const float64 z0 = 0.0f;
    const int rem = n_vis - b0;
    float64 f = z0;
    if (rem >= 64) {
        f = v_f32_max_b(v_f32_ld_tnsr_b((int5){b0, row, 0, 0, 0}, scores), z0);
    } else if (rem > 0) {
        f = v_f32_max_b(v_f32_ld_tnsr_partial_b((int5){b0, row, 0, 0, 0}, scores, rem - 1, 0, 0, z0), z0);
    }
    return as_uint64(f);
}

static inline qidx_u16p_t qidx_get_tile(tensor scores, int row, int t, int n_vis) {
    qidx_u16p_t res;
    if (t < QIDX_CACHE_TILES) {
        res.hi = qidx_hi_cache[t];
        res.lo = qidx_lo_cache[t];
    } else {
        const int b0 = t << 7;
        const uint64 u0 = qidx_ld_score64(scores, row, b0,      n_vis);
        const uint64 u1 = qidx_ld_score64(scores, row, b0 + 64, n_vis);
        res.hi = qidx_pack_u16_128(u0 >> 16, u1 >> 16);
        res.lo = qidx_pack_u16_128(u0, u1);
    }
    return res;
}

static inline int64 qidx_sum_bcast_i32(int64 v, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, sh4, 0, 0);
    v += v_i32_shuffle_b(v, sh2, 0, 0);
    v += v_i32_shuffle_b(v, sh1, 0, 0);
    return v;
}

#define QIDX_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                        \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V0) += v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V1) += v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V2) += v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V0) += v_i32_shuffle_b((V0), (SH4), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH4), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH4), 0, 0);                                                                \
    (V0) += v_i32_shuffle_b((V0), (SH2), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH2), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH2), 0, 0);                                                                \
    (V0) += v_i32_shuffle_b((V0), (SH1), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH1), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH1), 0, 0);                                                                \
} while (0)

#define QIDX_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                                \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                                 \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define QIDX_SHUF_U16(X, MAP)                                                                                  \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))
#define QIDX_SHR_MAP(BYTES) (grp_b | ((lane_1b - (unsigned char)(BYTES)) & (unsigned char)31u))

#define QIDX_EXACT_TAKE(IS_GT, IS_EQ, TAKE_OUT) do {                                                           \
    const ushort128 eqc__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IS_EQ), 0);                                   \
    ushort128 ps__ = eqc__;                                                                                    \
    ps__ = v_u16_add_vb(ps__, QIDX_SHUF_U16(ps__, QIDX_SHR_MAP(2)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u), 0); \
    ps__ = v_u16_add_vb(ps__, QIDX_SHUF_U16(ps__, QIDX_SHR_MAP(4)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u), 0); \
    ps__ = v_u16_add_vb(ps__, QIDX_SHUF_U16(ps__, QIDX_SHR_MAP(8)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u), 0); \
    ps__ = v_u16_add_vb(ps__, QIDX_SHUF_U16(ps__, QIDX_SHR_MAP(16)), 0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u), 0); \
    const ushort128 gtot__ = QIDX_SHUF_U16(ps__, sh_bcast15);                                                  \
    const ushort128 gsw__ = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                            \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                                       \
    ushort128 dgt__ = gtot__ + gsw__;                                                                          \
    dgt__ += QIDX_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                           \
    dgt__ += QIDX_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                           \
    ps__ += QIDX_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                            \
    const ushort128 pseq__ = ps__ - eqc__;                                                                     \
    const ushort128 toteq__ = QIDX_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                          \
    (TAKE_OUT) = (IS_GT) | ((IS_EQ) & v_u16_cmp_less_b(pseq__, rem_eq_v));                                     \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq__, rem_eq_v - toteq__, z16);                                \
} while (0)

#define QIDX_SQZ_BLK_ST(PAIR, COORD, TNSR, VAL, PRED) do {                                                     \
    if ((PAIR) == 0) v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (VAL), 0, (PRED), 0);                               \
    else             v_i32_st_tnsr_sqz((COORD), (TNSR), 2, (VAL), 0, (PRED), 0);                               \
} while (0)

#define QIDX_SQZ_TOK_ST(PAIR, COORD, TNSR, VAL, PRED) do {                                                     \
    if ((PAIR) == 0) v_i32_st_tnsr_sqz((COORD), (TNSR), 1, (VAL), 0, (PRED), 0);                               \
    else             v_i32_st_tnsr_sqz((COORD), (TNSR), 3, (VAL), 0, (PRED), 0);                               \
} while (0)

static inline uint64 qidx_mask64_to_2w(int64 m64, uint64 bit_w, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    uint64 w = (uint64)m64 & bit_w;
    w |= v_u32_mov_dual_group_all_b(w, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    w |= v_u32_mov_group_b(w, DM_ALL_MASK, DM_SWAP_GRP, 0);
    w |= v_u32_shuffle_b(w, sh4, 0, 0);
    w |= v_u32_shuffle_b(w, sh2, 0, 0);
    w |= v_u32_shuffle_b(w, sh1, 0, 0);
    return w;
}

void main(tensor scores, tensor positions, tensor blk_ids, tensor tok_ids, tensor sel_lens, tensor blk_mask,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_mask = flags & 1;
    const int do_tok_ids = ((flags >> 1) & 1) == 0;
    const int mask_words = write_mask ? get_dim_size(blk_mask, 0) : 0;

    const int64 lane_i = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    const uint64 rep4_u = (((lanes_u >> 2) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 sh_rep4 = *((const uchar256*)&rep4_u);
    const bool64 use_bv_rep4 = v_u32_cmp_eq_b((lanes_u >> 3) & 1u, (lanes_u >> 5) & 1u);
    const uint64 bit_w = (uint64)1u << (lanes_u & 31u);

    const uchar256 lane_1b = read_lane_id_1b_b();
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
    const ushort128 z16 = (ushort128)0u;
    const bool128 all_true128 = v_u16_cmp_eq_b(z16, z16);

    int sqz_pair = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), 0);
            continue;
        }
        const int total_toks = pos + 1;
        const int n_vis = total_toks >> 2;
        const int tail_cnt = total_toks & 3;
        const int sel_len = (n_vis <= QIDX_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // ---- Fast Dense Path: N_vis <= 512 (no top-k needed!) ----
        if (n_vis <= QIDX_K_BLK) {
            for (int k = 0; k < 512; k += 64) {
                const int64 bv = lane_i + k;
                const int64 out_b = v_i32_sel_less_i32_b(bv, n_vis, bv, (int64)-1);
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, out_b);
            }
            if (do_tok_ids) {
                for (int w = 0; w < 2048; w += 64) {
                    const int64 tv = lane_i + w;
                    const int64 out_t = v_i32_sel_less_i32_b(tv, total_toks, tv, (int64)-1);
                    v_i32_st_tnsr((int5){w, r, 0, 0, 0}, tok_ids, out_t);
                }
                for (int u = 0; u < 3; ++u) {
                    const int tid = 2048 + u;
                    s_i32_st_g((__global__ int*)gen_addr((int5){tid, r, 0, 0, 0}, tok_ids), (tid < total_toks) ? tid : -1);
                }
            }
            if (write_mask) {
                const int active_blks = n_vis + (tail_cnt > 0 ? 1 : 0);
                for (int w = 0; w < mask_words; ++w) {
                    const int b_lo = w << 5;
                    unsigned int bits = 0u;
                    if (b_lo + 32 <= active_blks) bits = 0xffffffffu;
                    else if (b_lo < active_blks) bits = (1u << (active_blks - b_lo)) - 1u;
                    s_i32_st_g((__global__ int*)gen_addr((int5){w, r, 0, 0, 0}, blk_mask), (int)bits);
                }
            }
            continue;
        }

        // ---- Sparse Path: N_vis > 512 (Pure-VRF Unified 2-Level Exact FP32 Radix-4 Top-512) ----
        const int n_tiles = (n_vis + 127) >> 7;
        const int full_tiles = n_vis >> 7;
        const int rem = n_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // 1. Load scores -> pack (hi16, lo16) into VLM cache (first 128 tiles = 64K ctx) + fused shift=14 hi counts!
        const ushort128 tr1_14 = (ushort128)0x4000u;
        const ushort128 tr2_14 = (ushort128)0x8000u;
        const ushort128 tr3_14 = (ushort128)0xc000u;
        short128 r1_14 = 0, r2_14 = 0, r3_14 = 0;

#pragma loop_unroll(1)
        for (int t = 0; t < n_tiles; ++t) {
            const int b0 = t << 7;
            const uint64 u0 = qidx_ld_score64(scores, r, b0,      n_vis);
            const uint64 u1 = qidx_ld_score64(scores, r, b0 + 64, n_vis);
            const ushort128 hi = qidx_pack_u16_128(u0 >> 16, u1 >> 16);
            if (t < QIDX_CACHE_TILES) {
                qidx_hi_cache[t] = hi;
                qidx_lo_cache[t] = qidx_pack_u16_128(u0, u1);
            }
            bool128 p1 = v_u16_cmp_geq_b(hi, tr1_14);
            bool128 p2 = v_u16_cmp_geq_b(hi, tr2_14);
            bool128 p3 = v_u16_cmp_geq_b(hi, tr3_14);
            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
            r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, p1, 0);
            r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, p2, 0);
            r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, p3, 0);
        }

        // 2. Unified 2-Level Pure-VRF Radix-4 Threshold (level 0 = Hi16, level 1 = Lo16) + exact `rem_eq_v`!
        ushort128 th_hi16 = z16;
        ushort128 th_lo16 = z16;
        int64 target_v = (int64)QIDX_K_BLK;

#pragma nounroll
        for (int level = 0; level < 2; ++level) {
            uint64 th_u = 0;
#pragma loop_unroll(1)
            for (int shift = 14; shift >= 0; shift -= 2) {
                const uint64 t1_32 = th_u | ((uint64)1u << shift);
                const uint64 t2_32 = th_u | ((uint64)2u << shift);
                const uint64 t3_32 = th_u | ((uint64)3u << shift);
                short128 c1 = 0, c2 = 0, c3 = 0;
                if (level == 0 && shift == 14) {
                    c1 = r1_14; c2 = r2_14; c3 = r3_14;
                } else {
                    const uint64 t1_d = t1_32 | (t1_32 << 16);
                    const uint64 t2_d = t2_32 | (t2_32 << 16);
                    const uint64 t3_d = t3_32 | (t3_32 << 16);
                    const ushort128 tr1 = *((const ushort128*)&t1_d);
                    const ushort128 tr2 = *((const ushort128*)&t2_d);
                    const ushort128 tr3 = *((const ushort128*)&t3_d);
#pragma loop_unroll(1)
                    for (int t = 0; t < n_tiles; ++t) {
                        const qidx_u16p_t tp = qidx_get_tile(scores, r, t, n_vis);
                        const ushort128 kv = (level == 0) ? tp.hi : tp.lo;
                        bool128 em = (level == 0) ? all_true128 : v_u16_cmp_eq_b(tp.hi, th_hi16);
                        if (t == full_tiles) em &= rem_ok;
                        c1 = v_i16_add_vb(c1, 1, 0, c1, em & v_u16_cmp_geq_b(kv, tr1), 0);
                        c2 = v_i16_add_vb(c2, 1, 0, c2, em & v_u16_cmp_geq_b(kv, tr2), 0);
                        c3 = v_i16_add_vb(c3, 1, 0, c3, em & v_u16_cmp_geq_b(kv, tr3), 0);
                    }
                }
                const int128 w1 = convert_short128_to_int128(c1, 0);
                const int128 w2 = convert_short128_to_int128(c2, 0);
                const int128 w3 = convert_short128_to_int128(c3, 0);
                int64 s1 = w1.v1 + w1.v2;
                int64 s2 = w2.v1 + w2.v2;
                int64 s3 = w3.v1 + w3.v2;
                QIDX_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
                th_u = v_u32_sel_geq_i32_b(s1, target_v, t1_32, th_u);
                th_u = v_u32_sel_geq_i32_b(s2, target_v, t2_32, th_u);
                th_u = v_u32_sel_geq_i32_b(s3, target_v, t3_32, th_u);
            }
            const uint64 th_d = th_u | (th_u << 16);
            const ushort128 th16 = *((const ushort128*)&th_d);
            if (level == 0) th_hi16 = th16;
            else            th_lo16 = th16;

            short128 gt_acc = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < n_tiles; ++t) {
                const qidx_u16p_t tp = qidx_get_tile(scores, r, t, n_vis);
                const ushort128 kv = (level == 0) ? tp.hi : tp.lo;
                bool128 em = (level == 0) ? all_true128 : v_u16_cmp_eq_b(tp.hi, th_hi16);
                if (t == full_tiles) em &= rem_ok;
                gt_acc = v_i16_add_vb(gt_acc, 1, 0, gt_acc, em & v_u16_cmp_grt_b(kv, th16), 0);
            }
            const int128 gtw = convert_short128_to_int128(gt_acc, 0);
            const int64 gt_v = qidx_sum_bcast_i32(gtw.v1 + gtw.v2, sh4, sh2, sh1);
            target_v = v_i32_max_b(target_v - gt_v, (int64)0);
        }

        const uint64 rem_eq_32 = (uint64)target_v;
        const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

        // 3. Pass B: Single-pass dual hardware squeeze-store (`blk_ids` + `tok_ids`) + optional `blk_mask`!
        const int pair_id = sqz_pair++ & 1;
        const int5 dst_blk = (int5){0, r, 0, 0, 0};
        const int5 dst_tok = (int5){0, r, 0, 0, 0};
        if (pair_id == 0) {
            reset_sqz_cntr(0, 0);
            if (do_tok_ids) reset_sqz_cntr(1, 0);
        } else {
            reset_sqz_cntr(2, 0);
            if (do_tok_ids) reset_sqz_cntr(3, 0);
        }

#pragma loop_unroll(1)
        for (int t = 0; t < n_tiles; ++t) {
            const qidx_u16p_t tp = qidx_get_tile(scores, r, t, n_vis);
            bool128 igt_hi = v_u16_cmp_grt_b(tp.hi, th_hi16);
            bool128 ieq_hi = v_u16_cmp_eq_b(tp.hi, th_hi16);
            if (t == full_tiles) { igt_hi &= rem_ok; ieq_hi &= rem_ok; }
            const bool128 igt = igt_hi | (ieq_hi & v_u16_cmp_grt_b(tp.lo, th_lo16));
            const bool128 ieq = ieq_hi & v_u16_cmp_eq_b(tp.lo, th_lo16);

            bool128 tk;
            QIDX_EXACT_TAKE(igt, ieq, tk);

            const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
            const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
            const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
            const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);

            const int base = t << 7;
            QIDX_SQZ_BLK_ST(pair_id, dst_blk, blk_ids, lane_i + base,      blo);
            QIDX_SQZ_BLK_ST(pair_id, dst_blk, blk_ids, lane_i + base + 64, bhi);

            if (do_tok_ids) {
                const int tok_base = base << 2;
#pragma nounroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int64 mh = (h2 == 0) ? m32.v1 : m32.v2;
                    const int tb_h = tok_base + (h2 << 8);
#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        int64 bv;
                        if (dg == 0)      bv = v_i32_mov_dual_group_all_b(mh, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                        else if (dg == 1) bv = v_i32_mov_dual_group_all_b(mh, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
                        else if (dg == 2) bv = v_i32_mov_dual_group_all_b(mh, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                        else              bv = v_i32_mov_dual_group_all_b(mh, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                        const int64 bsw = v_i32_mov_group_b(bv, DM_ALL_MASK, DM_SWAP_GRP, 0);
                        const int64 mg  = v_i32_mov_vb(bv, 0, bsw, use_bv_rep4, 0);
                        const int64 rep = v_i32_shuffle_b(mg, sh_rep4, 0, 0);
                        const bool256 tp_b = v_i8_cmp_neq_b(*((const char256*)&rep), (char256)0);
                        QIDX_SQZ_TOK_ST(pair_id, dst_tok, tok_ids, lane_i + tb_h + (dg << 6), tp_b);
                    }
                }
            }

            if (write_mask) {
                int64 mv1 = m32.v1;
                int64 mv2 = m32.v2;
                if (tail_cnt > 0 && (n_vis >> 7) == t) {
                    const int bt_in = n_vis & 127;
                    if (bt_in < 64) {
                        mv1 = v_i32_mov_vb((int64)-1, 0, mv1, v_i32_cmp_eq_b(lane_i, bt_in), 0);
                    } else {
                        mv2 = v_i32_mov_vb((int64)-1, 0, mv2, v_i32_cmp_eq_b(lane_i, bt_in - 64), 0);
                    }
                }
                const uint64 w01 = qidx_mask64_to_2w(mv1, bit_w, sh4, sh2, sh1);
                const uint64 w23 = qidx_mask64_to_2w(mv2, bit_w, sh4, sh2, sh1);
                const uint64 w0 = v_u32_mov_dual_group_all_b(w01, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const uint64 w1 = v_u32_mov_dual_group_all_b(w01, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                const uint64 w2 = v_u32_mov_dual_group_all_b(w23, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const uint64 w3 = v_u32_mov_dual_group_all_b(w23, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                uint64 out4 = v_u32_sel_eq_i32_b(lane_i, 1, w1, w0);
                out4 = v_u32_sel_eq_i32_b(lane_i, 2, w2, out4);
                out4 = v_u32_sel_eq_i32_b(lane_i, 3, w3, out4);
                const int w_base = t << 2;
                const int w_left = mask_words - w_base;
                if (w_left > 0) {
                    const int st_n = (w_left >= 4) ? 3 : (w_left - 1);
                    v_u32_st_tnsr_partial((int5){w_base, r, 0, 0, 0}, blk_mask, out4, st_n, 0);
                }
            }
        }
        if (pair_id == 0) {
            v_i32_st_tnsr_sqz(dst_blk, blk_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
            if (do_tok_ids) v_i32_st_tnsr_sqz(dst_tok, tok_ids, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
        } else {
            v_i32_st_tnsr_sqz(dst_blk, blk_ids, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
            if (do_tok_ids) v_i32_st_tnsr_sqz(dst_tok, tok_ids, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
        }
        if (do_tok_ids) {
            const int tail_start = n_vis << 2;
            for (int u = 0; u < 3; ++u) {
                const int val = (u < tail_cnt) ? (tail_start + u) : -1;
                s_i32_st_g((__global__ int*)gen_addr((int5){2048 + u, r, 0, 0, 0}, tok_ids), val);
            }
        }
        if (write_mask) {
            int w_zero = n_tiles << 2;
            if (tail_cnt > 0 && (n_vis & 127) == 0 && w_zero < mask_words) {
                s_i32_st_g((__global__ int*)gen_addr((int5){w_zero, r, 0, 0, 0}, blk_mask), 1);
                ++w_zero;
            }
            for (int w = w_zero; w < mask_words; ++w) {
                s_i32_st_g((__global__ int*)gen_addr((int5){w, r, 0, 0, 0}, blk_mask), 0);
            }
        }
    }
}
