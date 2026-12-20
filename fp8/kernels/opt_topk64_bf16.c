// SPDX-License-Identifier: Apache-2.0
// Phase P2: 24-TPC 2-Stage Exact GPU Top-64 Extractor + Presence/Repetition Penalty Bitset + Exact Max/LogSumExp
// for Qwen4-35B-A3B-FP8 (V = 248,320, T in 1..8, LUT-free uses_hw_lut = 0, < 32 KiB .text).
//
// Eliminates 4 MB BF16 D2H transfer (~390 us) + CPU 248K full-vocab scan (~150-320 us) -> 4 KB D2H (< 15 us)!
//
// Modes (flags & 1):
//   Stage 1 (flags & 1 == 0): 24-TPC partitioned exact Top-64 (grid R = T * n_parts_per_tile, e.g. T * 24 on 24 TPCs).
//     - Supports BOTH raw BF16 logits (fold_dq = 0) AND FP8-scaled logits (fold_dq = 1, sx * sw_int)!
//     - Supports optional 31 KB GPU presence-penalty bitset (pen_enable = (flags >> 2) & 1):
//       248,320 bits = 7,760 uint32 words; bit (tok & 31) of word (tok >> 5) marks history membership.
//       Applies exact repetition_penalty (if != 1.0f) then presence_penalty (if != 0.0f) in F32 BEFORE Top-64 & stats!
//     - Optional exact full-vocab logsumexp accumulation (compute_lse = (flags >> 3) & 1).
//     - Squeezes EXACTLY 64 (f32_bits, i32_id) pairs per (part, row) into [64, n_parts_total, T].
//
//   Stage 2 (flags & 1 == 1): T TPCs (1 per row) pure-VPU exact 64-way merge across n_parts_total (<= 24) parts:
//     - Outputs sorted descending Top-64 F32 logits [64, T] and I32 token IDs [64, T] with exact lowest-ID tie-breaking!
//     - Outputs out_stats F32 [2, T]: [0, r] = exact max_logit, [1, r] = exact full-vocab logsumexp (when compute_lse=1).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   Stage 1: 0 logits BF16 [V_tile, T], 1 dq_sx F32 [1, R_sx], 2 dq_sw F32 [V_tile] (s_int),
//            3 pen_bitset U32 [V_tile / 32], 4 part_vals I32 [64, n_parts_total, T],
//            5 part_ids I32 [64, n_parts_total, T], 6 part_stats F32 [2, n_parts_total, T], 7 dummy
//   Stage 2: 0 part_vals F32 [64, n_parts_total, T], 1 part_ids I32 [64, n_parts_total, T],
//            2 part_stats F32 [2, n_parts_total, T], 3 dummy,
//            4 out_vals F32 [64, T], 5 out_ids I32 [64, T], 6 out_stats F32 [2, T], 7 dummy
//
// Scalar SRFs (6):
//   S0 int   p0          Stage 1: vocab_off; Stage 2: n_parts_total (24)
//   S1 int   p1          Stage 1: (n_parts_per_tile << 16) | (part_out_base << 8) | sx_row_off; Stage 2: 0
//   S2 int   flags       bit 0: stage (0/1), bit 1: fold_dq, bit 2: pen_enable, bit 3: compute_lse
//   S3 float pres_pen    presence penalty (subtracted when bitset bit == 1)
//   S4 float rep_pen     repetition penalty (x > 0 ? x * inv_rep : x * rep when bitset bit == 1)
//   S5 float inv_rep_pen 1.0f / rep_pen
#pragma clang fp contract(off)

#include "direct_math.h"

#define TK64_CACHE_TILES 112  // 112 * 128 = 14,336 elems/part (V=248320/24 = 81 tiles <= 112; 56 KiB <= 64 KiB VLM!)

// Shared VLM arena: 56 KiB total (< 64 KiB Gaudi2 VLM).
// Stage 1 uses tk64_hi_cache[0..111] & tk64_lo_cache[0..111];
// Stage 2 reuses tk64_hi_cache[0..23] as float64 v[24] and tk64_hi_cache[24..47] as int64 id[24]!
__local__ ushort128 tk64_hi_cache[TK64_CACHE_TILES];  // 28 KiB VLM
__local__ ushort128 tk64_lo_cache[TK64_CACHE_TILES];  // 28 KiB VLM

static inline ushort128 tk64_pack_u16_lo64(uint64 x) {
    const ushort128 s = *((const ushort128*)&x);
    ushort128 pk = v_u16_pack_b(s, SW_GROUP_0 | SW_STRIDE_2, s);
    pk = v_u16_pack_b(s, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline ushort128 tk64_pack_u16_128(uint64 u0, uint64 u1) {
    ushort128 p0 = tk64_pack_u16_lo64(u0);
    const ushort128 p1 = tk64_pack_u16_lo64(u1);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline uint64 tk64_f32_to_ord_u32(float64 x) {
    const int64 bits = as_int64(x);
    const uint64 mask = as_uint64(bits >> 31) | (uint64)0x80000000u;
    return as_uint64(bits) ^ mask;
}

static inline int64 tk64_ord_u32_to_f32_bits(uint64 u) {
    const int64 s = ~(as_int64(u) >> 31);
    const uint64 mask = as_uint64(s) | (uint64)0x80000000u;
    return as_int64(u ^ mask);
}

static inline float64 tk64_log_pos_f32(float64 x) {
    const int64 xi = as_int64(x);
    const int64 e  = ((xi >> 23) & (int64)0xff) - (int64)127;
    const float64 m = as_float64((xi & (int64)0x007fffff) | (int64)0x3f800000);
    return v_convert_i32_to_f32_b(e, 0) * 0.69314718056f + dm_log1p_01(m - 1.0f);
}

#define TK64_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                        \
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

#define TK64_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                                \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                                 \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define TK64_SHUF_U16(X, MAP)                                                                                  \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define TK64_EXACT_TAKE(IS_GT, IS_EQ, TAKE_OUT) do {                                                           \
    const ushort128 eqc__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IS_EQ), 0);                                   \
    ushort128 ps__ = eqc__;                                                                                    \
    ps__ = v_u16_add_vb(ps__, TK64_SHUF_U16(ps__, sh_r2),  0, ps__, ge1_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, TK64_SHUF_U16(ps__, sh_r4),  0, ps__, ge2_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, TK64_SHUF_U16(ps__, sh_r8),  0, ps__, ge4_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, TK64_SHUF_U16(ps__, sh_r16), 0, ps__, ge8_m, 0);                                 \
    const ushort128 gtot__ = TK64_SHUF_U16(ps__, sh_bcast15);                                                  \
    const ushort128 gsw__ = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                            \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                                       \
    ushort128 dgt__ = gtot__ + gsw__;                                                                          \
    dgt__ += TK64_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                           \
    dgt__ += TK64_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                           \
    ps__ += TK64_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                            \
    const ushort128 pseq__ = ps__ - eqc__;                                                                     \
    const ushort128 toteq__ = TK64_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                          \
    (TAKE_OUT) = (IS_GT) | ((IS_EQ) & v_u16_cmp_less_b(pseq__, rem_eq_v));                                     \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq__, rem_eq_v - toteq__, z16);                                \
} while (0)

#define TK64_MAX_PAIR(VA, IA, VB, IB, VO, IO) do {                                                             \
    const bool64 bgt__ = v_f32_cmp_grt_b((VB), (VA));                                                          \
    const bool64 beq__ = v_f32_cmp_eq_b((VB), (VA));                                                           \
    const bool64 ilt__ = v_i32_cmp_less_b((IB), (IA));                                                         \
    const bool64 pick_b__ = bgt__ | (beq__ & ilt__);                                                           \
    (VO) = v_f32_mov_vb((VB), 0, (VA), pick_b__, 0);                                                           \
    (IO) = v_i32_mov_vb((IB), 0, (IA), pick_b__, 0);                                                           \
} while (0)

static inline void tk64_emit_tile(ushort128 hi, ushort128 lo, bool128 tk,
                                  int64 idx_base, int64 lane2x, int5 dst_c, int pair_id,
                                  tensor t4, tensor t5) {
    const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
    const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
    const bool256 be = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
    const bool256 bo = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
    const uint128 hw = convert_ushort128_to_uint128(hi, SW_LINEAR);
    const uint128 lw = convert_ushort128_to_uint128(lo, SW_LINEAR);
    const int64 fe = tk64_ord_u32_to_f32_bits((hw.v1 << 16) | lw.v1);
    const int64 fo = tk64_ord_u32_to_f32_bits((hw.v2 << 16) | lw.v2);
    const int64 ie = idx_base + lane2x;
    const int64 io = ie + 1;
    if (pair_id == 0) {
        v_i32_st_tnsr_sqz(dst_c, t4, 0, fe, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 0, fo, 0, bo, 0);
        v_i32_st_tnsr_sqz(dst_c, t5, 1, ie, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t5, 1, io, 0, bo, 0);
    } else {
        v_i32_st_tnsr_sqz(dst_c, t4, 2, fe, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 2, fo, 0, bo, 0);
        v_i32_st_tnsr_sqz(dst_c, t5, 3, ie, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t5, 3, io, 0, bo, 0);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7,
          int p0, int p1, int flags, float pres_pen, float rep_pen, float inv_rep_pen) {
    (void)t7;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int stage       = flags & 1;
    const int fold_dq     = (flags >> 1) & 1;
    const int pen_enable  = (flags >> 2) & 1;
    const int compute_lse = (flags >> 3) & 1;
    const float ninf_s    = -3.402823466e38f;
    const float64 ninf_v  = (float64)ninf_s;
    const float64 z0      = 0.0f;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_i   = as_int64(lanes_u);
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u   = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    if (stage == 0) {
        const int V = get_dim_size(t0, 0);
        const int n_blks = V >> 7;
        const int vocab_off = p0;
        const int n_parts = ((p1 >> 16) & 0xff) > 0 ? ((p1 >> 16) & 0xff) : 24;
        const int part_out_base = (p1 >> 8) & 0xff;
        const int sx_row_off = p1 & 0xff;

        const int has_rep  = pen_enable && (rep_pen != 1.0f);
        const int has_pres = pen_enable && (pres_pen != 0.0f);
        const int do_pen   = has_rep || has_pres;
        const float64 pres_v    = (float64)pres_pen;
        const float64 rep_v     = (float64)rep_pen;
        const float64 inv_rep_v = (float64)inv_rep_pen;

        // Dual-group bitmasks: DG 0..3 map 1-to-1 to the 4 uint32 bitset words of a 128-token tile!
        const uint64 bit_even = (uint64)1u << ((lanes_u & 15u) << 1);
        const uint64 bit_odd  = bit_even << 1;

        const int64 lane2x = lane_i << 1;
        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
        const bool128 ge1_m = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
        const bool128 ge2_m = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
        const bool128 ge4_m = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
        const bool128 ge8_m = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
        const uchar256 sh_r2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
        const uchar256 sh_r4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 sh_r8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 sh_r16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 z16 = (ushort128)0u;
        const int64 target_v = (int64)64;

        int sqz_pair = 0;

        for (int work = start[1]; work < end[1]; ++work) {
            const int r    = work / n_parts;
            const int part = work - r * n_parts;
            const int b_beg = (n_blks * part) / n_parts;
            const int b_end = (n_blks * (part + 1)) / n_parts;
            const int n_tiles = b_end - b_beg;
            const int c_beg = b_beg << 7;
            const int dst_part = part_out_base + part;

            if (n_tiles <= 0) {
                v_f32_st_tnsr((int5){0, dst_part, r, 0, 0}, t4, ninf_v);
                v_i32_st_tnsr((int5){0, dst_part, r, 0, 0}, t5, (int64)0x7fffffff);
                v_f32_st_tnsr_partial((int5){0, dst_part, r, 0, 0}, t6, v_f32_sel_eq_i32_b(lane_i, (int64)0, ninf_v, z0), 1, 0);
                continue;
            }

            float64 xs = 1.0f;
            if (fold_dq) {
                xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + sx_row_off, 0, 0, 0}, t1));
            }

            const ushort128 tr1_14 = (ushort128)0x4000u;
            const ushort128 tr2_14 = (ushort128)0x8000u;
            const ushort128 tr3_14 = (ushort128)0xc000u;
            short128 r1_a = 0, r2_a = 0, r3_a = 0;
            float64 pmax_v = ninf_v;
            const int n_t = (n_tiles <= TK64_CACHE_TILES) ? n_tiles : TK64_CACHE_TILES;

            // ---- Pass 0: Load BF16 + Optional FP8 Dequant + Optional Bitset Penalty -> VLM Cache + shift=14 + pmax ----
#pragma nounroll
            for (int ti = 0; ti < n_t; ++ti) {
                const int c = c_beg + (ti << 7);
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                float64 ve = a.v1;
                float64 vo = a.v2;
                if (fold_dq) {
                    ve *= xs * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, t2);
                    vo *= xs * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2);
                }
                if (do_pen) {
                    const int w_idx = c >> 5;
                    const unsigned int w0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_idx + 0, 0, 0, 0, 0}, t3));
                    const unsigned int w1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_idx + 1, 0, 0, 0, 0}, t3));
                    const unsigned int w2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_idx + 2, 0, 0, 0, 0}, t3));
                    const unsigned int w3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){w_idx + 3, 0, 0, 0, 0}, t3));
                    uint64 wv = (uint64)w0;
                    wv = v_u32_mov_dual_group_b((uint64)w1, DM_ALL_MASK, 0, 1, MkWr(1, 1), wv);
                    wv = v_u32_mov_dual_group_b((uint64)w2, DM_ALL_MASK, 0, 2, MkWr(1, 1), wv);
                    wv = v_u32_mov_dual_group_b((uint64)w3, DM_ALL_MASK, 0, 3, MkWr(1, 1), wv);
                    const bool64 pe = v_u32_cmp_neq_b(wv & bit_even, (uint64)0u);
                    const bool64 po = v_u32_cmp_neq_b(wv & bit_odd,  (uint64)0u);
                    if (has_rep) {
                        const float64 re = v_f32_sel_grt_f32_b(ve, z0, ve * inv_rep_v, ve * rep_v);
                        const float64 ro = v_f32_sel_grt_f32_b(vo, z0, vo * inv_rep_v, vo * rep_v);
                        ve = v_f32_mov_vb(re, 0, ve, pe, 0);
                        vo = v_f32_mov_vb(ro, 0, vo, po, 0);
                    }
                    if (has_pres) {
                        ve = v_f32_sub_vb(ve, pres_v, 0, ve, pe, 0);
                        vo = v_f32_sub_vb(vo, pres_v, 0, vo, po, 0);
                    }
                }
                pmax_v = v_f32_max_b(pmax_v, v_f32_max_b(ve, vo));
                const uint64 u0 = tk64_f32_to_ord_u32(ve);
                const uint64 u1 = tk64_f32_to_ord_u32(vo);
                const ushort128 hi = tk64_pack_u16_128(u0 >> 16, u1 >> 16);
                tk64_hi_cache[ti] = hi;
                tk64_lo_cache[ti] = tk64_pack_u16_128(u0, u1);
                r1_a = v_i16_add_vb(r1_a, 1, 0, r1_a, v_u16_cmp_geq_b(hi, tr1_14), 0);
                r2_a = v_i16_add_vb(r2_a, 1, 0, r2_a, v_u16_cmp_geq_b(hi, tr2_14), 0);
                r3_a = v_i16_add_vb(r3_a, 1, 0, r3_a, v_u16_cmp_geq_b(hi, tr3_14), 0);
            }

            // Store per-partition max_logit (+ optional exact sum_exp for full-vocab logsumexp!)
            const float64 pmax_r = dm_row_max(pmax_v);
            float64 psum_r = z0;
            if (compute_lse) {
                const float64 nm = -pmax_r;
                float64 se0 = z0, se1 = z0;
#pragma nounroll
                for (int ti = 0; ti < n_t; ++ti) {
                    const uint128 hw = convert_ushort128_to_uint128(tk64_hi_cache[ti], SW_LINEAR);
                    const uint128 lw = convert_ushort128_to_uint128(tk64_lo_cache[ti], SW_LINEAR);
                    const float64 fe = as_float64(tk64_ord_u32_to_f32_bits((hw.v1 << 16) | lw.v1));
                    const float64 fo = as_float64(tk64_ord_u32_to_f32_bits((hw.v2 << 16) | lw.v2));
                    se0 += dm_exp_f32(fe + nm);
                    se1 += dm_exp_f32(fo + nm);
                }
                psum_r = dm_row_sum(se0 + se1);
            }
            v_f32_st_tnsr_partial((int5){0, dst_part, r, 0, 0}, t6,
                                  v_f32_sel_eq_i32_b(lane_i, (int64)0, pmax_r, psum_r), 1, 0);

            // ---- Pass 1: 4x-Unrolled Dual-Acc Exact 16-bit Radix-4 for K=64 with FREE `hi_cnt` ----
            const int n_t4 = n_t & ~3;
            uint64 th_u = 0;
            int64 hi_cnt = 0;
            {
                const int128 w1 = convert_short128_to_int128(r1_a, 0);
                const int128 w2 = convert_short128_to_int128(r2_a, 0);
                const int128 w3 = convert_short128_to_int128(r3_a, 0);
                int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
                TK64_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
                hi_cnt = s1;
                const bool64 g1 = v_i32_cmp_geq_b(s1, target_v);
                th_u = v_u32_mov_vb((uint64)0x4000u, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(s2,       0, hi_cnt, g1, 0);
                const bool64 g2 = v_i32_cmp_geq_b(s2, target_v);
                th_u = v_u32_mov_vb((uint64)0x8000u, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(s3,       0, hi_cnt, g2, 0);
                const bool64 g3 = v_i32_cmp_geq_b(s3, target_v);
                th_u = v_u32_mov_vb((uint64)0xc000u, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb((int64)0, 0, hi_cnt, g3, 0);
            }

#pragma nounroll
            for (int shift = 12; shift >= 0; shift -= 2) {
                const uint64 t1_32 = th_u | ((uint64)1u << shift);
                const uint64 t2_32 = th_u | ((uint64)2u << shift);
                const uint64 t3_32 = th_u | ((uint64)3u << shift);
                const uint64 t1_d = t1_32 | (t1_32 << 16);
                const uint64 t2_d = t2_32 | (t2_32 << 16);
                const uint64 t3_d = t3_32 | (t3_32 << 16);
                const ushort128 tr1 = *((const ushort128*)&t1_d);
                const ushort128 tr2 = *((const ushort128*)&t2_d);
                const ushort128 tr3 = *((const ushort128*)&t3_d);

                short128 c1a = 0, c2a = 0, c3a = 0;
                short128 c1b = 0, c2b = 0, c3b = 0;
#pragma nounroll
                for (int ti = 0; ti < n_t4; ti += 4) {
                    const ushort128 k0 = tk64_hi_cache[ti + 0], k1 = tk64_hi_cache[ti + 1];
                    const ushort128 k2 = tk64_hi_cache[ti + 2], k3 = tk64_hi_cache[ti + 3];
                    c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                    c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                    c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                    c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k1, tr1), 0);
                    c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k1, tr2), 0);
                    c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k1, tr3), 0);
                    c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k2, tr1), 0);
                    c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k2, tr2), 0);
                    c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k2, tr3), 0);
                    c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k3, tr1), 0);
                    c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k3, tr2), 0);
                    c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k3, tr3), 0);
                }
#pragma nounroll
                for (int ti = n_t4; ti < n_t; ++ti) {
                    const ushort128 kv = tk64_hi_cache[ti];
                    c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(kv, tr1), 0);
                    c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(kv, tr2), 0);
                    c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(kv, tr3), 0);
                }
                const int128 w1 = convert_short128_to_int128(c1a + c1b, 0);
                const int128 w2 = convert_short128_to_int128(c2a + c2b, 0);
                const int128 w3 = convert_short128_to_int128(c3a + c3b, 0);
                int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
                TK64_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);

                const int64 prev_hi = hi_cnt;
                hi_cnt = s1;
                const bool64 g1 = v_i32_cmp_geq_b(s1, target_v);
                th_u = v_u32_mov_vb(t1_32, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(s2,      0, hi_cnt, g1, 0);
                const bool64 g2 = v_i32_cmp_geq_b(s2, target_v);
                th_u = v_u32_mov_vb(t2_32, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(s3,      0, hi_cnt, g2, 0);
                const bool64 g3 = v_i32_cmp_geq_b(s3, target_v);
                th_u = v_u32_mov_vb(t3_32, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb(prev_hi, 0, hi_cnt, g3, 0);
            }

            const uint64 th_d = th_u | (th_u << 16);
            const ushort128 th_hi16 = *((const ushort128*)&th_d);
            const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
            const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
            ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

            // ---- Pass 2: Dual Hardware Squeeze-Store -> EXACTLY 64 F32 (val_bits, id) pairs! ----
            const int pair_id = sqz_pair++ & 1;
            const int5 dst_c = (int5){0, dst_part, r, 0, 0};
            if (pair_id == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else              { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

            const int64 base_off = (int64)(c_beg + vocab_off);
#pragma nounroll
            for (int ti = 0; ti < n_t; ++ti) {
                const ushort128 hi0 = tk64_hi_cache[ti];
                const ushort128 lo0 = tk64_lo_cache[ti];
                const bool128 igt0 = v_u16_cmp_grt_b(hi0, th_hi16);
                const bool128 ieq0 = v_u16_cmp_eq_b(hi0, th_hi16);
                bool128 tk0;
                TK64_EXACT_TAKE(igt0, ieq0, tk0);
                tk64_emit_tile(hi0, lo0, tk0, base_off + (int64)(ti << 7), lane2x, dst_c, pair_id, t4, t5);
            }
            if (pair_id == 0) {
                v_i32_st_tnsr_sqz(dst_c, t4, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t5, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
            } else {
                v_i32_st_tnsr_sqz(dst_c, t4, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t5, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
            }
        }
    } else {
        // ---- Stage 2: Pure-VPU Exact 64-Way Merge across n_parts_total (<= 24) + Exact Max & LogSumExp ----
        int n_parts_tot = (p0 > 0) ? p0 : 24;
        if (n_parts_tot > 24) n_parts_tot = 24;
        const int64 max_id_v = (int64)0x7fffffff;

        __local__ float64* sv = (__local__ float64*)&tk64_hi_cache[0];
        __local__ int64*   si = (__local__ int64*)&tk64_hi_cache[24];

        for (int r = start[1]; r < end[1]; ++r) {
            // Load all n_parts_tot x 64 candidates into 12 KiB VLM
#pragma nounroll
            for (int p = 0; p < n_parts_tot; ++p) {
                sv[p] = v_f32_ld_tnsr_b((int5){0, p, r, 0, 0}, t0);
                si[p] = v_i32_ld_tnsr_b((int5){0, p, r, 0, 0}, t1);
            }

            float64 out_v = ninf_v;
            int64   out_i = max_id_v;

            // 64 pure-VPU max-argmax rounds -> exact sorted descending Top-64 with lowest-ID tie-breaking!
            const int np2 = n_parts_tot & ~1;
#pragma nounroll
            for (int k = 0; k < 64; ++k) {
                float64 m0 = ninf_v, m1 = ninf_v;
                int64   d0 = max_id_v, d1 = max_id_v;
#pragma nounroll
                for (int p = 0; p < np2; p += 2) {
                    const float64 va = sv[p];
                    const int64   ia = si[p];
                    const float64 vb = sv[p + 1];
                    const int64   ib = si[p + 1];
                    TK64_MAX_PAIR(m0, d0, va, ia, m0, d0);
                    TK64_MAX_PAIR(m1, d1, vb, ib, m1, d1);
                }
                if (n_parts_tot & 1) {
                    TK64_MAX_PAIR(m0, d0, sv[np2], si[np2], m0, d0);
                }
                float64 mv;
                int64   mi;
                TK64_MAX_PAIR(m0, d0, m1, d1, mv, mi);

                // 6-step cross-lane reduction across all 64 lanes
                {
                    const float64 pv = v_f32_mov_dual_group_all_b(mv, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mv);
                    const int64   pi = v_i32_mov_dual_group_all_b(mi, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_mov_dual_group_all_b(mv, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mv);
                    const int64   pi = v_i32_mov_dual_group_all_b(mi, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_mov_group_b(mv, DM_ALL_MASK, DM_SWAP_GRP, mv);
                    const int64   pi = v_i32_mov_group_b(mi, DM_ALL_MASK, DM_SWAP_GRP, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh4, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh4, 0, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh2, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh2, 0, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh1, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh1, 0, mi);
                    TK64_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }

                out_v = v_f32_sel_eq_i32_b(lane_i, (int64)k, mv, out_v);
                out_i = v_i32_sel_eq_i32_b(lane_i, (int64)k, mi, out_i);

                // Mask out winning token ID across all parts (token IDs are globally unique!)
#pragma nounroll
                for (int p = 0; p < np2; p += 2) {
                    sv[p]     = v_f32_sel_eq_i32_b(si[p],     mi, ninf_v, sv[p]);
                    sv[p + 1] = v_f32_sel_eq_i32_b(si[p + 1], mi, ninf_v, sv[p + 1]);
                }
                if (n_parts_tot & 1) {
                    sv[np2] = v_f32_sel_eq_i32_b(si[np2], mi, ninf_v, sv[np2]);
                }
            }

            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, t4, out_v);
            v_i32_st_tnsr((int5){0, r, 0, 0, 0}, t5, out_i);

            // Compute exact out_stats [2, r]: [0, r] = global max_logit, [1, r] = full-vocab logsumexp!
            const float64 gmax_v = dm_row_max(out_v);
            float64 lse_v = gmax_v;
            if (compute_lse) {
                float64 pm_vec = ninf_v;
                float64 ps_vec = z0;
#pragma nounroll
                for (int p = 0; p < n_parts_tot; ++p) {
                    const float pm_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, p, r, 0, 0}, t2));
                    const float ps_s = s_f32_ld_g((__global__ float*)gen_addr((int5){1, p, r, 0, 0}, t2));
                    pm_vec = v_f32_sel_eq_i32_b(lane_i, (int64)p, (float64)pm_s, pm_vec);
                    ps_vec = v_f32_sel_eq_i32_b(lane_i, (int64)p, (float64)ps_s, ps_vec);
                }
                const float64 scaled = v_f32_sel_less_i32_b(lane_i, (int64)n_parts_tot,
                                                            ps_vec * dm_exp_f32(pm_vec - gmax_v), z0);
                const float64 tot_se = v_f32_max_b(dm_row_sum(scaled), (float64)1.0e-30f);
                lse_v = gmax_v + tk64_log_pos_f32(tot_se);
            }
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t6,
                                  v_f32_sel_eq_i32_b(lane_i, (int64)0, gmax_v, lse_v), 1, 0);
        }
    }
}
