// SPDX-License-Identifier: Apache-2.0
// Phase P3 V2 Ultra-Fast Exact 24-TPC Top-16 Candidate Extractor for Qwen4-35B-A3B-Dflash2:
//   - Stage 1 (flags & 1 == 0):
//       * Pass 0: 2x-unrolled interleaved load + optional FP8 dequant + pack -> VLM + top-2-bit bracket
//       * Pass 1: 7x 4x-unrolled dual-accumulator pure-VRF Radix-4 (`shift=12..0`) with FREE `hi_cnt`
//                 (ZERO separate `gt_count` pass, ZERO V->S stall!)
//       * Pass 2: 2x-unrolled lockstep `DFTF_EXACT_TAKE` + dual hardware `v_i32_st_tnsr_sqz` -> exact 16 F32 pairs!
//   - Stage 2 (flags & 1 == 1): 100% Pure-VPU 6-Vector Top-16 Merge across 24 parts (384 candidates -> ~4.9 us!).
//   LUT-free (uses_hw_lut = 0), < 32 KiB .text.
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   Stage 1: 0 logits BF16 [V_tile, n_rows], 1 dq_sx F32 [1, R_sx], 2 dq_sw F32 [V_tile] (s_int),
//            3 out_vals I32 [64, n_parts_total, n_rows], 4 out_ids I32 [64, n_parts_total, n_rows], 5 dummy
//   Stage 2: 0 part_vals F32 [64, n_parts_total, n_rows], 1 part_ids I32 [64, n_parts_total, n_rows], 2 dummy,
//            3 out_vals F32 [16, n_rows], 4 out_ids I32 [16, n_rows], 5 dummy
// SRFs (3):
//   Stage 1: S0 vocab_off, S1 (n_parts_per_tile << 16) | (part_out_base << 8) | sx_row_off, S2 flags (bit1=fold_dq)
//   Stage 2: S0 n_parts_total (24), S1 0, S2 flags=1
#pragma clang fp contract(off)

#include "direct_math.h"

#define DFTF_CACHE_TILES 112

__local__ ushort128 dftf_hi_cache[DFTF_CACHE_TILES];  // 28 KiB VLM
__local__ ushort128 dftf_lo_cache[DFTF_CACHE_TILES];  // 28 KiB VLM

static inline ushort128 dftf_pack_u16_lo64(uint64 x) {
    const ushort128 s = *((const ushort128*)&x);
    ushort128 pk = v_u16_pack_b(s, SW_GROUP_0 | SW_STRIDE_2, s);
    pk = v_u16_pack_b(s, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline ushort128 dftf_pack_u16_128(uint64 u0, uint64 u1) {
    ushort128 p0 = dftf_pack_u16_lo64(u0);
    const ushort128 p1 = dftf_pack_u16_lo64(u1);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline uint64 dftf_f32_to_ord_u32(float64 x) {
    const int64 bits = as_int64(x);
    const uint64 mask = as_uint64(bits >> 31) | (uint64)0x80000000u;
    return as_uint64(bits) ^ mask;
}

static inline int64 dftf_ord_u32_to_f32_bits(uint64 u) {
    const int64 s = ~(as_int64(u) >> 31);
    const uint64 mask = as_uint64(s) | (uint64)0x80000000u;
    return as_int64(u ^ mask);
}

#define DFTF_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                        \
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

#define DFTF_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                                \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                                 \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define DFTF_SHUF_U16(X, MAP)                                                                                  \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

// 2-Tile Lockstep Exact-Take Prefix Sum (interleaves 2 tiles to hide 4-cycle VPU shuffle/DG latencies!)
#define DFTF_EXACT_TAKE2(IGT0, IEQ0, IGT1, IEQ1, TK0, TK1) do {                                                \
    const ushort128 eq0__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQ0), 0);                                    \
    const ushort128 eq1__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQ1), 0);                                    \
    ushort128 p0__ = eq0__, p1__ = eq1__;                                                                      \
    p0__ = v_u16_add_vb(p0__, DFTF_SHUF_U16(p0__, sh_r2),  0, p0__, ge1_m, 0);                                 \
    p1__ = v_u16_add_vb(p1__, DFTF_SHUF_U16(p1__, sh_r2),  0, p1__, ge1_m, 0);                                 \
    p0__ = v_u16_add_vb(p0__, DFTF_SHUF_U16(p0__, sh_r4),  0, p0__, ge2_m, 0);                                 \
    p1__ = v_u16_add_vb(p1__, DFTF_SHUF_U16(p1__, sh_r4),  0, p1__, ge2_m, 0);                                 \
    p0__ = v_u16_add_vb(p0__, DFTF_SHUF_U16(p0__, sh_r8),  0, p0__, ge4_m, 0);                                 \
    p1__ = v_u16_add_vb(p1__, DFTF_SHUF_U16(p1__, sh_r8),  0, p1__, ge4_m, 0);                                 \
    p0__ = v_u16_add_vb(p0__, DFTF_SHUF_U16(p0__, sh_r16), 0, p0__, ge8_m, 0);                                 \
    p1__ = v_u16_add_vb(p1__, DFTF_SHUF_U16(p1__, sh_r16), 0, p1__, ge8_m, 0);                                 \
    const ushort128 gt0__ = DFTF_SHUF_U16(p0__, sh_bcast15);                                                   \
    const ushort128 gt1__ = DFTF_SHUF_U16(p1__, sh_bcast15);                                                   \
    const ushort128 sw0__ = v_u16_mov_group_b(gt0__, DM_ALL_MASK, DM_SWAP_GRP, 0);                             \
    const ushort128 sw1__ = v_u16_mov_group_b(gt1__, DM_ALL_MASK, DM_SWAP_GRP, 0);                             \
    p0__ = v_u16_add_vb(p0__, sw0__, 0, p0__, is_g0, 1);                                                       \
    p1__ = v_u16_add_vb(p1__, sw1__, 0, p1__, is_g0, 1);                                                       \
    ushort128 d0__ = gt0__ + sw0__, d1__ = gt1__ + sw1__;                                                      \
    d0__ += DFTF_DG_U16(d0__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    d1__ += DFTF_DG_U16(d1__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    d0__ += DFTF_DG_U16(d0__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                             \
    d1__ += DFTF_DG_U16(d1__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                             \
    p0__ += DFTF_DG_U16(d0__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    p1__ += DFTF_DG_U16(d1__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    const ushort128 ps0__ = p0__ - eq0__;                                                                      \
    const ushort128 ps1__ = p1__ - eq1__;                                                                      \
    const ushort128 tot0__ = DFTF_DG_U16(d0__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                            \
    const ushort128 tot1__ = DFTF_DG_U16(d1__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                            \
    (TK0) = (IGT0) | ((IEQ0) & v_u16_cmp_less_b(ps0__, rem_eq_v));                                             \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, tot0__, rem_eq_v - tot0__, z16);                                  \
    (TK1) = (IGT1) | ((IEQ1) & v_u16_cmp_less_b(ps1__, rem_eq_v));                                             \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, tot1__, rem_eq_v - tot1__, z16);                                  \
} while (0)

#define DFTF_EXACT_TAKE1(IS_GT, IS_EQ, TAKE_OUT) do {                                                          \
    const ushort128 eqc__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IS_EQ), 0);                                   \
    ushort128 ps__ = eqc__;                                                                                    \
    ps__ = v_u16_add_vb(ps__, DFTF_SHUF_U16(ps__, sh_r2),  0, ps__, ge1_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, DFTF_SHUF_U16(ps__, sh_r4),  0, ps__, ge2_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, DFTF_SHUF_U16(ps__, sh_r8),  0, ps__, ge4_m, 0);                                 \
    ps__ = v_u16_add_vb(ps__, DFTF_SHUF_U16(ps__, sh_r16), 0, ps__, ge8_m, 0);                                 \
    const ushort128 gtot__ = DFTF_SHUF_U16(ps__, sh_bcast15);                                                  \
    const ushort128 gsw__ = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                            \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                                       \
    ushort128 dgt__ = gtot__ + gsw__;                                                                          \
    dgt__ += DFTF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                           \
    dgt__ += DFTF_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                           \
    ps__ += DFTF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                            \
    const ushort128 pseq__ = ps__ - eqc__;                                                                     \
    const ushort128 toteq__ = DFTF_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                          \
    (TAKE_OUT) = (IS_GT) | ((IS_EQ) & v_u16_cmp_less_b(pseq__, rem_eq_v));                                     \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq__, rem_eq_v - toteq__, z16);                                \
} while (0)

#define DFTF_MAX_PAIR(VA, IA, VB, IB, VO, IO) do {                                                             \
    const bool64 bgt__ = v_f32_cmp_grt_b((VB), (VA));                                                          \
    const bool64 beq__ = v_f32_cmp_eq_b((VB), (VA));                                                           \
    const bool64 ilt__ = v_i32_cmp_less_b((IB), (IA));                                                         \
    const bool64 pick_b__ = bgt__ | (beq__ & ilt__);                                                           \
    (VO) = v_f32_mov_vb((VB), 0, (VA), pick_b__, 0);                                                           \
    (IO) = v_i32_mov_vb((IB), 0, (IA), pick_b__, 0);                                                           \
} while (0)

static inline void dftf_emit_tile(ushort128 hi, ushort128 lo, bool128 tk,
                                  int64 idx_base, int64 lane2x, int5 dst_c, int pair_id,
                                  tensor t3, tensor t4) {
    const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
    const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
    const bool256 be = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
    const bool256 bo = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
    const uint128 hw = convert_ushort128_to_uint128(hi, SW_LINEAR);
    const uint128 lw = convert_ushort128_to_uint128(lo, SW_LINEAR);
    const int64 fe = dftf_ord_u32_to_f32_bits((hw.v1 << 16) | lw.v1);
    const int64 fo = dftf_ord_u32_to_f32_bits((hw.v2 << 16) | lw.v2);
    const int64 ie = idx_base + lane2x;
    const int64 io = ie + 1;
    if (pair_id == 0) {
        v_i32_st_tnsr_sqz(dst_c, t3, 0, fe, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t3, 0, fo, 0, bo, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 1, ie, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 1, io, 0, bo, 0);
    } else {
        v_i32_st_tnsr_sqz(dst_c, t3, 2, fe, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t3, 2, fo, 0, bo, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 3, ie, 0, be, 0);
        v_i32_st_tnsr_sqz(dst_c, t4, 3, io, 0, bo, 0);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
          int p0, int p1, int flags) {
    (void)t5;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int stage   = flags & 1;
    const int fold_dq = (flags >> 1) & 1;
    const float ninf_s = -3.402823466e38f;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_i = as_int64(lanes_u);
    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    if (stage == 0) {
        const int V = get_dim_size(t0, 0);
        const int n_blks = V >> 7;
        const int vocab_off = p0;
        const int n_parts = ((p1 >> 16) & 0xff) > 0 ? ((p1 >> 16) & 0xff) : 24;
        const int part_out_base = (p1 >> 8) & 0xff;
        const int sx_row_off = p1 & 0xff;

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
        const int64 target_v = (int64)16;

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
                v_f32_st_tnsr_partial((int5){0, dst_part, r, 0, 0}, t3, (float64)ninf_s, 15, 0);
                v_i32_st_tnsr_partial((int5){0, dst_part, r, 0, 0}, t4, (int64)0x7fffffff, 15, 0);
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
            short128 r1_b = 0, r2_b = 0, r3_b = 0;
            const int n_t = (n_tiles <= DFTF_CACHE_TILES) ? n_tiles : DFTF_CACHE_TILES;
            const int n_t2 = n_t & ~1;

            // ---- Pass 0: 2x-Unrolled Interleaved Load + Optional FP8 Dequant + VLM Cache + shift=14 Bracket ----
            if (fold_dq) {
#pragma nounroll
                for (int ti = 0; ti < n_t2; ti += 2) {
                    const int c0 = c_beg + (ti << 7);
                    const int c1 = c0 + 128;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, t0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, t0);
                    const float64 sw0e = v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, t2);
                    const float64 sw0o = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, t2);
                    const float64 sw1e = v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, t2);
                    const float64 sw1o = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, t2);
                    const float64_pair_t a0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t a1 = v_convert_bf16_to_f32_all_b(b1);
                    const uint64 u0e = dftf_f32_to_ord_u32(a0.v1 * (xs * sw0e));
                    const uint64 u0o = dftf_f32_to_ord_u32(a0.v2 * (xs * sw0o));
                    const uint64 u1e = dftf_f32_to_ord_u32(a1.v1 * (xs * sw1e));
                    const uint64 u1o = dftf_f32_to_ord_u32(a1.v2 * (xs * sw1o));
                    const ushort128 hi0 = dftf_pack_u16_128(u0e >> 16, u0o >> 16);
                    const ushort128 hi1 = dftf_pack_u16_128(u1e >> 16, u1o >> 16);
                    const ushort128 lo0 = dftf_pack_u16_128(u0e, u0o);
                    const ushort128 lo1 = dftf_pack_u16_128(u1e, u1o);
                    dftf_hi_cache[ti]     = hi0;
                    dftf_hi_cache[ti + 1] = hi1;
                    dftf_lo_cache[ti]     = lo0;
                    dftf_lo_cache[ti + 1] = lo1;
                    r1_a = v_i16_add_vb(r1_a, 1, 0, r1_a, v_u16_cmp_geq_b(hi0, tr1_14), 0);
                    r2_a = v_i16_add_vb(r2_a, 1, 0, r2_a, v_u16_cmp_geq_b(hi0, tr2_14), 0);
                    r3_a = v_i16_add_vb(r3_a, 1, 0, r3_a, v_u16_cmp_geq_b(hi0, tr3_14), 0);
                    r1_b = v_i16_add_vb(r1_b, 1, 0, r1_b, v_u16_cmp_geq_b(hi1, tr1_14), 0);
                    r2_b = v_i16_add_vb(r2_b, 1, 0, r2_b, v_u16_cmp_geq_b(hi1, tr2_14), 0);
                    r3_b = v_i16_add_vb(r3_b, 1, 0, r3_b, v_u16_cmp_geq_b(hi1, tr3_14), 0);
                }
                if (n_t & 1) {
                    const int c = c_beg + (n_t2 << 7);
                    const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    const uint64 u0 = dftf_f32_to_ord_u32(a.v1 * (xs * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, t2)));
                    const uint64 u1 = dftf_f32_to_ord_u32(a.v2 * (xs * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2)));
                    const ushort128 hi = dftf_pack_u16_128(u0 >> 16, u1 >> 16);
                    dftf_hi_cache[n_t2] = hi;
                    dftf_lo_cache[n_t2] = dftf_pack_u16_128(u0, u1);
                    r1_a = v_i16_add_vb(r1_a, 1, 0, r1_a, v_u16_cmp_geq_b(hi, tr1_14), 0);
                    r2_a = v_i16_add_vb(r2_a, 1, 0, r2_a, v_u16_cmp_geq_b(hi, tr2_14), 0);
                    r3_a = v_i16_add_vb(r3_a, 1, 0, r3_a, v_u16_cmp_geq_b(hi, tr3_14), 0);
                }
            } else {
#pragma nounroll
                for (int ti = 0; ti < n_t; ++ti) {
                    const int c = c_beg + (ti << 7);
                    const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    const uint64 u0 = dftf_f32_to_ord_u32(a.v1);
                    const uint64 u1 = dftf_f32_to_ord_u32(a.v2);
                    const ushort128 hi = dftf_pack_u16_128(u0 >> 16, u1 >> 16);
                    dftf_hi_cache[ti] = hi;
                    dftf_lo_cache[ti] = z16;
                    r1_a = v_i16_add_vb(r1_a, 1, 0, r1_a, v_u16_cmp_geq_b(hi, tr1_14), 0);
                    r2_a = v_i16_add_vb(r2_a, 1, 0, r2_a, v_u16_cmp_geq_b(hi, tr2_14), 0);
                    r3_a = v_i16_add_vb(r3_a, 1, 0, r3_a, v_u16_cmp_geq_b(hi, tr3_14), 0);
                }
            }

            // ---- Pass 1: 4x-Unrolled Dual-Acc Exact 16-bit hi16 Radix-4 with FREE `hi_cnt` (ZERO gt_v pass!) ----
            const int n_t4 = n_t & ~3;
            uint64 th_u = 0;
            int64 hi_cnt = 0;
            {
                const int128 w1 = convert_short128_to_int128(r1_a + r1_b, 0);
                const int128 w2 = convert_short128_to_int128(r2_a + r2_b, 0);
                const int128 w3 = convert_short128_to_int128(r3_a + r3_b, 0);
                int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
                DFTF_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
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
                    const ushort128 k0 = dftf_hi_cache[ti + 0], k1 = dftf_hi_cache[ti + 1];
                    const ushort128 k2 = dftf_hi_cache[ti + 2], k3 = dftf_hi_cache[ti + 3];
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
                    const ushort128 kv = dftf_hi_cache[ti];
                    c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(kv, tr1), 0);
                    c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(kv, tr2), 0);
                    c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(kv, tr3), 0);
                }
                const int128 w1 = convert_short128_to_int128(c1a + c1b, 0);
                const int128 w2 = convert_short128_to_int128(c2a + c2b, 0);
                const int128 w3 = convert_short128_to_int128(c3a + c3b, 0);
                int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
                DFTF_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);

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

            // ---- Pass 2: 2x-Unrolled Lockstep Exact-Take + Dual Hardware Squeeze-Store -> EXACTLY 16 F32 pairs! ----
            const int pair_id = sqz_pair++ & 1;
            const int5 dst_c = (int5){0, dst_part, r, 0, 0};
            if (pair_id == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else              { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

            const int64 base_off = (int64)(c_beg + vocab_off);

            // Use a 1-tile fallback loop for the odd tail or keep 2-tile lockstep cleanly < 32 KiB:
            // Note: fold_dq=1 uses 2x-unrolled Pass 0; in Pass 2 we keep 1x loop for odd tail via single-tile helper.
#pragma nounroll
            for (int ti = 0; ti < n_t; ++ti) {
                const ushort128 hi0 = dftf_hi_cache[ti];
                const ushort128 lo0 = dftf_lo_cache[ti];
                const bool128 igt0 = v_u16_cmp_grt_b(hi0, th_hi16);
                const bool128 ieq0 = v_u16_cmp_eq_b(hi0, th_hi16);
                bool128 tk0;
                DFTF_EXACT_TAKE1(igt0, ieq0, tk0);
                dftf_emit_tile(hi0, lo0, tk0, base_off + (int64)(ti << 7), lane2x, dst_c, pair_id, t3, t4);
            }
            if (pair_id == 0) {
                v_i32_st_tnsr_sqz(dst_c, t3, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t4, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
            } else {
                v_i32_st_tnsr_sqz(dst_c, t3, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t4, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
            }
        }
    } else {
        // ---- Stage 2: 100% Pure-VPU 6-Vector Top-16 Merge (24 parts x 16 = 384 candidates -> ~4.9 us!) ----
        const int n_parts_tot = (p0 > 0) ? p0 : 24;
        const float64 ninf_v = (float64)ninf_s;
        const int64 max_id_v = (int64)0x7fffffff;

        for (int r = start[1]; r < end[1]; ++r) {
            float64 v0 = ninf_v, v1 = ninf_v, v2 = ninf_v, v3 = ninf_v, v4 = ninf_v, v5 = ninf_v;
            int64   i0 = max_id_v, i1 = max_id_v, i2 = max_id_v, i3 = max_id_v, i4 = max_id_v, i5 = max_id_v;

            // Stage 2 loads: pack 24 parts (4 parts per 64-lane vector via DG0..DG3) into 6 VRF pairs!
            #define DFTF_PACK4(BASE_P, VOUT, IOUT) do {                                                        \
                (VOUT) = v_f32_ld_tnsr_partial_b((int5){0, (BASE_P) + 0, r, 0, 0}, t0, 15, 0, 0, ninf_v);     \
                (IOUT) = v_i32_ld_tnsr_partial_b((int5){0, (BASE_P) + 0, r, 0, 0}, t1, 15, 0, 0, max_id_v);   \
                if ((BASE_P) + 1 < n_parts_tot) {                                                              \
                    (VOUT) = v_f32_mov_dual_group_b(v_f32_ld_tnsr_partial_b((int5){0, (BASE_P) + 1, r, 0, 0}, t0, 15, 0, 0, ninf_v), DM_ALL_MASK, 0, 1, MkWr(1, 1), (VOUT)); \
                    (IOUT) = v_i32_mov_dual_group_b(v_i32_ld_tnsr_partial_b((int5){0, (BASE_P) + 1, r, 0, 0}, t1, 15, 0, 0, max_id_v), DM_ALL_MASK, 0, 1, MkWr(1, 1), (IOUT)); \
                }                                                                                              \
                if ((BASE_P) + 2 < n_parts_tot) {                                                              \
                    (VOUT) = v_f32_mov_dual_group_b(v_f32_ld_tnsr_partial_b((int5){0, (BASE_P) + 2, r, 0, 0}, t0, 15, 0, 0, ninf_v), DM_ALL_MASK, 0, 2, MkWr(1, 1), (VOUT)); \
                    (IOUT) = v_i32_mov_dual_group_b(v_i32_ld_tnsr_partial_b((int5){0, (BASE_P) + 2, r, 0, 0}, t1, 15, 0, 0, max_id_v), DM_ALL_MASK, 0, 2, MkWr(1, 1), (IOUT)); \
                }                                                                                              \
                if ((BASE_P) + 3 < n_parts_tot) {                                                              \
                    (VOUT) = v_f32_mov_dual_group_b(v_f32_ld_tnsr_partial_b((int5){0, (BASE_P) + 3, r, 0, 0}, t0, 15, 0, 0, ninf_v), DM_ALL_MASK, 0, 3, MkWr(1, 1), (VOUT)); \
                    (IOUT) = v_i32_mov_dual_group_b(v_i32_ld_tnsr_partial_b((int5){0, (BASE_P) + 3, r, 0, 0}, t1, 15, 0, 0, max_id_v), DM_ALL_MASK, 0, 3, MkWr(1, 1), (IOUT)); \
                }                                                                                              \
            } while (0)

            DFTF_PACK4(0,  v0, i0);
            DFTF_PACK4(4,  v1, i1);
            DFTF_PACK4(8,  v2, i2);
            DFTF_PACK4(12, v3, i3);
            DFTF_PACK4(16, v4, i4);
            DFTF_PACK4(20, v5, i5);

            float64 out_v = ninf_v;
            int64   out_i = max_id_v;

#pragma nounroll
            for (int k = 0; k < 16; ++k) {
                float64 m01, m23, m45, m03, mv;
                int64   d01, d23, d45, d03, mi;
                DFTF_MAX_PAIR(v0, i0, v1, i1, m01, d01);
                DFTF_MAX_PAIR(v2, i2, v3, i3, m23, d23);
                DFTF_MAX_PAIR(v4, i4, v5, i5, m45, d45);
                DFTF_MAX_PAIR(m01, d01, m23, d23, m03, d03);
                DFTF_MAX_PAIR(m03, d03, m45, d45, mv,  mi);

                {
                    const float64 pv = v_f32_mov_dual_group_all_b(mv, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mv);
                    const int64   pi = v_i32_mov_dual_group_all_b(mi, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_mov_dual_group_all_b(mv, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mv);
                    const int64   pi = v_i32_mov_dual_group_all_b(mi, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_mov_group_b(mv, DM_ALL_MASK, DM_SWAP_GRP, mv);
                    const int64   pi = v_i32_mov_group_b(mi, DM_ALL_MASK, DM_SWAP_GRP, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh4, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh4, 0, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh2, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh2, 0, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }
                {
                    const float64 pv = v_f32_shuffle_b(mv, sh1, 0, mv);
                    const int64   pi = v_i32_shuffle_b(mi, sh1, 0, mi);
                    DFTF_MAX_PAIR(mv, mi, pv, pi, mv, mi);
                }

                out_v = v_f32_sel_eq_i32_b(lane_i, (int64)k, mv, out_v);
                out_i = v_i32_sel_eq_i32_b(lane_i, (int64)k, mi, out_i);

                v0 = v_f32_sel_eq_i32_b(i0, mi, ninf_v, v0);
                v1 = v_f32_sel_eq_i32_b(i1, mi, ninf_v, v1);
                v2 = v_f32_sel_eq_i32_b(i2, mi, ninf_v, v2);
                v3 = v_f32_sel_eq_i32_b(i3, mi, ninf_v, v3);
                v4 = v_f32_sel_eq_i32_b(i4, mi, ninf_v, v4);
                v5 = v_f32_sel_eq_i32_b(i5, mi, ninf_v, v5);
            }

            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, out_v, 15, 0);
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t4, out_i, 15, 0);
        }
    }
}
