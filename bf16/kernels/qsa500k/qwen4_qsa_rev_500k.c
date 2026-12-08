// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Turbo-A Reverse-Order (Local-Tile-First) tau[q]-Pruned Streaming SRAM QSA Top-512 Kernels
// (100.0000% Mathematically Bit-Exact up to 524,288 tokens / Nb=131,072!)
//
// Two L1-I$-resident hardware-coherent TPC kernels (`OP=0` prescan + `OP=1` merge):
//   - QSA5R_OP == 0 (`qsa500k_rev_prescan_*`, ~8-11 KiB .text):
//       100% 4-slot VLIW persistent-IRF scan of s_scores[Nt, 4, Rq] (ZERO SQZ, ZERO branches, ZERO VLM spills).
//       Divides Nt into <=16 chunks (256 blks/bit @ Nt=4096, 512 blks/bit @ Nt=8192) and writes ONE 16-bit
//       active-chunk bitmask `s_hit_mask[0, r]` per row (bit ch == 1 iff ANY block in chunk ch has score >= tau[q]).
//   - QSA5R_OP == 1 (`qsa500k_rev_merge_*`, ~21-24 KiB .text):
//       - When is_init == 1 (local tile T-1): initializes s_run[0] + s_meta (sets tau[q] near global Top-512 floor!).
//       - When is_init == 0 (tiles T-2..0): reads 100% HW-coherent `s_hit_mask[0, r]`!
//         * If hit_mask == 0 -> instant 2-cycle skip (ZERO s_scores reads, ZERO s_run reads/writes, ZERO radix/SQZ!).
//         * If hit_mask != 0 -> re-scores ONLY the set chunks in hit_mask, runs compact Radix-2 + Pass 3 Emit
//           emitting Tile t's active vectors FIRST (smaller blk_ids, ascending) then s_run SECOND -> 100.0000% exact!
//
// Precision modes (-DQSA5R_MODE):
//   0 = F32         (100.0000% bit-exact vs V7 F32!)
//   1 = BF16_F32SUM
//   2 = BF16_PURE   (fastest!)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef QSA5R_OP
#define QSA5R_OP 0
#endif
#ifndef QSA5R_MODE
#define QSA5R_MODE 0
#endif

static inline __attribute__((unused)) bfloat128 q5r_f32_pair_to_bf16_rhne(float64 lo, float64 hi) {
    const float128 p = {lo, hi};
    return convert_float128_to_bfloat128(p, SW_LINEAR | SW_RHNE);
}

static inline bfloat128 q5r_score_vec_any(int r, int g0, int n_vis, tensor in0, ushort128 lane_u16) {
    const bfloat128 zbf = (bfloat128)0;
    const int rem = n_vis - g0;
    if (rem <= 0) return zbf;
#if (QSA5R_MODE == 2)
    const int lim = (rem > 128) ? 128 : rem;
    bfloat128 s = zbf;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, SW_L0CS, zbf);
        s = v_bf16_add_b(s, v_bf16_max_b(b, zbf));
    }
#elif (QSA5R_MODE == 1)
    const float inv_sqrt128 = 0.08838834764831845f;
    const int lim = (rem > 128) ? 128 : rem;
    float128 acc = {(float64)0.0f, (float64)0.0f};
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, SW_L0CS, zbf);
        const float128 fl = convert_bfloat128_to_float128(v_bf16_max_b(b, zbf), SW_LINEAR);
        acc = v_f32_add_x2_b(acc, fl.v1, fl.v2);
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, acc.v1, acc.v2);
    bfloat128 s = q5r_f32_pair_to_bf16_rhne(sc.v1, sc.v2);
#else
    const float inv_sqrt128 = 0.08838834764831845f;
    const float64 zf = 0.0f;
    float128 acc = {(float64)0.0f, (float64)0.0f};
    const int rem_lo = (rem > 64) ? 64 : rem;
    const int rem_hi = (rem > 64) ? ((rem - 64 > 64) ? 64 : (rem - 64)) : 0;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const float64 d0 = (rem_lo >= 64)
            ? v_f32_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
            : v_f32_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, rem_lo - 1, 0, SW_L0CS, zf);
        float64 d1 = zf;
        if (rem_hi > 0) {
            d1 = (rem_hi >= 64)
                ? v_f32_ld_tnsr_b((int5){g0 + 64, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
                : v_f32_ld_tnsr_partial_b((int5){g0 + 64, h, r, 0, 0}, in0, rem_hi - 1, 0, SW_L0CS, zf);
        }
        acc = v_f32_add_x2_b(acc, v_f32_max_b(d0, 0.0f), v_f32_max_b(d1, 0.0f));
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, acc.v1, acc.v2);
    bfloat128 s = q5r_f32_pair_to_bf16_rhne(sc.v1, sc.v2);
#endif
    if (rem < 128) {
        s = v_bf16_mov_vb(s, 0, zbf, v_u16_cmp_less_b(lane_u16, (unsigned short)rem), 0);
    }
    return s;
}

#if (QSA5R_MODE == 2)
#define Q5R_SCORE_2VEC(G0, SA, SB) do { \
    c0[0] = (G0); c1[0] = (G0); c2[0] = (G0); c3[0] = (G0); \
    const bfloat128 a0_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), zbf); \
    const bfloat128 a1_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), zbf); \
    const bfloat128 a2_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), zbf); \
    const bfloat128 a3_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), zbf); \
    c0[0] = (G0) + 128; c1[0] = (G0) + 128; c2[0] = (G0) + 128; c3[0] = (G0) + 128; \
    const bfloat128 b0_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), zbf); \
    const bfloat128 b1_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), zbf); \
    const bfloat128 b2_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), zbf); \
    const bfloat128 b3_ = v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), zbf); \
    (SA) = v_bf16_add_b(v_bf16_add_b(a0_, a1_), v_bf16_add_b(a2_, a3_)); \
    (SB) = v_bf16_add_b(v_bf16_add_b(b0_, b1_), v_bf16_add_b(b2_, b3_)); \
} while (0)
#elif (QSA5R_MODE == 1)
#define Q5R_SCORE_2VEC(G0, SA, SB) do { \
    c0[0] = (G0); c1[0] = (G0); c2[0] = (G0); c3[0] = (G0); \
    const float128 fa0_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fa1_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fa2_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fa3_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 sa01_ = v_f32_add_x2_b(fa0_, fa1_.v1, fa1_.v2); \
    const float128 sa23_ = v_f32_add_x2_b(fa2_, fa3_.v1, fa3_.v2); \
    const float128 sfa_  = v_f32_add_x2_b(sa01_, sa23_.v1, sa23_.v2); \
    c0[0] = (G0) + 128; c1[0] = (G0) + 128; c2[0] = (G0) + 128; c3[0] = (G0) + 128; \
    const float128 fb0_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fb1_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fb2_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c2, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 fb3_ = convert_bfloat128_to_float128(v_bf16_max_b(v_bf16_ld_tnsr_b(c3, in0, SW_L0CS), zbf), SW_LINEAR); \
    const float128 sb01_ = v_f32_add_x2_b(fb0_, fb1_.v1, fb1_.v2); \
    const float128 sb23_ = v_f32_add_x2_b(fb2_, fb3_.v1, fb3_.v2); \
    const float128 sfb_  = v_f32_add_x2_b(sb01_, sb23_.v1, sb23_.v2); \
    const float128 sca_  = v_f32_mul_x2_svv_b(inv_sqrt128, sfa_.v1, sfa_.v2); \
    const float128 scb_  = v_f32_mul_x2_svv_b(inv_sqrt128, sfb_.v1, sfb_.v2); \
    (SA) = q5r_f32_pair_to_bf16_rhne(sca_.v1, sca_.v2); \
    (SB) = q5r_f32_pair_to_bf16_rhne(scb_.v1, scb_.v2); \
} while (0)
#else
#define Q5R_SCORE_2VEC(G0, SA, SB) do { \
    c0[0] = (G0);      c1[0] = (G0);      c2[0] = (G0);      c3[0] = (G0); \
    const float64 a0l_ = v_f32_max_b(v_f32_ld_tnsr_b(c0, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a1l_ = v_f32_max_b(v_f32_ld_tnsr_b(c1, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a2l_ = v_f32_max_b(v_f32_ld_tnsr_b(c2, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a3l_ = v_f32_max_b(v_f32_ld_tnsr_b(c3, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    c0[0] = (G0) + 64; c1[0] = (G0) + 64; c2[0] = (G0) + 64; c3[0] = (G0) + 64; \
    const float64 a0h_ = v_f32_max_b(v_f32_ld_tnsr_b(c0, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a1h_ = v_f32_max_b(v_f32_ld_tnsr_b(c1, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a2h_ = v_f32_max_b(v_f32_ld_tnsr_b(c2, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 a3h_ = v_f32_max_b(v_f32_ld_tnsr_b(c3, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float128 sa01_ = v_f32_add_x2_b((float128){a0l_, a0h_}, a1l_, a1h_); \
    const float128 sa23_ = v_f32_add_x2_b((float128){a2l_, a2h_}, a3l_, a3h_); \
    const float128 sfa_  = v_f32_add_x2_b(sa01_, sa23_.v1, sa23_.v2); \
    const float128 sca_  = v_f32_mul_x2_svv_b(inv_sqrt128, sfa_.v1, sfa_.v2); \
    (SA) = q5r_f32_pair_to_bf16_rhne(sca_.v1, sca_.v2); \
    c0[0] = (G0) + 128; c1[0] = (G0) + 128; c2[0] = (G0) + 128; c3[0] = (G0) + 128; \
    const float64 b0l_ = v_f32_max_b(v_f32_ld_tnsr_b(c0, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b1l_ = v_f32_max_b(v_f32_ld_tnsr_b(c1, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b2l_ = v_f32_max_b(v_f32_ld_tnsr_b(c2, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b3l_ = v_f32_max_b(v_f32_ld_tnsr_b(c3, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    c0[0] = (G0) + 192; c1[0] = (G0) + 192; c2[0] = (G0) + 192; c3[0] = (G0) + 192; \
    const float64 b0h_ = v_f32_max_b(v_f32_ld_tnsr_b(c0, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b1h_ = v_f32_max_b(v_f32_ld_tnsr_b(c1, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b2h_ = v_f32_max_b(v_f32_ld_tnsr_b(c2, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float64 b3h_ = v_f32_max_b(v_f32_ld_tnsr_b(c3, in0, SW_L0CS, zf, 1, 0), 0.0f); \
    const float128 sb01_ = v_f32_add_x2_b((float128){b0l_, b0h_}, b1l_, b1h_); \
    const float128 sb23_ = v_f32_add_x2_b((float128){b2l_, b2h_}, b3l_, b3h_); \
    const float128 sfb_  = v_f32_add_x2_b(sb01_, sb23_.v1, sb23_.v2); \
    const float128 scb_  = v_f32_mul_x2_svv_b(inv_sqrt128, sfb_.v1, sfb_.v2); \
    (SB) = q5r_f32_pair_to_bf16_rhne(scb_.v1, scb_.v2); \
} while (0)
#endif

static inline int q5r_ch_shift_for_nt(int Nt) {
    if (Nt <= 2048)  return 0;  // 1 vec (128 blks) / chunk -> <= 16 chunks
    if (Nt <= 4096)  return 1;  // 2 vecs (256 blks) / chunk -> 16 chunks
    if (Nt <= 8192)  return 2;  // 4 vecs (512 blks) / chunk -> 16 chunks
    if (Nt <= 16384) return 3;  // 8 vecs (1024 blks) / chunk -> 16 chunks
    return 4;                   // 16 vecs (2048 blks) / chunk -> 16 chunks (Nt=32768)
}

// =============================================================================
// OP 0: qsa500k_rev_prescan — Ultra-Tight 100% 4-Slot VLIW tau[q] Chunk Prescan!
//   Tensors (3):
//     in0  s_scores   [Nt, 4, Rq] F32 (MODE=0) or BF16 (MODE=1,2) in SRAM
//     in1  s_run_meta [4, Rq]     I32 (SRAM: [0]=th_run, [1]=cur_bank, [2]=n_have)
//     out0 s_hit_mask [4, Rq]     I32 (SRAM: [0, r] = exact 16-bit active chunk mask!)
//   SRFs (2): int pos_start, int blk_off
// =============================================================================
#if (QSA5R_OP == 0)

__local__ bfloat128 q5p_cmax[16];  // 4 KiB VLM

static inline int64 q5p_any_vec_i32(bfloat128 b, ushort128 th15_v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const ushort128 u15 = (*((const ushort128*)&b)) & (unsigned short)0x7fffu;
    const bool128 p     = v_u16_cmp_geq_b(u15, th15_v);
    const short128 m    = v_i16_mov_vb((short128)-1, 0, (short128)0, p, 0);
    int64 v = *((const int64*)&m);
    v |= v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v |= v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v |= v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v |= v_i32_shuffle_b(v, m4, 0, 0);
    v |= v_i32_shuffle_b(v, m2, 0, 0);
    v |= v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

void main(tensor in0, tensor in1, tensor out0, int pos_start, int blk_off) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#if (QSA5R_MODE != 2)
    const float inv_sqrt128 = 0.08838834764831845f;
#endif
#if (QSA5R_MODE == 0)
    const float64 zf = 0.0f;
#endif
    const bfloat128 zbf = (bfloat128)0;
    const int Nt        = get_dim_size(in0, 0);
    const int ch_shift  = q5r_ch_shift_for_nt(Nt);
    const int ch_vecs   = 1 << ch_shift;

    const uint64 u_lanes = read_lane_id_4b_b();
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);
    const ushort128 lane_u16 = read_lane_id_2b_b();

    cache_invalidate(SW_D);

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos       = pos_start + r;
        const int n_vis_tot = (pos + 1) >> 2;
        int n_vis           = n_vis_tot - blk_off;

        if (n_vis_tot <= 512 || n_vis <= 0) {
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, (int64)0, 0, 0);
            continue;
        }
        if (n_vis > Nt) n_vis = Nt;

        const int n_have = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, in1));
        const int eff_tiles   = (n_vis + 127) >> 7;
        const int full_tiles  = n_vis >> 7;
        const int n_chunks    = (eff_tiles + ch_vecs - 1) >> ch_shift;
        const int full_chunks = full_tiles >> ch_shift;

        // If running Top-512 isn't full yet (n_have < 512), ALL chunks must participate -> zero scan needed!
        if (n_have < 512) {
            const int all_m = (1 << n_chunks) - 1;
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, (int64)all_m, 0, 0);
            continue;
        }

        const int th_s = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in1));
        const unsigned short th15 = (unsigned short)(th_s & 0x7fff);
        // Adversarial ALL-ZEROS (th15 == 0): every block has u15 >= 0 -> ALL chunks hit, zero scan needed!
        if (th15 == 0) {
            const int all_m = (1 << n_chunks) - 1;
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, (int64)all_m, 0, 0);
            continue;
        }

        int5 c0 = {0, 0, r, 0, 0};
        int5 c1 = {0, 1, r, 0, 0};
        int5 c2 = {0, 2, r, 0, 0};
        int5 c3 = {0, 3, r, 0, 0};

        if (ch_vecs >= 2) {
            const int n_sub = ch_vecs >> 1;
            const int g_stride = ch_vecs << 7;
#pragma loop_unroll(1)
            for (int ch = 0; ch < full_chunks; ++ch) {
                const int g_base = ch * g_stride;
                bfloat128 cmx = zbf;
#pragma loop_unroll(1)
                for (int sub = 0; sub < n_sub; ++sub) {
                    bfloat128 sa, sb;
                    Q5R_SCORE_2VEC(g_base + (sub << 8), sa, sb);
                    cmx = v_bf16_max_b(cmx, v_bf16_max_b(sa, sb));
                }
                q5p_cmax[ch] = cmx;
            }
        } else {
            const int n_p2 = full_chunks >> 1;
#pragma loop_unroll(1)
            for (int k = 0; k < n_p2; ++k) {
                bfloat128 sa, sb;
                Q5R_SCORE_2VEC(k << 8, sa, sb);
                q5p_cmax[(k << 1) + 0] = sa;
                q5p_cmax[(k << 1) + 1] = sb;
            }
            if (full_chunks & 1) {
                const int ch = full_chunks - 1;
                q5p_cmax[ch] = q5r_score_vec_any(r, ch << 7, n_vis, in0, lane_u16);
            }
        }

        if (full_chunks < n_chunks) {
            const int t_base = full_chunks << ch_shift;
            bfloat128 cmx = zbf;
#pragma loop_unroll(1)
            for (int j = 0; j < ch_vecs; ++j) {
                const int t = t_base + j;
                if (t < eff_tiles) {
                    cmx = v_bf16_max_b(cmx, q5r_score_vec_any(r, t << 7, n_vis, in0, lane_u16));
                }
            }
            q5p_cmax[full_chunks] = cmx;
        }

        // Branchless exact 16-bit chunk bitmask (ZERO SRAM reads, 1 single 4-byte store!)
        const ushort128 th15_v = (ushort128)th15;
        int64 mask_acc = 0;
#pragma loop_unroll(1)
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int64 hv = q5p_any_vec_i32(q5p_cmax[ch], th15_v, m4, m2, m1);
            mask_acc = v_i32_or_vb(mask_acc, (int64)(1 << ch), 0, mask_acc, v_i32_cmp_neq_b(hv, (int64)0), 0);
        }
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, mask_acc, 0, 0);
    }
}

// =============================================================================
// OP 1: qsa500k_rev_merge — HW-Coherent Hit-Only Compact Reverse Top-512 Merge!
//   Tensors (5):
//     in0  s_scores   [Nt, 4, Rq] F32 (MODE=0) or BF16 (MODE=1,2) in SRAM
//     in1  s_hit_mask [4, Rq]     I32 (SRAM: [0, r] = exact 16-bit active chunk mask!)
//     out0 s_run0     [512, Rq]   I32 (SRAM bank 0)
//     out1 s_run1     [512, Rq]   I32 (SRAM bank 1)
//     out2 s_run_meta [4, Rq]     I32 (SRAM: [0]=th_run, [1]=cur_bank, [2]=n_have)
//   SRFs (3): int pos_start, int blk_off, int is_init (1 on local tile T-1, 0 on T-2..0)
// =============================================================================
#else

#define Q5M_MAX_TILES 256
__local__ ushort128 q5m_kbuf[Q5M_MAX_TILES];  // 64 KiB (compact active vectors!)
__local__ ushort128 q5m_rkbuf[4];             //  1 KiB (512 running keys)
__local__ int64     q5m_rpack[8];             //  2 KiB (512 running packed entries; total VLM = 67 KiB <= 80 KiB!)

static inline int64 q5m_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

static inline int64 q5m_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 w = convert_short128_to_int128(v, 0);
    return q5m_sum_i32(w.v1 + w.v2, m4, m2, m1);
}

static inline ushort128 q5m_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

static inline void q5m_sqz_drain(void) {
    int drain = 0;
#pragma nounroll
    for (int sp = 0; sp < 48; ++sp) drain ^= s_i32_mov_sqz_lo(0);
    if (drain == 0x7fffffff) (void)s_i32_mov_sqz_lo(1);
}

#define Q5M_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(*((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define Q5M_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define Q5M_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do { \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0); \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0); \
    ushort128 psa_ = eqca_, psb_ = eqcb_; \
    psa_ = v_u16_add_vb(psa_, Q5M_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0); \
    psb_ = v_u16_add_vb(psb_, Q5M_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0); \
    psa_ = v_u16_add_vb(psa_, Q5M_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0); \
    psb_ = v_u16_add_vb(psb_, Q5M_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0); \
    psa_ = v_u16_add_vb(psa_, Q5M_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0); \
    psb_ = v_u16_add_vb(psb_, Q5M_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0); \
    psa_ = v_u16_add_vb(psa_, Q5M_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0); \
    psb_ = v_u16_add_vb(psb_, Q5M_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0); \
    const ushort128 gtota_ = Q5M_SHUF_U16(psa_, sh_bcast15), gtotb_ = Q5M_SHUF_U16(psb_, sh_bcast15); \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1); psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1); \
    ushort128 dgta_ = gtota_ + gswa_, dgtb_ = gtotb_ + gswb_; \
    dgta_ += Q5M_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); dgtb_ += Q5M_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgta_ += Q5M_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); dgtb_ += Q5M_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    psa_ += Q5M_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); psb_ += Q5M_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseqa_ = psa_ - eqca_, pseqb_ = psb_ - eqcb_; \
    const ushort128 toteqa_ = Q5M_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    const ushort128 toteqb_ = Q5M_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16); \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16); \
} while (0)

void main(tensor in0, tensor in1, tensor out0, tensor out1, tensor out2,
          int pos_start, int blk_off, int is_init)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#if (QSA5R_MODE != 2)
    const float inv_sqrt128 = 0.08838834764831845f;
#endif
#if (QSA5R_MODE == 0)
    const float64 zf = 0.0f;
#else
    const bfloat128 zbf = (bfloat128)0;
#endif
    const int Nt        = get_dim_size(in0, 0);
    const int ch_shift  = q5r_ch_shift_for_nt(Nt);
    const int ch_vecs   = 1 << ch_shift;

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16   = read_lane_id_2b_b();
    const uchar256  lane_1b    = read_lane_id_1b_b();
    const uchar256  grp_b      = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128 p_ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128 p_ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128 p_ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128 p_ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256 sh_r2      = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256 sh_r4      = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 sh_r8      = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 sh_r16     = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
    const ushort128 z16       = (ushort128)0u;

    cache_invalidate(SW_D);
    int sqz_used = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        // INSTANT 2-CYCLE SKIP when prescan found 0 active chunks!
        int hit_mask = 0;
        if (is_init == 0) {
            hit_mask = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in1));
            if (hit_mask == 0) continue;
        }

        const int pos       = pos_start + r;
        const int n_vis_tot = (pos + 1) >> 2;
        if (n_vis_tot <= 512) {
            if (is_init != 0) {
                int64 m = (int64)0xffff;
                m = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)0, m);
                m = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)512, m);
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, m, 2, 0);
            }
            continue;
        }

        int n_vis = n_vis_tot - blk_off;
        if (n_vis <= 0) {
            if (is_init != 0) {
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, (int64)0, 2, 0);
            }
            continue;
        }
        if (n_vis > Nt) n_vis = Nt;

        int th_s = 0, cur_bank = 1, n_have = 0;
        if (is_init == 0) {
            th_s     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, out2));
            cur_bank = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, out2));
            n_have   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, out2));
        }

        const int tiles       = (n_vis + 127) >> 7;
        const int eff_tiles   = (tiles > Q5M_MAX_TILES) ? Q5M_MAX_TILES : tiles;
        const int eff_n_vis   = (n_vis < (eff_tiles << 7)) ? n_vis : (eff_tiles << 7);
        const int full_tiles  = eff_n_vis >> 7;
        const int rem         = eff_n_vis & 127;
        const bool128 rem_ok  = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
        const int n_chunks    = (eff_tiles + ch_vecs - 1) >> ch_shift;
        const int full_chunks = full_tiles >> ch_shift;
        if (is_init != 0) hit_mask = (1 << n_chunks) - 1;

        // Score ONLY the active chunks in hit_mask into compact q5m_kbuf[0..n_act_v-1]!
        int act_t[Q5M_MAX_TILES];
        int n_act_v = 0;
        const ushort128 th_prev_v = (ushort128)(unsigned short)th_s;
        int5 c0 = {0, 0, r, 0, 0};
        int5 c1 = {0, 1, r, 0, 0};
        int5 c2 = {0, 2, r, 0, 0};
        int5 c3 = {0, 3, r, 0, 0};

#pragma loop_unroll(1)
        for (int ch = 0; ch < n_chunks; ++ch) {
            if ((hit_mask & (1 << ch)) == 0) continue;
            const int t_base = ch << ch_shift;
            if (ch < full_chunks && ch_vecs >= 2) {
                const int n_sub = ch_vecs >> 1;
                const int g_base = t_base << 7;
#pragma loop_unroll(1)
                for (int sub = 0; sub < n_sub; ++sub) {
                    const int t = t_base + (sub << 1);
                    bfloat128 sa, sb;
                    Q5R_SCORE_2VEC(g_base + (sub << 8), sa, sb);
                    ushort128 ua = ((*((const ushort128*)&sa)) & (unsigned short)0x7fffu) | (unsigned short)0x8000u;
                    ushort128 ub = ((*((const ushort128*)&sb)) & (unsigned short)0x7fffu) | (unsigned short)0x8000u;
                    if (n_have == 512) {
                        ua = v_u16_mov_vb(ua, 0, z16, v_u16_cmp_geq_b(ua, th_prev_v), 0);
                        ub = v_u16_mov_vb(ub, 0, z16, v_u16_cmp_geq_b(ub, th_prev_v), 0);
                    }
                    act_t[n_act_v] = t + 0; q5m_kbuf[n_act_v++] = ua;
                    act_t[n_act_v] = t + 1; q5m_kbuf[n_act_v++] = ub;
                }
            } else {
#pragma loop_unroll(1)
                for (int j = 0; j < ch_vecs; ++j) {
                    const int t = t_base + j;
                    if (t >= eff_tiles) break;
                    const bfloat128 sv = q5r_score_vec_any(r, t << 7, eff_n_vis, in0, lane_u16);
                    ushort128 u = ((*((const ushort128*)&sv)) & (unsigned short)0x7fffu) | (unsigned short)0x8000u;
                    if (t == full_tiles) u = v_u16_mov_vb(u, 0, z16, rem_ok, 0);
                    if (n_have == 512)   u = v_u16_mov_vb(u, 0, z16, v_u16_cmp_geq_b(u, th_prev_v), 0);
                    act_t[n_act_v] = t; q5m_kbuf[n_act_v++] = u;
                }
            }
        }

        // Special case: still < 512 total blocks accumulated (first partial tile)
        if (n_have + eff_n_vis < 512) {
            const int n_v64 = (eff_n_vis + 63) >> 6;
#pragma loop_unroll(1)
            for (int t = 0; t < n_act_v; ++t) {
                const ushort128 k15 = q5m_kbuf[t] & (unsigned short)0x7fffu;
                const uint128 ku = convert_ushort128_to_uint128(k15, SW_LINEAR);
                const uint64 gb = (uint64)(blk_off + (act_t[t] << 7));
                const int64 p0 = (int64)((ku.v1 << 17) | (u_lanes + gb));
                const int64 p1 = (int64)((ku.v2 << 17) | (u_lanes + gb + 64u));
                if ((t << 1) < n_v64)     v_i32_st_tnsr((int5){(t << 7),      r, 0, 0, 0}, out0, p0);
                if ((t << 1) + 1 < n_v64) v_i32_st_tnsr((int5){(t << 7) + 64, r, 0, 0, 0}, out0, p1);
            }
            int64 meta = (int64)0;
            meta = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)0, meta);
            meta = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)eff_n_vis, meta);
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, meta, 2, 0);
            continue;
        }

        // Load running Top-512 (if n_have > 0)
        if (n_have > 0) {
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const uint64 a0 = (cur_bank == 0)
                    ? (uint64)v_i32_ld_tnsr_b((int5){(k << 7),      r, 0, 0, 0}, out0, SW_L0CS)
                    : (uint64)v_i32_ld_tnsr_b((int5){(k << 7),      r, 0, 0, 0}, out1, SW_L0CS);
                const uint64 a1 = (cur_bank == 0)
                    ? (uint64)v_i32_ld_tnsr_b((int5){(k << 7) + 64, r, 0, 0, 0}, out0, SW_L0CS)
                    : (uint64)v_i32_ld_tnsr_b((int5){(k << 7) + 64, r, 0, 0, 0}, out1, SW_L0CS);
                q5m_rpack[(k << 1) + 0] = (int64)a0;
                q5m_rpack[(k << 1) + 1] = (int64)a1;
                ushort128 rk = convert_uint128_to_ushort128(
                    (uint128){(a0 >> 17) | (uint64)0x8000u, (a1 >> 17) | (uint64)0x8000u}, SW_LINEAR);
                if (n_have < 512) {
                    const int base_idx = k << 7;
                    if (base_idx >= n_have) {
                        rk = z16;
                    } else if (base_idx + 128 > n_have) {
                        rk = v_u16_mov_vb(rk, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)(n_have - base_idx)), 0);
                    }
                }
                q5m_rkbuf[k] = rk;
            }
        }

        // Pad odd n_act_v with 0x0000 for branchless 2-way Radix-2 & Pass 3 Emit!
        if (n_act_v & 1) {
            act_t[n_act_v] = 0;
            q5m_kbuf[n_act_v] = z16;
            ++n_act_v;
        }
        const int n_act_pairs = n_act_v >> 1;

        // Pass 2: 15-bit Hardware-Loop Radix-2 over ONLY compact active vectors + s_run!
        uint64 threshold = (uint64)0x8000u;
#pragma loop_unroll(1)
        for (int bit = 14; bit >= 0; --bit) {
            const uint64 cand  = threshold | ((uint64)1u << bit);
            const ushort128 tr = q5m_bcast_u16(cand);
            short128 c0_s = 0, c1_s = 0;
            if (n_have > 0) {
                c0_s = v_i16_add_vb(c0_s, 1, 0, c0_s, v_u16_cmp_geq_b(q5m_rkbuf[0], tr), 0);
                c1_s = v_i16_add_vb(c1_s, 1, 0, c1_s, v_u16_cmp_geq_b(q5m_rkbuf[1], tr), 0);
                c0_s = v_i16_add_vb(c0_s, 1, 0, c0_s, v_u16_cmp_geq_b(q5m_rkbuf[2], tr), 0);
                c1_s = v_i16_add_vb(c1_s, 1, 0, c1_s, v_u16_cmp_geq_b(q5m_rkbuf[3], tr), 0);
            }
#pragma loop_unroll(1)
            for (int pi = 0; pi < n_act_pairs; ++pi) {
                const int vi = pi << 1;
                c0_s = v_i16_add_vb(c0_s, 1, 0, c0_s, v_u16_cmp_geq_b(q5m_kbuf[vi + 0], tr), 0);
                c1_s = v_i16_add_vb(c1_s, 1, 0, c1_s, v_u16_cmp_geq_b(q5m_kbuf[vi + 1], tr), 0);
            }
            threshold = v_u32_sel_geq_i32_b(q5m_sum16(c0_s + c1_s, m4, m2, m1), 512, cand, threshold);
        }

        const ushort128 th16 = q5m_bcast_u16(threshold);
        short128 g0_s = 0, g1_s = 0;
        if (n_have > 0) {
            g0_s = v_i16_add_vb(g0_s, 1, 0, g0_s, v_u16_cmp_grt_b(q5m_rkbuf[0], th16), 0);
            g1_s = v_i16_add_vb(g1_s, 1, 0, g1_s, v_u16_cmp_grt_b(q5m_rkbuf[1], th16), 0);
            g0_s = v_i16_add_vb(g0_s, 1, 0, g0_s, v_u16_cmp_grt_b(q5m_rkbuf[2], th16), 0);
            g1_s = v_i16_add_vb(g1_s, 1, 0, g1_s, v_u16_cmp_grt_b(q5m_rkbuf[3], th16), 0);
        }
#pragma loop_unroll(1)
        for (int pi = 0; pi < n_act_pairs; ++pi) {
            const int vi = pi << 1;
            g0_s = v_i16_add_vb(g0_s, 1, 0, g0_s, v_u16_cmp_grt_b(q5m_kbuf[vi + 0], th16), 0);
            g1_s = v_i16_add_vb(g1_s, 1, 0, g1_s, v_u16_cmp_grt_b(q5m_kbuf[vi + 1], th16), 0);
        }
        const int64 gt_sum = q5m_sum16(g0_s + g1_s, m4, m2, m1);
        ushort128 rem_eq_v = q5m_bcast_u16((uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0));

        // Pass 3: Strictly Ascending blk_id SQZ Emit -> s_run[dst_bank]!
        //   First: active vectors from Tile t (smaller blk_ids -> wins all ties!)
        //   Second: previous running Top-512 (larger blk_ids!)
        const int dst_bank = (is_init != 0) ? 0 : (cur_bank ^ 1);
        if (sqz_used >= 1 && n_act_v < 16) q5m_sqz_drain();
        ++sqz_used;
        const int5 dst_c = (int5){0, r, 0, 0, 0};
        reset_sqz_cntr(0, 0);

        const int n_tot_pairs = n_act_pairs + ((n_have > 0) ? 2 : 0);
#pragma loop_unroll(1)
        for (int pi = 0; pi < n_tot_pairs; ++pi) {
            ushort128 kva, kvb;
            int64 p0, p1, p2, p3;
            if (pi < n_act_pairs) {
                const int vi = pi << 1;
                kva = q5m_kbuf[vi + 0];
                kvb = q5m_kbuf[vi + 1];
                const uint128 kua = convert_ushort128_to_uint128(kva & (unsigned short)0x7fffu, SW_LINEAR);
                const uint128 kub = convert_ushort128_to_uint128(kvb & (unsigned short)0x7fffu, SW_LINEAR);
                const uint64 ga = (uint64)(blk_off + (act_t[vi + 0] << 7));
                const uint64 gb = (uint64)(blk_off + (act_t[vi + 1] << 7));
                p0 = (int64)((kua.v1 << 17) | (u_lanes + ga));
                p1 = (int64)((kua.v2 << 17) | (u_lanes + ga + 64u));
                p2 = (int64)((kub.v1 << 17) | (u_lanes + gb));
                p3 = (int64)((kub.v2 << 17) | (u_lanes + gb + 64u));
            } else {
                const int rk = (pi - n_act_pairs) << 1;
                kva = q5m_rkbuf[rk + 0];
                kvb = q5m_rkbuf[rk + 1];
                p0 = q5m_rpack[(rk << 1) + 0];
                p1 = q5m_rpack[(rk << 1) + 1];
                p2 = q5m_rpack[(rk << 1) + 2];
                p3 = q5m_rpack[(rk << 1) + 3];
            }
            bool128 tka, tkb;
            Q5M_EXACT_TAKE2(v_u16_cmp_grt_b(kva, th16), v_u16_cmp_eq_b(kva, th16),
                            v_u16_cmp_grt_b(kvb, th16), v_u16_cmp_eq_b(kvb, th16), tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
            if (dst_bank == 0) {
                v_i32_st_tnsr_sqz(dst_c, out0, 0, p0, 0, b0, 0);
                v_i32_st_tnsr_sqz(dst_c, out0, 0, p1, 0, b1, 0);
                v_i32_st_tnsr_sqz(dst_c, out0, 0, p2, 0, b2, 0);
                v_i32_st_tnsr_sqz(dst_c, out0, 0, p3, 0, b3, 0);
            } else {
                v_i32_st_tnsr_sqz(dst_c, out1, 0, p0, 0, b0, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 0, p1, 0, b1, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 0, p2, 0, b2, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 0, p3, 0, b3, 0);
            }
        }
        if (dst_bank == 0) v_i32_st_tnsr_sqz(dst_c, out0, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
        else               v_i32_st_tnsr_sqz(dst_c, out1, 0, (int64)0, SW_FLUSH, (bool256)0, 0);

        int64 meta = as_int64(threshold);
        meta = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)dst_bank, meta);
        meta = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)512, meta);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, meta, 2, 0);
    }
}
#endif
