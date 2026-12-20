// SPDX-License-Identifier: Apache-2.0
// Prefill v9 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Per-Query Normalization Scale Extractor on Most-Recent Rolling-SRAM FP8 Indexer Tile
//   (`opt_pf_v9_qsa_qscale_sram.o` — 2x-unrolled fused UNPCK_8_TO_16 + max.f8_143 + convert.f8_143 all_lanes!).
//
// Computes `q_inv[r]` in SRAM from `dots_f8[W, 4, Bq]` on `t_rec`:
//   - norm_mode == 0: raw (1.0f for valid rows, 0.0f for padded rows)
//   - norm_mode == 1: max_trec:  1.0f / max(max_{b in t_rec} S(r,b), 0.25f)
//   - norm_mode == 2: mean_trec: 1.0f / max(mean_{b in t_rec} S(r,b), 0.05f)
//   - norm_mode == 3: hyb_trec:  1.0f / max(0.25f * max + 2.0f * mean, 0.10f)
//
// Tensors (3, dim 0 fastest):
//   0 dots_f8    F8  [W_step, 4, Bq]  (SRAM!)
//   1 positions  I32 [Bq]             (HBM, < 0 => padded)
//   2 q_inv      F32 [Bq]             (SRAM!)
// SRFs (2): S0 int b0, S1 int norm_mode.
// Grid: dim 1 = r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V9QS_MAX_BCAST(V, SH4, SH2, SH1) do {                                                         \
    (V) = v_f32_max_b((V), v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V))); \
    (V) = v_f32_max_b((V), v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V))); \
    (V) = v_f32_max_b((V), v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, (V)));                    \
    (V) = v_f32_max_b((V), v_f32_shuffle_b((V), (SH4), 0, (V)));                                      \
    (V) = v_f32_max_b((V), v_f32_shuffle_b((V), (SH2), 0, (V)));                                      \
    (V) = v_f32_max_b((V), v_f32_shuffle_b((V), (SH1), 0, (V)));                                      \
} while (0)

#define V9QS_SUM_BCAST(V, SH4, SH2, SH1) do {                                                         \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) += v_f32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) += v_f32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) += v_f32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

void main(tensor dots_f8, tensor positions, tensor q_inv, int b0, int norm_mode) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W = get_dim_size(dots_f8, 0);
    const minifloat256 zf8  = (minifloat256)0;
    const bfloat128 zbf     = (bfloat128)0;
    const float64 zf32      = (float64)0.0f;
    const float64 one32     = (float64)1.0f;
    const ushort128 lid16   = read_lane_id_2b_b();

    const uint64 lanes_u = read_lane_id_4b_b();
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u   = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, q_inv, zf32);
            continue;
        }
        if (norm_mode == 0) {
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, q_inv, one32);
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        int n_tv = n_vis - b0;
        if (n_tv <= 0) {
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, q_inv, one32);
            continue;
        }
        if (n_tv > W) n_tv = W;

        bfloat128 vmax  = zbf;
        bfloat128 vmax2 = zbf;
        float64 vsum    = zf32;
        const int n_full = n_tv >> 8;
        const int rem    = n_tv & 255;

        int5 d0 = (int5){0, 0, r, 0, 0}, d1 = (int5){0, 1, r, 0, 0};
        int5 d2 = (int5){0, 2, r, 0, 0}, d3 = (int5){0, 3, r, 0, 0};

        if (norm_mode == 1) {
            int c = 0;
            int5 e0 = (int5){256, 0, r, 0, 0}, e1 = (int5){256, 1, r, 0, 0};
            int5 e2 = (int5){256, 2, r, 0, 0}, e3 = (int5){256, 3, r, 0, 0};
            #pragma clang loop unroll(disable)
            for (; c + 1 < n_full; c += 2) {
                const bfloat256 a0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8), SW_LINEAR); d0[0] += 512;
                const bfloat256 a1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8), SW_LINEAR); d1[0] += 512;
                const bfloat256 a2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8), SW_LINEAR); d2[0] += 512;
                const bfloat256 a3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8), SW_LINEAR); d3[0] += 512;
                const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(e0, dots_f8), zf8), SW_LINEAR); e0[0] += 512;
                const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(e1, dots_f8), zf8), SW_LINEAR); e1[0] += 512;
                const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(e2, dots_f8), zf8), SW_LINEAR); e2[0] += 512;
                const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(e3, dots_f8), zf8), SW_LINEAR); e3[0] += 512;
                const bfloat128 sa0 = (a0.v1 + a1.v1) + (a2.v1 + a3.v1);
                const bfloat128 sa1 = (a0.v2 + a1.v2) + (a2.v2 + a3.v2);
                const bfloat128 sb0 = (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1);
                const bfloat128 sb1 = (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2);
                vmax  = v_bf16_max_b(vmax,  v_bf16_max_b(sa0, sa1));
                vmax2 = v_bf16_max_b(vmax2, v_bf16_max_b(sb0, sb1));
            }
            vmax = v_bf16_max_b(vmax, vmax2);
            if (c < n_full) {
                const bfloat256 a0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8), SW_LINEAR); d0[0] += 256;
                const bfloat256 a1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8), SW_LINEAR); d1[0] += 256;
                const bfloat256 a2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8), SW_LINEAR); d2[0] += 256;
                const bfloat256 a3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8), SW_LINEAR); d3[0] += 256;
                const bfloat128 s0 = (a0.v1 + a1.v1) + (a2.v1 + a3.v1);
                const bfloat128 s1 = (a0.v2 + a1.v2) + (a2.v2 + a3.v2);
                vmax = v_bf16_max_b(vmax, v_bf16_max_b(s0, s1));
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int c = 0; c < n_full; ++c) {
                const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8), SW_LINEAR); d0[0] += 256;
                const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8), SW_LINEAR); d1[0] += 256;
                const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8), SW_LINEAR); d2[0] += 256;
                const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8), SW_LINEAR); d3[0] += 256;
                const bfloat128 s0 = (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1);
                const bfloat128 s1 = (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2);
                vmax = v_bf16_max_b(vmax, v_bf16_max_b(s0, s1));
                const float64_pair_t p = v_convert_bf16_to_f32_all_b(s0 + s1);
                vsum += p.v1 + p.v2;
            }
        }
        if (rem > 0) {
            const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d0, dots_f8), zf8), SW_LINEAR);
            const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d1, dots_f8), zf8), SW_LINEAR);
            const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d2, dots_f8), zf8), SW_LINEAR);
            const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(d3, dots_f8), zf8), SW_LINEAR);
            bfloat128 s0 = (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1);
            bfloat128 s1 = (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2);
            if (rem < 128) {
                s0 = v_bf16_mov_vb(s0, 0, zbf, v_u16_cmp_less_b(lid16, (unsigned short)rem), 0);
                s1 = zbf;
            } else {
                s1 = v_bf16_mov_vb(s1, 0, zbf, v_u16_cmp_less_b(lid16, (unsigned short)(rem - 128)), 0);
            }
            vmax = v_bf16_max_b(vmax, v_bf16_max_b(s0, s1));
            if (norm_mode >= 2) {
                const float64_pair_t p = v_convert_bf16_to_f32_all_b(s0 + s1);
                vsum += p.v1 + p.v2;
            }
        }

        const float64_pair_t mp = v_convert_bf16_to_f32_all_b(vmax);
        float64 fmax = v_f32_max_b(mp.v1, mp.v2);
        V9QS_MAX_BCAST(fmax, sh4, sh2, sh1);

        float64 denom;
        if (norm_mode == 1) {
            denom = v_f32_max_b(fmax, (float64)0.25f);
        } else {
            V9QS_SUM_BCAST(vsum, sh4, sh2, sh1);
            const float64 fmean = vsum * (float64)(1.0f / (float)n_tv);
            if (norm_mode == 2) {
                denom = v_f32_max_b(fmean, (float64)0.05f);
            } else {
                denom = v_f32_max_b(fmax * (float64)0.25f + fmean * (float64)2.0f, (float64)0.10f);
            }
        }
        const float64 inv_v = dm_rcp(denom);
        v_f32_st_tnsr((int5){0, r, 0, 0, 0}, q_inv, inv_v);
    }
}
