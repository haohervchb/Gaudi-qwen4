// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   Universal 24-TPC BF16 <-> Gaudi2-Safe FP8 Quantizer & Descaler (`opt_pf_v4_qsa_quant_f8.o`).
//
// Modes (`mode` SRF):
//   0: Zero-Scale Direct Cast BF16 -> Gaudi2-Safe FP8 (for Q, K, V, idx_q, comp_k; D multiple of 256!).
//      No scaling, clips to [-240, 240] via SW_CLIP_FP and scrubs -0.0 (0x80 -> 0x00).
//   1: Per-Row Dynamic Linear Scale BF16 -> Gaudi2-Safe FP8 + F32 scales [N] (for attn_gated D=4096,
//      sh_act D=512, x D=2048; D multiple of 512, D <= 4096!). Caches row in 8 KiB VLM -> 1 HBM read!
//      Packs 64 row scales into ONE full 256B F32 store per group -> ZERO partial-store thrashing!
//   2: Standalone FP8 GEMM Descale: out_bf16[c, r] = in_bf16[c, r] * row_s[r] * w_s_int[c]
//      (for standalone qsa_o_f8 / sh_w2_f8 benchmarking; D multiple of 512, D <= 4096).
//   3: Zero-Scale Direct Upcast FP8 -> BF16 (for v_cache_f8 [256, K_rows, H] -> BF16 [256, K_rows, H],
//      or 2D [D, N] with D multiple of 256!). Uses 2-op hardware UNPCK_8_TO_16 + convert.f8_143 all_lanes!
//      Index space for 3D [D, N, H]: dim 1 = item in [0 .. H * ceil(N / 64)).
//
// Tensors (4, dim 0 fastest):
//   0 in_t     BF16 [D, N] (mode 0/1/2)  OR  F8   [D, N, H] (mode 3)
//   1 out_t    F8   [D, N] (mode 0/1)    OR  BF16 [D, N] (mode 2)  OR  BF16 [D, N, H] (mode 3)
//   2 scales   F32  [N]    (unused in mode 0/3; output in mode 1; input row_s in mode 2)
//   3 w_s_int  F32  [D]    (unused in mode 0/1/3; interleaved weight scales in mode 2)
// Scalar SRFs (1):
//   S0 int mode (0=zero-scale f8, 1=dynamic row-scale f8, 2=bf16 descale, 3=zero-scale f8->bf16 upcast)
// Index space: dim 1 = group g in [0 .. ceil(N / 64)) -> add_tpc(..., (N + 63) / 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 vq_buf[32];  // 8 KiB VLM: 1-pass row cache (mode 1) or preloaded w_s_int (mode 2), D <= 4096

static inline minifloat256 vq_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 vq_row_max64(float64 am, uchar256 c4, uchar256 c2, uchar256 c1) {
    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, am));
    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, am));
    am = v_f32_max_b(am, v_f32_mov_group_b(am, DM_ALL_MASK, DM_SWAP_GRP, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c4, 0, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c2, 0, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c1, 0, am));
    return am;
}

void main(tensor in_t, tensor out_t, tensor scales, tensor w_s_int, int mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(in_t, 0);
    const int N = get_dim_size(in_t, 1);

    if (mode == 0) {
        // Mode 0: Zero-Scale Direct Cast BF16 -> Gaudi2-Safe FP8 (D multiple of 256!)
        if (D == 256) {
            // Fast 2-row lockstep path for Q/K/V (D=256) and aliased idx_q/comp_k (2x128=256)
            #pragma clang loop unroll(disable)
            for (int g = start[1]; g < end[1]; ++g) {
                const int r0 = g << 6;
                const int r_end = (r0 + 64 < N) ? (r0 + 64) : N;
                int r = r0;
                #pragma clang loop unroll(disable)
                for (; r + 1 < r_end; r += 2) {
                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){  0, r,     0, 0, 0}, in_t);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, r,     0, 0, 0}, in_t);
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, in_t);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, in_t);
                    minifloat256 f0, f1;
                    DM_BF16_QUAD_TO_F8_256(a0, a1, b0, b1, f0, f1);
                    v_f8_st_tnsr((int5){0, r,     0, 0, 0}, out_t, vq_clear_neg0_f8(f0));
                    v_f8_st_tnsr((int5){0, r + 1, 0, 0, 0}, out_t, vq_clear_neg0_f8(f1));
                }
                if (r < r_end) {
                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, in_t);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in_t);
                    v_f8_st_tnsr((int5){0, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(dm_bf16_pair_to_f8_256(a0, a1)));
                }
            }
        } else {
            // General D multiple of 512 (or 256 tail)
            const int D512 = D & ~511;
            #pragma clang loop unroll(disable)
            for (int g = start[1]; g < end[1]; ++g) {
                const int r0 = g << 6;
                const int r_end = (r0 + 64 < N) ? (r0 + 64) : N;
                #pragma clang loop unroll(disable)
                for (int r = r0; r < r_end; ++r) {
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < D512; c += 512) {
                        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, in_t);
                        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in_t);
                        const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, in_t);
                        const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, in_t);
                        minifloat256 f0, f1;
                        DM_BF16_QUAD_TO_F8_256(a0, a1, a2, a3, f0, f1);
                        v_f8_st_tnsr((int5){c +   0, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(f0));
                        v_f8_st_tnsr((int5){c + 256, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(f1));
                    }
                    if (D > D512) {
                        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){D512 +   0, r, 0, 0, 0}, in_t);
                        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){D512 + 128, r, 0, 0, 0}, in_t);
                        v_f8_st_tnsr((int5){D512, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(dm_bf16_pair_to_f8_256(a0, a1)));
                    }
                }
            }
        }
        return;
    }

    if (mode == 1) {
        // Mode 1: 1-Pass VLM-Cached Per-Row Dynamic FP8 Quantization (D multiple of 512, D <= 4096)
        const int n_v128 = D >> 7;
        const uint64 lid = read_lane_id_4b_b();
        const int64 lid_i = *((const int64*)&lid);
        const uint64 l8 = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((const uchar256*)&c4_u);
        const uchar256 c2 = *((const uchar256*)&c2_u);
        const uchar256 c1 = *((const uchar256*)&c1_u);

        #pragma clang loop unroll(disable)
        for (int g = start[1]; g < end[1]; ++g) {
            const int r0 = g << 6;
            const int n_rem = N - r0;
            if (n_rem <= 0) continue;
            const int n_here = (n_rem >= 64) ? 64 : n_rem;
            float64 sc_vec = 0.0f;

            #pragma clang loop unroll(disable)
            for (int ri = 0; ri < n_here; ++ri) {
                const int r = r0 + ri;
                bfloat128 mb0 = (bfloat128)0.0f, mb1 = (bfloat128)0.0f;
                bfloat128 mb2 = (bfloat128)0.0f, mb3 = (bfloat128)0.0f;
                #pragma clang loop unroll(disable)
                for (int t = 0; t < n_v128; t += 4) {
                    const int c = t << 7;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, in_t);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in_t);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, in_t);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, in_t);
                    vq_buf[t + 0] = v0; vq_buf[t + 1] = v1;
                    vq_buf[t + 2] = v2; vq_buf[t + 3] = v3;
                    mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(v0));
                    mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(v1));
                    mb2 = v_bf16_max_b(mb2, v_bf16_abs_b(v2));
                    mb3 = v_bf16_max_b(mb3, v_bf16_abs_b(v3));
                }
                const bfloat128 mb = v_bf16_max_b(v_bf16_max_b(mb0, mb1), v_bf16_max_b(mb2, mb3));
                const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mb);
                const float64 am = vq_row_max64(v_f32_max_b(mp.v1, mp.v2), c4, c2, c1);
                const float64 sc = v_f32_max_b(am, 1.0e-12f) * as_float64((int64)0x3b888889);
                float64 isc = as_float64((int64)0x7ef311c3 - as_int64(sc));
                isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
                isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
                sc_vec = v_f32_sel_eq_i32_b(lid_i, ri, sc, sc_vec);
                const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){isc, isc});

                #pragma clang loop unroll(disable)
                for (int t = 0; t < n_v128; t += 4) {
                    const int c = t << 7;
                    const bfloat128 q0 = v_bf16_mul_b(vq_buf[t + 0], inv_bf);
                    const bfloat128 q1 = v_bf16_mul_b(vq_buf[t + 1], inv_bf);
                    const bfloat128 q2 = v_bf16_mul_b(vq_buf[t + 2], inv_bf);
                    const bfloat128 q3 = v_bf16_mul_b(vq_buf[t + 3], inv_bf);
                    minifloat256 f0, f1;
                    DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
                    v_f8_st_tnsr((int5){c +   0, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(f0));
                    v_f8_st_tnsr((int5){c + 256, r, 0, 0, 0}, out_t, vq_clear_neg0_f8(f1));
                }
            }

            if (n_here >= 64) {
                v_f32_st_tnsr((int5){r0, 0, 0, 0, 0}, scales, sc_vec);
            } else {
                v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, scales, sc_vec, n_here - 1, 0);
            }
        }
        return;
    }

    if (mode == 3) {
        // Mode 3: Fast 24-TPC Zero-Scale FP8 -> Linear BF16 Upcast (2D [D, N] or 3D [D, N, H], D multiple of 256!)
        const int H  = get_dim_size(in_t, 2);
        const int ng = (N + 63) >> 6;
        if (D == 256) {
            #pragma clang loop unroll(disable)
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = (H > 1) ? (item / ng) : 0;
                const int g = (H > 1) ? (item - h * ng) : item;
                if (h >= H) continue;
                const int r0 = g << 6;
                const int r_end = (r0 + 64 < N) ? (r0 + 64) : N;
                int r = r0;
                #pragma clang loop unroll(disable)
                for (; r + 3 < r_end; r += 4) {
                    const bfloat256 p0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, r + 0, h, 0, 0}, in_t), SW_LINEAR);
                    const bfloat256 p1 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, in_t), SW_LINEAR);
                    const bfloat256 p2 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, r + 2, h, 0, 0}, in_t), SW_LINEAR);
                    const bfloat256 p3 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, r + 3, h, 0, 0}, in_t), SW_LINEAR);
                    v_bf16_st_tnsr((int5){  0, r + 0, h, 0, 0}, out_t, p0.v1);
                    v_bf16_st_tnsr((int5){128, r + 0, h, 0, 0}, out_t, p0.v2);
                    v_bf16_st_tnsr((int5){  0, r + 1, h, 0, 0}, out_t, p1.v1);
                    v_bf16_st_tnsr((int5){128, r + 1, h, 0, 0}, out_t, p1.v2);
                    v_bf16_st_tnsr((int5){  0, r + 2, h, 0, 0}, out_t, p2.v1);
                    v_bf16_st_tnsr((int5){128, r + 2, h, 0, 0}, out_t, p2.v2);
                    v_bf16_st_tnsr((int5){  0, r + 3, h, 0, 0}, out_t, p3.v1);
                    v_bf16_st_tnsr((int5){128, r + 3, h, 0, 0}, out_t, p3.v2);
                }
                #pragma clang loop unroll(disable)
                for (; r < r_end; ++r) {
                    const bfloat256 p0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, r, h, 0, 0}, in_t), SW_LINEAR);
                    v_bf16_st_tnsr((int5){  0, r, h, 0, 0}, out_t, p0.v1);
                    v_bf16_st_tnsr((int5){128, r, h, 0, 0}, out_t, p0.v2);
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = (H > 1) ? (item / ng) : 0;
                const int g = (H > 1) ? (item - h * ng) : item;
                if (h >= H) continue;
                const int r0 = g << 6;
                const int r_end = (r0 + 64 < N) ? (r0 + 64) : N;
                #pragma clang loop unroll(disable)
                for (int r = r0; r < r_end; ++r) {
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < D; c += 256) {
                        const bfloat256 p0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){c, r, h, 0, 0}, in_t), SW_LINEAR);
                        v_bf16_st_tnsr((int5){c +   0, r, h, 0, 0}, out_t, p0.v1);
                        v_bf16_st_tnsr((int5){c + 128, r, h, 0, 0}, out_t, p0.v2);
                    }
                }
            }
        }
        return;
    }

    // Mode 2: Standalone BF16 Descale: out_t[c, r] = in_t[c, r] * scales[r] * w_s_int[c] (D multiple of 512, D <= 4096)
    const int n_v128 = D >> 7;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_v128; ++t) {
        const int c = t << 7;
        vq_buf[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){
            v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, w_s_int),
            v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, w_s_int)
        });
    }
    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 6;
        const int r_end = (r0 + 64 < N) ? (r0 + 64) : N;
        prefetch((__global__ void*)gen_addr((int5){r0, 0, 0, 0, 0}, scales));
        #pragma clang loop unroll(disable)
        for (int r = r0; r < r_end; ++r) {
            const float rs = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, scales));
            const bfloat128 rs_bf = (bfloat128)rs;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_v128; t += 4) {
                const int c = t << 7;
                const bfloat128 s0 = v_bf16_mul_b(vq_buf[t + 0], rs_bf);
                const bfloat128 s1 = v_bf16_mul_b(vq_buf[t + 1], rs_bf);
                const bfloat128 s2 = v_bf16_mul_b(vq_buf[t + 2], rs_bf);
                const bfloat128 s3 = v_bf16_mul_b(vq_buf[t + 3], rs_bf);
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, in_t);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in_t);
                const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, in_t);
                const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, in_t);
                v_bf16_st_tnsr((int5){c +   0, r, 0, 0, 0}, out_t, v_bf16_mul_b(x0, s0));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out_t, v_bf16_mul_b(x1, s1));
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, out_t, v_bf16_mul_b(x2, s2));
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, out_t, v_bf16_mul_b(x3, s3));
            }
        }
    }
}
