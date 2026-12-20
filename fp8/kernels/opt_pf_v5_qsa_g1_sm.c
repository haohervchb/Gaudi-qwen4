// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Compact 24-Core-Balanced (64 x 2-Row) G=1 Direct Pure-FP8 Softmax (`opt_pf_v5_qsa_g1_sm.o`).
//
// Upgrades:
//   - 64 x 2-row work items -> max 3 pairs/core across 24 TPC cores (vs 4 pairs/core with 32 groups = -25% peak!)
//   - Half the code size (~6 KiB vs 11.9 KiB -> all 3 G=1 kernels fit comfortably inside 32 KiB TPC ICACHE!)
//   - 2-stage SW-pipelined Pass 1 SRAM loads + fast `all_valid` path + hardware-LOOP Pass 2 Schraudolph FP8 probs!
//
// Tensors (5, dim 0 fastest):
//   0 scores  BF16 [2048, 128]   SRAM bank b QK scores
//   1 pos     I32  [T]           token logical positions
//   2 probs   F8   [2048, 128]   output FP8 probs (aliases dead `s_K[b]`)
//   3 m_out   F32  [64, 64]      packed 2-row raw max [m0, m1, m0, m1, ...]
//   4 l_out   F32  [64, 64]      packed 2-row sum_exp (128x scaled) [l0, l1, l0, l1, ...]
// Scalar SRFs (3):
//   S0 float scale (0.0625f)
//   S1 int   tok0
//   S2 int   flags (bit 0: do_inv_d)
// Index space: dim 1 = g2 in [0 .. 64) -> add_tpc(..., 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 g1sm_s[32];

#define G1SM_MAX2(V0, V1, C4, C2, C1) do {                                                                     \
    float64 _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                  \
    float64 _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                  \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                          \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                          \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                             \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                             \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                    \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                    \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                    \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                              \
} while (0)

#define G1SM_SUM2(V0, V1, C4, C2, C1) do {                                                                     \
    float64 _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                  \
    float64 _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                  \
    (V0) += _t0; (V1) += _t1;                                                                                  \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                          \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                          \
    (V0) += _t0; (V1) += _t1;                                                                                  \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                             \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                             \
    (V0) += _t0; (V1) += _t1;                                                                                  \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                    \
    (V0) += _t0; (V1) += _t1;                                                                                  \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                    \
    (V0) += _t0; (V1) += _t1;                                                                                  \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                    \
    (V0) += _t0; (V1) += _t1;                                                                                  \
} while (0)

static inline bfloat128 g1sm_f32_to_bf16_bcast(float64 v) {
    return convert_float128_to_bfloat128((float128){v, v}, SW_RHNE);
}

void main(tensor scores, tensor pos, tensor probs, tensor m_out, tensor l_out,
          float scale, int tok0, int flags) {
    if (flags & 1) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const float kl             = scale * 1.44269504088896341f;
    const bf16 kl_s            = (bf16)(kl * 128.0f);
    const bf16 nkl_s           = (bf16)(-kl * 128.0f);
    const float64 neg_inf      = -1.0e30f;
    const bfloat128 neg_inf_bf = (bfloat128)(-1.0e20f);
    const float64 z0           = 0.0f;
    const bfloat128 zbf        = (bfloat128)0;
    const minifloat256 zf8     = (minifloat256)0;
    const short128 c_bias      = (short128)0x42fb;
    const short128 z_i16       = (short128)0;

    const uint64 lid32  = read_lane_id_4b_b();
    const bool64 p_odd  = v_u32_cmp_neq_b(lid32 & 1u, 0u);
    const uint64 lanes8 = lid32 & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);
    const ushort128 lid16 = read_lane_id_2b_b();

    const int pos_min   = s_i32_ld_g((__global__ int*)gen_addr((int5){tok0, 0, 0, 0, 0}, pos));
    const int all_valid = (pos_min >= 2047);

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 1, r1 = r0 + 1;
        int n_full_256 = 8, rem256 = 0, n_act_256 = 8;

        if (!all_valid) {
            const int tok = tok0 + (g >> 3);
            const int p_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
            const int n_vis = (p_tok >= 0) ? ((p_tok + 1) >> 2) : 0;
            const int vc = (n_vis >= 512) ? 2048 : (n_vis << 2);
            if (vc == 0) {
                #pragma clang loop unroll(disable)
                for (int p2 = 0; p2 < 8; ++p2) {
                    const int c = p2 << 8;
                    v_f8_st_tnsr((int5){c, r0, 0, 0, 0}, probs, zf8);
                    v_f8_st_tnsr((int5){c, r1, 0, 0, 0}, probs, zf8);
                }
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_out, neg_inf);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_out, z0);
                continue;
            }
            n_full_256 = vc >> 8;
            rem256     = vc & 255;
            n_act_256  = n_full_256 + ((rem256 > 0) ? 1 : 0);
        }

        bfloat128 mb0 = neg_inf_bf, mb1 = neg_inf_bf;
        if (n_full_256 > 0) {
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){  0, r0, 0, 0, 0}, scores);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, scores);
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){128, r0, 0, 0, 0}, scores);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, scores);
            const int n_p = n_full_256 - 1;
            #pragma clang loop unroll(disable)
            for (int p2 = 0; p2 < n_p; ++p2) {
                const int cn = (p2 + 1) << 8, b = p2 << 2;
                const bfloat128 pa0 = a0; a0 = v_bf16_ld_tnsr_b((int5){cn,       r0, 0, 0, 0}, scores);
                const bfloat128 pa1 = a1; a1 = v_bf16_ld_tnsr_b((int5){cn,       r1, 0, 0, 0}, scores);
                const bfloat128 pb0 = b0; b0 = v_bf16_ld_tnsr_b((int5){cn + 128, r0, 0, 0, 0}, scores);
                const bfloat128 pb1 = b1; b1 = v_bf16_ld_tnsr_b((int5){cn + 128, r1, 0, 0, 0}, scores);
                g1sm_s[b + 0] = pa0; g1sm_s[b + 1] = pa1;
                g1sm_s[b + 2] = pb0; g1sm_s[b + 3] = pb1;
                mb0 = v_bf16_max_b(mb0, v_bf16_max_b(pa0, pb0));
                mb1 = v_bf16_max_b(mb1, v_bf16_max_b(pa1, pb1));
            }
            const int bl = n_p << 2;
            g1sm_s[bl + 0] = a0; g1sm_s[bl + 1] = a1;
            g1sm_s[bl + 2] = b0; g1sm_s[bl + 3] = b1;
            mb0 = v_bf16_max_b(mb0, v_bf16_max_b(a0, b0));
            mb1 = v_bf16_max_b(mb1, v_bf16_max_b(a1, b1));
        }
        if (rem256 > 0) {
            const int c0 = n_full_256 << 8, c1p = c0 + 128, b = n_full_256 << 2;
            const int ra_n = (rem256 >= 128) ? 128 : rem256;
            const int rb_n = (rem256 > 128) ? (rem256 - 128) : 0;
            const bool128 boka = v_u16_cmp_less_b(lid16, (unsigned short)ra_n);
            const bool128 bokb = v_u16_cmp_less_b(lid16, (unsigned short)rb_n);
            const bfloat128 a0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r0, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
            const bfloat128 a1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c0,  r1, 0, 0, 0}, scores), 0, neg_inf_bf, boka, 0);
            const bfloat128 b0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r0, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
            const bfloat128 b1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){c1p, r1, 0, 0, 0}, scores), 0, neg_inf_bf, bokb, 0);
            g1sm_s[b + 0] = a0; g1sm_s[b + 1] = a1;
            g1sm_s[b + 2] = b0; g1sm_s[b + 3] = b1;
            mb0 = v_bf16_max_b(mb0, v_bf16_max_b(a0, b0));
            mb1 = v_bf16_max_b(mb1, v_bf16_max_b(a1, b1));
        }

        const float64_pair_t fp0 = v_convert_bf16_to_f32_all_b(mb0);
        const float64_pair_t fp1 = v_convert_bf16_to_f32_all_b(mb1);
        float64 sm0 = v_f32_max_b(fp0.v1, fp0.v2);
        float64 sm1 = v_f32_max_b(fp1.v1, fp1.v2);
        G1SM_MAX2(sm0, sm1, c4, c2, c1);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, m_out, v_f32_mov_vb(sm1, 0, sm0, p_odd, 0));

        const bfloat128 bs0 = v_bf16_mul_b(g1sm_f32_to_bf16_bcast(sm0), nkl_s);
        const bfloat128 bs1 = v_bf16_mul_b(g1sm_f32_to_bf16_bcast(sm1), nkl_s);

        bfloat128 sum0 = zbf, sum1 = zbf;
        #pragma clang loop unroll(disable)
        for (int p2 = 0; p2 < n_act_256; ++p2) {
            const int b = p2 << 2;
            const bfloat128 x0 = v_bf16_mac_b(g1sm_s[b + 0], kl_s, bs0);
            const bfloat128 x1 = v_bf16_mac_b(g1sm_s[b + 1], kl_s, bs1);
            const bfloat128 x2 = v_bf16_mac_b(g1sm_s[b + 2], kl_s, bs0);
            const bfloat128 x3 = v_bf16_mac_b(g1sm_s[b + 3], kl_s, bs1);

            const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(x0, SW_RHNE) + c_bias, z_i16);
            const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(x1, SW_RHNE) + c_bias, z_i16);
            const short128 e2 = v_i16_max_b(v_convert_bf16_to_i16_b(x2, SW_RHNE) + c_bias, z_i16);
            const short128 e3 = v_i16_max_b(v_convert_bf16_to_i16_b(x3, SW_RHNE) + c_bias, z_i16);

            const bfloat128 p0 = *((const bfloat128*)&e0), p1 = *((const bfloat128*)&e1);
            const bfloat128 p2v = *((const bfloat128*)&e2), p3 = *((const bfloat128*)&e3);

            minifloat256 f0, f1;
            DM_BF16_QUAD_TO_F8_256(p0, p2v, p1, p3, f0, f1);
            const int cp0 = p2 << 8;
            v_f8_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, f0);
            v_f8_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, f1);

            sum0 = v_bf16_add_b(sum0, v_bf16_add_b(p0, p2v));
            sum1 = v_bf16_add_b(sum1, v_bf16_add_b(p1, p3));
        }
        if (n_act_256 < 8) {
            #pragma clang loop unroll(disable)
            for (int p2 = n_act_256; p2 < 8; ++p2) {
                const int cp0 = p2 << 8;
                v_f8_st_tnsr((int5){cp0, r0, 0, 0, 0}, probs, zf8);
                v_f8_st_tnsr((int5){cp0, r1, 0, 0, 0}, probs, zf8);
            }
        }

        const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sum0);
        const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sum1);
        float64 s0 = sp0.v1 + sp0.v2, s1 = sp1.v1 + sp1.v2;
        G1SM_SUM2(s0, s1, c4, c2, c1);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, l_out, v_f32_mov_vb(s1, 0, s0, p_odd, 0));
    }
}
