// SPDX-License-Identifier: Apache-2.0
// Decode V8.14 Kernel 2/3 (L1I-Tiny <4 KiB, ZERO VLM, 100%-VRF Dual-Issue FP32x2):
//   Pure-SRAM Causal Softmax for MME-Backed Dense Batched QSA Attention (P_tile = 256).
//   Grid = G * M items (M = 8 * T_slot).
//
// Tensors (5 <= 16 TPC limit, dim 0 fastest):
//   0  s_sram     F32  [256, M, G]
//   1  positions  I32  [B * T_slot]
//   2  p_sram     BF16 [256, M, G]
//   3  m_tile     F32  [64, M * G]  (1 full 256B cache line per item -> ZERO L1D false sharing!)
//   4  l_tile     F32  [64, M * G]
// SRFs (5): scale (float), b0, T_slot, M_srf, t_base
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 qms_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

#define QMS_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const float64 t2_ = v_f32_max_b((X2) + 127.0f, 0.0f);                                               \
    const float64 t3_ = v_f32_max_b((X3) + 127.0f, 0.0f);                                               \
    const int64   n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64   n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const int64   n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                           \
    const int64   n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                      \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                      \
    (O0) = p0_ * as_float64(n0_ << 23);         (O1) = p1_ * as_float64(n1_ << 23);                     \
    (O2) = p2_ * as_float64(n2_ << 23);         (O3) = p3_ * as_float64(n3_ << 23);                     \
} while (0)

void main(tensor s_sram, tensor positions, tensor p_sram, tensor m_tile, tensor l_tile,
          float scale, int b0, int T_slot, int M_srf, int t_base) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int M         = M_srf;
    const float64 kl    = (float64)(scale * 1.44269504088896341f);
    const float64 neg_m = -1.0e30f;
    const float64 cut   = -1.0e20f;
    const float64 z0    = 0.0f;
    const bfloat128 zbf = (bfloat128)0;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64  lid_i   = as_int64(raw_lid);
    const uint64 l8      = raw_lid & 7u;
    const uint64 c4_u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4    = *((const uchar256*)&c4_u);
    const uchar256 m2    = *((const uchar256*)&c2_u);
    const uchar256 m1    = *((const uchar256*)&c1_u);

    int cur_g = start[1] / M;
    int cur_m = start[1] - cur_g * M;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int g = cur_g;
        const int m = cur_m;
        if (++cur_m == M) { cur_m = 0; ++cur_g; }

        const int b     = b0 + (g >> 1);
        const int k_tok = m >> 3;
        const int pos   = s_i32_ld_g((__global__ int*)gen_addr((int5){b * T_slot + k_tok, 0, 0, 0, 0}, positions));
        const int valid_end = (pos < 0) ? 0 : ((pos + 1) - t_base);

        if (valid_end <= 0) {
            v_bf16_st_tnsr((int5){0,   m, g, 0, 0}, p_sram, zbf);
            v_bf16_st_tnsr((int5){128, m, g, 0, 0}, p_sram, zbf);
            v_f32_st_tnsr((int5){0, item, 0, 0, 0}, m_tile, neg_m);
            v_f32_st_tnsr((int5){0, item, 0, 0, 0}, l_tile, z0);
            continue;
        }

        // 100% In-VRF load + scale of all 256 logits!
        float128 s01 = v_f32_mul_x2_b((float128){v_f32_ld_tnsr_b((int5){0,   m, g, 0, 0}, s_sram),
                                                 v_f32_ld_tnsr_b((int5){64,  m, g, 0, 0}, s_sram)}, kl, kl);
        float128 s23 = v_f32_mul_x2_b((float128){v_f32_ld_tnsr_b((int5){128, m, g, 0, 0}, s_sram),
                                                 v_f32_ld_tnsr_b((int5){192, m, g, 0, 0}, s_sram)}, kl, kl);
        float64 s0 = s01.v1, s1 = s01.v2, s2 = s23.v1, s3 = s23.v2;
        if (valid_end < 256) {
            const int64 ve = (int64)valid_end;
            s0 = v_f32_sel_less_i32_b(lid_i,       ve, s0, neg_m);
            s1 = v_f32_sel_less_i32_b(lid_i + 64,  ve, s1, neg_m);
            s2 = v_f32_sel_less_i32_b(lid_i + 128, ve, s2, neg_m);
            s3 = v_f32_sel_less_i32_b(lid_i + 192, ve, s3, neg_m);
        }

        float64 rmx = v_f32_max_b(v_f32_max_b(s0, s1), v_f32_max_b(s2, s3));
        rmx = v_f32_max_b(rmx, v_f32_mov_dual_group_all_b(rmx, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, qms_undef_f32()));
        rmx = v_f32_max_b(rmx, v_f32_mov_dual_group_all_b(rmx, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, qms_undef_f32()));
        rmx = v_f32_max_b(rmx, v_f32_mov_group_b(rmx, DM_ALL_MASK, DM_SWAP_GRP, qms_undef_f32()));
        rmx = v_f32_max_b(rmx, v_f32_shuffle_b(rmx, m4, 0, qms_undef_f32()));
        rmx = v_f32_max_b(rmx, v_f32_shuffle_b(rmx, m2, 0, qms_undef_f32()));
        rmx = v_f32_max_b(rmx, v_f32_shuffle_b(rmx, m1, 0, qms_undef_f32()));

        float64 e0, e1, e2, e3;
        QMS_EXP2_4(s0 - rmx, s1 - rmx, s2 - rmx, s3 - rmx, e0, e1, e2, e3);
        e0 = v_f32_sel_less_f32_b(s0, cut, z0, e0);
        e1 = v_f32_sel_less_f32_b(s1, cut, z0, e1);
        e2 = v_f32_sel_less_f32_b(s2, cut, z0, e2);
        e3 = v_f32_sel_less_f32_b(s3, cut, z0, e3);

        v_bf16_st_tnsr((int5){0,   m, g, 0, 0}, p_sram, dm_f32_pair_to_bf16_linear(e0, e1));
        v_bf16_st_tnsr((int5){128, m, g, 0, 0}, p_sram, dm_f32_pair_to_bf16_linear(e2, e3));

        float64 rsum = (e0 + e2) + (e1 + e3);
        rsum += v_f32_mov_dual_group_all_b(rsum, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, qms_undef_f32());
        rsum += v_f32_mov_dual_group_all_b(rsum, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, qms_undef_f32());
        rsum += v_f32_mov_group_b(rsum, DM_ALL_MASK, DM_SWAP_GRP, qms_undef_f32());
        rsum += v_f32_shuffle_b(rsum, m4, 0, qms_undef_f32());
        rsum += v_f32_shuffle_b(rsum, m2, 0, qms_undef_f32());
        rsum += v_f32_shuffle_b(rsum, m1, 0, qms_undef_f32());

        v_f32_st_tnsr((int5){0, item, 0, 0, 0}, m_tile, rmx);
        v_f32_st_tnsr((int5){0, item, 0, 0, 0}, l_tile, rsum);
    }
}
