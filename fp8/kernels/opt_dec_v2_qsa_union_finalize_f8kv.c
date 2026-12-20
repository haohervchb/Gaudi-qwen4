// SPDX-License-Identifier: Apache-2.0
// Stage 2B Decode V2 Kernel — Full Direct Zero-Scale FP8 KV Cache (`opt_dec_v2_qsa_union_finalize_f8kv.o`):
//   Identical 14-tensor / 5-SRF ABI to `opt_dec_v2_qsa_union_finalize.c`, EXCEPT:
//   - Reads 1-byte FP8 `k_cache` (`F8 [256, kv_cap, 2]`) & `v_cache` (`F8 [256, kv_cap, 2]`) for overflow union blocks
//     (`u >= k_tiles * 512`) AND exact causal tail tokens (`1..3` tokens)!
//   - Upcasts directly FP8 -> linear FP32 in 1 load + 1 convert via Gaudi2 hardware `SW_UNPACK | SW_UNPCK_8_TO_32`
//     (zero software unpack, zero mov_dg, zero BF16 intermediate!).
//
// Tensors (14 <= 16 TPC limit, dim 0 fastest):
//   0  q_in        BF16 [256, 8, R_mme, 2]
//   1  k_cache     F8   [256, kv_cap, 2]
//   2  v_cache     F8   [256, kv_cap, 2]
//   3  qkvg        BF16 [9216, R_mme]
//   4  positions   I32  [R_mme]
//   5  union_blks  I32  [4096]
//   6  union_mask  I32  [4096]
//   7  union_meta  I32  [64]
//   8  m_cur       F32  [64, 16*R_mme]
//   9  l_cur       F32  [64, 16*R_mme]
//   10 o_acc       F32  [256, 8*R_mme, 2]
//   11 o_tmp       F32  [256, 8*R_mme, 2]
//   12 o_bf16      BF16 [4096, R_mme]
//   13 o_f8        F8   [4096, R_mme]
// SRFs (5): S0 float scale, S1 int k_tiles, S2 int T, S3 int R_mme, S4 float inv_out_s
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 qsff_q[32];
__local__ float64 qsff_oa[32];
__local__ float64 qsff_m[8];
__local__ float64 qsff_l[8];
__local__ float64 qsff_k[16];
__local__ float64 qsff_v[16];

#define QSFF_LD_F8_LIN64(C0, SL, KH, T) \
    v_convert_f8_to_f32_b(v_f8_ld_tnsr_b((int5){(C0), (SL), (KH), 0, 0}, (T), SW_UNPACK | SW_UNPCK_8_TO_32), 0)

static inline float64 qsff_exp2(float64 x) {
    const float64 t  = v_f32_max_b(x + (float64)127.0f, 0.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    const float64 f2 = f * f;
    const float64 q0 = v_f32_mac_b(f, 0.693147182f, (float64)1.0f);
    const float64 q1 = v_f32_mac_b(f, 0.0555036739f, (float64)0.240224212f);
    const float64 q2 = v_f32_mac_b(f, 0.00133856502f, (float64)0.00966100488f);
    const int64   b  = n << 23;
    return v_f32_mac_b(v_f32_mac_b(q2, f2, q1), f2, q0) * as_float64(b);
}

static inline float64 qsff_bcast_lane(float64 v, int lane) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (lane & 7)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

#define QSFF_ROW_SUM4(V0, V1, V2, V3) do {                                                         \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));            \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));            \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));            \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));            \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));            \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));            \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));            \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));            \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                               \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                               \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                               \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                               \
    (V0) += v_f32_shuffle_b((V0), shf4, 0, (V0));                                                  \
    (V1) += v_f32_shuffle_b((V1), shf4, 0, (V1));                                                  \
    (V2) += v_f32_shuffle_b((V2), shf4, 0, (V2));                                                  \
    (V3) += v_f32_shuffle_b((V3), shf4, 0, (V3));                                                  \
    (V0) += v_f32_shuffle_b((V0), shf2, 0, (V0));                                                  \
    (V1) += v_f32_shuffle_b((V1), shf2, 0, (V1));                                                  \
    (V2) += v_f32_shuffle_b((V2), shf2, 0, (V2));                                                  \
    (V3) += v_f32_shuffle_b((V3), shf2, 0, (V3));                                                  \
    (V0) += v_f32_shuffle_b((V0), shf1, 0, (V0));                                                  \
    (V1) += v_f32_shuffle_b((V1), shf1, 0, (V1));                                                  \
    (V2) += v_f32_shuffle_b((V2), shf1, 0, (V2));                                                  \
    (V3) += v_f32_shuffle_b((V3), shf1, 0, (V3));                                                  \
} while (0)

#define QSFF_SIG4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                             \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -80.0f), 80.0f);                            \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -80.0f), 80.0f);                            \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -80.0f), 80.0f);                            \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -80.0f), 80.0f);                            \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                  \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                  \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                  \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                  \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
    float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;    \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);        \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);        \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);        \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);        \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                 \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                 \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                \
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_)), d1_ = 1.0f + p1_ * (*((const float64*)&b1_)); \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_)), d3_ = 1.0f + p3_ * (*((const float64*)&b3_)); \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                   \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                   \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                   \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                   \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                \
    (o0) = e0_ * (2.0f - d0_ * e0_); (o1) = e1_ * (2.0f - d1_ * e1_);                              \
    (o2) = e2_ * (2.0f - d2_ * e2_); (o3) = e3_ * (2.0f - d3_ * e3_);                              \
} while (0)

#define QSFF_GATE_STORE(G_IDX, OA0, OA1, OA2, OA3, LV) do {                                        \
    const float64 inv_l_ = dm_rcp(v_f32_max_b((LV), 1.0e-30f));                                    \
    float64 r0_ = (OA0) * inv_l_, r1_ = (OA1) * inv_l_, r2_ = (OA2) * inv_l_, r3_ = (OA3) * inv_l_; \
    const int col_ = (kh << 11) + ((G_IDX) << 8);                                                  \
    const float128 g0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){5120 + col_,       r, 0, 0, 0}, qkvg), SW_LINEAR); \
    const float128 g1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){5120 + col_ + 128, r, 0, 0, 0}, qkvg), SW_LINEAR); \
    float64 sg0_, sg1_, sg2_, sg3_;                                                                \
    QSFF_SIG4(g0_.v1, g0_.v2, g1_.v1, g1_.v2, sg0_, sg1_, sg2_, sg3_);                             \
    r0_ *= sg0_; r1_ *= sg1_; r2_ *= sg2_; r3_ *= sg3_;                                            \
    if (emit_f8) {                                                                                 \
        const bfloat128 b0_ = dm_f32_pair_to_bf16_linear(                                          \
            v_f32_min_b(v_f32_max_b(r0_ * inv_out_s, -240.0f), 240.0f),                            \
            v_f32_min_b(v_f32_max_b(r1_ * inv_out_s, -240.0f), 240.0f));                           \
        const bfloat128 b1_ = dm_f32_pair_to_bf16_linear(                                          \
            v_f32_min_b(v_f32_max_b(r2_ * inv_out_s, -240.0f), 240.0f),                            \
            v_f32_min_b(v_f32_max_b(r3_ * inv_out_s, -240.0f), 240.0f));                           \
        const minifloat256 q_ = dm_bf16_pair_to_f8_256(b0_, b1_);                                  \
        const uchar256 qu_ = *((const uchar256*)&q_);                                              \
        const uchar256 qc_ = v_u8_sel_eq_u8_b(qu_, (unsigned char)0x80u, (unsigned char)0x00u, qu_); \
        v_f8_st_tnsr((int5){col_, r, 0, 0, 0}, o_f8, *((const minifloat256*)&qc_));                \
    } else {                                                                                       \
        v_bf16_st_tnsr((int5){col_,       r, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(r0_, r1_)); \
        v_bf16_st_tnsr((int5){col_ + 128, r, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(r2_, r3_)); \
    }                                                                                              \
} while (0)

void main(tensor q_in, tensor k_cache, tensor v_cache, tensor qkvg,
          tensor positions, tensor union_blks, tensor union_mask, tensor union_meta,
          tensor m_cur, tensor l_cur, tensor o_acc, tensor o_tmp,
          tensor o_bf16, tensor o_f8,
          float scale, int k_tiles, int T, int R_mme, float inv_out_s) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int U         = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, union_meta));
    const int u_covered = k_tiles << 9;
    const int rows_h    = R_mme << 3;
    const int emit_f8   = (inv_out_s > 0.0f) ? 1 : 0;
    const float kl      = scale * 1.44269504088896341f;

    const int64 lane_i = (int64)read_lane_id_4b_b();
    const uchar256 lid = (uchar256)read_lane_id_1b_b();
    const uchar256 shf4 = (((lid >> 2) ^ 4) & 7) | 0x80;
    const uchar256 shf2 = (((lid >> 2) ^ 2) & 7) | 0x80;
    const uchar256 shf1 = (((lid >> 2) ^ 1) & 7) | 0x80;
    const bool64 b_l1 = v_i32_cmp_eq_b(lane_i, (int64)1);
    const bool64 b_l2 = v_i32_cmp_eq_b(lane_i, (int64)2);
    const bool64 b_l3 = v_i32_cmp_eq_b(lane_i, (int64)3);
    const bool64 b_l4 = v_i32_cmp_eq_b(lane_i, (int64)4);

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int kh = (item >= T) ? 1 : 0;
        const int r  = (kh == 0) ? item : (item - T);
        if (r < 0 || r >= T) continue;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        const int total_toks = pos + 1;
        const int tail_cnt   = total_toks & 3;
        const int tail_base  = total_toks & ~3;
        const int need_extra = (U > u_covered) || (tail_cnt > 0);
        const int kh_ml_base = kh * rows_h + (r << 3);

        if (!need_extra) {
#pragma clang loop unroll(disable)
            for (int g = 0; g < 8; ++g) {
                const int row = (r << 3) | g;
                float64 oa0 = v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_acc);
                float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_acc);
                float64 oa2 = v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_acc);
                float64 oa3 = v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_acc);
                if (k_tiles >= 2) {
                    oa0 += v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_tmp);
                    oa1 += v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_tmp);
                    oa2 += v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_tmp);
                    oa3 += v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_tmp);
                }
                const float64 l_v = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, 0, 0, 0}, l_cur), 0);
                QSFF_GATE_STORE(g, oa0, oa1, oa2, oa3, l_v);
            }
            continue;
        }

#pragma clang loop unroll(disable)
        for (int g = 0; g < 8; ++g) {
            const int row = (r << 3) | g;
            const int gb  = g << 2;
            const float128 qq0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){  0, g, r, kh, 0}, q_in), SW_LINEAR);
            const float128 qq1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, g, r, kh, 0}, q_in), SW_LINEAR);
            qsff_q[gb + 0] = qq0.v1; qsff_q[gb + 1] = qq0.v2;
            qsff_q[gb + 2] = qq1.v1; qsff_q[gb + 3] = qq1.v2;

            float64 oa0 = v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_acc);
            float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_acc);
            float64 oa2 = v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_acc);
            float64 oa3 = v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_acc);
            if (k_tiles >= 2) {
                oa0 += v_f32_ld_tnsr_b((int5){  0, row, kh, 0, 0}, o_tmp);
                oa1 += v_f32_ld_tnsr_b((int5){ 64, row, kh, 0, 0}, o_tmp);
                oa2 += v_f32_ld_tnsr_b((int5){128, row, kh, 0, 0}, o_tmp);
                oa3 += v_f32_ld_tnsr_b((int5){192, row, kh, 0, 0}, o_tmp);
            }
            qsff_oa[gb + 0] = oa0; qsff_oa[gb + 1] = oa1;
            qsff_oa[gb + 2] = oa2; qsff_oa[gb + 3] = oa3;
            qsff_m[g] = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, 0, 0, 0}, m_cur), 0);
            qsff_l[g] = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, 0, 0, 0}, l_cur), 0);
        }

        // Block-of-4 SIMD batched overflow reading 1-byte FP8 KV!
        if (U > u_covered) {
            const int bit = 1 << r;
#pragma clang loop unroll(disable)
            for (int u = u_covered; u < U; ++u) {
                const int m = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, union_mask));
                if ((m & bit) == 0) continue;
                const int sl = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, union_blks)) << 2;
#pragma unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int jb = j << 2;
                    const int sj = sl + j;
                    qsff_k[jb + 0] = QSFF_LD_F8_LIN64(  0, sj, kh, k_cache);
                    qsff_k[jb + 1] = QSFF_LD_F8_LIN64( 64, sj, kh, k_cache);
                    qsff_k[jb + 2] = QSFF_LD_F8_LIN64(128, sj, kh, k_cache);
                    qsff_k[jb + 3] = QSFF_LD_F8_LIN64(192, sj, kh, k_cache);
                    qsff_v[jb + 0] = QSFF_LD_F8_LIN64(  0, sj, kh, v_cache);
                    qsff_v[jb + 1] = QSFF_LD_F8_LIN64( 64, sj, kh, v_cache);
                    qsff_v[jb + 2] = QSFF_LD_F8_LIN64(128, sj, kh, v_cache);
                    qsff_v[jb + 3] = QSFF_LD_F8_LIN64(192, sj, kh, v_cache);
                }
#pragma clang loop unroll(disable)
                for (int g = 0; g < 8; ++g) {
                    const int gb = g << 2;
                    const float64 q0 = qsff_q[gb + 0], q1 = qsff_q[gb + 1], q2 = qsff_q[gb + 2], q3 = qsff_q[gb + 3];
                    float64 p0 = (q0 * qsff_k[ 0] + q1 * qsff_k[ 1]) + (q2 * qsff_k[ 2] + q3 * qsff_k[ 3]);
                    float64 p1 = (q0 * qsff_k[ 4] + q1 * qsff_k[ 5]) + (q2 * qsff_k[ 6] + q3 * qsff_k[ 7]);
                    float64 p2 = (q0 * qsff_k[ 8] + q1 * qsff_k[ 9]) + (q2 * qsff_k[10] + q3 * qsff_k[11]);
                    float64 p3 = (q0 * qsff_k[12] + q1 * qsff_k[13]) + (q2 * qsff_k[14] + q3 * qsff_k[15]);
                    QSFF_ROW_SUM4(p0, p1, p2, p3);
                    const float64 d0 = p0 * kl, d1 = p1 * kl, d2 = p2 * kl, d3 = p3 * kl;
                    const float64 mo = qsff_m[g];
                    const float64 mn = v_f32_max_b(mo, v_f32_max_b(v_f32_max_b(d0, d1), v_f32_max_b(d2, d3)));
                    float64 ex = mo - mn;
                    ex = v_f32_mov_vb(d0 - mn, 0, ex, b_l1, 0);
                    ex = v_f32_mov_vb(d1 - mn, 0, ex, b_l2, 0);
                    ex = v_f32_mov_vb(d2 - mn, 0, ex, b_l3, 0);
                    ex = v_f32_mov_vb(d3 - mn, 0, ex, b_l4, 0);
                    const float64 ew = qsff_exp2(ex);
                    const float64 al = qsff_bcast_lane(ew, 0);
                    const float64 w0 = qsff_bcast_lane(ew, 1);
                    const float64 w1 = qsff_bcast_lane(ew, 2);
                    const float64 w2 = qsff_bcast_lane(ew, 3);
                    const float64 w3 = qsff_bcast_lane(ew, 4);
                    qsff_m[g] = mn;
                    qsff_l[g] = v_f32_mac_b(qsff_l[g], al, (w0 + w1) + (w2 + w3));
                    float64 o0 = qsff_oa[gb + 0] * al, o1 = qsff_oa[gb + 1] * al;
                    float64 o2 = qsff_oa[gb + 2] * al, o3 = qsff_oa[gb + 3] * al;
                    o0 = v_f32_mac_b(qsff_v[ 0], w0, o0); o1 = v_f32_mac_b(qsff_v[ 1], w0, o1);
                    o2 = v_f32_mac_b(qsff_v[ 2], w0, o2); o3 = v_f32_mac_b(qsff_v[ 3], w0, o3);
                    o0 = v_f32_mac_b(qsff_v[ 4], w1, o0); o1 = v_f32_mac_b(qsff_v[ 5], w1, o1);
                    o2 = v_f32_mac_b(qsff_v[ 6], w1, o2); o3 = v_f32_mac_b(qsff_v[ 7], w1, o3);
                    o0 = v_f32_mac_b(qsff_v[ 8], w2, o0); o1 = v_f32_mac_b(qsff_v[ 9], w2, o1);
                    o2 = v_f32_mac_b(qsff_v[10], w2, o2); o3 = v_f32_mac_b(qsff_v[11], w2, o3);
                    o0 = v_f32_mac_b(qsff_v[12], w3, o0); o1 = v_f32_mac_b(qsff_v[13], w3, o1);
                    o2 = v_f32_mac_b(qsff_v[14], w3, o2); o3 = v_f32_mac_b(qsff_v[15], w3, o3);
                    qsff_oa[gb + 0] = o0; qsff_oa[gb + 1] = o1;
                    qsff_oa[gb + 2] = o2; qsff_oa[gb + 3] = o3;
                }
            }
        }

        // Exact causal tail (1..3 tokens) reading 1-byte FP8 KV directly -> linear FP32!
        if (tail_cnt > 0) {
#pragma clang loop unroll(disable)
            for (int j = 0; j < tail_cnt; ++j) {
                const int sl = tail_base + j;
                const float64 k0 = QSFF_LD_F8_LIN64(  0, sl, kh, k_cache);
                const float64 k1 = QSFF_LD_F8_LIN64( 64, sl, kh, k_cache);
                const float64 k2 = QSFF_LD_F8_LIN64(128, sl, kh, k_cache);
                const float64 k3 = QSFF_LD_F8_LIN64(192, sl, kh, k_cache);
                const float64 v0 = QSFF_LD_F8_LIN64(  0, sl, kh, v_cache);
                const float64 v1 = QSFF_LD_F8_LIN64( 64, sl, kh, v_cache);
                const float64 v2 = QSFF_LD_F8_LIN64(128, sl, kh, v_cache);
                const float64 v3 = QSFF_LD_F8_LIN64(192, sl, kh, v_cache);
#pragma clang loop unroll(disable)
                for (int g = 0; g < 8; ++g) {
                    const int gb = g << 2;
                    const float64 d0 = qsff_q[gb + 0] * k0 + qsff_q[gb + 1] * k1;
                    const float64 d1 = qsff_q[gb + 2] * k2 + qsff_q[gb + 3] * k3;
                    const float64 dot = dm_row_sum(d0 + d1) * kl;
                    const float64 mo = qsff_m[g];
                    const float64 mn = v_f32_max_b(mo, dot);
                    const float64 ex = v_f32_mov_vb(dot - mn, 0, mo - mn, b_l1, 0);
                    const float64 ew = qsff_exp2(ex);
                    const float64 al = qsff_bcast_lane(ew, 0);
                    const float64 wt = qsff_bcast_lane(ew, 1);
                    qsff_m[g] = mn;
                    qsff_l[g] = v_f32_mac_b(qsff_l[g], al, wt);
                    qsff_oa[gb + 0] = v_f32_mac_b(v0, wt, qsff_oa[gb + 0] * al);
                    qsff_oa[gb + 1] = v_f32_mac_b(v1, wt, qsff_oa[gb + 1] * al);
                    qsff_oa[gb + 2] = v_f32_mac_b(v2, wt, qsff_oa[gb + 2] * al);
                    qsff_oa[gb + 3] = v_f32_mac_b(v3, wt, qsff_oa[gb + 3] * al);
                }
            }
        }

#pragma clang loop unroll(disable)
        for (int g = 0; g < 8; ++g) {
            const int gb = g << 2;
            QSFF_GATE_STORE(g, qsff_oa[gb + 0], qsff_oa[gb + 1], qsff_oa[gb + 2], qsff_oa[gb + 3], qsff_l[g]);
        }
    }
}
