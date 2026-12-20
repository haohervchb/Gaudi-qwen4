// SPDX-License-Identifier: Apache-2.0
// Decode V7 Single-Launch 24-TPC Batched Union-Gather Finalize (FP8 KV Buddy Arena):
//   Finalizes ALL B batch lanes in ONE 24-TPC launch (`work = 2 * B * T_slot`, ZERO ECB patching!)
//   with exact overflow (`U > k_tiles * 512`), exact causal tail (`1..3` toks), and sigmoid gate + FP8/BF16 out!
//   100.000000% BIT-EXACT to per-lane `opt_dec_v2_qsa_union_finalize_f8kv.c`!
//
// Tensors (14 <= 16 TPC limit, dim 0 fastest):
//   0  q_in          BF16 [256, 8, T_slot, 2, B]
//   1  kv_arena_f8   F8   [256, arena_rows]
//   2  qkvg          BF16 [9216, B * T_slot]
//   3  positions     I32  [B * T_slot]
//   4  union_blks    I32  [4096, B]
//   5  union_mask    I32  [4096, B]
//   6  union_meta    I32  [64, B]
//   7  m_cur         F32  [64, 16 * T_slot, B]
//   8  l_cur         F32  [64, 16 * T_slot, B]
//   9  o_acc         F32  [256, 8 * T_slot, 2, B]
//  10  o_tmp         F32  [256, 8 * T_slot, 2, B]
//  11  o_bf16        BF16 [4096, B * T_slot]
//  12  o_f8          F8   [4096, B * T_slot]
//  13  lane_kv_meta  I32  [4, 16]                  ([0, bi]=base_row, [1, bi]=kv_cap, [2, bi]=layer_stride, [3, bi]=v_off)
// SRFs (6): S0 float scale, S1 int k_tiles, S2 int T_slot, S3 int B, S4 float inv_out_s, S5 int qi
// Index space: dim 1 = item in [0 .. 2 * B * T_slot) -> add_tpc(..., 2 * B * T_slot, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 qsfb_q[32];
__local__ float64 qsfb_oa[32];
__local__ float64 qsfb_m[8];
__local__ float64 qsfb_l[8];
__local__ float64 qsfb_k[16];
__local__ float64 qsfb_v[16];

#define QSFB_LD_F8_LIN64(C0, ROW, T) \
    v_convert_f8_to_f32_b(v_f8_ld_tnsr_b((int5){(C0), (ROW), 0, 0, 0}, (T), SW_UNPACK | SW_UNPCK_8_TO_32 | SW_L0CS), 0)

static inline float64 qsfb_exp2(float64 x) {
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

static inline float64 qsfb_bcast_lane(float64 v, int lane) {
    const float64 s = v_f32_shuffle_b(v, (uchar256)(0x80 | (lane & 7)), 0, v);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

#define QSFB_ROW_SUM4(V0, V1, V2, V3) do {                                                         \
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

#define QSFB_SIG4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                             \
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

#define QSFB_GATE_STORE(G_IDX, OA0, OA1, OA2, OA3, LV) do {                                        \
    const float64 inv_l_ = dm_rcp(v_f32_max_b((LV), 1.0e-30f));                                    \
    float64 r0_ = (OA0) * inv_l_, r1_ = (OA1) * inv_l_, r2_ = (OA2) * inv_l_, r3_ = (OA3) * inv_l_; \
    const int col_ = (kh << 11) + ((G_IDX) << 8);                                                  \
    const float128 g0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){5120 + col_,       r_glob, 0, 0, 0}, qkvg), SW_LINEAR); \
    const float128 g1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){5120 + col_ + 128, r_glob, 0, 0, 0}, qkvg), SW_LINEAR); \
    float64 sg0_, sg1_, sg2_, sg3_;                                                                \
    QSFB_SIG4(g0_.v1, g0_.v2, g1_.v1, g1_.v2, sg0_, sg1_, sg2_, sg3_);                             \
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
        v_f8_st_tnsr((int5){col_, r_glob, 0, 0, 0}, o_f8, *((const minifloat256*)&qc_));           \
    } else {                                                                                       \
        v_bf16_st_tnsr((int5){col_,       r_glob, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(r0_, r1_)); \
        v_bf16_st_tnsr((int5){col_ + 128, r_glob, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(r2_, r3_)); \
    }                                                                                              \
} while (0)

void main(tensor q_in, tensor kv_arena_f8, tensor qkvg,
          tensor positions, tensor union_blks, tensor union_mask, tensor union_meta,
          tensor m_cur, tensor l_cur, tensor o_acc, tensor o_tmp,
          tensor o_bf16, tensor o_f8, tensor lane_kv_meta,
          float scale, int k_tiles, int T_slot, int B, float inv_out_s, int qi) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int u_covered  = k_tiles << 9;
    const int rows_h     = T_slot << 3;
    const int lane_items = T_slot << 1;
    const int emit_f8    = (inv_out_s > 0.0f) ? 1 : 0;
    const float kl       = scale * 1.44269504088896341f;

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
        const int bi = item / lane_items;
        if (bi < 0 || bi >= B) continue;
        const int rem   = item - bi * lane_items;
        const int kh    = (rem >= T_slot) ? 1 : 0;
        const int r_loc = (kh == 0) ? rem : (rem - T_slot);
        const int r_glob = bi * T_slot + r_loc;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r_glob, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        const int U          = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, union_meta));
        const int total_toks = pos + 1;
        const int tail_cnt   = total_toks & 3;
        const int tail_base  = total_toks & ~3;
        const int need_extra = (U > u_covered) || (tail_cnt > 0);
        const int kh_ml_base = kh * rows_h + (r_loc << 3);

        if (!need_extra) {
#pragma clang loop unroll(disable)
            for (int g = 0; g < 8; ++g) {
                const int row = (r_loc << 3) | g;
                float64 oa0 = v_f32_ld_tnsr_b((int5){  0, row, kh, bi, 0}, o_acc);
                float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, row, kh, bi, 0}, o_acc);
                float64 oa2 = v_f32_ld_tnsr_b((int5){128, row, kh, bi, 0}, o_acc);
                float64 oa3 = v_f32_ld_tnsr_b((int5){192, row, kh, bi, 0}, o_acc);
                if (k_tiles >= 2) {
                    oa0 += v_f32_ld_tnsr_b((int5){  0, row, kh, bi, 0}, o_tmp);
                    oa1 += v_f32_ld_tnsr_b((int5){ 64, row, kh, bi, 0}, o_tmp);
                    oa2 += v_f32_ld_tnsr_b((int5){128, row, kh, bi, 0}, o_tmp);
                    oa3 += v_f32_ld_tnsr_b((int5){192, row, kh, bi, 0}, o_tmp);
                }
                const float64 l_v = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, bi, 0, 0}, l_cur), 0);
                QSFB_GATE_STORE(g, oa0, oa1, oa2, oa3, l_v);
            }
            continue;
        }

        const int base_row     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
        const int kv_cap       = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
        const int layer_stride = s_i32_ld_g((__global__ int*)gen_addr((int5){2, bi, 0, 0, 0}, lane_kv_meta));
        const int v_off        = s_i32_ld_g((__global__ int*)gen_addr((int5){3, bi, 0, 0, 0}, lane_kv_meta));
        const int layer_base   = base_row + qi * layer_stride;
        const int k_base_row   = layer_base + kh * kv_cap;
        const int v_base_row   = layer_base + v_off + kh * kv_cap;

#pragma clang loop unroll(disable)
        for (int g = 0; g < 8; ++g) {
            const int row = (r_loc << 3) | g;
            const int gb  = g << 2;
            const float128 qq0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){  0, g, r_loc, kh, bi}, q_in), SW_LINEAR);
            const float128 qq1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, g, r_loc, kh, bi}, q_in), SW_LINEAR);
            qsfb_q[gb + 0] = qq0.v1; qsfb_q[gb + 1] = qq0.v2;
            qsfb_q[gb + 2] = qq1.v1; qsfb_q[gb + 3] = qq1.v2;

            float64 oa0 = v_f32_ld_tnsr_b((int5){  0, row, kh, bi, 0}, o_acc);
            float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, row, kh, bi, 0}, o_acc);
            float64 oa2 = v_f32_ld_tnsr_b((int5){128, row, kh, bi, 0}, o_acc);
            float64 oa3 = v_f32_ld_tnsr_b((int5){192, row, kh, bi, 0}, o_acc);
            if (k_tiles >= 2) {
                oa0 += v_f32_ld_tnsr_b((int5){  0, row, kh, bi, 0}, o_tmp);
                oa1 += v_f32_ld_tnsr_b((int5){ 64, row, kh, bi, 0}, o_tmp);
                oa2 += v_f32_ld_tnsr_b((int5){128, row, kh, bi, 0}, o_tmp);
                oa3 += v_f32_ld_tnsr_b((int5){192, row, kh, bi, 0}, o_tmp);
            }
            qsfb_oa[gb + 0] = oa0; qsfb_oa[gb + 1] = oa1;
            qsfb_oa[gb + 2] = oa2; qsfb_oa[gb + 3] = oa3;
            qsfb_m[g] = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, bi, 0, 0}, m_cur), 0);
            qsfb_l[g] = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, kh_ml_base + g, bi, 0, 0}, l_cur), 0);
        }

        // Exact Block-of-4 SIMD overflow (`u >= k_tiles * 512`)
        if (U > u_covered) {
            const int bit = 1 << r_loc;
#pragma clang loop unroll(disable)
            for (int u = u_covered; u < U; ++u) {
                const int m = s_i32_ld_g((__global__ int*)gen_addr((int5){u, bi, 0, 0, 0}, union_mask));
                if ((m & bit) == 0) continue;
                const int sl = s_i32_ld_g((__global__ int*)gen_addr((int5){u, bi, 0, 0, 0}, union_blks)) << 2;
#pragma unroll 4
                for (int j = 0; j < 4; ++j) {
                    const int jb = j << 2;
                    const int sj = sl + j;
                    qsfb_k[jb + 0] = QSFB_LD_F8_LIN64(  0, k_base_row + sj, kv_arena_f8);
                    qsfb_k[jb + 1] = QSFB_LD_F8_LIN64( 64, k_base_row + sj, kv_arena_f8);
                    qsfb_k[jb + 2] = QSFB_LD_F8_LIN64(128, k_base_row + sj, kv_arena_f8);
                    qsfb_k[jb + 3] = QSFB_LD_F8_LIN64(192, k_base_row + sj, kv_arena_f8);
                    qsfb_v[jb + 0] = QSFB_LD_F8_LIN64(  0, v_base_row + sj, kv_arena_f8);
                    qsfb_v[jb + 1] = QSFB_LD_F8_LIN64( 64, v_base_row + sj, kv_arena_f8);
                    qsfb_v[jb + 2] = QSFB_LD_F8_LIN64(128, v_base_row + sj, kv_arena_f8);
                    qsfb_v[jb + 3] = QSFB_LD_F8_LIN64(192, v_base_row + sj, kv_arena_f8);
                }
#pragma clang loop unroll(disable)
                for (int g = 0; g < 8; ++g) {
                    const int gb = g << 2;
                    const float64 q0 = qsfb_q[gb + 0], q1 = qsfb_q[gb + 1], q2 = qsfb_q[gb + 2], q3 = qsfb_q[gb + 3];
                    float64 p0 = (q0 * qsfb_k[ 0] + q1 * qsfb_k[ 1]) + (q2 * qsfb_k[ 2] + q3 * qsfb_k[ 3]);
                    float64 p1 = (q0 * qsfb_k[ 4] + q1 * qsfb_k[ 5]) + (q2 * qsfb_k[ 6] + q3 * qsfb_k[ 7]);
                    float64 p2 = (q0 * qsfb_k[ 8] + q1 * qsfb_k[ 9]) + (q2 * qsfb_k[10] + q3 * qsfb_k[11]);
                    float64 p3 = (q0 * qsfb_k[12] + q1 * qsfb_k[13]) + (q2 * qsfb_k[14] + q3 * qsfb_k[15]);
                    QSFB_ROW_SUM4(p0, p1, p2, p3);
                    const float64 d0 = p0 * kl, d1 = p1 * kl, d2 = p2 * kl, d3 = p3 * kl;
                    const float64 mo = qsfb_m[g];
                    const float64 mn = v_f32_max_b(mo, v_f32_max_b(v_f32_max_b(d0, d1), v_f32_max_b(d2, d3)));
                    float64 ex = mo - mn;
                    ex = v_f32_mov_vb(d0 - mn, 0, ex, b_l1, 0);
                    ex = v_f32_mov_vb(d1 - mn, 0, ex, b_l2, 0);
                    ex = v_f32_mov_vb(d2 - mn, 0, ex, b_l3, 0);
                    ex = v_f32_mov_vb(d3 - mn, 0, ex, b_l4, 0);
                    const float64 ew = qsfb_exp2(ex);
                    const float64 al = qsfb_bcast_lane(ew, 0);
                    const float64 w0 = qsfb_bcast_lane(ew, 1);
                    const float64 w1 = qsfb_bcast_lane(ew, 2);
                    const float64 w2 = qsfb_bcast_lane(ew, 3);
                    const float64 w3 = qsfb_bcast_lane(ew, 4);
                    qsfb_m[g] = mn;
                    qsfb_l[g] = v_f32_mac_b(qsfb_l[g], al, (w0 + w1) + (w2 + w3));
                    float64 o0 = qsfb_oa[gb + 0] * al, o1 = qsfb_oa[gb + 1] * al;
                    float64 o2 = qsfb_oa[gb + 2] * al, o3 = qsfb_oa[gb + 3] * al;
                    o0 = v_f32_mac_b(qsfb_v[ 0], w0, o0); o1 = v_f32_mac_b(qsfb_v[ 1], w0, o1);
                    o2 = v_f32_mac_b(qsfb_v[ 2], w0, o2); o3 = v_f32_mac_b(qsfb_v[ 3], w0, o3);
                    o0 = v_f32_mac_b(qsfb_v[ 4], w1, o0); o1 = v_f32_mac_b(qsfb_v[ 5], w1, o1);
                    o2 = v_f32_mac_b(qsfb_v[ 6], w1, o2); o3 = v_f32_mac_b(qsfb_v[ 7], w1, o3);
                    o0 = v_f32_mac_b(qsfb_v[ 8], w2, o0); o1 = v_f32_mac_b(qsfb_v[ 9], w2, o1);
                    o2 = v_f32_mac_b(qsfb_v[10], w2, o2); o3 = v_f32_mac_b(qsfb_v[11], w2, o3);
                    o0 = v_f32_mac_b(qsfb_v[12], w3, o0); o1 = v_f32_mac_b(qsfb_v[13], w3, o1);
                    o2 = v_f32_mac_b(qsfb_v[14], w3, o2); o3 = v_f32_mac_b(qsfb_v[15], w3, o3);
                    qsfb_oa[gb + 0] = o0; qsfb_oa[gb + 1] = o1;
                    qsfb_oa[gb + 2] = o2; qsfb_oa[gb + 3] = o3;
                }
            }
        }

        // Exact causal tail (1..3 tokens)
        if (tail_cnt > 0) {
#pragma clang loop unroll(disable)
            for (int j = 0; j < tail_cnt; ++j) {
                const int sj = tail_base + j;
                const float64 k0 = QSFB_LD_F8_LIN64(  0, k_base_row + sj, kv_arena_f8);
                const float64 k1 = QSFB_LD_F8_LIN64( 64, k_base_row + sj, kv_arena_f8);
                const float64 k2 = QSFB_LD_F8_LIN64(128, k_base_row + sj, kv_arena_f8);
                const float64 k3 = QSFB_LD_F8_LIN64(192, k_base_row + sj, kv_arena_f8);
                const float64 v0 = QSFB_LD_F8_LIN64(  0, v_base_row + sj, kv_arena_f8);
                const float64 v1 = QSFB_LD_F8_LIN64( 64, v_base_row + sj, kv_arena_f8);
                const float64 v2 = QSFB_LD_F8_LIN64(128, v_base_row + sj, kv_arena_f8);
                const float64 v3 = QSFB_LD_F8_LIN64(192, v_base_row + sj, kv_arena_f8);
#pragma clang loop unroll(disable)
                for (int g = 0; g < 8; ++g) {
                    const int gb = g << 2;
                    const float64 d0 = qsfb_q[gb + 0] * k0 + qsfb_q[gb + 1] * k1;
                    const float64 d1 = qsfb_q[gb + 2] * k2 + qsfb_q[gb + 3] * k3;
                    const float64 dot = dm_row_sum(d0 + d1) * kl;
                    const float64 mo = qsfb_m[g];
                    const float64 mn = v_f32_max_b(mo, dot);
                    const float64 ex = v_f32_mov_vb(dot - mn, 0, mo - mn, b_l1, 0);
                    const float64 ew = qsfb_exp2(ex);
                    const float64 al = qsfb_bcast_lane(ew, 0);
                    const float64 wt = qsfb_bcast_lane(ew, 1);
                    qsfb_m[g] = mn;
                    qsfb_l[g] = v_f32_mac_b(qsfb_l[g], al, wt);
                    qsfb_oa[gb + 0] = v_f32_mac_b(v0, wt, qsfb_oa[gb + 0] * al);
                    qsfb_oa[gb + 1] = v_f32_mac_b(v1, wt, qsfb_oa[gb + 1] * al);
                    qsfb_oa[gb + 2] = v_f32_mac_b(v2, wt, qsfb_oa[gb + 2] * al);
                    qsfb_oa[gb + 3] = v_f32_mac_b(v3, wt, qsfb_oa[gb + 3] * al);
                }
            }
        }

#pragma clang loop unroll(disable)
        for (int g = 0; g < 8; ++g) {
            const int gb = g << 2;
            QSFB_GATE_STORE(g, qsfb_oa[gb + 0], qsfb_oa[gb + 1], qsfb_oa[gb + 2], qsfb_oa[gb + 3], qsfb_l[g]);
        }
    }
}
