// SPDX-License-Identifier: Apache-2.0
// Decode V8.14 Kernel 3/3 (L1I-Tiny <5 KiB, ZERO VLM, Dual-Issue FP32x2):
//   Pure-SRAM Online Merge + 3-NR 1/l + Sigmoid Gate + Direct FP8/BF16 Output for Dense MME QSA.
//   Grid = G * M items (M = 8 * T_slot).
//
// Tensors (9 <= 16 TPC limit, dim 0 fastest):
//   0  o_tile   F32  [256, M, G]
//   1  m_tile   F32  [64, M * G]  (1 full 256B cache line per item -> ZERO L1D false sharing!)
//   2  l_tile   F32  [64, M * G]
//   3  o_acc    F32  [256, M, G]
//   4  m_acc    F32  [64, M * G]
//   5  l_acc    F32  [64, M * G]
//   6  qkvg     BF16 [9216, B * T_slot]   (gate in cols 5120..9215)
//   7  o_bf16   BF16 [4096, B * T_slot]
//   8  o_f8     F8   [4096, B * T_slot]
// SRFs (5): b0, T_slot, M_srf, flags (bit0=is_last, bit1=is_first, bit2=apply_gate), inv_out_s (float)
#pragma clang fp contract(off)

#include "direct_math.h"

static inline minifloat256 qmf_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define QMF_EXP2_2(X0, X1, O0, O1) do {                                                                 \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const int64   n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64   n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f;                                                   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                      \
    (O0) = p0_ * as_float64(n0_ << 23);         (O1) = p1_ * as_float64(n1_ << 23);                     \
} while (0)

#define QMF_SIGMOID4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                               \
    const float64 c0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 87.0f);                                  \
    const float64 c1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 87.0f);                                  \
    const float64 c2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 87.0f);                                  \
    const float64 c3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 87.0f);                                  \
    const float64 t0_ = v_f32_mac_b(c0_, -1.4426950408889634f, (float64)127.0f);                        \
    const float64 t1_ = v_f32_mac_b(c1_, -1.4426950408889634f, (float64)127.0f);                        \
    const float64 t2_ = v_f32_mac_b(c2_, -1.4426950408889634f, (float64)127.0f);                        \
    const float64 t3_ = v_f32_mac_b(c3_, -1.4426950408889634f, (float64)127.0f);                        \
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
    const float64 d0_ = v_f32_mac_b(p0_, as_float64(n0_ << 23), (float64)1.0f);                         \
    const float64 d1_ = v_f32_mac_b(p1_, as_float64(n1_ << 23), (float64)1.0f);                         \
    const float64 d2_ = v_f32_mac_b(p2_, as_float64(n2_ << 23), (float64)1.0f);                         \
    const float64 d3_ = v_f32_mac_b(p3_, as_float64(n3_ << 23), (float64)1.0f);                         \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f); e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f); \
    e2_ = e2_ * v_f32_mac_b(-d2_, e2_, (float64)2.0f); e3_ = e3_ * v_f32_mac_b(-d3_, e3_, (float64)2.0f); \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f); e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f); \
    e2_ = e2_ * v_f32_mac_b(-d2_, e2_, (float64)2.0f); e3_ = e3_ * v_f32_mac_b(-d3_, e3_, (float64)2.0f); \
    (O0) = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                                \
    (O1) = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                                \
    (O2) = v_f32_mac_b(e2_, v_f32_mac_b(-d2_, e2_, (float64)1.0f), e2_);                                \
    (O3) = v_f32_mac_b(e3_, v_f32_mac_b(-d3_, e3_, (float64)1.0f), e3_);                                \
} while (0)

void main(tensor o_tile, tensor m_tile, tensor l_tile,
          tensor o_acc,  tensor m_acc,  tensor l_acc,
          tensor qkvg,   tensor o_bf16, tensor o_f8,
          int b0, int T_slot, int M_srf, int flags, float inv_out_s) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int M          = M_srf;
    const int is_last    = flags & 1;
    const int is_first   = (flags >> 1) & 1;
    const int apply_gate = (flags >> 2) & 1;
    const int emit_f8    = (inv_out_s > 0.0f) ? 1 : 0;
    const float64 iv_v   = (float64)inv_out_s;

    int cur_g = start[1] / M;
    int cur_m = start[1] - cur_g * M;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int g = cur_g;
        const int m = cur_m;
        if (++cur_m == M) { cur_m = 0; ++cur_g; }

        float128 o0 = {v_f32_ld_tnsr_b((int5){0,   m, g, 0, 0}, o_tile),
                       v_f32_ld_tnsr_b((int5){64,  m, g, 0, 0}, o_tile)};
        float128 o1 = {v_f32_ld_tnsr_b((int5){128, m, g, 0, 0}, o_tile),
                       v_f32_ld_tnsr_b((int5){192, m, g, 0, 0}, o_tile)};
        float64 lv = v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, l_tile);

        if (!is_first) {
            const float64 mt = v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, m_tile);
            const float64 ma = v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, m_acc);
            const float64 la = v_f32_ld_tnsr_b((int5){0, item, 0, 0, 0}, l_acc);
            const float128 oa0 = {v_f32_ld_tnsr_b((int5){0,   m, g, 0, 0}, o_acc),
                                  v_f32_ld_tnsr_b((int5){64,  m, g, 0, 0}, o_acc)};
            const float128 oa1 = {v_f32_ld_tnsr_b((int5){128, m, g, 0, 0}, o_acc),
                                  v_f32_ld_tnsr_b((int5){192, m, g, 0, 0}, o_acc)};
            const float64 nm = v_f32_max_b(ma, mt);
            float64 wa, wt;
            QMF_EXP2_2(ma - nm, mt - nm, wa, wt);
            o0 = v_f32_mac_x2_b(o0, wt, wt, v_f32_mul_x2_b(oa0, wa, wa), 0);
            o1 = v_f32_mac_x2_b(o1, wt, wt, v_f32_mul_x2_b(oa1, wa, wa), 0);
            lv = v_f32_mac_b(wt, lv, la * wa);
            if (!is_last) {
                v_f32_st_tnsr((int5){0,   m, g, 0, 0}, o_acc, o0.v1);
                v_f32_st_tnsr((int5){64,  m, g, 0, 0}, o_acc, o0.v2);
                v_f32_st_tnsr((int5){128, m, g, 0, 0}, o_acc, o1.v1);
                v_f32_st_tnsr((int5){192, m, g, 0, 0}, o_acc, o1.v2);
                v_f32_st_tnsr((int5){0, item, 0, 0, 0}, m_acc, nm);
                v_f32_st_tnsr((int5){0, item, 0, 0, 0}, l_acc, lv);
                continue;
            }
        }

        // Exact 3-NR reciprocal 1 / max(lv, 1e-30)
        lv = v_f32_max_b(lv, 1.0e-30f);
        float64 il = as_float64((int64)0x7ef311c3 - as_int64(lv));
        il = il * v_f32_mac_b(-lv, il, (float64)2.0f);
        il = il * v_f32_mac_b(-lv, il, (float64)2.0f);
        il = v_f32_mac_b(il, v_f32_mac_b(-lv, il, (float64)1.0f), il);
        o0 = v_f32_mul_x2_b(o0, il, il);
        o1 = v_f32_mul_x2_b(o1, il, il);

        const int b   = b0 + (g >> 1);
        const int kh  = g & 1;
        const int row = b * T_slot + (m >> 3);
        const int col = (kh << 11) + ((m & 7) << 8);

        if (apply_gate) {
            const float128 g0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){5120 + col,       row, 0, 0, 0}, qkvg), SW_LINEAR);
            const float128 g1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){5120 + col + 128, row, 0, 0, 0}, qkvg), SW_LINEAR);
            float64 s0, s1, s2, s3;
            QMF_SIGMOID4(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            o0 = v_f32_mul_x2_b(o0, s0, s1);
            o1 = v_f32_mul_x2_b(o1, s2, s3);
        }

        if (emit_f8) {
            const float128 q0 = v_f32_mul_x2_b(o0, iv_v, iv_v);
            const float128 q1 = v_f32_mul_x2_b(o1, iv_v, iv_v);
            const bfloat128 b0_bf = dm_f32_pair_to_bf16_linear(
                v_f32_min_b(v_f32_max_b(q0.v1, -240.0f), 240.0f),
                v_f32_min_b(v_f32_max_b(q0.v2, -240.0f), 240.0f));
            const bfloat128 b1_bf = dm_f32_pair_to_bf16_linear(
                v_f32_min_b(v_f32_max_b(q1.v1, -240.0f), 240.0f),
                v_f32_min_b(v_f32_max_b(q1.v2, -240.0f), 240.0f));
            const minifloat256 q = qmf_clear_neg0(dm_bf16_pair_to_f8_256(b0_bf, b1_bf));
            v_f8_st_tnsr((int5){col, row, 0, 0, 0}, o_f8, q);
        } else {
            v_bf16_st_tnsr((int5){col,       row, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(o0.v1, o0.v2));
            v_bf16_st_tnsr((int5){col + 128, row, 0, 0, 0}, o_bf16, dm_f32_pair_to_bf16_linear(o1.v1, o1.v2));
        }
    }
}
