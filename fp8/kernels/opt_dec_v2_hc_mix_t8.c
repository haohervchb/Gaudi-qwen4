// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P5-T8):
//   Ultra-Compact (< 6 KiB .text) 16*T-TPC Tile-Parallel HC Mix + Tile Amax for MME FP8 `hc_up_f8`!
//   Grid: 16 * T items (item = r * 16 + tile; up to 24 TPCs!).
//   Emits `u_bf16 [2048, T]` AND `tile_amax [64, T]` so `opt_dec_v2_quant_u_f8` overlaps behind MME!
//
// Tensors (6, dim 0 fastest):
//   0 up_out     BF16 [8192, T]
//   1 x_norm     BF16 [8192, T]
//   2 row_s      F32  [64, T]     (z_low_s per row)
//   3 col_s_int  F32  [8192]      (hc_up interleaved col scales)
//   4 u_bf16     BF16 [2048, T]
//   5 tile_amax  F32  [64, T]
// SRFs (1): S0 int do_descale (0 or 1)
#pragma clang fp contract(off)

#include "direct_math.h"

#define HMT8_SIG4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                              \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -80.0f), 80.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -80.0f), 80.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -80.0f), 80.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -80.0f), 80.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE), n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE), n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0), f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0), f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
    float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_)), d1_ = 1.0f + p1_ * (*((const float64*)&b1_)); \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_)), d3_ = 1.0f + p3_ * (*((const float64*)&b3_)); \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    (o0) = e0_ * (2.0f - d0_ * e0_); (o1) = e1_ * (2.0f - d1_ * e1_);                               \
    (o2) = e2_ * (2.0f - d2_ * e2_); (o3) = e3_ * (2.0f - d3_ * e3_);                               \
} while (0)

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor tile_amax, int do_descale) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r    = item >> 4;
        const int tile = item & 15;
        const int c    = tile << 7;
        float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, up_out));
        float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, up_out));
        float64_pair_t u2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, up_out));
        float64_pair_t u3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, up_out));
        if (do_descale) {
            const float64 sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
            u0.v1 *= v_f32_ld_tnsr_b((int5){c,        0, 0, 0, 0}, col_s_int) * sa;
            u0.v2 *= v_f32_ld_tnsr_b((int5){c + 64,   0, 0, 0, 0}, col_s_int) * sa;
            u1.v1 *= v_f32_ld_tnsr_b((int5){2048 + c, 0, 0, 0, 0}, col_s_int) * sa;
            u1.v2 *= v_f32_ld_tnsr_b((int5){2112 + c, 0, 0, 0, 0}, col_s_int) * sa;
            u2.v1 *= v_f32_ld_tnsr_b((int5){4096 + c, 0, 0, 0, 0}, col_s_int) * sa;
            u2.v2 *= v_f32_ld_tnsr_b((int5){4160 + c, 0, 0, 0, 0}, col_s_int) * sa;
            u3.v1 *= v_f32_ld_tnsr_b((int5){6144 + c, 0, 0, 0, 0}, col_s_int) * sa;
            u3.v2 *= v_f32_ld_tnsr_b((int5){6208 + c, 0, 0, 0, 0}, col_s_int) * sa;
        }
        float64 se0, se1, se2, se3, so0, so1, so2, so3;
        HMT8_SIG4(u0.v1, u1.v1, u2.v1, u3.v1, se0, se1, se2, se3);
        HMT8_SIG4(u0.v2, u1.v2, u2.v2, u3.v2, so0, so1, so2, so3);
        const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, x_norm));
        const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_norm));
        const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_norm));
        const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_norm));
        const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){
            ((se0 * h0.v1 + se1 * h1.v1) + (se2 * h2.v1 + se3 * h3.v1)) * 0.25f,
            ((so0 * h0.v2 + so1 * h1.v2) + (so2 * h2.v2 + so3 * h3.v2)) * 0.25f
        });
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
        const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(mb));
        v_f32_st_tnsr((int5){0, tile, r, 0, 0}, tile_amax, dm_row_max(v_f32_max_b(uf.v1, uf.v2)));
    }
}
