// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B (BF16) C = 1..64 Continuous-Batching GDN Suite (max_slots = 64, 100% LUT-free, small_vlm = 0):
//     - Q4_GDNB_MODE == 0 -> `qwen4_gdn_batch_conv.o`
//         Batched GDN k=4 depthwise causal conv1d + SiLU + load-balanced fused (a,b -> g,beta) across B = 1..64 slots!
//         * Incremental (ct, b) indexing avoids integer division inside hot loop and reuses conv_w[c, 0..3] in VRF!
//         * Distributes fused (a,b -> g,beta) across ct == (b & 63) so ALL 24 TPCs share ab2gb evenly at B = 16..64!
//     - Q4_GDNB_MODE == 1 -> `qwen4_gdn_batch_dec.o`
//         Batched 32-head Streaming Rank-K WY-GDN Decode/Verify + per-slot Lazy Rank-a Commit across B = 1..64 slots!
//         Grid = B * 32 (up to 2,048 items at B = 64 across 24 TPCs; max_slots = 64, 100% 32-bit safe!).
//
// 100% ABI-COMPATIBLE WITH build_batch8/{qwen4_gdn_batch_conv.o, qwen4_gdn_batch_dec.o} for B = 1..64, K = 1..8!
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GDNB_MODE
#define Q4_GDNB_MODE 0
#endif

// Compact < 1 ULP LUT-free exp(x)
static inline float64 gdnb64_exp_f32(float64 x) {
    const float64 xc = v_f32_max_b(v_f32_min_b(x, 87.0f), -87.0f);
    const float64 t  = v_f32_mac_b(xc, 1.4426950408889634f, (float64)127.0f);
    const int64   n  = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f  = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const float64 r = p * as_float64(n << 23);
    return v_f32_sel_less_f32_b(x, -87.0f, 0.0f, r);
}

#if (Q4_GDNB_MODE == 0)
// =====================================================================================================
// KERNEL 0: `qwen4_gdn_batch_conv.o` (0 VLM -> small_vlm = 0!)
// =====================================================================================================
#define GDNB64_SILU2_F32(z0, z1, o0, o1) do {                                                       \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f;                                               \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23;                                                   \
    const float64 d0_ = 1.0f + p0_ * as_float64(b0_);                                               \
    const float64 d1_ = 1.0f + p1_ * as_float64(b1_);                                               \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                             \
    e1_ = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                             \
    (o0) = (z0) * e0_;                                                                              \
    (o1) = (z1) * e1_;                                                                              \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor in6, tensor in7,
          tensor out0, tensor out1, tensor out2, tensor out3,
          int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int B            = (B_srf > 0) ? B_srf : 1;
    const int K            = (K_srf > 0) ? K_srf : 1;
    const int global_reset = flags & 1;
    const int save_snaps   = (flags >> 1) & 1;
    const int has_bias     = (flags >> 2) & 1;
    const int do_ab        = (flags >> 4) & 1;
    const int ab_is_bf16   = (flags >> 5) & 1;
    const int a_is_log     = (flags >> 6) & 1;
    const bfloat128 zbf    = (bfloat128)0;

    const uint64 lid       = read_lane_id_4b_b();
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi    = (int64)((lid >> 2) & 1u);

    int prev_ct = -1;
    float64 w0_lo = 0.0f, w0_hi = 0.0f;
    float64 w1_lo = 0.0f, w1_hi = 0.0f;
    float64 w2_lo = 0.0f, w2_hi = 0.0f;
    float64 w3_lo = 0.0f, w3_hi = 0.0f;
    float64 b_lo  = 0.0f, b_hi  = 0.0f;

    float64 neg_exp_a = 0.0f, dt_bias = 0.0f;
    int ab_loaded = 0;

    int cur_ct = (B > 1) ? (start[1] / B) : start[1];
    int cur_b  = start[1] - cur_ct * B;

    for (int item = start[1]; item < end[1]; ++item) {
        const int ct = cur_ct;
        const int b  = cur_b;
        if (++cur_b == B) { cur_b = 0; ++cur_ct; }
        const int c  = ct << 7;

        // Load & deinterleave conv_w[c, 0..3] ONCE across all B slots sharing tile ct!
        if (ct != prev_ct) {
            const float64_pair_t w0p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w1p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w2p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w3p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 3, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in1), shuf_eo, pick_hi);
            w0_lo = w0p.v1; w0_hi = w0p.v2;
            w1_lo = w1p.v1; w1_hi = w1p.v2;
            w2_lo = w2p.v1; w2_hi = w2p.v2;
            w3_lo = w3p.v1; w3_hi = w3p.v2;
            if (has_bias) {
                const float64_pair_t bp = dm_deinterleave_f32_128(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in3),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3), shuf_eo, pick_hi);
                b_lo = bp.v1; b_hi = bp.v2;
            } else {
                b_lo = 0.0f; b_hi = 0.0f;
            }
            prev_ct = ct;
        }

        const int slot    = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, in4));
        const int flags_b = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in4));
        const int is_rst  = global_reset | (flags_b & 1);
        const int r_base  = b * K;

        // Load-balanced fused a,b -> g,beta: slot b runs on ct == (b & 63) -> spreads evenly across all 24 TPCs!
        if (do_ab && ct == (b & 63)) {
            if (!ab_loaded) {
                const float64 a_raw = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in6, 31, 0, 0, (float64)0.0f);
                neg_exp_a = a_is_log ? -gdnb64_exp_f32(a_raw) : a_raw;
                dt_bias   = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in7, 31, 0, 0, (float64)0.0f);
                ab_loaded = 1;
            }
#pragma nounroll
            for (int k = 0; k < K; ++k) {
                const int r = r_base + k;
                float64 ab;
                if (ab_is_bf16) {
                    const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in5, 63, 0, 0, zbf);
                    ab = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
                } else {
                    ab = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in5);
                }
                const float64 b_vec    = v_f32_mov_dual_group_all_b(ab, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ab);
                const float64 g_vec    = neg_exp_a * dm_softplus_f32(ab + dt_bias);
                const float64 beta_vec = dm_sigmoid_f32(b_vec);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, g_vec,    31, 0);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, beta_vec, 31, 0);
            }
        }

        bfloat128 h0 = zbf, h1 = zbf, h2 = zbf;
        float64 f0_lo = 0.0f, f0_hi = 0.0f;
        float64 f1_lo = 0.0f, f1_hi = 0.0f;
        float64 f2_lo = 0.0f, f2_hi = 0.0f;
        if (!is_rst) {
            h0 = v_bf16_ld_tnsr_b((int5){c, 0, slot, 0, 0}, in2);
            h1 = v_bf16_ld_tnsr_b((int5){c, 1, slot, 0, 0}, in2);
            h2 = v_bf16_ld_tnsr_b((int5){c, 2, slot, 0, 0}, in2);
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(h0);
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(h1);
            const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(h2);
            f0_lo = p0.v1; f0_hi = p0.v2;
            f1_lo = p1.v1; f1_hi = p1.v2;
            f2_lo = p2.v1; f2_hi = p2.v2;
        }

#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const bfloat128 cur = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(cur);

            float64 acc_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo);
            float64 acc_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
            acc_lo = v_f32_mac_b(f1_lo, w1_lo, acc_lo);
            acc_hi = v_f32_mac_b(f1_hi, w1_hi, acc_hi);
            acc_lo = v_f32_mac_b(f2_lo, w2_lo, acc_lo);
            acc_hi = v_f32_mac_b(f2_hi, w2_hi, acc_hi);
            acc_lo = v_f32_mac_b(f3.v1, w3_lo, acc_lo);
            acc_hi = v_f32_mac_b(f3.v2, w3_hi, acc_hi);

            float64 s_lo, s_hi;
            GDNB64_SILU2_F32(acc_lo, acc_hi, s_lo, s_hi);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s_lo, s_hi}));

            f0_lo = f1_lo; f0_hi = f1_hi;
            f1_lo = f2_lo; f1_hi = f2_hi;
            f2_lo = f3.v1; f2_hi = f3.v2;
            h0 = h1;
            h1 = h2;
            h2 = cur;

            if (save_snaps) {
                v_bf16_st_tnsr((int5){c, 0, k, slot, 0}, out1, h0);
                v_bf16_st_tnsr((int5){c, 1, k, slot, 0}, out1, h1);
                v_bf16_st_tnsr((int5){c, 2, k, slot, 0}, out1, h2);
            }
        }

        if (!save_snaps) {
            v_bf16_st_tnsr((int5){c, 0, slot, 0, 0}, out1, h0);
            v_bf16_st_tnsr((int5){c, 1, slot, 0, 0}, out1, h1);
            v_bf16_st_tnsr((int5){c, 2, slot, 0, 0}, out1, h2);
        }
    }
}

#elif (Q4_GDNB_MODE == 1)
// =====================================================================================================
// KERNEL 1: `qwen4_gdn_batch_dec.o` (72 KiB Large-VLM, small_vlm = 0, B = 1..64, max_slots = 64!)
// =====================================================================================================
__local__ float64 gdnb64_s_lo[128];
__local__ float64 gdnb64_s_hi[128];
__local__ float64 gdnb64_q[16];  // [0..7]=lo, [8..15]=hi
__local__ float64 gdnb64_k[16];  // [0..7]=lo, [8..15]=hi

#define GDNB64_WY_P_LO(i)  gdnb64_s_lo[(i)]
#define GDNB64_WY_P_HI(i)  gdnb64_s_hi[(i)]
#define GDNB64_WY_U_LO(i)  gdnb64_s_lo[10 + (i)]
#define GDNB64_WY_U_HI(i)  gdnb64_s_hi[10 + (i)]
#define GDNB64_WY_D_LO(i)  gdnb64_s_lo[20 + (i)]
#define GDNB64_WY_D_HI(i)  gdnb64_s_hi[20 + (i)]
#define GDNB64_WY_KI(i)    gdnb64_s_lo[30 + (i)]

static inline float64 gdnb64_rsqrt(float64 x) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(x) >> 1));
    const float64 hx = x * -0.5f;
    y = y * v_f32_mac_b(hx, y * y, (float64)1.5f);
    return y * v_f32_mac_b(hx, y * y, (float64)1.5f);
}

static inline float64 gdnb64_rep_src_h16(float64 src, int h16) {
    const int d2 = (h16 >> 1) & 3;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float64 gdnb64_rep_h16(float64 lo, float64 hi, int h16) {
    const int dg = h16 >> 1;
    const int d2 = dg & 3;
    const float64 src = (dg < 4) ? lo : hi;
    float64 g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src, d2 == 0, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, d2 == 1, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, d2 == 2, 0);
    g = v_f32_mov_dual_group_all_b(src, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, d2 == 3, 0);
    return v_f32_mov_group_b(g, DM_ALL_MASK, DM_SWAP_GRP, g, h16 & 1, 0);
}

static inline float128 gdnb64_sigmoid_x2(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float128 xc = {
        v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f),
        v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)
    };
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {
        v_convert_f32_to_i32_b(t.v1, SW_RHNE),
        v_convert_f32_to_i32_b(t.v2, SW_RHNE)
    };
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, (float64)0.0096181291f, 0.0555041087f, (float64)0.0096181291f, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(
        p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {
        as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
        as_float64((int64)0x7ef311c3 - as_int64(d.v2))
    };
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

#define GDNB64_RSQRT2(X0, X1, Y0, Y1) do {                                                              \
    const float64 hx0_ = (X0) * -0.5f, hx1_ = (X1) * -0.5f;                                             \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64((X0)) >> 1));                                \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64((X1)) >> 1));                                \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                            \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                            \
    y0_ = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                            \
    y1_ = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                            \
    (Y0) = y0_ * v_f32_mac_b(hx0_, y0_ * y0_, (float64)1.5f);                                           \
    (Y1) = y1_ * v_f32_mac_b(hx1_, y1_ * y1_, (float64)1.5f);                                           \
} while (0)

#define GDNB64_ROW_SUM1(V0, M4, M2, M1) do {                                                            \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
} while (0)

#define GDNB64_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                        \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                       \
} while (0)

#define GDNB64_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                 \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                 \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                 \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                 \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                 \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                    \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                    \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                    \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                    \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                       \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                       \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                       \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                       \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                       \
} while (0)

#define GDNB64_R1_LOAD_A0_2(KB, D0, D1) do {                                                            \
    tk0 = v_f32_shuffle_b(k0_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(k0_grp, (uchar256)(D1), 0, tk1);                                              \
    const float128 s0_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){0,  (KB) + 0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0),                  \
        v_f32_ld_tnsr_b((int5){64, (KB) + 0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)                   \
    };                                                                                                  \
    const float128 s1_ = {                                                                              \
        v_f32_ld_tnsr_b((int5){0,  (KB) + 1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0),                  \
        v_f32_ld_tnsr_b((int5){64, (KB) + 1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)                   \
    };                                                                                                  \
    gdnb64_s_lo[(KB) + 0] = s0_.v1; gdnb64_s_hi[(KB) + 0] = s0_.v2;                                     \
    gdnb64_s_lo[(KB) + 1] = s1_.v1; gdnb64_s_hi[(KB) + 1] = s1_.v2;                                     \
    vp0 = v_f32_mac_x2_b(s0_, tk0, tk0, vp0, 0);                                                        \
    vp1 = v_f32_mac_x2_b(s1_, tk1, tk1, vp1, 0);                                                        \
} while (0)

#define GDNB64_R1_BLAST_2(KB, D0, D1) do {                                                              \
    tk0 = v_f32_shuffle_b(kc_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kc_grp, (uchar256)(D1), 0, tk1);                                              \
    tq0 = v_f32_shuffle_b(qc_grp, (uchar256)(D0), 0, tq0);                                              \
    tq1 = v_f32_shuffle_b(qc_grp, (uchar256)(D1), 0, tq1);                                              \
    float128 s0_ = {gdnb64_s_lo[(KB) + 0], gdnb64_s_hi[(KB) + 0]};                                      \
    float128 s1_ = {gdnb64_s_lo[(KB) + 1], gdnb64_s_hi[(KB) + 1]};                                      \
    s0_ = v_f32_mul_x2_b(s0_, decay, decay);                                                            \
    s1_ = v_f32_mul_x2_b(s1_, decay, decay);                                                            \
    s0_ = v_f32_mac_x2_b(delta, tk0, tk0, s0_, 0);                                                      \
    s1_ = v_f32_mac_x2_b(delta, tk1, tk1, s1_, 0);                                                      \
    v_f32_st_tnsr((int5){0,  (KB) + 0, h, slot, 0}, s_pool_out, s0_.v1);                                \
    v_f32_st_tnsr((int5){64, (KB) + 0, h, slot, 0}, s_pool_out, s0_.v2);                                \
    v_f32_st_tnsr((int5){0,  (KB) + 1, h, slot, 0}, s_pool_out, s1_.v1);                                \
    v_f32_st_tnsr((int5){64, (KB) + 1, h, slot, 0}, s_pool_out, s1_.v2);                                \
    o0 = v_f32_mac_x2_b(s0_, tq0, tq0, o0, 0);                                                          \
    o1 = v_f32_mac_x2_b(s1_, tq1, tq1, o1, 0);                                                          \
} while (0)

#define GDNB64_WY_UPD_4(SA, SB, SC, SD, D0, D1, D2, D3) do {                                            \
    tk0 = v_f32_shuffle_b(kj_grp, (uchar256)(D0), 0, tk0);                                              \
    tk1 = v_f32_shuffle_b(kj_grp, (uchar256)(D1), 0, tk1);                                              \
    tq0 = v_f32_shuffle_b(kj_grp, (uchar256)(D2), 0, tq0);                                              \
    tq1 = v_f32_shuffle_b(kj_grp, (uchar256)(D3), 0, tq1);                                              \
    (SA) = v_f32_mac_x2_b(dj, tk0, tk0, (SA), 0);                                                       \
    (SB) = v_f32_mac_x2_b(dj, tk1, tk1, (SB), 0);                                                       \
    (SC) = v_f32_mac_x2_b(dj, tq0, tq0, (SC), 0);                                                       \
    (SD) = v_f32_mac_x2_b(dj, tq1, tq1, (SD), 0);                                                       \
} while (0)

#define GDNB64_WY_PROJ2T_ROW(SV, IDX) do {                                                              \
    const uchar256 shm_ = (uchar256)(IDX);                                                              \
    tk0 = v_f32_shuffle_b(kr0, shm_, 0, tk0);                                                           \
    tq0 = v_f32_shuffle_b(qr0, shm_, 0, tq0);                                                           \
    tk1 = v_f32_shuffle_b(kr1, shm_, 0, tk1);                                                           \
    tq1 = v_f32_shuffle_b(qr1, shm_, 0, tq1);                                                           \
    p0 = v_f32_mac_x2_b((SV), tk0, tk0, p0, 0);                                                         \
    u0 = v_f32_mac_x2_b((SV), tq0, tq0, u0, 0);                                                         \
    p1 = v_f32_mac_x2_b((SV), tk1, tk1, p1, 0);                                                         \
    u1 = v_f32_mac_x2_b((SV), tq1, tq1, u1, 0);                                                         \
} while (0)

void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_pool_in, tensor s_pool_out, tensor out_bf16,
          tensor log_pool_in, tensor log_pool_out, tensor slot_meta,
          float l2_eps, float norm_eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    (void)B_srf;
    const int global_reset  = flags & 1;
    const int snap_mode     = (flags >> 1) & 3;
    const int use_silu_gate = (flags >> 3) & 1;
    const int commit_only   = (flags >> 4) & 1;
    const int K = commit_only ? 0 : ((K_srf > 0) ? K_srf : 1);

    const float q_scale = 0.08838834764831845f;
    const float inv_128 = 1.0f / 128.0f;
    const float64 z0    = 0.0f;
    const float128 z128 = {0.0f, 0.0f};

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const float128 nw = {
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)
    };

    for (int item = start[1]; item < end[1]; ++item) {
        const int b = item >> 5;
        const int h = item & 31;

        const int slot      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, slot_meta));
        const int pending_a = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, slot_meta));
        const int log_cur   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, slot_meta)) & 1;
        const int flags_b   = s_i32_ld_g((__global__ int*)gen_addr((int5){3, b, 0, 0, 0}, slot_meta));
        const int reset_b   = global_reset | (flags_b & 1);
        const int do_ld     = !reset_b;
        const int log_nxt   = log_cur ^ 1;

        if (commit_only && pending_a <= 0 && !reset_b) continue;

        const int h_kv   = h >> 1;
        const int q_col  = h_kv << 7;
        const int k_col  = 2048 + q_col;
        const int v_col  = 4096 + (h << 7);
        const int z_col  = h << 7;
        const int r_base = b * K;
        float64 tk0 = z0, tk1 = z0, tq0 = z0, tq1 = z0;

#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 qf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            GDNB64_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            GDNB64_RSQRT2(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rqs = rq * q_scale;
            gdnb64_q[k]     = qf.v1 * rqs; gdnb64_q[8 + k] = qf.v2 * rqs;
            gdnb64_k[k]     = kf.v1 * rk;  gdnb64_k[8 + k] = kf.v2 * rk;
        }

        const int fast_r1 = (!commit_only && snap_mode == 0 && K == 1 && pending_a == 0);

        if (fast_r1) {
            const float64 k0_lo = gdnb64_k[0], k0_hi = gdnb64_k[8];
            const float64 q0_lo = gdnb64_q[0], q0_hi = gdnb64_q[8];
            float128 vp0 = z128, vp1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 k0_grp = gdnb64_rep_h16(k0_lo, k0_hi, h16);
                const int kb = h16 << 3;
                GDNB64_R1_LOAD_A0_2(kb + 0, 128, 129);
                GDNB64_R1_LOAD_A0_2(kb + 2, 130, 131);
                GDNB64_R1_LOAD_A0_2(kb + 4, 132, 133);
                GDNB64_R1_LOAD_A0_2(kb + 6, 134, 135);
            }
            const float128 vp_cur = v_f32_add_x2_b(vp0, vp1.v1, vp1.v2);
            const float128 v_cur = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v_col, r_base, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r_base, 0, 0, 0}, g_in));
            const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r_base, 0, 0, 0}, beta_in));
            const float64 decay  = gdnb64_exp_f32((float64)g_cur);
            const float64 beta_v = (float64)beta_cur;
            const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp_cur, -decay, v_cur, -decay, 0), beta_v, beta_v);

            float128 o0 = z128, o1 = z128;
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const float64 kc_grp = gdnb64_rep_h16(k0_lo, k0_hi, h16);
                const float64 qc_grp = gdnb64_rep_h16(q0_lo, q0_hi, h16);
                const int kb = h16 << 3;
                GDNB64_R1_BLAST_2(kb + 0, 128, 129);
                GDNB64_R1_BLAST_2(kb + 2, 130, 131);
                GDNB64_R1_BLAST_2(kb + 4, 132, 133);
                GDNB64_R1_BLAST_2(kb + 6, 134, 135);
            }
            const float128 o = v_f32_add_x2_b(o0, o1.v1, o1.v2);
            gdnb64_q[0] = o.v1; gdnb64_q[8] = o.v2;
        } else {
            float64 D_tot = 1.0f;
            if (pending_a > 0) {
                float64 suf = 1.0f;
#pragma nounroll
                for (int j = pending_a - 1; j >= 0; --j) {
                    const float128 d_raw = {
                        v_f32_ld_tnsr_b((int5){0,  h,      j, log_cur, slot}, log_pool_in),
                        v_f32_ld_tnsr_b((int5){64, h,      j, log_cur, slot}, log_pool_in)
                    };
                    const float128 d_sc = v_f32_mul_x2_b(d_raw, suf, suf);
                    GDNB64_WY_D_LO(j)    = d_sc.v1;
                    GDNB64_WY_D_HI(j)    = d_sc.v2;
                    GDNB64_WY_KI(j)      = v_f32_ld_tnsr_b((int5){0,  32 + h, j, log_cur, slot}, log_pool_in);
                    GDNB64_WY_KI(8 + j)  = v_f32_ld_tnsr_b((int5){64, 32 + h, j, log_cur, slot}, log_pool_in);
                    const float gj_s     = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 64, j, log_cur, slot}, log_pool_in));
                    suf = suf * gdnb64_exp_f32((float64)gj_s);
                }
                D_tot = suf;
            }

#pragma nounroll
            for (int k = 0; k < K; ++k) {
                GDNB64_WY_P_LO(k) = z0; GDNB64_WY_P_HI(k) = z0;
                GDNB64_WY_U_LO(k) = z0; GDNB64_WY_U_HI(k) = z0;
            }

            const int commit_sa_now = (snap_mode != 0 || commit_only) && ((pending_a > 0) || reset_b);
#pragma nounroll
            for (int h16 = 0; h16 < 16; ++h16) {
                const int kb = h16 << 3;
                const int h_off = (h16 >= 8) ? 8 : 0;
                float128 s0 = {v_f32_ld_tnsr_b((int5){0, kb+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+0, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s1 = {v_f32_ld_tnsr_b((int5){0, kb+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+1, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s2 = {v_f32_ld_tnsr_b((int5){0, kb+2, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+2, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s3 = {v_f32_ld_tnsr_b((int5){0, kb+3, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+3, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s4 = {v_f32_ld_tnsr_b((int5){0, kb+4, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+4, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s5 = {v_f32_ld_tnsr_b((int5){0, kb+5, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+5, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s6 = {v_f32_ld_tnsr_b((int5){0, kb+6, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+6, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};
                float128 s7 = {v_f32_ld_tnsr_b((int5){0, kb+7, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0), v_f32_ld_tnsr_b((int5){64, kb+7, h, slot, 0}, s_pool_in, 0, z0, do_ld, 0)};

                if (pending_a > 0) {
                    s0 = v_f32_mul_x2_b(s0, D_tot, D_tot); s1 = v_f32_mul_x2_b(s1, D_tot, D_tot);
                    s2 = v_f32_mul_x2_b(s2, D_tot, D_tot); s3 = v_f32_mul_x2_b(s3, D_tot, D_tot);
                    s4 = v_f32_mul_x2_b(s4, D_tot, D_tot); s5 = v_f32_mul_x2_b(s5, D_tot, D_tot);
                    s6 = v_f32_mul_x2_b(s6, D_tot, D_tot); s7 = v_f32_mul_x2_b(s7, D_tot, D_tot);
#pragma nounroll
                    for (int j = 0; j < pending_a; ++j) {
                        const float128 dj = {GDNB64_WY_D_LO(j), GDNB64_WY_D_HI(j)};
                        const float64 kj_grp = gdnb64_rep_src_h16(GDNB64_WY_KI(h_off + j), h16);
                        GDNB64_WY_UPD_4(s0, s1, s2, s3, 128, 129, 130, 131);
                        GDNB64_WY_UPD_4(s4, s5, s6, s7, 132, 133, 134, 135);
                    }
                }
                if (commit_sa_now) {
                    v_f32_st_tnsr((int5){0, kb+0, h, slot, 0}, s_pool_out, s0.v1); v_f32_st_tnsr((int5){64, kb+0, h, slot, 0}, s_pool_out, s0.v2);
                    v_f32_st_tnsr((int5){0, kb+1, h, slot, 0}, s_pool_out, s1.v1); v_f32_st_tnsr((int5){64, kb+1, h, slot, 0}, s_pool_out, s1.v2);
                    v_f32_st_tnsr((int5){0, kb+2, h, slot, 0}, s_pool_out, s2.v1); v_f32_st_tnsr((int5){64, kb+2, h, slot, 0}, s_pool_out, s2.v2);
                    v_f32_st_tnsr((int5){0, kb+3, h, slot, 0}, s_pool_out, s3.v1); v_f32_st_tnsr((int5){64, kb+3, h, slot, 0}, s_pool_out, s3.v2);
                    v_f32_st_tnsr((int5){0, kb+4, h, slot, 0}, s_pool_out, s4.v1); v_f32_st_tnsr((int5){64, kb+4, h, slot, 0}, s_pool_out, s4.v2);
                    v_f32_st_tnsr((int5){0, kb+5, h, slot, 0}, s_pool_out, s5.v1); v_f32_st_tnsr((int5){64, kb+5, h, slot, 0}, s_pool_out, s5.v2);
                    v_f32_st_tnsr((int5){0, kb+6, h, slot, 0}, s_pool_out, s6.v1); v_f32_st_tnsr((int5){64, kb+6, h, slot, 0}, s_pool_out, s6.v2);
                    v_f32_st_tnsr((int5){0, kb+7, h, slot, 0}, s_pool_out, s7.v1); v_f32_st_tnsr((int5){64, kb+7, h, slot, 0}, s_pool_out, s7.v2);
                }

#pragma nounroll
                for (int k = 0; k < K; k += 2) {
                    const int k1 = (k + 1 < K) ? (k + 1) : k;
                    const float64 kr0 = gdnb64_rep_src_h16(gdnb64_k[h_off + k],  h16);
                    const float64 qr0 = gdnb64_rep_src_h16(gdnb64_q[h_off + k],  h16);
                    const float64 kr1 = gdnb64_rep_src_h16(gdnb64_k[h_off + k1], h16);
                    const float64 qr1 = gdnb64_rep_src_h16(gdnb64_q[h_off + k1], h16);
                    float128 p0 = {GDNB64_WY_P_LO(k),     GDNB64_WY_P_HI(k)};
                    float128 u0 = {GDNB64_WY_U_LO(k),     GDNB64_WY_U_HI(k)};
                    float128 p1 = {GDNB64_WY_P_LO(k + 1), GDNB64_WY_P_HI(k + 1)};
                    float128 u1 = {GDNB64_WY_U_LO(k + 1), GDNB64_WY_U_HI(k + 1)};
                    GDNB64_WY_PROJ2T_ROW(s0, 128);
                    GDNB64_WY_PROJ2T_ROW(s1, 129);
                    GDNB64_WY_PROJ2T_ROW(s2, 130);
                    GDNB64_WY_PROJ2T_ROW(s3, 131);
                    GDNB64_WY_PROJ2T_ROW(s4, 132);
                    GDNB64_WY_PROJ2T_ROW(s5, 133);
                    GDNB64_WY_PROJ2T_ROW(s6, 134);
                    GDNB64_WY_PROJ2T_ROW(s7, 135);
                    GDNB64_WY_P_LO(k)     = p0.v1; GDNB64_WY_P_HI(k)     = p0.v2;
                    GDNB64_WY_U_LO(k)     = u0.v1; GDNB64_WY_U_HI(k)     = u0.v2;
                    GDNB64_WY_P_LO(k + 1) = p1.v1; GDNB64_WY_P_HI(k + 1) = p1.v2;
                    GDNB64_WY_U_LO(k + 1) = u1.v1; GDNB64_WY_U_HI(k + 1) = u1.v2;
                }
            }
            if (commit_only) continue;

            float64 D_r = 1.0f;
#pragma nounroll
            for (int k = 0; k < K; ++k) {
                const int r = r_base + k;
                const float64 kr_lo = gdnb64_k[k], kr_hi = gdnb64_k[8 + k];
                const float64 qr_lo = gdnb64_q[k], qr_hi = gdnb64_q[8 + k];
                float128 vp    = v_f32_mul_x2_b((float128){GDNB64_WY_P_LO(k), GDNB64_WY_P_HI(k)}, D_r, D_r);
                float128 o_pre = v_f32_mul_x2_b((float128){GDNB64_WY_U_LO(k), GDNB64_WY_U_HI(k)}, D_r, D_r);
#pragma nounroll
                for (int j = 0; j < k; j += 2) {
                    const int has1 = (j + 1 < k);
                    const int j1   = has1 ? (j + 1) : j;
                    const float64 kj0_lo = gdnb64_k[j],  kj0_hi = gdnb64_k[8 + j];
                    const float64 kj1_lo = gdnb64_k[j1], kj1_hi = gdnb64_k[8 + j1];
                    float64 kk0 = v_f32_mac_b(kr_lo, kj0_lo, kr_hi * kj0_hi);
                    float64 qk0 = v_f32_mac_b(qr_lo, kj0_lo, qr_hi * kj0_hi);
                    float64 kk1 = v_f32_mac_b(kr_lo, kj1_lo, kr_hi * kj1_hi);
                    float64 qk1 = v_f32_mac_b(qr_lo, kj1_lo, qr_hi * kj1_hi);
                    GDNB64_ROW_SUM4(kk0, qk0, kk1, qk1, m4, m2, m1);
                    kk1 = v_f32_mov_b(z0, 0, kk1, !has1, 0);
                    qk1 = v_f32_mov_b(z0, 0, qk1, !has1, 0);
                    const float128 dj0 = {GDNB64_WY_D_LO(j),  GDNB64_WY_D_HI(j)};
                    const float128 dj1 = {GDNB64_WY_D_LO(j1), GDNB64_WY_D_HI(j1)};
                    vp    = v_f32_mac_x2_b(dj0, kk0, kk0, vp,    0);
                    o_pre = v_f32_mac_x2_b(dj0, qk0, qk0, o_pre, 0);
                    vp    = v_f32_mac_x2_b(dj1, kk1, kk1, vp,    0);
                    o_pre = v_f32_mac_x2_b(dj1, qk1, qk1, o_pre, 0);
                }

                const float128 v_cur = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
                const float g_cur    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
                const float beta_cur = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));
                const float64 dec_r  = gdnb64_exp_f32((float64)g_cur);
                float64 qk_rr = v_f32_mac_b(qr_lo, kr_lo, qr_hi * kr_hi);
                GDNB64_ROW_SUM1(qk_rr, m4, m2, m1);
                const float64 beta_v = (float64)beta_cur;
                const float128 delta = v_f32_mul_x2_b(v_f32_madd_x2_b(vp, -dec_r, v_cur, -dec_r, 0), beta_v, beta_v);
                const float128 o = v_f32_mac_x2_b(delta, qk_rr, qk_rr, v_f32_mul_x2_b(o_pre, dec_r, dec_r), 0);
                gdnb64_q[k] = o.v1; gdnb64_q[8 + k] = o.v2;

                if (snap_mode == 2) {
                    v_f32_st_tnsr((int5){0,  h,      k, log_nxt, slot}, log_pool_out, delta.v1);
                    v_f32_st_tnsr((int5){64, h,      k, log_nxt, slot}, log_pool_out, delta.v2);
                    v_f32_st_tnsr((int5){0,  32 + h, k, log_nxt, slot}, log_pool_out, kr_lo);
                    v_f32_st_tnsr((int5){64, 32 + h, k, log_nxt, slot}, log_pool_out, kr_hi);
                    s_f32_st_g((__global__ float*)gen_addr((int5){h, 64, k, log_nxt, slot}, log_pool_out), g_cur);
                }

#pragma nounroll
                for (int j = 0; j < k; ++j) {
                    const float128 dj = v_f32_mul_x2_b((float128){GDNB64_WY_D_LO(j), GDNB64_WY_D_HI(j)}, dec_r, dec_r);
                    GDNB64_WY_D_LO(j) = dj.v1; GDNB64_WY_D_HI(j) = dj.v2;
                }
                GDNB64_WY_D_LO(k) = delta.v1; GDNB64_WY_D_HI(k) = delta.v2;
                D_r = D_r * dec_r;
            }
        }

#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int r = r_base + k;
            const float128 o = {gdnb64_q[k], gdnb64_q[8 + k]};
            float64 sum_sq_o = v_f32_mac_b(o.v1, o.v1, o.v2 * o.v2);
            GDNB64_ROW_SUM1(sum_sq_o, m4, m2, m1);
            const float64 rrms_o = gdnb64_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float128 zf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in), SW_LINEAR);
            float128 g_act = gdnb64_sigmoid_x2(zf);
            const float128 g_silu = v_f32_mul_x2_b(g_act, zf.v1, zf.v2);
            g_act.v1 = v_f32_mov_b(g_silu.v1, 0, g_act.v1, use_silu_gate, 0);
            g_act.v2 = v_f32_mov_b(g_silu.v2, 0, g_act.v2, use_silu_gate, 0);
            const float128 y = v_f32_mul_x2_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(o, rrms_o, rrms_o), nw.v1, nw.v2), g_act.v1, g_act.v2);
            v_bf16_st_tnsr((int5){z_col, r, 0, 0, 0}, out_bf16, convert_float128_to_bfloat128(y, SW_LINEAR));
        }
    }
}
#endif
