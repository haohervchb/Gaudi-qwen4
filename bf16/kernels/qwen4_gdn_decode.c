// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Fused GDN Decode & Speculative Verify (R = 1..8) Kernel
//   (100% LUT-free, small_vlm = 0, holds entire 64 KiB [128x128 F32] head state inside 80 KiB Large-VLM!).
//
// Fuses in ONE single 24-TPC launch (ZERO intermediate HBM traffic for R = 2..8 verify!):
//   1. L2-norm of Q & K (repeat_interleave(2): h_kv = h >> 1) + Q *= 128^-0.5
//   2. Recurrent state update in 64 KiB Large-VLM:
//        decay   = exp(g[h, r])
//        v_pred  = decay * (k_norm @ S_old)
//        delta   = beta[h, r] * (v_cur - v_pred)
//        S_new   = decay * S_old + outer(k_norm, delta)
//        o_raw   = q_scaled @ S_new
//      Uses exact Gaudi2 dual-group broadcast shuffle (128..135 for k=0..7, 160..167 for k=8..15).
//   3. Speculative verify rollback support:
//        - save_snaps == 0: loads S_in ONCE, runs all R steps in VLM, stores final S_new ONCE to S_out
//                           (for R = 1, S_out may alias S_in for in-place update!).
//        - save_snaps == 1: keeps S_in read-only, stores S_after_r to S_out[:, :, h, r] after every step r,
//                           so accepting `a in 1..R` tokens commits S_out[:, :, :, a-1] with ZERO recompute!
//   4. Qwen4RMSNormGated(sigmoid):
//        o_norm = (o_raw * rsqrt(mean(o_raw^2) + norm_eps)) * norm_w[128]   (1-centered w_raw)
//        out    = bf16(o_norm * sigmoid(z))                                  -> out_bf16 [4096, R]
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 qkv_in     BF16 [8192, R]              post conv1d+SiLU: [0:2048]=Q(16x128), [2048:4096]=K(16x128), [4096:8192]=V(32x128)
//   1 z_in       BF16 [4096, R]              output gate z (32 heads x 128)
//   2 g_in       F32  [32, R]                per-head log-decay g <= 0
//   3 beta_in    F32  [32, R]                per-head update gate beta in (0, 1)
//   4 norm_w     F32  [128]                  1-centered Qwen4RMSNormGated weight (w_raw)
//   5 s_in       F32  [128, 128, 32]         input recurrent state S[v, k, h] (unread if reset_state)
//   6 s_out      F32  [128, 128, 32]         (save_snaps==0, may alias s_in) or [128, 128, 32, R] (save_snaps==1)
//   7 out_bf16   BF16 [4096, R]              final gated-normed output (32 heads x 128)
//
// Scalar SRFs (4):
//   S0 float l2_eps    (e.g. 1e-6f for Q/K L2 normalization)
//   S1 float norm_eps  (e.g. 1e-6f for Qwen4RMSNormGated)
//   S2 int   R         (number of tokens 1..8; <= 0 -> get_dim_size(qkv_in, 1))
//   S3 int   flags     (bit 0: reset_state; bit 1: save_snaps; bit 2: use_silu_gate [default 0 = sigmoid])
//
// Index space: dim 1 = head h in [0 .. 32) -> DirectPlan::add_tpc(isa, tensors, srfs, 32, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

// 64 KiB Large-VLM (128 x 2 float64 = 65536 B <= 80 KiB Large-VLM, small_vlm = 0!)
__local__ float64 gdn_s_lo[128];
__local__ float64 gdn_s_hi[128];

static inline float64 gdn_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
}

#define GDN_SIGMOID2_F32(x0, x1, o0, o1) do {                                                       \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((x0), -87.0f), 87.0f);                             \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((x1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(xc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(xc1_, -1.4426950408889634f, (float64)127.0f);                   \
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
    (o0) = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                            \
    (o1) = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                            \
} while (0)

#define GDN_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                        \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));              \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));              \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));              \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                 \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                 \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                    \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                    \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                    \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                    \
} while (0)

#define GDN_PASS_A4(KBASE, D0, D1, D2, D3) do {                                                      \
    const float64 kk0_ = v_f32_shuffle_b(k_grp, (uchar256)(D0), 0, k_grp);                           \
    const float64 kk1_ = v_f32_shuffle_b(k_grp, (uchar256)(D1), 0, k_grp);                           \
    const float64 kk2_ = v_f32_shuffle_b(k_grp, (uchar256)(D2), 0, k_grp);                           \
    const float64 kk3_ = v_f32_shuffle_b(k_grp, (uchar256)(D3), 0, k_grp);                           \
    vp_lo0 = v_f32_mac_b(kk0_, gdn_s_lo[(KBASE) + 0], vp_lo0);                                       \
    vp_hi0 = v_f32_mac_b(kk0_, gdn_s_hi[(KBASE) + 0], vp_hi0);                                       \
    vp_lo1 = v_f32_mac_b(kk1_, gdn_s_lo[(KBASE) + 1], vp_lo1);                                       \
    vp_hi1 = v_f32_mac_b(kk1_, gdn_s_hi[(KBASE) + 1], vp_hi1);                                       \
    vp_lo0 = v_f32_mac_b(kk2_, gdn_s_lo[(KBASE) + 2], vp_lo0);                                       \
    vp_hi0 = v_f32_mac_b(kk2_, gdn_s_hi[(KBASE) + 2], vp_hi0);                                       \
    vp_lo1 = v_f32_mac_b(kk3_, gdn_s_lo[(KBASE) + 3], vp_lo1);                                       \
    vp_hi1 = v_f32_mac_b(kk3_, gdn_s_hi[(KBASE) + 3], vp_hi1);                                       \
} while (0)

#define GDN_PASS_B2(KBASE, D0, D1) do {                                                              \
    const float64 kk0_ = v_f32_shuffle_b(k_grp, (uchar256)(D0), 0, k_grp);                           \
    const float64 kk1_ = v_f32_shuffle_b(k_grp, (uchar256)(D1), 0, k_grp);                           \
    const float64 qq0_ = v_f32_shuffle_b(q_grp, (uchar256)(D0), 0, q_grp);                           \
    const float64 qq1_ = v_f32_shuffle_b(q_grp, (uchar256)(D1), 0, q_grp);                           \
    const float64 d0l_ = gdn_s_lo[(KBASE) + 0] * decay;                                              \
    const float64 d0h_ = gdn_s_hi[(KBASE) + 0] * decay;                                              \
    const float64 d1l_ = gdn_s_lo[(KBASE) + 1] * decay;                                              \
    const float64 d1h_ = gdn_s_hi[(KBASE) + 1] * decay;                                              \
    const float64 s0l_ = v_f32_mac_b(kk0_, delta_lo, d0l_);                                          \
    const float64 s0h_ = v_f32_mac_b(kk0_, delta_hi, d0h_);                                          \
    const float64 s1l_ = v_f32_mac_b(kk1_, delta_lo, d1l_);                                          \
    const float64 s1h_ = v_f32_mac_b(kk1_, delta_hi, d1h_);                                          \
    gdn_s_lo[(KBASE) + 0] = s0l_;                                                                    \
    gdn_s_hi[(KBASE) + 0] = s0h_;                                                                    \
    gdn_s_lo[(KBASE) + 1] = s1l_;                                                                    \
    gdn_s_hi[(KBASE) + 1] = s1h_;                                                                    \
    o_lo0 = v_f32_mac_b(qq0_, s0l_, o_lo0);                                                          \
    o_hi0 = v_f32_mac_b(qq0_, s0h_, o_hi0);                                                          \
    o_lo1 = v_f32_mac_b(qq1_, s1l_, o_lo1);                                                          \
    o_hi1 = v_f32_mac_b(qq1_, s1h_, o_hi1);                                                          \
} while (0)

void main(tensor qkv_in, tensor z_in, tensor g_in, tensor beta_in,
          tensor norm_w, tensor s_in, tensor s_out, tensor out_bf16,
          float l2_eps, float norm_eps, int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int reset_state   = flags & 1;
    const int save_snaps    = (flags >> 1) & 1;
    const int use_silu_gate = (flags >> 2) & 1;
    const int R = (R_srf > 0) ? R_srf : get_dim_size(qkv_in, 1);

    const float q_scale = 0.08838834764831845f;  // 128^-0.5
    const float inv_128 = 1.0f / 128.0f;
    const float64 z0 = 0.0f;

    const uint64 l8 = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    // Cache 1-centered Qwen4RMSNormGated weight ONCE in VRF
    const float64 nw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w);
    const float64 nw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w);

    for (int h = start[1]; h < end[1]; ++h) {
        const int h_kv = h >> 1;
        const int q_col = h_kv << 7;
        const int k_col = 2048 + q_col;
        const int v_col = 4096 + (h << 7);
        const int z_col = h << 7;

        // 1. Load entire 64 KiB [128 x 128 F32] head state ONCE into Large-VLM (or zero if reset)
        if (reset_state) {
#pragma nounroll
            for (int k = 0; k < 128; k += 2) {
                gdn_s_lo[k + 0] = z0; gdn_s_hi[k + 0] = z0;
                gdn_s_lo[k + 1] = z0; gdn_s_hi[k + 1] = z0;
            }
        } else {
#pragma nounroll
            for (int k = 0; k < 128; k += 2) {
                const float64 a0 = v_f32_ld_tnsr_b((int5){0,  k + 0, h, 0, 0}, s_in);
                const float64 a1 = v_f32_ld_tnsr_b((int5){64, k + 0, h, 0, 0}, s_in);
                const float64 b0 = v_f32_ld_tnsr_b((int5){0,  k + 1, h, 0, 0}, s_in);
                const float64 b1 = v_f32_ld_tnsr_b((int5){64, k + 1, h, 0, 0}, s_in);
                gdn_s_lo[k + 0] = a0; gdn_s_hi[k + 0] = a1;
                gdn_s_lo[k + 1] = b0; gdn_s_hi[k + 1] = b1;
            }
        }

        // 2. Run ALL R sequential recurrence steps purely inside 64 KiB Large-VLM!
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){q_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 kf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){k_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float128 vf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv_in), SW_LINEAR);
            const float g_s    = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, g_in));
            const float beta_s = s_f32_ld_g((__global__ float*)gen_addr((int5){h, r, 0, 0, 0}, beta_in));

            // L2-normalize Q & K (2-way interleaved ROW_SUM2 + RSQRT2_FMA) + scale Q by 128^-0.5
            float64 sq_q = v_f32_mac_b(qf.v1, qf.v1, qf.v2 * qf.v2);
            float64 sq_k = v_f32_mac_b(kf.v1, kf.v1, kf.v2 * kf.v2);
            GDN_ROW_SUM2(sq_q, sq_k, m4, m2, m1);
            float64 rq, rk;
            DM_RSQRT2_FMA(sq_q + l2_eps, sq_k + l2_eps, rq, rk);
            const float64 rq_sc = rq * q_scale;
            const float64 q_lo = qf.v1 * rq_sc, q_hi = qf.v2 * rq_sc;
            const float64 k_lo = kf.v1 * rk,    k_hi = kf.v2 * rk;

            const float64 decay = dm_exp_f32((float64)g_s);
            const float64 beta_v = (float64)beta_s;

            // Pass A: v_pred_raw = k_norm @ S_old (compile-time constant shuffles + 2-pair accumulators -> ZERO stalls!)
            float64 vp_lo0 = z0, vp_hi0 = z0, vp_lo1 = z0, vp_hi1 = z0;
#pragma nounroll
            for (int dg = 0; dg < 8; ++dg) {
                const float64 k_grp = gdn_rep_dg((dg < 4) ? k_lo : k_hi, dg & 3);
                const int kb = dg << 4;
                GDN_PASS_A4(kb +  0, 128, 129, 130, 131);
                GDN_PASS_A4(kb +  4, 132, 133, 134, 135);
                GDN_PASS_A4(kb +  8, 160, 161, 162, 163);
                GDN_PASS_A4(kb + 12, 164, 165, 166, 167);
            }
            const float64 vp_lo = vp_lo0 + vp_lo1;
            const float64 vp_hi = vp_hi0 + vp_hi1;

            // delta = beta * (v_cur - decay * v_pred_raw)
            const float64 delta_lo = beta_v * v_f32_mac_b(-decay, vp_lo, vf.v1);
            const float64 delta_hi = beta_v * v_f32_mac_b(-decay, vp_hi, vf.v2);

            // Pass B: S_new = decay * S_old + outer(k_norm, delta) AND o_raw = q_scaled @ S_new (2-way pipelined!)
            float64 o_lo0 = z0, o_hi0 = z0, o_lo1 = z0, o_hi1 = z0;
#pragma nounroll
            for (int dg = 0; dg < 8; ++dg) {
                const float64 k_grp = gdn_rep_dg((dg < 4) ? k_lo : k_hi, dg & 3);
                const float64 q_grp = gdn_rep_dg((dg < 4) ? q_lo : q_hi, dg & 3);
                const int kb = dg << 4;
                GDN_PASS_B2(kb +  0, 128, 129);
                GDN_PASS_B2(kb +  2, 130, 131);
                GDN_PASS_B2(kb +  4, 132, 133);
                GDN_PASS_B2(kb +  6, 134, 135);
                GDN_PASS_B2(kb +  8, 160, 161);
                GDN_PASS_B2(kb + 10, 162, 163);
                GDN_PASS_B2(kb + 12, 164, 165);
                GDN_PASS_B2(kb + 14, 166, 167);
            }
            const float64 o_lo = o_lo0 + o_lo1;
            const float64 o_hi = o_hi0 + o_hi1;

            // Optional per-step state snapshot for zero-recompute speculative verify rollback!
            if (save_snaps) {
#pragma nounroll
                for (int k = 0; k < 128; k += 2) {
                    v_f32_st_tnsr((int5){0,  k + 0, h, r, 0}, s_out, gdn_s_lo[k + 0]);
                    v_f32_st_tnsr((int5){64, k + 0, h, r, 0}, s_out, gdn_s_hi[k + 0]);
                    v_f32_st_tnsr((int5){0,  k + 1, h, r, 0}, s_out, gdn_s_lo[k + 1]);
                    v_f32_st_tnsr((int5){64, k + 1, h, r, 0}, s_out, gdn_s_hi[k + 1]);
                }
            }

            // Fused Qwen4RMSNormGated(sigmoid): RMSNorm(o_raw; w_raw) * sigmoid(z) -> out_bf16
            const float64 sum_sq_o = dm_row_sum(v_f32_mac_b(o_lo, o_lo, o_hi * o_hi));
            const float64 rrms_o = dm_rsqrt(sum_sq_o * inv_128 + norm_eps);
            const float128 zf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){z_col, r, 0, 0, 0}, z_in), SW_LINEAR);
            float64 g_lo, g_hi;
            GDN_SIGMOID2_F32(zf.v1, zf.v2, g_lo, g_hi);
            if (use_silu_gate) {
                g_lo = g_lo * zf.v1;
                g_hi = g_hi * zf.v2;
            }
            const float64 y_lo = ((o_lo * rrms_o) * nw_lo) * g_lo;
            const float64 y_hi = ((o_hi * rrms_o) * nw_hi) * g_hi;
            v_bf16_st_tnsr((int5){z_col, r, 0, 0, 0}, out_bf16, dm_f32_pair_to_bf16_linear(y_lo, y_hi));
        }

        // 3. Store final recurrent state back to HBM ONCE (when !save_snaps)
        if (!save_snaps) {
#pragma nounroll
            for (int k = 0; k < 128; k += 2) {
                v_f32_st_tnsr((int5){0,  k + 0, h, 0, 0}, s_out, gdn_s_lo[k + 0]);
                v_f32_st_tnsr((int5){64, k + 0, h, 0, 0}, s_out, gdn_s_hi[k + 0]);
                v_f32_st_tnsr((int5){0,  k + 1, h, 0, 0}, s_out, gdn_s_lo[k + 1]);
                v_f32_st_tnsr((int5){64, k + 1, h, 0, 0}, s_out, gdn_s_hi[k + 1]);
            }
        }
    }
}
