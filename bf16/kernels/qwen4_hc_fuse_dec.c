// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Zero-Repack Fast Decode Hyper-Connection Ops (80 calls/step)
//   (100% LUT-free, small_vlm = 0, 80 KiB Large-VLM, 100% compatible with .ep4w [K,N] weights!).
//
// Sub-modes (`flags & 3`):
//   - Sub 0 (hc_res_inject_norm):
//       Fuses `hc_res_inject` + `hc_norm_grp2048` into ONE single TPC dispatch (eliminates 79 d_X_ HBM roundtrips
//       and 79 SOB barriers per decode step!).
//       Given X_in [8192, R] BF16, y [2048, R] BF16, alpha [4, R] F32, w_eff [8192] F32:
//         X_new[c*2048+d, r] = bf16(X_in + alpha[c, r] * y[d, r])   -> out0 [8192, R] BF16 (may alias in0!)
//         X_hat[c*2048+d, r] = bf16(RMSNorm_2048(X_new) * w_eff)    -> out1 [8192, R] BF16 (SRAM s_X_hat_)
//       Option bits:
//         bit 2: skip_inject  (1 = skip residual add, pure hc_norm for Layer 0 attn_hc!)
//         bit 3: skip_x_store (1 = do not store X_new to out0)
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3), 24 TPCs.
//
//   - Sub 1 (hc_collapse_precomp):
//       24-TPC parallel collapse of X_hat [8192, R] & hc_up [8192, R] -> x_in [2048, R] BF16.
//       Splits 2048 into 16 x 128-elem tiles per token (16 TPCs at R=1, 24 TPCs at R>=2 vs old 1/8 TPCs!).
//       Option bits (`(flags >> 2) & 3` = alpha_src):
//         0: alpha already computed & written to s_alpha_ (by Sub 2A)
//         1: in2 = raw_inj [4, R] F32 (from MME hc_inj_f32) -> activates alpha = 2*sigmoid(0.25*raw) -> out1 [4, R] F32
//         2: in2 = raw_inj_T [64, 4] F32 (from 4-TPC Sub 2B) -> activates alpha = 2*sigmoid(0.25*raw) -> out1 [4, R] F32
//       Grid: dim 1 = tid in [0 .. 16 * R)  (r = tid >> 4, d = (tid & 15) << 7), 24 TPCs.
//
//   - Sub 2 (hc_alpha_dot):
//       Fast X_hat [8192, R] @ W_inj [8192, 4]^T designed to overlap 100% with MME hc_up (or hc_down)!
//       Option bit 2 (`mode_4tpc`):
//         0 (Sub 2A, grid = R): each TPC owns 1 row r, streams W_inj[8192,4] -> writes alpha [4, R] F32 to out0!
//         1 (Sub 2B, grid = 4): each of 4 TPCs owns 1 stream c in {0..3}, reads ONLY 16 KiB W_inj[:,c] ONCE
//           for all R rows (1..8) -> writes raw_inj_T [64, 4] F32 to out0 (4 disjoint cache lines, 0 race!)
//           to be activated in Sub 1 (alpha_src = 2)!
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 in0    Sub0: X_in [8192,R] BF16  | Sub1: X_hat [8192,R] BF16  | Sub2: X_hat [8192,R] BF16
//   1 in1    Sub0: y [2048,R] BF16     | Sub1: hc_up [8192,R] BF16  | Sub2: W_inj [8192,4] BF16
//   2 in2    Sub0: alpha [4,R] F32     | Sub1: raw_inj [4,R] or [64,4] F32 (if alpha_src!=0) | Sub2: dummy
//   3 in3    Sub0: w_eff [8192] F32    | Sub1/2: dummy
//   4 out0   Sub0: X_new [8192,R] BF16 | Sub1: x_in [2048,R] BF16   | Sub2: alpha [4,R] or raw_inj_T [64,4] F32
//   5 out1   Sub0: X_hat [8192,R] BF16 | Sub1: alpha [4,R] F32 (if alpha_src!=0) | Sub2: dummy
//
// Scalar SRFs (2):
//   S0 float eps     (e.g. 1e-6f)
//   S1 int   flags   (bits 0..1: sub [0..2]; Sub0: bit2=skip_inject, bit3=skip_x_store;
//                     Sub1: bits2..3=alpha_src [0..2]; Sub2: bit2=mode_4tpc, bits8..15=R_srf [0->get_dim_size])
#pragma clang fp contract(off)

#include "direct_math.h"

// 32 KiB (deinterleaved w_eff[4][32]) + 4 KiB (16 bfloat128 X_new buffer) = 36 KiB <= 80 KiB Large-VLM!
__local__ float64   hcf_w_vlm[128];
__local__ bfloat128 hcf_bf_buf[16];

// 4-way interleaved 64-lane horizontal FP32 sum (zero VPU stalls!)
#define HCF_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, 0);                                   \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, 0);                                                      \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, 0);                                                      \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, 0);                                                      \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, 0);                                                      \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, 0);                                                      \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, 0);                                                      \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, 0);                                                      \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, 0);                                                      \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, 0);                                                      \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, 0);                                                      \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, 0);                                                      \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, 0);                                                      \
} while (0)

// Full FP32-precision (deg-4 + 3-NR) packed x2 sigmoid for alpha [4, R] F32
static inline float128 hcf_sigmoid_x2_exact(float64 a, float64 b) {
    const float64 k_nle = -1.4426950408889634f;
    const float64 k_c4  = 0.0096181291f;
    const float128 xc = {
        v_f32_min_b(v_f32_max_b(a, -87.0f), 87.0f),
        v_f32_min_b(v_f32_max_b(b, -87.0f), 87.0f)
    };
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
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

// Branchless 4-stream BF16->FP32 x2 magic-round sigmoid (identical accuracy to qwen4_hc_collapse.o!)
#define HCF_SIGMOID_X2_QUAD_BF16(B0, B1, B2, B3, KNLE, KC3, KONE, O0, O1, O2, O3) do {             \
    const bfloat128 c0_ = v_bf16_min_b(v_bf16_max_b((B0), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c1_ = v_bf16_min_b(v_bf16_max_b((B1), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c2_ = v_bf16_min_b(v_bf16_max_b((B2), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const bfloat128 c3_ = v_bf16_min_b(v_bf16_max_b((B3), (bf16)(-87.0f)), (bf16)(87.0f));          \
    const float128 x0_ = v_convert_bf16_to_f32_all_b(c0_);                                          \
    const float128 x1_ = v_convert_bf16_to_f32_all_b(c1_);                                          \
    const float128 x2_ = v_convert_bf16_to_f32_all_b(c2_);                                          \
    const float128 x3_ = v_convert_bf16_to_f32_all_b(c3_);                                          \
    const float128 m0_ = v_f32_madd_x2_vvsv_b(x0_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m1_ = v_f32_madd_x2_vvsv_b(x1_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m2_ = v_f32_madd_x2_vvsv_b(x2_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 m3_ = v_f32_madd_x2_vvsv_b(x3_, (KNLE), 12583039.0f, (KNLE), 0);                 \
    const float128 k0_ = v_f32_madd_x2_vvsv_b(m0_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k1_ = v_f32_madd_x2_vvsv_b(m1_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k2_ = v_f32_madd_x2_vvsv_b(m2_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 k3_ = v_f32_madd_x2_vvsv_b(m3_, (KONE), 12583039.0f, (KONE), SW_NEG);            \
    const float128 f0_ = v_f32_madd_x2_b(x0_, (KNLE), k0_, (KNLE), 0);                              \
    const float128 f1_ = v_f32_madd_x2_b(x1_, (KNLE), k1_, (KNLE), 0);                              \
    const float128 f2_ = v_f32_madd_x2_b(x2_, (KNLE), k2_, (KNLE), 0);                              \
    const float128 f3_ = v_f32_madd_x2_b(x3_, (KNLE), k3_, (KNLE), 0);                              \
    float128 p0_ = v_f32_madd_x2_vvsv_b(f0_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p1_ = v_f32_madd_x2_vvsv_b(f1_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p2_ = v_f32_madd_x2_vvsv_b(f2_, (KC3), 0.2402265070f, (KC3), 0);                       \
    float128 p3_ = v_f32_madd_x2_vvsv_b(f3_, (KC3), 0.2402265070f, (KC3), 0);                       \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 0.6931471806f, f0_.v2, 0);                              \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 0.6931471806f, f1_.v2, 0);                              \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 0.6931471806f, f2_.v2, 0);                              \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 0.6931471806f, f3_.v2, 0);                              \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, f0_.v1, 1.0f, f0_.v2, 0);                                       \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, f1_.v1, 1.0f, f1_.v2, 0);                                       \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, f2_.v1, 1.0f, f2_.v2, 0);                                       \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, f3_.v1, 1.0f, f3_.v2, 0);                                       \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(m0_.v1) << 23), 1.0f, as_float64(as_int64(m0_.v2) << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(m1_.v1) << 23), 1.0f, as_float64(as_int64(m1_.v2) << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(m2_.v1) << 23), 1.0f, as_float64(as_int64(m2_.v2) << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(m3_.v1) << 23), 1.0f, as_float64(as_int64(m3_.v2) << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                         \
    float128 r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                         \
    float128 r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                         \
    float128 r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                         \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                      \
    e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                      \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                      \
    e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                      \
    r0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                  \
    r1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                  \
    r2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                  \
    r3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                  \
    (O0) = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2);                                                     \
    (O1) = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);                                                     \
    (O2) = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2);                                                     \
    (O3) = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);                                                     \
} while (0)

static inline void hcf_load_w_stream(int c, tensor w_f32, uchar256 shuf_eo, int64 pick_hi) {
    const int w_col = c << 11;
    const int dst = c << 5;
#pragma nounroll
    for (int t = 0; t < 16; ++t) {
        const int off = t << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col + off,      0, 0, 0, 0}, w_f32);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col + off + 64, 0, 0, 0, 0}, w_f32);
        const float64_pair_t wp = dm_deinterleave_f32_128(w0, w1, shuf_eo, pick_hi);
        hcf_w_vlm[dst + (t << 1) + 0] = wp.v1;
        hcf_w_vlm[dst + (t << 1) + 1] = wp.v2;
    }
}

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int sub = flags & 3;
    const uint64 lid = read_lane_id_4b_b();
    const int64 lanes = as_int64(lid);

    // =========================================================================
    // Sub 0: Fused hc_res_inject_norm (X_new = X_in + alpha*y -> X_hat = RMSNorm(X_new)*w_eff)
    // =========================================================================
    if (sub == 0) {
        const int skip_inject  = (flags >> 2) & 1;
        const int skip_x_store = (flags >> 3) & 1;
        const float inv_2048 = 1.0f / 2048.0f;
        const float128 z128 = {0.0f, 0.0f};

        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);
        int loaded_mask = 0;

#pragma nounroll
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;
            const float a_s = skip_inject
                ? 0.0f
                : s_f32_ld_g((__global__ float*)gen_addr((int5){c, r, 0, 0, 0}, in2));

            if (!(loaded_mask & (1 << c))) {
                hcf_load_w_stream(c, in3, shuf_eo, pick_hi);
                loaded_mask |= (1 << c);
            }
            const int wb = c << 5;

            // Pass 1: 2-tile unrolled inject (optional) + store X_new (optional) + cache BF16 in VLM + sum_sq!
            float128 sq0 = z128, sq1 = z128;
            float64 mx = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int d0 = t << 7;
                const int d1 = (t + 1) << 7;
                bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){col_base + d0, r, 0, 0, 0}, in0);
                bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){col_base + d1, r, 0, 0, 0}, in0);
                float128 xf0 = v_convert_bf16_to_f32_all_b(xb0);
                float128 xf1 = v_convert_bf16_to_f32_all_b(xb1);
                if (!skip_inject) {
                    const float128 yf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, r, 0, 0, 0}, in1));
                    const float128 yf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d1, r, 0, 0, 0}, in1));
                    const float128 ay0 = v_f32_mul_x2_svv_b(a_s, yf0.v1, yf0.v2);
                    const float128 ay1 = v_f32_mul_x2_svv_b(a_s, yf1.v1, yf1.v2);
                    xf0 = v_f32_add_x2_b(xf0, ay0.v1, ay0.v2);
                    xf1 = v_f32_add_x2_b(xf1, ay1.v1, ay1.v2);
                    xb0 = v_convert_f32_to_bf16_all_b(xf0);
                    xb1 = v_convert_f32_to_bf16_all_b(xf1);
                    if (!skip_x_store) {
                        v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out0, xb0);
                        v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out0, xb1);
                    }
                    // Exact BF16 roundtrip match with separate hc_res_inject -> hc_norm_grp2048!
                    xf0 = v_convert_bf16_to_f32_all_b(xb0);
                    xf1 = v_convert_bf16_to_f32_all_b(xb1);
                }
                hcf_bf_buf[t + 0] = xb0;
                hcf_bf_buf[t + 1] = xb1;
                mx = v_f32_max_b(mx, v_f32_max_b(v_f32_max_b(v_f32_abs_b(xf0.v1), v_f32_abs_b(xf0.v2)),
                                                 v_f32_max_b(v_f32_abs_b(xf1.v1), v_f32_abs_b(xf1.v2))));
                sq0 = v_f32_mac_x2_b(xf0, xf0.v1, xf0.v2, sq0, 0);
                sq1 = v_f32_mac_x2_b(xf1, xf1.v1, xf1.v2, sq1, 0);
            }
            const float64 sq_tot = (sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2);
            const float64 rrms = dm_rsqrt(dm_row_sum(sq_tot) * inv_2048 + eps);
            (void)mx;

            // Pass 2: 2-tile unrolled pure-VLM RMSNorm * w_eff -> SRAM X_hat (0 HBM reads!)
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int d0 = t << 7;
                const int d1 = (t + 1) << 7;
                const float128 xf0 = v_convert_bf16_to_f32_all_b(hcf_bf_buf[t + 0]);
                const float128 xf1 = v_convert_bf16_to_f32_all_b(hcf_bf_buf[t + 1]);
                const float128 w0  = {hcf_w_vlm[wb + (t << 1) + 0], hcf_w_vlm[wb + (t << 1) + 1]};
                const float128 w1  = {hcf_w_vlm[wb + (t << 1) + 2], hcf_w_vlm[wb + (t << 1) + 3]};
                const float128 n0  = v_f32_mul_x2_b(v_f32_mul_x2_b(xf0, rrms, rrms), w0.v1, w0.v2);
                const float128 n1  = v_f32_mul_x2_b(v_f32_mul_x2_b(xf1, rrms, rrms), w1.v1, w1.v2);
                v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n0));
                v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n1));
            }
        }
        return;
    }

    // =========================================================================
    // Sub 1: 24-TPC Parallel hc_collapse_precomp (grid = 16 * R, 128 elems/unit!)
    // =========================================================================
    if (sub == 1) {
        const int alpha_src = (flags >> 2) & 3;  // 0=already ready, 1=raw_inj[4,R], 2=raw_inj_T[64,4]
        const float64 k_nle = -1.4426950408889634f;
        const float64 k_c3  = 0.0555041087f;
        const float64 k_one = 1.0f;

#pragma nounroll
        for (int tid = start[1]; tid < end[1]; ++tid) {
            const int r = tid >> 4;
            const int tile = tid & 15;
            const int d = tile << 7;

            if (alpha_src != 0 && tile == 0) {
                float64 raw_v;
                if (alpha_src == 1) {
                    raw_v = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in2, 3, 0, 0, (float64)0.0f);
                } else {
                    const float r0 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in2));
                    const float r1 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 1, 0, 0, 0}, in2));
                    const float r2 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 2, 0, 0, 0}, in2));
                    const float r3 = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 3, 0, 0, 0}, in2));
                    raw_v = (float64)r0;
                    raw_v = v_f32_sel_eq_i32_b(lanes, 1, (float64)r1, raw_v);
                    raw_v = v_f32_sel_eq_i32_b(lanes, 2, (float64)r2, raw_v);
                    raw_v = v_f32_sel_eq_i32_b(lanes, 3, (float64)r3, raw_v);
                }
                const float64 q = raw_v * 0.25f;
                const float128 sig = hcf_sigmoid_x2_exact(q, q);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
            }

            const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in1);
            const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in1);
            const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in1);
            const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in1);
            float128 s0, s1, s2, s3;
            HCF_SIGMOID_X2_QUAD_BF16(u0, u1, u2, u3, k_nle, k_c3, k_one, s0, s1, s2, s3);

            const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in0));
            const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in0));
            const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in0));
            const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in0));
            float128 a0 = v_f32_mul_x2_b(s0, x0.v1, x0.v2);
            float128 a1 = v_f32_mul_x2_b(s1, x1.v1, x1.v2);
            a0 = v_f32_mac_x2_b(s2, x2.v1, x2.v2, a0, 0);
            a1 = v_f32_mac_x2_b(s3, x3.v1, x3.v2, a1, 0);
            const float128 sum = v_f32_add_x2_b(a0, a1.v1, a1.v2);
            const float128 res = v_f32_mul_x2_svv_b(0.25f, sum.v1, sum.v2);
            v_bf16_st_tnsr((int5){d, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(res));
        }
        return;
    }

    // =========================================================================
    // Sub 2: Fast Overlapped hc_alpha_dot (runs concurrently with MME hc_up/hc_down!)
    // =========================================================================
    if (sub == 2) {
        const int mode_4tpc = (flags >> 2) & 1;
        const int R_srf = (flags >> 8) & 255;
        const int R = (R_srf > 0) ? R_srf : get_dim_size(in0, 1);
        const uint64 l8 = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);
        const bfloat128 zbf = (bfloat128)0;

        if (!mode_4tpc) {
            // Sub 2A (grid = R): each TPC owns row r -> computes alpha[0..3, r] directly into out0 [4, R] F32!
#pragma nounroll
            for (int r = start[1]; r < end[1]; ++r) {
                float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
#pragma nounroll
                for (int d = 0; d < 8192; d += 256) {
                    const bfloat128 xa = v_bf16_ld_tnsr_b((int5){d +   0, r, 0, 0, 0}, in0);
                    const bfloat128 xb = v_bf16_ld_tnsr_b((int5){d + 128, r, 0, 0, 0}, in0);
                    const bfloat128 w0a = v_bf16_ld_tnsr_b((int5){d +   0, 0, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w1a = v_bf16_ld_tnsr_b((int5){d +   0, 1, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w2a = v_bf16_ld_tnsr_b((int5){d +   0, 2, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w3a = v_bf16_ld_tnsr_b((int5){d +   0, 3, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w0b = v_bf16_ld_tnsr_b((int5){d + 128, 0, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w1b = v_bf16_ld_tnsr_b((int5){d + 128, 1, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w2b = v_bf16_ld_tnsr_b((int5){d + 128, 2, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    const bfloat128 w3b = v_bf16_ld_tnsr_b((int5){d + 128, 3, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                    d0 = v_bf16_mac_acc32_b(xa, w0a, d0, 0);
                    d1 = v_bf16_mac_acc32_b(xa, w1a, d1, 0);
                    d2 = v_bf16_mac_acc32_b(xa, w2a, d2, 0);
                    d3 = v_bf16_mac_acc32_b(xa, w3a, d3, 0);
                    d0 = v_bf16_mac_acc32_b(xb, w0b, d0, 0);
                    d1 = v_bf16_mac_acc32_b(xb, w1b, d1, 0);
                    d2 = v_bf16_mac_acc32_b(xb, w2b, d2, 0);
                    d3 = v_bf16_mac_acc32_b(xb, w3b, d3, 0);
                }
                float64 s0 = d0.v1 + d0.v2, s1 = d1.v1 + d1.v2, s2 = d2.v1 + d2.v2, s3 = d3.v1 + d3.v2;
                HCF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                float64 pa = s0;
                pa = v_f32_sel_eq_i32_b(lanes, 1, s1, pa);
                pa = v_f32_sel_eq_i32_b(lanes, 2, s2, pa);
                pa = v_f32_sel_eq_i32_b(lanes, 3, s3, pa);
                const float64 q = pa * 0.25f;
                const float128 sig = hcf_sigmoid_x2_exact(q, q);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, sig.v1 * 2.0f, 3, 0);
            }
        } else {
            // Sub 2B (grid = 4): 4 TPCs (c in 0..3) each read ONLY 16 KiB W_inj[:,c] ONCE for ALL R rows (1..8)!
            // Writes raw_inj_T [64, 4] F32 (4 disjoint 256B cache lines, 0 race!) -> activated in Sub 1 (alpha_src=2)!
#pragma nounroll
            for (int c = start[1]; c < end[1]; ++c) {
                float64 out_v = 0.0f;
                if (R == 1) {
                    float128 d0 = {0}, d1 = {0}, d2 = {0}, d3 = {0};
#pragma nounroll
                    for (int d = 0; d < 8192; d += 512) {
                        const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){d +   0, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                        const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){d + 128, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                        const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){d + 256, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                        const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){d + 384, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){d +   0, 0, 0, 0, 0}, in0);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){d + 128, 0, 0, 0, 0}, in0);
                        const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){d + 256, 0, 0, 0, 0}, in0);
                        const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){d + 384, 0, 0, 0, 0}, in0);
                        d0 = v_bf16_mac_acc32_b(x0, w0, d0, 0);
                        d1 = v_bf16_mac_acc32_b(x1, w1, d1, 0);
                        d2 = v_bf16_mac_acc32_b(x2, w2, d2, 0);
                        d3 = v_bf16_mac_acc32_b(x3, w3, d3, 0);
                    }
                    const float64 s = ((d0.v1 + d0.v2) + (d1.v1 + d1.v2)) + ((d2.v1 + d2.v2) + (d3.v1 + d3.v2));
                    out_v = dm_row_sum(s);
                } else if (R == 8) {
                    float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                    float128 a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
#pragma nounroll
                    for (int d = 0; d < 8192; d += 128) {
                        const bfloat128 w = v_bf16_ld_tnsr_b((int5){d, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                        a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 0, 0, 0, 0}, in0), w, a0, 0);
                        a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 1, 0, 0, 0}, in0), w, a1, 0);
                        a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 2, 0, 0, 0}, in0), w, a2, 0);
                        a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 3, 0, 0, 0}, in0), w, a3, 0);
                        a4 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 4, 0, 0, 0}, in0), w, a4, 0);
                        a5 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 5, 0, 0, 0}, in0), w, a5, 0);
                        a6 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 6, 0, 0, 0}, in0), w, a6, 0);
                        a7 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, 7, 0, 0, 0}, in0), w, a7, 0);
                    }
                    float64 s0 = a0.v1 + a0.v2, s1 = a1.v1 + a1.v2, s2 = a2.v1 + a2.v2, s3 = a3.v1 + a3.v2;
                    float64 s4 = a4.v1 + a4.v2, s5 = a5.v1 + a5.v2, s6 = a6.v1 + a6.v2, s7 = a7.v1 + a7.v2;
                    HCF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                    HCF_ROW_SUM4(s4, s5, s6, s7, m4, m2, m1);
                    out_v = s0;
                    out_v = v_f32_sel_eq_i32_b(lanes, 1, s1, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 2, s2, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 3, s3, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 4, s4, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 5, s5, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 6, s6, out_v);
                    out_v = v_f32_sel_eq_i32_b(lanes, 7, s7, out_v);
                } else {
                    // Generic R in 2..64
#pragma nounroll
                    for (int r = 0; r < R; ++r) {
                        float128 acc = {0};
#pragma nounroll
                        for (int d = 0; d < 8192; d += 128) {
                            const bfloat128 w = v_bf16_ld_tnsr_b((int5){d, c, 0, 0, 0}, in1, SW_L0CS, zbf, 1, 0);
                            acc = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, in0), w, acc, 0);
                        }
                        const float64 s = dm_row_sum(acc.v1 + acc.v2);
                        out_v = v_f32_sel_eq_i32_b(lanes, r, s, out_v);
                    }
                }
                v_f32_st_tnsr((int5){0, c, 0, 0, 0}, out0, out_v);
            }
        }
        return;
    }
}
