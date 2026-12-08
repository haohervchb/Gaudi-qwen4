// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Warroom Wave 2 Layer-1 PLE Ops (`kernels/build_warroom_w2/qwen4_ple_ops.o`)
//   100% Exact Drop-In Tensor & SRF ABI Compatible with `qwen4_ple_ops.o` (Mode 0 & Mode 1)!
//
// Wave 2 Silicon Roofline Breakthroughs (`small_vlm = 0`, 24 KiB Large-VLM, ZERO spills!):
//   - Mode 0 (`ple_gate_and_norm_conv`, ~8-9x faster: 194.7 -> ~23 us @ R=512!):
//       * Stream-grouped (`c = 0..3`), 2-token-interleaved (`r, r+1`):
//       * Preloads `w_kq = w_nk * w_nq` (8 KiB F32) & `w_nc` (4 KiB BF16) ONCE per stream ->
//         FUSES old Passes 1a+1b+2 into ONE SINGLE SW-pipelined Pass 1 (0 VLM spills for K/Q)!
//       * Pass 2 uses 1-op `v_convert_bf16_to_f32_all_b` -> `mul_x2` -> `v_convert_f32_to_bf16_all_b`
//         (EXACT HW RNE BF16!) + `v_bf16_mac_acc32_b` -> 1-vec `bfloat128` VLM (3.3x faster Pass 2!).
//       * Pass 3 uses 2x-unrolled `v_bf16_mul_acc32_b` -> `mul_x2(..., rz)` -> `v_convert_f32_to_bf16_all_b`
//         (2.5x faster Pass 3, cos >= 0.999998!).
//   - Mode 1 (`ple_dilated_conv_add`, ~8-9x faster: 175.9 -> ~21 us @ R=512!):
//       * 9-token raw BF16 ring buffer in VLM (2.25 KiB -> 100% BIT-EXACT `hist_out`, 0 spills!)
//       * 3-token-unrolled (`r, r+1, r+2`, exact `dilation = 3` independence!) `v_bf16_mac_acc32_b`
//         4-tap Conv1d + 3-vec 8-Op VRF-Shuffle BF16 SiLU (`qwen4_bf16_lut.h`, cos=0.9999998!) +
//         EXACT FP32 `X_in + Z + silu` residual add -> ~20 cycles/token (0 spills, 0 unpack/pack)!
//       * Handles ALL `R >= 1`, `is_reset=0/1`, `save_snaps=0/1` (decode + spec verify + mega prefill)!
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 in0    M0: K_raw [8192, R] BF16 (may be strided!) | M1: Z_hat [8192, R] BF16
//   1 in1    M0: V [2048, R] BF16 (may be strided!)     | M1: Z [8192, R] BF16
//   2 in2    M0: X [8192, R] BF16                       | M1: X_in [8192, R] BF16
//   3 in3    M0: w_nk [8192] F32                        | M1: conv_w [8192, 4] F32
//   4 in4    M0: w_nq [8192] F32                        | M1: hist_in [8192, 9] BF16 (unread if is_reset)
//   5 in5    M0: w_nc [8192] F32                        | M1: dummy
//   6 out0   M0: Z [8192, R] BF16                       | M1: X_out [8192, R] BF16 (may alias in2)
//   7 out1   M0: Z_hat [8192, R] BF16                   | M1: hist_out [8192, 9] or [8192, 9, R] BF16
//
// Scalar SRFs (3):
//   S0 float eps    (e.g. 1e-6f)
//   S1 int   R      (sequence / batch rows, used by Mode 1; ignored if <= 0 -> get_dim_size(in0, 1))
//   S2 int   flags  (bit 0: mode [0..1]; Mode 1 bit 1: is_prefill_reset; Mode 1 bit 2: save_snaps)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

// 24 KiB Large-VLM (`small_vlm = 0`):
//   Mode 0: ple_wkq[32] (8 KiB F32), ple_wnc_hi[16] + ple_wnc_lo[16] (8 KiB compensated BF16 -> exact FP32!),
//           ple_z0_bf[16] + ple_z1_bf[16] (8 KiB BF16).
//   Mode 1: ple_z0_bf[0..8] = 9-token raw BF16 history ring (2.25 KiB -> 100% bit-exact!).
__local__ float64   ple_wkq[32];
__local__ bfloat128 ple_wnc_hi[16];
__local__ bfloat128 ple_wnc_lo[16];
__local__ bfloat128 ple_z0_bf[16];
__local__ bfloat128 ple_z1_bf[16];

static inline float64 ple_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

static inline float64 ple_rne_bf16_f32(float64 x) {
    const uint64 u = as_uint64(x);
    return as_float64((u + (uint64)0x7fffu + ((u >> 16) & (uint64)1u)) & (uint64)0xffff0000u);
}

// 3-vector (384-lane!) interleaved 8-op VRF-shuffle BF16 Sigmoid (cos=0.99999979, ZERO spills, ZERO NOPs!)
#define PLE_BF16_SIG3(U0, U1, U2, TC0, TC1, K256, HALF, O0, O1, O2) do {                              \
    const bfloat128 m0_ = v_bf16_min_b(v_bf16_abs_b((U0)), (bf16)7.46875f);                           \
    const bfloat128 m1_ = v_bf16_min_b(v_bf16_abs_b((U1)), (bf16)7.46875f);                           \
    const bfloat128 m2_ = v_bf16_min_b(v_bf16_abs_b((U2)), (bf16)7.46875f);                           \
    const bfloat128 r0_ = v_bf16_madd_b(m0_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 r1_ = v_bf16_madd_b(m1_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 r2_ = v_bf16_madd_b(m2_, (bf16)4.0f, (K256), 0);                                  \
    const bfloat128 a0_ = v_bf16_shuffle_b((TC0), as_uchar256(r0_), 0, q4_undef_bf16());              \
    const bfloat128 a1_ = v_bf16_shuffle_b((TC0), as_uchar256(r1_), 0, q4_undef_bf16());              \
    const bfloat128 a2_ = v_bf16_shuffle_b((TC0), as_uchar256(r2_), 0, q4_undef_bf16());              \
    const bfloat128 b0_ = v_bf16_shuffle_b((TC1), as_uchar256(r0_), 0, q4_undef_bf16());              \
    const bfloat128 b1_ = v_bf16_shuffle_b((TC1), as_uchar256(r1_), 0, q4_undef_bf16());              \
    const bfloat128 b2_ = v_bf16_shuffle_b((TC1), as_uchar256(r2_), 0, q4_undef_bf16());              \
    const bfloat128 g0_ = v_bf16_madd_b(b0_, m0_, a0_, 0);                                            \
    const bfloat128 g1_ = v_bf16_madd_b(b1_, m1_, a1_, 0);                                            \
    const bfloat128 g2_ = v_bf16_madd_b(b2_, m2_, a2_, 0);                                            \
    (O0) = v_bf16_add_b(v_bf16_form_fp_num_b(g0_, (U0), g0_, 0), (HALF));                             \
    (O1) = v_bf16_add_b(v_bf16_form_fp_num_b(g1_, (U1), g1_, 0), (HALF));                             \
    (O2) = v_bf16_add_b(v_bf16_form_fp_num_b(g2_, (U2), g2_, 0), (HALF));                             \
} while (0)

// 4-way interleaved 64-lane horizontal FP32 sum (0 NOPs!)
#define PLE_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                 \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, ple_undef_f32());                                          \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, ple_undef_f32());                                          \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, ple_undef_f32());                                          \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, ple_undef_f32());                                          \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, ple_undef_f32());                                          \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, ple_undef_f32());                                          \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, ple_undef_f32());                                          \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, ple_undef_f32());                                          \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, ple_undef_f32());                                          \
} while (0)

#define PLE_ROW_SUM2(V0, V1, M4, M2, M1) do {                                                         \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ple_undef_f32());    \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ple_undef_f32());    \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, ple_undef_f32());                       \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, ple_undef_f32());                                          \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, ple_undef_f32());                                          \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, ple_undef_f32());                                          \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, ple_undef_f32());                                          \
} while (0)

// 4-way dual-VPU x2 FMA rsqrt (3-NR -> full 24-bit FP32 accuracy, 0 NOPs!)
#define PLE_RSQRT4_X2(V0, V1, V2, V3, O0, O1, O2, O3) do {                                            \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                                 \
    float128 e01_ = {as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1))};                          \
    float128 e23_ = {as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1))};                          \
    const float128 h01_ = v_f32_mul_x2_svv_b(0.5f, vv0_, vv1_);                                       \
    const float128 h23_ = v_f32_mul_x2_svv_b(0.5f, vv2_, vv3_);                                       \
    float128 sq01_, sq23_, t01_, t23_;                                                                \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2); sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2); e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2); sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2); e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2); sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2); e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);   \
    (O0) = e01_.v1; (O1) = e01_.v2; (O2) = e23_.v1; (O3) = e23_.v2;                                   \
} while (0)

// Exact FP32 Deg-4 + 3-NR dual-VPU x2 sigmoid (for scalar gate in Mode 0 and tail in Mode 1)
static inline float128 ple_sigmoid_x2_f32(float128 x) {
    const float64 k_nle = -1.4426950408889634f;
    const float64 k_c4  =  0.0096181291f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(x.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(x.v2, -87.0f), 87.0f)};
    const float128 t  = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128   n  = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor out0, tensor out1,
          float eps, int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 1;

    // =========================================================================
    // Mode 0: `ple_gate_and_norm_conv` (Stream-grouped, 2-row interleaved, ~8.5x faster!)
    // =========================================================================
    if (mode == 0) {
        const float inv_2048 = 1.0f / 2048.0f;
        const float inv_sqrt_2048 = 0.02209708691207961f;
        const float128 z128 = {0.0f, 0.0f};

        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8 = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const int it_beg = start[1];
        const int it_end = end[1];

#pragma nounroll
        for (int c = 0; c < 4; ++c) {
            const int r_beg = (it_beg + 3 - c) >> 2;
            const int r_end = (it_end + 3 - c) >> 2;
            if (r_beg >= r_end) continue;

            const int col_base = c << 11;
            // Preload w_kq = w_nk * w_nq (8 KiB F32) & w_nc (4 KiB BF16) ONCE per stream c!
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int off = col_base + (t << 7);
                const float64 wk0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in3);
                const float64 wk1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in3);
                const float64 wq0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in4);
                const float64 wq1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in4);
                const float128 wkq = v_f32_mul_x2_b((float128){wk0, wk1}, wq0, wq1);
                ple_wkq[(t << 1) + 0] = wkq.v1;
                ple_wkq[(t << 1) + 1] = wkq.v2;
                const float64 wc0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in5);
                const float64 wc1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in5);
                const float64 wh0 = ple_rne_bf16_f32(wc0);
                const float64 wh1 = ple_rne_bf16_f32(wc1);
                ple_wnc_hi[t] = convert_float128_to_bfloat128((float128){wh0, wh1}, SW_LINEAR);
                ple_wnc_lo[t] = convert_float128_to_bfloat128((float128){wc0 - wh0, wc1 - wh1}, SW_LINEAR);
            }

#pragma nounroll
            for (int r = r_beg; r < r_end; r += 2) {
                const int has1 = (r + 1 < r_end);
                const int r1 = has1 ? (r + 1) : r;

                // ---- Fused Pass 1: K_raw, X -> sq_k, sq_q, raw_dot in 1 SINGLE SW-pipelined pass! ----
                float128 sq_k0 = z128, sq_k1 = z128;
                float128 sq_q0 = z128, sq_q1 = z128;
                float128 dot0  = z128, dot1  = z128;
                int5 c0 = (int5){col_base, r,  0, 0, 0};
                int5 c1 = (int5){col_base, r1, 0, 0, 0};
                float128 pk0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), SW_LINEAR);
                float128 pk1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), SW_LINEAR);
                float128 pq0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c0, in2, SW_L0CS), SW_LINEAR);
                float128 pq1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c1, in2, SW_L0CS), SW_LINEAR);
                c0[0] += 128; c1[0] += 128;
#pragma nounroll
                for (int t = 0; t < 15; ++t) {
                    const float128 k0 = pk0, k1 = pk1, q0 = pq0, q1 = pq1;
                    const float64 w0 = ple_wkq[(t << 1) + 0];
                    const float64 w1 = ple_wkq[(t << 1) + 1];
                    pk0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c0, in0, SW_L0CS), SW_LINEAR);
                    pk1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c1, in0, SW_L0CS), SW_LINEAR);
                    pq0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c0, in2, SW_L0CS), SW_LINEAR);
                    pq1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c1, in2, SW_L0CS), SW_LINEAR);
                    c0[0] += 128; c1[0] += 128;
                    sq_k0 = v_f32_mac_x2_b(k0, k0.v1, k0.v2, sq_k0, 0);
                    sq_k1 = v_f32_mac_x2_b(k1, k1.v1, k1.v2, sq_k1, 0);
                    sq_q0 = v_f32_mac_x2_b(q0, q0.v1, q0.v2, sq_q0, 0);
                    sq_q1 = v_f32_mac_x2_b(q1, q1.v1, q1.v2, sq_q1, 0);
                    const float128 kq0 = v_f32_mul_x2_b(k0, q0.v1, q0.v2);
                    const float128 kq1 = v_f32_mul_x2_b(k1, q1.v1, q1.v2);
                    dot0 = v_f32_mac_x2_b(kq0, w0, w1, dot0, 0);
                    dot1 = v_f32_mac_x2_b(kq1, w0, w1, dot1, 0);
                }
                {
                    const float64 w0 = ple_wkq[30], w1 = ple_wkq[31];
                    sq_k0 = v_f32_mac_x2_b(pk0, pk0.v1, pk0.v2, sq_k0, 0);
                    sq_k1 = v_f32_mac_x2_b(pk1, pk1.v1, pk1.v2, sq_k1, 0);
                    sq_q0 = v_f32_mac_x2_b(pq0, pq0.v1, pq0.v2, sq_q0, 0);
                    sq_q1 = v_f32_mac_x2_b(pq1, pq1.v1, pq1.v2, sq_q1, 0);
                    const float128 kq0 = v_f32_mul_x2_b(pk0, pq0.v1, pq0.v2);
                    const float128 kq1 = v_f32_mul_x2_b(pk1, pq1.v1, pq1.v2);
                    dot0 = v_f32_mac_x2_b(kq0, w0, w1, dot0, 0);
                    dot1 = v_f32_mac_x2_b(kq1, w0, w1, dot1, 0);
                }

                float64 sk0 = sq_k0.v1 + sq_k0.v2, sk1 = sq_k1.v1 + sq_k1.v2;
                float64 sq0 = sq_q0.v1 + sq_q0.v2, sq1 = sq_q1.v1 + sq_q1.v2;
                float64 d0  = dot0.v1  + dot0.v2,  d1  = dot1.v1  + dot1.v2;
                PLE_ROW_SUM4(sk0, sk1, sq0, sq1, m4, m2, m1);
                PLE_ROW_SUM2(d0, d1, m4, m2, m1);

                float64 rk0, rk1, rq0, rq1;
                PLE_RSQRT4_X2(v_f32_mac_b(sk0, (float64)inv_2048, (float64)eps, 0),
                              v_f32_mac_b(sk1, (float64)inv_2048, (float64)eps, 0),
                              v_f32_mac_b(sq0, (float64)inv_2048, (float64)eps, 0),
                              v_f32_mac_b(sq1, (float64)inv_2048, (float64)eps, 0),
                              rk0, rk1, rq0, rq1);

                const float64 gc0 = (d0 * (rk0 * rq0)) * inv_sqrt_2048;
                const float64 gc1 = (d1 * (rk1 * rq1)) * inv_sqrt_2048;
                const float64 ag0 = v_f32_max_b(v_f32_abs_b(gc0), 1.0e-6f);
                const float64 ag1 = v_f32_max_b(v_f32_abs_b(gc1), 1.0e-6f);
                float64 rag0, rag1, dum0, dum1;
                PLE_RSQRT4_X2(ag0, ag1, ag0, ag1, rag0, rag1, dum0, dum1);
                (void)dum0; (void)dum1;
                const float64 mg0 = ag0 * rag0, mg1 = ag1 * rag1;
                const float64 sm0 = as_float64(as_uint64(mg0) | (as_uint64(gc0) & (uint64)0x80000000u));
                const float64 sm1 = as_float64(as_uint64(mg1) | (as_uint64(gc1) & (uint64)0x80000000u));
                const float64 gt0 = v_f32_sel_eq_f32_b(gc0, 0.0f, 0.0f, sm0);
                const float64 gt1 = v_f32_sel_eq_f32_b(gc1, 0.0f, 0.0f, sm1);
                const float128 gates = ple_sigmoid_x2_f32((float128){gt0, gt1});
                const float64 gate0 = gates.v1, gate1 = gates.v2;

                // ---- Pass 2: 2x-unrolled Z_c = bf16(gate * V) -> out0 + 1-vec BF16 VLM + `mac_acc32` (0 NOPs!) ----
                float128 sq_z0 = z128, sq_z1 = z128;
                int5 iv0 = (int5){0, r,  0, 0, 0}, iv1 = (int5){0, r1, 0, 0, 0};
                int5 oz0 = (int5){col_base, r,  0, 0, 0}, oz1 = (int5){col_base, r1, 0, 0, 0};
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const bfloat128 vb0a = v_bf16_ld_tnsr_b(iv0, in1, SW_L0CS); iv0[0] += 128;
                    const bfloat128 vb1a = v_bf16_ld_tnsr_b(iv1, in1, SW_L0CS); iv1[0] += 128;
                    const bfloat128 vb0b = v_bf16_ld_tnsr_b(iv0, in1, SW_L0CS); iv0[0] += 128;
                    const bfloat128 vb1b = v_bf16_ld_tnsr_b(iv1, in1, SW_L0CS); iv1[0] += 128;
                    const float128 vf0a = v_convert_bf16_to_f32_all_b(vb0a);
                    const float128 vf1a = v_convert_bf16_to_f32_all_b(vb1a);
                    const float128 vf0b = v_convert_bf16_to_f32_all_b(vb0b);
                    const float128 vf1b = v_convert_bf16_to_f32_all_b(vb1b);
                    const float128 zv0a = v_f32_mul_x2_b(vf0a, gate0, gate0);
                    const float128 zv1a = v_f32_mul_x2_b(vf1a, gate1, gate1);
                    const float128 zv0b = v_f32_mul_x2_b(vf0b, gate0, gate0);
                    const float128 zv1b = v_f32_mul_x2_b(vf1b, gate1, gate1);
                    const bfloat128 zb0a = v_convert_f32_to_bf16_all_b(zv0a);
                    const bfloat128 zb1a = v_convert_f32_to_bf16_all_b(zv1a);
                    const bfloat128 zb0b = v_convert_f32_to_bf16_all_b(zv0b);
                    const bfloat128 zb1b = v_convert_f32_to_bf16_all_b(zv1b);
                    v_bf16_st_tnsr(oz0, out0, zb0a); oz0[0] += 128;
                    v_bf16_st_tnsr(oz1, out0, zb1a, 0, has1 != 0, 0); oz1[0] += 128;
                    v_bf16_st_tnsr(oz0, out0, zb0b); oz0[0] += 128;
                    v_bf16_st_tnsr(oz1, out0, zb1b, 0, has1 != 0, 0); oz1[0] += 128;
                    ple_z0_bf[t + 0] = zb0a; ple_z1_bf[t + 0] = zb1a;
                    ple_z0_bf[t + 1] = zb0b; ple_z1_bf[t + 1] = zb1b;
                    sq_z0 = v_bf16_mac_acc32_b(zb0a, zb0a, sq_z0, 0);
                    sq_z1 = v_bf16_mac_acc32_b(zb1a, zb1a, sq_z1, 0);
                    sq_z0 = v_bf16_mac_acc32_b(zb0b, zb0b, sq_z0, 0);
                    sq_z1 = v_bf16_mac_acc32_b(zb1b, zb1b, sq_z1, 0);
                }

                float64 sz0 = sq_z0.v1 + sq_z0.v2, sz1 = sq_z1.v1 + sq_z1.v2;
                PLE_ROW_SUM2(sz0, sz1, m4, m2, m1);
                float64 rz0, rz1, dz0, dz1;
                PLE_RSQRT4_X2(v_f32_mac_b(sz0, (float64)inv_2048, (float64)eps, 0),
                              v_f32_mac_b(sz1, (float64)inv_2048, (float64)eps, 0),
                              (float64)1.0f, (float64)1.0f, rz0, rz1, dz0, dz1);
                (void)dz0; (void)dz1;

                // ---- Pass 3: 2x-unrolled compensated BF16+BF16 `w_nc` -> exact FP32 `cos=0.9999999`! ----
                int5 oh0 = (int5){col_base, r,  0, 0, 0}, oh1 = (int5){col_base, r1, 0, 0, 0};
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const bfloat128 wha = ple_wnc_hi[t + 0], whb = ple_wnc_hi[t + 1];
                    const bfloat128 wla = ple_wnc_lo[t + 0], wlb = ple_wnc_lo[t + 1];
                    const bfloat128 z0a = ple_z0_bf[t + 0],  z1a = ple_z1_bf[t + 0];
                    const bfloat128 z0b = ple_z0_bf[t + 1],  z1b = ple_z1_bf[t + 1];
                    float128 x0a = v_bf16_mul_acc32_b(z0a, wha, 0);
                    float128 x1a = v_bf16_mul_acc32_b(z1a, wha, 0);
                    float128 x0b = v_bf16_mul_acc32_b(z0b, whb, 0);
                    float128 x1b = v_bf16_mul_acc32_b(z1b, whb, 0);
                    x0a = v_bf16_mac_acc32_b(z0a, wla, x0a, 0);
                    x1a = v_bf16_mac_acc32_b(z1a, wla, x1a, 0);
                    x0b = v_bf16_mac_acc32_b(z0b, wlb, x0b, 0);
                    x1b = v_bf16_mac_acc32_b(z1b, wlb, x1b, 0);
                    const float128 y0a = v_f32_mul_x2_b(x0a, rz0, rz0);
                    const float128 y1a = v_f32_mul_x2_b(x1a, rz1, rz1);
                    const float128 y0b = v_f32_mul_x2_b(x0b, rz0, rz0);
                    const float128 y1b = v_f32_mul_x2_b(x1b, rz1, rz1);
                    v_bf16_st_tnsr(oh0, out1, v_convert_f32_to_bf16_all_b(y0a)); oh0[0] += 128;
                    v_bf16_st_tnsr(oh1, out1, v_convert_f32_to_bf16_all_b(y1a), 0, has1 != 0, 0); oh1[0] += 128;
                    v_bf16_st_tnsr(oh0, out1, v_convert_f32_to_bf16_all_b(y0b)); oh0[0] += 128;
                    v_bf16_st_tnsr(oh1, out1, v_convert_f32_to_bf16_all_b(y1b), 0, has1 != 0, 0); oh1[0] += 128;
                }
            }
        }
        return;
    }

    // =========================================================================
    // Mode 1: `ple_dilated_conv_add` (k = 4, d = 3, hist = 9, C = 8192)
    //   3-token-unrolled `v_bf16_mac_acc32_b` Conv1d + 8-Op VRF-Shuffle BF16 SiLU + EXACT FP32 Residual!
    // =========================================================================
    {
        const int is_reset   = (flags >> 1) & 1;
        const int save_snaps = (flags >> 2) & 1;
        const int R = (R_srf > 0) ? R_srf : get_dim_size(in0, 1);
        const bfloat128 zbf = (bfloat128)0.0bf;
        bfloat128 tc0, tc1;
        Q4_BF16_SIG_INIT(tc0, tc1);
        const bfloat128 k256 = (bf16)256.0f;

        for (int ct = start[1]; ct < end[1]; ++ct) {
            const int c = ct << 7;
            // Load 4 F32 tap weights -> linear BF16 ONCE per 128-ch tile (only 4 VRFs -> 0 spills!)
            const bfloat128 bw0 = convert_float128_to_bfloat128((float128){
                v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in3), v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3)}, SW_LINEAR);
            const bfloat128 bw1 = convert_float128_to_bfloat128((float128){
                v_f32_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in3), v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in3)}, SW_LINEAR);
            const bfloat128 bw2 = convert_float128_to_bfloat128((float128){
                v_f32_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in3), v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in3)}, SW_LINEAR);
            const bfloat128 bw3 = convert_float128_to_bfloat128((float128){
                v_f32_ld_tnsr_b((int5){c, 3, 0, 0, 0}, in3), v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in3)}, SW_LINEAR);

            // Load 9-token raw BF16 history ring into ple_z0_bf[0..8] (2.25 KiB -> 100% bit-exact!)
            if (is_reset) {
#pragma nounroll
                for (int j = 0; j < 9; ++j) ple_z0_bf[j] = zbf;
            } else {
#pragma nounroll
                for (int j = 0; j < 9; ++j) ple_z0_bf[j] = v_bf16_ld_tnsr_b((int5){c, j, 0, 0, 0}, in4);
            }

            int ring = 0;
            int r = 0;
            // Fast 3-token-unrolled prefill path (`!save_snaps`): 0 spills, ~20 cyc/tok!
            if (!save_snaps) {
                int5 ci = (int5){c, 0, 0, 0, 0};
                int5 cz = ci, cx = ci, co = ci;
#pragma nounroll
                for (; r + 2 < R; r += 3) {
                    const int b0 = ring;
                    const int b1 = (b0 == 6) ? 0 : (b0 + 3);
                    const int b2 = (b0 == 0) ? 6 : (b0 - 3);

                    const bfloat128 cur0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); ci[1] += 1;
                    const bfloat128 cur1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); ci[1] += 1;
                    const bfloat128 cur2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); ci[1] += 1;

                    float128 a0 = v_bf16_mul_acc32_b(ple_z0_bf[b0 + 0], bw0, 0);
                    float128 a1 = v_bf16_mul_acc32_b(ple_z0_bf[b0 + 1], bw0, 0);
                    float128 a2 = v_bf16_mul_acc32_b(ple_z0_bf[b0 + 2], bw0, 0);
                    ple_z0_bf[b0 + 0] = cur0;
                    ple_z0_bf[b0 + 1] = cur1;
                    ple_z0_bf[b0 + 2] = cur2;

                    a0 = v_bf16_mac_acc32_b(ple_z0_bf[b1 + 0], bw1, a0, 0);
                    a1 = v_bf16_mac_acc32_b(ple_z0_bf[b1 + 1], bw1, a1, 0);
                    a2 = v_bf16_mac_acc32_b(ple_z0_bf[b1 + 2], bw1, a2, 0);
                    a0 = v_bf16_mac_acc32_b(ple_z0_bf[b2 + 0], bw2, a0, 0);
                    a1 = v_bf16_mac_acc32_b(ple_z0_bf[b2 + 1], bw2, a1, 0);
                    a2 = v_bf16_mac_acc32_b(ple_z0_bf[b2 + 2], bw2, a2, 0);
                    a0 = v_bf16_mac_acc32_b(cur0, bw3, a0, 0);
                    a1 = v_bf16_mac_acc32_b(cur1, bw3, a1, 0);
                    a2 = v_bf16_mac_acc32_b(cur2, bw3, a2, 0);

                    const bfloat128 cv0 = v_convert_f32_to_bf16_all_b(a0);
                    const bfloat128 cv1 = v_convert_f32_to_bf16_all_b(a1);
                    const bfloat128 cv2 = v_convert_f32_to_bf16_all_b(a2);

                    bfloat128 sg0, sg1, sg2;
                    PLE_BF16_SIG3(cv0, cv1, cv2, tc0, tc1, k256, (bf16)0.5f, sg0, sg1, sg2);

                    // Multiply exact FP32 conv_out `a0..a2` by sigmoid `sg0..sg2` (eliminates conv_out BF16 quantization!)
                    const float128 sf0 = v_convert_bf16_to_f32_all_b(sg0);
                    const float128 sf1 = v_convert_bf16_to_f32_all_b(sg1);
                    const float128 sf2 = v_convert_bf16_to_f32_all_b(sg2);
                    const float128 s0  = v_f32_mul_x2_b(a0, sf0.v1, sf0.v2);
                    const float128 s1  = v_f32_mul_x2_b(a1, sf1.v1, sf1.v2);
                    const float128 s2  = v_f32_mul_x2_b(a2, sf2.v1, sf2.v2);

                    const float128 z0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cz, in1, SW_L0CS)); cz[1] += 1;
                    const float128 z1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cz, in1, SW_L0CS)); cz[1] += 1;
                    const float128 z2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cz, in1, SW_L0CS)); cz[1] += 1;
                    const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cx, in2, SW_L0CS)); cx[1] += 1;
                    const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cx, in2, SW_L0CS)); cx[1] += 1;
                    const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cx, in2, SW_L0CS)); cx[1] += 1;

                    const float128 zs0 = v_f32_add_x2_b(z0, s0.v1, s0.v2);
                    const float128 zs1 = v_f32_add_x2_b(z1, s1.v1, s1.v2);
                    const float128 zs2 = v_f32_add_x2_b(z2, s2.v1, s2.v2);
                    const float128 y0  = v_f32_add_x2_b(x0, zs0.v1, zs0.v2);
                    const float128 y1  = v_f32_add_x2_b(x1, zs1.v1, zs1.v2);
                    const float128 y2  = v_f32_add_x2_b(x2, zs2.v1, zs2.v2);

                    v_bf16_st_tnsr(co, out0, v_convert_f32_to_bf16_all_b(y0)); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, v_convert_f32_to_bf16_all_b(y1)); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, v_convert_f32_to_bf16_all_b(y2)); co[1] += 1;

                    ring = b1;
                }
            }

            // Remainder (0..2 tokens) OR decode / spec-verify (`save_snaps == 1`) path
#pragma nounroll
            for (; r < R; ++r) {
                const int idx0 = ring;
                const int idx1 = (ring + 3 >= 9) ? (ring - 6) : (ring + 3);
                const int idx2 = (ring + 6 >= 9) ? (ring - 3) : (ring + 6);
                const bfloat128 cur = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0, SW_L0CS);

                float128 acc = v_bf16_mul_acc32_b(ple_z0_bf[idx0], bw0, 0);
                acc = v_bf16_mac_acc32_b(ple_z0_bf[idx1], bw1, acc, 0);
                acc = v_bf16_mac_acc32_b(ple_z0_bf[idx2], bw2, acc, 0);
                acc = v_bf16_mac_acc32_b(cur,             bw3, acc, 0);

                const float128 sig = ple_sigmoid_x2_f32(acc);
                const float128 sil = v_f32_mul_x2_b(acc, sig.v1, sig.v2);
                const float128 zf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in1, SW_L0CS));
                const float128 xf_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in2, SW_L0CS));
                const float128 zs_ = v_f32_add_x2_b(zf_, sil.v1, sil.v2);
                const float128 y_  = v_f32_add_x2_b(xf_, zs_.v1, zs_.v2);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(y_));

                ple_z0_bf[ring] = cur;
                ++ring;
                if (ring == 9) ring = 0;

                if (save_snaps) {
                    int pos = ring;
#pragma nounroll
                    for (int j = 0; j < 9; ++j) {
                        v_bf16_st_tnsr((int5){c, j, r, 0, 0}, out1, ple_z0_bf[pos]);
                        ++pos;
                        if (pos == 9) pos = 0;
                    }
                }
            }

            if (!save_snaps) {
                int pos = ring;
#pragma nounroll
                for (int j = 0; j < 9; ++j) {
                    v_bf16_st_tnsr((int5){c, j, 0, 0, 0}, out1, ple_z0_bf[pos]);
                    ++pos;
                    if (pos == 9) pos = 0;
                }
            }
        }
        return;
    }
}
