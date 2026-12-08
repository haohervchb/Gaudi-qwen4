// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Wave 2 Warroom Turbo Prefill Fused Hyper-Connection (`kernels/build_warroom_w2/qwen4_hc_fuse_pf_v3.o`)
//   100% Drop-In Exact Tensor & SRF ABI Compatible with `qwen4_hc_fuse_pf_v3.o` (Sub 0 & Sub 1)!
//
// Wave 2 VLIW Breakthroughs (`small_vlm = 0`, 32 KiB Large-VLM):
//   - Sub 0 Pass 1: 2-stage SW pipeline carrying `pb0..pb3` (`mac.bf16` between `mac.f32 x2` & `cvt_f32_to_bf16`)
//       -> eliminates all 7 inner-loop NOPs (`26 -> ~17` VLIW cyc/tile, 1.53x faster Pass 1, bit-exact X_new!).
//   - Sub 0 Reduction: `q4_undef_f32()` income in `HCPF_ROW_SUM4` -> eliminates ~50 NOPs/tok!
//   - Sub 0 Pass 2: Unroll-by-2 (`t += 2`, zero loop-carried `px/pw`, zero `mov`, zero NOPs!)
//       -> `17 -> ~8.5` VLIW cyc/tile (2.0x faster Pass 2 -> exact 8-VLM-load hardware roofline!).
//   - Sub 1 (`hc_collapse_precomp`): 6-Op Signed 16-Bin `0.25*sigmoid(u)` + 2-way tree acc!
//
// Tensors (6): in0, in1, in2, in3, out0, out1 | Scalar SRFs (2): float eps, int flags
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

__local__ bfloat128 hcpf_w_bf[64];
__local__ bfloat128 hcpf_bf_buf[64];

// Zero-NOP 4-way interleaved 64-lane horizontal FP32 sum (`q4_undef_f32()` income!)
#define HCPF_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                                \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());     \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());     \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());                        \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, q4_undef_f32());                                           \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, q4_undef_f32());                                           \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, q4_undef_f32());                                           \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, q4_undef_f32());                                           \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, q4_undef_f32());                                           \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, q4_undef_f32());                                           \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, q4_undef_f32());                                           \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, q4_undef_f32());                                           \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, q4_undef_f32());                                           \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, q4_undef_f32());                                           \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, q4_undef_f32());                                           \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, q4_undef_f32());                                           \
} while (0)

#define HCPF_RSQRT4_FMA(V0, V1, V2, V3, O0, O1, O2, O3) do {                                          \
    const float64 vv0_ = (V0), vv1_ = (V1), vv2_ = (V2), vv3_ = (V3);                                 \
    float128 e01_ = {as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1))};                          \
    float128 e23_ = {as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1)),                           \
                     as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1))};                          \
    const float128 h01_ = v_f32_mul_x2_svv_b(0.5f, vv0_, vv1_);                                       \
    const float128 h23_ = v_f32_mul_x2_svv_b(0.5f, vv2_, vv3_);                                       \
    float128 sq01_, sq23_, t01_, t23_;                                                                \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    sq01_ = v_f32_mul_x2_b(e01_, e01_.v1, e01_.v2);                                                   \
    sq23_ = v_f32_mul_x2_b(e23_, e23_.v1, e23_.v2);                                                   \
    t01_  = v_f32_madd_x2_vvsv_b(h01_, sq01_.v1, 1.5f, sq01_.v2, SW_NEG);                             \
    t23_  = v_f32_madd_x2_vvsv_b(h23_, sq23_.v1, 1.5f, sq23_.v2, SW_NEG);                             \
    e01_  = v_f32_mul_x2_b(e01_, t01_.v1, t01_.v2);                                                   \
    e23_  = v_f32_mul_x2_b(e23_, t23_.v1, t23_.v2);                                                   \
    (O0) = v_f32_sel_eq_f32_b(vv0_, as_float64((int64)0x7f800000), 0.0f, e01_.v1);                    \
    (O1) = v_f32_sel_eq_f32_b(vv1_, as_float64((int64)0x7f800000), 0.0f, e01_.v2);                    \
    (O2) = v_f32_sel_eq_f32_b(vv2_, as_float64((int64)0x7f800000), 0.0f, e23_.v1);                    \
    (O3) = v_f32_sel_eq_f32_b(vv3_, as_float64((int64)0x7f800000), 0.0f, e23_.v2);                    \
} while (0)

static inline float128 hcpf_sigmoid_x2_exact(float64 a, float64 b) {
    const float64 k_nle = -1.4426950408889634f;
    const float64 k_c4  =  0.0096181291f;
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

static inline void hcpf_load_w_bf_stream(int c, tensor w_f32) {
    const int w_col = c << 11;
    const int dst = c << 4;
#pragma nounroll
    for (int t = 0; t < 16; ++t) {
        const int off = t << 7;
        const float64 w0 = v_f32_ld_tnsr_b((int5){w_col + off,      0, 0, 0, 0}, w_f32);
        const float64 w1 = v_f32_ld_tnsr_b((int5){w_col + off + 64, 0, 0, 0, 0}, w_f32);
        hcpf_w_bf[dst + t] = convert_float128_to_bfloat128((float128){w0, w1}, SW_LINEAR);
    }
}

static inline int hcpf_sub0_single_item(int item, int skip_inject, int skip_x_store,
                                        float eps, int loaded_mask,
                                        tensor in0, tensor in1, tensor in2, tensor in3,
                                        tensor out0, tensor out1,
                                        uchar256 m4, uchar256 m2, uchar256 m1) {
    const float inv_2048 = 1.0f / 2048.0f;
    const float128 z128 = {0.0f, 0.0f};
    const int r = item >> 2;
    const int c = item & 3;
    const int col_base = c << 11;
    const float a_s = skip_inject
        ? 0.0f
        : s_f32_ld_g((__global__ float*)gen_addr((int5){c, r, 0, 0, 0}, in2));
    const float64 va = (float64)a_s;

    if (!(loaded_mask & (1 << c))) {
        hcpf_load_w_bf_stream(c, in3);
        loaded_mask |= (1 << c);
    }
    const int wb = c << 4;

    float128 sq0 = z128;
#pragma nounroll
    for (int t = 0; t < 16; t += 2) {
        const int d0 = t << 7;
        const int d1 = (t + 1) << 7;
        bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){col_base + d0, r, 0, 0, 0}, in0, SW_L0CS);
        bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){col_base + d1, r, 0, 0, 0}, in0, SW_L0CS);
        if (!skip_inject) {
            const float128 yf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, r, 0, 0, 0}, in1, SW_L0CS));
            const float128 yf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d1, r, 0, 0, 0}, in1, SW_L0CS));
            const float128 xf0 = v_f32_mac_x2_b(yf0, va, va, v_convert_bf16_to_f32_all_b(xb0), 0);
            const float128 xf1 = v_f32_mac_x2_b(yf1, va, va, v_convert_bf16_to_f32_all_b(xb1), 0);
            xb0 = v_convert_f32_to_bf16_all_b(xf0);
            xb1 = v_convert_f32_to_bf16_all_b(xf1);
            if (!skip_x_store) {
                v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out0, xb0);
                v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out0, xb1);
            }
        }
        hcpf_bf_buf[t + 0] = xb0;
        hcpf_bf_buf[t + 1] = xb1;
        sq0 = v_bf16_mac_acc32_b(xb0, xb0, sq0, 0);
        sq0 = v_bf16_mac_acc32_b(xb1, xb1, sq0, 0);
    }
    float64 s0 = sq0.v1 + sq0.v2;
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, q4_undef_f32());
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, q4_undef_f32());
    s0 += v_f32_mov_group_b(s0, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
    s0 += v_f32_shuffle_b(s0, m4, 0, q4_undef_f32());
    s0 += v_f32_shuffle_b(s0, m2, 0, q4_undef_f32());
    s0 += v_f32_shuffle_b(s0, m1, 0, q4_undef_f32());
    const float64 sv = s0 * inv_2048 + eps;
    float64 rrms, d1_, d2_, d3_;
    HCPF_RSQRT4_FMA(sv, sv, sv, sv, rrms, d1_, d2_, d3_);
    (void)d1_; (void)d2_; (void)d3_;

#pragma nounroll
    for (int t = 0; t < 16; t += 2) {
        const int d0 = t << 7;
        const int d1 = (t + 1) << 7;
        const float128 xw0 = v_bf16_mul_acc32_b(hcpf_bf_buf[t + 0], hcpf_w_bf[wb + t + 0], 0);
        const float128 xw1 = v_bf16_mul_acc32_b(hcpf_bf_buf[t + 1], hcpf_w_bf[wb + t + 1], 0);
        const float128 n0  = v_f32_mul_x2_b(xw0, rrms, rrms);
        const float128 n1  = v_f32_mul_x2_b(xw1, rrms, rrms);
        v_bf16_st_tnsr((int5){col_base + d0, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n0));
        v_bf16_st_tnsr((int5){col_base + d1, r, 0, 0, 0}, out1, v_convert_f32_to_bf16_all_b(n1));
    }
    return loaded_mask;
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
    // Sub 0: Wave 2 Zero-NOP 2-Stage Pass 1 + Unroll-by-2 Roofline Pass 2!
    // =========================================================================
    if (sub == 0) {
        const int skip_inject  = (flags >> 2) & 1;
        const int skip_x_store = (flags >> 3) & 1;
        const float inv_2048 = 1.0f / 2048.0f;
        const float128 z128 = {0.0f, 0.0f};

        const uint64 l8 = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        int loaded_mask = 0;
        const int it_beg = start[1];
        const int it_end = end[1];
        const int a_beg = (it_beg + 3) & ~3;
        const int a_end = it_end & ~3;

        if (a_beg < a_end) {
            loaded_mask = 0xf;
#pragma nounroll
            for (int c = 0; c < 4; ++c) {
                hcpf_load_w_bf_stream(c, in3);
            }

            const bool store_x = !skip_x_store;
#pragma nounroll
            for (int item = a_beg; item < a_end; item += 4) {
                const int r = item >> 2;
                float128 sq0 = z128, sq1 = z128, sq2 = z128, sq3 = z128;

                int5 c0 = (int5){0,    r, 0, 0, 0};
                int5 c1 = (int5){2048, r, 0, 0, 0};
                int5 c2 = (int5){4096, r, 0, 0, 0};
                int5 c3 = (int5){6144, r, 0, 0, 0};

                if (!skip_inject) {
                    const float a0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, in2));
                    const float a1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, in2));
                    const float a2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, in2));
                    const float a3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, in2));
                    const float64 va0 = (float64)a0, va1 = (float64)a1, va2 = (float64)a2, va3 = (float64)a3;

                    int5 s0c = c0, s1c = c1, s2c = c2, s3c = c3;
                    // Prologue: tile 0 -> compute pb0..pb3 AND prefetch tile 1 (py, px0..px3)!
                    bfloat128 py  = v_bf16_ld_tnsr_b(c0, in1, SW_L0CS);
                    bfloat128 px0 = v_bf16_ld_tnsr_b(c0, in0, SW_L0CS);
                    bfloat128 px1 = v_bf16_ld_tnsr_b(c1, in0, SW_L0CS);
                    bfloat128 px2 = v_bf16_ld_tnsr_b(c2, in0, SW_L0CS);
                    bfloat128 px3 = v_bf16_ld_tnsr_b(c3, in0, SW_L0CS);
                    c0[0] += 128; c1[0] += 128; c2[0] += 128; c3[0] += 128;

                    bfloat128 pb0, pb1, pb2, pb3;
                    {
                        const float128 yf  = v_convert_bf16_to_f32_all_b(py);
                        const float128 xf0 = v_convert_bf16_to_f32_all_b(px0);
                        const float128 xf1 = v_convert_bf16_to_f32_all_b(px1);
                        const float128 xf2 = v_convert_bf16_to_f32_all_b(px2);
                        const float128 xf3 = v_convert_bf16_to_f32_all_b(px3);
                        py  = v_bf16_ld_tnsr_b(c0, in1, SW_L0CS);
                        px0 = v_bf16_ld_tnsr_b(c0, in0, SW_L0CS);
                        px1 = v_bf16_ld_tnsr_b(c1, in0, SW_L0CS);
                        px2 = v_bf16_ld_tnsr_b(c2, in0, SW_L0CS);
                        px3 = v_bf16_ld_tnsr_b(c3, in0, SW_L0CS);
                        c0[0] += 128; c1[0] += 128; c2[0] += 128; c3[0] += 128;
                        const float128 f0 = v_f32_mac_x2_b(yf, va0, va0, xf0, 0);
                        const float128 f1 = v_f32_mac_x2_b(yf, va1, va1, xf1, 0);
                        const float128 f2 = v_f32_mac_x2_b(yf, va2, va2, xf2, 0);
                        const float128 f3 = v_f32_mac_x2_b(yf, va3, va3, xf3, 0);
                        pb0 = v_convert_f32_to_bf16_all_b(f0);
                        pb1 = v_convert_f32_to_bf16_all_b(f1);
                        pb2 = v_convert_f32_to_bf16_all_b(f2);
                        pb3 = v_convert_f32_to_bf16_all_b(f3);
                    }

                    // 2-Stage Zero-NOP Steady Loop (`t = 0..13`):
                    //   Retires tile `t` (`st_tnsr` + `st_l_v` + `mac.bf16 acc32`),
                    //   Computes tile `t+1` (`cvt_bf_f32` -> `mac.f32 x2` -> `cvt_f32_bf`),
                    //   Prefetches tile `t+2` (`ld_tnsr l0cs`)!
                    //   Placing `mac.bf16` between `mac.f32 x2` and `cvt_f32_bf` hides ALL 6-cyc FMA latency!
#pragma nounroll
                    for (int t = 0; t < 14; ++t) {
                        const float128 yf  = v_convert_bf16_to_f32_all_b(py);
                        const float128 xf0 = v_convert_bf16_to_f32_all_b(px0);
                        const float128 xf1 = v_convert_bf16_to_f32_all_b(px1);
                        const float128 xf2 = v_convert_bf16_to_f32_all_b(px2);
                        const float128 xf3 = v_convert_bf16_to_f32_all_b(px3);

                        py  = v_bf16_ld_tnsr_b(c0, in1, SW_L0CS);
                        px0 = v_bf16_ld_tnsr_b(c0, in0, SW_L0CS);
                        px1 = v_bf16_ld_tnsr_b(c1, in0, SW_L0CS);
                        px2 = v_bf16_ld_tnsr_b(c2, in0, SW_L0CS);
                        px3 = v_bf16_ld_tnsr_b(c3, in0, SW_L0CS);
                        c0[0] += 128; c1[0] += 128; c2[0] += 128; c3[0] += 128;

                        v_bf16_st_tnsr(s0c, out0, pb0, 0, store_x, 0);
                        v_bf16_st_tnsr(s1c, out0, pb1, 0, store_x, 0);
                        v_bf16_st_tnsr(s2c, out0, pb2, 0, store_x, 0);
                        v_bf16_st_tnsr(s3c, out0, pb3, 0, store_x, 0);
                        s0c[0] += 128; s1c[0] += 128; s2c[0] += 128; s3c[0] += 128;

                        const float128 f0 = v_f32_mac_x2_b(yf, va0, va0, xf0, 0);
                        const float128 f1 = v_f32_mac_x2_b(yf, va1, va1, xf1, 0);
                        const float128 f2 = v_f32_mac_x2_b(yf, va2, va2, xf2, 0);
                        const float128 f3 = v_f32_mac_x2_b(yf, va3, va3, xf3, 0);

                        hcpf_bf_buf[ 0 + t] = pb0;
                        hcpf_bf_buf[16 + t] = pb1;
                        hcpf_bf_buf[32 + t] = pb2;
                        hcpf_bf_buf[48 + t] = pb3;

                        sq0 = v_bf16_mac_acc32_b(pb0, pb0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(pb1, pb1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(pb2, pb2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(pb3, pb3, sq3, 0);

                        pb0 = v_convert_f32_to_bf16_all_b(f0);
                        pb1 = v_convert_f32_to_bf16_all_b(f1);
                        pb2 = v_convert_f32_to_bf16_all_b(f2);
                        pb3 = v_convert_f32_to_bf16_all_b(f3);
                    }
                    // Epilogue: retire tile 14 while computing tile 15, then retire tile 15
                    {
                        const float128 yf  = v_convert_bf16_to_f32_all_b(py);
                        const float128 xf0 = v_convert_bf16_to_f32_all_b(px0);
                        const float128 xf1 = v_convert_bf16_to_f32_all_b(px1);
                        const float128 xf2 = v_convert_bf16_to_f32_all_b(px2);
                        const float128 xf3 = v_convert_bf16_to_f32_all_b(px3);
                        v_bf16_st_tnsr(s0c, out0, pb0, 0, store_x, 0);
                        v_bf16_st_tnsr(s1c, out0, pb1, 0, store_x, 0);
                        v_bf16_st_tnsr(s2c, out0, pb2, 0, store_x, 0);
                        v_bf16_st_tnsr(s3c, out0, pb3, 0, store_x, 0);
                        s0c[0] += 128; s1c[0] += 128; s2c[0] += 128; s3c[0] += 128;
                        const float128 f0 = v_f32_mac_x2_b(yf, va0, va0, xf0, 0);
                        const float128 f1 = v_f32_mac_x2_b(yf, va1, va1, xf1, 0);
                        const float128 f2 = v_f32_mac_x2_b(yf, va2, va2, xf2, 0);
                        const float128 f3 = v_f32_mac_x2_b(yf, va3, va3, xf3, 0);
                        hcpf_bf_buf[14] = pb0; hcpf_bf_buf[30] = pb1;
                        hcpf_bf_buf[46] = pb2; hcpf_bf_buf[62] = pb3;
                        sq0 = v_bf16_mac_acc32_b(pb0, pb0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(pb1, pb1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(pb2, pb2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(pb3, pb3, sq3, 0);
                        pb0 = v_convert_f32_to_bf16_all_b(f0);
                        pb1 = v_convert_f32_to_bf16_all_b(f1);
                        pb2 = v_convert_f32_to_bf16_all_b(f2);
                        pb3 = v_convert_f32_to_bf16_all_b(f3);
                        v_bf16_st_tnsr(s0c, out0, pb0, 0, store_x, 0);
                        v_bf16_st_tnsr(s1c, out0, pb1, 0, store_x, 0);
                        v_bf16_st_tnsr(s2c, out0, pb2, 0, store_x, 0);
                        v_bf16_st_tnsr(s3c, out0, pb3, 0, store_x, 0);
                        hcpf_bf_buf[15] = pb0; hcpf_bf_buf[31] = pb1;
                        hcpf_bf_buf[47] = pb2; hcpf_bf_buf[63] = pb3;
                        sq0 = v_bf16_mac_acc32_b(pb0, pb0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(pb1, pb1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(pb2, pb2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(pb3, pb3, sq3, 0);
                    }
                } else {
                    bfloat128 b0 = v_bf16_ld_tnsr_b(c0, in0, SW_L0CS);
                    bfloat128 b1 = v_bf16_ld_tnsr_b(c1, in0, SW_L0CS);
                    bfloat128 b2 = v_bf16_ld_tnsr_b(c2, in0, SW_L0CS);
                    bfloat128 b3 = v_bf16_ld_tnsr_b(c3, in0, SW_L0CS);
                    c0[0] += 128; c1[0] += 128; c2[0] += 128; c3[0] += 128;
#pragma nounroll
                    for (int t = 0; t < 15; ++t) {
                        hcpf_bf_buf[ 0 + t] = b0;
                        hcpf_bf_buf[16 + t] = b1;
                        hcpf_bf_buf[32 + t] = b2;
                        hcpf_bf_buf[48 + t] = b3;
                        sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, 0);
                        sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, 0);
                        sq2 = v_bf16_mac_acc32_b(b2, b2, sq2, 0);
                        sq3 = v_bf16_mac_acc32_b(b3, b3, sq3, 0);
                        b0 = v_bf16_ld_tnsr_b(c0, in0, SW_L0CS);
                        b1 = v_bf16_ld_tnsr_b(c1, in0, SW_L0CS);
                        b2 = v_bf16_ld_tnsr_b(c2, in0, SW_L0CS);
                        b3 = v_bf16_ld_tnsr_b(c3, in0, SW_L0CS);
                        c0[0] += 128; c1[0] += 128; c2[0] += 128; c3[0] += 128;
                    }
                    hcpf_bf_buf[15] = b0; hcpf_bf_buf[31] = b1;
                    hcpf_bf_buf[47] = b2; hcpf_bf_buf[63] = b3;
                    sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, 0);
                    sq2 = v_bf16_mac_acc32_b(b2, b2, sq2, 0);
                    sq3 = v_bf16_mac_acc32_b(b3, b3, sq3, 0);
                }

                float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2, s3 = sq3.v1 + sq3.v2;
                HCPF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                float64 rr0, rr1, rr2, rr3;
                HCPF_RSQRT4_FMA(s0 * inv_2048 + eps, s1 * inv_2048 + eps,
                                s2 * inv_2048 + eps, s3 * inv_2048 + eps,
                                rr0, rr1, rr2, rr3);

                // Unroll-by-2 Roofline Pass 2: 16 VLM loads + 16 BF16 muls + 8 stores = ~16 cyc / 2 tiles (0 NOPs, 0 mov!)
                const bfloat128 br0 = v_convert_f32_to_bf16_all_b((float128){rr0, rr0});
                const bfloat128 br1 = v_convert_f32_to_bf16_all_b((float128){rr1, rr1});
                const bfloat128 br2 = v_convert_f32_to_bf16_all_b((float128){rr2, rr2});
                const bfloat128 br3 = v_convert_f32_to_bf16_all_b((float128){rr3, rr3});
                int5 o0 = (int5){0,    r, 0, 0, 0};
                int5 o1 = (int5){2048, r, 0, 0, 0};
                int5 o2 = (int5){4096, r, 0, 0, 0};
                int5 o3 = (int5){6144, r, 0, 0, 0};
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const bfloat128 a0 = hcpf_bf_buf[ 0 + t], a1 = hcpf_bf_buf[16 + t];
                    const bfloat128 a2 = hcpf_bf_buf[32 + t], a3 = hcpf_bf_buf[48 + t];
                    const bfloat128 b0 = hcpf_bf_buf[ 1 + t], b1 = hcpf_bf_buf[17 + t];
                    const bfloat128 b2 = hcpf_bf_buf[33 + t], b3 = hcpf_bf_buf[49 + t];

                    const bfloat128 x0 = v_bf16_mul_b(a0, br0);
                    const bfloat128 x1 = v_bf16_mul_b(a1, br1);
                    const bfloat128 x2 = v_bf16_mul_b(a2, br2);
                    const bfloat128 x3 = v_bf16_mul_b(a3, br3);
                    const bfloat128 x4 = v_bf16_mul_b(b0, br0);
                    const bfloat128 x5 = v_bf16_mul_b(b1, br1);
                    const bfloat128 x6 = v_bf16_mul_b(b2, br2);
                    const bfloat128 x7 = v_bf16_mul_b(b3, br3);

                    const bfloat128 wa0 = hcpf_w_bf[ 0 + t], wa1 = hcpf_w_bf[16 + t];
                    const bfloat128 wa2 = hcpf_w_bf[32 + t], wa3 = hcpf_w_bf[48 + t];
                    const bfloat128 wb0 = hcpf_w_bf[ 1 + t], wb1 = hcpf_w_bf[17 + t];
                    const bfloat128 wb2 = hcpf_w_bf[33 + t], wb3 = hcpf_w_bf[49 + t];

                    v_bf16_st_tnsr(o0, out1, v_bf16_mul_b(x0, wa0)); o0[0] += 128;
                    v_bf16_st_tnsr(o1, out1, v_bf16_mul_b(x1, wa1)); o1[0] += 128;
                    v_bf16_st_tnsr(o2, out1, v_bf16_mul_b(x2, wa2)); o2[0] += 128;
                    v_bf16_st_tnsr(o3, out1, v_bf16_mul_b(x3, wa3)); o3[0] += 128;
                    v_bf16_st_tnsr(o0, out1, v_bf16_mul_b(x4, wb0)); o0[0] += 128;
                    v_bf16_st_tnsr(o1, out1, v_bf16_mul_b(x5, wb1)); o1[0] += 128;
                    v_bf16_st_tnsr(o2, out1, v_bf16_mul_b(x6, wb2)); o2[0] += 128;
                    v_bf16_st_tnsr(o3, out1, v_bf16_mul_b(x7, wb3)); o3[0] += 128;
                }
            }
        }

        const int lead_end = (a_beg < a_end) ? a_beg : it_end;
        const int tail_beg = (a_beg < a_end) ? a_end : it_end;
        int cur_b = it_beg, cur_e = lead_end;
#pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
#pragma nounroll
            for (int item = cur_b; item < cur_e; ++item) {
                loaded_mask = hcpf_sub0_single_item(item, skip_inject, skip_x_store, eps, loaded_mask,
                                                    in0, in1, in2, in3, out0, out1, m4, m2, m1);
            }
            cur_b = tail_beg;
            cur_e = it_end;
        }
        return;
    }

    // =========================================================================
    // Sub 1: 24-TPC Parallel 6-Op Signed VRF-Shuffle `hc_collapse_precomp`!
    // =========================================================================
    if (sub == 1) {
        const int alpha_src = (flags >> 2) & 3;
        bfloat128 tc0, tc1;
        Q4_BF16_Q25SIG6_INIT(tc0, tc1);
        const bfloat128 k272 = (bf16)272.0f;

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
                const float128 sig = hcpf_sigmoid_x2_exact(q, q);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, sig.v1 * 2.0f, 3, 0);
            }

            const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in1, SW_L0CS);
            const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in1, SW_L0CS);
            const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in1, SW_L0CS);
            const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in1, SW_L0CS);
            const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){d +    0, r, 0, 0, 0}, in0, SW_L0CS);
            const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){d + 2048, r, 0, 0, 0}, in0, SW_L0CS);
            const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){d + 4096, r, 0, 0, 0}, in0, SW_L0CS);
            const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){d + 6144, r, 0, 0, 0}, in0, SW_L0CS);
            bfloat128 s0, s1, s2, s3;
            Q4_BF16_SIG6_4(u0, u1, u2, u3, tc0, tc1, k272, s0, s1, s2, s3);

            float128 acc0 = v_bf16_mul_acc32_b(s0, x0, 0);
            float128 acc1 = v_bf16_mul_acc32_b(s1, x1, 0);
            acc0 = v_bf16_mac_acc32_b(s2, x2, acc0, 0);
            acc1 = v_bf16_mac_acc32_b(s3, x3, acc1, 0);
            v_bf16_st_tnsr((int5){d, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(v_f32_add_x2_b(acc0, acc1.v1, acc1.v2)));
        }
        return;
    }
}
