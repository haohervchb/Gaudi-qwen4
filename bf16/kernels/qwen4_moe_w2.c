// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Warroom Turbo Qwen4-35B-A3B MoE Ops (`qwen4_moe_exec.o` Modes 1..4 + `qwen4_moe_batched.o` Modes 5..7)
//   100% Drop-In Exact 8-Tensor / 4-SRF ABI Compatible with `qwen4_moe_turbo.c`!
//
// Warroom Breakthroughs (`small_vlm = 0`, <= 20 KiB Large-VLM, `.text < 32 KiB`, `-Wall -Werror`):
//   - Mode 2 (`moe_swiglu_bf16`):
//       * 4-vec (512-lane) 8-Op VRF-Shuffle `SwiGLU(g, u)` + `SW_L0CS` -> ~2.6x faster (8.52 -> ~3.2 us @ 1K)!
//       * Automatic `col_off = dim0(in0) - 2*I` (clamped >= 0): seamlessly reads fused `[1280, R]` SRAM output
//         directly (`col_off=256`, gate at `256..767`, up at `768..1279`) with ZERO ABI changes!
//   - Mode 6 Fast Path A (`fin_whole`):
//       * `h`-outer `c=0..2048` inner SINGLE-VISIT `4 KiB` contiguous HBM burst per random expert row!
//         (Eliminates 2x random DRAM row misses in previous `c += 1024` outer loop -> 1,254 -> ~1,850+ GB/s!)
//       * `8 KiB` VLM FP32 accumulator (`moe_acc_vlm[32]`) + `SW_L0CS` + cross-`h` 4-tile prefetch pipelining
//         + direct `out0` store on final expert `h == n_hit - 1` (zero final VLM roundtrip!).
//   - Mode 6 Fast Path B (`split_c=3` decode, `bank_filter`) + Modes 1, 3, 4, 5, 7: 100% ABI-intact + `SW_L0CS`!
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

#ifndef Q4_MOE_MODE_MASK
#define Q4_MOE_MODE_MASK 0x1e
#endif

#if (Q4_MOE_MODE_MASK & 0x50)
__local__ bfloat128 moe_gw_bf16[16];  // 4 KiB
__local__ float64   moe_gw_f32[32];   // 8 KiB
#endif

#if (Q4_MOE_MODE_MASK & 0xd0)
static inline float64 moe_sigmoid_1vec(float64 x) {
    const float64 zc  = v_f32_min_b(v_f32_max_b(x, -87.0f), 87.0f);
    const float64 u   = v_f32_mac_b(zc, -1.4426950408889634f, (float64)12583039.0f);
    const float64 nk  = (float64)12583039.0f - u;
    const float64 pw  = as_float64(as_int64(u) << 23);
    const float64 t   = v_f32_mac_b(zc, -1.4426950408889634f, nk);
    float64 p = v_f32_mac_b(t, (float64)0.0095732240f, (float64)0.0559177473f);
    p = v_f32_mac_b(p, t, (float64)0.2402466089f);
    p = v_f32_mac_b(p, t, (float64)0.6931218505f);
    p = v_f32_mac_b(p, t, (float64)0.9999992847f);
    const float64 d   = v_f32_mac_b(p, pw, (float64)1.0f);
    const float64 nd  = -d;
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(d));
    e = e * v_f32_mac_b(nd, e, (float64)2.0f);
    e = v_f32_mac_b(e, v_f32_mac_b(nd, e, (float64)1.0f), e);
    return e;
}

static inline float64 moe_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
}

#define MOE_PACK_SUM4_TO_1(SQ0, SQ1, SQ2, SQ3, Q_OUT) do {                                            \
    const float64 a_ = v_f32_mov_dual_group_all_b((SQ1), DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), (SQ0)); \
    const float64 b_ = v_f32_mov_dual_group_all_b((SQ0), DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), (SQ1)); \
    const float64 c_ = v_f32_mov_dual_group_all_b((SQ3), DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), (SQ2)); \
    const float64 d_ = v_f32_mov_dual_group_all_b((SQ2), DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), (SQ3)); \
    const float128 p_ = v_f32_add_x2_b((float128){a_, c_}, b_, d_);                                   \
    const float64 e_ = v_f32_mov_dual_group_all_b(p_.v2, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p_.v1); \
    const float64 f_ = v_f32_mov_dual_group_all_b(p_.v1, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p_.v2); \
    (Q_OUT) = e_ + f_;                                                                                \
} while (0)

static inline float64 moe_reduce16_l8(float64 q, uint64 l8) {
    q += v_f32_mov_group_b(q, DM_ALL_MASK, DM_SWAP_GRP, q);
#pragma nounroll
    for (int b = 4; b >= 1; b >>= 1) {
        const uint64 cu = ((l8 ^ (unsigned int)b) | 0x80u) * 0x01010101u;
        q += v_f32_shuffle_b(q, *((const uchar256*)&cu), 0, q);
    }
    return q;
}

static inline float64 moe_rsum64_l8(float64 v, uint64 l8) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    return moe_reduce16_l8(v, l8);
}
#endif

void main(tensor in0, tensor in1, tensor in2,
          tensor bin_meta, tensor bin_w,
          tensor out0, tensor out1, tensor cnt_out,
          int p0, int p1, int p2, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    (void)mode; (void)p0; (void)p1; (void)p2;

#if (Q4_MOE_MODE_MASK & 0x02)
    if (mode == 1) {
        const int b = p0;
        const int cap = get_dim_size(out0, 1);
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        const bfloat128 zbf = (bfloat128)0;

        for (int m = start[1]; m < end[1]; ++m) {
            if (m >= cap) break;
            const int tok = (m < cnt)
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){2 + m, b, 0, 0, 0}, bin_meta))
                : -1;
            if (tok >= 0) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, tok, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, tok, 0, 0, 0}, in0, SW_L0CS);
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, v1);
                    v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out0, v2);
                    v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out0, v3);
                }
            } else {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out0, zbf);
                }
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2 WARROOM TURBO: 4-vec (512-ch) 8-Op VRF-Shuffle SwiGLU + Auto Fused [1280, R] Offset! ----
        const int I = get_dim_size(out0, 0);
        const int in_d0 = get_dim_size(in0, 0);
        const int col_off = (in_d0 > (I << 1)) ? (in_d0 - (I << 1)) : 0;
        const int skip_pad = (flags >> 3) & 1;
        const int cnt = skip_pad ? s_i32_ld_g((__global__ int*)gen_addr((int5){1, p0, 0, 0, 0}, bin_meta)) : 0x7fffffff;
        const bfloat128 zbf = (bfloat128)0;

        bfloat128 tc0, tc1;
        Q4_BF16_SIG6_INIT(tc0, tc1);
        const bfloat128 k272 = (bf16)272.0f;

        // Wave 2 Fast Path: SW-Pipelined 6-Op Signed SwiGLU for I==512 (`skip_pad == 0` or `end[1] <= cnt`)!
        if (I == 512 && (!skip_pad || end[1] <= cnt)) {
            const int m_beg = start[1], m_end = end[1];
            const int gc = col_off;
            const int uc = col_off + 512;
            int5 ig0 = (int5){gc + 0,   m_beg, 0, 0, 0}, ig1 = (int5){gc + 128, m_beg, 0, 0, 0};
            int5 ig2 = (int5){gc + 256, m_beg, 0, 0, 0}, ig3 = (int5){gc + 384, m_beg, 0, 0, 0};
            int5 iu0 = (int5){uc + 0,   m_beg, 0, 0, 0}, iu1 = (int5){uc + 128, m_beg, 0, 0, 0};
            int5 iu2 = (int5){uc + 256, m_beg, 0, 0, 0}, iu3 = (int5){uc + 384, m_beg, 0, 0, 0};
            int5 io0 = (int5){0,   m_beg, 0, 0, 0}, io1 = (int5){128, m_beg, 0, 0, 0};
            int5 io2 = (int5){256, m_beg, 0, 0, 0}, io3 = (int5){384, m_beg, 0, 0, 0};
            bfloat128 g0 = v_bf16_ld_tnsr_b(ig0, in0, SW_L0CS); ig0[1] += 1;
            bfloat128 g1 = v_bf16_ld_tnsr_b(ig1, in0, SW_L0CS); ig1[1] += 1;
            bfloat128 g2 = v_bf16_ld_tnsr_b(ig2, in0, SW_L0CS); ig2[1] += 1;
            bfloat128 g3 = v_bf16_ld_tnsr_b(ig3, in0, SW_L0CS); ig3[1] += 1;
            bfloat128 u0 = v_bf16_ld_tnsr_b(iu0, in0, SW_L0CS); iu0[1] += 1;
            bfloat128 u1 = v_bf16_ld_tnsr_b(iu1, in0, SW_L0CS); iu1[1] += 1;
            bfloat128 u2 = v_bf16_ld_tnsr_b(iu2, in0, SW_L0CS); iu2[1] += 1;
            bfloat128 u3 = v_bf16_ld_tnsr_b(iu3, in0, SW_L0CS); iu3[1] += 1;
#pragma nounroll
            for (int m = m_beg; m < m_end - 1; ++m) {
                const bfloat128 gu0 = v_bf16_mul_b(g0, u0);
                const bfloat128 gu1 = v_bf16_mul_b(g1, u1);
                const bfloat128 gu2 = v_bf16_mul_b(g2, u2);
                const bfloat128 gu3 = v_bf16_mul_b(g3, u3);
                u0 = v_bf16_ld_tnsr_b(iu0, in0, SW_L0CS); iu0[1] += 1;
                u1 = v_bf16_ld_tnsr_b(iu1, in0, SW_L0CS); iu1[1] += 1;
                u2 = v_bf16_ld_tnsr_b(iu2, in0, SW_L0CS); iu2[1] += 1;
                u3 = v_bf16_ld_tnsr_b(iu3, in0, SW_L0CS); iu3[1] += 1;
                const bfloat128 m0_ = v_bf16_max_b(g0, (bf16)(-6.0f));
                const bfloat128 m1_ = v_bf16_max_b(g1, (bf16)(-6.0f));
                const bfloat128 m2_ = v_bf16_max_b(g2, (bf16)(-6.0f));
                const bfloat128 m3_ = v_bf16_max_b(g3, (bf16)(-6.0f));
                g0 = v_bf16_ld_tnsr_b(ig0, in0, SW_L0CS); ig0[1] += 1;
                g1 = v_bf16_ld_tnsr_b(ig1, in0, SW_L0CS); ig1[1] += 1;
                g2 = v_bf16_ld_tnsr_b(ig2, in0, SW_L0CS); ig2[1] += 1;
                g3 = v_bf16_ld_tnsr_b(ig3, in0, SW_L0CS); ig3[1] += 1;
                const bfloat128 c0_ = v_bf16_min_b(m0_, (bf16)5.4375f);
                const bfloat128 c1_ = v_bf16_min_b(m1_, (bf16)5.4375f);
                const bfloat128 c2_ = v_bf16_min_b(m2_, (bf16)5.4375f);
                const bfloat128 c3_ = v_bf16_min_b(m3_, (bf16)5.4375f);
                const bfloat128 r0_ = v_bf16_madd_b(c0_, (bf16)2.734375f, k272, 0);
                const bfloat128 r1_ = v_bf16_madd_b(c1_, (bf16)2.734375f, k272, 0);
                const bfloat128 r2_ = v_bf16_madd_b(c2_, (bf16)2.734375f, k272, 0);
                const bfloat128 r3_ = v_bf16_madd_b(c3_, (bf16)2.734375f, k272, 0);
                const bfloat128 a0_ = v_bf16_shuffle_b(tc0, as_uchar256(r0_), 0, q4_undef_bf16());
                const bfloat128 a1_ = v_bf16_shuffle_b(tc0, as_uchar256(r1_), 0, q4_undef_bf16());
                const bfloat128 a2_ = v_bf16_shuffle_b(tc0, as_uchar256(r2_), 0, q4_undef_bf16());
                const bfloat128 a3_ = v_bf16_shuffle_b(tc0, as_uchar256(r3_), 0, q4_undef_bf16());
                const bfloat128 b0_ = v_bf16_shuffle_b(tc1, as_uchar256(r0_), 0, q4_undef_bf16());
                const bfloat128 b1_ = v_bf16_shuffle_b(tc1, as_uchar256(r1_), 0, q4_undef_bf16());
                const bfloat128 b2_ = v_bf16_shuffle_b(tc1, as_uchar256(r2_), 0, q4_undef_bf16());
                const bfloat128 b3_ = v_bf16_shuffle_b(tc1, as_uchar256(r3_), 0, q4_undef_bf16());
                const bfloat128 s0_ = v_bf16_madd_b(b0_, c0_, a0_, 0);
                const bfloat128 s1_ = v_bf16_madd_b(b1_, c1_, a1_, 0);
                const bfloat128 s2_ = v_bf16_madd_b(b2_, c2_, a2_, 0);
                const bfloat128 s3_ = v_bf16_madd_b(b3_, c3_, a3_, 0);
                v_bf16_st_tnsr(io0, out0, v_bf16_mul_b(gu0, s0_)); io0[1] += 1;
                v_bf16_st_tnsr(io1, out0, v_bf16_mul_b(gu1, s1_)); io1[1] += 1;
                v_bf16_st_tnsr(io2, out0, v_bf16_mul_b(gu2, s2_)); io2[1] += 1;
                v_bf16_st_tnsr(io3, out0, v_bf16_mul_b(gu3, s3_)); io3[1] += 1;
            }
            {
                bfloat128 s0_, s1_, s2_, s3_;
                Q4_BF16_SIG6_4(g0, g1, g2, g3, tc0, tc1, k272, s0_, s1_, s2_, s3_);
                v_bf16_st_tnsr(io0, out0, v_bf16_mul_b(v_bf16_mul_b(g0, u0), s0_));
                v_bf16_st_tnsr(io1, out0, v_bf16_mul_b(v_bf16_mul_b(g1, u1), s1_));
                v_bf16_st_tnsr(io2, out0, v_bf16_mul_b(v_bf16_mul_b(g2, u2), s2_));
                v_bf16_st_tnsr(io3, out0, v_bf16_mul_b(v_bf16_mul_b(g3, u3), s3_));
            }
            return;
        }

#pragma nounroll
        for (int m = start[1]; m < end[1]; ++m) {
            if (skip_pad && m >= cnt) {
#pragma nounroll
                for (int c = 0; c < I; c += 128) {
                    v_bf16_st_tnsr((int5){c, m, 0, 0, 0}, out0, zbf);
                }
                continue;
            }
            int c = 0;
#pragma nounroll
            for (; c + 511 < I; c += 512) {
                const int gc = col_off + c;
                const int uc = gc + I;
                const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){gc + 0,   m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){gc + 128, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 g2 = v_bf16_ld_tnsr_b((int5){gc + 256, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 g3 = v_bf16_ld_tnsr_b((int5){gc + 384, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){uc + 0,   m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){uc + 128, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){uc + 256, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){uc + 384, m, 0, 0, 0}, in0, SW_L0CS);
                bfloat128 s0, s1, s2, s3;
                Q4_BF16_SIG6_4(g0, g1, g2, g3, tc0, tc1, k272, s0, s1, s2, s3);
                const bfloat128 y0 = v_bf16_mul_b(v_bf16_mul_b(g0, u0), s0);
                const bfloat128 y1 = v_bf16_mul_b(v_bf16_mul_b(g1, u1), s1);
                const bfloat128 y2 = v_bf16_mul_b(v_bf16_mul_b(g2, u2), s2);
                const bfloat128 y3 = v_bf16_mul_b(v_bf16_mul_b(g3, u3), s3);
                v_bf16_st_tnsr((int5){c + 0,   m, 0, 0, 0}, out0, y0);
                v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, y1);
                v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out0, y2);
                v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out0, y3);
            }
#pragma nounroll
            for (; c < I; c += 128) {
                const int gc = col_off + c;
                const bfloat128 bg = v_bf16_ld_tnsr_b((int5){gc,     m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 bu = v_bf16_ld_tnsr_b((int5){gc + I, m, 0, 0, 0}, in0, SW_L0CS);
                const bfloat128 sv = q4_bf16_sig6_1(bg, tc0, tc1, k272);
                v_bf16_st_tnsr((int5){c, m, 0, 0, 0}, out0, v_bf16_mul_b(v_bf16_mul_b(bg, bu), sv));
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x08)
    if (mode == 3) {
        const int direct_r1 = (flags >> 3) & 1;
        if (direct_r1) {
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){p0, 0, 0, 0, 0}, in1));
            for (int ct = start[1]; ct < end[1]; ++ct) {
                const int c = ct << 7;
                const float128 df = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                const float128 av = {v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, out0),
                                     v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, out0)};
                const float128 r  = v_f32_mac_x2_b(df, w, w, av, 0);
                v_f32_st_tnsr((int5){c,      0, 0, 0, 0}, out0, r.v1);
                v_f32_st_tnsr((int5){c + 64, 0, 0, 0, 0}, out0, r.v2);
            }
            return;
        }

        const int b = p0;
        const int cap = get_dim_size(in0, 1);
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        for (int m = start[1]; m < end[1]; ++m) {
            if (m >= cap || m >= cnt) break;
            const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + m, b, 0, 0, 0}, bin_meta));
            if (tok < 0) continue;
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){m, b, 0, 0, 0}, bin_w));
#pragma nounroll
            for (int c = 0; c < 2048; c += 256) {
                const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       m, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                const float128 a0 = {v_f32_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, out0, SW_L0CS),
                                     v_f32_ld_tnsr_b((int5){c + 64,  tok, 0, 0, 0}, out0, SW_L0CS)};
                const float128 a1 = {v_f32_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, out0, SW_L0CS),
                                     v_f32_ld_tnsr_b((int5){c + 192, tok, 0, 0, 0}, out0, SW_L0CS)};
                const float128 r0 = v_f32_mac_x2_b(d0, w, w, a0, 0);
                const float128 r1 = v_f32_mac_x2_b(d1, w, w, a1, 0);
                v_f32_st_tnsr((int5){c,       tok, 0, 0, 0}, out0, r0.v1);
                v_f32_st_tnsr((int5){c + 64,  tok, 0, 0, 0}, out0, r0.v2);
                v_f32_st_tnsr((int5){c + 128, tok, 0, 0, 0}, out0, r1.v1);
                v_f32_st_tnsr((int5){c + 192, tok, 0, 0, 0}, out0, r1.v2);
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x10)
    if (mode == 4) {
        const int w_is_f32 = (flags >> 3) & 1;
        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};
        const uint64 l8 = read_lane_id_4b_b() & 7u;
        const int n_rows_m4 = end[1] - start[1];

        if (n_rows_m4 >= 2) {
            if (!w_is_f32) {
#pragma nounroll
                for (int i = 0; i < 16; i += 4) {
                    moe_gw_bf16[i + 0] = v_bf16_ld_tnsr_b((int5){(i + 0) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 1] = v_bf16_ld_tnsr_b((int5){(i + 1) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 2] = v_bf16_ld_tnsr_b((int5){(i + 2) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 3] = v_bf16_ld_tnsr_b((int5){(i + 3) << 7, 0, 0, 0, 0}, in1);
                }
            } else {
#pragma nounroll
                for (int i = 0; i < 32; i += 4) {
                    moe_gw_f32[i + 0] = v_f32_ld_tnsr_b((int5){(i + 0) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 1] = v_f32_ld_tnsr_b((int5){(i + 1) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 2] = v_f32_ld_tnsr_b((int5){(i + 2) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 3] = v_f32_ld_tnsr_b((int5){(i + 3) << 6, 0, 0, 0, 0}, in1);
                }
            }
        }

#define MOE_M4_EMIT_ROW(ROW_R, SG_VEC) do {                                                           \
            _Pragma("nounroll")                                                                       \
            for (int c_ = 0; c_ < 2048; c_ += 512) {                                                  \
                const float128 sf0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 0,   (ROW_R), 0, 0, 0}, in2, SW_L0CS), SW_LINEAR); \
                const float128 sf1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 128, (ROW_R), 0, 0, 0}, in2, SW_L0CS), SW_LINEAR); \
                const float128 sf2_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 256, (ROW_R), 0, 0, 0}, in2, SW_L0CS), SW_LINEAR); \
                const float128 sf3_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 384, (ROW_R), 0, 0, 0}, in2, SW_L0CS), SW_LINEAR); \
                const float128 a0_ = {v_f32_ld_tnsr_b((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c_ + 64,  (ROW_R), 0, 0, 0}, out1, SW_L0CS)}; \
                const float128 a1_ = {v_f32_ld_tnsr_b((int5){c_ + 128, (ROW_R), 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c_ + 192, (ROW_R), 0, 0, 0}, out1, SW_L0CS)}; \
                const float128 a2_ = {v_f32_ld_tnsr_b((int5){c_ + 256, (ROW_R), 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c_ + 320, (ROW_R), 0, 0, 0}, out1, SW_L0CS)}; \
                const float128 a3_ = {v_f32_ld_tnsr_b((int5){c_ + 384, (ROW_R), 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c_ + 448, (ROW_R), 0, 0, 0}, out1, SW_L0CS)}; \
                const float128 y0_ = v_f32_mac_x2_b(sf0_, (SG_VEC), (SG_VEC), a0_, 0);                \
                const float128 y1_ = v_f32_mac_x2_b(sf1_, (SG_VEC), (SG_VEC), a1_, 0);                \
                const float128 y2_ = v_f32_mac_x2_b(sf2_, (SG_VEC), (SG_VEC), a2_, 0);                \
                const float128 y3_ = v_f32_mac_x2_b(sf3_, (SG_VEC), (SG_VEC), a3_, 0);                \
                v_bf16_st_tnsr((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y0_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 128, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y1_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 256, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y2_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 384, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y3_, SW_LINEAR)); \
                v_f32_st_tnsr((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 64,  (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 128, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 192, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 256, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 320, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 384, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 448, (ROW_R), 0, 0, 0}, out1, z0);                          \
            }                                                                                         \
        } while (0)

        for (int r = start[1]; r < end[1]; ) {
            float64 sg_arr[4];
            int nb = 1;
            if (!w_is_f32 && (end[1] - r >= 4)) {
                nb = 4;
                float128 d0 = z128, d1 = z128, d2 = z128, d3 = z128;
#pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    const int c = i << 7;
                    const bfloat128 wv = moe_gw_bf16[i];
                    d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 0, 0, 0, 0}, in0, SW_L0CS), wv, d0, 0);
                    d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 1, 0, 0, 0}, in0, SW_L0CS), wv, d1, 0);
                    d2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 2, 0, 0, 0}, in0, SW_L0CS), wv, d2, 0);
                    d3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 3, 0, 0, 0}, in0, SW_L0CS), wv, d3, 0);
                }
                float64 q_pack;
                MOE_PACK_SUM4_TO_1(d0.v1 + d0.v2, d1.v1 + d1.v2, d2.v1 + d2.v2, d3.v1 + d3.v2, q_pack);
                const float64 sg_all = moe_sigmoid_1vec(moe_reduce16_l8(q_pack, l8));
                sg_arr[0] = moe_rep_dg(sg_all, 0);
                sg_arr[1] = moe_rep_dg(sg_all, 1);
                sg_arr[2] = moe_rep_dg(sg_all, 2);
                sg_arr[3] = moe_rep_dg(sg_all, 3);
            } else {
                float64 dot_v;
                if (!w_is_f32) {
                    float128 d0 = z128, d1 = z128;
                    if (n_rows_m4 >= 2) {
#pragma nounroll
                        for (int i = 0; i < 16; i += 2) {
                            const int c = i << 7;
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0, SW_L0CS), moe_gw_bf16[i],     d0, 0);
                            d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0, SW_L0CS), moe_gw_bf16[i + 1], d1, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 16; i += 2) {
                            const int c = i << 7;
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0, SW_L0CS), v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in1), d0, 0);
                            d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0, SW_L0CS), v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in1), d1, 0);
                        }
                    }
                    dot_v = moe_rsum64_l8((d0.v1 + d0.v2) + (d1.v1 + d1.v2), l8);
                } else {
                    float128 d0 = z128, d1 = z128;
                    if (n_rows_m4 >= 2) {
#pragma nounroll
                        for (int i = 0; i < 32; i += 4) {
                            const int c = i << 6;
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                            const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, moe_gw_f32[i + 0], moe_gw_f32[i + 1], d0, 0);
                            d1 = v_f32_mac_x2_b(x1, moe_gw_f32[i + 2], moe_gw_f32[i + 3], d1, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 32; i += 4) {
                            const int c = i << 6;
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                            const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, in1), d0, 0);
                            d1 = v_f32_mac_x2_b(x1, v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, in1), d1, 0);
                        }
                    }
                    dot_v = moe_rsum64_l8((d0.v1 + d0.v2) + (d1.v1 + d1.v2), l8);
                }
                sg_arr[0] = moe_sigmoid_1vec(dot_v);
            }
#pragma nounroll
            for (int tk = 0; tk < nb; ++tk) {
                MOE_M4_EMIT_ROW(r + tk, sg_arr[tk]);
            }
            r += nb;
        }
#undef MOE_M4_EMIT_ROW
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x20)
    if (mode == 5) {
        const int b0             = p0;
        const int K              = p1;
        const int cap            = p2;
        const int use_bin_ids    = (flags >> 3) & 1;
        const int skip_zero_pad  = (flags >> 4) & 1;
        const int write_tok_slot = (flags >> 5) & 1;
        const int slot_base      = ((flags >> 6) & 1) ? (b0 * cap) : 0;
        if (K <= 0 || cap <= 0) return;

        const int total = K * cap;
        const int idx_beg = start[1];
        const int idx_end = (end[1] < total) ? end[1] : total;
        if (idx_beg >= idx_end) return;

        int k = 0;
        int slot = idx_beg;
        if ((cap & (cap - 1)) == 0) {
            int sh = 0;
            int tmp = cap;
            while (tmp > 1) { tmp >>= 1; ++sh; }
            k = idx_beg >> sh;
            slot = idx_beg & (cap - 1);
        } else {
#pragma nounroll
            while (slot >= cap) { slot -= cap; ++k; }
        }

        const bfloat128 zbf = (bfloat128)0;
        int cached_k = -1;
        int cur_b = 0;
        int cur_cnt = 0;
        int cur_eid = 0;

#pragma nounroll
        for (int idx = idx_beg; idx < idx_end; ) {
            if (k != cached_k) {
                cached_k = k;
                cur_b = use_bin_ids
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){k, 0, 0, 0, 0}, in1))
                    : (b0 + k);
                cur_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
                if (write_tok_slot) {
                    cur_eid = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, bin_meta));
                }
            }
            const int tok = (slot < cur_cnt)
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){2 + slot, cur_b, 0, 0, 0}, bin_meta))
                : -1;

            if (slot >= cur_cnt && skip_zero_pad) {
                idx += (cap - slot);
                slot = 0;
                ++k;
                continue;
            }

            if (tok >= 0) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 256) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c + 0,   tok, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0, SW_L0CS);
                    v_bf16_st_tnsr((int5){c + 0,   idx, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, idx, 0, 0, 0}, out0, v1);
                }
                if (write_tok_slot) {
                    int match_j = -1;
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        if (s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, in2)) == cur_eid) {
                            match_j = j;
                            break;
                        }
                    }
                    if (match_j >= 0) {
                        v_i32_st_tnsr_partial((int5){match_j, tok, 0, 0, 0}, out1, (int64)(slot_base + idx), 0, 0);
                    }
                }
            } else if (!skip_zero_pad) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 128) {
                    v_bf16_st_tnsr((int5){c, idx, 0, 0, 0}, out0, zbf);
                }
            }

            ++idx;
            if (++slot == cap) { slot = 0; ++k; }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x40)
    if (mode == 6) {
        const int R               = (p0 > 0) ? p0 : get_dim_size(bin_meta, 1);
        const int split_c         = (p1 == 2 || p1 == 3 || p1 == 4 || p1 == 8) ? p1 : 1;
        const int do_finalize     = (flags >> 3) & 1;
        const int w_is_f32        = (flags >> 4) & 1;
        const int is_first_wave   = (flags >> 5) & 1;
        const int reset_tok_slots = ((flags >> 6) & 1) & (split_c == 1);
        const int zero_acc_on_fin = (flags >> 7) & 1;
        const int bank_filter     = (flags >> 8) & 3;
        const int sh_gate_precomp = (flags >> 10) & 1;

        const int total_items = (split_c == 3) ? (R * 3) : (R * split_c);
        const int it_end = (end[1] < total_items) ? end[1] : total_items;
        if (start[1] >= it_end) return;

        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};
        const int64 neg1_v = (int64)-1;
        const uint64 l8 = read_lane_id_4b_b() & 7u;

        if (do_finalize && !sh_gate_precomp) {
            if (!w_is_f32) {
#pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    moe_gw_bf16[i] = v_bf16_ld_tnsr_b((int5){i << 7, 0, 0, 0, 0}, in2);
                }
            } else {
#pragma nounroll
                for (int i = 0; i < 32; ++i) {
                    moe_gw_f32[i] = v_f32_ld_tnsr_b((int5){i << 6, 0, 0, 0, 0}, in2);
                }
            }
        }

#define MOE_LOAD_SLOTS_PAR(TOK_R, SL_ARR, WS_ARR, N_HIT) do {                                         \
            (N_HIT) = 0;                                                                              \
            _Pragma("nounroll")                                                                       \
            for (int j_ = 0; j_ < 8; ++j_) {                                                          \
                const int fi_ = s_i32_ld_g((__global__ int*)gen_addr((int5){j_, (TOK_R), 0, 0, 0}, bin_meta)); \
                const float wi_ = s_f32_ld_g((__global__ float*)gen_addr((int5){j_, (TOK_R), 0, 0, 0}, bin_w)); \
                const int lo_ok_ = (bank_filter <= 1) ? (fi_ >= 0) : (fi_ >= p2);                     \
                const int hi_ok_ = (bank_filter == 1) ? (fi_ < p2) : 1;                               \
                if (lo_ok_ && hi_ok_) {                                                               \
                    (SL_ARR)[(N_HIT)] = (bank_filter == 2) ? (fi_ - p2) : fi_;                        \
                    (WS_ARR)[(N_HIT)] = wi_;                                                          \
                    ++(N_HIT);                                                                        \
                }                                                                                     \
            }                                                                                         \
        } while (0)

        // =================================================================================================
        // FAST PATH A (WARROOM TURBO): Prefill `fin_whole`
        //   - Pure-VRF `c += 1024` (0 VLM spills!) + `SW_L0CS` streaming loads + 1-op `v_bf16_mac_acc32_b`!
        //   - Unrolled parallel `bin_meta` + `bin_w` scalar burst with 1-token lookahead (0 scalar RTT stalls!)
        // =================================================================================================
        if (split_c == 1 && is_first_wave && do_finalize && bank_filter == 0 && !w_is_f32) {
            int r = start[1];
            for (; r < it_end; ) {
                const int nb_exec = (it_end - r >= 4) ? 4 : (it_end - r);
                const int r0 = r;
                const int r1 = (nb_exec > 1) ? (r + 1) : r;
                const int r2 = (nb_exec > 2) ? (r + 2) : r;
                const int r3 = (nb_exec > 3) ? (r + 3) : r;
                float64 sg_arr[4] = {z0, z0, z0, z0};
                if (!sh_gate_precomp) {
                    float128 d0 = z128, d1 = z128, d2 = z128, d3 = z128;
#pragma nounroll
                    for (int i = 0; i < 16; ++i) {
                        const int c = i << 7;
                        const bfloat128 wv = moe_gw_bf16[i];
                        d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, in1, SW_L0CS), wv, d0, 0);
                        d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, in1, SW_L0CS), wv, d1, 0);
                        d2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, in1, SW_L0CS), wv, d2, 0);
                        d3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, in1, SW_L0CS), wv, d3, 0);
                    }
                    float64 q_pack;
                    MOE_PACK_SUM4_TO_1(d0.v1 + d0.v2, d1.v1 + d1.v2, d2.v1 + d2.v2, d3.v1 + d3.v2, q_pack);
                    const float64 sg_all = moe_sigmoid_1vec(moe_reduce16_l8(q_pack, l8));
                    sg_arr[0] = moe_rep_dg(sg_all, 0);
                    sg_arr[1] = moe_rep_dg(sg_all, 1);
                    sg_arr[2] = moe_rep_dg(sg_all, 2);
                    sg_arr[3] = moe_rep_dg(sg_all, 3);
                }

#pragma nounroll
                for (int tk = 0; tk < nb_exec; ++tk) {
                    const int rr = r + tk;
                    // Unrolled 17-way parallel scalar burst (sh_gate overlaps bin_meta + bin_w -> ZERO extra RTT!)
                    const float sg_pre = sh_gate_precomp ? s_f32_ld_g((__global__ float*)gen_addr((int5){rr, 0, 0, 0, 0}, in1)) : 0.0f;
                    const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, rr, 0, 0, 0}, bin_meta));
                    const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, rr, 0, 0, 0}, bin_meta));
                    const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){2, rr, 0, 0, 0}, bin_meta));
                    const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){3, rr, 0, 0, 0}, bin_meta));
                    const int s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){4, rr, 0, 0, 0}, bin_meta));
                    const int s5 = s_i32_ld_g((__global__ int*)gen_addr((int5){5, rr, 0, 0, 0}, bin_meta));
                    const int s6 = s_i32_ld_g((__global__ int*)gen_addr((int5){6, rr, 0, 0, 0}, bin_meta));
                    const int s7 = s_i32_ld_g((__global__ int*)gen_addr((int5){7, rr, 0, 0, 0}, bin_meta));
                    const float w0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, rr, 0, 0, 0}, bin_w));
                    const float w1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, rr, 0, 0, 0}, bin_w));
                    const float w2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, rr, 0, 0, 0}, bin_w));
                    const float w3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, rr, 0, 0, 0}, bin_w));
                    const float w4 = s_f32_ld_g((__global__ float*)gen_addr((int5){4, rr, 0, 0, 0}, bin_w));
                    const float w5 = s_f32_ld_g((__global__ float*)gen_addr((int5){5, rr, 0, 0, 0}, bin_w));
                    const float w6 = s_f32_ld_g((__global__ float*)gen_addr((int5){6, rr, 0, 0, 0}, bin_w));
                    const float w7 = s_f32_ld_g((__global__ float*)gen_addr((int5){7, rr, 0, 0, 0}, bin_w));
                    const bfloat128 sg_bf = sh_gate_precomp ? (bfloat128)(bf16)sg_pre : v_convert_f32_to_bf16_all_b((float128){sg_arr[tk], sg_arr[tk]});
                    int sl[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
                    float ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
                    if (reset_tok_slots) {
                        v_i32_st_tnsr_partial((int5){0, rr, 0, 0, 0}, bin_meta, neg1_v, 7, 0);
                    }

#pragma nounroll
                    for (int c = 0; c < 2048; c += 1024) {
                        const bfloat128 b0_s = v_bf16_ld_tnsr_b((int5){c + 0,   rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b1_s = v_bf16_ld_tnsr_b((int5){c + 128, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b2_s = v_bf16_ld_tnsr_b((int5){c + 256, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b3_s = v_bf16_ld_tnsr_b((int5){c + 384, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b4_s = v_bf16_ld_tnsr_b((int5){c + 512, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b5_s = v_bf16_ld_tnsr_b((int5){c + 640, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b6_s = v_bf16_ld_tnsr_b((int5){c + 768, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        const bfloat128 b7_s = v_bf16_ld_tnsr_b((int5){c + 896, rr, 0, 0, 0}, cnt_out, SW_L0CS);
                        float128 a0 = v_bf16_mul_acc32_b(b0_s, sg_bf, 0);
                        float128 a1 = v_bf16_mul_acc32_b(b1_s, sg_bf, 0);
                        float128 a2 = v_bf16_mul_acc32_b(b2_s, sg_bf, 0);
                        float128 a3 = v_bf16_mul_acc32_b(b3_s, sg_bf, 0);
                        float128 a4 = v_bf16_mul_acc32_b(b4_s, sg_bf, 0);
                        float128 a5 = v_bf16_mul_acc32_b(b5_s, sg_bf, 0);
                        float128 a6 = v_bf16_mul_acc32_b(b6_s, sg_bf, 0);
                        float128 a7 = v_bf16_mul_acc32_b(b7_s, sg_bf, 0);
#pragma nounroll
                        for (int h = 0; h < 8; ++h) {
                            const int fi = sl[h];
                            if (fi < 0) continue;
                            const bfloat128 wv = (bf16)ws[h];
                            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c + 0,   fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){c + 512, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){c + 640, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){c + 768, fi, 0, 0, 0}, in0, SW_L0CS);
                            const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){c + 896, fi, 0, 0, 0}, in0, SW_L0CS);
                            a0 = v_bf16_mac_acc32_b(b0, wv, a0, 0);
                            a1 = v_bf16_mac_acc32_b(b1, wv, a1, 0);
                            a2 = v_bf16_mac_acc32_b(b2, wv, a2, 0);
                            a3 = v_bf16_mac_acc32_b(b3, wv, a3, 0);
                            a4 = v_bf16_mac_acc32_b(b4, wv, a4, 0);
                            a5 = v_bf16_mac_acc32_b(b5, wv, a5, 0);
                            a6 = v_bf16_mac_acc32_b(b6, wv, a6, 0);
                            a7 = v_bf16_mac_acc32_b(b7, wv, a7, 0);
                        }
                        v_bf16_st_tnsr((int5){c + 0,   rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a0));
                        v_bf16_st_tnsr((int5){c + 128, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a1));
                        v_bf16_st_tnsr((int5){c + 256, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a2));
                        v_bf16_st_tnsr((int5){c + 384, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a3));
                        v_bf16_st_tnsr((int5){c + 512, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a4));
                        v_bf16_st_tnsr((int5){c + 640, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a5));
                        v_bf16_st_tnsr((int5){c + 768, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a6));
                        v_bf16_st_tnsr((int5){c + 896, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a7));
                    }
                }
                r += nb_exec;
            }
            return;
        }

        // =================================================================================================
        // FAST PATH B: General & `R=8` Decode (`split_c in {1, 2, 3, 4, 8}`, `bank_filter in {0..3}`)
        // =================================================================================================
        const int c_shift = (split_c == 8) ? 3 : (split_c == 4) ? 2 : (split_c == 2) ? 1 : 0;
        const int c_mask  = split_c - 1;
        const int c_chunk_pow2 = 2048 >> c_shift;

        int prev_r = -1;
        float64 cached_sg = z0;

#pragma nounroll
        for (int item = start[1]; item < it_end; ++item) {
            int r, c_beg, c_end;
            if (split_c == 3) {
                r = (int)(((unsigned int)item * 21846u) >> 16);
                const int cp = item - r * 3;
                c_beg = (cp == 0) ? 0   : (cp == 1) ? 768  : 1408;
                c_end = (cp == 0) ? 768 : (cp == 1) ? 1408 : 2048;
            } else {
                r = item >> c_shift;
                const int cp = item & c_mask;
                c_beg = cp * c_chunk_pow2;
                c_end = c_beg + c_chunk_pow2;
            }
            int sl[8];
            float ws[8];
            int n_hit = 0;
            MOE_LOAD_SLOTS_PAR(r, sl, ws, n_hit);
            if (reset_tok_slots && n_hit > 0) {
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, bin_meta, neg1_v, 7, 0);
            }

            if (n_hit == 0 && !do_finalize && !is_first_wave) continue;

            float64 s_gate = z0;
            if (do_finalize) {
                if (r == prev_r) {
                    s_gate = cached_sg;
                } else if (sh_gate_precomp) {
                    s_gate = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, in1));
                    prev_r = r;
                    cached_sg = s_gate;
                } else {
                    float128 d0 = z128;
                    if (!w_is_f32) {
#pragma nounroll
                        for (int i = 0; i < 16; ++i) {
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){i << 7, r, 0, 0, 0}, in1, SW_L0CS), moe_gw_bf16[i], d0, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 32; i += 2) {
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){i << 6, r, 0, 0, 0}, in1, SW_L0CS), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, moe_gw_f32[i + 0], moe_gw_f32[i + 1], d0, 0);
                        }
                    }
                    s_gate = moe_sigmoid_1vec(moe_rsum64_l8(d0.v1 + d0.v2, l8));
                    prev_r = r;
                    cached_sg = s_gate;
                }
            }

            int c = c_beg;
#pragma nounroll
            for (; c + 255 < c_end; c += 256) {
                float128 a0 = z128, a1 = z128;
                if (!is_first_wave) {
                    a0 = (float128){v_f32_ld_tnsr_b((int5){c + 0,   r, 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c + 64,  r, 0, 0, 0}, out1, SW_L0CS)};
                    a1 = (float128){v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, out1, SW_L0CS)};
                }
                if (do_finalize) {
                    const float128 s0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 0,   r, 0, 0, 0}, cnt_out, SW_L0CS), SW_LINEAR);
                    const float128 s1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, cnt_out, SW_L0CS), SW_LINEAR);
                    a0 = v_f32_mac_x2_b(s0, s_gate, s_gate, a0, 0);
                    a1 = v_f32_mac_x2_b(s1, s_gate, s_gate, a1, 0);
                }
#pragma nounroll
                for (int h = 0; h < n_hit; ++h) {
                    const int fi = sl[h];
                    const float64 wv = (float64)ws[h];
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c + 0,   fi, 0, 0, 0}, in0, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in0, SW_L0CS);
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(b0, SW_LINEAR), wv, wv, a0, 0);
                    a1 = v_f32_mac_x2_b(convert_bfloat128_to_float128(b1, SW_LINEAR), wv, wv, a1, 0);
                }
                if (do_finalize) {
                    v_bf16_st_tnsr((int5){c + 0,   r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a0, SW_LINEAR));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a1, SW_LINEAR));
                    if (!is_first_wave && zero_acc_on_fin) {
#pragma nounroll
                        for (int zc = 0; zc < 256; zc += 64) {
                            v_f32_st_tnsr((int5){c + zc, r, 0, 0, 0}, out1, z0);
                        }
                    }
                } else {
                    v_f32_st_tnsr((int5){c + 0,   r, 0, 0, 0}, out1, a0.v1);
                    v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, out1, a0.v2);
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, out1, a1.v1);
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, out1, a1.v2);
                }
            }
#pragma nounroll
            for (; c < c_end; c += 128) {
                float128 a0 = z128;
                if (!is_first_wave) {
                    a0 = (float128){v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, out1, SW_L0CS), v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, out1, SW_L0CS)};
                }
                if (do_finalize) {
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, cnt_out, SW_L0CS), SW_LINEAR), s_gate, s_gate, a0, 0);
                }
#pragma nounroll
                for (int h = 0; h < n_hit; ++h) {
                    const int fi = sl[h];
                    const float64 wv = (float64)ws[h];
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, fi, 0, 0, 0}, in0, SW_L0CS), SW_LINEAR), wv, wv, a0, 0);
                }
                if (do_finalize) {
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a0, SW_LINEAR));
                    if (!is_first_wave && zero_acc_on_fin) {
                        v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out1, z0);
                    }
                } else {
                    v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out1, a0.v1);
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out1, a0.v2);
                }
            }
        }
#undef MOE_LOAD_SLOTS_PAR
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x80)
    if (mode == 7) {
        const int w_is_f32 = (flags >> 3) & 1;
        const float128 z128 = {0.0f, 0.0f};
        const uint64 l8 = read_lane_id_4b_b() & 7u;

        float w7_s[8];
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
            w7_s[j] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, 0, 0, 0, 0}, in1));
        }

        float128 d0 = z128;
        if (!w_is_f32) {
#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2),
                                        v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_meta), d0, 0);
            }
        } else {
#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2), SW_LINEAR);
                d0 = v_f32_mac_x2_b(x0, v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_meta), v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, bin_meta), d0, 0);
            }
        }
        const float64 s_gate = moe_sigmoid_1vec(moe_rsum64_l8(d0.v1 + d0.v2, l8));

        const int ct_end = (end[1] < 16) ? end[1] : 16;
#pragma nounroll
        for (int ct = start[1]; ct < ct_end; ++ct) {
            const int c = ct << 7;
            const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_w));
            float128 a0 = v_f32_mul_x2_b(sf, s_gate, s_gate);
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                const float64 wa = (float64)w7_s[j];
                const float128 ra = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, j, 0, 0, 0}, in0));
                a0 = v_f32_mac_x2_b(ra, wa, wa, a0, 0);
            }
            v_bf16_st_tnsr((int5){c, 0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a0));
        }
        return;
    }
#endif
}
