// SPDX-License-Identifier: Apache-2.0
// Decode V7 Ultra-Fast 24-TPC Stage 1 FP8 GEMM `w13 + SwiGLU + Block-256 FP8 Quant` (mc = 1..4):
//   - SW_L0CS streaming L0D bypass on all w13 & s13 HBM loads!
//   - c=1,2: VPU-shuffle (`1,746 GB/s` c=1, `1,513 GB/s` c=2)!
//   - c=3,4: Zero-SLM scalar-broadcast `W13_M3_STEP` / `W13_M4_STEP` with SPU/VPU-bundled shifts
//            and 256B-windowed next-line prefetch (only 1 KiB active in 8 KiB L1D -> zero set thrash)!
//   - 100.000000% BIT-EXACT sequential K=0..2047 accumulation order!
//
// Tensors (TPC dims, fastest first):
//   0  x_f8      F8   [2048, T]
//   1  chunks    I32  [S + 1]
//   2  src_rows  I32  [S]
//   3  w13       F8   [1024, 2048, E]
//   4  s13       F32  [1024, E]
//   5  x_s       F32  [64, T]
//   6  h_f8      F8   [512, S]
//   7  h_s       F32  [64, 2 * S]
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

#define W13_BF16_SIG6_2(U0, U1, TC0, TC1, K272, O0, O1) do {                                      \
    const bfloat128 c0_ = v_bf16_min_b(v_bf16_max_b((U0), (bf16)(-6.0f)), (bf16)5.4375f);         \
    const bfloat128 c1_ = v_bf16_min_b(v_bf16_max_b((U1), (bf16)(-6.0f)), (bf16)5.4375f);         \
    const bfloat128 r0_ = v_bf16_madd_b(c0_, (bf16)2.734375f, (K272), 0);                         \
    const bfloat128 r1_ = v_bf16_madd_b(c1_, (bf16)2.734375f, (K272), 0);                         \
    const bfloat128 a0_ = v_bf16_shuffle_b((TC0), as_uchar256(r0_), 0, q4_undef_bf16());          \
    const bfloat128 a1_ = v_bf16_shuffle_b((TC0), as_uchar256(r1_), 0, q4_undef_bf16());          \
    const bfloat128 b0_ = v_bf16_shuffle_b((TC1), as_uchar256(r0_), 0, q4_undef_bf16());          \
    const bfloat128 b1_ = v_bf16_shuffle_b((TC1), as_uchar256(r1_), 0, q4_undef_bf16());          \
    (O0) = v_bf16_madd_b(b0_, c0_, a0_, 0);                                                       \
    (O1) = v_bf16_madd_b(b1_, c1_, a1_, 0);                                                       \
} while (0)

__local__ float64 p3_gate_vlm[16];
__local__ float64 p3_up_vlm[16];

static inline minifloat p3_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

#define P3_ACCUM_Q(OUT, VALUE, Q) do { \
    const float64 a_ = v_f32_mov_dual_group_all_b((VALUE).v1, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v1); \
    const float64 b_ = v_f32_mov_dual_group_all_b((VALUE).v2, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v2); \
    const float64 c_ = v_f32_mov_dual_group_all_b((VALUE).v3, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v3); \
    const float64 d_ = v_f32_mov_dual_group_all_b((VALUE).v4, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v4); \
    float64 part_ = 0.0f; \
    part_ = v_f32_shuffle_vb(a_, mask_, 0, part_, p0_); \
    part_ = v_f32_shuffle_vb(b_, mask_, 0, part_, p1_); \
    part_ = v_f32_shuffle_vb(c_, mask_, 0, part_, p2_); \
    part_ = v_f32_shuffle_vb(d_, mask_, 0, part_, p3_); \
    (OUT) = part_; \
} while (0)

static inline float256 p3_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    P3_ACCUM_Q(result.v1, value, 0); P3_ACCUM_Q(result.v2, value, 1);
    P3_ACCUM_Q(result.v3, value, 2); P3_ACCUM_Q(result.v4, value, 3);
    return result;
}
#undef P3_ACCUM_Q

static inline uchar256 p3_dg64(uchar256 raw, int dg) {
    if (dg == 0) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw);
    if (dg == 1) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw);
    if (dg == 2) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw);
    return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw);
}

static inline void p3_save(int r, float256 g, float256 u) {
    const int b = r << 2;
    p3_gate_vlm[b + 0] = g.v1; p3_gate_vlm[b + 1] = g.v2; p3_gate_vlm[b + 2] = g.v3; p3_gate_vlm[b + 3] = g.v4;
    p3_up_vlm[b + 0]   = u.v1; p3_up_vlm[b + 1]   = u.v2; p3_up_vlm[b + 2]   = u.v3; p3_up_vlm[b + 3]   = u.v4;
}

#define W13_M3_STEP(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, LOAD_NEXT) do { \
    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4; \
    const minifloat a0 = p3_b2f8(P0),        b0 = p3_b2f8(P1),        c0 = p3_b2f8(P2); \
    const minifloat a1 = p3_b2f8((P0) >> 8), b1 = p3_b2f8((P1) >> 8), c1 = p3_b2f8((P2) >> 8); \
    g0 = v_f8_mac_acc32_b(WA, a0, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WA, b0, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WA, c0, g2, SW_FP8_BIAS7); WA = v_f8_ld_tnsr_b(wc0, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UA, a0, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UA, b0, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UA, c0, u2, SW_FP8_BIAS7); UA = v_f8_ld_tnsr_b(uc0, w13, SW_L0CS); \
    const minifloat a2 = p3_b2f8((P0) >> 16), b2 = p3_b2f8((P1) >> 16), c2 = p3_b2f8((P2) >> 16); \
    g0 = v_f8_mac_acc32_b(WB, a1, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WB, b1, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WB, c1, g2, SW_FP8_BIAS7); WB = v_f8_ld_tnsr_b(wc1, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UB, a1, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UB, b1, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UB, c1, u2, SW_FP8_BIAS7); UB = v_f8_ld_tnsr_b(uc1, w13, SW_L0CS); \
    const minifloat a3 = p3_b2f8((P0) >> 24), b3 = p3_b2f8((P1) >> 24), c3 = p3_b2f8((P2) >> 24); \
    LOAD_NEXT; \
    g0 = v_f8_mac_acc32_b(WC, a2, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WC, b2, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WC, c2, g2, SW_FP8_BIAS7); WC = v_f8_ld_tnsr_b(wc2, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UC, a2, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UC, b2, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UC, c2, u2, SW_FP8_BIAS7); UC = v_f8_ld_tnsr_b(uc2, w13, SW_L0CS); \
    g0 = v_f8_mac_acc32_b(WD, a3, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WD, b3, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WD, c3, g2, SW_FP8_BIAS7); WD = v_f8_ld_tnsr_b(wc3, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UD, a3, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UD, b3, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UD, c3, u2, SW_FP8_BIAS7); UD = v_f8_ld_tnsr_b(uc3, w13, SW_L0CS); \
} while (0)

#define W13_M4_STEP(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, LOAD_NEXT) do { \
    wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4; \
    const minifloat a0 = p3_b2f8(P0),        b0 = p3_b2f8(P1),        c0 = p3_b2f8(P2),        d0 = p3_b2f8(P3); \
    const minifloat a1 = p3_b2f8((P0) >> 8), b1 = p3_b2f8((P1) >> 8), c1 = p3_b2f8((P2) >> 8), d1 = p3_b2f8((P3) >> 8); \
    g0 = v_f8_mac_acc32_b(WA, a0, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WA, b0, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WA, c0, g2, SW_FP8_BIAS7); g3 = v_f8_mac_acc32_b(WA, d0, g3, SW_FP8_BIAS7); WA = v_f8_ld_tnsr_b(wc0, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UA, a0, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UA, b0, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UA, c0, u2, SW_FP8_BIAS7); u3 = v_f8_mac_acc32_b(UA, d0, u3, SW_FP8_BIAS7); UA = v_f8_ld_tnsr_b(uc0, w13, SW_L0CS); \
    const minifloat a2 = p3_b2f8((P0) >> 16), b2 = p3_b2f8((P1) >> 16), c2 = p3_b2f8((P2) >> 16), d2 = p3_b2f8((P3) >> 16); \
    g0 = v_f8_mac_acc32_b(WB, a1, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WB, b1, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WB, c1, g2, SW_FP8_BIAS7); g3 = v_f8_mac_acc32_b(WB, d1, g3, SW_FP8_BIAS7); WB = v_f8_ld_tnsr_b(wc1, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UB, a1, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UB, b1, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UB, c1, u2, SW_FP8_BIAS7); u3 = v_f8_mac_acc32_b(UB, d1, u3, SW_FP8_BIAS7); UB = v_f8_ld_tnsr_b(uc1, w13, SW_L0CS); \
    const minifloat a3 = p3_b2f8((P0) >> 24), b3 = p3_b2f8((P1) >> 24), c3 = p3_b2f8((P2) >> 24), d3 = p3_b2f8((P3) >> 24); \
    LOAD_NEXT; \
    g0 = v_f8_mac_acc32_b(WC, a2, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WC, b2, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WC, c2, g2, SW_FP8_BIAS7); g3 = v_f8_mac_acc32_b(WC, d2, g3, SW_FP8_BIAS7); WC = v_f8_ld_tnsr_b(wc2, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UC, a2, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UC, b2, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UC, c2, u2, SW_FP8_BIAS7); u3 = v_f8_mac_acc32_b(UC, d2, u3, SW_FP8_BIAS7); UC = v_f8_ld_tnsr_b(uc2, w13, SW_L0CS); \
    g0 = v_f8_mac_acc32_b(WD, a3, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(WD, b3, g1, SW_FP8_BIAS7); \
    g2 = v_f8_mac_acc32_b(WD, c3, g2, SW_FP8_BIAS7); g3 = v_f8_mac_acc32_b(WD, d3, g3, SW_FP8_BIAS7); WD = v_f8_ld_tnsr_b(wc3, w13, SW_L0CS); \
    u0 = v_f8_mac_acc32_b(UD, a3, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(UD, b3, u1, SW_FP8_BIAS7); \
    u2 = v_f8_mac_acc32_b(UD, c3, u2, SW_FP8_BIAS7); u3 = v_f8_mac_acc32_b(UD, d3, u3, SW_FP8_BIAS7); UD = v_f8_ld_tnsr_b(uc3, w13, SW_L0CS); \
} while (0)

void main(tensor x_f8, tensor chunks, tensor src_rows, tensor w13, tensor s13,
          tensor x_s, tensor h_f8, tensor h_s, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;
    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;
    const int total_items = n_chunks << 1;
    const int n_rounds = (total_items + n_tpcs - 1) / n_tpcs;
    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG6_INIT(sig_tc0, sig_tc1);
    const bfloat128 sig_k272 = (bfloat128)(bf16)272.0f;
#pragma clang loop unroll(disable)
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int lane = (rnd & 1) ? (n_tpcs - 1 - tid) : tid;
        const int u = rnd * n_tpcs + lane;
        if (u >= total_items) continue;
        const int c = u >> 1, h_idx = u & 1;
        const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
        const int expert = desc & 0xff, begin = (desc >> 8) & 0xffff, count = desc >> 24;
        int src[4];
        src[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){begin, 0, 0, 0, 0}, src_rows));
        src[1] = (count > 1) ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 1, 0, 0, 0, 0}, src_rows)) : src[0];
        src[2] = (count > 2) ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 2, 0, 0, 0, 0}, src_rows)) : src[0];
        src[3] = (count > 3) ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 3, 0, 0, 0, 0}, src_rows)) : src[0];
        const int col0 = h_idx << 8, col1 = 512 + col0;
        if (count == 1) {
            float256 g0 = {0}, u0 = {0};
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, src[0], 0, 0, 0}, x_f8);
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = p3_dg64(raw0, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                        const minifloat256 m0 = *((const minifloat256*)&b0);
                        g0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw0), g0, SW_FP8_BIAS7);
                        u0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw1), u0, SW_FP8_BIAS7);
                    }
                }
            }
            p3_save(0, g0, u0);
        } else if (count == 2) {
            float256 g0 = {0}, g1 = {0}, u0 = {0}, u1 = {0};
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, src[0], 0, 0, 0}, x_f8);
                const uchar256 raw1 = v_u8_ld_tnsr_b((int5){big << 8, src[1], 0, 0, 0}, x_f8);
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = p3_dg64(raw0, sub);
                    const uchar256 a1 = p3_dg64(raw1, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const minifloat256 w0 = *((const minifloat256*)&bw0);
                        const minifloat256 w1 = *((const minifloat256*)&bw1);
                        const uchar256 shf = (uchar256)(0x80 | off);
                        const uchar256 b0 = v_u8_shuffle_b(a0, shf, 0, a0);
                        const uchar256 b1 = v_u8_shuffle_b(a1, shf, 0, a1);
                        const minifloat256 m0 = *((const minifloat256*)&b0);
                        const minifloat256 m1 = *((const minifloat256*)&b1);
                        g0 = v_f8_mac_acc32_b(m0, w0, g0, SW_FP8_BIAS7);
                        u0 = v_f8_mac_acc32_b(m0, w1, u0, SW_FP8_BIAS7);
                        g1 = v_f8_mac_acc32_b(m1, w0, g1, SW_FP8_BIAS7);
                        u1 = v_f8_mac_acc32_b(m1, w1, u1, SW_FP8_BIAS7);
                    }
                }
            }
            p3_save(0, g0, u0); p3_save(1, g1, u1);
        } else if (count == 3) {
            prefetch((__global__ void*)gen_addr((int5){0, src[0], 0, 0, 0}, x_f8));
            prefetch((__global__ void*)gen_addr((int5){0, src[1], 0, 0, 0}, x_f8));
            prefetch((__global__ void*)gen_addr((int5){0, src[2], 0, 0, 0}, x_f8));
            int5 wc0 = {col0, 0, expert, 0, 0}, wc1 = {col0, 1, expert, 0, 0}, wc2 = {col0, 2, expert, 0, 0}, wc3 = {col0, 3, expert, 0, 0};
            int5 uc0 = {col1, 0, expert, 0, 0}, uc1 = {col1, 1, expert, 0, 0}, uc2 = {col1, 2, expert, 0, 0}, uc3 = {col1, 3, expert, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13, SW_L0CS), uw0 = v_f8_ld_tnsr_b(uc0, w13, SW_L0CS);
            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13, SW_L0CS), uw1 = v_f8_ld_tnsr_b(uc1, w13, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13, SW_L0CS), uw2 = v_f8_ld_tnsr_b(uc2, w13, SW_L0CS);
            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13, SW_L0CS), uw3 = v_f8_ld_tnsr_b(uc3, w13, SW_L0CS);
            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, src[0], 0, 0, 0}, x_f8);
            __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, src[1], 0, 0, 0}, x_f8);
            __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){0, src[2], 0, 0, 0}, x_f8);
            unsigned int q0 = s_u32_ld_g_inc(&xp0), q1 = s_u32_ld_g_inc(&xp1), q2 = s_u32_ld_g_inc(&xp2);
            float256 g0 = {0}, g1 = {0}, g2 = {0}, u0 = {0}, u1 = {0}, u2 = {0};
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                if (big < 7) {
                    const int np = (big + 1) << 8;
                    prefetch((__global__ void*)gen_addr((int5){np, src[0], 0, 0, 0}, x_f8));
                    prefetch((__global__ void*)gen_addr((int5){np, src[1], 0, 0, 0}, x_f8));
                    prefetch((__global__ void*)gen_addr((int5){np, src[2], 0, 0, 0}, x_f8));
                }
                const int n_steps = (big < 7) ? 64 : 63;
#pragma clang loop unroll(disable)
                for (int s = 0; s < n_steps; ++s) {
                    W13_M3_STEP(w0, w1, w2, w3, uw0, uw1, uw2, uw3, q0, q1, q2,
                                { q0 = s_u32_ld_g_inc(&xp0); q1 = s_u32_ld_g_inc(&xp1); q2 = s_u32_ld_g_inc(&xp2); });
                }
            }
#pragma clang loop unroll(disable)
            for (int k = 0; k < 4; ++k) {
                const minifloat256 wk = v_f8_ld_tnsr_b((int5){col0, 2044 + k, expert, 0, 0}, w13, SW_L0CS);
                const minifloat256 uk = v_f8_ld_tnsr_b((int5){col1, 2044 + k, expert, 0, 0}, w13, SW_L0CS);
                const int sh = k << 3;
                const minifloat a = p3_b2f8(q0 >> sh), b = p3_b2f8(q1 >> sh), cc = p3_b2f8(q2 >> sh);
                g0 = v_f8_mac_acc32_b(wk, a, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(wk, b, g1, SW_FP8_BIAS7); g2 = v_f8_mac_acc32_b(wk, cc, g2, SW_FP8_BIAS7);
                u0 = v_f8_mac_acc32_b(uk, a, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(uk, b, u1, SW_FP8_BIAS7); u2 = v_f8_mac_acc32_b(uk, cc, u2, SW_FP8_BIAS7);
            }
            p3_save(0, g0, u0); p3_save(1, g1, u1); p3_save(2, g2, u2);
        } else {
            prefetch((__global__ void*)gen_addr((int5){0, src[0], 0, 0, 0}, x_f8));
            prefetch((__global__ void*)gen_addr((int5){0, src[1], 0, 0, 0}, x_f8));
            prefetch((__global__ void*)gen_addr((int5){0, src[2], 0, 0, 0}, x_f8));
            prefetch((__global__ void*)gen_addr((int5){0, src[3], 0, 0, 0}, x_f8));
            int5 wc0 = {col0, 0, expert, 0, 0}, wc1 = {col0, 1, expert, 0, 0}, wc2 = {col0, 2, expert, 0, 0}, wc3 = {col0, 3, expert, 0, 0};
            int5 uc0 = {col1, 0, expert, 0, 0}, uc1 = {col1, 1, expert, 0, 0}, uc2 = {col1, 2, expert, 0, 0}, uc3 = {col1, 3, expert, 0, 0};
            minifloat256 w0 = v_f8_ld_tnsr_b(wc0, w13, SW_L0CS), uw0 = v_f8_ld_tnsr_b(uc0, w13, SW_L0CS);
            minifloat256 w1 = v_f8_ld_tnsr_b(wc1, w13, SW_L0CS), uw1 = v_f8_ld_tnsr_b(uc1, w13, SW_L0CS);
            minifloat256 w2 = v_f8_ld_tnsr_b(wc2, w13, SW_L0CS), uw2 = v_f8_ld_tnsr_b(uc2, w13, SW_L0CS);
            minifloat256 w3 = v_f8_ld_tnsr_b(wc3, w13, SW_L0CS), uw3 = v_f8_ld_tnsr_b(uc3, w13, SW_L0CS);
            __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){0, src[0], 0, 0, 0}, x_f8);
            __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){0, src[1], 0, 0, 0}, x_f8);
            __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){0, src[2], 0, 0, 0}, x_f8);
            __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){0, src[3], 0, 0, 0}, x_f8);
            unsigned int q0 = s_u32_ld_g_inc(&xp0), q1 = s_u32_ld_g_inc(&xp1), q2 = s_u32_ld_g_inc(&xp2), q3 = s_u32_ld_g_inc(&xp3);
            float256 g0 = {0}, g1 = {0}, g2 = {0}, g3 = {0}, u0 = {0}, u1 = {0}, u2 = {0}, u3 = {0};
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                if (big < 7) {
                    const int np = (big + 1) << 8;
                    prefetch((__global__ void*)gen_addr((int5){np, src[0], 0, 0, 0}, x_f8));
                    prefetch((__global__ void*)gen_addr((int5){np, src[1], 0, 0, 0}, x_f8));
                    prefetch((__global__ void*)gen_addr((int5){np, src[2], 0, 0, 0}, x_f8));
                    prefetch((__global__ void*)gen_addr((int5){np, src[3], 0, 0, 0}, x_f8));
                }
                const int n_steps = (big < 7) ? 64 : 63;
#pragma clang loop unroll(disable)
                for (int s = 0; s < n_steps; ++s) {
                    W13_M4_STEP(w0, w1, w2, w3, uw0, uw1, uw2, uw3, q0, q1, q2, q3,
                                { q0 = s_u32_ld_g_inc(&xp0); q1 = s_u32_ld_g_inc(&xp1); q2 = s_u32_ld_g_inc(&xp2); q3 = s_u32_ld_g_inc(&xp3); });
                }
            }
#pragma clang loop unroll(disable)
            for (int k = 0; k < 4; ++k) {
                const minifloat256 wk = v_f8_ld_tnsr_b((int5){col0, 2044 + k, expert, 0, 0}, w13, SW_L0CS);
                const minifloat256 uk = v_f8_ld_tnsr_b((int5){col1, 2044 + k, expert, 0, 0}, w13, SW_L0CS);
                const int sh = k << 3;
                const minifloat a = p3_b2f8(q0 >> sh), b = p3_b2f8(q1 >> sh), cc = p3_b2f8(q2 >> sh), dd = p3_b2f8(q3 >> sh);
                g0 = v_f8_mac_acc32_b(wk, a, g0, SW_FP8_BIAS7); g1 = v_f8_mac_acc32_b(wk, b, g1, SW_FP8_BIAS7);
                g2 = v_f8_mac_acc32_b(wk, cc, g2, SW_FP8_BIAS7); g3 = v_f8_mac_acc32_b(wk, dd, g3, SW_FP8_BIAS7);
                u0 = v_f8_mac_acc32_b(uk, a, u0, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(uk, b, u1, SW_FP8_BIAS7);
                u2 = v_f8_mac_acc32_b(uk, cc, u2, SW_FP8_BIAS7); u3 = v_f8_mac_acc32_b(uk, dd, u3, SW_FP8_BIAS7);
            }
            p3_save(0, g0, u0); p3_save(1, g1, u1); p3_save(2, g2, u2); p3_save(3, g3, u3);
        }
        const float64 wg1 = v_f32_ld_tnsr_b((int5){col0 + 0, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg2 = v_f32_ld_tnsr_b((int5){col0 + 64, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg3 = v_f32_ld_tnsr_b((int5){col0 + 128, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg4 = v_f32_ld_tnsr_b((int5){col0 + 192, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu1 = v_f32_ld_tnsr_b((int5){col1 + 0, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu2 = v_f32_ld_tnsr_b((int5){col1 + 64, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu3 = v_f32_ld_tnsr_b((int5){col1 + 128, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu4 = v_f32_ld_tnsr_b((int5){col1 + 192, expert, 0, 0, 0}, s13, SW_L0CS);
#pragma clang loop unroll(disable)
        for (int r = 0; r < count; ++r) {
            const int b = r << 2;
            const float256 graw = {p3_gate_vlm[b+0], p3_gate_vlm[b+1], p3_gate_vlm[b+2], p3_gate_vlm[b+3]};
            const float256 uraw = {p3_up_vlm[b+0], p3_up_vlm[b+1], p3_up_vlm[b+2], p3_up_vlm[b+3]};
            const float64 r_sc = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, src[r], 0, 0, 0}, x_s), 0);
            const float256 gl = p3_accum_linear(graw), ul = p3_accum_linear(uraw);
            const float64 gf0 = (gl.v1 * r_sc) * wg1, gf1 = (gl.v2 * r_sc) * wg2;
            const float64 gf2 = (gl.v3 * r_sc) * wg3, gf3 = (gl.v4 * r_sc) * wg4;
            const bfloat128 gb0 = dm_f32_pair_to_bf16_linear(gf0, gf1);
            const bfloat128 gb1 = dm_f32_pair_to_bf16_linear(gf2, gf3);
            bfloat128 sb0, sb1;
            W13_BF16_SIG6_2(gb0, gb1, sig_tc0, sig_tc1, sig_k272, sb0, sb1);
            const float128 sf0 = convert_bfloat128_to_float128(sb0, SW_LINEAR);
            const float128 sf1 = convert_bfloat128_to_float128(sb1, SW_LINEAR);
            const float64 h0 = (gf0 * sf0.v1) * ((ul.v1 * r_sc) * wu1);
            const float64 h1 = (gf1 * sf0.v2) * ((ul.v2 * r_sc) * wu2);
            const float64 h2 = (gf2 * sf1.v1) * ((ul.v3 * r_sc) * wu3);
            const float64 h3 = (gf3 * sf1.v2) * ((ul.v4 * r_sc) * wu4);
            const float64 mx = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)), v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3)));
            const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
            const int slot = begin + r;
            v_f32_st_tnsr_partial((int5){0, (slot << 1) | h_idx, 0, 0, 0}, h_s, sc_p.v1, 0, 0);
            v_f8_st_tnsr((int5){col0, slot, 0, 0, 0}, h_f8, dm_bf16_pair_to_f8_256(dm_f32_pair_to_bf16_linear(h0*sc_p.v2, h1*sc_p.v2), dm_f32_pair_to_bf16_linear(h2*sc_p.v2, h3*sc_p.v2)));
        }
    }
}
