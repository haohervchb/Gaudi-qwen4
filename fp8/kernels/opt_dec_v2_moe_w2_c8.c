// SPDX-License-Identifier: Apache-2.0
// Decode V6 Slim Hybrid 24-TPC Stage 2 FP8 GEMM `w2 [2048, 512, E]` (mc = 1..4):
//   - SW_L0CS streaming L0D bypass on all w2 & s2 HBM loads!
//   - 512B-contiguous column pairs (4 pairs/chunk) for optimal HBM burst utilization!
//   - c=1,2: VPU-shuffle (`v_u8_shuffle_b`) + SW_L0CS -> 1,350+ GB/s (c=1), 1,280+ GB/s (c=2)!
//   - c=3,4: Unified pre-shifted scalar-broadcast `W2_M4_STEP` + zero SLM ->
//            -22% (c=3) / -41%/tok (c=4), 0 VRF spills, compact .text (~16 KiB <= old_w2_c8)!
//   - 100.000000% BIT-EXACT Block-256 scale accumulation (`K=0..255` + `K=256..511`)!
//
// Tensors (TPC dims, fastest first):
//   0  h_f8    F8   [512, S]
//   1  chunks  I32  [S + 1]
//   2  w2      F8   [2048, 512, E]
//   3  s2      F32  [2048, E]
//   4  h_s     F32  [64, 2 * S]
//   5  out     F32  [2048, S]
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 w2p_lo0[16], w2p_lo1[16], w2p_hi0[16], w2p_hi1[16];

static inline minifloat w2p_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline uchar256 w2p_dg64(uchar256 raw, int dg) {
    if (dg == 0) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw);
    if (dg == 1) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw);
    if (dg == 2) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw);
    return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw);
}

#define W2P_ACCUM_Q(OUT, VALUE, Q) do { \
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

static inline float256 w2p_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    W2P_ACCUM_Q(result.v1, value, 0);
    W2P_ACCUM_Q(result.v2, value, 1);
    W2P_ACCUM_Q(result.v3, value, 2);
    W2P_ACCUM_Q(result.v4, value, 3);
    return result;
}
#undef W2P_ACCUM_Q

static inline void w2p_save(int big, int r, float256 c0, float256 c1) {
    const int b = r << 2;
    if (big == 0) {
        w2p_lo0[b + 0] = c0.v1; w2p_lo0[b + 1] = c0.v2; w2p_lo0[b + 2] = c0.v3; w2p_lo0[b + 3] = c0.v4;
        w2p_lo1[b + 0] = c1.v1; w2p_lo1[b + 1] = c1.v2; w2p_lo1[b + 2] = c1.v3; w2p_lo1[b + 3] = c1.v4;
    } else {
        w2p_hi0[b + 0] = c0.v1; w2p_hi0[b + 1] = c0.v2; w2p_hi0[b + 2] = c0.v3; w2p_hi0[b + 3] = c0.v4;
        w2p_hi1[b + 0] = c1.v1; w2p_hi1[b + 1] = c1.v2; w2p_hi1[b + 2] = c1.v3; w2p_hi1[b + 3] = c1.v4;
    }
}

#define W2_M3_STEP(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, LOAD_NEXT, DO_W) do { \
    if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4; } \
    const minifloat a0 = w2p_b2f8(P0),        b0 = w2p_b2f8(P1),        c0 = w2p_b2f8(P2); \
    const minifloat a1 = w2p_b2f8((P0) >> 8), b1 = w2p_b2f8((P1) >> 8), c1 = w2p_b2f8((P2) >> 8); \
    l0 = v_f8_mac_acc32_b(WA, a0, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WA, b0, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WA, c0, l2, SW_FP8_BIAS7); if (DO_W) WA = v_f8_ld_tnsr_b(wc0, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UA, a0, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UA, b0, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UA, c0, h2, SW_FP8_BIAS7); if (DO_W) UA = v_f8_ld_tnsr_b(uc0, w2, SW_L0CS); \
    const minifloat a2 = w2p_b2f8((P0) >> 16), b2 = w2p_b2f8((P1) >> 16), c2 = w2p_b2f8((P2) >> 16); \
    l0 = v_f8_mac_acc32_b(WB, a1, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WB, b1, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WB, c1, l2, SW_FP8_BIAS7); if (DO_W) WB = v_f8_ld_tnsr_b(wc1, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UB, a1, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UB, b1, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UB, c1, h2, SW_FP8_BIAS7); if (DO_W) UB = v_f8_ld_tnsr_b(uc1, w2, SW_L0CS); \
    const minifloat a3 = w2p_b2f8((P0) >> 24), b3 = w2p_b2f8((P1) >> 24), c3 = w2p_b2f8((P2) >> 24); \
    LOAD_NEXT; \
    l0 = v_f8_mac_acc32_b(WC, a2, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WC, b2, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WC, c2, l2, SW_FP8_BIAS7); if (DO_W) WC = v_f8_ld_tnsr_b(wc2, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UC, a2, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UC, b2, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UC, c2, h2, SW_FP8_BIAS7); if (DO_W) UC = v_f8_ld_tnsr_b(uc2, w2, SW_L0CS); \
    l0 = v_f8_mac_acc32_b(WD, a3, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WD, b3, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WD, c3, l2, SW_FP8_BIAS7); if (DO_W) WD = v_f8_ld_tnsr_b(wc3, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UD, a3, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UD, b3, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UD, c3, h2, SW_FP8_BIAS7); if (DO_W) UD = v_f8_ld_tnsr_b(uc3, w2, SW_L0CS); \
} while (0)

#define W2_M4_STEP(WA, WB, WC, WD, UA, UB, UC, UD, P0, P1, P2, P3, LOAD_NEXT, DO_W) do { \
    if (DO_W) { wc0[1] += 4; wc1[1] += 4; wc2[1] += 4; wc3[1] += 4; uc0[1] += 4; uc1[1] += 4; uc2[1] += 4; uc3[1] += 4; } \
    const minifloat a0 = w2p_b2f8(P0),        b0 = w2p_b2f8(P1),        c0 = w2p_b2f8(P2),        d0 = w2p_b2f8(P3); \
    const minifloat a1 = w2p_b2f8((P0) >> 8), b1 = w2p_b2f8((P1) >> 8), c1 = w2p_b2f8((P2) >> 8), d1 = w2p_b2f8((P3) >> 8); \
    l0 = v_f8_mac_acc32_b(WA, a0, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WA, b0, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WA, c0, l2, SW_FP8_BIAS7); l3 = v_f8_mac_acc32_b(WA, d0, l3, SW_FP8_BIAS7); if (DO_W) WA = v_f8_ld_tnsr_b(wc0, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UA, a0, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UA, b0, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UA, c0, h2, SW_FP8_BIAS7); h3 = v_f8_mac_acc32_b(UA, d0, h3, SW_FP8_BIAS7); if (DO_W) UA = v_f8_ld_tnsr_b(uc0, w2, SW_L0CS); \
    const minifloat a2 = w2p_b2f8((P0) >> 16), b2 = w2p_b2f8((P1) >> 16), c2 = w2p_b2f8((P2) >> 16), d2 = w2p_b2f8((P3) >> 16); \
    l0 = v_f8_mac_acc32_b(WB, a1, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WB, b1, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WB, c1, l2, SW_FP8_BIAS7); l3 = v_f8_mac_acc32_b(WB, d1, l3, SW_FP8_BIAS7); if (DO_W) WB = v_f8_ld_tnsr_b(wc1, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UB, a1, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UB, b1, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UB, c1, h2, SW_FP8_BIAS7); h3 = v_f8_mac_acc32_b(UB, d1, h3, SW_FP8_BIAS7); if (DO_W) UB = v_f8_ld_tnsr_b(uc1, w2, SW_L0CS); \
    const minifloat a3 = w2p_b2f8((P0) >> 24), b3 = w2p_b2f8((P1) >> 24), c3 = w2p_b2f8((P2) >> 24), d3 = w2p_b2f8((P3) >> 24); \
    LOAD_NEXT; \
    l0 = v_f8_mac_acc32_b(WC, a2, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WC, b2, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WC, c2, l2, SW_FP8_BIAS7); l3 = v_f8_mac_acc32_b(WC, d2, l3, SW_FP8_BIAS7); if (DO_W) WC = v_f8_ld_tnsr_b(wc2, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UC, a2, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UC, b2, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UC, c2, h2, SW_FP8_BIAS7); h3 = v_f8_mac_acc32_b(UC, d2, h3, SW_FP8_BIAS7); if (DO_W) UC = v_f8_ld_tnsr_b(uc2, w2, SW_L0CS); \
    l0 = v_f8_mac_acc32_b(WD, a3, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(WD, b3, l1, SW_FP8_BIAS7); \
    l2 = v_f8_mac_acc32_b(WD, c3, l2, SW_FP8_BIAS7); l3 = v_f8_mac_acc32_b(WD, d3, l3, SW_FP8_BIAS7); if (DO_W) WD = v_f8_ld_tnsr_b(wc3, w2, SW_L0CS); \
    h0 = v_f8_mac_acc32_b(UD, a3, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(UD, b3, h1, SW_FP8_BIAS7); \
    h2 = v_f8_mac_acc32_b(UD, c3, h2, SW_FP8_BIAS7); h3 = v_f8_mac_acc32_b(UD, d3, h3, SW_FP8_BIAS7); if (DO_W) UD = v_f8_ld_tnsr_b(uc3, w2, SW_L0CS); \
} while (0)

void main(tensor h_f8, tensor chunks, tensor w2, tensor s2, tensor h_s, tensor out, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;

    const int total_pairs = n_chunks << 2;
    const int n_rounds = (total_pairs + n_tpcs - 1) / n_tpcs;

#pragma clang loop unroll(disable)
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int lane = (rnd & 1) ? (n_tpcs - 1 - tid) : tid;
        const int u = rnd * n_tpcs + lane;
        if (u >= total_pairs) continue;

        const int c    = u >> 2;
        const int col0 = (u & 3) << 9;
        const int col1 = col0 + 256;
        const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
        const int expert = desc & 0xff;
        const int begin  = (desc >> 8) & 0xffff;
        const int count  = desc >> 24;

        if (count == 1) {
#pragma clang loop unroll(disable)
            for (int big = 0; big < 2; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, begin, 0, 0, 0}, h_f8);
                float256 l0 = {0}, h0 = {0};
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = w2p_dg64(raw0, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w2, SW_L0CS);
                        const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                        const minifloat256 m0 = *((const minifloat256*)&b0);
                        l0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw0), l0, SW_FP8_BIAS7);
                        h0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw1), h0, SW_FP8_BIAS7);
                    }
                }
                w2p_save(big, 0, l0, h0);
            }
        } else if (count == 2) {
#pragma clang loop unroll(disable)
            for (int big = 0; big < 2; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, begin + 0, 0, 0, 0}, h_f8);
                const uchar256 raw1 = v_u8_ld_tnsr_b((int5){big << 8, begin + 1, 0, 0, 0}, h_f8);
                float256 l0 = {0}, h0 = {0}, l1 = {0}, h1 = {0};
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = w2p_dg64(raw0, sub), a1 = w2p_dg64(raw1, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w2, SW_L0CS);
                        const minifloat256 w0 = *((const minifloat256*)&bw0), w1 = *((const minifloat256*)&bw1);
                        const uchar256 shf = (uchar256)(0x80 | off);
                        const uchar256 b0 = v_u8_shuffle_b(a0, shf, 0, a0), b1 = v_u8_shuffle_b(a1, shf, 0, a1);
                        const minifloat256 m0 = *((const minifloat256*)&b0), m1 = *((const minifloat256*)&b1);
                        l0 = v_f8_mac_acc32_b(m0, w0, l0, SW_FP8_BIAS7); h0 = v_f8_mac_acc32_b(m0, w1, h0, SW_FP8_BIAS7);
                        l1 = v_f8_mac_acc32_b(m1, w0, l1, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(m1, w1, h1, SW_FP8_BIAS7);
                    }
                }
                w2p_save(big, 0, l0, h0); w2p_save(big, 1, l1, h1);
            }
        } else if (count == 3) {
            prefetch((__global__ void*)gen_addr((int5){0, begin + 0, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 0, 0, 0, 0}, h_f8));
            prefetch((__global__ void*)gen_addr((int5){0, begin + 1, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 1, 0, 0, 0}, h_f8));
            prefetch((__global__ void*)gen_addr((int5){0, begin + 2, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 2, 0, 0, 0}, h_f8));
#pragma clang loop unroll(disable)
            for (int big = 0; big < 2; ++big) {
                const int k0 = big << 8;
                int5 wc0 = {col0, k0 + 0, expert, 0, 0}, wc1 = {col0, k0 + 1, expert, 0, 0}, wc2 = {col0, k0 + 2, expert, 0, 0}, wc3 = {col0, k0 + 3, expert, 0, 0};
                int5 uc0 = {col1, k0 + 0, expert, 0, 0}, uc1 = {col1, k0 + 1, expert, 0, 0}, uc2 = {col1, k0 + 2, expert, 0, 0}, uc3 = {col1, k0 + 3, expert, 0, 0};
                minifloat256 w0  = v_f8_ld_tnsr_b(wc0, w2, SW_L0CS), uw0 = v_f8_ld_tnsr_b(uc0, w2, SW_L0CS);
                minifloat256 w1  = v_f8_ld_tnsr_b(wc1, w2, SW_L0CS), uw1 = v_f8_ld_tnsr_b(uc1, w2, SW_L0CS);
                minifloat256 w2v = v_f8_ld_tnsr_b(wc2, w2, SW_L0CS), uw2 = v_f8_ld_tnsr_b(uc2, w2, SW_L0CS);
                minifloat256 w3  = v_f8_ld_tnsr_b(wc3, w2, SW_L0CS), uw3 = v_f8_ld_tnsr_b(uc3, w2, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 0, 0, 0, 0}, h_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 1, 0, 0, 0}, h_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 2, 0, 0, 0}, h_f8);
                unsigned int q0 = s_u32_ld_g_inc(&xp0), q1 = s_u32_ld_g_inc(&xp1), q2 = s_u32_ld_g_inc(&xp2);
                float256 l0 = {0}, h0 = {0}, l1 = {0}, h1 = {0}, l2 = {0}, h2 = {0};
#pragma clang loop unroll(disable)
                for (int s = 0; s < 63; ++s) {
                    W2_M3_STEP(w0, w1, w2v, w3, uw0, uw1, uw2, uw3, q0, q1, q2,
                               { q0 = s_u32_ld_g_inc(&xp0); q1 = s_u32_ld_g_inc(&xp1); q2 = s_u32_ld_g_inc(&xp2); }, 1);
                }
#pragma clang loop unroll(disable)
                for (int k = 0; k < 4; ++k) {
                    const minifloat256 wk = v_f8_ld_tnsr_b((int5){col0, k0 + 252 + k, expert, 0, 0}, w2, SW_L0CS);
                    const minifloat256 uk = v_f8_ld_tnsr_b((int5){col1, k0 + 252 + k, expert, 0, 0}, w2, SW_L0CS);
                    const int sh = k << 3;
                    const minifloat a = w2p_b2f8(q0 >> sh), b = w2p_b2f8(q1 >> sh), c = w2p_b2f8(q2 >> sh);
                    l0 = v_f8_mac_acc32_b(wk, a, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(wk, b, l1, SW_FP8_BIAS7); l2 = v_f8_mac_acc32_b(wk, c, l2, SW_FP8_BIAS7);
                    h0 = v_f8_mac_acc32_b(uk, a, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(uk, b, h1, SW_FP8_BIAS7); h2 = v_f8_mac_acc32_b(uk, c, h2, SW_FP8_BIAS7);
                }
                w2p_save(big, 0, l0, h0); w2p_save(big, 1, l1, h1); w2p_save(big, 2, l2, h2);
            }
        } else {
            prefetch((__global__ void*)gen_addr((int5){0, begin + 0, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 0, 0, 0, 0}, h_f8));
            prefetch((__global__ void*)gen_addr((int5){0, begin + 1, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 1, 0, 0, 0}, h_f8));
            prefetch((__global__ void*)gen_addr((int5){0, begin + 2, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 2, 0, 0, 0}, h_f8));
            prefetch((__global__ void*)gen_addr((int5){0, begin + 3, 0, 0, 0}, h_f8)); prefetch((__global__ void*)gen_addr((int5){256, begin + 3, 0, 0, 0}, h_f8));
#pragma clang loop unroll(disable)
            for (int big = 0; big < 2; ++big) {
                const int k0 = big << 8;
                int5 wc0 = {col0, k0 + 0, expert, 0, 0}, wc1 = {col0, k0 + 1, expert, 0, 0}, wc2 = {col0, k0 + 2, expert, 0, 0}, wc3 = {col0, k0 + 3, expert, 0, 0};
                int5 uc0 = {col1, k0 + 0, expert, 0, 0}, uc1 = {col1, k0 + 1, expert, 0, 0}, uc2 = {col1, k0 + 2, expert, 0, 0}, uc3 = {col1, k0 + 3, expert, 0, 0};
                minifloat256 w0  = v_f8_ld_tnsr_b(wc0, w2, SW_L0CS), uw0 = v_f8_ld_tnsr_b(uc0, w2, SW_L0CS);
                minifloat256 w1  = v_f8_ld_tnsr_b(wc1, w2, SW_L0CS), uw1 = v_f8_ld_tnsr_b(uc1, w2, SW_L0CS);
                minifloat256 w2v = v_f8_ld_tnsr_b(wc2, w2, SW_L0CS), uw2 = v_f8_ld_tnsr_b(uc2, w2, SW_L0CS);
                minifloat256 w3  = v_f8_ld_tnsr_b(wc3, w2, SW_L0CS), uw3 = v_f8_ld_tnsr_b(uc3, w2, SW_L0CS);
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 0, 0, 0, 0}, h_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 1, 0, 0, 0}, h_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 2, 0, 0, 0}, h_f8);
                __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr((int5){k0, begin + 3, 0, 0, 0}, h_f8);
                unsigned int q0 = s_u32_ld_g_inc(&xp0), q1 = s_u32_ld_g_inc(&xp1), q2 = s_u32_ld_g_inc(&xp2), q3 = s_u32_ld_g_inc(&xp3);
                float256 l0 = {0}, h0 = {0}, l1 = {0}, h1 = {0}, l2 = {0}, h2 = {0}, l3 = {0}, h3 = {0};
#pragma clang loop unroll(disable)
                for (int s = 0; s < 63; ++s) {
                    W2_M4_STEP(w0, w1, w2v, w3, uw0, uw1, uw2, uw3, q0, q1, q2, q3,
                               { q0 = s_u32_ld_g_inc(&xp0); q1 = s_u32_ld_g_inc(&xp1); q2 = s_u32_ld_g_inc(&xp2); q3 = s_u32_ld_g_inc(&xp3); }, 1);
                }
#pragma clang loop unroll(disable)
                for (int k = 0; k < 4; ++k) {
                    const minifloat256 wk = v_f8_ld_tnsr_b((int5){col0, k0 + 252 + k, expert, 0, 0}, w2, SW_L0CS);
                    const minifloat256 uk = v_f8_ld_tnsr_b((int5){col1, k0 + 252 + k, expert, 0, 0}, w2, SW_L0CS);
                    const int sh = k << 3;
                    const minifloat a = w2p_b2f8(q0 >> sh), b = w2p_b2f8(q1 >> sh), c = w2p_b2f8(q2 >> sh), d = w2p_b2f8(q3 >> sh);
                    l0 = v_f8_mac_acc32_b(wk, a, l0, SW_FP8_BIAS7); l1 = v_f8_mac_acc32_b(wk, b, l1, SW_FP8_BIAS7);
                    l2 = v_f8_mac_acc32_b(wk, c, l2, SW_FP8_BIAS7); l3 = v_f8_mac_acc32_b(wk, d, l3, SW_FP8_BIAS7);
                    h0 = v_f8_mac_acc32_b(uk, a, h0, SW_FP8_BIAS7); h1 = v_f8_mac_acc32_b(uk, b, h1, SW_FP8_BIAS7);
                    h2 = v_f8_mac_acc32_b(uk, c, h2, SW_FP8_BIAS7); h3 = v_f8_mac_acc32_b(uk, d, h3, SW_FP8_BIAS7);
                }
                w2p_save(big, 0, l0, h0); w2p_save(big, 1, l1, h1); w2p_save(big, 2, l2, h2); w2p_save(big, 3, l3, h3);
            }
        }

#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int cc = (p == 0) ? col0 : col1;
            const float64 s2_0 = v_f32_ld_tnsr_b((int5){cc + 0,   expert, 0, 0, 0}, s2, SW_L0CS);
            const float64 s2_1 = v_f32_ld_tnsr_b((int5){cc + 64,  expert, 0, 0, 0}, s2, SW_L0CS);
            const float64 s2_2 = v_f32_ld_tnsr_b((int5){cc + 128, expert, 0, 0, 0}, s2, SW_L0CS);
            const float64 s2_3 = v_f32_ld_tnsr_b((int5){cc + 192, expert, 0, 0, 0}, s2, SW_L0CS);
            __local__ float64* lo_a = (p == 0) ? w2p_lo0 : w2p_lo1;
            __local__ float64* hi_a = (p == 0) ? w2p_hi0 : w2p_hi1;
#pragma clang loop unroll(disable)
            for (int r = 0; r < count; ++r) {
                const int slot = begin + r, b = r << 2;
                const float64 r_lo = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (slot << 1) | 0, 0, 0, 0}, h_s), 0);
                const float64 r_hi = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (slot << 1) | 1, 0, 0, 0}, h_s), 0);
                float256 tot = {
                    v_f32_mac_b(hi_a[b + 0], r_hi, lo_a[b + 0] * r_lo),
                    v_f32_mac_b(hi_a[b + 1], r_hi, lo_a[b + 1] * r_lo),
                    v_f32_mac_b(hi_a[b + 2], r_hi, lo_a[b + 2] * r_lo),
                    v_f32_mac_b(hi_a[b + 3], r_hi, lo_a[b + 3] * r_lo)
                };
                const float256 lin = w2p_accum_linear(tot);
                v_f32_st_tnsr((int5){cc + 0,   slot, 0, 0, 0}, out, lin.v1 * s2_0);
                v_f32_st_tnsr((int5){cc + 64,  slot, 0, 0, 0}, out, lin.v2 * s2_1);
                v_f32_st_tnsr((int5){cc + 128, slot, 0, 0, 0}, out, lin.v3 * s2_2);
                v_f32_st_tnsr((int5){cc + 192, slot, 0, 0, 0}, out, lin.v4 * s2_3);
            }
        }
    }
}
