// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Full Attention D = 256 (16Q / 2KV, 8:1 GQA) Decode v2
//   Block-64 Butterfly Q@K^T + 128-MAC/cycle v_bf16_mac_acc32_b P*V + 4-Token Block-Aligned Split-KV!
//
// 100% DROP-IN BINARY COMPATIBLE WITH qwen4_gqa_dec_{direct,split,merge}.o (exact same 10 tensors, 3 SRFs, grids, & layouts!):
//   - Mode 0 (`qwen4_gqa_dec_v2_direct.o`, Q4_GDEC2_MODE_MASK=0x01, grid = 2 * R)
//   - Mode 1 (`qwen4_gqa_dec_v2_split.o`,  Q4_GDEC2_MODE_MASK=0x02, grid = 2 * R * n_splits)
//   - Mode 2 (`qwen4_gqa_dec_v2_merge.o`,  Q4_GDEC2_MODE_MASK=0x04, grid = 2 * R)
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0  in0   M0/1: q_in [256, 16, R] BF16 (or [256, 8, R, 2] if flags & 32) | M2: dummy
//   1  in1   M0/1: k_cache [256, cap, 2] BF16                               | M2: dummy
//   2  in2   M0/1: v_cache [256, cap, 2] BF16                               | M2: dummy
//   3  in3   M0/1: req_meta [4, R] I32 ([0]=n_blocks, [1]=tail_start, [2]=tail_cnt, [3]=total_tokens) | M2: dummy
//   4  in4   M0/1: top_blocks [512, R] I32 (unread if !is_sparse)           | M2: dummy
//   5  in5   M0/2: gate_in [4096, R] BF16 (unread if skip_gate)             | M1: dummy
//   6  out0  M0/2: o_bf16 [4096, R] BF16                                    | M1: dummy
//   7  out1  M1/2: part_o [256, 8, n_splits, 2*R] F32 (even/odd layout)     | M0: dummy
//   8  out2  M1/2: part_m [8, n_splits, 2*R] F32                            | M0: dummy
//   9  out3  M1/2: part_l [8, n_splits, 2*R] F32                            | M0: dummy
//
// Scalar SRFs (3):
//   S0 float scale  (0.0625f = 1 / sqrt(256))
//   S1 int   p0     (n_splits for M1/M2)
//   S2 int   flags  (bits 0..2 = mode [0..2], bit 3 = is_sparse, bit 4 = skip_gate, bit 5 = q_grouped)
//
// LUT-free, small_vlm = 0, 56 KiB Large-VLM (Modes 0/1) / 12 KiB (Mode 2), .text < 32 KiB.
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GDEC2_MODE_MASK
#define Q4_GDEC2_MODE_MASK 0x07
#endif

#if (Q4_GDEC2_MODE_MASK & 0x03)
// 56 KiB VLM (<= 80 KiB Large-VLM, small_vlm = 0!)
__local__ bfloat128 d2_q_lo[8];
__local__ bfloat128 d2_q_hi[8];
__local__ bfloat128 d2_kv_lo[64];
__local__ bfloat128 d2_kv_hi[64];
__local__ float64   d2_oct_a[8];
__local__ float64   d2_oct_b[8];
__local__ float64   d2_s[8];
__local__ bfloat128 d2_p_bf[8];
#endif

#if (Q4_GDEC2_MODE_MASK & 0x07)
__local__ float64   d2_oe[2][8];
__local__ float64   d2_oo[2][8];
__local__ float64   d2_m[8];
__local__ float64   d2_l[8];
#endif

// 4-way interleaved LUT-free biased exp2(X) for X <= 0 using mul+add_imm (ZERO mov.f32 clones!)
#define D2_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                  \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const float64 t2_ = v_f32_max_b((X2) + 127.0f, 0.0f);                                               \
    const float64 t3_ = v_f32_max_b((X3) + 127.0f, 0.0f);                                               \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                  \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                   \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                   \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    (O0) = p0_ * as_float64(n0_ << 23); (O1) = p1_ * as_float64(n1_ << 23);                             \
    (O2) = p2_ * as_float64(n2_ << 23); (O3) = p3_ * as_float64(n3_ << 23);                             \
} while (0)

#if (Q4_GDEC2_MODE_MASK & 0x05)
// 4-way interleaved LUT-free sigmoid(x) using mul+add_imm + 2-NR (ZERO mov.f32 clones!)
#define D2_SIGMOID4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                            \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 87.0f);                                 \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 87.0f);                                 \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 87.0f);                                 \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 87.0f);                                 \
    const float64 t0_ = xc0_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t1_ = xc1_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t2_ = xc2_ * -1.4426950408889634f + 127.0f;                                           \
    const float64 t3_ = xc3_ * -1.4426950408889634f + 127.0f;                                           \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p1_ = f1_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p2_ = f2_ * 0.0555041087f + 0.2402265070f;                                                  \
    float64 p3_ = f3_ * 0.0555041087f + 0.2402265070f;                                                  \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    const float64 d0_ = p0_ * as_float64(n0_ << 23) + 1.0f;                                             \
    const float64 d1_ = p1_ * as_float64(n1_ << 23) + 1.0f;                                             \
    const float64 d2_ = p2_ * as_float64(n2_ << 23) + 1.0f;                                             \
    const float64 d3_ = p3_ * as_float64(n3_ << 23) + 1.0f;                                             \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                   \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                   \
    (O0) = e0_ * (nd0_ * e0_ + 2.0f); (O1) = e1_ * (nd1_ * e1_ + 2.0f);                                 \
    (O2) = e2_ * (nd2_ * e2_ + 2.0f); (O3) = e3_ * (nd3_ * e3_ + 2.0f);                                 \
} while (0)

static inline void d2_finalize_write(int r, int kvg, int skip_gate_mask, tensor gate_in, tensor o_bf16) {
    const int h_base = kvg << 3;
#pragma nounroll
    for (int h = 0; h < 8; ++h) {
        const float64 il = dm_rcp(v_f32_max_b(d2_l[h], 1.0e-30f));
        float64 e0 = d2_oe[0][h] * il;
        float64 o0 = d2_oo[0][h] * il;
        float64 e1 = d2_oe[1][h] * il;
        float64 o1 = d2_oo[1][h] * il;
        const int col = (h_base + h) << 8;
        if (skip_gate_mask == 0) {
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, gate_in));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, gate_in));
            float64 s0, s1, s2, s3;
            D2_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            e0 *= s0; o0 *= s1; e1 *= s2; o1 *= s3;
        }
        v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e0, o0}));
        v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e1, o1}));
    }
}
#endif

#if (Q4_GDEC2_MODE_MASK & 0x03)
#define D2_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_));   \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_));                      \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m4, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m4, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m4, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m4, 0, a3_));                                           \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m2, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m2, 0, a3_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m1, 0, a2_));                                          \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m1, 0, a3_));                                          \
} while (0)

#define D2_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, m4, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m4, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m4, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m4, 0, a3_);                                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m2, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m2, 0, a3_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
    (O2) = a2_ + v_f32_shuffle_b(a2_, m1, 0, a2_);                                                      \
    (O3) = a3_ + v_f32_shuffle_b(a3_, m1, 0, a3_);                                                      \
} while (0)

#define D2_PACK4_DG_G0(P0, P1, P2, P3, O0, O1, O2, O3) do {                                             \
    const bfloat128 s0_ = v_convert_f32_to_bf16_b((P0), 0, SW_RHNE, *((const bfloat128*)&(P0)));        \
    const bfloat128 s1_ = v_convert_f32_to_bf16_b((P1), 0, SW_RHNE, *((const bfloat128*)&(P1)));        \
    const bfloat128 s2_ = v_convert_f32_to_bf16_b((P2), 0, SW_RHNE, *((const bfloat128*)&(P2)));        \
    const bfloat128 s3_ = v_convert_f32_to_bf16_b((P3), 0, SW_RHNE, *((const bfloat128*)&(P3)));        \
    bfloat128 p0_ = v_bf16_pack_b(s0_, SW_GROUP_0 | SW_STRIDE_2, s0_);                                  \
    bfloat128 p1_ = v_bf16_pack_b(s1_, SW_GROUP_0 | SW_STRIDE_2, s1_);                                  \
    bfloat128 p2_ = v_bf16_pack_b(s2_, SW_GROUP_0 | SW_STRIDE_2, s2_);                                  \
    bfloat128 p3_ = v_bf16_pack_b(s3_, SW_GROUP_0 | SW_STRIDE_2, s3_);                                  \
    (O0) = v_bf16_pack_b(s0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                           \
    (O1) = v_bf16_pack_b(s1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                           \
    (O2) = v_bf16_pack_b(s2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                           \
    (O3) = v_bf16_pack_b(s3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                           \
} while (0)

static inline float64_pair_t d2_dot4_2h_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi, int kbase)
{
    const float128 z128 = {0};
    float128 p0a = v_bf16_mac_acc32_b(qa_lo, d2_kv_lo[kbase + 0], z128, 0);
    float128 p0b = v_bf16_mac_acc32_b(qb_lo, d2_kv_lo[kbase + 0], z128, 0);
    p0a          = v_bf16_mac_acc32_b(qa_hi, d2_kv_hi[kbase + 0], p0a,  0);
    p0b          = v_bf16_mac_acc32_b(qb_hi, d2_kv_hi[kbase + 0], p0b,  0);

    float128 p1a = v_bf16_mac_acc32_b(qa_lo, d2_kv_lo[kbase + 1], z128, 0);
    float128 p1b = v_bf16_mac_acc32_b(qb_lo, d2_kv_lo[kbase + 1], z128, 0);
    p1a          = v_bf16_mac_acc32_b(qa_hi, d2_kv_hi[kbase + 1], p1a,  0);
    p1b          = v_bf16_mac_acc32_b(qb_hi, d2_kv_hi[kbase + 1], p1b,  0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1b);

    float128 p2a = v_bf16_mac_acc32_b(qa_lo, d2_kv_lo[kbase + 2], z128, 0);
    float128 p2b = v_bf16_mac_acc32_b(qb_lo, d2_kv_lo[kbase + 2], z128, 0);
    p2a          = v_bf16_mac_acc32_b(qa_hi, d2_kv_hi[kbase + 2], p2a,  0);
    p2b          = v_bf16_mac_acc32_b(qb_hi, d2_kv_hi[kbase + 2], p2b,  0);

    float128 p3a = v_bf16_mac_acc32_b(qa_lo, d2_kv_lo[kbase + 3], z128, 0);
    float128 p3b = v_bf16_mac_acc32_b(qb_lo, d2_kv_lo[kbase + 3], z128, 0);
    p3a          = v_bf16_mac_acc32_b(qa_hi, d2_kv_hi[kbase + 3], p3a,  0);
    p3b          = v_bf16_mac_acc32_b(qb_hi, d2_kv_hi[kbase + 3], p3b,  0);

    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d3b);

    const float64 ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), a0a);
    const float64 ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), a0b);
    const float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), a1a);
    const float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), a1b);
    float64_pair_t res = {ua + va, ub + vb};
    return res;
}

static inline float64 d2_combine_oct(float64 q0, float64 q1, int64 lane_bit3) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit3, 0, q0, q1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit3, 0, q1, q0);
    return t0 + v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
}

static inline float64 d2_combine_shuf(float64 a0, float64 a1, int64 lane_bit, uchar256 mask_g01) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit, 0, a0, a1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit, 0, a1, a0);
    return t0 + v_f32_shuffle_b(t1, mask_g01, 0, t1);
}

static inline float64_pair_t d2_reduce_oct8_2(
    const __local__ float64* oa, const __local__ float64* ob,
    int64 lane_bit2, int64 lane_bit1, int64 lane_bit0,
    uchar256 mg4, uchar256 mg2, uchar256 mg1)
{
    const float64 ha0 = d2_combine_shuf(oa[0], oa[1], lane_bit2, mg4);
    const float64 hb0 = d2_combine_shuf(ob[0], ob[1], lane_bit2, mg4);
    const float64 ha1 = d2_combine_shuf(oa[2], oa[3], lane_bit2, mg4);
    const float64 hb1 = d2_combine_shuf(ob[2], ob[3], lane_bit2, mg4);
    const float64 ha2 = d2_combine_shuf(oa[4], oa[5], lane_bit2, mg4);
    const float64 hb2 = d2_combine_shuf(ob[4], ob[5], lane_bit2, mg4);
    const float64 ha3 = d2_combine_shuf(oa[6], oa[7], lane_bit2, mg4);
    const float64 hb3 = d2_combine_shuf(ob[6], ob[7], lane_bit2, mg4);
    const float64 va0 = d2_combine_shuf(ha0, ha1, lane_bit1, mg2);
    const float64 vb0 = d2_combine_shuf(hb0, hb1, lane_bit1, mg2);
    const float64 va1 = d2_combine_shuf(ha2, ha3, lane_bit1, mg2);
    const float64 vb1 = d2_combine_shuf(hb2, hb3, lane_bit1, mg2);
    const float64 sa  = d2_combine_shuf(va0, va1, lane_bit0, mg1);
    const float64 sb  = d2_combine_shuf(vb0, vb1, lane_bit0, mg1);
    float64_pair_t r = {sa, sb};
    return r;
}
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float scale, int p0, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    const float kl = scale * 1.44269504088896341f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    (void)mode; (void)kl; (void)p0;

#if (Q4_GDEC2_MODE_MASK & 0x03)
    if (mode == 0 || mode == 1) {
#if (Q4_GDEC2_MODE_MASK == 2)
        const int is_split = 1;
#elif (Q4_GDEC2_MODE_MASK == 1)
        const int is_split = 0;
#else
        const int is_split = (mode == 1);
#endif
        const int is_sparse      = flags & 8;
        const int skip_gate_mask = flags & 16;
        const int q_grouped      = flags & 32;
        const int sp_cnt = (is_split && p0 > 1) ? p0 : 1;
        (void)skip_gate_mask;

        const uint64 raw_lid = read_lane_id_4b_b();
        const uint64 lanes8  = raw_lid & 7u;
        const uint64 grp_bit = (raw_lid & 8u) << 2;
        const int64 lane_bit3 = as_int64(raw_lid & 8u);
        const int64 lane_bit2 = as_int64(raw_lid & 4u);
        const int64 lane_bit1 = as_int64(raw_lid & 2u);
        const int64 lane_bit0 = as_int64(raw_lid & 1u);

        int64 k_perm = as_int64((raw_lid >> 4) & 3u);
        k_perm = v_i32_sel_eq_i32_b(lane_bit3, 0, k_perm, k_perm + 4);
        k_perm = v_i32_sel_eq_i32_b(lane_bit2, 0, k_perm, k_perm + 8);
        k_perm = v_i32_sel_eq_i32_b(lane_bit1, 0, k_perm, k_perm + 16);
        k_perm = v_i32_sel_eq_i32_b(lane_bit0, 0, k_perm, k_perm + 32);

        const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const uint64 cg4_u = ((lanes8 ^ 4u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 cg2_u = ((lanes8 ^ 2u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 cg1_u = ((lanes8 ^ 1u) | grp_bit | 0x80u) * 0x01010101u;
        const uchar256 mg4 = *((const uchar256*)&cg4_u);
        const uchar256 mg2 = *((const uchar256*)&cg2_u);
        const uchar256 mg1 = *((const uchar256*)&cg1_u);

        const int bitrev3[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        int sl_arr[64];

        for (int item = start[1]; item < end[1]; ++item) {
            const int rg  = (!is_split) ? item : (item / sp_cnt);
            const int sp  = (!is_split) ? 0    : (item - rg * sp_cnt);
            const int r   = rg >> 1;
            const int kvg = rg & (1 | (flags & 64)); // bit 6 == 0; prevents LSR i1 IV bug in tpc-clang!
            const int h_base = kvg << 3;

            const int n_blocks   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in3));
            const int tail_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in3));
            const int total_toks = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, in3));
            const int blk_toks   = n_blocks << 2;

            // 4-token QSA block-aligned split boundaries (every split hits fast contiguous block path!)
            int t_beg = 0, t_end = total_toks;
            if (is_split) {
                const int n_blks4 = (total_toks + 3) >> 2;
                t_beg = ((n_blks4 * sp) / sp_cnt) << 2;
                t_end = ((n_blks4 * (sp + 1)) / sp_cnt) << 2;
                if (t_end > total_toks) t_end = total_toks;
                if (t_beg > total_toks) t_beg = total_toks;
            }
            if (t_beg >= t_end) {
                if (is_split) {
#pragma nounroll
                    for (int h = 0; h < 8; ++h) {
                        v_f32_st_tnsr((int5){0,   h, sp, rg, 0}, out1, z0);
                        v_f32_st_tnsr((int5){64,  h, sp, rg, 0}, out1, z0);
                        v_f32_st_tnsr((int5){128, h, sp, rg, 0}, out1, z0);
                        v_f32_st_tnsr((int5){192, h, sp, rg, 0}, out1, z0);
                        v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out2, neg_m, 0, 0);
                        v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out3, z0,    0, 0);
                    }
                }
                continue;
            }

#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                if (q_grouped == 0) {
                    d2_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h_base + h, r, 0, 0}, in0);
                    d2_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h_base + h, r, 0, 0}, in0);
                } else {
                    d2_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h, r, kvg, 0}, in0);
                    d2_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h, r, kvg, 0}, in0);
                }
                d2_oe[0][h] = z0; d2_oo[0][h] = z0;
                d2_oe[1][h] = z0; d2_oo[1][h] = z0;
                d2_m[h] = neg_m;
                d2_l[h] = z0;
            }

            // Block-64 main loop (8x fewer softmax & accumulator rescale steps!)
#pragma nounroll
            for (int t = t_beg; t < t_end; t += 64) {
                int tile_len = t_end - t;
                if (tile_len > 64) tile_len = 64;

                // 1. Resolve up to 64 KV slots (dense OR QSA sparse)
                if (is_sparse == 0) {
                    const int last_valid = t + tile_len - 1;
#pragma nounroll
                    for (int j = 0; j < 64; ++j) {
                        sl_arr[j] = (j < tile_len) ? (t + j) : last_valid;
                    }
                } else if (tile_len == 64 && (t & 3) == 0 && (t + 64 <= blk_toks)) {
                    const int b_base = t >> 2;
#pragma nounroll
                    for (int k = 0; k < 16; ++k) {
                        const int pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){b_base + k, r, 0, 0, 0}, in4)) << 2;
                        const int j = k << 2;
                        sl_arr[j + 0] = pos0 + 0;
                        sl_arr[j + 1] = pos0 + 1;
                        sl_arr[j + 2] = pos0 + 2;
                        sl_arr[j + 3] = pos0 + 3;
                    }
                } else {
                    int safe_sl = tail_start;
#pragma nounroll
                    for (int j = 0; j < 64; ++j) {
                        if (j < tile_len) {
                            const int idx = t + j;
                            int sl;
                            if (idx < blk_toks) {
                                const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){idx >> 2, r, 0, 0, 0}, in4));
                                sl = (b << 2) + (idx & 3);
                            } else {
                                sl = tail_start + (idx - blk_toks);
                            }
                            if (j == 0) safe_sl = sl;
                            sl_arr[j] = sl;
                        } else {
                            sl_arr[j] = safe_sl;
                        }
                    }
                }

                // 2. Load 64 D=256 K vectors into VLM (16-reg parallel VRF batch!)
#pragma nounroll
                for (int b = 0; b < 8; ++b) {
                    const int kb = b << 3;
                    const int s0 = sl_arr[kb + 0], s1 = sl_arr[kb + 1], s2 = sl_arr[kb + 2], s3 = sl_arr[kb + 3];
                    const int s4 = sl_arr[kb + 4], s5 = sl_arr[kb + 5], s6 = sl_arr[kb + 6], s7 = sl_arr[kb + 7];
                    const bfloat128 k0l = v_bf16_ld_tnsr_b((int5){0,   s0, kvg, 0, 0}, in1);
                    const bfloat128 k0h = v_bf16_ld_tnsr_b((int5){128, s0, kvg, 0, 0}, in1);
                    const bfloat128 k1l = v_bf16_ld_tnsr_b((int5){0,   s1, kvg, 0, 0}, in1);
                    const bfloat128 k1h = v_bf16_ld_tnsr_b((int5){128, s1, kvg, 0, 0}, in1);
                    const bfloat128 k2l = v_bf16_ld_tnsr_b((int5){0,   s2, kvg, 0, 0}, in1);
                    const bfloat128 k2h = v_bf16_ld_tnsr_b((int5){128, s2, kvg, 0, 0}, in1);
                    const bfloat128 k3l = v_bf16_ld_tnsr_b((int5){0,   s3, kvg, 0, 0}, in1);
                    const bfloat128 k3h = v_bf16_ld_tnsr_b((int5){128, s3, kvg, 0, 0}, in1);
                    const bfloat128 k4l = v_bf16_ld_tnsr_b((int5){0,   s4, kvg, 0, 0}, in1);
                    const bfloat128 k4h = v_bf16_ld_tnsr_b((int5){128, s4, kvg, 0, 0}, in1);
                    const bfloat128 k5l = v_bf16_ld_tnsr_b((int5){0,   s5, kvg, 0, 0}, in1);
                    const bfloat128 k5h = v_bf16_ld_tnsr_b((int5){128, s5, kvg, 0, 0}, in1);
                    const bfloat128 k6l = v_bf16_ld_tnsr_b((int5){0,   s6, kvg, 0, 0}, in1);
                    const bfloat128 k6h = v_bf16_ld_tnsr_b((int5){128, s6, kvg, 0, 0}, in1);
                    const bfloat128 k7l = v_bf16_ld_tnsr_b((int5){0,   s7, kvg, 0, 0}, in1);
                    const bfloat128 k7h = v_bf16_ld_tnsr_b((int5){128, s7, kvg, 0, 0}, in1);
                    d2_kv_lo[kb + 7] = k7l; d2_kv_hi[kb + 7] = k7h;
                    d2_kv_lo[kb + 6] = k6l; d2_kv_hi[kb + 6] = k6h;
                    d2_kv_lo[kb + 5] = k5l; d2_kv_hi[kb + 5] = k5h;
                    d2_kv_lo[kb + 4] = k4l; d2_kv_hi[kb + 4] = k4h;
                    d2_kv_lo[kb + 3] = k3l; d2_kv_hi[kb + 3] = k3h;
                    d2_kv_lo[kb + 2] = k2l; d2_kv_hi[kb + 2] = k2h;
                    d2_kv_lo[kb + 1] = k1l; d2_kv_hi[kb + 1] = k1h;
                    d2_kv_lo[kb + 0] = k0l; d2_kv_hi[kb + 0] = k0h;
                }

                // 3a. Q @ K^T (64-key butterfly transpose-reduce across all 8 heads!)
                const bool64 mask_r = v_i32_cmp_less_b(k_perm, tile_len);
#pragma nounroll
                for (int hg = 0; hg < 4; ++hg) {
                    const int h0 = hg << 1;
                    const bfloat128 qa_lo = d2_q_lo[h0 + 0], qa_hi = d2_q_hi[h0 + 0];
                    const bfloat128 qb_lo = d2_q_lo[h0 + 1], qb_hi = d2_q_hi[h0 + 1];
#pragma nounroll
                    for (int b = 0; b < 8; ++b) {
                        const int kb = b << 3;
                        const float64_pair_t qa = d2_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb);
                        const float64_pair_t qb = d2_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb + 4);
                        d2_oct_a[b] = d2_combine_oct(qa.v1, qb.v1, lane_bit3);
                        d2_oct_b[b] = d2_combine_oct(qa.v2, qb.v2, lane_bit3);
                    }
                    const float64_pair_t spv = d2_reduce_oct8_2(d2_oct_a, d2_oct_b, lane_bit2, lane_bit1, lane_bit0, mg4, mg2, mg1);
                    d2_s[h0 + 0] = v_f32_mov_vb(spv.v1 * kl, 0, neg_m, mask_r, 0);
                    d2_s[h0 + 1] = v_f32_mov_vb(spv.v2 * kl, 0, neg_m, mask_r, 0);
                }

                // 3b. Block-64 Online Softmax + DG0..3 Group-0 BF16 Pack (ZERO mov.f32 clones!)
#pragma nounroll
                for (int g = 0; g < 2; ++g) {
                    const int h0 = g << 2;
                    const float64 s0 = d2_s[h0 + 0], s1 = d2_s[h0 + 1], s2 = d2_s[h0 + 2], s3 = d2_s[h0 + 3];
                    float64 mb0, mb1, mb2, mb3;
                    D2_RMAX4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);

                    const float64 om0 = d2_m[h0 + 0], om1 = d2_m[h0 + 1], om2 = d2_m[h0 + 2], om3 = d2_m[h0 + 3];
                    const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                    const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
                    d2_m[h0 + 0] = nm0; d2_m[h0 + 1] = nm1; d2_m[h0 + 2] = nm2; d2_m[h0 + 3] = nm3;

                    float64 a0, a1, a2, a3;
                    D2_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);

                    float64 p0, p1, p2, p3;
                    D2_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
                    p0 = v_f32_mov_vb(p0, 0, z0, mask_r, 0);
                    p1 = v_f32_mov_vb(p1, 0, z0, mask_r, 0);
                    p2 = v_f32_mov_vb(p2, 0, z0, mask_r, 0);
                    p3 = v_f32_mov_vb(p3, 0, z0, mask_r, 0);

                    float64 lb0, lb1, lb2, lb3;
                    D2_RSUM4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
                    d2_l[h0 + 0] = v_f32_mac_b(d2_l[h0 + 0], a0, lb0);
                    d2_l[h0 + 1] = v_f32_mac_b(d2_l[h0 + 1], a1, lb1);
                    d2_l[h0 + 2] = v_f32_mac_b(d2_l[h0 + 2], a2, lb2);
                    d2_l[h0 + 3] = v_f32_mac_b(d2_l[h0 + 3], a3, lb3);

                    d2_oe[0][h0 + 0] *= a0; d2_oo[0][h0 + 0] *= a0; d2_oe[1][h0 + 0] *= a0; d2_oo[1][h0 + 0] *= a0;
                    d2_oe[0][h0 + 1] *= a1; d2_oo[0][h0 + 1] *= a1; d2_oe[1][h0 + 1] *= a1; d2_oo[1][h0 + 1] *= a1;
                    d2_oe[0][h0 + 2] *= a2; d2_oo[0][h0 + 2] *= a2; d2_oe[1][h0 + 2] *= a2; d2_oo[1][h0 + 2] *= a2;
                    d2_oe[0][h0 + 3] *= a3; d2_oo[0][h0 + 3] *= a3; d2_oe[1][h0 + 3] *= a3; d2_oo[1][h0 + 3] *= a3;

                    bfloat128 pf0, pf1, pf2, pf3;
                    D2_PACK4_DG_G0(p0, p1, p2, p3, pf0, pf1, pf2, pf3);
                    d2_p_bf[h0 + 0] = pf0; d2_p_bf[h0 + 1] = pf1;
                    d2_p_bf[h0 + 2] = pf2; d2_p_bf[h0 + 3] = pf3;
                }

                // 4. Load 64 D=256 V vectors into inv_k_perm VLM slots
#pragma nounroll
                for (int b = 0; b < 8; ++b) {
                    const int kb = b << 3;
                    const int br = bitrev3[b];
                    const int s0 = sl_arr[kb + 0], s1 = sl_arr[kb + 1], s2 = sl_arr[kb + 2], s3 = sl_arr[kb + 3];
                    const int s4 = sl_arr[kb + 4], s5 = sl_arr[kb + 5], s6 = sl_arr[kb + 6], s7 = sl_arr[kb + 7];
                    const bfloat128 v0l = v_bf16_ld_tnsr_b((int5){0,   s0, kvg, 0, 0}, in2);
                    const bfloat128 v0h = v_bf16_ld_tnsr_b((int5){128, s0, kvg, 0, 0}, in2);
                    const bfloat128 v1l = v_bf16_ld_tnsr_b((int5){0,   s1, kvg, 0, 0}, in2);
                    const bfloat128 v1h = v_bf16_ld_tnsr_b((int5){128, s1, kvg, 0, 0}, in2);
                    const bfloat128 v2l = v_bf16_ld_tnsr_b((int5){0,   s2, kvg, 0, 0}, in2);
                    const bfloat128 v2h = v_bf16_ld_tnsr_b((int5){128, s2, kvg, 0, 0}, in2);
                    const bfloat128 v3l = v_bf16_ld_tnsr_b((int5){0,   s3, kvg, 0, 0}, in2);
                    const bfloat128 v3h = v_bf16_ld_tnsr_b((int5){128, s3, kvg, 0, 0}, in2);
                    const bfloat128 v4l = v_bf16_ld_tnsr_b((int5){0,   s4, kvg, 0, 0}, in2);
                    const bfloat128 v4h = v_bf16_ld_tnsr_b((int5){128, s4, kvg, 0, 0}, in2);
                    const bfloat128 v5l = v_bf16_ld_tnsr_b((int5){0,   s5, kvg, 0, 0}, in2);
                    const bfloat128 v5h = v_bf16_ld_tnsr_b((int5){128, s5, kvg, 0, 0}, in2);
                    const bfloat128 v6l = v_bf16_ld_tnsr_b((int5){0,   s6, kvg, 0, 0}, in2);
                    const bfloat128 v6h = v_bf16_ld_tnsr_b((int5){128, s6, kvg, 0, 0}, in2);
                    const bfloat128 v7l = v_bf16_ld_tnsr_b((int5){0,   s7, kvg, 0, 0}, in2);
                    const bfloat128 v7h = v_bf16_ld_tnsr_b((int5){128, s7, kvg, 0, 0}, in2);
                    d2_kv_lo[56 + br] = v7l; d2_kv_hi[56 + br] = v7h;
                    d2_kv_lo[40 + br] = v6l; d2_kv_hi[40 + br] = v6h;
                    d2_kv_lo[24 + br] = v5l; d2_kv_hi[24 + br] = v5h;
                    d2_kv_lo[8  + br] = v4l; d2_kv_hi[8  + br] = v4h;
                    d2_kv_lo[48 + br] = v3l; d2_kv_hi[48 + br] = v3h;
                    d2_kv_lo[32 + br] = v2l; d2_kv_hi[32 + br] = v2h;
                    d2_kv_lo[16 + br] = v1l; d2_kv_hi[16 + br] = v1h;
                    d2_kv_lo[0  + br] = v0l; d2_kv_hi[0  + br] = v0h;
                }

                // 5. 128-MAC/cycle v_bf16_mac_acc32_b PV Accumulation (ZERO v_convert_bf16_to_f32!)
#pragma nounroll
                for (int g = 0; g < 2; ++g) {
                    const int h0 = g << 2;
                    float128 o0l = {d2_oe[0][h0 + 0], d2_oo[0][h0 + 0]};
                    float128 o0h = {d2_oe[1][h0 + 0], d2_oo[1][h0 + 0]};
                    float128 o1l = {d2_oe[0][h0 + 1], d2_oo[0][h0 + 1]};
                    float128 o1h = {d2_oe[1][h0 + 1], d2_oo[1][h0 + 1]};
                    float128 o2l = {d2_oe[0][h0 + 2], d2_oo[0][h0 + 2]};
                    float128 o2h = {d2_oe[1][h0 + 2], d2_oo[1][h0 + 2]};
                    float128 o3l = {d2_oe[0][h0 + 3], d2_oo[0][h0 + 3]};
                    float128 o3h = {d2_oe[1][h0 + 3], d2_oo[1][h0 + 3]};
                    bfloat128 p0 = d2_p_bf[h0 + 0], p1 = d2_p_bf[h0 + 1];
                    bfloat128 p2 = d2_p_bf[h0 + 2], p3 = d2_p_bf[h0 + 3];

#pragma nounroll
                    for (int dg = 0; dg < 4; ++dg) {
                        const int kbase = dg << 4;
                        const bfloat128 d0 = v_bf16_mov_dual_group_all_b(p0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p0);
                        const bfloat128 d1 = v_bf16_mov_dual_group_all_b(p1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p1);
                        const bfloat128 d2 = v_bf16_mov_dual_group_all_b(p2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p2);
                        const bfloat128 d3 = v_bf16_mov_dual_group_all_b(p3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p3);
                        p0 = v_bf16_mov_dual_group_all_b(p0, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p0);
                        p1 = v_bf16_mov_dual_group_all_b(p1, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p1);
                        p2 = v_bf16_mov_dual_group_all_b(p2, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p2);
                        p3 = v_bf16_mov_dual_group_all_b(p3, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p3);

#pragma nounroll
                        for (int ll = 0; ll < 16; ll += 2) {
                            const bfloat128 vl0 = d2_kv_lo[kbase + ll + 0];
                            const bfloat128 vh0 = d2_kv_hi[kbase + ll + 0];
                            const uchar256 bm0 = (unsigned char)(0x80u | (unsigned int)(ll + 0));
                            const bfloat128 w0 = v_bf16_shuffle_b(d0, bm0, 0, d0);
                            const bfloat128 w1 = v_bf16_shuffle_b(d1, bm0, 0, d1);
                            const bfloat128 w2 = v_bf16_shuffle_b(d2, bm0, 0, d2);
                            const bfloat128 w3 = v_bf16_shuffle_b(d3, bm0, 0, d3);
                            o0l = v_bf16_mac_acc32_b(w0, vl0, o0l, 0); o0h = v_bf16_mac_acc32_b(w0, vh0, o0h, 0);
                            o1l = v_bf16_mac_acc32_b(w1, vl0, o1l, 0); o1h = v_bf16_mac_acc32_b(w1, vh0, o1h, 0);
                            o2l = v_bf16_mac_acc32_b(w2, vl0, o2l, 0); o2h = v_bf16_mac_acc32_b(w2, vh0, o2h, 0);
                            o3l = v_bf16_mac_acc32_b(w3, vl0, o3l, 0); o3h = v_bf16_mac_acc32_b(w3, vh0, o3h, 0);

                            const bfloat128 vl1 = d2_kv_lo[kbase + ll + 1];
                            const bfloat128 vh1 = d2_kv_hi[kbase + ll + 1];
                            const uchar256 bm1 = (unsigned char)(0x80u | (unsigned int)(ll + 1));
                            const bfloat128 u0 = v_bf16_shuffle_b(d0, bm1, 0, d0);
                            const bfloat128 u1 = v_bf16_shuffle_b(d1, bm1, 0, d1);
                            const bfloat128 u2 = v_bf16_shuffle_b(d2, bm1, 0, d2);
                            const bfloat128 u3 = v_bf16_shuffle_b(d3, bm1, 0, d3);
                            o0l = v_bf16_mac_acc32_b(u0, vl1, o0l, 0); o0h = v_bf16_mac_acc32_b(u0, vh1, o0h, 0);
                            o1l = v_bf16_mac_acc32_b(u1, vl1, o1l, 0); o1h = v_bf16_mac_acc32_b(u1, vh1, o1h, 0);
                            o2l = v_bf16_mac_acc32_b(u2, vl1, o2l, 0); o2h = v_bf16_mac_acc32_b(u2, vh1, o2h, 0);
                            o3l = v_bf16_mac_acc32_b(u3, vl1, o3l, 0); o3h = v_bf16_mac_acc32_b(u3, vh1, o3h, 0);
                        }
                    }

                    d2_oe[0][h0 + 0] = o0l.v1; d2_oo[0][h0 + 0] = o0l.v2;
                    d2_oe[1][h0 + 0] = o0h.v1; d2_oo[1][h0 + 0] = o0h.v2;
                    d2_oe[0][h0 + 1] = o1l.v1; d2_oo[0][h0 + 1] = o1l.v2;
                    d2_oe[1][h0 + 1] = o1h.v1; d2_oo[1][h0 + 1] = o1h.v2;
                    d2_oe[0][h0 + 2] = o2l.v1; d2_oo[0][h0 + 2] = o2l.v2;
                    d2_oe[1][h0 + 2] = o2h.v1; d2_oo[1][h0 + 2] = o2h.v2;
                    d2_oe[0][h0 + 3] = o3l.v1; d2_oo[0][h0 + 3] = o3l.v2;
                    d2_oe[1][h0 + 3] = o3h.v1; d2_oo[1][h0 + 3] = o3h.v2;
                }
            }

#if (Q4_GDEC2_MODE_MASK & 0x01)
            if (!is_split) {
                d2_finalize_write(r, kvg, skip_gate_mask, in5, out0);
            }
#endif
#if (Q4_GDEC2_MODE_MASK & 0x02)
            if (is_split) {
#pragma nounroll
                for (int h = 0; h < 8; ++h) {
                    v_f32_st_tnsr((int5){0,   h, sp, rg, 0}, out1, d2_oe[0][h]);
                    v_f32_st_tnsr((int5){64,  h, sp, rg, 0}, out1, d2_oo[0][h]);
                    v_f32_st_tnsr((int5){128, h, sp, rg, 0}, out1, d2_oe[1][h]);
                    v_f32_st_tnsr((int5){192, h, sp, rg, 0}, out1, d2_oo[1][h]);
                    v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out2, d2_m[h], 0, 0);
                    v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out3, d2_l[h], 0, 0);
                }
            }
#endif
        }
        return;
    }
#endif

#if (Q4_GDEC2_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: Exact Split-KV LSE Merge + Fused * sigmoid(gate) -> o_bf16 [4096, R] ----
        const int skip_gate_mask = flags & 16;
        const int sp_cnt = (p0 > 1) ? p0 : 1;

        for (int rg = start[1]; rg < end[1]; ++rg) {
            const int r = rg >> 1;
            const int kvg = rg & 1;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                d2_m[h] = neg_m;
                d2_l[h] = z0;
                d2_oe[0][h] = z0; d2_oo[0][h] = z0;
                d2_oe[1][h] = z0; d2_oo[1][h] = z0;
            }
#pragma nounroll
            for (int sp = 0; sp < sp_cnt; ++sp) {
                const float64 pm0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, sp, rg, 0, 0}, out2));
                const float64 pm1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){1, sp, rg, 0, 0}, out2));
                const float64 pm2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){2, sp, rg, 0, 0}, out2));
                const float64 pm3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, sp, rg, 0, 0}, out2));
                const float64 pm4 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){4, sp, rg, 0, 0}, out2));
                const float64 pm5 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){5, sp, rg, 0, 0}, out2));
                const float64 pm6 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){6, sp, rg, 0, 0}, out2));
                const float64 pm7 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){7, sp, rg, 0, 0}, out2));

                const float64 nm0 = v_f32_max_b(d2_m[0], pm0), nm1 = v_f32_max_b(d2_m[1], pm1);
                const float64 nm2 = v_f32_max_b(d2_m[2], pm2), nm3 = v_f32_max_b(d2_m[3], pm3);
                const float64 nm4 = v_f32_max_b(d2_m[4], pm4), nm5 = v_f32_max_b(d2_m[5], pm5);
                const float64 nm6 = v_f32_max_b(d2_m[6], pm6), nm7 = v_f32_max_b(d2_m[7], pm7);

                float64 a0, a1, a2, a3, b0, b1, b2, b3;
                D2_EXP2_4(d2_m[0] - nm0, d2_m[1] - nm1, d2_m[2] - nm2, d2_m[3] - nm3, a0, a1, a2, a3);
                D2_EXP2_4(pm0     - nm0, pm1     - nm1, pm2     - nm2, pm3     - nm3, b0, b1, b2, b3);
                float64 a4, a5, a6, a7, b4, b5, b6, b7;
                D2_EXP2_4(d2_m[4] - nm4, d2_m[5] - nm5, d2_m[6] - nm6, d2_m[7] - nm7, a4, a5, a6, a7);
                D2_EXP2_4(pm4     - nm4, pm5     - nm5, pm6     - nm6, pm7     - nm7, b4, b5, b6, b7);

                const float64 av[8]  = {a0, a1, a2, a3, a4, a5, a6, a7};
                const float64 bv[8]  = {b0, b1, b2, b3, b4, b5, b6, b7};
                const float64 nmv[8] = {nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7};
#pragma nounroll
                for (int h = 0; h < 8; ++h) {
                    const float64 pl = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){h, sp, rg, 0, 0}, out3));
                    d2_oe[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){0,   h, sp, rg, 0}, out1), d2_oe[0][h] * av[h]);
                    d2_oo[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){64,  h, sp, rg, 0}, out1), d2_oo[0][h] * av[h]);
                    d2_oe[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){128, h, sp, rg, 0}, out1), d2_oe[1][h] * av[h]);
                    d2_oo[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){192, h, sp, rg, 0}, out1), d2_oo[1][h] * av[h]);
                    d2_l[h] = v_f32_mac_b(bv[h], pl, d2_l[h] * av[h]);
                    d2_m[h] = nmv[h];
                }
            }
            d2_finalize_write(r, kvg, skip_gate_mask, in5, out0);
        }
        return;
    }
#endif
}
