// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Full Attention D = 256 (16 Q / 2 KV, 8:1 GQA) Decode (Dense & QSA Sparse + Split-KV)
//   + MME-Tiled Prefill Online Softmax + Prefill PV Accumulate/Finalize + Fused Sigmoid Gate
//   (100% LUT-free, small_vlm = 0, 80 KiB Large-VLM, split into L1I-resident < 28 KiB ELFs via Q4_FGQA_MODE_MASK!).
//
// Modes (`flags & 7`):
//   - Mode 0 (gqa_dec_d256_direct):
//       Single-pass Block-8 Pure-VRF FlashGQA D=256 decode for R in {1..8} queries, dense OR QSA sparse (max 2051 tokens!)
//       with fused * sigmoid(gate) -> o_bf16 [4096, R].
//       Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item & 1).
//   - Mode 1 (gqa_dec_d256_split):
//       Split-KV Phase 1 across 24 TPCs (dense OR QSA sparse) -> part_o [256, 8, n_splits, 2*R], part_m/l [8, n_splits, 2*R].
//       Grid: dim 1 = item in [0 .. 2 * R * n_splits)  (rg = item / n_splits, sp = item % n_splits).
//   - Mode 2 (gqa_dec_d256_merge):
//       Split-KV Phase 2 exact LSE merge across n_splits + fused * sigmoid(gate) -> o_bf16 [4096, R].
//       Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item & 1).
//   - Mode 3 (gqa_prefill_softmax_d256):
//       4-row-interleaved online softmax on MME QK score tile [Ck, 8*Rq, n_kvg] F32 (Ck <= 2048, multiple of 128)
//       -> BF16 p_out + F32 m_state, l_state, alpha_out. Supports full (0), causal (1), and sparse valid_len (2) masking!
//       Grid: dim 1 = g in [0 .. (Rows / 4) * n_kvg).
//   - Mode 4 (gqa_prefill_pv_finalize_d256):
//       4-row-interleaved D=256 PV accumulate (O = O*alpha + PV) and on final tile divide by l + multiply by sigmoid(gate),
//       transposing group-major [256, 8*Rq, 2] directly into flat out_bf16 [4096, Rq]!
//       Grid: dim 1 = g in [0 .. (Rows / 4) * n_kvg).
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0  in0    M0/1: q_in [256, 16, R] BF16       | M2: dummy                     | M3: s_in [Ck, 8*Rq, n_kvg] F32 | M4: pv_in [256, 8*Rq, n_kvg] F32
//   1  in1    M0/1: k_cache [256, cap, 2] BF16   | M2: dummy                     | M3: q_pos [Rq] I32             | M4: o_acc [256, 8*Rq, n_kvg] F32 (in/out)
//   2  in2    M0/1: v_cache [256, cap, 2] BF16   | M2: dummy                     | M3: dummy                      | M4: alpha_in [1, 8*Rq, n_kvg] F32
//   3  in3    M0/1: req_meta [4, R] I32          | M2: dummy                     | M3: dummy                      | M4: l_in [1, 8*Rq, n_kvg] F32
//               ([0]=n_blocks, [1]=tail_start, [2]=tail_cnt, [3]=total_tokens)
//   4  in4    M0/1: top_blocks [512, R] I32 (unread if !is_sparse) | M2/3/4: dummy
//   5  in5    M0/2/4: gate_in [4096, R] BF16 (unread if skip_gate) | M1/3: dummy
//   6  out0   M0/2/4: o_bf16 [4096, R] BF16      | M1: dummy                     | M3: p_out [Ck, 8*Rq, n_kvg] BF16
//   7  out1   M1/2: part_o [256, 8, n_splits, 2*R] F32 (even/odd layout)         | M3: m_state [1, 8*Rq, n_kvg] F32 | M4: dummy
//   8  out2   M1/2: part_m [8, n_splits, 2*R] F32                                | M3: l_state [1, 8*Rq, n_kvg] F32 | M4: dummy
//   9  out3   M1/2: part_l [8, n_splits, 2*R] F32                                | M3: alpha_out [1, 8*Rq, n_kvg] F32 | M4: dummy
//
// Scalar SRFs (3):
//   S0 float scale    (1.0f / sqrt(256.0f) = 0.0625f)
//   S1 int   p0       (M1/2: n_splits; M3: col_start)
//   S2 int   flags    (bits 0..2: mode [0..4];
//                      M0/1: bit 3 = is_sparse; M0/2: bit 4 = skip_gate;
//                      M3:   bit 3 = is_first, bits 4..5 = mask_mode [0=full, 1=causal, 2=sparse_valid_len];
//                      M4:   bit 3 = is_first, bit 4 = is_last, bit 5 = skip_gate)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_FGQA_MODE_MASK
#define Q4_FGQA_MODE_MASK 0x1f
#endif

#if (Q4_FGQA_MODE_MASK & 0x07)
// 22 KiB VLM for Decode D=256 (<= 80 KiB Large-VLM, small_vlm = 0!)
__local__ bfloat128 fg_q_lo[8];
__local__ bfloat128 fg_q_hi[8];
__local__ bfloat128 fg_k[2][8];
__local__ float64   fg_s[8];
__local__ float64   fg_oe[2][8];
__local__ float64   fg_oo[2][8];
__local__ float64   fg_m[8];
__local__ float64   fg_l[8];
#endif

#if (Q4_FGQA_MODE_MASK & 0x08)
// 32 KiB VLM for Prefill Online Softmax (4 rows x 32 float64 = 2048 F32 cols max, small_vlm = 0!)
#define FG_PF_MAX_V64 32
__local__ float64 fg_pf_s[4][FG_PF_MAX_V64];
#endif

// 4-way interleaved LUT-free biased exp2(X) for X <= 0 (used in Decode & Prefill online softmax!)
#define FG_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                  \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                      \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                      \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                      \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;           \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                                \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                              \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                              \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                              \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                              \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                     \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                           \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                           \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                           \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                           \
} while (0)

// 4-way interleaved LUT-free sigmoid(x) = 1 / (1 + exp(-x))
#define FG_SIGMOID4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                            \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b((X0), -87.0f), 87.0f);                                 \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b((X1), -87.0f), 87.0f);                                 \
    const float64 xc2_ = v_f32_min_b(v_f32_max_b((X2), -87.0f), 87.0f);                                 \
    const float64 xc3_ = v_f32_min_b(v_f32_max_b((X3), -87.0f), 87.0f);                                 \
    const float64 t0_ = v_f32_mac_b(xc0_, -1.4426950408889634f, (float64)127.0f);                       \
    const float64 t1_ = v_f32_mac_b(xc1_, -1.4426950408889634f, (float64)127.0f);                       \
    const float64 t2_ = v_f32_mac_b(xc2_, -1.4426950408889634f, (float64)127.0f);                       \
    const float64 t3_ = v_f32_mac_b(xc3_, -1.4426950408889634f, (float64)127.0f);                       \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);             \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);             \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                      \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                      \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                     \
    const float64 d0_ = 1.0f + p0_ * as_float64(b0_);                                                   \
    const float64 d1_ = 1.0f + p1_ * as_float64(b1_);                                                   \
    const float64 d2_ = 1.0f + p2_ * as_float64(b2_);                                                   \
    const float64 d3_ = 1.0f + p3_ * as_float64(b3_);                                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                        \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                        \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                                  \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                                  \
    e2_ = e2_ * v_f32_mac_b(-d2_, e2_, (float64)2.0f);                                                  \
    e3_ = e3_ * v_f32_mac_b(-d3_, e3_, (float64)2.0f);                                                  \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                                  \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                                  \
    e2_ = e2_ * v_f32_mac_b(-d2_, e2_, (float64)2.0f);                                                  \
    e3_ = e3_ * v_f32_mac_b(-d3_, e3_, (float64)2.0f);                                                  \
    (O0) = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                                \
    (O1) = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                                \
    (O2) = v_f32_mac_b(e2_, v_f32_mac_b(-d2_, e2_, (float64)1.0f), e2_);                                \
    (O3) = v_f32_mac_b(e3_, v_f32_mac_b(-d3_, e3_, (float64)1.0f), e3_);                                \
} while (0)

#if (Q4_FGQA_MODE_MASK & 0x10)
#define FG_RCP4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                    \
    const float64 n0_ = -(X0), n1_ = -(X1), n2_ = -(X2), n3_ = -(X3);                                   \
    float64 y0_ = as_float64((int64)0x7ef311c3 - as_int64((X0)));                                       \
    float64 y1_ = as_float64((int64)0x7ef311c3 - as_int64((X1)));                                       \
    float64 y2_ = as_float64((int64)0x7ef311c3 - as_int64((X2)));                                       \
    float64 y3_ = as_float64((int64)0x7ef311c3 - as_int64((X3)));                                       \
    y0_ = y0_ * v_f32_mac_b(n0_, y0_, (float64)2.0f);                                                   \
    y1_ = y1_ * v_f32_mac_b(n1_, y1_, (float64)2.0f);                                                   \
    y2_ = y2_ * v_f32_mac_b(n2_, y2_, (float64)2.0f);                                                   \
    y3_ = y3_ * v_f32_mac_b(n3_, y3_, (float64)2.0f);                                                   \
    y0_ = y0_ * v_f32_mac_b(n0_, y0_, (float64)2.0f);                                                   \
    y1_ = y1_ * v_f32_mac_b(n1_, y1_, (float64)2.0f);                                                   \
    y2_ = y2_ * v_f32_mac_b(n2_, y2_, (float64)2.0f);                                                   \
    y3_ = y3_ * v_f32_mac_b(n3_, y3_, (float64)2.0f);                                                   \
    (O0) = v_f32_mac_b(y0_, v_f32_mac_b(n0_, y0_, (float64)1.0f), y0_);                                 \
    (O1) = v_f32_mac_b(y1_, v_f32_mac_b(n1_, y1_, (float64)1.0f), y1_);                                 \
    (O2) = v_f32_mac_b(y2_, v_f32_mac_b(n2_, y2_, (float64)1.0f), y2_);                                 \
    (O3) = v_f32_mac_b(y3_, v_f32_mac_b(n3_, y3_, (float64)1.0f), y3_);                                 \
} while (0)
#endif

#if (Q4_FGQA_MODE_MASK & 0x03)
// 2-Head x 4-KV D=256 Dot-Product Reduction (accumulates BOTH 128-dim halves BEFORE horizontal fold!)
static inline float64_pair_t fg_dot4_2h_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi,
    int kbase)
{
    const float128 z128 = {0};
    float128 p0a = v_bf16_mac_acc32_b(qa_lo, fg_k[0][kbase + 0], z128, 0);
    float128 p0b = v_bf16_mac_acc32_b(qb_lo, fg_k[0][kbase + 0], z128, 0);
    p0a          = v_bf16_mac_acc32_b(qa_hi, fg_k[1][kbase + 0], p0a,  0);
    p0b          = v_bf16_mac_acc32_b(qb_hi, fg_k[1][kbase + 0], p0b,  0);

    float128 p1a = v_bf16_mac_acc32_b(qa_lo, fg_k[0][kbase + 1], z128, 0);
    float128 p1b = v_bf16_mac_acc32_b(qb_lo, fg_k[0][kbase + 1], z128, 0);
    p1a          = v_bf16_mac_acc32_b(qa_hi, fg_k[1][kbase + 1], p1a,  0);
    p1b          = v_bf16_mac_acc32_b(qb_hi, fg_k[1][kbase + 1], p1b,  0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    float128 p2a = v_bf16_mac_acc32_b(qa_lo, fg_k[0][kbase + 2], z128, 0);
    float128 p2b = v_bf16_mac_acc32_b(qb_lo, fg_k[0][kbase + 2], z128, 0);
    p2a          = v_bf16_mac_acc32_b(qa_hi, fg_k[1][kbase + 2], p2a,  0);
    p2b          = v_bf16_mac_acc32_b(qb_hi, fg_k[1][kbase + 2], p2b,  0);

    float128 p3a = v_bf16_mac_acc32_b(qa_lo, fg_k[0][kbase + 3], z128, 0);
    float128 p3b = v_bf16_mac_acc32_b(qb_lo, fg_k[0][kbase + 3], z128, 0);
    p3a          = v_bf16_mac_acc32_b(qa_hi, fg_k[1][kbase + 3], p3a,  0);
    p3b          = v_bf16_mac_acc32_b(qb_hi, fg_k[1][kbase + 3], p3b,  0);

    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3b);

    float64 ua = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0a);
    float64 ub = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0b);
    float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0a);
    float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0b);
    ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ua);
    ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ub);
    va = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), va);
    vb = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), vb);
    float64_pair_t res = {ua + va, ub + vb};
    return res;
}

static inline float64_pair_t fg_dot8_pack2_d256(
    int ha, int hb, const float kl, const int blk_len,
    const int64 lane_mod8, const int64 lane_mod4,
    const uchar256 m4, const uchar256 m2, const uchar256 m1,
    const float64 neg_m)
{
    const float64_pair_t p0 = fg_dot4_2h_d256(fg_q_lo[ha], fg_q_hi[ha], fg_q_lo[hb], fg_q_hi[hb], 0);
    const float64_pair_t p1 = fg_dot4_2h_d256(fg_q_lo[ha], fg_q_hi[ha], fg_q_lo[hb], fg_q_hi[hb], 4);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;

    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, ba0);
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, bb0);
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, ba1);
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, bb1);

    ba0 += v_f32_shuffle_b(ba0, m4, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m4, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m4, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m4, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m2, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m2, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m2, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m2, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m1, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m1, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m1, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m1, 0, bb1);

    const float64 a0 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba0);
    const float64 b0 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb0);
    const float64 a4 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba1);
    const float64 b4 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb1);

    const float64 a1 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba0);
    const float64 b1 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb0);
    const float64 a5 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba1);
    const float64 b5 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb1);
    float64 sa03 = v_f32_sel_eq_i32_b(lane_mod4, 1, a1, a0);
    float64 sb03 = v_f32_sel_eq_i32_b(lane_mod4, 1, b1, b0);
    float64 sa47 = v_f32_sel_eq_i32_b(lane_mod4, 1, a5, a4);
    float64 sb47 = v_f32_sel_eq_i32_b(lane_mod4, 1, b5, b4);

    const float64 a2 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba0);
    const float64 b2 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb0);
    const float64 a6 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba1);
    const float64 b6 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 2, a2, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 2, b2, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 2, a6, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 2, b6, sb47);

    const float64 a3 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba0);
    const float64 b3 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb0);
    const float64 a7 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba1);
    const float64 b7 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 3, a3, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 3, b3, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 3, a7, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 3, b7, sb47);

    float64 sa = v_f32_sel_less_i32_b(lane_mod8, 4, sa03, sa47) * kl;
    float64 sb = v_f32_sel_less_i32_b(lane_mod8, 4, sb03, sb47) * kl;
    if (blk_len < 8) {
        sa = v_f32_sel_less_i32_b(lane_mod8, blk_len, sa, neg_m);
        sb = v_f32_sel_less_i32_b(lane_mod8, blk_len, sb, neg_m);
    }
    float64_pair_t res = {sa, sb};
    return res;
}

#define FG_MAX8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                  \
    float64 a0_ = v_f32_max_b((V0), v_f32_shuffle_b((V0), m4, 0, (V0)));                                \
    float64 a1_ = v_f32_max_b((V1), v_f32_shuffle_b((V1), m4, 0, (V1)));                                \
    float64 a2_ = v_f32_max_b((V2), v_f32_shuffle_b((V2), m4, 0, (V2)));                                \
    float64 a3_ = v_f32_max_b((V3), v_f32_shuffle_b((V3), m4, 0, (V3)));                                \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m2, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m2, 0, a3_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m1, 0, a2_));                                          \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m1, 0, a3_));                                          \
} while (0)

#define FG_SUM8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                  \
    float64 a0_ = (V0) + v_f32_shuffle_b((V0), m4, 0, (V0));                                            \
    float64 a1_ = (V1) + v_f32_shuffle_b((V1), m4, 0, (V1));                                            \
    float64 a2_ = (V2) + v_f32_shuffle_b((V2), m4, 0, (V2));                                            \
    float64 a3_ = (V3) + v_f32_shuffle_b((V3), m4, 0, (V3));                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m2, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m2, 0, a3_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
    (O2) = a2_ + v_f32_shuffle_b(a2_, m1, 0, a2_);                                                      \
    (O3) = a3_ + v_f32_shuffle_b(a3_, m1, 0, a3_);                                                      \
} while (0)
#endif

#if (Q4_FGQA_MODE_MASK & 0x05)
// Finalize 8 heads of KV group `kvg` for query `r` (div by l + fused * sigmoid(gate) -> o_bf16 [4096, R]).
static inline void fg_dec_finalize_write(
    int r, int kvg, int skip_gate_mask,
    tensor gate_in, tensor o_bf16)
{
    const int h_base = kvg << 3;
#pragma nounroll
    for (int h = 0; h < 8; ++h) {
        const float64 il = dm_rcp(v_f32_max_b(fg_l[h], 1.0e-30f));
        float64 e0 = fg_oe[0][h] * il;
        float64 o0 = fg_oo[0][h] * il;
        float64 e1 = fg_oe[1][h] * il;
        float64 o1 = fg_oo[1][h] * il;
        const int col = (h_base + h) << 8;
        if (skip_gate_mask == 0) {
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, gate_in));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, gate_in));
            float64 s0, s1, s2, s3;
            FG_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            e0 *= s0; o0 *= s1; e1 *= s2; o1 *= s3;
        }
        v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e0, o0}));
        v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e1, o1}));
    }
}
#endif

#if (Q4_FGQA_MODE_MASK & 0x08)
#define FG_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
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
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh4, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh4, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh4, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh4, 0, a3_));                                          \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh2, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh2, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh2, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh2, 0, a3_));                                          \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh1, 0, a0_));                                         \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh1, 0, a1_));                                         \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh1, 0, a2_));                                         \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh1, 0, a3_));                                         \
} while (0)

#define FG_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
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
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                     \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                     \
} while (0)
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float scale, int p0, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    const float log2e = 1.44269504088896341f;
    const float kl = scale * log2e;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    (void)mode; (void)log2e; (void)kl; (void)z0; (void)neg_m; (void)p0;

#if (Q4_FGQA_MODE_MASK & 0x03)
    if (mode == 0 || mode == 1) {
        // ---- Modes 0 & 1: FlashGQA D=256 Decode (Direct & Split-KV Phase 1, Dense & QSA Sparse!) ----
#if (Q4_FGQA_MODE_MASK == 2)
        const int is_split = 1;
#else
        const int is_split = (mode == 1);
#endif
        const int is_sparse = flags & 8;
        const int skip_gate_mask = flags & 16;
        (void)skip_gate_mask;
        const int sp_cnt = (is_split && p0 > 1) ? p0 : 1;

        const uint64 raw_lid = read_lane_id_4b_b();
        const uint64 lanes8 = raw_lid & 7u;
        const int64 lane_mod8 = as_int64(lanes8);
        const int64 lane_mod4 = as_int64(raw_lid & 3u);
        const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);
        const bfloat128 zbf = (bfloat128)0;

        for (int item = start[1]; item < end[1]; ++item) {
            const int rg  = (!is_split) ? item : (item / sp_cnt);
            const int sp  = (!is_split) ? 0    : (item - rg * sp_cnt);
            const int r   = rg >> 1;
            const int kvg = rg & 1;
            const int h_base = kvg << 3;

            const int n_blocks   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in3));
            const int tail_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in3));
            const int total_toks = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, in3));
            const int blk_toks   = n_blocks << 2;

            int t_beg = 0, t_end = total_toks;
            if (is_split) {
                t_beg = (total_toks * sp) / sp_cnt;
                t_end = (total_toks * (sp + 1)) / sp_cnt;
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
                fg_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h_base + h, r, 0, 0}, in0);
                fg_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h_base + h, r, 0, 0}, in0);
                fg_oe[0][h] = z0; fg_oo[0][h] = z0;
                fg_oe[1][h] = z0; fg_oo[1][h] = z0;
                fg_m[h] = neg_m;
                fg_l[h] = z0;
            }

            int sl_arr[8];
#pragma nounroll
            for (int t = t_beg; t < t_end; t += 8) {
                const int blk_len = (t_end - t < 8) ? (t_end - t) : 8;

                // Resolve up to 8 KV slots (dense or QSA sparse 4-token blocks + tail)
                if (is_sparse == 0) {
#pragma nounroll
                    for (int j = 0; j < 8; ++j) sl_arr[j] = t + j;
                } else if (blk_len == 8 && (t & 3) == 0 && (t + 8 <= blk_toks)) {
                    // Fast aligned QSA sparse path: 2 block lookups -> 8 KV slots!
                    const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){(t >> 2) + 0, r, 0, 0, 0}, in4)) << 2;
                    const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){(t >> 2) + 1, r, 0, 0, 0}, in4)) << 2;
                    sl_arr[0] = b0 + 0; sl_arr[1] = b0 + 1; sl_arr[2] = b0 + 2; sl_arr[3] = b0 + 3;
                    sl_arr[4] = b1 + 0; sl_arr[5] = b1 + 1; sl_arr[6] = b1 + 2; sl_arr[7] = b1 + 3;
                } else {
#pragma nounroll
                    for (int j = 0; j < blk_len; ++j) {
                        const int idx = t + j;
                        if (idx < blk_toks) {
                            const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){idx >> 2, r, 0, 0, 0}, in4));
                            sl_arr[j] = (b << 2) + (idx & 3);
                        } else {
                            sl_arr[j] = tail_start + (idx - blk_toks);
                        }
                    }
                }

                // Pass A0: Preload up to 8 D=256 K vectors into VLM
#pragma nounroll
                for (int j = 0; j < 8; ++j) {
                    if (j < blk_len) {
                        const int sl = sl_arr[j];
                        fg_k[0][j] = v_bf16_ld_tnsr_b((int5){0,   sl, kvg, 0, 0}, in1);
                        fg_k[1][j] = v_bf16_ld_tnsr_b((int5){128, sl, kvg, 0, 0}, in1);
                    } else {
                        fg_k[0][j] = zbf;
                        fg_k[1][j] = zbf;
                    }
                }

                // Pass A1: 2-Head x 8-KV D=256 Dot-Product Reduction
#pragma nounroll
                for (int h = 0; h < 8; h += 2) {
                    const float64_pair_t spv = fg_dot8_pack2_d256(
                        h, h + 1, kl, blk_len, lane_mod8, lane_mod4, m4, m2, m1, neg_m);
                    fg_s[h]     = spv.v1;
                    fg_s[h + 1] = spv.v2;
                }
                const float64 s0 = fg_s[0], s1 = fg_s[1], s2 = fg_s[2], s3 = fg_s[3];
                const float64 s4 = fg_s[4], s5 = fg_s[5], s6 = fg_s[6], s7 = fg_s[7];

                // Online Block-8 Softmax
                float64 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
                FG_MAX8_4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);
                FG_MAX8_4(s4, s5, s6, s7, mb4, mb5, mb6, mb7);

                const float64 om0 = fg_m[0], om1 = fg_m[1], om2 = fg_m[2], om3 = fg_m[3];
                const float64 om4 = fg_m[4], om5 = fg_m[5], om6 = fg_m[6], om7 = fg_m[7];
                const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
                const float64 nm4 = v_f32_max_b(om4, mb4), nm5 = v_f32_max_b(om5, mb5);
                const float64 nm6 = v_f32_max_b(om6, mb6), nm7 = v_f32_max_b(om7, mb7);
                fg_m[0] = nm0; fg_m[1] = nm1; fg_m[2] = nm2; fg_m[3] = nm3;
                fg_m[4] = nm4; fg_m[5] = nm5; fg_m[6] = nm6; fg_m[7] = nm7;

                float64 a0, a1, a2, a3, a4, a5, a6, a7;
                FG_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);
                FG_EXP2_4(om4 - nm4, om5 - nm5, om6 - nm6, om7 - nm7, a4, a5, a6, a7);

                float64 p0, p1, p2, p3, p4, p5, p6, p7;
                FG_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
                FG_EXP2_4(s4 - nm4, s5 - nm5, s6 - nm6, s7 - nm7, p4, p5, p6, p7);

                float64 lb0, lb1, lb2, lb3, lb4, lb5, lb6, lb7;
                FG_SUM8_4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
                FG_SUM8_4(p4, p5, p6, p7, lb4, lb5, lb6, lb7);
                fg_l[0] = v_f32_mac_b(fg_l[0], a0, lb0); fg_l[1] = v_f32_mac_b(fg_l[1], a1, lb1);
                fg_l[2] = v_f32_mac_b(fg_l[2], a2, lb2); fg_l[3] = v_f32_mac_b(fg_l[3], a3, lb3);
                fg_l[4] = v_f32_mac_b(fg_l[4], a4, lb4); fg_l[5] = v_f32_mac_b(fg_l[5], a5, lb5);
                fg_l[6] = v_f32_mac_b(fg_l[6], a6, lb6); fg_l[7] = v_f32_mac_b(fg_l[7], a7, lb7);

                // Pass B: Preload V[0..blk_len-1] (both D=0..127 & D=128..255) into dead fg_k[0..1]!
#pragma nounroll
                for (int j = 0; j < blk_len; ++j) {
                    const int sl = sl_arr[j];
                    fg_k[0][j] = v_bf16_ld_tnsr_b((int5){0,   sl, kvg, 0, 0}, in2);
                    fg_k[1][j] = v_bf16_ld_tnsr_b((int5){128, sl, kvg, 0, 0}, in2);
                }

                // Compact zero-spill 2-half P * V loop (saves ~8 KiB .text while keeping 24 VRF regs live!)
#pragma nounroll
                for (int hf = 0; hf < 2; ++hf) {
                    float64 oe0 = fg_oe[hf][0] * a0, oo0 = fg_oo[hf][0] * a0;
                    float64 oe1 = fg_oe[hf][1] * a1, oo1 = fg_oo[hf][1] * a1;
                    float64 oe2 = fg_oe[hf][2] * a2, oo2 = fg_oo[hf][2] * a2;
                    float64 oe3 = fg_oe[hf][3] * a3, oo3 = fg_oo[hf][3] * a3;
                    float64 oe4 = fg_oe[hf][4] * a4, oo4 = fg_oo[hf][4] * a4;
                    float64 oe5 = fg_oe[hf][5] * a5, oo5 = fg_oo[hf][5] * a5;
                    float64 oe6 = fg_oe[hf][6] * a6, oo6 = fg_oo[hf][6] * a6;
                    float64 oe7 = fg_oe[hf][7] * a7, oo7 = fg_oo[hf][7] * a7;
#pragma nounroll
                    for (int j = 0; j < blk_len; ++j) {
                        const float64_pair_t vv = v_convert_bf16_to_f32_all_b(fg_k[hf][j]);
                        const uchar256 bj = (unsigned char)(0x80u | (unsigned int)j);
                        const float64 w0 = v_f32_shuffle_b(p0, bj, 0, p0);
                        const float64 w1 = v_f32_shuffle_b(p1, bj, 0, p1);
                        const float64 w2 = v_f32_shuffle_b(p2, bj, 0, p2);
                        const float64 w3 = v_f32_shuffle_b(p3, bj, 0, p3);
                        const float64 w4 = v_f32_shuffle_b(p4, bj, 0, p4);
                        const float64 w5 = v_f32_shuffle_b(p5, bj, 0, p5);
                        const float64 w6 = v_f32_shuffle_b(p6, bj, 0, p6);
                        const float64 w7 = v_f32_shuffle_b(p7, bj, 0, p7);
                        oe0 = v_f32_mac_b(w0, vv.v1, oe0); oo0 = v_f32_mac_b(w0, vv.v2, oo0);
                        oe1 = v_f32_mac_b(w1, vv.v1, oe1); oo1 = v_f32_mac_b(w1, vv.v2, oo1);
                        oe2 = v_f32_mac_b(w2, vv.v1, oe2); oo2 = v_f32_mac_b(w2, vv.v2, oo2);
                        oe3 = v_f32_mac_b(w3, vv.v1, oe3); oo3 = v_f32_mac_b(w3, vv.v2, oo3);
                        oe4 = v_f32_mac_b(w4, vv.v1, oe4); oo4 = v_f32_mac_b(w4, vv.v2, oo4);
                        oe5 = v_f32_mac_b(w5, vv.v1, oe5); oo5 = v_f32_mac_b(w5, vv.v2, oo5);
                        oe6 = v_f32_mac_b(w6, vv.v1, oe6); oo6 = v_f32_mac_b(w6, vv.v2, oo6);
                        oe7 = v_f32_mac_b(w7, vv.v1, oe7); oo7 = v_f32_mac_b(w7, vv.v2, oo7);
                    }
                    fg_oe[hf][0] = oe0; fg_oo[hf][0] = oo0; fg_oe[hf][1] = oe1; fg_oo[hf][1] = oo1;
                    fg_oe[hf][2] = oe2; fg_oo[hf][2] = oo2; fg_oe[hf][3] = oe3; fg_oo[hf][3] = oo3;
                    fg_oe[hf][4] = oe4; fg_oo[hf][4] = oo4; fg_oe[hf][5] = oe5; fg_oo[hf][5] = oo5;
                    fg_oe[hf][6] = oe6; fg_oo[hf][6] = oo6; fg_oe[hf][7] = oe7; fg_oo[hf][7] = oo7;
                }
            }

#if (Q4_FGQA_MODE_MASK & 0x01)
            if (!is_split) {
                fg_dec_finalize_write(r, kvg, skip_gate_mask, in5, out0);
            }
#endif
#if (Q4_FGQA_MODE_MASK & 0x02)
            if (is_split) {
#pragma nounroll
                for (int h = 0; h < 8; ++h) {
                    v_f32_st_tnsr((int5){0,   h, sp, rg, 0}, out1, fg_oe[0][h]);
                    v_f32_st_tnsr((int5){64,  h, sp, rg, 0}, out1, fg_oo[0][h]);
                    v_f32_st_tnsr((int5){128, h, sp, rg, 0}, out1, fg_oe[1][h]);
                    v_f32_st_tnsr((int5){192, h, sp, rg, 0}, out1, fg_oo[1][h]);
                    v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out2, fg_m[h], 0, 0);
                    v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out3, fg_l[h], 0, 0);
                }
            }
#endif
        }
        return;
    }
#endif

#if (Q4_FGQA_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: Split-KV Phase 2 Exact LSE Merge + Fused * sigmoid(gate) -> o_bf16 [4096, R] ----
        const int skip_gate_mask = flags & 16;
        const int sp_cnt = (p0 > 1) ? p0 : 1;

        for (int rg = start[1]; rg < end[1]; ++rg) {
            const int r = rg >> 1;
            const int kvg = rg & 1;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                fg_m[h] = neg_m;
                fg_l[h] = z0;
                fg_oe[0][h] = z0; fg_oo[0][h] = z0;
                fg_oe[1][h] = z0; fg_oo[1][h] = z0;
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

                const float64 nm0 = v_f32_max_b(fg_m[0], pm0), nm1 = v_f32_max_b(fg_m[1], pm1);
                const float64 nm2 = v_f32_max_b(fg_m[2], pm2), nm3 = v_f32_max_b(fg_m[3], pm3);
                const float64 nm4 = v_f32_max_b(fg_m[4], pm4), nm5 = v_f32_max_b(fg_m[5], pm5);
                const float64 nm6 = v_f32_max_b(fg_m[6], pm6), nm7 = v_f32_max_b(fg_m[7], pm7);

                float64 a0, a1, a2, a3, b0, b1, b2, b3;
                FG_EXP2_4(fg_m[0] - nm0, fg_m[1] - nm1, fg_m[2] - nm2, fg_m[3] - nm3, a0, a1, a2, a3);
                FG_EXP2_4(pm0     - nm0, pm1     - nm1, pm2     - nm2, pm3     - nm3, b0, b1, b2, b3);
                float64 a4, a5, a6, a7, b4, b5, b6, b7;
                FG_EXP2_4(fg_m[4] - nm4, fg_m[5] - nm5, fg_m[6] - nm6, fg_m[7] - nm7, a4, a5, a6, a7);
                FG_EXP2_4(pm4     - nm4, pm5     - nm5, pm6     - nm6, pm7     - nm7, b4, b5, b6, b7);

                const float64 av[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
                const float64 bv[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
                const float64 nmv[8] = {nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7};
#pragma nounroll
                for (int h = 0; h < 8; ++h) {
                    const float64 pl = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){h, sp, rg, 0, 0}, out3));
                    fg_oe[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){0,   h, sp, rg, 0}, out1), fg_oe[0][h] * av[h]);
                    fg_oo[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){64,  h, sp, rg, 0}, out1), fg_oo[0][h] * av[h]);
                    fg_oe[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){128, h, sp, rg, 0}, out1), fg_oe[1][h] * av[h]);
                    fg_oo[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){192, h, sp, rg, 0}, out1), fg_oo[1][h] * av[h]);
                    fg_l[h] = v_f32_mac_b(bv[h], pl, fg_l[h] * av[h]);
                    fg_m[h] = nmv[h];
                }
            }
            fg_dec_finalize_write(r, kvg, skip_gate_mask, in5, out0);
        }
        return;
    }
#endif

#if (Q4_FGQA_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: gqa_prefill_softmax_d256 (F32 [Ck, 8*Rq, n_kvg] -> BF16 p_out + F32 m, l, alpha) ----
        const int Ck = get_dim_size(in0, 0);
        const int Rows = get_dim_size(in0, 1);
        const int n_rg = Rows >> 2;
        const int total_v64 = Ck >> 6;
        const int is_first  = (flags >> 3) & 1;
        const int mask_mode = (flags >> 4) & 3;  // 0=full, 1=causal (col_start+c <= q_pos), 2=sparse valid_len (c < q_pos-col_start)
        const int col_start = p0;

        const uint64 raw_lid = read_lane_id_4b_b();
        const int64 lane64 = as_int64(raw_lid);
        const uint64 lanes8 = raw_lid & 7u;
        const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 sh4 = *((const uchar256*)&c4_u);
        const uchar256 sh2 = *((const uchar256*)&c2_u);
        const uchar256 sh1 = *((const uchar256*)&c1_u);
        const bfloat128 z_bf = (bfloat128)0;

        for (int g = start[1]; g < end[1]; ++g) {
            const int kvg = (n_rg > 0) ? (g / n_rg) : 0;
            const int rg  = g - kvg * n_rg;
            const int r0 = rg << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;

            int col_hi = Ck;
            if (mask_mode != 0) {
                const int qp = s_i32_ld_g((__global__ int*)gen_addr((int5){rg >> 1, 0, 0, 0, 0}, in1));
                int vis = (mask_mode == 1) ? (qp + 1 - col_start) : (qp - col_start);
                if (vis < 0) vis = 0;
                if (vis > Ck) vis = Ck;
                col_hi = vis;
            }

            if (col_hi <= 0) {
#pragma nounroll
                for (int v = 0; v < total_v64; v += 2) {
                    const int c = v << 6;
                    v_bf16_st_tnsr((int5){c, r0, kvg, 0, 0}, out0, z_bf);
                    v_bf16_st_tnsr((int5){c, r1, kvg, 0, 0}, out0, z_bf);
                    v_bf16_st_tnsr((int5){c, r2, kvg, 0, 0}, out0, z_bf);
                    v_bf16_st_tnsr((int5){c, r3, kvg, 0, 0}, out0, z_bf);
                }
                if (is_first) {
                    v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out1, neg_m, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out1, neg_m, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out1, neg_m, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out1, neg_m, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out2, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out2, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out2, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out2, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out3, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out3, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out3, z0,    0, 0);
                    v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out3, z0,    0, 0);
                } else {
                    const float64 one = 1.0f;
                    v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out3, one, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out3, one, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out3, one, 0, 0);
                    v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out3, one, 0, 0);
                }
                continue;
            }

            const int v_end = (col_hi + 63) >> 6;
            const int v_end_even = (v_end + 1) & ~1;
            float64 bm0 = neg_m, bm1 = neg_m, bm2 = neg_m, bm3 = neg_m;

            // Pass 1: Load F32 scores * kl into VLM + track 4-way tile max (log2 units!)
#pragma nounroll
            for (int v = 0; v < v_end; ++v) {
                const int c = v << 6;
                float64 x0 = v_f32_ld_tnsr_b((int5){c, r0, kvg, 0, 0}, in0) * kl;
                float64 x1 = v_f32_ld_tnsr_b((int5){c, r1, kvg, 0, 0}, in0) * kl;
                float64 x2 = v_f32_ld_tnsr_b((int5){c, r2, kvg, 0, 0}, in0) * kl;
                float64 x3 = v_f32_ld_tnsr_b((int5){c, r3, kvg, 0, 0}, in0) * kl;
                if (c + 64 > col_hi) {
                    const bool64 ok = v_i32_cmp_less_b(lane64 + c, col_hi);
                    x0 = v_f32_mov_vb(x0, 0, neg_m, ok, 0);
                    x1 = v_f32_mov_vb(x1, 0, neg_m, ok, 0);
                    x2 = v_f32_mov_vb(x2, 0, neg_m, ok, 0);
                    x3 = v_f32_mov_vb(x3, 0, neg_m, ok, 0);
                }
                fg_pf_s[0][v] = x0; fg_pf_s[1][v] = x1;
                fg_pf_s[2][v] = x2; fg_pf_s[3][v] = x3;
                bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
                bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
            }
            if (v_end < v_end_even) {
                fg_pf_s[0][v_end] = neg_m; fg_pf_s[1][v_end] = neg_m;
                fg_pf_s[2][v_end] = neg_m; fg_pf_s[3][v_end] = neg_m;
            }

            float64 mt0, mt1, mt2, mt3;
            FG_RMAX4(bm0, bm1, bm2, bm3, mt0, mt1, mt2, mt3);

            float64 mn0 = mt0, mn1 = mt1, mn2 = mt2, mn3 = mt3;
            float64 lp0 = z0, lp1 = z0, lp2 = z0, lp3 = z0;
            float64 al0 = z0, al1 = z0, al2 = z0, al3 = z0;
            if (!is_first) {
                const float64 mo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out1));
                const float64 mo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out1));
                const float64 mo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out1));
                const float64 mo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out1));
                const float64 lo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, out2));
                const float64 lo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, out2));
                const float64 lo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, kvg, 0, 0}, out2));
                const float64 lo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, kvg, 0, 0}, out2));
                mn0 = v_f32_max_b(mo0, mt0); mn1 = v_f32_max_b(mo1, mt1);
                mn2 = v_f32_max_b(mo2, mt2); mn3 = v_f32_max_b(mo3, mt3);
                FG_EXP2_4(mo0 - mn0, mo1 - mn1, mo2 - mn2, mo3 - mn3, al0, al1, al2, al3);
                lp0 = lo0 * al0; lp1 = lo1 * al1; lp2 = lo2 * al2; lp3 = lo3 * al3;
            }
            v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out1, mn0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out1, mn1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out1, mn2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out1, mn3, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out3, al0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out3, al1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out3, al2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out3, al3, 0, 0);

            // Pass 2: 4-way FP32 exp2 -> linear BF16 p_out + exact FP32 sum
            float64 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma nounroll
            for (int v = 0; v < v_end_even; v += 2) {
                float64 a0, a1, a2, a3, b0, b1, b2, b3;
                FG_EXP2_4(fg_pf_s[0][v]     - mn0, fg_pf_s[1][v]     - mn1,
                          fg_pf_s[2][v]     - mn2, fg_pf_s[3][v]     - mn3, a0, a1, a2, a3);
                FG_EXP2_4(fg_pf_s[0][v + 1] - mn0, fg_pf_s[1][v + 1] - mn1,
                          fg_pf_s[2][v + 1] - mn2, fg_pf_s[3][v + 1] - mn3, b0, b1, b2, b3);
                s0 += a0 + b0; s1 += a1 + b1; s2 += a2 + b2; s3 += a3 + b3;
                const int c = v << 6;
                v_bf16_st_tnsr((int5){c, r0, kvg, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a0, b0));
                v_bf16_st_tnsr((int5){c, r1, kvg, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a1, b1));
                v_bf16_st_tnsr((int5){c, r2, kvg, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a2, b2));
                v_bf16_st_tnsr((int5){c, r3, kvg, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a3, b3));
            }
#pragma nounroll
            for (int v = v_end_even; v < total_v64; v += 2) {
                const int c = v << 6;
                v_bf16_st_tnsr((int5){c, r0, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){c, r1, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){c, r2, kvg, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){c, r3, kvg, 0, 0}, out0, z_bf);
            }

            float64 rs0, rs1, rs2, rs3;
            FG_RSUM4(s0, s1, s2, s3, rs0, rs1, rs2, rs3);
            v_f32_st_tnsr_partial((int5){0, r0, kvg, 0, 0}, out2, lp0 + rs0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r1, kvg, 0, 0}, out2, lp1 + rs1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r2, kvg, 0, 0}, out2, lp2 + rs2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r3, kvg, 0, 0}, out2, lp3 + rs3, 0, 0);
        }
        return;
    }
#endif

#if (Q4_FGQA_MODE_MASK & 0x10)
    if (mode == 4) {
        // ---- Mode 4: gqa_prefill_pv_finalize_d256 (O = O*alpha + PV; on is_last: / l * sigmoid(gate) -> out_bf16 [4096, Rq]) ----
        const int Rows = get_dim_size(in0, 1);
        const int n_rg = Rows >> 2;
        const int is_first  = (flags >> 3) & 1;
        const int is_last   = (flags >> 4) & 1;
        const int skip_gate = (flags >> 5) & 1;

        for (int g = start[1]; g < end[1]; ++g) {
            const int kvg = (n_rg > 0) ? (g / n_rg) : 0;
            const int rg  = g - kvg * n_rg;
            const int r0 = rg << 2;
            const int q_idx = rg >> 1;
            const int h_sub0 = (rg & 1) << 2;   // 0 or 4 within KV group
            const int h_glob0 = (kvg << 3) + h_sub0;

            if (!is_last) {
                for (int i = 0; i < 4; ++i) {
                    const int r = r0 + i;
                    const float64 al = is_first ? z0
                        : (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, kvg, 0, 0}, in2));
                    const float64 p0v = v_f32_ld_tnsr_b((int5){0,   r, kvg, 0, 0}, in0);
                    const float64 p1v = v_f32_ld_tnsr_b((int5){64,  r, kvg, 0, 0}, in0);
                    const float64 p2v = v_f32_ld_tnsr_b((int5){128, r, kvg, 0, 0}, in0);
                    const float64 p3v = v_f32_ld_tnsr_b((int5){192, r, kvg, 0, 0}, in0);
                    if (is_first) {
                        v_f32_st_tnsr((int5){0,   r, kvg, 0, 0}, in1, p0v);
                        v_f32_st_tnsr((int5){64,  r, kvg, 0, 0}, in1, p1v);
                        v_f32_st_tnsr((int5){128, r, kvg, 0, 0}, in1, p2v);
                        v_f32_st_tnsr((int5){192, r, kvg, 0, 0}, in1, p3v);
                    } else {
                        v_f32_st_tnsr((int5){0,   r, kvg, 0, 0}, in1, v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   r, kvg, 0, 0}, in1), al, p0v));
                        v_f32_st_tnsr((int5){64,  r, kvg, 0, 0}, in1, v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  r, kvg, 0, 0}, in1), al, p1v));
                        v_f32_st_tnsr((int5){128, r, kvg, 0, 0}, in1, v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, r, kvg, 0, 0}, in1), al, p2v));
                        v_f32_st_tnsr((int5){192, r, kvg, 0, 0}, in1, v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, r, kvg, 0, 0}, in1), al, p3v));
                    }
                }
            } else {
                const float64 l0 = v_f32_max_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0 + 0, kvg, 0, 0}, in3)), 1.0e-30f);
                const float64 l1 = v_f32_max_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0 + 1, kvg, 0, 0}, in3)), 1.0e-30f);
                const float64 l2 = v_f32_max_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0 + 2, kvg, 0, 0}, in3)), 1.0e-30f);
                const float64 l3 = v_f32_max_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0 + 3, kvg, 0, 0}, in3)), 1.0e-30f);
                float64 il0, il1, il2, il3;
                FG_RCP4(l0, l1, l2, l3, il0, il1, il2, il3);
                const float64 ilv[4] = {il0, il1, il2, il3};

#pragma nounroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r0 + i;
                    const float64 il = ilv[i];
                    float64 o0 = v_f32_ld_tnsr_b((int5){0,   r, kvg, 0, 0}, in0);
                    float64 o1 = v_f32_ld_tnsr_b((int5){64,  r, kvg, 0, 0}, in0);
                    float64 o2 = v_f32_ld_tnsr_b((int5){128, r, kvg, 0, 0}, in0);
                    float64 o3 = v_f32_ld_tnsr_b((int5){192, r, kvg, 0, 0}, in0);
                    if (!is_first) {
                        const float64 al = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, kvg, 0, 0}, in2));
                        o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   r, kvg, 0, 0}, in1), al, o0);
                        o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  r, kvg, 0, 0}, in1), al, o1);
                        o2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, r, kvg, 0, 0}, in1), al, o2);
                        o3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, r, kvg, 0, 0}, in1), al, o3);
                    }
                    o0 *= il; o1 *= il; o2 *= il; o3 *= il;
                    const int out_col = (h_glob0 + i) << 8;
                    if (!skip_gate) {
                        const float128 g0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){out_col,       q_idx, 0, 0, 0}, in5), SW_LINEAR);
                        const float128 g1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){out_col + 128, q_idx, 0, 0, 0}, in5), SW_LINEAR);
                        float64 s0, s1, s2, s3;
                        FG_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
                        o0 *= s0; o1 *= s1; o2 *= s2; o3 *= s3;
                    }
                    v_bf16_st_tnsr((int5){out_col,       q_idx, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(o0, o1));
                    v_bf16_st_tnsr((int5){out_col + 128, q_idx, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(o2, o3));
                }
            }
        }
        return;
    }
#endif
}
