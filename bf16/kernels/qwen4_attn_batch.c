// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B (BF16) C = 1..8 Continuous-Batching Full Attention + QSA Suite
//   (Single Contiguous KV Pool `kv_base_tok[b]`, Mixed Dense + QSA Sparse in ONE Launch,
//    100% LUT-free, small_vlm = 0, ZERO 64-bit pointer chasing, .text < 32 KiB).
//
// Compile variants (`-DQ4_ATTNB_MODE=0/1/2`):
//   - 0 -> `qwen4_attn_batch_qkv.o`   (sub=0: Batched QK-Norm/RoPE/KV-Scatter; sub=1: Batched QSA q_idx + k_blk/k_tail)
//   - 1 -> `qwen4_attn_batch_split.o` (Batched Block-64 Butterfly Q@K^T + 128-MAC/cyc PV Split-KV, per-token pos>=2051 sparse!)
//   - 2 -> `qwen4_attn_batch_merge.o` (Exact Split-KV LSE Merge + Fused 3-NR sigmoid(gate) -> o_bf16 [4096, R])
//
// Shared `slot_meta` I32 [8, B]:
//   [0, b] = slot_id       (0 .. max_slots - 1)
//   [1, b] = pos_start     (sequence position of token k = 0; pos(b, k) = pos_start + k)
//   [2, b] = kv_base_tok   (multiple of 4; global start token in k_cache/v_cache; k_blk base = kv_base_tok >> 2)
//   [3, b] = k_tail_cur    (0 or 1; sub=1 reads tail from bank k_tail_cur, writes to k_tail_cur ^ save_snaps)
//   [4..7, b] = reserved/0
//
// =====================================================================================================
// ABI 0: `qwen4_attn_batch_qkv.o` (-DQ4_ATTNB_MODE=0, 11 tensors, 4 SRFs)
//   0  in0   sub=0: q_gate [8192, R] BF16             | sub=1: idx_qk [640, R] BF16
//   1  in1   sub=0: kv [1024, R] BF16                 | sub=1: idx_q_norm [128] F32
//   2  in2   sub=0: q_norm_eff [256] F32              | sub=1: idx_k_norm [128] F32
//   3  in3   sub=0: k_norm_eff [256] F32              | sub=1: k_tail_pool_in [128, 3, 2, max_slots] BF16
//   4  in4   cos_tab [32, max_rope_pos] F32
//   5  in5   sin_tab [32, max_rope_pos] F32
//   6  in6   slot_meta [8, B] I32
//   7  out0  sub=0: q_out [256,16,R] or [256,8,R,2]   | sub=1: q_idx_out [128, 4, R] BF16
//   8  out1  sub=0: gate_out [4096, R] BF16           | sub=1: k_blk_pool [128, total_kv_blks] BF16
//   9  out2  sub=0: k_cache [256, total_kv_toks, 2]   | sub=1: k_tail_pool_out [128, 3, 2, max_slots] BF16 (may alias in3)
//   10 out3  sub=0: v_cache [256, total_kv_toks, 2]   | sub=1: dummy
//   SRFs: S0 float eps, S1 int B, S2 int K, S3 int flags (bit 0=sub_mode [0=qkv,1=idx], bit 2=q_grp_major, bit 3=save_snaps)
//   Grid: sub=0 -> {1, B * K, 1, 1, 1};  sub=1 -> {1, B, 1, 1, 1} (sequential k=0..K-1 per slot -> 100% race-free!)
//
// =====================================================================================================
// ABI 1 & 2: `qwen4_attn_batch_split.o` & `qwen4_attn_batch_merge.o` (10 tensors, 4 SRFs)
//   0  in0   split: q_in [256,16,R] or [256,8,R,2]    | merge: dummy
//   1  in1   split: k_cache [256, total_kv_toks, 2]   | merge: dummy
//   2  in2   split: v_cache [256, total_kv_toks, 2]   | merge: dummy
//   3  in3   split: tail_meta [4, R] I32              | merge: dummy
//   4  in4   split: top_blocks [512, R] I32           | merge: dummy
//   5  in5   split: slot_meta [8, B] I32              | merge: gate_in [4096, R] BF16 (unread if skip_gate)
//   6  out0  split: dummy                             | merge: o_bf16 [4096, R] BF16
//   7  out1  part_o [256, 8, n_splits, 2*R] F32 (even/odd layout)
//   8  out2  part_m [8, n_splits, 2*R] F32
//   9  out3  part_l [8, n_splits, 2*R] F32
//   SRFs: S0 float scale (0.0625f), S1 int n_splits, S2 int K, S3 int flags (bit 3=force_dense, bit 4=skip_gate, bit 5=q_grouped)
//   Grid: split -> {1, 2 * B * K * n_splits, 1, 1, 1};  merge -> {1, 2 * B * K, 1, 1, 1}
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_ATTNB_MODE
#define Q4_ATTNB_MODE 0
#endif

#if (Q4_ATTNB_MODE == 0)
// =====================================================================================================
// KERNEL 0: `qwen4_attn_batch_qkv.o` (0 VLM -> small_vlm = 0!)
// =====================================================================================================

// 64-dim NeoX partial RoPE on [0:64] in 2 vector ops (bit-identical to qwen4_qsa_ops.c!)
static inline float64 attnb_rope64(float64 x0, float64 cos64, float64 sin_s) {
    const float64 x_sw = v_f32_mov_dual_group_all_b(x0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, x0);
    return v_f32_mac_b(x_sw, sin_s, x0 * cos64);
}

static inline float64_pair_t attnb_load_rope64(tensor cos_tab, tensor sin_tab, int pos, int max_pos, int64 lane64) {
    const int p = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, cos_tab, 31, 0, 0, (float64)1.0f);
    const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, sin_tab, 31, 0, 0, (float64)0.0f);
    const float64 c64 = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, c32);
    const float64 s64 = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, s32);
    float64_pair_t res;
    res.v1 = c64;
    res.v2 = v_f32_sel_less_i32_b(lane64, 32, -s64, s64);
    return res;
}

typedef struct {
    bfloat128 lo;
    bfloat128 hi;
} attnb_bf128_pair_t;

static inline attnb_bf128_pair_t attnb_norm_rope_d256(
    float64 x0, float64 x1, float64 x2, float64 x3,
    float64 w0, float64 w1, float64 w2, float64 w3,
    float64 cos64, float64 sin_s, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(
        v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)),
        v_f32_max_b(v_f32_abs_b(x2), v_f32_abs_b(x3))));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc, s2 = x2 * sc, s3 = x3 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, v_f32_mac_b(s1, s1, v_f32_mac_b(s2, s2, s3 * s3)));
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 256.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w1);
    const float64 n2 = dm_bf16_round64((s2 * rrms) * w2);
    const float64 n3 = dm_bf16_round64((s3 * rrms) * w3);

    const float64 r0 = attnb_rope64(n0, cos64, sin_s);
    attnb_bf128_pair_t res;
    res.lo = dm_f32_pair_to_bf16_linear(r0, n1);
    res.hi = dm_f32_pair_to_bf16_linear(n2, n3);
    return res;
}

static inline bfloat128 attnb_norm_rope_d128(
    float64 x0, float64 x1,
    float64 w0, float64 w1,
    float64 cos64, float64 sin_s, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = x0 * sc, s1 = x1 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, s1 * s1);
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 128.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((s0 * rrms) * w0);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w1);
    const float64 r0 = attnb_rope64(n0, cos64, sin_s);
    return dm_f32_pair_to_bf16_linear(r0, n1);
}

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    (void)B_srf;
    const int sub_mode    = flags & 1;
    const int q_grp_major = (flags >> 2) & 1;
    const int save_snaps  = (flags >> 3) & 1;
    const int K           = (K_srf > 0) ? K_srf : 1;
    const int max_pos     = get_dim_size(in4, 1);
    const int64 i_lanes   = as_int64(read_lane_id_4b_b());

    if (sub_mode == 0) {
        // ---- Sub 0: Batched QK-Norm + 64-dim NeoX Partial RoPE + Contiguous-Pool KV Scatter ----
        const float64 qw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in2);
        const float64 qw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in2);
        const float64 qw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in2);
        const float64 qw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in2);
        const float64 kw0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in3);
        const float64 kw1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in3);
        const float64 kw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in3);
        const float64 kw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in3);

        for (int r = start[1]; r < end[1]; ++r) {
            const int b = (K > 1) ? (r / K) : r;
            const int k = r - b * K;
            const int pos_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in6));
            const int kv_base   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, in6));
            const int pos       = pos_start + k;
            const int gpos      = kv_base + pos;

            const float64_pair_t cs = attnb_load_rope64(in4, in5, pos, max_pos, i_lanes);
            const float64 cos64 = cs.v1, sin_s = cs.v2;

            // Unified 18-head loop (h=0..15: Q + Gate, h=16..17: K + V -> single inline of attnb_norm_rope_d256!)
#pragma nounroll
            for (int h = 0; h < 18; ++h) {
                const int is_k = (h >= 16);
                const int kh   = h - 16;
                const bfloat128 raw0 = is_k
                    ? v_bf16_ld_tnsr_b((int5){kh << 8,         r, 0, 0, 0}, in1)
                    : v_bf16_ld_tnsr_b((int5){h << 9,          r, 0, 0, 0}, in0);
                const bfloat128 raw1 = is_k
                    ? v_bf16_ld_tnsr_b((int5){(kh << 8) + 128, r, 0, 0, 0}, in1)
                    : v_bf16_ld_tnsr_b((int5){(h << 9) + 128,  r, 0, 0, 0}, in0);
                const float128 xl0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
                const float128 xl1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
                const float64 w0 = is_k ? kw0 : qw0;
                const float64 w1 = is_k ? kw1 : qw1;
                const float64 w2 = is_k ? kw2 : qw2;
                const float64 w3 = is_k ? kw3 : qw3;
                const attnb_bf128_pair_t yo = attnb_norm_rope_d256(
                    xl0.v1, xl0.v2, xl1.v1, xl1.v2, w0, w1, w2, w3, cos64, sin_s, eps);
                if (!is_k) {
                    if (q_grp_major) {
                        v_bf16_st_tnsr((int5){0,   h & 7, r, h >> 3, 0}, out0, yo.lo);
                        v_bf16_st_tnsr((int5){128, h & 7, r, h >> 3, 0}, out0, yo.hi);
                    } else {
                        v_bf16_st_tnsr((int5){0,   h, r, 0, 0}, out0, yo.lo);
                        v_bf16_st_tnsr((int5){128, h, r, 0, 0}, out0, yo.hi);
                    }
                    const int g_col  = (h << 9) + 256;
                    const int go_col = h << 8;
                    v_bf16_st_tnsr((int5){go_col,       r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){g_col,       r, 0, 0, 0}, in0));
                    v_bf16_st_tnsr((int5){go_col + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){g_col + 128, r, 0, 0, 0}, in0));
                } else {
                    const int v_col = 512 + (kh << 8);
                    v_bf16_st_tnsr((int5){0,   gpos, kh, 0, 0}, out2, yo.lo);
                    v_bf16_st_tnsr((int5){128, gpos, kh, 0, 0}, out2, yo.hi);
                    v_bf16_st_tnsr((int5){0,   gpos, kh, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){v_col,       r, 0, 0, 0}, in1));
                    v_bf16_st_tnsr((int5){128, gpos, kh, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){v_col + 128, r, 0, 0, 0}, in1));
                }
            }
        }
        return;
    }

    // ---- Sub 1: Batched QSA q_idx [128, 4, R] + 4-Token k_blk_pool + 2-Bank Ping-Pong k_tail_pool ----
    // Grid = B (1 TPC per slot b, sequential k = 0..K-1 in VRF -> 100% race-free even for in-place tail!).
    const float64 qw0 = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in1);
    const float64 qw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in1);
    const float64 kw0 = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
    const float64 kw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    const bfloat128 zbf = (bfloat128)0;

    for (int b = start[1]; b < end[1]; ++b) {
        const int slot      = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, in6));
        const int pos_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in6));
        const int kv_base   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, in6));
        const int tail_cur  = s_i32_ld_g((__global__ int*)gen_addr((int5){3, b, 0, 0, 0}, in6)) & 1;
        const int tail_dst  = save_snaps ? (tail_cur ^ 1) : tail_cur;
        const int blk_base  = kv_base >> 2;
        const int r_base    = b * K;

        const int rem0 = pos_start & 3;
        bfloat128 kt0 = (rem0 > 0) ? v_bf16_ld_tnsr_b((int5){0, 0, tail_cur, slot, 0}, in3) : zbf;
        bfloat128 kt1 = (rem0 > 1) ? v_bf16_ld_tnsr_b((int5){0, 1, tail_cur, slot, 0}, in3) : zbf;
        bfloat128 kt2 = (rem0 > 2) ? v_bf16_ld_tnsr_b((int5){0, 2, tail_cur, slot, 0}, in3) : zbf;

#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int r   = r_base + k;
            const int pos = pos_start + k;
            const float64_pair_t cs = attnb_load_rope64(in4, in5, pos, max_pos, i_lanes);
            const float64 cos64 = cs.v1, sin_s = cs.v2;

            // 1. q_idx_out [128, 4, R] BF16
#pragma nounroll
            for (int h = 0; h < 4; ++h) {
                const float128 qf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in0), SW_LINEAR);
                v_bf16_st_tnsr((int5){0, h, r, 0, 0}, out0,
                               attnb_norm_rope_d128(qf.v1, qf.v2, qw0, qw1, cos64, sin_s, eps));
            }

            // 2. Maintain 4-token compression block in VRF; emit k_blk_pool[:, blk_base + g] whenever (pos & 3) == 3
            const bfloat128 k_raw = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, in0);
            const int m = pos & 3;
            if (m == 0) {
                kt0 = k_raw;
            } else if (m == 1) {
                kt1 = k_raw;
            } else if (m == 2) {
                kt2 = k_raw;
            } else {
                const float128 f0 = convert_bfloat128_to_float128(kt0,   SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(kt1,   SW_LINEAR);
                const float128 f2 = convert_bfloat128_to_float128(kt2,   SW_LINEAR);
                const float128 f3 = convert_bfloat128_to_float128(k_raw, SW_LINEAR);
                const float64 m0 = dm_bf16_round64(((f0.v1 + f1.v1) + (f2.v1 + f3.v1)) * 0.25f);
                const float64 m1 = dm_bf16_round64(((f0.v2 + f1.v2) + (f2.v2 + f3.v2)) * 0.25f);
                const int g = pos >> 2;
                const float64_pair_t cb = attnb_load_rope64(in4, in5, g << 2, max_pos, i_lanes);
                v_bf16_st_tnsr((int5){0, blk_base + g, 0, 0, 0}, out1,
                               attnb_norm_rope_d128(m0, m1, kw0, kw1, cb.v1, cb.v2, eps));
            }
        }

        // 3. Store updated remainder tail for (pos_start + K) & 3 into bank tail_dst
        const int rem_end = (pos_start + K) & 3;
        if (rem_end > 0) v_bf16_st_tnsr((int5){0, 0, tail_dst, slot, 0}, out2, kt0);
        if (rem_end > 1) v_bf16_st_tnsr((int5){0, 1, tail_dst, slot, 0}, out2, kt1);
        if (rem_end > 2) v_bf16_st_tnsr((int5){0, 2, tail_dst, slot, 0}, out2, kt2);
    }
}

#else
// =====================================================================================================
// KERNELS 1 & 2: `qwen4_attn_batch_split.o` (56 KiB Large-VLM) & `qwen4_attn_batch_merge.o` (12 KiB)
// =====================================================================================================
#if (Q4_ATTNB_MODE == 1)
__local__ bfloat128 ab_q_lo[8];
__local__ bfloat128 ab_q_hi[8];
__local__ bfloat128 ab_kv_lo[64];
__local__ bfloat128 ab_kv_hi[64];
__local__ float64   ab_oct_a[8];
__local__ float64   ab_oct_b[8];
__local__ float64   ab_s[8];
__local__ bfloat128 ab_p_bf[8];
#endif

__local__ float64   ab_oe[2][8];
__local__ float64   ab_oo[2][8];
__local__ float64   ab_m[8];
__local__ float64   ab_l[8];

// 4-way interleaved LUT-free biased exp2(X) for X <= 0
#define AB_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                  \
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

#if (Q4_ATTNB_MODE == 2)
// Exact 4-way interleaved LUT-free Deg-4 + 3-NR sigmoid(x) (< 1e-7 rel error!)
#define AB_SIGMOID4_F32(X0, X1, X2, X3, O0, O1, O2, O3) do {                                            \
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
    e0_ = e0_ * (nd0_ * e0_ + 2.0f); e1_ = e1_ * (nd1_ * e1_ + 2.0f);                                   \
    e2_ = e2_ * (nd2_ * e2_ + 2.0f); e3_ = e3_ * (nd3_ * e3_ + 2.0f);                                   \
    (O0) = v_f32_mac_b(e0_, nd0_ * e0_ + 1.0f, e0_);                                                    \
    (O1) = v_f32_mac_b(e1_, nd1_ * e1_ + 1.0f, e1_);                                                    \
    (O2) = v_f32_mac_b(e2_, nd2_ * e2_ + 1.0f, e2_);                                                    \
    (O3) = v_f32_mac_b(e3_, nd3_ * e3_ + 1.0f, e3_);                                                    \
} while (0)

static inline void ab_finalize_write(int r, int kvg, int skip_gate_mask, tensor gate_in, tensor o_bf16) {
    const int h_base = kvg << 3;
#pragma nounroll
    for (int h = 0; h < 8; ++h) {
        const float64 il = dm_rcp(v_f32_max_b(ab_l[h], 1.0e-30f));
        float64 e0 = ab_oe[0][h] * il;
        float64 o0 = ab_oo[0][h] * il;
        float64 e1 = ab_oe[1][h] * il;
        float64 o1 = ab_oo[1][h] * il;
        const int col = (h_base + h) << 8;
        if (skip_gate_mask == 0) {
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col,       r, 0, 0, 0}, gate_in));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 128, r, 0, 0, 0}, gate_in));
            float64 s0, s1, s2, s3;
            AB_SIGMOID4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            e0 *= s0; o0 *= s1; e1 *= s2; o1 *= s3;
        }
        v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e0, o0}));
        v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){e1, o1}));
    }
}
#endif

#if (Q4_ATTNB_MODE == 1)
#define AB_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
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

#define AB_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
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

#define AB_PACK4_DG_G0(P0, P1, P2, P3, O0, O1, O2, O3) do {                                             \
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

static inline float64_pair_t ab_dot4_2h_d256(
    const bfloat128 qa_lo, const bfloat128 qa_hi,
    const bfloat128 qb_lo, const bfloat128 qb_hi, int kbase)
{
    const float128 z128 = {0};
    float128 p0a = v_bf16_mac_acc32_b(qa_lo, ab_kv_lo[kbase + 0], z128, 0);
    float128 p0b = v_bf16_mac_acc32_b(qb_lo, ab_kv_lo[kbase + 0], z128, 0);
    p0a          = v_bf16_mac_acc32_b(qa_hi, ab_kv_hi[kbase + 0], p0a,  0);
    p0b          = v_bf16_mac_acc32_b(qb_hi, ab_kv_hi[kbase + 0], p0b,  0);

    float128 p1a = v_bf16_mac_acc32_b(qa_lo, ab_kv_lo[kbase + 1], z128, 0);
    float128 p1b = v_bf16_mac_acc32_b(qb_lo, ab_kv_lo[kbase + 1], z128, 0);
    p1a          = v_bf16_mac_acc32_b(qa_hi, ab_kv_hi[kbase + 1], p1a,  0);
    p1b          = v_bf16_mac_acc32_b(qb_hi, ab_kv_hi[kbase + 1], p1b,  0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0, 3, 0, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 1, 1, 3, 3, MkWrA(3, 0, 3, 0), d1b);

    float128 p2a = v_bf16_mac_acc32_b(qa_lo, ab_kv_lo[kbase + 2], z128, 0);
    float128 p2b = v_bf16_mac_acc32_b(qb_lo, ab_kv_lo[kbase + 2], z128, 0);
    p2a          = v_bf16_mac_acc32_b(qa_hi, ab_kv_hi[kbase + 2], p2a,  0);
    p2b          = v_bf16_mac_acc32_b(qb_hi, ab_kv_hi[kbase + 2], p2b,  0);

    float128 p3a = v_bf16_mac_acc32_b(qa_lo, ab_kv_lo[kbase + 3], z128, 0);
    float128 p3b = v_bf16_mac_acc32_b(qb_lo, ab_kv_lo[kbase + 3], z128, 0);
    p3a          = v_bf16_mac_acc32_b(qa_hi, ab_kv_hi[kbase + 3], p3a,  0);
    p3b          = v_bf16_mac_acc32_b(qb_hi, ab_kv_hi[kbase + 3], p3b,  0);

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

static inline float64 ab_combine_oct(float64 q0, float64 q1, int64 lane_bit3) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit3, 0, q0, q1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit3, 0, q1, q0);
    return t0 + v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
}

static inline float64 ab_combine_shuf(float64 a0, float64 a1, int64 lane_bit, uchar256 mask_g01) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit, 0, a0, a1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit, 0, a1, a0);
    return t0 + v_f32_shuffle_b(t1, mask_g01, 0, t1);
}

static inline float64_pair_t ab_reduce_oct8_2(
    const __local__ float64* oa, const __local__ float64* ob,
    int64 lane_bit2, int64 lane_bit1, int64 lane_bit0,
    uchar256 mg4, uchar256 mg2, uchar256 mg1)
{
    const float64 ha0 = ab_combine_shuf(oa[0], oa[1], lane_bit2, mg4);
    const float64 hb0 = ab_combine_shuf(ob[0], ob[1], lane_bit2, mg4);
    const float64 ha1 = ab_combine_shuf(oa[2], oa[3], lane_bit2, mg4);
    const float64 hb1 = ab_combine_shuf(ob[2], ob[3], lane_bit2, mg4);
    const float64 ha2 = ab_combine_shuf(oa[4], oa[5], lane_bit2, mg4);
    const float64 hb2 = ab_combine_shuf(ob[4], ob[5], lane_bit2, mg4);
    const float64 ha3 = ab_combine_shuf(oa[6], oa[7], lane_bit2, mg4);
    const float64 hb3 = ab_combine_shuf(ob[6], ob[7], lane_bit2, mg4);
    const float64 va0 = ab_combine_shuf(ha0, ha1, lane_bit1, mg2);
    const float64 vb0 = ab_combine_shuf(hb0, hb1, lane_bit1, mg2);
    const float64 va1 = ab_combine_shuf(ha2, ha3, lane_bit1, mg2);
    const float64 vb1 = ab_combine_shuf(hb2, hb3, lane_bit1, mg2);
    const float64 sa  = ab_combine_shuf(va0, va1, lane_bit0, mg1);
    const float64 sb  = ab_combine_shuf(vb0, vb1, lane_bit0, mg1);
    float64_pair_t r = {sa, sb};
    return r;
}
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float scale, int n_splits_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const float64 z0    = 0.0f;
    const float64 neg_m = -1.0e30f;
    const int sp_cnt    = (n_splits_srf > 1) ? n_splits_srf : 1;

#if (Q4_ATTNB_MODE == 1)
    const float kl        = scale * 1.44269504088896341f;
    const int force_dense = flags & 8;
    const int q_grouped   = flags & 32;
    const int K           = (K_srf > 0) ? K_srf : 1;
    const int B           = get_dim_size(in5, 1);

    const uint64 raw_lid  = read_lane_id_4b_b();
    const uint64 lanes8   = raw_lid & 7u;
    const uint64 grp_bit  = (raw_lid & 8u) << 2;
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
        // Interleave slots across TPCs (b fastest -> every TPC gets balanced mix of short dense & long sparse slots!)
        const int q0    = (B > 1) ? (item / B) : item;
        const int b     = item - q0 * B;
        const int q1    = (sp_cnt > 1) ? (q0 / sp_cnt) : q0;
        const int sp    = q0 - q1 * sp_cnt;
        const int kvg   = q1 & (1 | (flags & 64)); // bit 6 == 0; prevents LSR i1 IV bug in tpc-clang!
        const int k_off = q1 >> 1;
        const int r     = b * K + k_off;
        const int rg    = (r << 1) | kvg;
        const int h_base = kvg << 3;

        const int pos_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in5));
        const int kv_base   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, b, 0, 0, 0}, in5));
        const int pos       = pos_start + k_off;
        const int is_sparse = (force_dense == 0) && (pos >= 2051);

        int n_blocks = 0, tail_start = 0, total_toks = pos + 1;
        if (is_sparse) {
            n_blocks   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in3));
            tail_start = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in3));
            total_toks = s_i32_ld_g((__global__ int*)gen_addr((int5){3, r, 0, 0, 0}, in3));
        }
        const int blk_toks = n_blocks << 2;

        // 4-token QSA block-aligned split boundaries
        int t_beg = 0, t_end = total_toks;
        if (sp_cnt > 1) {
            const int n_blks4 = (total_toks + 3) >> 2;
            t_beg = ((n_blks4 * sp) / sp_cnt) << 2;
            t_end = ((n_blks4 * (sp + 1)) / sp_cnt) << 2;
            if (t_end > total_toks) t_end = total_toks;
            if (t_beg > total_toks) t_beg = total_toks;
        }
        if (t_beg >= t_end) {
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                v_f32_st_tnsr((int5){0,   h, sp, rg, 0}, out1, z0);
                v_f32_st_tnsr((int5){64,  h, sp, rg, 0}, out1, z0);
                v_f32_st_tnsr((int5){128, h, sp, rg, 0}, out1, z0);
                v_f32_st_tnsr((int5){192, h, sp, rg, 0}, out1, z0);
                v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out2, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out3, z0,    0, 0);
            }
            continue;
        }

#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            if (q_grouped == 0) {
                ab_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h_base + h, r, 0, 0}, in0);
                ab_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h_base + h, r, 0, 0}, in0);
            } else {
                ab_q_lo[h] = v_bf16_ld_tnsr_b((int5){0,   h, r, kvg, 0}, in0);
                ab_q_hi[h] = v_bf16_ld_tnsr_b((int5){128, h, r, kvg, 0}, in0);
            }
            ab_oe[0][h] = z0; ab_oo[0][h] = z0;
            ab_oe[1][h] = z0; ab_oo[1][h] = z0;
            ab_m[h] = neg_m;
            ab_l[h] = z0;
        }

#pragma nounroll
        for (int t = t_beg; t < t_end; t += 64) {
            int tile_len = t_end - t;
            if (tile_len > 64) tile_len = 64;

            // 1. Resolve up to 64 global KV pool slots (kv_base + local_pos) for dense OR QSA sparse!
            if (!is_sparse) {
                const int last_valid = kv_base + t + tile_len - 1;
#pragma nounroll
                for (int j = 0; j < 64; ++j) {
                    sl_arr[j] = (j < tile_len) ? (kv_base + t + j) : last_valid;
                }
            } else if (tile_len == 64 && (t & 3) == 0 && (t + 64 <= blk_toks)) {
                const int b_base = t >> 2;
#pragma nounroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int pos0 = kv_base + (s_i32_ld_g((__global__ int*)gen_addr((int5){b_base + kk, r, 0, 0, 0}, in4)) << 2);
                    const int j = kk << 2;
                    sl_arr[j + 0] = pos0 + 0;
                    sl_arr[j + 1] = pos0 + 1;
                    sl_arr[j + 2] = pos0 + 2;
                    sl_arr[j + 3] = pos0 + 3;
                }
            } else {
                int safe_sl = kv_base + tail_start;
#pragma nounroll
                for (int j = 0; j < 64; ++j) {
                    if (j < tile_len) {
                        const int idx = t + j;
                        int sl;
                        if (idx < blk_toks) {
                            const int blk = s_i32_ld_g((__global__ int*)gen_addr((int5){idx >> 2, r, 0, 0, 0}, in4));
                            sl = kv_base + (blk << 2) + (idx & 3);
                        } else {
                            sl = kv_base + tail_start + (idx - blk_toks);
                        }
                        if (j == 0) safe_sl = sl;
                        sl_arr[j] = sl;
                    } else {
                        sl_arr[j] = safe_sl;
                    }
                }
            }

            // 2. Load 64 D=256 K vectors from single contiguous k_cache [256, total_kv_toks, 2]
#pragma nounroll
            for (int bb = 0; bb < 8; ++bb) {
                const int kb = bb << 3;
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
                ab_kv_lo[kb + 7] = k7l; ab_kv_hi[kb + 7] = k7h;
                ab_kv_lo[kb + 6] = k6l; ab_kv_hi[kb + 6] = k6h;
                ab_kv_lo[kb + 5] = k5l; ab_kv_hi[kb + 5] = k5h;
                ab_kv_lo[kb + 4] = k4l; ab_kv_hi[kb + 4] = k4h;
                ab_kv_lo[kb + 3] = k3l; ab_kv_hi[kb + 3] = k3h;
                ab_kv_lo[kb + 2] = k2l; ab_kv_hi[kb + 2] = k2h;
                ab_kv_lo[kb + 1] = k1l; ab_kv_hi[kb + 1] = k1h;
                ab_kv_lo[kb + 0] = k0l; ab_kv_hi[kb + 0] = k0h;
            }

            // 3a. Q @ K^T (64-key butterfly transpose-reduce across all 8 heads)
            const bool64 mask_r = v_i32_cmp_less_b(k_perm, tile_len);
#pragma nounroll
            for (int hg = 0; hg < 4; ++hg) {
                const int h0 = hg << 1;
                const bfloat128 qa_lo = ab_q_lo[h0 + 0], qa_hi = ab_q_hi[h0 + 0];
                const bfloat128 qb_lo = ab_q_lo[h0 + 1], qb_hi = ab_q_hi[h0 + 1];
#pragma nounroll
                for (int bb = 0; bb < 8; ++bb) {
                    const int kb = bb << 3;
                    const float64_pair_t qa = ab_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb);
                    const float64_pair_t qb = ab_dot4_2h_d256(qa_lo, qa_hi, qb_lo, qb_hi, kb + 4);
                    ab_oct_a[bb] = ab_combine_oct(qa.v1, qb.v1, lane_bit3);
                    ab_oct_b[bb] = ab_combine_oct(qa.v2, qb.v2, lane_bit3);
                }
                const float64_pair_t spv = ab_reduce_oct8_2(ab_oct_a, ab_oct_b, lane_bit2, lane_bit1, lane_bit0, mg4, mg2, mg1);
                ab_s[h0 + 0] = v_f32_mov_vb(spv.v1 * kl, 0, neg_m, mask_r, 0);
                ab_s[h0 + 1] = v_f32_mov_vb(spv.v2 * kl, 0, neg_m, mask_r, 0);
            }

            // 3b. Block-64 Online Softmax + DG0..3 Group-0 BF16 Pack
#pragma nounroll
            for (int g = 0; g < 2; ++g) {
                const int h0 = g << 2;
                const float64 s0 = ab_s[h0 + 0], s1 = ab_s[h0 + 1], s2 = ab_s[h0 + 2], s3 = ab_s[h0 + 3];
                float64 mb0, mb1, mb2, mb3;
                AB_RMAX4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);

                const float64 om0 = ab_m[h0 + 0], om1 = ab_m[h0 + 1], om2 = ab_m[h0 + 2], om3 = ab_m[h0 + 3];
                const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
                ab_m[h0 + 0] = nm0; ab_m[h0 + 1] = nm1; ab_m[h0 + 2] = nm2; ab_m[h0 + 3] = nm3;

                float64 a0, a1, a2, a3;
                AB_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);

                float64 p0, p1, p2, p3;
                AB_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
                p0 = v_f32_mov_vb(p0, 0, z0, mask_r, 0);
                p1 = v_f32_mov_vb(p1, 0, z0, mask_r, 0);
                p2 = v_f32_mov_vb(p2, 0, z0, mask_r, 0);
                p3 = v_f32_mov_vb(p3, 0, z0, mask_r, 0);

                float64 lb0, lb1, lb2, lb3;
                AB_RSUM4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
                ab_l[h0 + 0] = v_f32_mac_b(ab_l[h0 + 0], a0, lb0);
                ab_l[h0 + 1] = v_f32_mac_b(ab_l[h0 + 1], a1, lb1);
                ab_l[h0 + 2] = v_f32_mac_b(ab_l[h0 + 2], a2, lb2);
                ab_l[h0 + 3] = v_f32_mac_b(ab_l[h0 + 3], a3, lb3);

                ab_oe[0][h0 + 0] *= a0; ab_oo[0][h0 + 0] *= a0; ab_oe[1][h0 + 0] *= a0; ab_oo[1][h0 + 0] *= a0;
                ab_oe[0][h0 + 1] *= a1; ab_oo[0][h0 + 1] *= a1; ab_oe[1][h0 + 1] *= a1; ab_oo[1][h0 + 1] *= a1;
                ab_oe[0][h0 + 2] *= a2; ab_oo[0][h0 + 2] *= a2; ab_oe[1][h0 + 2] *= a2; ab_oo[1][h0 + 2] *= a2;
                ab_oe[0][h0 + 3] *= a3; ab_oo[0][h0 + 3] *= a3; ab_oe[1][h0 + 3] *= a3; ab_oo[1][h0 + 3] *= a3;

                bfloat128 pf0, pf1, pf2, pf3;
                AB_PACK4_DG_G0(p0, p1, p2, p3, pf0, pf1, pf2, pf3);
                ab_p_bf[h0 + 0] = pf0; ab_p_bf[h0 + 1] = pf1;
                ab_p_bf[h0 + 2] = pf2; ab_p_bf[h0 + 3] = pf3;
            }

            // 4. Load 64 D=256 V vectors into inv_k_perm VLM slots
#pragma nounroll
            for (int bb = 0; bb < 8; ++bb) {
                const int kb = bb << 3;
                const int br = bitrev3[bb];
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
                ab_kv_lo[56 + br] = v7l; ab_kv_hi[56 + br] = v7h;
                ab_kv_lo[40 + br] = v6l; ab_kv_hi[40 + br] = v6h;
                ab_kv_lo[24 + br] = v5l; ab_kv_hi[24 + br] = v5h;
                ab_kv_lo[8  + br] = v4l; ab_kv_hi[8  + br] = v4h;
                ab_kv_lo[48 + br] = v3l; ab_kv_hi[48 + br] = v3h;
                ab_kv_lo[32 + br] = v2l; ab_kv_hi[32 + br] = v2h;
                ab_kv_lo[16 + br] = v1l; ab_kv_hi[16 + br] = v1h;
                ab_kv_lo[0  + br] = v0l; ab_kv_hi[0  + br] = v0h;
            }

            // 5. 128-MAC/cycle v_bf16_mac_acc32_b PV Accumulation
#pragma nounroll
            for (int g = 0; g < 2; ++g) {
                const int h0 = g << 2;
                float128 o0l = {ab_oe[0][h0 + 0], ab_oo[0][h0 + 0]};
                float128 o0h = {ab_oe[1][h0 + 0], ab_oo[1][h0 + 0]};
                float128 o1l = {ab_oe[0][h0 + 1], ab_oo[0][h0 + 1]};
                float128 o1h = {ab_oe[1][h0 + 1], ab_oo[1][h0 + 1]};
                float128 o2l = {ab_oe[0][h0 + 2], ab_oo[0][h0 + 2]};
                float128 o2h = {ab_oe[1][h0 + 2], ab_oo[1][h0 + 2]};
                float128 o3l = {ab_oe[0][h0 + 3], ab_oo[0][h0 + 3]};
                float128 o3h = {ab_oe[1][h0 + 3], ab_oo[1][h0 + 3]};
                bfloat128 p0 = ab_p_bf[h0 + 0], p1 = ab_p_bf[h0 + 1];
                bfloat128 p2 = ab_p_bf[h0 + 2], p3 = ab_p_bf[h0 + 3];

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
                        const bfloat128 vl0 = ab_kv_lo[kbase + ll + 0];
                        const bfloat128 vh0 = ab_kv_hi[kbase + ll + 0];
                        const uchar256 bm0 = (unsigned char)(0x80u | (unsigned int)(ll + 0));
                        const bfloat128 w0 = v_bf16_shuffle_b(d0, bm0, 0, d0);
                        const bfloat128 w1 = v_bf16_shuffle_b(d1, bm0, 0, d1);
                        const bfloat128 w2 = v_bf16_shuffle_b(d2, bm0, 0, d2);
                        const bfloat128 w3 = v_bf16_shuffle_b(d3, bm0, 0, d3);
                        o0l = v_bf16_mac_acc32_b(w0, vl0, o0l, 0); o0h = v_bf16_mac_acc32_b(w0, vh0, o0h, 0);
                        o1l = v_bf16_mac_acc32_b(w1, vl0, o1l, 0); o1h = v_bf16_mac_acc32_b(w1, vh0, o1h, 0);
                        o2l = v_bf16_mac_acc32_b(w2, vl0, o2l, 0); o2h = v_bf16_mac_acc32_b(w2, vh0, o2h, 0);
                        o3l = v_bf16_mac_acc32_b(w3, vl0, o3l, 0); o3h = v_bf16_mac_acc32_b(w3, vh0, o3h, 0);

                        const bfloat128 vl1 = ab_kv_lo[kbase + ll + 1];
                        const bfloat128 vh1 = ab_kv_hi[kbase + ll + 1];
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

                ab_oe[0][h0 + 0] = o0l.v1; ab_oo[0][h0 + 0] = o0l.v2;
                ab_oe[1][h0 + 0] = o0h.v1; ab_oo[1][h0 + 0] = o0h.v2;
                ab_oe[0][h0 + 1] = o1l.v1; ab_oo[0][h0 + 1] = o1l.v2;
                ab_oe[1][h0 + 1] = o1h.v1; ab_oo[1][h0 + 1] = o1h.v2;
                ab_oe[0][h0 + 2] = o2l.v1; ab_oo[0][h0 + 2] = o2l.v2;
                ab_oe[1][h0 + 2] = o2h.v1; ab_oo[1][h0 + 2] = o2h.v2;
                ab_oe[0][h0 + 3] = o3l.v1; ab_oo[0][h0 + 3] = o3l.v2;
                ab_oe[1][h0 + 3] = o3h.v1; ab_oo[1][h0 + 3] = o3h.v2;
            }
        }

#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            v_f32_st_tnsr((int5){0,   h, sp, rg, 0}, out1, ab_oe[0][h]);
            v_f32_st_tnsr((int5){64,  h, sp, rg, 0}, out1, ab_oo[0][h]);
            v_f32_st_tnsr((int5){128, h, sp, rg, 0}, out1, ab_oe[1][h]);
            v_f32_st_tnsr((int5){192, h, sp, rg, 0}, out1, ab_oo[1][h]);
            v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out2, ab_m[h], 0, 0);
            v_f32_st_tnsr_partial((int5){h, sp, rg, 0, 0}, out3, ab_l[h], 0, 0);
        }
    }

#elif (Q4_ATTNB_MODE == 2)
    (void)scale; (void)K_srf;
    const int skip_gate_mask = flags & 16;

    for (int rg = start[1]; rg < end[1]; ++rg) {
        const int r   = rg >> 1;
        const int kvg = rg & 1;
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            ab_m[h] = neg_m;
            ab_l[h] = z0;
            ab_oe[0][h] = z0; ab_oo[0][h] = z0;
            ab_oe[1][h] = z0; ab_oo[1][h] = z0;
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

            const float64 nm0 = v_f32_max_b(ab_m[0], pm0), nm1 = v_f32_max_b(ab_m[1], pm1);
            const float64 nm2 = v_f32_max_b(ab_m[2], pm2), nm3 = v_f32_max_b(ab_m[3], pm3);
            const float64 nm4 = v_f32_max_b(ab_m[4], pm4), nm5 = v_f32_max_b(ab_m[5], pm5);
            const float64 nm6 = v_f32_max_b(ab_m[6], pm6), nm7 = v_f32_max_b(ab_m[7], pm7);

            float64 a0, a1, a2, a3, b0, b1, b2, b3;
            AB_EXP2_4(ab_m[0] - nm0, ab_m[1] - nm1, ab_m[2] - nm2, ab_m[3] - nm3, a0, a1, a2, a3);
            AB_EXP2_4(pm0     - nm0, pm1     - nm1, pm2     - nm2, pm3     - nm3, b0, b1, b2, b3);
            float64 a4, a5, a6, a7, b4, b5, b6, b7;
            AB_EXP2_4(ab_m[4] - nm4, ab_m[5] - nm5, ab_m[6] - nm6, ab_m[7] - nm7, a4, a5, a6, a7);
            AB_EXP2_4(pm4     - nm4, pm5     - nm5, pm6     - nm6, pm7     - nm7, b4, b5, b6, b7);

            const float64 av[8]  = {a0, a1, a2, a3, a4, a5, a6, a7};
            const float64 bv[8]  = {b0, b1, b2, b3, b4, b5, b6, b7};
            const float64 nmv[8] = {nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7};
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const float64 pl = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){h, sp, rg, 0, 0}, out3));
                ab_oe[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){0,   h, sp, rg, 0}, out1), ab_oe[0][h] * av[h]);
                ab_oo[0][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){64,  h, sp, rg, 0}, out1), ab_oo[0][h] * av[h]);
                ab_oe[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){128, h, sp, rg, 0}, out1), ab_oe[1][h] * av[h]);
                ab_oo[1][h] = v_f32_mac_b(bv[h], v_f32_ld_tnsr_b((int5){192, h, sp, rg, 0}, out1), ab_oo[1][h] * av[h]);
                ab_l[h] = v_f32_mac_b(bv[h], pl, ab_l[h] * av[h]);
                ab_m[h] = nmv[h];
            }
        }
        ab_finalize_write(r, kvg, skip_gate_mask, in5, out0);
    }
#endif
}
#endif
