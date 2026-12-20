// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 4-Row-Interleaved FP32 Online FlashGQA Softmax (Prefill + MME Decode/Verify, < 24 KiB!).
//
// Consumes raw F32 QK tiles from MME `qsa_pf_qk` or `qsa_qk_b2_f32` (`Bc` in {128..2176}, multiple of 128)
// and produces linear BF16 probabilities `p_out [Bc, Rows]` + exact FP32 online `(m_state, l_state, alpha_out)`.
//
// Supports ALL 4 QSA mask modes in one unified kernel:
//   - mask_mode == 0: Full unmasked tile (dense past KV tile).
//   - mask_mode == 1: Causal prefix (`col_start + k <= pos[tok_base + tok]`).
//   - mask_mode == 2: Exact Sparse Compressed-4 Block Bitmask + Causal (`blk_mask[(col_start + k) >> 2]` & `<= pos`),
//                     skipping 100% of empty 64-col vectors (`m16 == 0`) with zero `s_in` loads & zero `exp2` ops!
//   - mask_mode == 3: Per-row gathered prefix (`k < sel_lens[tok_base + tok]`, for MME sparse decode `W=2176`!).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 s_in      F32  [Bc, Rows]           raw F32 QK score tile (Bc <= 2176, multiple of 128)
//   1 positions I32  [T_full]             global token positions
//   2 sel_lens  I32  [T_full]             valid gathered KV lengths (read iff mask_mode == 3)
//   3 blk_mask  I32  [mask_words, T_full] 1-bit/block bitmask (read iff mask_mode == 2)
//   4 p_out     BF16 [Bc, Rows]           linear BF16 probabilities tile
//   5 m_state   F32  [1, Rows]            running row max (in scale*log2(e) units)
//   6 l_state   F32  [1, Rows]            running row sum
//   7 alpha_out F32  [1, Rows]            rescale factor exp2(m_old - m_new)
// Scalar SRFs (5):
//   S0 float scale       (0.0625f)
//   S1 int   col_start   (global key start column of this tile; used for mask_mode in {1, 2})
//   S2 int   tok_base    (global token offset of this Q-tile into positions/sel_lens/blk_mask)
//   S3 int   rows_per_kv (T_tile * 8; maps row r -> tok without integer division!)
//   S4 int   flags       (bit 0: is_first; bits 1..2: mask_mode [0=full, 1=causal, 2=sparse_mask, 3=sel_len])
// Index space: dim 1 = 4-row group g in [0 .. Rows / 4) -> add_tpc(..., Rows / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define QPF_MAX_V64 36  // 36 * 64 = 2304 >= 2176 cols; 4 * 36 * 256B = 36 KiB VLM (out of 80 KiB!)
__local__ float64 qpf_s[4][QPF_MAX_V64];
__local__ int     qpf_act[QPF_MAX_V64];

#define QPF_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                     \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                     \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                     \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                     \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                            \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                            \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                            \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                            \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                          \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                          \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                          \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                          \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;          \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                               \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                               \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                      \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                   \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                             \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                             \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                             \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                             \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                    \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                          \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                          \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                          \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                          \
} while (0)

#define QPF_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));  \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));  \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_));  \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_));  \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                     \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                     \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_));                     \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_));                     \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh4, 0, a0_));                                         \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh4, 0, a1_));                                         \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh4, 0, a2_));                                         \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh4, 0, a3_));                                         \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh2, 0, a0_));                                         \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh2, 0, a1_));                                         \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh2, 0, a2_));                                         \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh2, 0, a3_));                                         \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh1, 0, a0_));                                        \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh1, 0, a1_));                                        \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh1, 0, a2_));                                        \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh1, 0, a3_));                                        \
} while (0)

#define QPF_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));   \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));   \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));   \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));   \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                   \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                   \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                   \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                   \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                      \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                      \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                      \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                      \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                          \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                          \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                          \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                          \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                          \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                          \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                          \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                          \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                    \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                    \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                    \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                    \
} while (0)

void main(tensor s_in, tensor positions, tensor sel_lens, tensor blk_mask,
          tensor p_out, tensor m_state, tensor l_state, tensor alpha_out,
          float scale, int col_start, int tok_base, int rows_per_kv, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Bc = get_dim_size(s_in, 0);
    const int n_v64 = Bc >> 6;
    const int n_v128 = Bc >> 7;
    const int is_first  = flags & 1;
    const int mask_mode = (flags >> 1) & 3;
    const int mask_words = (mask_mode == 2) ? get_dim_size(blk_mask, 0) : 0;

    const float kl = scale * 1.44269504088896341f;
    const float64 neg_m = -1.0e30f;
    const float64 z0 = 0.0f;
    const bfloat128 z_bf = (bfloat128)0;

    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_i = as_int64(lane_u);
    const int64 lane_div4 = as_int64(lane_u >> 2);  // 0..15 (block within 64-col vector)
    const uint64 lanes8 = lane_u & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        const int r1 = r0 + 1;
        const int r2 = r0 + 2;
        const int r3 = r0 + 3;

        const int r_in_kv = (r0 >= rows_per_kv) ? (r0 - rows_per_kv) : r0;
        const int tok = tok_base + (r_in_kv >> 3);

        // Determine active column upper bound `col_hi` in [0, Bc]
        int col_hi = Bc;
        if (mask_mode == 1 || mask_mode == 2) {
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, positions));
            int vis = (pos >= 0) ? (pos + 1 - col_start) : 0;
            if (vis < 0) vis = 0;
            if (vis > Bc) vis = Bc;
            col_hi = vis;
        } else if (mask_mode == 3) {
            int sl = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, sel_lens));
            if (sl < 0) sl = 0;
            if (sl > Bc) sl = Bc;
            col_hi = sl;
        }

        // ---- Pass 1: Load active 64-col F32 vectors into VLM + 4-way row max ----
        float64 bm0 = neg_m, bm1 = neg_m, bm2 = neg_m, bm3 = neg_m;
        int any_active = 0;
        const int w_tile_base = col_start >> 7;  // 128 cols = 32 blocks = 1 uint32 word

#pragma nounroll
        for (int v = 0; v < n_v64; ++v) {
            const int c = v << 6;
            if (c >= col_hi) {
                qpf_act[v] = 0;
                continue;
            }
            unsigned int m16 = 0xffffu;
            if (mask_mode == 2) {
                const int w_idx = w_tile_base + (v >> 1);
                if (w_idx < mask_words) {
                    const unsigned int mw = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){w_idx, tok, 0, 0, 0}, blk_mask));
                    m16 = ((v & 1) == 0) ? (mw & 0xffffu) : (mw >> 16);
                } else {
                    m16 = 0u;
                }
                if (m16 == 0u) {
                    qpf_act[v] = 0;
                    continue;
                }
            }

            qpf_act[v] = 1;
            any_active = 1;
            float64 x0 = v_f32_ld_tnsr_b((int5){c, r0, 0, 0, 0}, s_in) * kl;
            float64 x1 = v_f32_ld_tnsr_b((int5){c, r1, 0, 0, 0}, s_in) * kl;
            float64 x2 = v_f32_ld_tnsr_b((int5){c, r2, 0, 0, 0}, s_in) * kl;
            float64 x3 = v_f32_ld_tnsr_b((int5){c, r3, 0, 0, 0}, s_in) * kl;

            if (m16 != 0xffffu) {
                const bool64 bok = v_u32_cmp_neq_b(v_u32_shr_b((uint64)m16, lane_div4) & 1u, 0u);
                x0 = v_f32_mov_vb(x0, 0, neg_m, bok, 0);
                x1 = v_f32_mov_vb(x1, 0, neg_m, bok, 0);
                x2 = v_f32_mov_vb(x2, 0, neg_m, bok, 0);
                x3 = v_f32_mov_vb(x3, 0, neg_m, bok, 0);
            }
            if (c + 64 > col_hi) {
                const int rem = col_hi - c;
                x0 = v_f32_sel_less_i32_b(lane_i, rem, x0, neg_m);
                x1 = v_f32_sel_less_i32_b(lane_i, rem, x1, neg_m);
                x2 = v_f32_sel_less_i32_b(lane_i, rem, x2, neg_m);
                x3 = v_f32_sel_less_i32_b(lane_i, rem, x3, neg_m);
            }
            qpf_s[0][v] = x0; qpf_s[1][v] = x1; qpf_s[2][v] = x2; qpf_s[3][v] = x3;
            bm0 = v_f32_max_b(bm0, x0); bm1 = v_f32_max_b(bm1, x1);
            bm2 = v_f32_max_b(bm2, x2); bm3 = v_f32_max_b(bm3, x3);
        }

        // Fast empty-tile path (0 active blocks in this KV tile!)
        if (!any_active) {
#pragma nounroll
            for (int p = 0; p < n_v128; ++p) {
                const int c = p << 7;
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, p_out, z_bf);
            }
            if (is_first) {
                v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, m_state, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, m_state, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, m_state, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, m_state, neg_m, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, l_state, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, l_state, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, l_state, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, l_state, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, alpha_out, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, alpha_out, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, alpha_out, z0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, alpha_out, z0, 0, 0);
            } else {
                const float64 one = 1.0f;
                v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, alpha_out, one, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, alpha_out, one, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, alpha_out, one, 0, 0);
                v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, alpha_out, one, 0, 0);
            }
            continue;
        }

        // ---- Online (m, l, alpha) state update ----
        float64 mt0, mt1, mt2, mt3;
        QPF_RMAX4(bm0, bm1, bm2, bm3, mt0, mt1, mt2, mt3);
        mt0 = v_f32_max_b(mt0, neg_m); mt1 = v_f32_max_b(mt1, neg_m);
        mt2 = v_f32_max_b(mt2, neg_m); mt3 = v_f32_max_b(mt3, neg_m);

        float64 mn0 = mt0, mn1 = mt1, mn2 = mt2, mn3 = mt3;
        float64 lp0 = z0,  lp1 = z0,  lp2 = z0,  lp3 = z0;
        float64 al0 = z0,  al1 = z0,  al2 = z0,  al3 = z0;
        if (!is_first) {
            const float64 mo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, m_state));
            const float64 mo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, m_state));
            const float64 mo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, 0, 0, 0}, m_state));
            const float64 mo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, 0, 0, 0}, m_state));
            const float64 lo0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, l_state));
            const float64 lo1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, l_state));
            const float64 lo2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, 0, 0, 0}, l_state));
            const float64 lo3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, 0, 0, 0}, l_state));
            mn0 = v_f32_max_b(mo0, mt0); mn1 = v_f32_max_b(mo1, mt1);
            mn2 = v_f32_max_b(mo2, mt2); mn3 = v_f32_max_b(mo3, mt3);
            QPF_EXP2_4(mo0 - mn0, mo1 - mn1, mo2 - mn2, mo3 - mn3, al0, al1, al2, al3);
            lp0 = lo0 * al0; lp1 = lo1 * al1; lp2 = lo2 * al2; lp3 = lo3 * al3;
        }
        v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, m_state, mn0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, m_state, mn1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, m_state, mn2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, m_state, mn3, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, alpha_out, al0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, alpha_out, al1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, alpha_out, al2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, alpha_out, al3, 0, 0);

        // ---- Pass 2: 4-way FP32 Estrin-5 exp2 + 8-way interleaved linear BF16 pack -> p_out ----
        float64 acc0 = z0, acc1 = z0, acc2 = z0, acc3 = z0;
#pragma nounroll
        for (int p = 0; p < n_v128; ++p) {
            const int v0 = p << 1;
            const int v1 = v0 + 1;
            const int a0 = qpf_act[v0];
            const int a1 = qpf_act[v1];
            const int c = p << 7;
            if (a0 == 0 && a1 == 0) {
                v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, p_out, z_bf);
                v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, p_out, z_bf);
                continue;
            }
            float64 e00 = z0, e10 = z0, e20 = z0, e30 = z0;
            float64 e01 = z0, e11 = z0, e21 = z0, e31 = z0;
            if (a0 != 0) {
                QPF_EXP2_4(qpf_s[0][v0] - mn0, qpf_s[1][v0] - mn1, qpf_s[2][v0] - mn2, qpf_s[3][v0] - mn3,
                           e00, e10, e20, e30);
                acc0 += e00; acc1 += e10; acc2 += e20; acc3 += e30;
            }
            if (a1 != 0) {
                QPF_EXP2_4(qpf_s[0][v1] - mn0, qpf_s[1][v1] - mn1, qpf_s[2][v1] - mn2, qpf_s[3][v1] - mn3,
                           e01, e11, e21, e31);
                acc0 += e01; acc1 += e11; acc2 += e21; acc3 += e31;
            }
            bfloat128 b0, b1, b2, b3;
            DM_F32_QUAD_TO_BF16_LINEAR(e00, e01, e10, e11, e20, e21, e30, e31, b0, b1, b2, b3);
            v_bf16_st_tnsr((int5){c, r0, 0, 0, 0}, p_out, b0);
            v_bf16_st_tnsr((int5){c, r1, 0, 0, 0}, p_out, b1);
            v_bf16_st_tnsr((int5){c, r2, 0, 0, 0}, p_out, b2);
            v_bf16_st_tnsr((int5){c, r3, 0, 0, 0}, p_out, b3);
        }

        float64 rs0, rs1, rs2, rs3;
        QPF_RSUM4(acc0, acc1, acc2, acc3, rs0, rs1, rs2, rs3);
        v_f32_st_tnsr_partial((int5){0, r0, 0, 0, 0}, l_state, lp0 + rs0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, l_state, lp1 + rs1, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, l_state, lp2 + rs2, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, l_state, lp3 + rs3, 0, 0);
    }
}
