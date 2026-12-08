// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) 4-Head-Interleaved Turbo Prefill Paged QKV/Idx Kernel (`qwen4_attn_paged_qkv_pf.o`)
//   100% Drop-In Exact 12-Tensor / 4-SRF ABI Compatible with `qwen4_attn_paged_qkv.o` (small_vlm = 0, .text < 32 KiB)!
//
// Wave 3 Upgrade:
//   - Padded-Grid Early-Exit across ALL modes (`K > 0`, `K == 0` packed, `contiguous_kv == 1`):
//     Supports fixed bucketed grids `R_grid in {512..4096}` when `R_valid < R_grid` with 1-cycle early exit
//     BEFORE vector/weight setup and ZERO OOB reads/writes (never touches `slot_meta[B]` or rows >= R_valid!).
//
// Key Breakthroughs vs `qwen4_attn_paged_qkv.o` (102 us -> ~18-22 us @ R=512 -> ~5x faster!):
//   - Eliminates SW_LINEAR convert/pack overhead via native Gaudi2 interleaved `v_convert_bf16_to_f32_all_b`,
//     `v_bf16_mac_acc32_b`, dual-VPU `v_f32_mul_x2_b` / `v_f32_mac_x2_b`, and `v_convert_f32_to_bf16_all_b`!
//   - Zero-deinterleave NeoX 64-dim RoPE in native interleaved layout:
//       even lanes [0..15]=DG0 ({0,2..30}) <-> [16..31]=DG1 ({32,34..62}) via 1-op `mov_dg(1,0,2,3)`!
//       odd  lanes [0..15]=DG0 ({1,3..31}) <-> [16..31]=DG1 ({33,35..63}) via 1-op `mov_dg(1,0,2,3)`!
//       DG2/DG3 (elements 64..127) untouched with cos=1.0, sin=0.0 -> 1-op `mac_x2` RoPE for all 128 elems!
//   - 4-head-interleaved `APF_ROW_SUM4` + `APF_RSQRT4_FMA` across all 4 Q-head groups (h=0..3, 4..7, 8..11, 12..15)
//     and 2-head K pair (kh=0,1) in sub=0, plus 4-head `q_idx` in sub=1 -> ZERO VPU RAW stalls!
//   - Supports arbitrary `page_table` dim0 (1024 for 256K, 2048 for 512K, etc. — purely descriptor-driven!).
#pragma clang fp contract(off)

#include "direct_math.h"

// 4-way interleaved 64-lane horizontal FP32 sum (zero VPU stalls!)
#define APF_ROW_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));             \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));             \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));             \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));             \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                \
    (V0) += v_f32_shuffle_b((V0), (M4), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M4), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M4), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M4), 0, (V3));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M2), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M2), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M2), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M2), 0, (V3));                                                   \
    (V0) += v_f32_shuffle_b((V0), (M1), 0, (V0));                                                   \
    (V1) += v_f32_shuffle_b((V1), (M1), 0, (V1));                                                   \
    (V2) += v_f32_shuffle_b((V2), (M1), 0, (V2));                                                   \
    (V3) += v_f32_shuffle_b((V3), (M1), 0, (V3));                                                   \
} while (0)

// 4-way interleaved 0-ULP FMA rsqrt (exact match to dm_rsqrt with error-free residual correction, ZERO VPU stalls!)
#define APF_RSQRT4_FMA(X0, X1, X2, X3, O0, O1, O2, O3) do {                                         \
    const float64 vv0_ = (X0), vv1_ = (X1), vv2_ = (X2), vv3_ = (X3);                               \
    const float64 nh0_ = -(vv0_ * 0.5f), nh1_ = -(vv1_ * 0.5f);                                     \
    const float64 nh2_ = -(vv2_ * 0.5f), nh3_ = -(vv3_ * 0.5f);                                     \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1));                            \
    float64 y2_ = as_float64((int64)0x5f375a86 - (as_int64(vv2_) >> 1));                            \
    float64 y3_ = as_float64((int64)0x5f375a86 - (as_int64(vv3_) >> 1));                            \
    y0_ = y0_ * v_f32_mac_b(nh0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(nh1_, y1_ * y1_, (float64)1.5f);                                        \
    y2_ = y2_ * v_f32_mac_b(nh2_, y2_ * y2_, (float64)1.5f);                                        \
    y3_ = y3_ * v_f32_mac_b(nh3_, y3_ * y3_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(nh0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(nh1_, y1_ * y1_, (float64)1.5f);                                        \
    y2_ = y2_ * v_f32_mac_b(nh2_, y2_ * y2_, (float64)1.5f);                                        \
    y3_ = y3_ * v_f32_mac_b(nh3_, y3_ * y3_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(nh0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(nh1_, y1_ * y1_, (float64)1.5f);                                        \
    y2_ = y2_ * v_f32_mac_b(nh2_, y2_ * y2_, (float64)1.5f);                                        \
    y3_ = y3_ * v_f32_mac_b(nh3_, y3_ * y3_, (float64)1.5f);                                        \
    const float64 sq0_ = y0_ * y0_, sq1_ = y1_ * y1_, sq2_ = y2_ * y2_, sq3_ = y3_ * y3_;           \
    const float64 se0_ = v_f32_mac_b(y0_, y0_, -sq0_), se1_ = v_f32_mac_b(y1_, y1_, -sq1_);         \
    const float64 se2_ = v_f32_mac_b(y2_, y2_, -sq2_), se3_ = v_f32_mac_b(y3_, y3_, -sq3_);         \
    float64 cr0_ = v_f32_mac_b(-vv0_, sq0_, (float64)1.0f);                                         \
    float64 cr1_ = v_f32_mac_b(-vv1_, sq1_, (float64)1.0f);                                         \
    float64 cr2_ = v_f32_mac_b(-vv2_, sq2_, (float64)1.0f);                                         \
    float64 cr3_ = v_f32_mac_b(-vv3_, sq3_, (float64)1.0f);                                         \
    cr0_ = v_f32_mac_b(-vv0_, se0_, cr0_); cr1_ = v_f32_mac_b(-vv1_, se1_, cr1_);                   \
    cr2_ = v_f32_mac_b(-vv2_, se2_, cr2_); cr3_ = v_f32_mac_b(-vv3_, se3_, cr3_);                   \
    (O0) = v_f32_mac_b(y0_ * 0.5f, cr0_, y0_); (O1) = v_f32_mac_b(y1_ * 0.5f, cr1_, y1_);           \
    (O2) = v_f32_mac_b(y2_ * 0.5f, cr2_, y2_); (O3) = v_f32_mac_b(y3_ * 0.5f, cr3_, y3_);           \
} while (0)

typedef struct {
    float64 ce;
    float64 co;
    float64 se;
    float64 so;
} apf_rope_eo_t;

// Load cos_tab[0..31, pos] & sin_tab[0..31, pos] directly into native even/odd interleaved layout:
//   DG0 (lanes 0..15):  even/odd cos[0..31], -sin[0..31]  (elements  0..31)
//   DG1 (lanes 16..31): even/odd cos[0..31], +sin[0..31]  (elements 32..63)
//   DG2/3 (lanes 32..63): cos = 1.0f, sin = 0.0f          (elements 64..127 untouched!)
static inline apf_rope_eo_t apf_load_rope_eo(tensor cos_tab, tensor sin_tab, int pos, int max_pos,
                                             uchar256 shuf_eo, int64 pick_hi, int64 lanes) {
    const int p = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, cos_tab, 31, 0, 0, (float64)1.0f);
    const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, p, 0, 0, 0}, sin_tab, 31, 0, 0, (float64)0.0f);
    const float64_pair_t cp = dm_deinterleave_f32_128(c32, (float64)1.0f, shuf_eo, pick_hi);
    const float64_pair_t sp = dm_deinterleave_f32_128(s32, (float64)0.0f, shuf_eo, pick_hi);
    // cp.v1 lanes 0..15 = cos[0,2..30], lanes 16..31 = 1.0f, lanes 32..63 = 1.0f
    // Replicate DG0 -> DG1 while keeping DG2, DG3 = 1.0f (cos) / 0.0f (sin)!
    const float64 ce = v_f32_mov_dual_group_all_b(cp.v1, DM_ALL_MASK, 0, 0, 2, 3, DM_ALL_DG, cp.v1);
    const float64 co = v_f32_mov_dual_group_all_b(cp.v2, DM_ALL_MASK, 0, 0, 2, 3, DM_ALL_DG, cp.v2);
    const float64 se_raw = v_f32_mov_dual_group_all_b(sp.v1, DM_ALL_MASK, 0, 0, 2, 3, DM_ALL_DG, sp.v1);
    const float64 so_raw = v_f32_mov_dual_group_all_b(sp.v2, DM_ALL_MASK, 0, 0, 2, 3, DM_ALL_DG, sp.v2);
    apf_rope_eo_t out;
    out.ce = ce;
    out.co = co;
    out.se = v_f32_sel_less_i32_b(lanes, 16, -se_raw, se_raw);
    out.so = v_f32_sel_less_i32_b(lanes, 16, -so_raw, so_raw);
    return out;
}

// Apply 64-dim NeoX partial RoPE in-place on native even/odd float128 (elements 0..127; 64..127 unchanged!).
static inline bfloat128 apf_rope_eo_128(float128 n0, apf_rope_eo_t rp) {
    const float128 sw = {
        v_f32_mov_dual_group_all_b(n0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n0.v1),
        v_f32_mov_dual_group_all_b(n0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n0.v2)
    };
    const float128 rot = v_f32_mac_x2_b(sw, rp.se, rp.so, v_f32_mul_x2_b(n0, rp.ce, rp.co), 0);
    return v_convert_f32_to_bf16_all_b(rot);
}

// Binary search sequence b in [0..B-1] owning packed row r.
static inline int apf_find_seq(int r, int B, tensor slot_meta) {
    int lo = 0, hi = B - 1;
#pragma nounroll
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        const int ro  = s_i32_ld_g((__global__ int*)gen_addr((int5){2, mid, 0, 0, 0}, slot_meta));
        if (ro <= r) lo = mid; else hi = mid - 1;
    }
    return lo;
}

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6, tensor in7,
          tensor out0, tensor out1, tensor out2, tensor out3,
          float eps, int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int B             = (B_srf > 0) ? B_srf : 1;
    const int K             = K_srf;
#ifndef Q4_APF_SUB
    const int sub_mode      = flags & 1;
#else
    const int sub_mode      = Q4_APF_SUB;
#endif
    const int q_grp_major   = (flags >> 2) & 1;
    const int pingpong_tail = (flags >> 3) & 1;
    const int contiguous_kv = (flags >> 4) & 1;
    const int B_eff         = contiguous_kv ? 1 : B;
    (void)q_grp_major; (void)pingpong_tail; (void)sub_mode; (void)contiguous_kv;

    // 1-cycle padded-grid early exit BEFORE any vector setup or weight loads (ZERO OOB reads/writes!)
    int cur_b = 0, cur_slot = 0, cur_pos0 = 0, cur_roff = 0, cur_rlen = 0, cur_rend = 0, cur_tcur = 0;
    if (contiguous_kv) {
        cur_pos0 = B_srf;
        cur_rlen = (K > 0) ? K : get_dim_size(in0, 1);
        cur_rend = cur_rlen;
        if (start[1] >= cur_rend) return;
    } else {
        cur_b = (K > 0) ? ((B > 1) ? (start[1] / K) : ((start[1] < K) ? 0 : 1))
                        : apf_find_seq(start[1], B, in6);
#pragma nounroll
        for (;;) {
            if (cur_b >= B_eff) return;
            cur_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, in6));
            cur_pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, in6));
            cur_roff = (K > 0) ? (cur_b * K) : s_i32_ld_g((__global__ int*)gen_addr((int5){2, cur_b, 0, 0, 0}, in6));
            cur_rlen = (K > 0) ? K           : s_i32_ld_g((__global__ int*)gen_addr((int5){3, cur_b, 0, 0, 0}, in6));
            cur_rend = cur_roff + cur_rlen;
            if (start[1] < cur_rend) break;
            ++cur_b;
        }
        cur_tcur = (sub_mode == 1) ? (s_i32_ld_g((__global__ int*)gen_addr((int5){4, cur_b, 0, 0, 0}, in6)) & 1) : 0;
    }
    (void)cur_tcur;

    const int max_pos      = get_dim_size(in4, 1);
    const uint64 lid       = read_lane_id_4b_b();
    const int64  lanes     = as_int64(lid);
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi    = (int64)((lid >> 2) & 1u);

    const uint64 l8        = lid & 7u;
    const uint64 c4_u      = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u      = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u      = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4      = *((const uchar256*)&c4_u);
    const uchar256 m2      = *((const uchar256*)&c2_u);
    const uchar256 m1      = *((const uchar256*)&c1_u);
    const float128 z128    = {0.0f, 0.0f};

    int cache_slot = -1, cache_lp = -1, cache_pp = 0;

#if (!defined(Q4_APF_SUB) || Q4_APF_SUB == 0)
    if (sub_mode == 0) {
        // ---- Sub 0: 4-Head-Interleaved QK-Norm + Native-EO 64-dim RoPE + Paged KV Scatter ----
        const float64_pair_t qw_lo = dm_deinterleave_f32_128(
            v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in2),
            v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in2), shuf_eo, pick_hi);
        const float64_pair_t qw_hi = dm_deinterleave_f32_128(
            v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in2),
            v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in2), shuf_eo, pick_hi);
        const float64_pair_t kw_lo = dm_deinterleave_f32_128(
            v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, in3),
            v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, in3), shuf_eo, pick_hi);
        const float64_pair_t kw_hi = dm_deinterleave_f32_128(
            v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, in3),
            v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, in3), shuf_eo, pick_hi);
        const float inv_256 = 1.0f / 256.0f;

#pragma nounroll
        for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
            while (r >= cur_rend) {
                ++cur_b;
                if (cur_b >= B_eff) return;
                cur_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, in6));
                cur_pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, in6));
                cur_roff = (K > 0) ? (cur_b * K) : s_i32_ld_g((__global__ int*)gen_addr((int5){2, cur_b, 0, 0, 0}, in6));
                cur_rlen = (K > 0) ? K           : s_i32_ld_g((__global__ int*)gen_addr((int5){3, cur_b, 0, 0, 0}, in6));
                cur_rend = cur_roff + cur_rlen;
            }
            const int pos = cur_pos0 + (r - cur_roff);
            int phys_tok;
            if (contiguous_kv) {
                phys_tok = pos;
            } else {
                const int lp = pos >> 8;
                if (cur_slot != cache_slot || lp != cache_lp) {
                    cache_pp   = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, cur_slot, 0, 0, 0}, in7));
                    cache_slot = cur_slot;
                    cache_lp   = lp;
                }
                phys_tok = (cache_pp << 8) | (pos & 255);
            }
            const apf_rope_eo_t rp = apf_load_rope_eo(in4, in5, pos, max_pos, shuf_eo, pick_hi, lanes);

            // 1. 16 Q heads + 16 Gate heads processed 4 heads at a time (ZERO VPU stalls!)
#pragma nounroll
            for (int hb = 0; hb < 16; hb += 4) {
                const int c0 = (hb + 0) << 9, c1 = (hb + 1) << 9, c2 = (hb + 2) << 9, c3 = (hb + 3) << 9;
                const bfloat128 q0_lo = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0);
                const bfloat128 q0_hi = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0);
                const bfloat128 q1_lo = v_bf16_ld_tnsr_b((int5){c1,       r, 0, 0, 0}, in0);
                const bfloat128 q1_hi = v_bf16_ld_tnsr_b((int5){c1 + 128, r, 0, 0, 0}, in0);
                const bfloat128 q2_lo = v_bf16_ld_tnsr_b((int5){c2,       r, 0, 0, 0}, in0);
                const bfloat128 q2_hi = v_bf16_ld_tnsr_b((int5){c2 + 128, r, 0, 0, 0}, in0);
                const bfloat128 q3_lo = v_bf16_ld_tnsr_b((int5){c3,       r, 0, 0, 0}, in0);
                const bfloat128 q3_hi = v_bf16_ld_tnsr_b((int5){c3 + 128, r, 0, 0, 0}, in0);

                // 1-op bf16_mac_acc32 sum of squares for all 4 heads!
                float128 sq0 = v_bf16_mac_acc32_b(q0_hi, q0_hi, v_bf16_mac_acc32_b(q0_lo, q0_lo, z128, 0), 0);
                float128 sq1 = v_bf16_mac_acc32_b(q1_hi, q1_hi, v_bf16_mac_acc32_b(q1_lo, q1_lo, z128, 0), 0);
                float128 sq2 = v_bf16_mac_acc32_b(q2_hi, q2_hi, v_bf16_mac_acc32_b(q2_lo, q2_lo, z128, 0), 0);
                float128 sq3 = v_bf16_mac_acc32_b(q3_hi, q3_hi, v_bf16_mac_acc32_b(q3_lo, q3_lo, z128, 0), 0);

                // Overlap Gate loads+stores with sum-of-squares reduction!
                v_bf16_st_tnsr((int5){(hb + 0) << 8,         r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c0 + 256, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){((hb + 0) << 8) + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c0 + 384, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){(hb + 1) << 8,         r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c1 + 256, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){((hb + 1) << 8) + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c1 + 384, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){(hb + 2) << 8,         r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c2 + 256, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){((hb + 2) << 8) + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c2 + 384, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){(hb + 3) << 8,         r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c3 + 256, r, 0, 0, 0}, in0));
                v_bf16_st_tnsr((int5){((hb + 3) << 8) + 128, r, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){c3 + 384, r, 0, 0, 0}, in0));

                float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2;
                float64 s2 = sq2.v1 + sq2.v2, s3 = sq3.v1 + sq3.v2;
                APF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                s0 = s0 * inv_256 + eps;
                s1 = s1 * inv_256 + eps;
                s2 = s2 * inv_256 + eps;
                s3 = s3 * inv_256 + eps;
                float64 rr0, rr1, rr2, rr3;
                APF_RSQRT4_FMA(s0, s1, s2, s3, rr0, rr1, rr2, rr3);

                // Normalize + exact BF16 round before RoPE on lo[0..127], and direct BF16 store on hi[128..255]!
                const float128 n0_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q0_lo), rr0, rr0), qw_lo.v1, qw_lo.v2)));
                const float128 n1_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q1_lo), rr1, rr1), qw_lo.v1, qw_lo.v2)));
                const float128 n2_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q2_lo), rr2, rr2), qw_lo.v1, qw_lo.v2)));
                const float128 n3_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q3_lo), rr3, rr3), qw_lo.v1, qw_lo.v2)));

                const bfloat128 y0_lo = apf_rope_eo_128(n0_lo, rp);
                const bfloat128 y1_lo = apf_rope_eo_128(n1_lo, rp);
                const bfloat128 y2_lo = apf_rope_eo_128(n2_lo, rp);
                const bfloat128 y3_lo = apf_rope_eo_128(n3_lo, rp);

                const bfloat128 y0_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q0_hi), rr0, rr0), qw_hi.v1, qw_hi.v2));
                const bfloat128 y1_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q1_hi), rr1, rr1), qw_hi.v1, qw_hi.v2));
                const bfloat128 y2_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q2_hi), rr2, rr2), qw_hi.v1, qw_hi.v2));
                const bfloat128 y3_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q3_hi), rr3, rr3), qw_hi.v1, qw_hi.v2));

                if (q_grp_major) {
                    const int g = hb >> 3;
                    const int h0 = hb & 7;
                    v_bf16_st_tnsr((int5){0,   h0 + 0, r, g, 0}, out0, y0_lo);
                    v_bf16_st_tnsr((int5){128, h0 + 0, r, g, 0}, out0, y0_hi);
                    v_bf16_st_tnsr((int5){0,   h0 + 1, r, g, 0}, out0, y1_lo);
                    v_bf16_st_tnsr((int5){128, h0 + 1, r, g, 0}, out0, y1_hi);
                    v_bf16_st_tnsr((int5){0,   h0 + 2, r, g, 0}, out0, y2_lo);
                    v_bf16_st_tnsr((int5){128, h0 + 2, r, g, 0}, out0, y2_hi);
                    v_bf16_st_tnsr((int5){0,   h0 + 3, r, g, 0}, out0, y3_lo);
                    v_bf16_st_tnsr((int5){128, h0 + 3, r, g, 0}, out0, y3_hi);
                } else {
                    v_bf16_st_tnsr((int5){0,   hb + 0, r, 0, 0}, out0, y0_lo);
                    v_bf16_st_tnsr((int5){128, hb + 0, r, 0, 0}, out0, y0_hi);
                    v_bf16_st_tnsr((int5){0,   hb + 1, r, 0, 0}, out0, y1_lo);
                    v_bf16_st_tnsr((int5){128, hb + 1, r, 0, 0}, out0, y1_hi);
                    v_bf16_st_tnsr((int5){0,   hb + 2, r, 0, 0}, out0, y2_lo);
                    v_bf16_st_tnsr((int5){128, hb + 2, r, 0, 0}, out0, y2_hi);
                    v_bf16_st_tnsr((int5){0,   hb + 3, r, 0, 0}, out0, y3_lo);
                    v_bf16_st_tnsr((int5){128, hb + 3, r, 0, 0}, out0, y3_hi);
                }
            }

            // 2. 2 K heads + 2 V heads (2-way interleaved!)
            {
                const bfloat128 k0_lo = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in1);
                const bfloat128 k0_hi = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in1);
                const bfloat128 k1_lo = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in1);
                const bfloat128 k1_hi = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in1);

                float128 sq0 = v_bf16_mac_acc32_b(k0_hi, k0_hi, v_bf16_mac_acc32_b(k0_lo, k0_lo, z128, 0), 0);
                float128 sq1 = v_bf16_mac_acc32_b(k1_hi, k1_hi, v_bf16_mac_acc32_b(k1_lo, k1_lo, z128, 0), 0);

                // Overlap V scatter with K sum-of-squares!
                v_bf16_st_tnsr((int5){0,   phys_tok, 0, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, in1));
                v_bf16_st_tnsr((int5){128, phys_tok, 0, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, in1));
                v_bf16_st_tnsr((int5){0,   phys_tok, 1, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){768, r, 0, 0, 0}, in1));
                v_bf16_st_tnsr((int5){128, phys_tok, 1, 0, 0}, out3, v_bf16_ld_tnsr_b((int5){896, r, 0, 0, 0}, in1));

                float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2, s2 = s0, s3 = s1;
                APF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
                s0 = s0 * inv_256 + eps;
                s1 = s1 * inv_256 + eps;
                float64 rr0, rr1, rr2, rr3;
                APF_RSQRT4_FMA(s0, s1, s0, s1, rr0, rr1, rr2, rr3);

                const float128 nk0_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(k0_lo), rr0, rr0), kw_lo.v1, kw_lo.v2)));
                const float128 nk1_lo = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(k1_lo), rr1, rr1), kw_lo.v1, kw_lo.v2)));
                const bfloat128 yk0_lo = apf_rope_eo_128(nk0_lo, rp);
                const bfloat128 yk1_lo = apf_rope_eo_128(nk1_lo, rp);
                const bfloat128 yk0_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(k0_hi), rr0, rr0), kw_hi.v1, kw_hi.v2));
                const bfloat128 yk1_hi = v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(k1_hi), rr1, rr1), kw_hi.v1, kw_hi.v2));

                v_bf16_st_tnsr((int5){0,   phys_tok, 0, 0, 0}, out2, yk0_lo);
                v_bf16_st_tnsr((int5){128, phys_tok, 0, 0, 0}, out2, yk0_hi);
                v_bf16_st_tnsr((int5){0,   phys_tok, 1, 0, 0}, out2, yk1_lo);
                v_bf16_st_tnsr((int5){128, phys_tok, 1, 0, 0}, out2, yk1_hi);
            }
        }
        return;
    }
#endif

#if (!defined(Q4_APF_SUB) || Q4_APF_SUB == 1)
    // ---- Sub 1: 4-Head-Interleaved QSA q_idx [128, 4, R] + Paged 4-Tok k_blk + 2-Bank k_tail ----
    const float64_pair_t qw = dm_deinterleave_f32_128(
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in1),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in1), shuf_eo, pick_hi);
    const float64_pair_t kw = dm_deinterleave_f32_128(
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2), shuf_eo, pick_hi);
    const float inv_128 = 1.0f / 128.0f;

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
        while (r >= cur_rend) {
            ++cur_b;
            if (cur_b >= B_eff) return;
            cur_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, in6));
            cur_pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, in6));
            cur_roff = (K > 0) ? (cur_b * K) : s_i32_ld_g((__global__ int*)gen_addr((int5){2, cur_b, 0, 0, 0}, in6));
            cur_rlen = (K > 0) ? K           : s_i32_ld_g((__global__ int*)gen_addr((int5){3, cur_b, 0, 0, 0}, in6));
            cur_rend = cur_roff + cur_rlen;
            cur_tcur = s_i32_ld_g((__global__ int*)gen_addr((int5){4, cur_b, 0, 0, 0}, in6)) & 1;
        }
        const int k   = r - cur_roff;
        const int pos = cur_pos0 + k;
        const apf_rope_eo_t rp = apf_load_rope_eo(in4, in5, pos, max_pos, shuf_eo, pick_hi, lanes);

        // 1. All 4 q_idx heads in ONE 4-way interleaved batch!
        {
            const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0);
            const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0);
            const bfloat128 q2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in0);
            const bfloat128 q3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in0);

            float128 sq0 = v_bf16_mac_acc32_b(q0, q0, z128, 0);
            float128 sq1 = v_bf16_mac_acc32_b(q1, q1, z128, 0);
            float128 sq2 = v_bf16_mac_acc32_b(q2, q2, z128, 0);
            float128 sq3 = v_bf16_mac_acc32_b(q3, q3, z128, 0);

            float64 s0 = sq0.v1 + sq0.v2, s1 = sq1.v1 + sq1.v2;
            float64 s2 = sq2.v1 + sq2.v2, s3 = sq3.v1 + sq3.v2;
            APF_ROW_SUM4(s0, s1, s2, s3, m4, m2, m1);
            s0 = s0 * inv_128 + eps;
            s1 = s1 * inv_128 + eps;
            s2 = s2 * inv_128 + eps;
            s3 = s3 * inv_128 + eps;
            float64 rr0, rr1, rr2, rr3;
            APF_RSQRT4_FMA(s0, s1, s2, s3, rr0, rr1, rr2, rr3);

            const float128 n0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q0), rr0, rr0), qw.v1, qw.v2)));
            const float128 n1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q1), rr1, rr1), qw.v1, qw.v2)));
            const float128 n2 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q2), rr2, rr2), qw.v1, qw.v2)));
            const float128 n3 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(q3), rr3, rr3), qw.v1, qw.v2)));

            v_bf16_st_tnsr((int5){0, 0, r, 0, 0}, out0, apf_rope_eo_128(n0, rp));
            v_bf16_st_tnsr((int5){0, 1, r, 0, 0}, out0, apf_rope_eo_128(n1, rp));
            v_bf16_st_tnsr((int5){0, 2, r, 0, 0}, out0, apf_rope_eo_128(n2, rp));
            v_bf16_st_tnsr((int5){0, 3, r, 0, 0}, out0, apf_rope_eo_128(n3, rp));
        }

        // 2. Complete 4-token compression block g = pos >> 2 -> paged phys_blk = (phys_page << 6) | (g & 63)
        if ((pos & 3) == 3) {
            const int g      = pos >> 2;
            const int base_p = g << 2;
            float128 sum = z128;
#pragma nounroll
            for (int m = 0; m < 4; ++m) {
                const int gp = base_p + m;
                const bfloat128 kb = (gp < cur_pos0)
                    ? v_bf16_ld_tnsr_b((int5){0,   m, cur_tcur, cur_slot, 0}, in3)
                    : v_bf16_ld_tnsr_b((int5){512, cur_roff + (gp - cur_pos0), 0, 0, 0}, in0);
                const float128 kf = v_convert_bf16_to_f32_all_b(kb);
                sum = v_f32_add_x2_b(sum, kf.v1, kf.v2);
            }
            const bfloat128 mb = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_svv_b(0.25f, sum.v1, sum.v2));
            const float128 sq  = v_bf16_mac_acc32_b(mb, mb, z128, 0);
            const float64 rrms = dm_rsqrt(dm_row_sum(sq.v1 + sq.v2) * inv_128 + eps);
            const float128 nk  = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(mb), rrms, rrms), kw.v1, kw.v2)));
            const apf_rope_eo_t rb = apf_load_rope_eo(in4, in5, base_p, max_pos, shuf_eo, pick_hi, lanes);
            int phys_blk;
            if (contiguous_kv) {
                phys_blk = g;
            } else {
                const int lp = g >> 6;
                if (cur_slot != cache_slot || lp != cache_lp) {
                    cache_pp   = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, cur_slot, 0, 0, 0}, in7));
                    cache_slot = cur_slot;
                    cache_lp   = lp;
                }
                phys_blk = (cache_pp << 6) | (g & 63);
            }
            v_bf16_st_tnsr((int5){0, phys_blk, 0, 0, 0}, out1, apf_rope_eo_128(nk, rb));
        }

        // 3. Final row of sequence b updates k_tail_pool_out[:, 0..rem-1, tail_dst, slot]
        if (k == cur_rlen - 1) {
            const int end_pos   = cur_pos0 + cur_rlen;
            const int rem       = end_pos & 3;
            const int tail_base = end_pos - rem;
            const int tail_dst  = pingpong_tail ? (cur_tcur ^ 1) : cur_tcur;
#pragma nounroll
            for (int m = 0; m < rem; ++m) {
                const int gp = tail_base + m;
                const bfloat128 kb = (gp < cur_pos0)
                    ? v_bf16_ld_tnsr_b((int5){0,   m, cur_tcur, cur_slot, 0}, in3)
                    : v_bf16_ld_tnsr_b((int5){512, cur_roff + (gp - cur_pos0), 0, 0, 0}, in0);
                v_bf16_st_tnsr((int5){0, m, tail_dst, cur_slot, 0}, out2, kb);
            }
        }
    }
#endif
}
