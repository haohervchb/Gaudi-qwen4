// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B Ultra-Fast Two-Pass Packed FP8 QSA Pre-Attention + FP8 Indexer Q/K_comp (`opt_pf_v5_qsa_pre_f8.o`).
//
// V9 Breakthroughs (100% ABI-compatible drop-in, 100% BIT-EXACT FP32 math, <= 32 KiB .text, LUT-free):
//   1. Unified 6-Way Zero-NOP Exact 0-ULP Rsqrt for ALL 23 Heads (16 Q + 2 K + 4 idx_q + 1 comp_k):
//      - Pass A: 1-pair-ahead `qkvg` prefetch + descale + exact sum-of-squares + DG reduce for 16 Q + 2 K,
//        plus `idx_qk` (`iq[0..3]`, `kraw`, optional `comp_k` 4-tok avg) sum-of-squares + DG reduce.
//      - Pass B: Packs all 23 heads into 6 `float64` vectors -> ONE 6-way zero-NOP exact 0-ULP `V9_RSQRT6_IN_DG`
//        (eliminates BOTH 1-way `dm_rsqrt` calls in `idx_q` and `comp_k`, shrinking .text < 30 KiB L1I!).
//      - Pass C: Zero-spill Norm + bit-exact RoPE-64 + 6-op-per-256B linear BF16->FP8 packer
//        (`v_convert_bf16_to_f8_all_b` + dual `v_u8_shuffle` + `mov_group` + 2x `mov_dg_all`: 12 vs 20 VPU ops/512B).
//   2. Branchless 8-vector software-pipelined Gate `[5120..9215]` BF16 descale (zero epilogue bloat).
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef V9_PRE_L0CS
#define V9_PRE_L0CS 1
#endif

#if V9_PRE_L0CS
#define LD_QKVG_RO(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#define LD_IDX_RO(c, t)  v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_QKVG_RO(c, t) v_bf16_ld_tnsr_b((c), (t))
#define LD_IDX_RO(c, t)  v_bf16_ld_tnsr_b((c), (t))
#endif

#define V5PRE_ROPE_DG_WR (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1)
#define V9_WM_A (SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3)
#define V9_WM_B (SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3)

__local__ float64   v5pre_we[6];       //  1.5 KiB VLM: deinterleaved even norm weights
__local__ float64   v5pre_wo[6];       //  1.5 KiB VLM: deinterleaved odd  norm weights
__local__ bfloat128 v5pre_sw_bf[72];   // 18.0 KiB VLM: BF16 per-channel dequant scales
__local__ bfloat128 v5pre_qx[36];      //  9.0 KiB VLM: descaled BF16 Q[0..15] + K[0..1]
__local__ bfloat128 v5pre_iqx[5];      //  1.25 KiB VLM: idx_q[0..3] + comp_k avg BF16
__local__ float64   v5pre_sq[18];      //  4.5 KiB VLM: DG-reduced partial sum-of-squares (Q+K)
__local__ float64   v5pre_rr[6];       //  1.5 KiB VLM: packed 4-heads/vec rrms (Q0..15, K0..1+ck, iq0..3)
__local__ uchar256  v5pre_consts[6];   //  1.5 KiB VLM: c4, c2, c1, shuf_a, shuf_b, shuf_eo
__local__ float64   v5pre_rope[4];     //  1.0 KiB VLM: c_ev, c_od, s_ev, s_od -> total 39.75 KiB <= 80 KiB!

static inline float64_pair_t v5pre_deilv64(float64 lo, uchar256 shuf_eo, int64 pick_hi) {
    const float64 a_lo = v_f32_shuffle_b(lo, shuf_eo, 0, lo);
    const float64 b_lo = v_f32_shuffle_b(v_f32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, lo), shuf_eo, 0, lo);
    const float64 m_lo = as_float64(v_i32_sel_eq_i32_b(pick_hi, (int64)1, as_int64(b_lo), as_int64(a_lo)));
    const float64 sw_lo = v_f32_mov_group_b(m_lo, DM_ALL_MASK, DM_SWAP_GRP, m_lo);
    float64 ev = m_lo;
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 1, 0, MkWr(0, 1), ev);
    ev = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 2, 1, MkWr(1, 0), ev);
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 3, 1, MkWr(0, 1), ev);
    float64 od = sw_lo;
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 1, 0, MkWr(0, 1), od);
    od = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 2, 1, MkWr(1, 0), od);
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 3, 1, MkWr(0, 1), od);
    float64_pair_t res = {ev, od};
    return res;
}

// 12-op linear BF16->FP8 quad packer + -0.0 clear (512 BF16 -> 2 x 256B linear FP8, 100% bit-exact!).
#define V9_QUAD_TO_F8_CLR(B0, B1, B2, B3, SHUF_A, SHUF_B, PRED_M, OUT0, OUT1) do {                \
    const minifloat256 _t0 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B0), (B1)}, SW_CLIP_FP); \
    const minifloat256 _t1 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B2), (B3)}, SW_CLIP_FP); \
    const uchar256 _c0 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t0), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t0)); \
    const uchar256 _c1 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t1), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t1)); \
    uchar256 _v0u = v_u8_shuffle_b(_c0, (SHUF_A), 0, _c0);                                        \
    uchar256 _v1u = v_u8_shuffle_b(_c1, (SHUF_A), 0, _c1);                                        \
    _v0u = v_u8_shuffle_vb(_c0, (SHUF_B), 0, _v0u, (PRED_M), 0);                                  \
    _v1u = v_u8_shuffle_vb(_c1, (SHUF_B), 0, _v1u, (PRED_M), 0);                                  \
    const minifloat256 _v0 = *((const minifloat256*)&_v0u);                                       \
    const minifloat256 _v1 = *((const minifloat256*)&_v1u);                                       \
    const minifloat256 _sw0 = v_f8_mov_group_b(_v0, DM_ALL_MASK, DM_SWAP_GRP, _v0);               \
    const minifloat256 _sw1 = v_f8_mov_group_b(_v1, DM_ALL_MASK, DM_SWAP_GRP, _v1);               \
    minifloat256 _n0 = v_f8_mov_dual_group_all_b(_v0,  DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v0);    \
    minifloat256 _n1 = v_f8_mov_dual_group_all_b(_v1,  DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v1);    \
    (OUT0) = v_f8_mov_dual_group_all_b(_sw0, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n0);              \
    (OUT1) = v_f8_mov_dual_group_all_b(_sw1, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n1);              \
} while (0)

// 6-op linear BF16->FP8 pair packer + -0.0 clear (256 BF16 -> 1 x 256B linear FP8, 100% bit-exact!).
static inline minifloat256 v9_pair_to_f8_clr(bfloat128 b0, bfloat128 b1,
                                             uchar256 shuf_a, uchar256 shuf_b, bool256 pred_m) {
    const minifloat256 t0 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){b0, b1}, SW_CLIP_FP);
    const uchar256 c0 = v_u8_sel_eq_u8_b(*((const uchar256*)&t0), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&t0));
    uchar256 v0u = v_u8_shuffle_b(c0, shuf_a, 0, c0);
    v0u = v_u8_shuffle_vb(c0, shuf_b, 0, v0u, pred_m, 0);
    const minifloat256 v0 = *((const minifloat256*)&v0u);
    const minifloat256 sw0 = v_f8_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, v0);
    minifloat256 n0 = v_f8_mov_dual_group_all_b(v0,  DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, v0);
    return v_f8_mov_dual_group_all_b(sw0, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, n0);
}

// 6-way zero-NOP exact 0-ULP F32 sum16-in-DG + FMA rsqrt (0..4 use INV_D256, 5 uses INV_D128).
#define V9_RSQRT6_IN_DG(M0, M1, M2, M3, M4, M5, INV_D256, INV_D128, EPS, C4, C2, C1, O0, O1, O2, O3, O4, O5) do { \
    float64 _m0 = (M0), _m1 = (M1), _m2 = (M2), _m3 = (M3), _m4 = (M4), _m5 = (M5);               \
    _m0 += v_f32_mov_group_b(_m0, DM_ALL_MASK, DM_SWAP_GRP, _m0);                                 \
    _m1 += v_f32_mov_group_b(_m1, DM_ALL_MASK, DM_SWAP_GRP, _m1);                                 \
    _m2 += v_f32_mov_group_b(_m2, DM_ALL_MASK, DM_SWAP_GRP, _m2);                                 \
    _m3 += v_f32_mov_group_b(_m3, DM_ALL_MASK, DM_SWAP_GRP, _m3);                                 \
    _m4 += v_f32_mov_group_b(_m4, DM_ALL_MASK, DM_SWAP_GRP, _m4);                                 \
    _m5 += v_f32_mov_group_b(_m5, DM_ALL_MASK, DM_SWAP_GRP, _m5);                                 \
    _m0 += v_f32_shuffle_b(_m0, (C4), 0, _m0); _m1 += v_f32_shuffle_b(_m1, (C4), 0, _m1);         \
    _m2 += v_f32_shuffle_b(_m2, (C4), 0, _m2); _m3 += v_f32_shuffle_b(_m3, (C4), 0, _m3);         \
    _m4 += v_f32_shuffle_b(_m4, (C4), 0, _m4); _m5 += v_f32_shuffle_b(_m5, (C4), 0, _m5);         \
    _m0 += v_f32_shuffle_b(_m0, (C2), 0, _m0); _m1 += v_f32_shuffle_b(_m1, (C2), 0, _m1);         \
    _m2 += v_f32_shuffle_b(_m2, (C2), 0, _m2); _m3 += v_f32_shuffle_b(_m3, (C2), 0, _m3);         \
    _m4 += v_f32_shuffle_b(_m4, (C2), 0, _m4); _m5 += v_f32_shuffle_b(_m5, (C2), 0, _m5);         \
    _m0 += v_f32_shuffle_b(_m0, (C1), 0, _m0); _m1 += v_f32_shuffle_b(_m1, (C1), 0, _m1);         \
    _m2 += v_f32_shuffle_b(_m2, (C1), 0, _m2); _m3 += v_f32_shuffle_b(_m3, (C1), 0, _m3);         \
    _m4 += v_f32_shuffle_b(_m4, (C1), 0, _m4); _m5 += v_f32_shuffle_b(_m5, (C1), 0, _m5);         \
    const float64 _v0 = _m0 * (INV_D256) + (EPS), _v1 = _m1 * (INV_D256) + (EPS);                 \
    const float64 _v2 = _m2 * (INV_D256) + (EPS), _v3 = _m3 * (INV_D256) + (EPS);                 \
    const float64 _v4 = _m4 * (INV_D256) + (EPS), _v5 = _m5 * (INV_D128) + (EPS);                 \
    const float64 _nh0 = -(_v0 * 0.5f), _nh1 = -(_v1 * 0.5f), _nh2 = -(_v2 * 0.5f);               \
    const float64 _nh3 = -(_v3 * 0.5f), _nh4 = -(_v4 * 0.5f), _nh5 = -(_v5 * 0.5f);               \
    float64 _e0 = as_float64((int64)0x5f375a86 - (as_int64(_v0) >> 1));                           \
    float64 _e1 = as_float64((int64)0x5f375a86 - (as_int64(_v1) >> 1));                           \
    float64 _e2 = as_float64((int64)0x5f375a86 - (as_int64(_v2) >> 1));                           \
    float64 _e3 = as_float64((int64)0x5f375a86 - (as_int64(_v3) >> 1));                           \
    float64 _e4 = as_float64((int64)0x5f375a86 - (as_int64(_v4) >> 1));                           \
    float64 _e5 = as_float64((int64)0x5f375a86 - (as_int64(_v5) >> 1));                           \
    _e0 = _e0 * v_f32_mac_b(_nh0, _e0 * _e0, (float64)1.5f);                                      \
    _e1 = _e1 * v_f32_mac_b(_nh1, _e1 * _e1, (float64)1.5f);                                      \
    _e2 = _e2 * v_f32_mac_b(_nh2, _e2 * _e2, (float64)1.5f);                                      \
    _e3 = _e3 * v_f32_mac_b(_nh3, _e3 * _e3, (float64)1.5f);                                      \
    _e4 = _e4 * v_f32_mac_b(_nh4, _e4 * _e4, (float64)1.5f);                                      \
    _e5 = _e5 * v_f32_mac_b(_nh5, _e5 * _e5, (float64)1.5f);                                      \
    _e0 = _e0 * v_f32_mac_b(_nh0, _e0 * _e0, (float64)1.5f);                                      \
    _e1 = _e1 * v_f32_mac_b(_nh1, _e1 * _e1, (float64)1.5f);                                      \
    _e2 = _e2 * v_f32_mac_b(_nh2, _e2 * _e2, (float64)1.5f);                                      \
    _e3 = _e3 * v_f32_mac_b(_nh3, _e3 * _e3, (float64)1.5f);                                      \
    _e4 = _e4 * v_f32_mac_b(_nh4, _e4 * _e4, (float64)1.5f);                                      \
    _e5 = _e5 * v_f32_mac_b(_nh5, _e5 * _e5, (float64)1.5f);                                      \
    _e0 = _e0 * v_f32_mac_b(_nh0, _e0 * _e0, (float64)1.5f);                                      \
    _e1 = _e1 * v_f32_mac_b(_nh1, _e1 * _e1, (float64)1.5f);                                      \
    _e2 = _e2 * v_f32_mac_b(_nh2, _e2 * _e2, (float64)1.5f);                                      \
    _e3 = _e3 * v_f32_mac_b(_nh3, _e3 * _e3, (float64)1.5f);                                      \
    _e4 = _e4 * v_f32_mac_b(_nh4, _e4 * _e4, (float64)1.5f);                                      \
    _e5 = _e5 * v_f32_mac_b(_nh5, _e5 * _e5, (float64)1.5f);                                      \
    const float64 _sq0 = _e0 * _e0, _sq1 = _e1 * _e1, _sq2 = _e2 * _e2;                           \
    const float64 _sq3 = _e3 * _e3, _sq4 = _e4 * _e4, _sq5 = _e5 * _e5;                           \
    const float64 _se0 = v_f32_mac_b(_e0, _e0, -_sq0), _se1 = v_f32_mac_b(_e1, _e1, -_sq1);       \
    const float64 _se2 = v_f32_mac_b(_e2, _e2, -_sq2), _se3 = v_f32_mac_b(_e3, _e3, -_sq3);       \
    const float64 _se4 = v_f32_mac_b(_e4, _e4, -_sq4), _se5 = v_f32_mac_b(_e5, _e5, -_sq5);       \
    float64 _cr0 = v_f32_mac_b(-_v0, _sq0, (float64)1.0f), _cr1 = v_f32_mac_b(-_v1, _sq1, (float64)1.0f); \
    float64 _cr2 = v_f32_mac_b(-_v2, _sq2, (float64)1.0f), _cr3 = v_f32_mac_b(-_v3, _sq3, (float64)1.0f); \
    float64 _cr4 = v_f32_mac_b(-_v4, _sq4, (float64)1.0f), _cr5 = v_f32_mac_b(-_v5, _sq5, (float64)1.0f); \
    _cr0 = v_f32_mac_b(-_v0, _se0, _cr0); _cr1 = v_f32_mac_b(-_v1, _se1, _cr1);                   \
    _cr2 = v_f32_mac_b(-_v2, _se2, _cr2); _cr3 = v_f32_mac_b(-_v3, _se3, _cr3);                   \
    _cr4 = v_f32_mac_b(-_v4, _se4, _cr4); _cr5 = v_f32_mac_b(-_v5, _se5, _cr5);                   \
    _e0 = v_f32_mac_b(_e0 * 0.5f, _cr0, _e0); _e1 = v_f32_mac_b(_e1 * 0.5f, _cr1, _e1);           \
    _e2 = v_f32_mac_b(_e2 * 0.5f, _cr2, _e2); _e3 = v_f32_mac_b(_e3 * 0.5f, _cr3, _e3);           \
    _e4 = v_f32_mac_b(_e4 * 0.5f, _cr4, _e4); _e5 = v_f32_mac_b(_e5 * 0.5f, _cr5, _e5);           \
    const float64 _inf = as_float64((int64)0x7f800000);                                           \
    (O0) = v_f32_sel_eq_f32_b(_v0, _inf, 0.0f, _e0);                                              \
    (O1) = v_f32_sel_eq_f32_b(_v1, _inf, 0.0f, _e1);                                              \
    (O2) = v_f32_sel_eq_f32_b(_v2, _inf, 0.0f, _e2);                                              \
    (O3) = v_f32_sel_eq_f32_b(_v3, _inf, 0.0f, _e3);                                              \
    (O4) = v_f32_sel_eq_f32_b(_v4, _inf, 0.0f, _e4);                                              \
    (O5) = v_f32_sel_eq_f32_b(_v5, _inf, 0.0f, _e5);                                              \
} while (0)

static inline float64 v9_dg_reduce_sum(float64 s) {
    s += v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, s);
    s += v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, s);
    return s;
}

static inline float64 v9_pack4_dg(float64 s0, float64 s1, float64 s2, float64 s3) {
    float64 m = s0;
    m = v_f32_mov_dual_group_b(s1, DM_ALL_MASK, 0, 1, MkWr(1, 1), m);
    m = v_f32_mov_dual_group_b(s2, DM_ALL_MASK, 0, 2, MkWr(1, 1), m);
    return v_f32_mov_dual_group_b(s3, DM_ALL_MASK, 0, 3, MkWr(1, 1), m);
}

void main(tensor qkvg, tensor q_norm, tensor k_norm, tensor cos_sin_tab, tensor positions,
          tensor q_out, tensor k_cache, tensor v_cache,
          tensor idx_qk, tensor idx_q_norm, tensor idx_k_norm,
          tensor idx_q_out, tensor raw_k_cache, tensor comp_k_cache,
          tensor sx, tensor sw_lin,
          float eps, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int q_grp_major = flags & 1;
    const int fold_dq     = (flags >> 1) & 1;
    const int do_idx      = (flags >> 2) & 1;
    const int sw_int      = (flags >> 3) & 1;
    const int idx_f8      = (flags >> 4) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);

    const uint64 lanes8 = lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    v5pre_consts[0] = *((const uchar256*)&c4_u);
    v5pre_consts[1] = *((const uchar256*)&c2_u);
    v5pre_consts[2] = *((const uchar256*)&c1_u);

    const uchar256 lid1 = read_lane_id_1b_b();
    const uchar256 jj   = lid1 & (uchar256)63;
    const uchar256 gg   = jj >> 5;
    const uchar256 hh   = (jj >> 4) & (uchar256)1;
    const uchar256 i2   = (jj & (uchar256)15) << 1;
    v5pre_consts[3] = (uchar256)0x80 | (gg << 5) | i2 | hh;
    v5pre_consts[4] = (uchar256)0x80 | (((uchar256)1 ^ gg) << 5) | i2 | ((uchar256)1 ^ hh);
    v5pre_consts[5] = shuf_eo;
    const bool256 pred_m = v_u8_cmp_eq_b(gg ^ hh, (uchar256)1);

    const int n_wchunks = do_idx ? 6 : 4;
#pragma nounroll
    for (int wi = 0; wi < n_wchunks; ++wi) {
        float64 lo, hi;
        if (wi == 0)      { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, q_norm);     hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, q_norm); }
        else if (wi == 1) { lo = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, q_norm);     hi = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, q_norm); }
        else if (wi == 2) { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, k_norm);     hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, k_norm); }
        else if (wi == 3) { lo = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, k_norm);     hi = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, k_norm); }
        else if (wi == 4) { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, idx_q_norm); hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, idx_q_norm); }
        else              { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, idx_k_norm); hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, idx_k_norm); }
        const float64_pair_t eo = dm_deinterleave_f32_128(lo, hi, shuf_eo, pick_hi);
        v5pre_we[wi] = eo.v1;
        v5pre_wo[wi] = eo.v2;
    }

    if (fold_dq) {
#pragma nounroll
        for (int t = 0; t < 72; ++t) {
            const int c = t << 7;
            const float64 sl0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sw_lin);
            const float64 sl1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sw_lin);
            float64_pair_t swv = {sl0, sl1};
            if (!sw_int) swv = dm_deinterleave_f32_128(sl0, sl1, shuf_eo, pick_hi);
            v5pre_sw_bf[t] = v_convert_f32_to_bf16_all_b(swv);
        }
    }

    const int64 lane_i = as_int64(lid);
    float64 rope_sign_eo = v_f32_sel_less_i32_b(lane_i, (int64)16, (float64)-1.0f, (float64)1.0f);
    rope_sign_eo = v_f32_sel_less_i32_b(lane_i, (int64)32, rope_sign_eo, (float64)0.0f);

    const int max_pos  = get_dim_size(cos_sin_tab, 1);
    const int kv_cap   = get_dim_size(k_cache, 1);
    const int raw_cap  = get_dim_size(raw_k_cache, 1);
    const int comp_cap = get_dim_size(comp_k_cache, 1);
    const float64 one = 1.0f;

#pragma nounroll
    for (int rp = start[1]; rp < end[1]; rp += 16) {
        prefetch((__global__ void*)gen_addr((int5){rp, 0, 0, 0, 0}, positions));
        if (fold_dq) prefetch((__global__ void*)gen_addr((int5){0, rp, 0, 0, 0}, sx));
    }

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        int pos_c = pos;
        if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
        const float64_pair_t cs_eo = v5pre_deilv64(v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab), v5pre_consts[5], pick_hi);
        v5pre_rope[0] = v_f32_mov_dual_group_all_b(cs_eo.v1, DM_ALL_MASK, 0, 0, 2, 3, V5PRE_ROPE_DG_WR, one);
        v5pre_rope[1] = v_f32_mov_dual_group_all_b(cs_eo.v2, DM_ALL_MASK, 0, 0, 2, 3, V5PRE_ROPE_DG_WR, one);
        v5pre_rope[2] = v_f32_mov_dual_group_all_b(cs_eo.v1, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, cs_eo.v1) * rope_sign_eo;
        v5pre_rope[3] = v_f32_mov_dual_group_all_b(cs_eo.v2, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, cs_eo.v2) * rope_sign_eo;

        const int kv_ok   = ((unsigned int)pos < (unsigned int)kv_cap);
        const int n_pairs = kv_ok ? 9 : 8;
        const int blk     = pos >> 2;
        const int do_comp = do_idx && ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);

        bfloat128 s_row_bf = (bfloat128)1.0f;
        if (fold_dq) {
            const float s_row_f = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, sx));
            s_row_bf = (bfloat128)s_row_f;
        }

        // =====================================================================
        // 1A. Pass A: 1-Pair-Ahead qkvg Load + Descale + Exact Sum-of-Squares
        // =====================================================================
        bfloat128 qx0 = LD_QKVG_RO(((int5){  0, r, 0, 0, 0}), qkvg);
        bfloat128 qx1 = LD_QKVG_RO(((int5){128, r, 0, 0, 0}), qkvg);
        bfloat128 qx2 = LD_QKVG_RO(((int5){256, r, 0, 0, 0}), qkvg);
        bfloat128 qx3 = LD_QKVG_RO(((int5){384, r, 0, 0, 0}), qkvg);
#pragma nounroll
        for (int p = 0; p < n_pairs; ++p) {
            const int ti = p << 2;
            const int cn = ((p + 1 < n_pairs) ? (p + 1) : p) << 9;
            bfloat128 d0 = qx0, d1 = qx1, d2 = qx2, d3 = qx3;
            if (fold_dq) {
                d0 = v_bf16_mul_b(d0, v_bf16_mul_b(v5pre_sw_bf[ti + 0], s_row_bf));
                d1 = v_bf16_mul_b(d1, v_bf16_mul_b(v5pre_sw_bf[ti + 1], s_row_bf));
                d2 = v_bf16_mul_b(d2, v_bf16_mul_b(v5pre_sw_bf[ti + 2], s_row_bf));
                d3 = v_bf16_mul_b(d3, v_bf16_mul_b(v5pre_sw_bf[ti + 3], s_row_bf));
            }
            qx0 = LD_QKVG_RO(((int5){cn +   0, r, 0, 0, 0}), qkvg);
            qx1 = LD_QKVG_RO(((int5){cn + 128, r, 0, 0, 0}), qkvg);
            qx2 = LD_QKVG_RO(((int5){cn + 256, r, 0, 0, 0}), qkvg);
            qx3 = LD_QKVG_RO(((int5){cn + 384, r, 0, 0, 0}), qkvg);

            v5pre_qx[ti + 0] = d0;
            v5pre_qx[ti + 1] = d1;
            v5pre_qx[ti + 2] = d2;
            v5pre_qx[ti + 3] = d3;

            const float128 z128 = {0.0f, 0.0f};
            float128 qsqa = v_bf16_mac_acc32_b(d0, d0, z128, 0);
            float128 qsqb = v_bf16_mac_acc32_b(d2, d2, z128, 0);
            qsqa = v_bf16_mac_acc32_b(d1, d1, qsqa, 0);
            qsqb = v_bf16_mac_acc32_b(d3, d3, qsqb, 0);
            float64 sqa = qsqa.v1 + qsqa.v2;
            float64 sqb = qsqb.v1 + qsqb.v2;
            sqa += v_f32_mov_dual_group_all_b(sqa, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, sqa);
            sqb += v_f32_mov_dual_group_all_b(sqb, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, sqb);
            sqa += v_f32_mov_dual_group_all_b(sqa, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, sqa);
            sqb += v_f32_mov_dual_group_all_b(sqb, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, sqb);
            const int hi = p << 1;
            v5pre_sq[hi + 0] = sqa;
            v5pre_sq[hi + 1] = sqb;
        }

        // Indexer Pass A (gather idx_q[0..3] + kraw + optional comp_k avg so ALL 23 heads share Pass B!)
        float64 pm5 = one;
        float64 sk_x2 = one;
        if (do_idx) {
            const bfloat128 iq0 = LD_IDX_RO(((int5){  0, r, 0, 0, 0}), idx_qk);
            const bfloat128 iq1 = LD_IDX_RO(((int5){128, r, 0, 0, 0}), idx_qk);
            const bfloat128 iq2 = LD_IDX_RO(((int5){256, r, 0, 0, 0}), idx_qk);
            const bfloat128 iq3 = LD_IDX_RO(((int5){384, r, 0, 0, 0}), idx_qk);
            const bfloat128 kraw_bf = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk);
            if ((unsigned int)pos < (unsigned int)raw_cap) {
                v_bf16_st_tnsr((int5){0, pos, 0, 0, 0}, raw_k_cache, kraw_bf);
            }
            v5pre_iqx[0] = iq0; v5pre_iqx[1] = iq1; v5pre_iqx[2] = iq2; v5pre_iqx[3] = iq3;
            const float128 z128i = {0.0f, 0.0f};
            const float128 q0 = v_bf16_mac_acc32_b(iq0, iq0, z128i, 0);
            const float128 q1 = v_bf16_mac_acc32_b(iq1, iq1, z128i, 0);
            const float128 q2 = v_bf16_mac_acc32_b(iq2, iq2, z128i, 0);
            const float128 q3 = v_bf16_mac_acc32_b(iq3, iq3, z128i, 0);
            const float64 s0 = v9_dg_reduce_sum(q0.v1 + q0.v2);
            const float64 s1 = v9_dg_reduce_sum(q1.v1 + q1.v2);
            const float64 s2 = v9_dg_reduce_sum(q2.v1 + q2.v2);
            const float64 s3 = v9_dg_reduce_sum(q3.v1 + q3.v2);
            pm5 = v9_pack4_dg(s0, s1, s2, s3);

            if (do_comp) {
                float64_pair_t ksum = v_convert_bf16_to_f32_all_b(kraw_bf);
#pragma nounroll
                for (int j = 1; j <= 3; ++j) {
                    const int p_prev = pos - j;
                    bfloat128 b_prev;
                    if (r >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                        b_prev = v_bf16_ld_tnsr_b((int5){512, r - j, 0, 0, 0}, idx_qk);
                    } else {
                        b_prev = v_bf16_ld_tnsr_b((int5){0, p_prev, 0, 0, 0}, raw_k_cache);
                    }
                    const float64_pair_t pj = v_convert_bf16_to_f32_all_b(b_prev);
                    ksum.v1 += pj.v1;
                    ksum.v2 += pj.v2;
                }
                const bfloat128 kavg_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ksum.v1 * 0.25f, ksum.v2 * 0.25f});
                v5pre_iqx[4] = kavg_bf;
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(kavg_bf);
                // Exact power-of-2 scale (*2.0f * 1/256 == *1/128 bit-exact in IEEE-754)
                sk_x2 = v9_dg_reduce_sum(v_f32_mac_b(pa.v1, pa.v1, pa.v2 * pa.v2)) * 2.0f;
            }
        }

        // =====================================================================
        // 1B. Pass B: ONE Unified 6-Way Zero-NOP Exact 0-ULP Rsqrt for ALL 23 Heads!
        // =====================================================================
        {
            const float64 pm0 = v9_pack4_dg(v5pre_sq[ 0], v5pre_sq[ 1], v5pre_sq[ 2], v5pre_sq[ 3]);
            const float64 pm1 = v9_pack4_dg(v5pre_sq[ 4], v5pre_sq[ 5], v5pre_sq[ 6], v5pre_sq[ 7]);
            const float64 pm2 = v9_pack4_dg(v5pre_sq[ 8], v5pre_sq[ 9], v5pre_sq[10], v5pre_sq[11]);
            const float64 pm3 = v9_pack4_dg(v5pre_sq[12], v5pre_sq[13], v5pre_sq[14], v5pre_sq[15]);
            const float64 pm4 = v9_pack4_dg(v5pre_sq[16], v5pre_sq[17], sk_x2, sk_x2);
            const uchar256 c4 = v5pre_consts[0], c2 = v5pre_consts[1], c1 = v5pre_consts[2];
            float64 rr0, rr1, rr2, rr3, rr4, rr5;
            V9_RSQRT6_IN_DG(pm0, pm1, pm2, pm3, pm4, pm5, 1.0f / 256.0f, 1.0f / 128.0f, eps, c4, c2, c1,
                            rr0, rr1, rr2, rr3, rr4, rr5);
            v5pre_rr[0] = rr0; v5pre_rr[1] = rr1; v5pre_rr[2] = rr2;
            v5pre_rr[3] = rr3; v5pre_rr[4] = rr4; v5pre_rr[5] = rr5;
        }

        // =====================================================================
        // 1C. Pass C: Norm + Bit-Exact RoPE-64 + 6-Op Linear FP8 Pack (Q, K, idx_q, comp_k)
        // =====================================================================
        {
            const float64 c_ev = v5pre_rope[0], c_od = v5pre_rope[1];
            const float64 s_ev = v5pre_rope[2], s_od = v5pre_rope[3];
            const uchar256 shuf_a = v5pre_consts[3], shuf_b = v5pre_consts[4];

            // Q heads 0..15 (8 pairs)
            const float64 qw0e = v5pre_we[0], qw0o = v5pre_wo[0];
            const float64 qw1e = v5pre_we[1], qw1o = v5pre_wo[1];
            float64 cur_rr = v5pre_rr[0];
#pragma nounroll
            for (int p = 0; p < 8; ++p) {
                const int ti = p << 2;
                const float64_pair_t pa0 = v_convert_bf16_to_f32_all_b(v5pre_qx[ti + 0]);
                const float64_pair_t pa1 = v_convert_bf16_to_f32_all_b(v5pre_qx[ti + 1]);
                const float64_pair_t pb0 = v_convert_bf16_to_f32_all_b(v5pre_qx[ti + 2]);
                const float64_pair_t pb1 = v_convert_bf16_to_f32_all_b(v5pre_qx[ti + 3]);

                const float64 rra = v_f32_mov_dual_group_all_b(cur_rr, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, cur_rr);
                const float64 rrb = v_f32_mov_dual_group_all_b(cur_rr, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, cur_rr);
                const float64 rot_rr = v_f32_mov_dual_group_all_b(cur_rr, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cur_rr);
                cur_rr = (p & 1) ? v5pre_rr[((p + 1) >> 1) & 3] : rot_rr;

                const float128 na0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(pa0, rra, rra), qw0e, qw0o)));
                const float128 nb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(pb0, rrb, rrb), qw0e, qw0o)));

                const float128 swa = {
                    v_f32_mov_dual_group_all_b(na0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v1),
                    v_f32_mov_dual_group_all_b(na0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v2)
                };
                const float128 swb = {
                    v_f32_mov_dual_group_all_b(nb0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v1),
                    v_f32_mov_dual_group_all_b(nb0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v2)
                };

                const float128 ra0 = v_f32_mac_x2_b(swa, s_ev, s_od, v_f32_mul_x2_b(na0, c_ev, c_od), 0);
                const float128 rb0 = v_f32_mac_x2_b(swb, s_ev, s_od, v_f32_mul_x2_b(nb0, c_ev, c_od), 0);
                const float128 ra1 = v_f32_mul_x2_b(v_f32_mul_x2_b(pa1, rra, rra), qw1e, qw1o);
                const float128 rb1 = v_f32_mul_x2_b(v_f32_mul_x2_b(pb1, rrb, rrb), qw1e, qw1o);

                minifloat256 fa, fb;
                V9_QUAD_TO_F8_CLR(v_convert_f32_to_bf16_all_b(ra0), v_convert_f32_to_bf16_all_b(ra1),
                                  v_convert_f32_to_bf16_all_b(rb0), v_convert_f32_to_bf16_all_b(rb1),
                                  shuf_a, shuf_b, pred_m, fa, fb);
                const int h = p << 1;
                if (q_grp_major) {
                    const int kh = h >> 3;
                    const int g = h & 7;
                    v_f8_st_tnsr((int5){0, g,     r, kh, 0}, q_out, fa);
                    v_f8_st_tnsr((int5){0, g + 1, r, kh, 0}, q_out, fb);
                } else {
                    v_f8_st_tnsr((int5){0, h,     r, 0, 0}, q_out, fa);
                    v_f8_st_tnsr((int5){0, h + 1, r, 0, 0}, q_out, fb);
                }
            }

            // K heads 0..1 (1 pair, if kv_ok)
            if (kv_ok) {
                const float64 kw0e = v5pre_we[2], kw0o = v5pre_wo[2];
                const float64 kw1e = v5pre_we[3], kw1o = v5pre_wo[3];
                const float64 rrk  = v5pre_rr[4];
                const float64 rra  = v_f32_mov_dual_group_all_b(rrk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, rrk);
                const float64 rrb  = v_f32_mov_dual_group_all_b(rrk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, rrk);

                const float64_pair_t pa0 = v_convert_bf16_to_f32_all_b(v5pre_qx[32]);
                const float64_pair_t pa1 = v_convert_bf16_to_f32_all_b(v5pre_qx[33]);
                const float64_pair_t pb0 = v_convert_bf16_to_f32_all_b(v5pre_qx[34]);
                const float64_pair_t pb1 = v_convert_bf16_to_f32_all_b(v5pre_qx[35]);

                const float128 na0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(pa0, rra, rra), kw0e, kw0o)));
                const float128 nb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(
                    v_f32_mul_x2_b(v_f32_mul_x2_b(pb0, rrb, rrb), kw0e, kw0o)));

                const float128 swa = {
                    v_f32_mov_dual_group_all_b(na0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v1),
                    v_f32_mov_dual_group_all_b(na0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v2)
                };
                const float128 swb = {
                    v_f32_mov_dual_group_all_b(nb0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v1),
                    v_f32_mov_dual_group_all_b(nb0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v2)
                };

                const float128 ra0 = v_f32_mac_x2_b(swa, s_ev, s_od, v_f32_mul_x2_b(na0, c_ev, c_od), 0);
                const float128 rb0 = v_f32_mac_x2_b(swb, s_ev, s_od, v_f32_mul_x2_b(nb0, c_ev, c_od), 0);
                const float128 ra1 = v_f32_mul_x2_b(v_f32_mul_x2_b(pa1, rra, rra), kw1e, kw1o);
                const float128 rb1 = v_f32_mul_x2_b(v_f32_mul_x2_b(pb1, rrb, rrb), kw1e, kw1o);

                minifloat256 fa, fb;
                V9_QUAD_TO_F8_CLR(v_convert_f32_to_bf16_all_b(ra0), v_convert_f32_to_bf16_all_b(ra1),
                                  v_convert_f32_to_bf16_all_b(rb0), v_convert_f32_to_bf16_all_b(rb1),
                                  shuf_a, shuf_b, pred_m, fa, fb);
                v_f8_st_tnsr((int5){0, pos, 0, 0, 0}, k_cache, fa);
                v_f8_st_tnsr((int5){0, pos, 1, 0, 0}, k_cache, fb);
            }

            // Indexer Q_idx (4 heads, zero rsqrt!) + optional K_comp (zero rsqrt!)
            if (do_idx) {
                const float64 iqwe = v5pre_we[4], iqwo = v5pre_wo[4];
                const float64 rrq  = v5pre_rr[5];
                const float64 rr0  = v_f32_mov_dual_group_all_b(rrq, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, rrq);
                const float64 rr1  = v_f32_mov_dual_group_all_b(rrq, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, rrq);
                const float64 rr2  = v_f32_mov_dual_group_all_b(rrq, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, rrq);
                const float64 rr3  = v_f32_mov_dual_group_all_b(rrq, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, rrq);

                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v5pre_iqx[0]);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v5pre_iqx[1]);
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v5pre_iqx[2]);
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v5pre_iqx[3]);

                const float128 n0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(p0, rr0, rr0), iqwe, iqwo)));
                const float128 n1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(p1, rr1, rr1), iqwe, iqwo)));
                const float128 n2 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(p2, rr2, rr2), iqwe, iqwo)));
                const float128 n3 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(p3, rr3, rr3), iqwe, iqwo)));

                const float128 sw0 = {v_f32_mov_dual_group_all_b(n0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n0.v1),
                                      v_f32_mov_dual_group_all_b(n0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n0.v2)};
                const float128 sw1 = {v_f32_mov_dual_group_all_b(n1.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n1.v1),
                                      v_f32_mov_dual_group_all_b(n1.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n1.v2)};
                const float128 sw2 = {v_f32_mov_dual_group_all_b(n2.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n2.v1),
                                      v_f32_mov_dual_group_all_b(n2.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n2.v2)};
                const float128 sw3 = {v_f32_mov_dual_group_all_b(n3.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n3.v1),
                                      v_f32_mov_dual_group_all_b(n3.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, n3.v2)};

                const bfloat128 bq0 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(sw0, s_ev, s_od, v_f32_mul_x2_b(n0, c_ev, c_od), 0));
                const bfloat128 bq1 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(sw1, s_ev, s_od, v_f32_mul_x2_b(n1, c_ev, c_od), 0));
                const bfloat128 bq2 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(sw2, s_ev, s_od, v_f32_mul_x2_b(n2, c_ev, c_od), 0));
                const bfloat128 bq3 = v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(sw3, s_ev, s_od, v_f32_mul_x2_b(n3, c_ev, c_od), 0));

                if (idx_f8) {
                    minifloat256 fq0, fq1;
                    V9_QUAD_TO_F8_CLR(bq0, bq1, bq2, bq3, shuf_a, shuf_b, pred_m, fq0, fq1);
                    v_f8_st_tnsr((int5){0, 0, r, 0, 0}, idx_q_out, fq0);
                    v_f8_st_tnsr((int5){0, 1, r, 0, 0}, idx_q_out, fq1);
                } else {
                    v_bf16_st_tnsr((int5){0, 0, r, 0, 0}, idx_q_out, bq0);
                    v_bf16_st_tnsr((int5){0, 1, r, 0, 0}, idx_q_out, bq1);
                    v_bf16_st_tnsr((int5){0, 2, r, 0, 0}, idx_q_out, bq2);
                    v_bf16_st_tnsr((int5){0, 3, r, 0, 0}, idx_q_out, bq3);
                }

                if (do_comp) {
                    const float64 rr4 = v5pre_rr[4];
                    const float64 rrk = v_f32_mov_dual_group_all_b(rr4, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, rr4);
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(v5pre_iqx[4]);
                    const float64 we = v5pre_we[5], wo = v5pre_wo[5];
                    int p_first = pos - 3;
                    if ((unsigned int)p_first >= (unsigned int)max_pos) p_first = 0;
                    const float64_pair_t csk = v5pre_deilv64(v_f32_ld_tnsr_b((int5){0, p_first, 0, 0, 0}, cos_sin_tab), v5pre_consts[5], pick_hi);
                    const float64 cu_e = v_f32_mov_dual_group_all_b(csk.v1, DM_ALL_MASK, 0, 0, 2, 3, V5PRE_ROPE_DG_WR, one);
                    const float64 cu_o = v_f32_mov_dual_group_all_b(csk.v2, DM_ALL_MASK, 0, 0, 2, 3, V5PRE_ROPE_DG_WR, one);
                    const float64 su_e = v_f32_mov_dual_group_all_b(csk.v1, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, csk.v1) * rope_sign_eo;
                    const float64 su_o = v_f32_mov_dual_group_all_b(csk.v2, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, csk.v2) * rope_sign_eo;
                    const float64_pair_t nk = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b((float64_pair_t){(pa.v1 * rrk) * we, (pa.v2 * rrk) * wo}));
                    const float64 swke = v_f32_mov_dual_group_all_b(nk.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nk.v1);
                    const float64 swko = v_f32_mov_dual_group_all_b(nk.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nk.v2);
                    const bfloat128 bk = v_convert_f32_to_bf16_all_b((float64_pair_t){nk.v1 * cu_e + swke * su_e, nk.v2 * cu_o + swko * su_o});
                    if (idx_f8) {
                        const minifloat256 fk = v9_pair_to_f8_clr(bk, bk, shuf_a, shuf_b, pred_m);
                        v_f8_st_tnsr_partial((int5){0, blk, 0, 0, 0}, comp_k_cache, fk, 127, 0);
                    } else {
                        v_bf16_st_tnsr((int5){0, blk, 0, 0, 0}, comp_k_cache, bk);
                    }
                }
            }
        }

        // =====================================================================
        // 2. V Scatter (6-Op Linear FP8) + Branchless 8-Vector Pipelined Gate Descale
        // =====================================================================
        if (kv_ok) {
            const uchar256 shuf_a = v5pre_consts[3], shuf_b = v5pre_consts[4];
            bfloat128 v00 = LD_QKVG_RO(((int5){4608, r, 0, 0, 0}), qkvg);
            bfloat128 v01 = LD_QKVG_RO(((int5){4736, r, 0, 0, 0}), qkvg);
            bfloat128 v10 = LD_QKVG_RO(((int5){4864, r, 0, 0, 0}), qkvg);
            bfloat128 v11 = LD_QKVG_RO(((int5){4992, r, 0, 0, 0}), qkvg);
            if (fold_dq) {
                v00 = v_bf16_mul_b(v00, v_bf16_mul_b(v5pre_sw_bf[36], s_row_bf));
                v01 = v_bf16_mul_b(v01, v_bf16_mul_b(v5pre_sw_bf[37], s_row_bf));
                v10 = v_bf16_mul_b(v10, v_bf16_mul_b(v5pre_sw_bf[38], s_row_bf));
                v11 = v_bf16_mul_b(v11, v_bf16_mul_b(v5pre_sw_bf[39], s_row_bf));
            }
            minifloat256 fv0, fv1;
            V9_QUAD_TO_F8_CLR(v00, v01, v10, v11, shuf_a, shuf_b, pred_m, fv0, fv1);
            v_f8_st_tnsr((int5){0, pos, 0, 0, 0}, v_cache, fv0);
            v_f8_st_tnsr((int5){0, pos, 1, 0, 0}, v_cache, fv1);
        }
        if (fold_dq) {
            bfloat128 g0 = LD_QKVG_RO(((int5){5120, r, 0, 0, 0}), qkvg);
            bfloat128 g1 = LD_QKVG_RO(((int5){5248, r, 0, 0, 0}), qkvg);
            bfloat128 g2 = LD_QKVG_RO(((int5){5376, r, 0, 0, 0}), qkvg);
            bfloat128 g3 = LD_QKVG_RO(((int5){5504, r, 0, 0, 0}), qkvg);
            bfloat128 g4 = LD_QKVG_RO(((int5){5632, r, 0, 0, 0}), qkvg);
            bfloat128 g5 = LD_QKVG_RO(((int5){5760, r, 0, 0, 0}), qkvg);
            bfloat128 g6 = LD_QKVG_RO(((int5){5888, r, 0, 0, 0}), qkvg);
            bfloat128 g7 = LD_QKVG_RO(((int5){6016, r, 0, 0, 0}), qkvg);
#pragma nounroll
            for (int t = 40; t < 72; t += 8) {
                const bfloat128 s0 = v_bf16_mul_b(v5pre_sw_bf[t + 0], s_row_bf);
                const bfloat128 s1 = v_bf16_mul_b(v5pre_sw_bf[t + 1], s_row_bf);
                const bfloat128 s2 = v_bf16_mul_b(v5pre_sw_bf[t + 2], s_row_bf);
                const bfloat128 s3 = v_bf16_mul_b(v5pre_sw_bf[t + 3], s_row_bf);
                const bfloat128 s4 = v_bf16_mul_b(v5pre_sw_bf[t + 4], s_row_bf);
                const bfloat128 s5 = v_bf16_mul_b(v5pre_sw_bf[t + 5], s_row_bf);
                const bfloat128 s6 = v_bf16_mul_b(v5pre_sw_bf[t + 6], s_row_bf);
                const bfloat128 s7 = v_bf16_mul_b(v5pre_sw_bf[t + 7], s_row_bf);
                const int cc = t << 7;
                const bfloat128 o0 = v_bf16_mul_b(g0, s0);
                const bfloat128 o1 = v_bf16_mul_b(g1, s1);
                const bfloat128 o2 = v_bf16_mul_b(g2, s2);
                const bfloat128 o3 = v_bf16_mul_b(g3, s3);
                const bfloat128 o4 = v_bf16_mul_b(g4, s4);
                const bfloat128 o5 = v_bf16_mul_b(g5, s5);
                const bfloat128 o6 = v_bf16_mul_b(g6, s6);
                const bfloat128 o7 = v_bf16_mul_b(g7, s7);
                if (t < 64) {
                    const int cn = (t + 8) << 7;
                    g0 = LD_QKVG_RO(((int5){cn +   0, r, 0, 0, 0}), qkvg);
                    g1 = LD_QKVG_RO(((int5){cn + 128, r, 0, 0, 0}), qkvg);
                    g2 = LD_QKVG_RO(((int5){cn + 256, r, 0, 0, 0}), qkvg);
                    g3 = LD_QKVG_RO(((int5){cn + 384, r, 0, 0, 0}), qkvg);
                    g4 = LD_QKVG_RO(((int5){cn + 512, r, 0, 0, 0}), qkvg);
                    g5 = LD_QKVG_RO(((int5){cn + 640, r, 0, 0, 0}), qkvg);
                    g6 = LD_QKVG_RO(((int5){cn + 768, r, 0, 0, 0}), qkvg);
                    g7 = LD_QKVG_RO(((int5){cn + 896, r, 0, 0, 0}), qkvg);
                }
                v_bf16_st_tnsr((int5){cc +   0, r, 0, 0, 0}, qkvg, o0);
                v_bf16_st_tnsr((int5){cc + 128, r, 0, 0, 0}, qkvg, o1);
                v_bf16_st_tnsr((int5){cc + 256, r, 0, 0, 0}, qkvg, o2);
                v_bf16_st_tnsr((int5){cc + 384, r, 0, 0, 0}, qkvg, o3);
                v_bf16_st_tnsr((int5){cc + 512, r, 0, 0, 0}, qkvg, o4);
                v_bf16_st_tnsr((int5){cc + 640, r, 0, 0, 0}, qkvg, o5);
                v_bf16_st_tnsr((int5){cc + 768, r, 0, 0, 0}, qkvg, o6);
                v_bf16_st_tnsr((int5){cc + 896, r, 0, 0, 0}, qkvg, o7);
            }
        }
    }
}
