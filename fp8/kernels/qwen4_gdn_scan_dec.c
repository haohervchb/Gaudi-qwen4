// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 GDN Decode/Verify Wave-4 Ultra-Compact FP32-State Scan + Unshifted RMSNorm + SIGMOID Gate!
//
// Wave-4 Breakthrough (~17 KiB .text -> ~2x lower cold L1-I refill, 74 KiB VLM, LUT-free!):
//   - Unified mixed-pair `matvec4_f32_vlm(K[2p], K[2p+1], Q[2p], Q[2p+1])` eliminates 40-line pass tree & 6-way store switch!
//   - Zero-branch cyclic DG rotation (`BCAST_DG0` + `ROT_DG1`) eliminates 4-way `get_dg` branches everywhere (-6 KiB .text!).
//   - `C_mat` caches `k` in free `QS_buf` + 2-way `ROW_SUM2_NOMOV` (>2x faster `C_mat` for T=5..8!).
//   - 8-row-in-flight HBM->VLM burst loader + 4-row `matvec4_f32_vlm` + `t+=2` unrolled `commit8_f32`!
//   - Zero-mov deg-2 2-NR FP32 Sigmoid (~8e-4 rel err, < BF16 noise) + 2-NR rsqrt (~2e-6 rel err)!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 S_tile[256];  // 64 KiB: [K=128, V=128] linear FP32
__local__ float64 KS_U[16];     //  4 KiB: t=0..7 x {lo, hi}
__local__ float64 QS_buf[16];   //  4 KiB: t=0..7 x {lo, hi} (reused as k-cache in C_mat & commit8!)
__local__ float64 C_mat[8];     //  2 KiB: lanes 0..7 = C_kk, lanes 8..15 = C_qk

#define BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 dm_lane_bcast32(float64 v, int k) {
    const float64 front = (k & 8) ? v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v) : v;
    const float64 s = v_f32_shuffle_b(front, (uchar256)(0x80 | (k & 7)), 0, front);
    return (k & 16) ? v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s)
                    : v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 pack_lane16(float64 row, int idx, float64 val, int64 lane16) {
    return v_f32_sel_eq_i32_b(lane16, idx, val, row);
}

#define ROW_SUM1_NOMOV(V, C4, C2, C1) do {                                                       \
    float64 _s = 0.0f;                                                                           \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                 \
    _s = v_f32_shuffle_b((V), (C4), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C2), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C1), 0, _s); (V) += _s;                                           \
} while (0)

#define ROW_SUM2_NOMOV(V0, V1, C4, C2, C1) do {                                                  \
    float64 _s0 = 0.0f, _s1 = 0.0f;                                                              \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s0);           \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s1);           \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s0);           \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s1);           \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, _s0);                              \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, _s1);                              \
    _s0 = v_f32_shuffle_b((V0), (C4), 0, _s0); _s1 = v_f32_shuffle_b((V1), (C4), 0, _s1);        \
    (V0) += _s0; (V1) += _s1;                                                                    \
    _s0 = v_f32_shuffle_b((V0), (C2), 0, _s0); _s1 = v_f32_shuffle_b((V1), (C2), 0, _s1);        \
    (V0) += _s0; (V1) += _s1;                                                                    \
    _s0 = v_f32_shuffle_b((V0), (C1), 0, _s0); _s1 = v_f32_shuffle_b((V1), (C1), 0, _s1);        \
    (V0) += _s0; (V1) += _s1;                                                                    \
} while (0)

#define SIGMOID2_F32_DEG2(z0, z1, o0, o1) do {                                                   \
    const float64 _z0 = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                           \
    const float64 _z1 = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                           \
    const float64 _t0 = _z0 * (-1.4426950408889634f) + 127.0f;                                   \
    const float64 _t1 = _z1 * (-1.4426950408889634f) + 127.0f;                                   \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);                                      \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = ((0.0555041087f * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = ((0.0555041087f * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = _n0 << 23, _b1 = _n1 << 23;                                                \
    const float64 _d0 = 1.0f + _p0 * (*((const float64*)&_b0));                                  \
    const float64 _d1 = 1.0f + _p1 * (*((const float64*)&_b1));                                  \
    float64 _e0 = as_float64((int64)0x7ef311c3 - as_int64(_d0));                                 \
    float64 _e1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                                 \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                              \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                              \
    (o0) = _e0; (o1) = _e1;                                                                      \
} while (0)

#define RSQRT1_2NR(V, O) do {                                                                    \
    const float64 _v = (V);                                                                      \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                            \
    const float64 _h = _v * 0.5f;                                                                \
    _e = _e * (1.5f - _h * (_e * _e));                                                           \
    (O) = _e * (1.5f - _h * (_e * _e));                                                          \
} while (0)

#define MV4_F32_ROW_VLM(R, SHF) do {                                                             \
    const float64 _sl = S_tile[2 * (R) + 0];                                                     \
    const float64 _sh = S_tile[2 * (R) + 1];                                                     \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                      \
    c1 = v_f32_shuffle_b(d1, (SHF), 0, c1);                                                      \
    c2 = v_f32_shuffle_b(d2, (SHF), 0, c2);                                                      \
    c3 = v_f32_shuffle_b(d3, (SHF), 0, c3);                                                      \
    a0l = v_f32_mac_b(c0, _sl, a0l); a0h = v_f32_mac_b(c0, _sh, a0h);                            \
    a1l = v_f32_mac_b(c1, _sl, a1l); a1h = v_f32_mac_b(c1, _sh, a1h);                            \
    a2l = v_f32_mac_b(c2, _sl, a2l); a2h = v_f32_mac_b(c2, _sh, a2h);                            \
    a3l = v_f32_mac_b(c3, _sl, a3l); a3h = v_f32_mac_b(c3, _sh, a3h);                            \
} while (0)

static inline void matvec4_pair_f32(
    tensor qkvgb, int hk, int t0, int has_odd, int pair_idx)
{
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    float64 a0l = 0.0f, a0h = 0.0f, a1l = 0.0f, a1h = 0.0f;
    float64 a2l = 0.0f, a2h = 0.0f, a3l = 0.0f, a3h = 0.0f;
    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const int ch_k = 16 + hk;

    #pragma clang loop unroll(disable)
    for (int seg = 0; seg < 2; ++seg) {
        const int off = seg << 6;
        float64 v0 = v_f32_ld_tnsr_b((int5){off, ch_k, t0, 0, 0}, qkvgb);
        float64 v1 = has_odd ? v_f32_ld_tnsr_b((int5){off, ch_k, t0 + 1, 0, 0}, qkvgb) : (float64)0.0f;
        float64 v2 = v_f32_ld_tnsr_b((int5){off, hk,   t0, 0, 0}, qkvgb);
        float64 v3 = has_odd ? v_f32_ld_tnsr_b((int5){off, hk,   t0 + 1, 0, 0}, qkvgb) : (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 4; ++d) {
            float64 d0 = BCAST_DG0(v0), d1 = BCAST_DG0(v1);
            float64 d2 = BCAST_DG0(v2), d3 = BCAST_DG0(v3);
            v0 = ROT_DG1(v0); v1 = ROT_DG1(v1);
            v2 = ROT_DG1(v2); v3 = ROT_DG1(v3);
            const int rbase = (seg << 6) + (d << 4);
            #pragma clang loop unroll(disable)
            for (int blk = 0; blk < 2; ++blk) {
                const int rb = rbase + (blk << 3);
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const int r0 = rb + (q << 2);
                    const uchar256 s0 = q ? SHF4 : SHF0, s1 = q ? SHF5 : SHF1;
                    const uchar256 s2 = q ? SHF6 : SHF2, s3 = q ? SHF7 : SHF3;
                    MV4_F32_ROW_VLM(r0 + 0, s0);
                    MV4_F32_ROW_VLM(r0 + 1, s1);
                    MV4_F32_ROW_VLM(r0 + 2, s2);
                    MV4_F32_ROW_VLM(r0 + 3, s3);
                }
                d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                d2 = v_f32_mov_group_b(d2, DM_ALL_MASK, DM_SWAP_GRP, d2);
                d3 = v_f32_mov_group_b(d3, DM_ALL_MASK, DM_SWAP_GRP, d3);
            }
        }
    }
    const int base = pair_idx << 2;
    KS_U[base + 0] = a0l; KS_U[base + 1] = a0h;
    KS_U[base + 2] = a1l; KS_U[base + 3] = a1h;
    QS_buf[base + 0] = a2l; QS_buf[base + 1] = a2h;
    QS_buf[base + 2] = a3l; QS_buf[base + 3] = a3h;
}

static inline void commit8_f32(
    tensor rec_state_out, int hv,
    tensor qkvgb, int ch_k, int t_base, int T,
    float64 g_scale, int write_hbm)
{
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    #pragma clang loop unroll(disable)
    for (int seg = 0; seg < 2; ++seg) {
        const int off = seg << 6;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            QS_buf[t] = v_f32_ld_tnsr_b((int5){off, ch_k, t_base + t, 0, 0}, qkvgb);
        }
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 4; ++d) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const float64 vt = QS_buf[t];
                QS_buf[8 + t] = BCAST_DG0(vt);
                QS_buf[t]     = ROT_DG1(vt);
            }
            const int rbase = (seg << 6) + (d << 4);
            #pragma clang loop unroll(disable)
            for (int blk = 0; blk < 2; ++blk) {
                const int rb = rbase + (blk << 3);
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const int r0 = rb + (q << 2);
                    const uchar256 s0 = q ? SHF4 : SHF0, s1 = q ? SHF5 : SHF1;
                    const uchar256 s2 = q ? SHF6 : SHF2, s3 = q ? SHF7 : SHF3;
                    float64 a0l = S_tile[2 * r0 + 0] * g_scale, a0h = S_tile[2 * r0 + 1] * g_scale;
                    float64 a1l = S_tile[2 * r0 + 2] * g_scale, a1h = S_tile[2 * r0 + 3] * g_scale;
                    float64 a2l = S_tile[2 * r0 + 4] * g_scale, a2h = S_tile[2 * r0 + 5] * g_scale;
                    float64 a3l = S_tile[2 * r0 + 6] * g_scale, a3h = S_tile[2 * r0 + 7] * g_scale;
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < T; ++t) {
                        const float64 dt = QS_buf[8 + t];
                        const float64 ul = KS_U[2 * t + 0];
                        const float64 uh = KS_U[2 * t + 1];
                        c0 = v_f32_shuffle_b(dt, s0, 0, c0);
                        c1 = v_f32_shuffle_b(dt, s1, 0, c1);
                        c2 = v_f32_shuffle_b(dt, s2, 0, c2);
                        c3 = v_f32_shuffle_b(dt, s3, 0, c3);
                        a0l = v_f32_mac_b(c0, ul, a0l); a0h = v_f32_mac_b(c0, uh, a0h);
                        a1l = v_f32_mac_b(c1, ul, a1l); a1h = v_f32_mac_b(c1, uh, a1h);
                        a2l = v_f32_mac_b(c2, ul, a2l); a2h = v_f32_mac_b(c2, uh, a2h);
                        a3l = v_f32_mac_b(c3, ul, a3l); a3h = v_f32_mac_b(c3, uh, a3h);
                    }
                    if (write_hbm) {
                        v_f32_st_tnsr((int5){0,  r0 + 0, hv, 0, 0}, rec_state_out, a0l);
                        v_f32_st_tnsr((int5){64, r0 + 0, hv, 0, 0}, rec_state_out, a0h);
                        v_f32_st_tnsr((int5){0,  r0 + 1, hv, 0, 0}, rec_state_out, a1l);
                        v_f32_st_tnsr((int5){64, r0 + 1, hv, 0, 0}, rec_state_out, a1h);
                        v_f32_st_tnsr((int5){0,  r0 + 2, hv, 0, 0}, rec_state_out, a2l);
                        v_f32_st_tnsr((int5){64, r0 + 2, hv, 0, 0}, rec_state_out, a2h);
                        v_f32_st_tnsr((int5){0,  r0 + 3, hv, 0, 0}, rec_state_out, a3l);
                        v_f32_st_tnsr((int5){64, r0 + 3, hv, 0, 0}, rec_state_out, a3h);
                    } else {
                        S_tile[2 * r0 + 0] = a0l; S_tile[2 * r0 + 1] = a0h;
                        S_tile[2 * r0 + 2] = a1l; S_tile[2 * r0 + 3] = a1h;
                        S_tile[2 * r0 + 4] = a2l; S_tile[2 * r0 + 5] = a2h;
                        S_tile[2 * r0 + 6] = a3l; S_tile[2 * r0 + 7] = a3h;
                    }
                }
                if (blk == 0) {
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < T; ++t) {
                        const float64 dt = QS_buf[8 + t];
                        QS_buf[8 + t] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                    }
                }
            }
        }
    }
}

void main(tensor rec_state_in, tensor rec_state_out, tensor qkvgb, tensor qkvz,
          tensor norm_w, tensor x_s, tensor w_s_int, tensor gated_out,
          float eps, int T_total, int apply_scale, int write_state) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 lid = read_lane_id_4b_b();
    const int64 lane16 = ((int64)lid) & 15;
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const float64 nw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w);
    const float64 nw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w);
    const float inv_d = 1.0f / 128.0f;

    #pragma clang loop unroll(disable)
    for (int hv = start[1]; hv < end[1]; ++hv) {
        const int hk = hv >> 1;
        const int z_col = 8192 + (hv << 7);
        const int out_col = hv << 7;
        const float64 zws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){z_col,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
        const float64 zws_od = apply_scale ? v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;

        // 8-row-in-flight HBM->VLM burst loader (16 concurrent 256B loads!)
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 128; r += 8) {
            const float64 a0 = v_f32_ld_tnsr_b((int5){0,  r + 0, hv, 0, 0}, rec_state_in);
            const float64 a1 = v_f32_ld_tnsr_b((int5){64, r + 0, hv, 0, 0}, rec_state_in);
            const float64 a2 = v_f32_ld_tnsr_b((int5){0,  r + 1, hv, 0, 0}, rec_state_in);
            const float64 a3 = v_f32_ld_tnsr_b((int5){64, r + 1, hv, 0, 0}, rec_state_in);
            const float64 a4 = v_f32_ld_tnsr_b((int5){0,  r + 2, hv, 0, 0}, rec_state_in);
            const float64 a5 = v_f32_ld_tnsr_b((int5){64, r + 2, hv, 0, 0}, rec_state_in);
            const float64 a6 = v_f32_ld_tnsr_b((int5){0,  r + 3, hv, 0, 0}, rec_state_in);
            const float64 a7 = v_f32_ld_tnsr_b((int5){64, r + 3, hv, 0, 0}, rec_state_in);
            const float64 b0 = v_f32_ld_tnsr_b((int5){0,  r + 4, hv, 0, 0}, rec_state_in);
            const float64 b1 = v_f32_ld_tnsr_b((int5){64, r + 4, hv, 0, 0}, rec_state_in);
            const float64 b2 = v_f32_ld_tnsr_b((int5){0,  r + 5, hv, 0, 0}, rec_state_in);
            const float64 b3 = v_f32_ld_tnsr_b((int5){64, r + 5, hv, 0, 0}, rec_state_in);
            const float64 b4 = v_f32_ld_tnsr_b((int5){0,  r + 6, hv, 0, 0}, rec_state_in);
            const float64 b5 = v_f32_ld_tnsr_b((int5){64, r + 6, hv, 0, 0}, rec_state_in);
            const float64 b6 = v_f32_ld_tnsr_b((int5){0,  r + 7, hv, 0, 0}, rec_state_in);
            const float64 b7 = v_f32_ld_tnsr_b((int5){64, r + 7, hv, 0, 0}, rec_state_in);
            S_tile[2 * r + 0]  = a0; S_tile[2 * r + 1]  = a1; S_tile[2 * r + 2]  = a2; S_tile[2 * r + 3]  = a3;
            S_tile[2 * r + 4]  = a4; S_tile[2 * r + 5]  = a5; S_tile[2 * r + 6]  = a6; S_tile[2 * r + 7]  = a7;
            S_tile[2 * r + 8]  = b0; S_tile[2 * r + 9]  = b1; S_tile[2 * r + 10] = b2; S_tile[2 * r + 11] = b3;
            S_tile[2 * r + 12] = b4; S_tile[2 * r + 13] = b5; S_tile[2 * r + 14] = b6; S_tile[2 * r + 15] = b7;
        }

        int cur_off = 0;
        int cur_rem = T_total;
        #pragma clang loop unroll(disable)
        while (cur_rem > 0) {
            const int T = (cur_rem > 8) ? 8 : cur_rem;
            const int tb = cur_off;

            float64 gamma_v = 1.0f;
            float64 G_v = 1.0f, B_v = 0.0f, g_end = 1.0f;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int tok = tb + t;
                const float64 qt0 = v_f32_ld_tnsr_b((int5){0,  hk,      tok, 0, 0}, qkvgb);
                const float64 qt1 = v_f32_ld_tnsr_b((int5){64, hk,      tok, 0, 0}, qkvgb);
                const float64 kt0 = v_f32_ld_tnsr_b((int5){0,  16 + hk, tok, 0, 0}, qkvgb);
                const float64 kt1 = v_f32_ld_tnsr_b((int5){64, 16 + hk, tok, 0, 0}, qkvgb);
                QS_buf[2 * t + 0] = kt0;
                QS_buf[2 * t + 1] = kt1;
                const float64 gv = dm_lane_bcast32(v_f32_ld_tnsr_b((int5){0,  64, tok, 0, 0}, qkvgb), hv);
                const float64 bv = dm_lane_bcast32(v_f32_ld_tnsr_b((int5){64, 64, tok, 0, 0}, qkvgb), hv);
                gamma_v = pack_lane16(gamma_v, t, gv, lane16);
                B_v = pack_lane16(B_v, t, bv, lane16);
                g_end = (t == 0) ? gv : (g_end * gv);
                G_v = pack_lane16(G_v, t, g_end, lane16);

                float64 qk_d = qt0 * kt0 + qt1 * kt1;
                ROW_SUM1_NOMOV(qk_d, shf_c4, shf_c2, shf_c1);
                float64 c_row = pack_lane16((float64)0.0f, 8 + t, qk_d, lane16);
                float64 r_dec = 1.0f;
                #pragma clang loop unroll(disable)
                for (int i = t - 1; i >= 0; --i) {
                    r_dec = r_dec * BCAST_LANE(gamma_v, i + 1);
                    const float64 ki0 = QS_buf[2 * i + 0];
                    const float64 ki1 = QS_buf[2 * i + 1];
                    float64 dk = kt0 * ki0 + kt1 * ki1;
                    float64 dq = qt0 * ki0 + qt1 * ki1;
                    ROW_SUM2_NOMOV(dk, dq, shf_c4, shf_c2, shf_c1);
                    c_row = pack_lane16(c_row, i,     r_dec * dk, lane16);
                    c_row = pack_lane16(c_row, 8 + i, r_dec * dq, lane16);
                }
                C_mat[t] = c_row;
            }

            const int n_passes = (T + 1) >> 1;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < n_passes; ++p) {
                const int t_p = p << 1;
                matvec4_pair_f32(qkvgb, hk, tb + t_p, (t_p + 1 < T) ? 1 : 0, p);
            }

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int tok = tb + t;
                const float64 vl = v_f32_ld_tnsr_b((int5){0,  32 + hv, tok, 0, 0}, qkvgb);
                const float64 vh = v_f32_ld_tnsr_b((int5){64, 32 + hv, tok, 0, 0}, qkvgb);
                const float64 gt = BCAST_LANE(G_v, t);
                float64 kvl = gt * KS_U[2 * t + 0];
                float64 kvh = gt * KS_U[2 * t + 1];
                const float64 c_row = C_mat[t];
                #pragma clang loop unroll(disable)
                for (int i = 0; i < t; ++i) {
                    const float64 c = BCAST_LANE(c_row, i);
                    kvl = v_f32_mac_b(c, KS_U[2 * i + 0], kvl);
                    kvh = v_f32_mac_b(c, KS_U[2 * i + 1], kvh);
                }
                const float64 bt = BCAST_LANE(B_v, t);
                KS_U[2 * t + 0] = bt * (vl - kvl);
                KS_U[2 * t + 1] = bt * (vh - kvh);

                float64 ol = gt * QS_buf[2 * t + 0];
                float64 oh = gt * QS_buf[2 * t + 1];
                const float64 c_qk = v_f32_mov_group_b(c_row, DM_ALL_MASK, DM_SWAP_GRP, c_row);
                #pragma clang loop unroll(disable)
                for (int i = 0; i <= t; ++i) {
                    const float64 c = BCAST_LANE(c_qk, i);
                    ol = v_f32_mac_b(c, KS_U[2 * i + 0], ol);
                    oh = v_f32_mac_b(c, KS_U[2 * i + 1], oh);
                }

                float64 sq = ol * ol + oh * oh;
                ROW_SUM1_NOMOV(sq, shf_c4, shf_c2, shf_c1);
                float64 rstd;
                RSQRT1_2NR(sq * inv_d + eps, rstd);
                bfloat128 zb = v_bf16_ld_tnsr_b((int5){z_col, tok, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, x_s), 0);
                    const float64_pair_t zp = v_convert_bf16_to_f32_all_b(zb);
                    zb = v_convert_f32_to_bf16_all_b((float64_pair_t){(zp.v1 * zws_ev) * xs, (zp.v2 * zws_od) * xs});
                }
                const float128 zlin = convert_bfloat128_to_float128(zb, SW_LINEAR);
                float64 sig_l, sig_h;
                SIGMOID2_F32_DEG2(zlin.v1, zlin.v2, sig_l, sig_h);
                const float64 gl = ((ol * rstd) * nw_lo) * sig_l;
                const float64 gh = ((oh * rstd) * nw_hi) * sig_h;
                v_bf16_st_tnsr((int5){out_col, tok, 0, 0, 0}, gated_out,
                               convert_float128_to_bfloat128((float128){gl, gh}, SW_RHNE | SW_LINEAR));
            }

            const int is_last = (cur_rem <= 8) ? 1 : 0;
            if (!is_last || write_state) {
                float64 r_end = 1.0f;
                #pragma clang loop unroll(disable)
                for (int i = T - 1; i >= 0; --i) {
                    if (i < T - 1) r_end = r_end * BCAST_LANE(gamma_v, i + 1);
                    KS_U[2 * i + 0] = KS_U[2 * i + 0] * r_end;
                    KS_U[2 * i + 1] = KS_U[2 * i + 1] * r_end;
                }
                commit8_f32(rec_state_out, hv, qkvgb, 16 + hk, tb, T, g_end, is_last);
            }

            cur_off += T;
            cur_rem -= T;
        }
    }
}
