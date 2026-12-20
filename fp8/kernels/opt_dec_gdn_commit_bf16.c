// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Kernel: Ultra-Fast Speculative Commit (Mode 0: State-Only BF16 GDN Commit; Mode 1: Pure 24-TPC HBM Copy)!
//
// Mode 0 (`mode == 0`, `work = 32, max_tpcs = 24`):
//   - Bit-exact `rec_state_out` update for `opt_dec_gdn_scan_bf16_q8` during partial speculative rollback (`1 <= a < T`).
//   - Skips ALL query `q` loads, ALL `q @ S` matvec FMAs (2x faster matvec!), ALL `o` accumulation,
//     ALL `qkvz` Z-loads, ALL RMSNorm/Sigmoid, and ALL `gated_out` stores!
//   - Dispatches 32 independent value heads across all 24 TPCs (vs 16 cores in paired scan).
//
// Mode 1 (`mode == 1`, `work = N_rows, max_tpcs = 24`):
//   - Pure 4x-unrolled 256B-burst HBM-to-HBM bit-exact BF16 copy (`rec_state_in [D, N_rows] -> rec_state_out [D, N_rows]`,
//     where D is a multiple of 512 BF16 = 1 KiB).
//   - Replaces slow PDMA `copy_batch_sync` on full-acceptance (`a == T`) commit: 30 MiB BF16 in ~30 us (18x faster!).
//
// Tensors (3, dim 0 fastest):
//   0  rec_state_in   BF16 [128, 128, 32] (mode 0) or BF16 [D, N_rows] (mode 1)
//   1  rec_state_out  BF16 [128, 128, 32] (mode 0) or BF16 [D, N_rows] (mode 1)
//   2  qkvgb          F32  [128, 65, T]   (mode 0; unread in mode 1)
// SRFs (2):
//   S0 int T_total    (1..8 in mode 0; unused in mode 1)
//   S1 int mode       (0 = state-only BF16 GDN commit, 1 = pure 24-TPC HBM copy)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 oc_S[128];     // 32 KiB: [K=128, V=128] BF16
__local__ float64   oc_KS_U[16];   //  4 KiB
__local__ float64   oc_K[16];      //  4 KiB
__local__ bfloat128 oc_U_bf[8];    //  2 KiB
__local__ float64   oc_C[8];       //  2 KiB

#define OC_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define OC_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define OC_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 oc_lane_bcast32(float64 v, int k) {
    const float64 front = (k & 8) ? v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v) : v;
    const float64 s = v_f32_shuffle_b(front, (uchar256)(0x80 | (k & 7)), 0, front);
    return (k & 16) ? v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s)
                    : v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 oc_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

static inline float64 oc_pack_lane16(float64 row, int idx, float64 val, int64 lane16) {
    return v_f32_sel_eq_i32_b(lane16, idx, val, row);
}

#define OC_ROW_SUM1(V, C4, C2, C1) do {                                                          \
    float64 _s = 0.0f;                                                                           \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                 \
    _s = v_f32_shuffle_b((V), (C4), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C2), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C1), 0, _s); (V) += _s;                                           \
} while (0)

#define OC_MV1_ROW(R, SHF) do {                                                                  \
    const bfloat128 _sb = oc_S[(R)];                                                             \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                      \
    a0 = v_bf16_mac_acc32_b(_sb, as_bfloat128(c0), a0);                                          \
} while (0)

#define OC_MV2_ROW(R, SHF) do {                                                                  \
    const bfloat128 _sb = oc_S[(R)];                                                             \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                      \
    c1 = v_f32_shuffle_b(d1, (SHF), 0, c1);                                                      \
    a0 = v_bf16_mac_acc32_b(_sb, as_bfloat128(c0), a0);                                          \
    a1 = v_bf16_mac_acc32_b(_sb, as_bfloat128(c1), a1);                                          \
} while (0)

static inline void oc_matvec_k_pair(tensor qkvgb, int hk, int t0, int has_odd, int pair_idx) {
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    float128 a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f};
    float64 c0 = 0.0f, c1 = 0.0f;
    const int ch_k = 16 + hk;
    if (!has_odd) {
        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            const int off = seg << 6;
            float64 v0 = v_f32_ld_tnsr_b((int5){off, ch_k, t0, 0, 0}, qkvgb);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 4; ++d) {
                float64 d0 = oc_pack_bf16_pairs(OC_BCAST_DG0(v0));
                v0 = OC_ROT_DG1(v0);
                const int rbase = (seg << 6) + (d << 4);
                #pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    const int rb = rbase + (blk << 3);
                    #pragma clang loop unroll(disable)
                    for (int q = 0; q < 2; ++q) {
                        const int r0 = rb + (q << 2);
                        const uchar256 s0 = q ? SHF4 : SHF0, s1 = q ? SHF5 : SHF1;
                        const uchar256 s2 = q ? SHF6 : SHF2, s3 = q ? SHF7 : SHF3;
                        OC_MV1_ROW(r0 + 0, s0); OC_MV1_ROW(r0 + 1, s1);
                        OC_MV1_ROW(r0 + 2, s2); OC_MV1_ROW(r0 + 3, s3);
                    }
                    d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                }
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            const int off = seg << 6;
            float64 v0 = v_f32_ld_tnsr_b((int5){off, ch_k, t0,     0, 0}, qkvgb);
            float64 v1 = v_f32_ld_tnsr_b((int5){off, ch_k, t0 + 1, 0, 0}, qkvgb);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 4; ++d) {
                float64 d0 = oc_pack_bf16_pairs(OC_BCAST_DG0(v0));
                float64 d1 = oc_pack_bf16_pairs(OC_BCAST_DG0(v1));
                v0 = OC_ROT_DG1(v0); v1 = OC_ROT_DG1(v1);
                const int rbase = (seg << 6) + (d << 4);
                #pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    const int rb = rbase + (blk << 3);
                    #pragma clang loop unroll(disable)
                    for (int q = 0; q < 2; ++q) {
                        const int r0 = rb + (q << 2);
                        const uchar256 s0 = q ? SHF4 : SHF0, s1 = q ? SHF5 : SHF1;
                        const uchar256 s2 = q ? SHF6 : SHF2, s3 = q ? SHF7 : SHF3;
                        OC_MV2_ROW(r0 + 0, s0); OC_MV2_ROW(r0 + 1, s1);
                        OC_MV2_ROW(r0 + 2, s2); OC_MV2_ROW(r0 + 3, s3);
                    }
                    d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                    d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                }
            }
        }
    }
    const int base = pair_idx << 2;
    oc_KS_U[base + 0] = a0.v1; oc_KS_U[base + 1] = a0.v2;
    oc_KS_U[base + 2] = a1.v1; oc_KS_U[base + 3] = a1.v2;
}

static inline void oc_commit8(tensor rec_state_out, int hv, tensor qkvgb, int ch_k, int T, float64 g_scale) {
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < T; ++t) {
        oc_U_bf[t] = convert_float128_to_bfloat128((float128){oc_KS_U[2 * t + 0], oc_KS_U[2 * t + 1]}, SW_RHNE);
    }
    const bfloat128 g_bf = convert_float128_to_bfloat128((float128){g_scale, g_scale}, SW_RHNE);
    #pragma clang loop unroll(disable)
    for (int seg = 0; seg < 2; ++seg) {
        const int off = seg << 6;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) oc_K[t] = v_f32_ld_tnsr_b((int5){off, ch_k, t, 0, 0}, qkvgb);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 4; ++d) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const float64 vt = oc_K[t];
                oc_K[8 + t] = oc_pack_bf16_pairs(OC_BCAST_DG0(vt));
                oc_K[t]     = OC_ROT_DG1(vt);
            }
            const int rbase = (seg << 6) + (d << 4);
            #pragma clang loop unroll(disable)
            for (int blk = 0; blk < 2; ++blk) {
                const int rb = rbase + (blk << 3);
                #pragma clang loop unroll(disable)
                for (int hp = 0; hp < 2; ++hp) {
                    const int r0 = rb + (hp << 2);
                    const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                    const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                    float128 acc0 = {0.0f, 0.0f}, acc1 = {0.0f, 0.0f}, acc2 = {0.0f, 0.0f}, acc3 = {0.0f, 0.0f};
                    acc0 = v_bf16_mac_acc32_b(oc_S[r0 + 0], g_bf, acc0);
                    acc1 = v_bf16_mac_acc32_b(oc_S[r0 + 1], g_bf, acc1);
                    acc2 = v_bf16_mac_acc32_b(oc_S[r0 + 2], g_bf, acc2);
                    acc3 = v_bf16_mac_acc32_b(oc_S[r0 + 3], g_bf, acc3);
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < T; ++t) {
                        const float64 dt = oc_K[8 + t];
                        const bfloat128 ut = oc_U_bf[t];
                        c0 = v_f32_shuffle_b(dt, s0, 0, c0); c1 = v_f32_shuffle_b(dt, s1, 0, c1);
                        c2 = v_f32_shuffle_b(dt, s2, 0, c2); c3 = v_f32_shuffle_b(dt, s3, 0, c3);
                        acc0 = v_bf16_mac_acc32_b(ut, as_bfloat128(c0), acc0);
                        acc1 = v_bf16_mac_acc32_b(ut, as_bfloat128(c1), acc1);
                        acc2 = v_bf16_mac_acc32_b(ut, as_bfloat128(c2), acc2);
                        acc3 = v_bf16_mac_acc32_b(ut, as_bfloat128(c3), acc3);
                    }
                    v_bf16_st_tnsr((int5){0, r0 + 0, hv, 0, 0}, rec_state_out, convert_float128_to_bfloat128(acc0, SW_RHNE));
                    v_bf16_st_tnsr((int5){0, r0 + 1, hv, 0, 0}, rec_state_out, convert_float128_to_bfloat128(acc1, SW_RHNE));
                    v_bf16_st_tnsr((int5){0, r0 + 2, hv, 0, 0}, rec_state_out, convert_float128_to_bfloat128(acc2, SW_RHNE));
                    v_bf16_st_tnsr((int5){0, r0 + 3, hv, 0, 0}, rec_state_out, convert_float128_to_bfloat128(acc3, SW_RHNE));
                }
                if (blk == 0) {
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < T; ++t) {
                        const float64 dt = oc_K[8 + t];
                        oc_K[8 + t] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                    }
                }
            }
        }
    }
}

void main(tensor rec_state_in, tensor rec_state_out, tensor qkvgb, int T_total, int mode) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    // Mode 1: Pure 24-TPC 4x-Unrolled Bit-Exact HBM Copy (`rec_state_in [D, N_rows] -> rec_state_out [D, N_rows]`)
    if (mode == 1) {
        const int D = get_dim_size(rec_state_in, 0);
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; ++r) {
            #pragma clang loop unroll(disable)
            for (int c = 0; c < D; c += 512) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, rec_state_in);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, rec_state_in);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, rec_state_in);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, rec_state_in);
                v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, rec_state_out, b0);
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, rec_state_out, b1);
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, rec_state_out, b2);
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, rec_state_out, b3);
            }
        }
        return;
    }

    // Mode 0: State-Only BF16 GDN Rollback Commit (`hv in [0..32)`, ALL 24 TPCs active!)
    const uint64 lid = read_lane_id_4b_b();
    const int64 lane16 = ((int64)lid) & 15;
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);
    const int T = (T_total > 8) ? 8 : T_total;

    #pragma clang loop unroll(disable)
    for (int hv = start[1]; hv < end[1]; ++hv) {
        const int hk = hv >> 1;

        #pragma clang loop unroll(disable)
        for (int r = 0; r < 128; r += 8) {
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r + 0, hv, 0, 0}, rec_state_in);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r + 1, hv, 0, 0}, rec_state_in);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r + 2, hv, 0, 0}, rec_state_in);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r + 3, hv, 0, 0}, rec_state_in);
            const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){0, r + 4, hv, 0, 0}, rec_state_in);
            const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){0, r + 5, hv, 0, 0}, rec_state_in);
            const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){0, r + 6, hv, 0, 0}, rec_state_in);
            const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){0, r + 7, hv, 0, 0}, rec_state_in);
            oc_S[r + 7] = b7; oc_S[r + 6] = b6; oc_S[r + 5] = b5; oc_S[r + 4] = b4;
            oc_S[r + 3] = b3; oc_S[r + 2] = b2; oc_S[r + 1] = b1; oc_S[r + 0] = b0;
        }

        float64 gamma_v = 1.0f, G_v = 1.0f, B_v = 0.0f, g_end = 1.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 kt0 = v_f32_ld_tnsr_b((int5){0,  16 + hk, t, 0, 0}, qkvgb);
            const float64 kt1 = v_f32_ld_tnsr_b((int5){64, 16 + hk, t, 0, 0}, qkvgb);
            oc_K[2 * t + 0] = kt0; oc_K[2 * t + 1] = kt1;
            const float64 gv = oc_lane_bcast32(v_f32_ld_tnsr_b((int5){0,  64, t, 0, 0}, qkvgb), hv);
            const float64 bv = oc_lane_bcast32(v_f32_ld_tnsr_b((int5){64, 64, t, 0, 0}, qkvgb), hv);
            gamma_v = oc_pack_lane16(gamma_v, t, gv, lane16);
            B_v = oc_pack_lane16(B_v, t, bv, lane16);
            g_end = (t == 0) ? gv : (g_end * gv);
            G_v = oc_pack_lane16(G_v, t, g_end, lane16);

            float64 c_row = 0.0f;
            float64 r_dec = 1.0f;
            #pragma clang loop unroll(disable)
            for (int i = t - 1; i >= 0; --i) {
                r_dec = r_dec * OC_BCAST_LANE(gamma_v, i + 1);
                const float64 ki0 = oc_K[2 * i + 0], ki1 = oc_K[2 * i + 1];
                float64 dk = kt0 * ki0 + kt1 * ki1;
                OC_ROW_SUM1(dk, shf_c4, shf_c2, shf_c1);
                c_row = oc_pack_lane16(c_row, i, r_dec * dk, lane16);
            }
            oc_C[t] = c_row;
        }

        const int n_passes = (T + 1) >> 1;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < n_passes; ++p) {
            const int t_p = p << 1;
            oc_matvec_k_pair(qkvgb, hk, t_p, (t_p + 1 < T) ? 1 : 0, p);
        }

        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64_pair_t veo = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){0,  32 + hv, t, 0, 0}, qkvgb),
                v_f32_ld_tnsr_b((int5){64, 32 + hv, t, 0, 0}, qkvgb), shuf_eo, pick_hi);

            const float64 gt = OC_BCAST_LANE(G_v, t);
            float64 kvl = gt * oc_KS_U[2 * t + 0], kvh = gt * oc_KS_U[2 * t + 1];
            const float64 c_row = oc_C[t];
            #pragma clang loop unroll(disable)
            for (int i = 0; i < t; ++i) {
                const float64 c = OC_BCAST_LANE(c_row, i);
                kvl = v_f32_mac_b(c, oc_KS_U[2 * i + 0], kvl);
                kvh = v_f32_mac_b(c, oc_KS_U[2 * i + 1], kvh);
            }
            const float64 bt = OC_BCAST_LANE(B_v, t);
            oc_KS_U[2 * t + 0] = bt * (veo.v1 - kvl);
            oc_KS_U[2 * t + 1] = bt * (veo.v2 - kvh);
        }

        float64 r_end = 1.0f;
        #pragma clang loop unroll(disable)
        for (int i = T - 1; i >= 0; --i) {
            if (i < T - 1) r_end = r_end * OC_BCAST_LANE(gamma_v, i + 1);
            oc_KS_U[2 * i + 0] = oc_KS_U[2 * i + 0] * r_end;
            oc_KS_U[2 * i + 1] = oc_KS_U[2 * i + 1] * r_end;
        }
        oc_commit8(rec_state_out, hv, qkvgb, 16 + hk, T, g_end);
    }
}
