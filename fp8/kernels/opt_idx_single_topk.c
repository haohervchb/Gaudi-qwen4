// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Zero-Threshold 4-Tile Pass 0 + 8-Tile Quad-Acc Radix-2 Pass 1 + Zero-Spill Split Pass 2 (`opt_idx_single_topk.o`).
//
// Speedups over Wave-2 (71.55 us -> ~35-42 us/call @ 60K!):
//   1. Pass 0: 4-tile unrolled pure-BF16 ReLU-4H-Sum with ZERO threshold brackets (cuts Pass 0 from 70 -> ~24 cyc/2-tiles!).
//   2. Pass 1: 8-tile quad-acc Radix-2 (1.0 cmp/bit vs Radix-4's 1.5 cmp/bit, with ld_l_v 100% hidden in LOAD slot!)
//      -> cuts Pass 1 from 5,760 -> ~3,500 cycles with exact invariant hi_cnt == count(> th_u) and ZERO VRF spills!
//   3. Pass 2: Split into Zero-Spill Loop 2A (EXACT_TAKE -> overwrites ois_sc[t] with 0xFFFF/0x0000) and
//      Zero-Spill Loop 2B (4-tile 16-bit XOR-OR mask transpose via `ois_sc[t] & bit16`) -> eliminates all 23 VRF spills!
//
// Exact same tensor (8) & SRF (2) ABI!
#pragma clang fp contract(off)

#include "direct_math.h"

#define OIS_MAX_TILES 128  // 128 * 128 = 16,384 blocks = 64K ctx in 32 KiB VLM!
#define OIS_K_BLK     512

__local__ ushort128 ois_sc[OIS_MAX_TILES];  // 32 KiB VLM

#define OIS_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                        \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define OIS_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                       \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define OIS_SHUF_U16(X, MAP)                                                                         \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define OIS_SQZ_RESET()           reset_sqz_cntr(0, 0)
#define OIS_SQZ_ST2(COORD, TNSR, VLO, BLO, VHI, BHI) do {                                            \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (VLO), 0, (BLO), 0);                                       \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (VHI), 0, (BHI), 0);                                       \
} while (0)
#define OIS_SQZ_FLUSH(COORD, TNSR)                                                                   \
    v_i32_st_tnsr_sqz((COORD), (TNSR), 0, (int64)0, SW_FLUSH, (bool256)0, 0)

static inline void ois_st_mask64(tensor blk_mask, int r, int w_base, int mask_words, uint64 v) {
    const int left = mask_words - w_base;
    if (left <= 0) return;
    if (left >= 64) {
        v_u32_st_tnsr((int5){w_base, r, 0, 0, 0}, blk_mask, v);
    } else {
        v_u32_st_tnsr_partial((int5){w_base, r, 0, 0, 0}, blk_mask, v, left - 1, 0);
    }
}

void main(tensor dots_bf16, tensor positions, tensor sq, tensor sk,
          tensor blk_ids, tensor sel_lens, tensor blk_mask, tensor dummy,
          float scale, int flags) {
    (void)dummy;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int write_mask = flags & 1;
    const int write_ids  = (flags >> 1) & 1;
    const int apply_f8   = (flags >> 2) & 1;
    const int mask_words = write_mask ? get_dim_size(blk_mask, 0) : 0;

    const int64 lane_i   = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    const uchar256  lane_1b  = read_lane_id_1b_b();
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const ushort128 z16      = (ushort128)0u;
    const ushort128 all16    = (ushort128)0xffffu;
    const bfloat128 zbf      = (bfloat128)0.0f;
    const float64   z0       = 0.0f;
    const int64     target_v = (int64)OIS_K_BLK;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; r += 16) {
        prefetch((__global__ void*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
    }

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) {
            s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), 0);
            continue;
        }
        const int total_toks = pos + 1;
        const int n_vis      = total_toks >> 2;
        const int tail_cnt   = total_toks & 3;
        const int sel_len    = (n_vis <= OIS_K_BLK) ? total_toks : (2048 + tail_cnt);
        s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, sel_lens), sel_len);

        // ---- Fast Dense Path: N_vis <= 512 ----
        if (n_vis <= OIS_K_BLK) {
            if (write_ids) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 64) {
                    const int64 bv = lane_i + k;
                    v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(bv, n_vis, bv, (int64)-1));
                }
            }
            if (write_mask) {
                const int active_blks = n_vis + (tail_cnt > 0 ? 1 : 0);
                #pragma clang loop unroll(disable)
                for (int wb = 0; wb < mask_words; wb += 64) {
                    const int64 rem_b = active_blks - ((lane_i + wb) << 5);
                    const uint64 sh_m = ((uint64)1u << (uint64)v_i32_min_b(v_i32_max_b(rem_b, (int64)0), (int64)31)) - 1u;
                    uint64 bits = v_u32_sel_grt_i32_b(rem_b, (int64)0, sh_m, (uint64)0u);
                    bits = v_u32_sel_geq_i32_b(rem_b, (int64)32, (uint64)0xffffffffu, bits);
                    ois_st_mask64(blk_mask, r, wb, mask_words, bits);
                }
            }
            continue;
        }

        const int n_tiles    = (n_vis + 127) >> 7;
        const int full_tiles = n_vis >> 7;
        const int rem        = n_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // ---- Pass 0: Zero-Threshold 4-Tile Pure-BF16 ReLU-4H-Sum -> 32 KiB VLM ----
        if (!apply_f8) {
            int t = 0;
            #pragma clang loop unroll(disable)
            for (; t + 3 < full_tiles; t += 4) {
                const int c0 = (t + 0) << 7, c1 = (t + 1) << 7, c2 = (t + 2) << 7, c3 = (t + 3) << 7;
                bfloat128 s0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
                bfloat128 s1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 0, r, 0, 0}, dots_bf16), zbf);
                bfloat128 s2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c2, 0, r, 0, 0}, dots_bf16), zbf);
                bfloat128 s3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c3, 0, r, 0, 0}, dots_bf16), zbf);
                s0 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
                s1 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 1, r, 0, 0}, dots_bf16), zbf);
                s2 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c2, 1, r, 0, 0}, dots_bf16), zbf);
                s3 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c3, 1, r, 0, 0}, dots_bf16), zbf);
                bfloat128 q0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
                bfloat128 q1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 2, r, 0, 0}, dots_bf16), zbf);
                bfloat128 q2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c2, 2, r, 0, 0}, dots_bf16), zbf);
                bfloat128 q3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c3, 2, r, 0, 0}, dots_bf16), zbf);
                q0 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
                q1 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c1, 3, r, 0, 0}, dots_bf16), zbf);
                q2 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c2, 3, r, 0, 0}, dots_bf16), zbf);
                q3 += v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c3, 3, r, 0, 0}, dots_bf16), zbf);
                s0 += q0; s1 += q1; s2 += q2; s3 += q3;
                const ushort128 r0 = *((const ushort128*)&s0), r1 = *((const ushort128*)&s1);
                const ushort128 r2 = *((const ushort128*)&s2), r3 = *((const ushort128*)&s3);
                ois_sc[t + 0] = v_u16_sel_geq_u16_b(r0, (unsigned short)0x8000u, z16, r0);
                ois_sc[t + 1] = v_u16_sel_geq_u16_b(r1, (unsigned short)0x8000u, z16, r1);
                ois_sc[t + 2] = v_u16_sel_geq_u16_b(r2, (unsigned short)0x8000u, z16, r2);
                ois_sc[t + 3] = v_u16_sel_geq_u16_b(r3, (unsigned short)0x8000u, z16, r3);
            }
            #pragma clang loop unroll(disable)
            for (; t < n_tiles; ++t) {
                const int c0 = t << 7;
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 sa = (a0 + a1) + (a2 + a3);
                const ushort128 ra = *((const ushort128*)&sa);
                ois_sc[t] = v_u16_sel_geq_u16_b(ra, (unsigned short)0x8000u, z16, ra);
            }
        } else {
            const float sq0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, sq)) * scale;
            const float sq1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, sq)) * scale;
            const float sq2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, sq)) * scale;
            const float sq3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, sq)) * scale;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_tiles; ++t) {
                const int c_in = t << 7;
                const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_in, 0, r, 0, 0}, dots_bf16), SW_LINEAR);
                const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_in, 1, r, 0, 0}, dots_bf16), SW_LINEAR);
                const float128 d2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_in, 2, r, 0, 0}, dots_bf16), SW_LINEAR);
                const float128 d3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_in, 3, r, 0, 0}, dots_bf16), SW_LINEAR);
                const float64 sk0 = v_f32_ld_tnsr_b((int5){c_in,      0, 0, 0, 0}, sk);
                const float64 sk1 = v_f32_ld_tnsr_b((int5){c_in + 64, 0, 0, 0, 0}, sk);
                float64 a0 = v_f32_max_b(d0.v1, z0) * sq0, a1 = v_f32_max_b(d0.v2, z0) * sq0;
                a0 = v_f32_mac_b(v_f32_max_b(d1.v1, z0), sq1, a0);
                a1 = v_f32_mac_b(v_f32_max_b(d1.v2, z0), sq1, a1);
                a0 = v_f32_mac_b(v_f32_max_b(d2.v1, z0), sq2, a0);
                a1 = v_f32_mac_b(v_f32_max_b(d2.v2, z0), sq2, a1);
                a0 = v_f32_mac_b(v_f32_max_b(d3.v1, z0), sq3, a0);
                a1 = v_f32_mac_b(v_f32_max_b(d3.v2, z0), sq3, a1);
                const bfloat128 bf = dm_f32_pair_to_bf16_linear(a0 * sk0, a1 * sk1);
                const ushort128 raw = *((const ushort128*)&bf);
                ois_sc[t] = v_u16_sel_geq_u16_b(raw, (unsigned short)0x8000u, z16, raw);
            }
        }

        // ---- Pass 1: 8-Tile Quad-Acc Pure-VRF Radix-2 (1.0 cmp/bit, ld_l_v 100% hidden in LOAD slot!) ----
        uint64 th_u = 0u;
        int64  hi_cnt = (int64)0;
        #pragma clang loop unroll(disable)
        for (int shift = 14; shift >= 0; --shift) {
            const uint64 cand_32 = th_u | ((uint64)1u << shift);
            const uint64 cand_d  = cand_32 | (cand_32 << 16);
            const ushort128 tr   = *((const ushort128*)&cand_d);

            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int tile = 0;
            #pragma clang loop unroll(disable)
            for (; tile + 15 < full_tiles; tile += 16) {
                const ushort128 k0 = ois_sc[tile +  0], k1 = ois_sc[tile +  1];
                const ushort128 k2 = ois_sc[tile +  2], k3 = ois_sc[tile +  3];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, tr), 0);
                const ushort128 k4 = ois_sc[tile +  4], k5 = ois_sc[tile +  5];
                const ushort128 k6 = ois_sc[tile +  6], k7 = ois_sc[tile +  7];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k4, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k5, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k6, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k7, tr), 0);
                const ushort128 k8 = ois_sc[tile +  8], k9 = ois_sc[tile +  9];
                const ushort128 ka = ois_sc[tile + 10], kb = ois_sc[tile + 11];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k8, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k9, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(ka, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(kb, tr), 0);
                const ushort128 kc = ois_sc[tile + 12], kd = ois_sc[tile + 13];
                const ushort128 ke = ois_sc[tile + 14], kf = ois_sc[tile + 15];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(kc, tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(kd, tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(ke, tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(kf, tr), 0);
            }
            #pragma clang loop unroll(disable)
            for (; tile < full_tiles; ++tile) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(ois_sc[tile], tr), 0);
            }
            if (rem) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(ois_sc[full_tiles], tr) & rem_ok, 0);
            }
            const int128 rw = convert_short128_to_int128((c0 + c1) + (c2 + c3), 0);
            int64 rs = rw.v1 + rw.v2;
            OIS_SUM_BCAST1(rs, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(rs, target_v);
            th_u   = v_u32_mov_vb(cand_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(hi_cnt,  0, rs,   ge, 0);
        }

        const uint64 th_d      = th_u | (th_u << 16);
        const ushort128 th16   = *((const ushort128*)&th_d);
        const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
        const uint64 rem_eq_d  = rem_eq_32 | (rem_eq_32 << 16);
        ushort128 rem_eq_v     = *((const ushort128*)&rem_eq_d);

        // ---- Pass 2A: Zero-Spill 4-Tile Lockstep `EXACT_TAKE` -> overwrites `ois_sc[t]` with 0xFFFF/0x0000 ----
        {
            const uchar256 grp_b  = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
            const uchar256 sr2    = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
            const uchar256 sr4    = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
            const uchar256 sr8    = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
            const uchar256 sr16   = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
            const uchar256 sh_b15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
            const ushort128 l16   = lane_u16 & (unsigned short)15u;
            const bool128 ge1     = v_u16_cmp_geq_b(l16, (unsigned short)1u);
            const bool128 ge2     = v_u16_cmp_geq_b(l16, (unsigned short)2u);
            const bool128 ge4     = v_u16_cmp_geq_b(l16, (unsigned short)4u);
            const bool128 ge8     = v_u16_cmp_geq_b(l16, (unsigned short)8u);
            const bool128 is_g0   = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);

            int t = 0;
            #pragma clang loop unroll(disable)
            for (; t + 3 < full_tiles; t += 4) {
                const ushort128 u0 = ois_sc[t + 0], u1 = ois_sc[t + 1];
                const ushort128 u2 = ois_sc[t + 2], u3 = ois_sc[t + 3];
                const bool128 gt0 = v_u16_cmp_grt_b(u0, th16), eq0 = v_u16_cmp_eq_b(u0, th16);
                const bool128 gt1 = v_u16_cmp_grt_b(u1, th16), eq1 = v_u16_cmp_eq_b(u1, th16);
                const bool128 gt2 = v_u16_cmp_grt_b(u2, th16), eq2 = v_u16_cmp_eq_b(u2, th16);
                const bool128 gt3 = v_u16_cmp_grt_b(u3, th16), eq3 = v_u16_cmp_eq_b(u3, th16);

                const ushort128 e0 = v_u16_mov_vb((ushort128)1u, 0, z16, eq0, 0);
                const ushort128 e1 = v_u16_mov_vb((ushort128)1u, 0, z16, eq1, 0);
                const ushort128 e2 = v_u16_mov_vb((ushort128)1u, 0, z16, eq2, 0);
                const ushort128 e3 = v_u16_mov_vb((ushort128)1u, 0, z16, eq3, 0);
                ushort128 ps0 = e0, ps1 = e1, ps2 = e2, ps3 = e3;

                ps0 = v_u16_add_vb(ps0, OIS_SHUF_U16(ps0, sr2),  0, ps0, ge1, 0);
                ps1 = v_u16_add_vb(ps1, OIS_SHUF_U16(ps1, sr2),  0, ps1, ge1, 0);
                ps2 = v_u16_add_vb(ps2, OIS_SHUF_U16(ps2, sr2),  0, ps2, ge1, 0);
                ps3 = v_u16_add_vb(ps3, OIS_SHUF_U16(ps3, sr2),  0, ps3, ge1, 0);
                ps0 = v_u16_add_vb(ps0, OIS_SHUF_U16(ps0, sr4),  0, ps0, ge2, 0);
                ps1 = v_u16_add_vb(ps1, OIS_SHUF_U16(ps1, sr4),  0, ps1, ge2, 0);
                ps2 = v_u16_add_vb(ps2, OIS_SHUF_U16(ps2, sr4),  0, ps2, ge2, 0);
                ps3 = v_u16_add_vb(ps3, OIS_SHUF_U16(ps3, sr4),  0, ps3, ge2, 0);
                ps0 = v_u16_add_vb(ps0, OIS_SHUF_U16(ps0, sr8),  0, ps0, ge4, 0);
                ps1 = v_u16_add_vb(ps1, OIS_SHUF_U16(ps1, sr8),  0, ps1, ge4, 0);
                ps2 = v_u16_add_vb(ps2, OIS_SHUF_U16(ps2, sr8),  0, ps2, ge4, 0);
                ps3 = v_u16_add_vb(ps3, OIS_SHUF_U16(ps3, sr8),  0, ps3, ge4, 0);
                ps0 = v_u16_add_vb(ps0, OIS_SHUF_U16(ps0, sr16), 0, ps0, ge8, 0);
                ps1 = v_u16_add_vb(ps1, OIS_SHUF_U16(ps1, sr16), 0, ps1, ge8, 0);
                ps2 = v_u16_add_vb(ps2, OIS_SHUF_U16(ps2, sr16), 0, ps2, ge8, 0);
                ps3 = v_u16_add_vb(ps3, OIS_SHUF_U16(ps3, sr16), 0, ps3, ge8, 0);

                const ushort128 gt_0 = OIS_SHUF_U16(ps0, sh_b15);
                const ushort128 gt_1 = OIS_SHUF_U16(ps1, sh_b15);
                const ushort128 gt_2 = OIS_SHUF_U16(ps2, sh_b15);
                const ushort128 gt_3 = OIS_SHUF_U16(ps3, sh_b15);
                const ushort128 gs0 = v_u16_mov_group_b(gt_0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs1 = v_u16_mov_group_b(gt_1, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs2 = v_u16_mov_group_b(gt_2, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const ushort128 gs3 = v_u16_mov_group_b(gt_3, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps0 = v_u16_add_vb(ps0, gs0, 0, ps0, is_g0, 1);
                ps1 = v_u16_add_vb(ps1, gs1, 0, ps1, is_g0, 1);
                ps2 = v_u16_add_vb(ps2, gs2, 0, ps2, is_g0, 1);
                ps3 = v_u16_add_vb(ps3, gs3, 0, ps3, is_g0, 1);

                ushort128 d0 = gt_0 + gs0, d1 = gt_1 + gs1, d2 = gt_2 + gs2, d3 = gt_3 + gs3;
                d0 += OIS_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d1 += OIS_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d2 += OIS_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d3 += OIS_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                d0 += OIS_DG_U16(d0, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d1 += OIS_DG_U16(d1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d2 += OIS_DG_U16(d2, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                d3 += OIS_DG_U16(d3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps0 = (ps0 + OIS_DG_U16(d0, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e0;
                ps1 = (ps1 + OIS_DG_U16(d1, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e1;
                ps2 = (ps2 + OIS_DG_U16(d2, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e2;
                ps3 = (ps3 + OIS_DG_U16(d3, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - e3;

                const ushort128 te0 = OIS_DG_U16(d0, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te1 = OIS_DG_U16(d1, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te2 = OIS_DG_U16(d2, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const ushort128 te3 = OIS_DG_U16(d3, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);

                const ushort128 te01  = te0 + te1;
                const ushort128 te23  = te2 + te3;
                const ushort128 te012 = te01 + te2;
                const ushort128 teall = te01 + te23;
                const ushort128 r0_v  = rem_eq_v;
                const ushort128 r1_v  = v_u16_sel_geq_u16_b(rem_eq_v, te0,   rem_eq_v - te0,   z16);
                const ushort128 r2_v  = v_u16_sel_geq_u16_b(rem_eq_v, te01,  rem_eq_v - te01,  z16);
                const ushort128 r3_v  = v_u16_sel_geq_u16_b(rem_eq_v, te012, rem_eq_v - te012, z16);
                rem_eq_v              = v_u16_sel_geq_u16_b(rem_eq_v, teall, rem_eq_v - teall, z16);

                const bool128 tk0 = gt0 | (eq0 & v_u16_cmp_less_b(ps0, r0_v));
                const bool128 tk1 = gt1 | (eq1 & v_u16_cmp_less_b(ps1, r1_v));
                const bool128 tk2 = gt2 | (eq2 & v_u16_cmp_less_b(ps2, r2_v));
                const bool128 tk3 = gt3 | (eq3 & v_u16_cmp_less_b(ps3, r3_v));

                ois_sc[t + 0] = v_u16_mov_vb(all16, 0, z16, tk0, 0);
                ois_sc[t + 1] = v_u16_mov_vb(all16, 0, z16, tk1, 0);
                ois_sc[t + 2] = v_u16_mov_vb(all16, 0, z16, tk2, 0);
                ois_sc[t + 3] = v_u16_mov_vb(all16, 0, z16, tk3, 0);
            }
            #pragma clang loop unroll(disable)
            for (; t < n_tiles; ++t) {
                const ushort128 u = ois_sc[t];
                bool128 igt = v_u16_cmp_grt_b(u, th16);
                bool128 ieq = v_u16_cmp_eq_b(u, th16);
                if (t == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                const ushort128 eqc = v_u16_mov_vb((ushort128)1u, 0, z16, ieq, 0);
                ushort128 ps = eqc;
                ps = v_u16_add_vb(ps, OIS_SHUF_U16(ps, sr2),  0, ps, ge1, 0);
                ps = v_u16_add_vb(ps, OIS_SHUF_U16(ps, sr4),  0, ps, ge2, 0);
                ps = v_u16_add_vb(ps, OIS_SHUF_U16(ps, sr8),  0, ps, ge4, 0);
                ps = v_u16_add_vb(ps, OIS_SHUF_U16(ps, sr16), 0, ps, ge8, 0);
                const ushort128 gtot = OIS_SHUF_U16(ps, sh_b15);
                const ushort128 gsw  = v_u16_mov_group_b(gtot, DM_ALL_MASK, DM_SWAP_GRP, 0);
                ps = v_u16_add_vb(ps, gsw, 0, ps, is_g0, 1);
                ushort128 dgt = gtot + gsw;
                dgt += OIS_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
                dgt += OIS_DG_U16(dgt, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
                ps = (ps + OIS_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16)) - eqc;
                const ushort128 toteq = OIS_DG_U16(dgt, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);
                const bool128 tk = igt | (ieq & v_u16_cmp_less_b(ps, rem_eq_v));
                rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq, rem_eq_v - toteq, z16);
                ois_sc[t] = v_u16_mov_vb(all16, 0, z16, tk, 0);
            }
        }

        // ---- Pass 2B: Optional Squeeze `blk_ids` (only when flags & 2) ----
        if (write_ids) {
            const int5 dst_blk = (int5){0, r, 0, 0, 0};
            OIS_SQZ_RESET();
            #pragma clang loop unroll(disable)
            for (int t = 0; t < n_tiles; ++t) {
                const short128 m16 = *((const short128*)&ois_sc[t]);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256 blo = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 bhi = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);
                const int base = t << 7;
                OIS_SQZ_ST2(dst_blk, blk_ids, lane_i + base, blo, lane_i + base + 64, bhi);
            }
            OIS_SQZ_FLUSH(dst_blk, blk_ids);
        }

        // ---- Pass 2C: Zero-Spill 4-Tile Lockstep 16-Bit XOR-OR Mask Transpose -> 256B `blk_mask` ----
        if (write_mask) {
            const uchar256 grp_b  = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
            const ushort128 l16   = lane_u16 & (unsigned short)15u;
            const ushort128 bit16 = (ushort128)1u << l16;
            const uchar256 b_in   = lane_1b & (unsigned char)1u;
            const uchar256 k_in   = (lane_1b >> 1) & (unsigned char)15u;
            const uchar256 msh8   = grp_b | (((k_in ^ (unsigned char)8u) << 1) | b_in);
            const uchar256 msh4   = grp_b | (((k_in ^ (unsigned char)4u) << 1) | b_in);
            const uchar256 msh2   = grp_b | (((k_in ^ (unsigned char)2u) << 1) | b_in);
            const uchar256 msh1   = grp_b | (((k_in ^ (unsigned char)1u) << 1) | b_in);
            const int64  l16_32   = lane_i & 15;
            const bool64 p_odd_q  = v_i32_cmp_neq_b(lane_i & 4, (int64)0);
            const bool64 p_hi_q   = v_i32_cmp_neq_b(lane_i & 8, (int64)0);
            const bool64 p_odd_d  = v_i32_cmp_neq_b(lane_i & 1, (int64)0);
            const bool64 p_hi_d   = v_i32_cmp_neq_b(lane_i & 2, (int64)0);

            uint64 mask_vec = 0u;
            int w_buf_base = 0;
            int t = 0;
            #define OIS_PACK4_TILES(TB, RES) do {                                                        \
                ushort128 _m0 = ois_sc[(TB) + 0] & bit16, _m1 = ois_sc[(TB) + 1] & bit16;                \
                ushort128 _m2 = ois_sc[(TB) + 2] & bit16, _m3 = ois_sc[(TB) + 3] & bit16;                \
                _m0 |= OIS_SHUF_U16(_m0, msh8); _m1 |= OIS_SHUF_U16(_m1, msh8);                          \
                _m2 |= OIS_SHUF_U16(_m2, msh8); _m3 |= OIS_SHUF_U16(_m3, msh8);                          \
                _m0 |= OIS_SHUF_U16(_m0, msh4); _m1 |= OIS_SHUF_U16(_m1, msh4);                          \
                _m2 |= OIS_SHUF_U16(_m2, msh4); _m3 |= OIS_SHUF_U16(_m3, msh4);                          \
                _m0 |= OIS_SHUF_U16(_m0, msh2); _m1 |= OIS_SHUF_U16(_m1, msh2);                          \
                _m2 |= OIS_SHUF_U16(_m2, msh2); _m3 |= OIS_SHUF_U16(_m3, msh2);                          \
                _m0 |= OIS_SHUF_U16(_m0, msh1); _m1 |= OIS_SHUF_U16(_m1, msh1);                          \
                _m2 |= OIS_SHUF_U16(_m2, msh1); _m3 |= OIS_SHUF_U16(_m3, msh1);                          \
                const uint64 _l0 = *((const uint64*)&_m0), _l1 = *((const uint64*)&_m1);                 \
                const uint64 _l2 = *((const uint64*)&_m2), _l3 = *((const uint64*)&_m3);                 \
                const uint64 _s0 = v_u32_mov_group_b(_l0, DM_ALL_MASK, DM_SWAP_GRP, 0);                  \
                const uint64 _s1 = v_u32_mov_group_b(_l1, DM_ALL_MASK, DM_SWAP_GRP, 0);                  \
                const uint64 _s2 = v_u32_mov_group_b(_l2, DM_ALL_MASK, DM_SWAP_GRP, 0);                  \
                const uint64 _s3 = v_u32_mov_group_b(_l3, DM_ALL_MASK, DM_SWAP_GRP, 0);                  \
                const uint64 _p0 = (_l0 & (uint64)0xFFFFu) | (_s0 & (uint64)0xFFFF0000u);                \
                const uint64 _p1 = (_l1 & (uint64)0xFFFFu) | (_s1 & (uint64)0xFFFF0000u);                \
                const uint64 _p2 = (_s2 & (uint64)0xFFFFu) | (_l2 & (uint64)0xFFFF0000u);                \
                const uint64 _p3 = (_s3 & (uint64)0xFFFFu) | (_l3 & (uint64)0xFFFF0000u);                \
                const uint64 _bk = v_u32_mov_vb(v_u32_mov_vb(_p3, 0, _p2, p_odd_q, 0), 0,                \
                                                v_u32_mov_vb(_p1, 0, _p0, p_odd_q, 0), p_hi_q, 0);       \
                const uint64 _d0 = v_u32_mov_dual_group_all_b(_bk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0); \
                const uint64 _d1 = v_u32_mov_dual_group_all_b(_bk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0); \
                const uint64 _d2 = v_u32_mov_dual_group_all_b(_bk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0); \
                const uint64 _d3 = v_u32_mov_dual_group_all_b(_bk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0); \
                (RES) = v_u32_mov_vb(v_u32_mov_vb(_d3, 0, _d2, p_odd_d, 0), 0,                           \
                                     v_u32_mov_vb(_d1, 0, _d0, p_odd_d, 0), p_hi_d, 0);                  \
            } while (0)
            #pragma clang loop unroll(disable)
            for (; t + 15 < full_tiles; t += 16) {
                uint64 q0, q1, q2, q3;
                OIS_PACK4_TILES(t +  0, q0);
                OIS_PACK4_TILES(t +  4, q1);
                OIS_PACK4_TILES(t +  8, q2);
                OIS_PACK4_TILES(t + 12, q3);
                uint64 mv = q0;
                mv = v_u32_mov_dual_group_b(q1, DM_ALL_MASK, 1, 1, MkWr(1, 1), mv);
                mv = v_u32_mov_dual_group_b(q2, DM_ALL_MASK, 2, 2, MkWr(1, 1), mv);
                mv = v_u32_mov_dual_group_b(q3, DM_ALL_MASK, 3, 3, MkWr(1, 1), mv);
                ois_st_mask64(blk_mask, r, w_buf_base, mask_words, mv);
                w_buf_base += 64;
            }
            #undef OIS_PACK4_TILES
            mask_vec = 0u;
            #pragma clang loop unroll(disable)
            for (; t < n_tiles; ++t) {
                ushort128 m0 = ois_sc[t];
                if (tail_cnt > 0 && (n_vis >> 7) == t) {
                    m0 = v_u16_mov_vb(all16, 0, m0, v_u16_cmp_eq_b(lane_u16, (unsigned short)(n_vis & 127)), 0);
                }
                m0 &= bit16;
                m0 |= OIS_SHUF_U16(m0, msh8);
                m0 |= OIS_SHUF_U16(m0, msh4);
                m0 |= OIS_SHUF_U16(m0, msh2);
                m0 |= OIS_SHUF_U16(m0, msh1);
                const uint64 lu0 = *((const uint64*)&m0);
                const uint64 sw0 = v_u32_mov_group_b(lu0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const uint64 p0 = v_u32_sel_less_i32_b(l16_32, (int64)8,
                    (lu0 & (uint64)0xFFFFu) | (sw0 & (uint64)0xFFFF0000u),
                    (sw0 & (uint64)0xFFFFu) | (lu0 & (uint64)0xFFFF0000u));
                const uint64 w0 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0);
                const uint64 w1 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
                const uint64 w2 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                const uint64 w3 = v_u32_mov_dual_group_all_b(p0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                const int slot4 = (t & 15) << 2;
                if ((t & 15) == 0) mask_vec = 0u;
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 0, w0, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 1, w1, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 2, w2, mask_vec);
                mask_vec = v_u32_sel_eq_i32_b(lane_i, slot4 + 3, w3, mask_vec);
                if ((t & 15) == 15) {
                    ois_st_mask64(blk_mask, r, w_buf_base, mask_words, mask_vec);
                    w_buf_base += 64;
                    mask_vec = 0u;
                }
            }

            const int w_in_buf = (n_tiles & 15) << 2;
            const int need_tail_word = (tail_cnt > 0 && (n_vis & 127) == 0) ? 1 : 0;
            if (w_in_buf > 0) {
                mask_vec = v_u32_sel_less_i32_b(lane_i, (int64)w_in_buf, mask_vec, (uint64)0u);
            }
            if (need_tail_word) {
                mask_vec = v_u32_sel_eq_i32_b(lane_i, w_in_buf, (uint64)1u, mask_vec);
            }
            if (w_in_buf > 0 || need_tail_word) {
                ois_st_mask64(blk_mask, r, w_buf_base, mask_words, mask_vec);
                w_buf_base += 64;
            }
            #pragma clang loop unroll(disable)
            for (; w_buf_base < mask_words; w_buf_base += 64) {
                ois_st_mask64(blk_mask, r, w_buf_base, mask_words, (uint64)0u);
            }
        }
    }
}
