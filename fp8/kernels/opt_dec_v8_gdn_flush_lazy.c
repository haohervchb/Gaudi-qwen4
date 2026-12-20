// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel (< 8 KiB .text): Standalone Lazy Rank-`pa` GDN State Flush!
//   Applies pending rank-`pa` update from `gdn_log[rd_bank]` into `rec_state` in-place
//   (called ONLY before snapshot export, prefill, rollback, or non-lazy fallback — never on hot decode!).
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0  rec_state   BF16 [128, 128, 960, max_slots]
//   1  gdn_log     F32  [64, 41, 16, 60*max_slots]
//   2  lazy_meta   I32  [16]  (only index 0 used: `(log_cur << 8) | pending_a`)
// SRFs (3): S0 int slot_id, S1 int gdn_layer_i, S2 int max_slots
// Grid: dim 1 = hk in [0 .. 16) on 16 TPCs (or 30*16 = 480 items on 24 TPCs if gdn_layer_i < 0!).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 flz_U0[8];
__local__ bfloat128 flz_U1[8];
__local__ bfloat128 flz_Kbf[8];
__local__ float64   flz_Kpk[8];

#define FLZ_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define FLZ_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define FLZ_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 flz_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

void main(tensor rec_state, tensor gdn_log, tensor lazy_meta,
          int slot_id, int gdn_layer_i, int max_slots) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int lmeta   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, lazy_meta));
    const int pa      = lmeta & 255;
    const int log_cur = (lmeta >> 8) & 1;
    if (pa <= 0) return;

    const int64 lane16 = ((int64)read_lane_id_4b_b()) & 15;
    const float64 zero64 = 0.0f;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int gi      = (gdn_layer_i < 0) ? (item >> 4) : gdn_layer_i;
        const int hk      = item & 15;
        const int rec_z0  = (gi << 5) + (hk << 1);
        const int rec_z1  = rec_z0 | 1;
        const int rd_bank = ((gi * max_slots + slot_id) << 1) | log_cur;

        const float64 g_pk = v_f32_ld_tnsr_b((int5){0, 0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
        bfloat128 g0_bf = (bfloat128)(bf16)1.0f;
        bfloat128 g1_bf = (bfloat128)(bf16)1.0f;
#pragma clang loop unroll(disable)
        for (int h = 0; h < 2; ++h) {
            const float64 gph = h ? v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, g_pk)
                                  : v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, g_pk);
            float64 Gtot = 1.0f, Gsuf = 0.0f;
#pragma clang loop unroll(disable)
            for (int j = 0; j < pa; ++j) {
                const float64 gj = FLZ_BCAST_LANE(gph, j);
                Gtot = Gtot * gj;
                Gsuf = v_f32_sel_eq_i32_b(lane16, j, 1.0f, Gsuf * gj);
            }
            const bfloat128 gbf = convert_float128_to_bfloat128((float128){Gtot, Gtot}, SW_RHNE);
            if (h == 0) g0_bf = gbf; else g1_bf = gbf;
            const int ub0 = h ? 25 : 9;
#pragma clang loop unroll(disable)
            for (int j = 0; j < pa; ++j) {
                if (h == 0) {
                    const float64 kf = v_f32_ld_tnsr_b((int5){0, 1 + j, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    flz_Kbf[j] = *((const bfloat128*)&kf);
                }
                const int ub = ub0 + 2 * j;
                const float64 ue = v_f32_ld_tnsr_b((int5){0, ub,     hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float64 uo = v_f32_ld_tnsr_b((int5){0, ub + 1, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float64 sj = FLZ_BCAST_LANE(Gsuf, j);
                const bfloat128 ubf = convert_float128_to_bfloat128((float128){sj * ue, sj * uo}, SW_RHNE);
                if (h == 0) flz_U0[j] = ubf; else flz_U1[j] = ubf;
            }
        }

#pragma clang loop unroll(disable)
        for (int seg = 0; seg < 4; ++seg) {
            const int seg_r0   = seg << 5;
            const int seg_half = seg >> 1;
#pragma clang loop unroll(disable)
            for (int d = 0; d < 2; ++d) {
#pragma clang loop unroll(disable)
                for (int j = 0; j < pa; ++j) {
                    const float128 kl = convert_bfloat128_to_float128(flz_Kbf[j], SW_LINEAR);
                    float64 vk = (seg_half == 0) ? kl.v1 : kl.v2;
                    if (seg & 1) vk = v_f32_mov_dual_group_all_b(vk, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, vk);
                    if (d == 1)  vk = FLZ_ROT_DG1(vk);
                    flz_Kpk[j] = flz_pack_bf16_pairs(FLZ_BCAST_DG0(vk));
                }
                const int lbase = seg_r0 + (d << 4);
#pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    if (blk == 1) {
#pragma clang loop unroll(disable)
                        for (int j = 0; j < pa; ++j) {
                            const float64 dt = flz_Kpk[j];
                            flz_Kpk[j] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                        }
                    }
                    const int lb = lbase + (blk << 3);
#pragma clang loop unroll(disable)
                    for (int rr = 0; rr < 8; ++rr) {
                        const int gr = lb + rr;
                        const uchar256 sh0 = (uchar256)(0x80 | rr);
                        const bfloat128 s0 = v_bf16_ld_tnsr_b((int5){0, gr, rec_z0, slot_id, 0}, rec_state, SW_L0CS);
                        const bfloat128 s1 = v_bf16_ld_tnsr_b((int5){0, gr, rec_z1, slot_id, 0}, rec_state, SW_L0CS);
                        float128 a0 = v_bf16_mul_acc32_b(s0, g0_bf);
                        float128 a1 = v_bf16_mul_acc32_b(s1, g1_bf);
#pragma clang loop unroll(disable)
                        for (int j = 0; j < pa; ++j) {
                            const float64 kp = flz_Kpk[j];
                            const float64 k0 = v_f32_shuffle_b(kp, sh0, 0, zero64);
                            a0 = v_bf16_mac_acc32_b(flz_U0[j], as_bfloat128(k0), a0);
                            a1 = v_bf16_mac_acc32_b(flz_U1[j], as_bfloat128(k0), a1);
                        }
                        v_bf16_st_tnsr((int5){0, gr, rec_z0, slot_id, 0}, rec_state, convert_float128_to_bfloat128(a0, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, gr, rec_z1, slot_id, 0}, rec_state, convert_float128_to_bfloat128(a1, SW_RHNE));
                    }
                }
            }
        }
    }
}
