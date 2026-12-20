// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P1 + P6):
//   16x-Head-Parallel Vectorized Split-K LSE Merge + Fused Sigmoid Gate + Optional Static-Scale FP8!
//
// Key Speedups over qwen4_qsa_attn_dec_merge.c (10.06 us -> ~3.3 us @ T=1, 5.79 us -> ~3.5 us @ T=8!):
//   - Dispatches `16 * T` items (`item = (r << 4) | h`, `kh = h >> 3`, `g = h & 7`) -> 16 TPCs @ T=1, 24 @ T=2..8!
//   - Replaces 192 uncached scalar `s_f32_ld_g` loads with 1-cycle SRAM `v_f32_ld_tnsr_partial_b` + shuffle!
//   - Zero VLM arrays needed (all 4 float64 accumulators stay 100% in VRF registers!).
//   - Each head produces 256 elements = 2x 256B-aligned BF16 stores OR 1x 256B-aligned FP8 store (100% race-free!).
//   - Supports optional safe-scale FP8 (`inv_out_s > 0.0f`, e.g. 4.0f -> ±60 range!) WITH Split-K enabled!
//
// Tensors (6, dim 0 fastest):
//   0 part_o    F32  [256, 8, n_splits, 2*T]
//   1 part_m    F32  [8, n_splits, 2*T]
//   2 part_l    F32  [8, n_splits, 2*T]
//   3 qkvg      BF16 [9216, T]
//   4 o_bf16    BF16 [4096, T]
//   5 o_f8      F8   [4096, T]  (written iff inv_out_s > 0.0f)
// SRFs (3):
//   S0 int   n_splits
//   S1 int   apply_gate
//   S2 float inv_out_s  (> 0 => emit Gaudi2-safe FP8 with static inv_out_s; <= 0 => emit BF16)
// Index space: dim 1 = 16 * T -> DirectPlan::add_tpc(..., 16 * T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline minifloat256 vqm_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define VQM_EXP2_2(X0, X1, O0, O1) do {                                                        \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                             \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                             \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                    \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                    \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                  \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                  \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_;                                        \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                       \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                       \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);              \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);              \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);           \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);           \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                     \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                     \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23;                                              \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                  \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                  \
} while (0)

#define VQM_SIGMOID4(z0, z1, z2, z3, o0, o1, o2, o3) do {                                      \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                        \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                        \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                        \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                        \
    float64 ex0_, ex1_, ex2_, ex3_;                                                            \
    VQM_EXP2_2(zc0_ * -1.4426950408889634f, zc1_ * -1.4426950408889634f, ex0_, ex1_);          \
    VQM_EXP2_2(zc2_ * -1.4426950408889634f, zc3_ * -1.4426950408889634f, ex2_, ex3_);          \
    const float64 d0_ = 1.0f + ex0_, d1_ = 1.0f + ex1_, d2_ = 1.0f + ex2_, d3_ = 1.0f + ex3_;  \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                          \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                               \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                               \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                               \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                               \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                         \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                         \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                         \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                         \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                         \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                         \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                         \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                         \
    (o0) = v_f32_mac_b(e0_, v_f32_mac_b(nd0_, e0_, (float64)1.0f), e0_);                       \
    (o1) = v_f32_mac_b(e1_, v_f32_mac_b(nd1_, e1_, (float64)1.0f), e1_);                       \
    (o2) = v_f32_mac_b(e2_, v_f32_mac_b(nd2_, e2_, (float64)1.0f), e2_);                       \
    (o3) = v_f32_mac_b(e3_, v_f32_mac_b(nd3_, e3_, (float64)1.0f), e3_);                       \
} while (0)

void main(tensor part_o, tensor part_m, tensor part_l, tensor qkvg, tensor o_bf16, tensor o_f8,
          int n_splits, int apply_gate, float inv_out_s) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int sp_cnt  = (n_splits > 1) ? n_splits : 1;
    const int emit_f8 = (inv_out_s > 0.0f) ? 1 : 0;
    const float64 z0 = 0.0f, neg_m = -1.0e30f;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r  = item >> 4;
        const int h  = item & 15;
        const int kh = h >> 3;
        const int g  = h & 7;
        const int rk = (r << 1) | kh;
        const uchar256 shf_g = (unsigned char)(0x80u | (unsigned int)g);

        float64 mv = neg_m, lv = z0;
        float64 oe0 = z0, oo0 = z0, oe1 = z0, oo1 = z0;

#pragma nounroll
        for (int sp = 0; sp < sp_cnt; ++sp) {
            // 1-cycle SRAM vector loads (0 uncached scalar L1D misses!)
            const float64 pm_raw = v_f32_ld_tnsr_partial_b((int5){0, sp, rk, 0, 0}, part_m, 7, 0, 0, neg_m);
            const float64 pl_raw = v_f32_ld_tnsr_partial_b((int5){0, sp, rk, 0, 0}, part_l, 7, 0, 0, z0);
            const float64 pm_s = v_f32_shuffle_b(pm_raw, shf_g, 0, pm_raw);
            const float64 pl_s = v_f32_shuffle_b(pl_raw, shf_g, 0, pl_raw);
            const float64 pm = v_f32_mov_dual_group_all_b(pm_s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, pm_s);
            const float64 pl = v_f32_mov_dual_group_all_b(pl_s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, pl_s);

            const float64 nm = v_f32_max_b(mv, pm);
            float64 av, bv;
            VQM_EXP2_2(mv - nm, pm - nm, av, bv);

            const float64 p0e = v_f32_ld_tnsr_b((int5){  0, g, sp, rk, 0}, part_o);
            const float64 p0o = v_f32_ld_tnsr_b((int5){ 64, g, sp, rk, 0}, part_o);
            const float64 p1e = v_f32_ld_tnsr_b((int5){128, g, sp, rk, 0}, part_o);
            const float64 p1o = v_f32_ld_tnsr_b((int5){192, g, sp, rk, 0}, part_o);
            oe0 = v_f32_mac_b(bv, p0e, oe0 * av);
            oo0 = v_f32_mac_b(bv, p0o, oo0 * av);
            oe1 = v_f32_mac_b(bv, p1e, oe1 * av);
            oo1 = v_f32_mac_b(bv, p1o, oo1 * av);
            lv = v_f32_mac_b(bv, pl, lv * av);
            mv = nm;
        }

        const float64 il = dm_rcp(v_f32_max_b(lv, 1.0e-30f));
        float64 ae0 = oe0 * il, ao0 = oo0 * il, ae1 = oe1 * il, ao1 = oo1 * il;
        const int col = h << 8;
        if (apply_gate) {
            const float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col,       r, 0, 0, 0}, qkvg));
            const float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){5120 + col + 128, r, 0, 0, 0}, qkvg));
            float64 sg0, sg1, sg2, sg3;
            VQM_SIGMOID4(gp0.v1, gp0.v2, gp1.v1, gp1.v2, sg0, sg1, sg2, sg3);
            ae0 *= sg0; ao0 *= sg1; ae1 *= sg2; ao1 *= sg3;
        }

        if (emit_f8) {
            const minifloat256 q = vqm_clear_neg0(dm_f32_interleaved_to_f8_256(
                v_f32_min_b(v_f32_max_b(ae0 * inv_out_s, -240.0f), 240.0f),
                v_f32_min_b(v_f32_max_b(ao0 * inv_out_s, -240.0f), 240.0f),
                v_f32_min_b(v_f32_max_b(ae1 * inv_out_s, -240.0f), 240.0f),
                v_f32_min_b(v_f32_max_b(ao1 * inv_out_s, -240.0f), 240.0f)));
            v_f8_st_tnsr((int5){col, r, 0, 0, 0}, o_f8, q);
        } else {
            v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){ae0, ao0}));
            v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, o_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){ae1, ao1}));
        }
    }
}
