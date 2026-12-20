// SPDX-License-Identifier: Apache-2.0
// Phase 6B Union-Gather Direct-SCAL Gaudi2 TPC-C Kernel 4:
//   Batched D=256 Online FlashGQA PV Accumulate + Finalize + Fused Sigmoid Gate (`opt_qsa_ug_pv.o`).
//
// Reads work-list entry `w_idx` from `work_meta I32 [B_grp * 4, n_work]`, accumulates `pv_in -> o_acc`
// across K-tiles, and on `is_last` normalizes by `invl_in`, applies `sigmoid(gate)` from `qkvg[5120..9215, tok]`,
// and scatters finalized BF16 directly into `out_bf16[4096, T_chunk]`!
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0 work_meta I32  [B_grp * 4, n_work]
//   1 pv_in     F32  [256, rows_tot]
//   2 o_acc     F32  [256, rows_tot]
//   3 alpha_in  F32  [rows_tot]
//   4 invl_in   F32  [rows_tot]
//   5 qkvg      BF16 [9216, T_chunk]
//   6 out_bf16  BF16 [4096, T_chunk]
// Scalar SRFs (3):
//   S0 int w_idx
//   S1 int M      (64, 128, or 256)
//   S2 int flags  (bit 0: apply_gate)
// Index space: dim 1 = g in [0 .. rows_tot / 4) -> add_tpc(..., rows_tot / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 ug_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

#define UG_SIGMOID4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                                \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                                \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                                \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                                \
    const float64 t0_ = v_f32_max_b(v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f), 0.0f);   \
    const float64 t1_ = v_f32_max_b(v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f), 0.0f);   \
    const float64 t2_ = v_f32_max_b(v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f), 0.0f);   \
    const float64 t3_ = v_f32_max_b(v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f), 0.0f);   \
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
    const float64 d0_ = 1.0f + v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                      \
    const float64 d1_ = 1.0f + v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                      \
    const float64 d2_ = 1.0f + v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                      \
    const float64 d3_ = 1.0f + v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                      \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                                  \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                       \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                       \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                       \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                       \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                                 \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                                 \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                                 \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                                 \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                                 \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                                 \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                                 \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                                 \
    (o0) = v_f32_mac_b(e0_, v_f32_mac_b(nd0_, e0_, (float64)1.0f), e0_);                               \
    (o1) = v_f32_mac_b(e1_, v_f32_mac_b(nd1_, e1_, (float64)1.0f), e1_);                               \
    (o2) = v_f32_mac_b(e2_, v_f32_mac_b(nd2_, e2_, (float64)1.0f), e2_);                               \
    (o3) = v_f32_mac_b(e3_, v_f32_mac_b(nd3_, e3_, (float64)1.0f), e3_);                               \
} while (0)

void main(tensor work_meta, tensor pv_in, tensor o_acc, tensor alpha_in, tensor invl_in,
          tensor qkvg, tensor out_bf16, int w_idx, int M, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_gate = flags & 1;
    const int M_mask  = M - 1;
    const int M_shift = (M == 64) ? 6 : ((M == 128) ? 7 : 8);
    const int G       = M >> 3;
    const int T_chunk = get_dim_size(out_bf16, 1);

    const int r_beg = start[1] << 2;
    const int r_end = end[1] << 2;

    int last_s = -1;
    int gid = 0, is_first = 0, is_last = 0;

#pragma nounroll
    for (int r = r_beg; r < r_end; ++r) {
        const int bi = r >> M_shift;
        const int s  = bi >> 1;
        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            const int sf = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta));
            is_first = sf & 1;
            is_last  = (sf >> 1) & 1;
        }

        const float64 p0 = v_f32_ld_tnsr_b((int5){  0, r, 0, 0, 0}, pv_in);
        const float64 p1 = v_f32_ld_tnsr_b((int5){ 64, r, 0, 0, 0}, pv_in);
        const float64 p2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, pv_in);
        const float64 p3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, pv_in);

        float64 o0, o1, o2, o3;
        if (is_first) {
            o0 = p0; o1 = p1; o2 = p2; o3 = p3;
        } else {
            const float64 al = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, alpha_in));
            const float64 a0 = v_f32_ld_tnsr_b((int5){  0, r, 0, 0, 0}, o_acc);
            const float64 a1 = v_f32_ld_tnsr_b((int5){ 64, r, 0, 0, 0}, o_acc);
            const float64 a2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, o_acc);
            const float64 a3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, o_acc);
            o0 = v_f32_mac_b(a0, al, p0);
            o1 = v_f32_mac_b(a1, al, p1);
            o2 = v_f32_mac_b(a2, al, p2);
            o3 = v_f32_mac_b(a3, al, p3);
        }

        if (!is_last) {
            v_f32_st_tnsr((int5){  0, r, 0, 0, 0}, o_acc, o0);
            v_f32_st_tnsr((int5){ 64, r, 0, 0, 0}, o_acc, o1);
            v_f32_st_tnsr((int5){128, r, 0, 0, 0}, o_acc, o2);
            v_f32_st_tnsr((int5){192, r, 0, 0, 0}, o_acc, o3);
        } else {
            const int r_local = r & M_mask;
            const int tok = gid * G + (r_local >> 3);
            if ((unsigned int)tok < (unsigned int)T_chunk) {
                const int kh = bi & 1;
                const int col = (kh << 11) + ((r_local & 7) << 8);
                const float64 inv_l = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, invl_in));
                o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
                if (apply_gate) {
                    const float64 g0 = ug_ld_bf16_lin64((int5){5120 + col +   0, tok, 0, 0, 0}, qkvg);
                    const float64 g1 = ug_ld_bf16_lin64((int5){5120 + col +  64, tok, 0, 0, 0}, qkvg);
                    const float64 g2 = ug_ld_bf16_lin64((int5){5120 + col + 128, tok, 0, 0, 0}, qkvg);
                    const float64 g3 = ug_ld_bf16_lin64((int5){5120 + col + 192, tok, 0, 0, 0}, qkvg);
                    float64 sg0, sg1, sg2, sg3;
                    UG_SIGMOID4_F32(g0, g1, g2, g3, sg0, sg1, sg2, sg3);
                    o0 *= sg0; o1 *= sg1; o2 *= sg2; o3 *= sg3;
                }
                v_bf16_st_tnsr((int5){col,       tok, 0, 0, 0}, out_bf16, dm_f32_pair_to_bf16_linear(o0, o1));
                v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out_bf16, dm_f32_pair_to_bf16_linear(o2, o3));
            }
        }
    }
}
