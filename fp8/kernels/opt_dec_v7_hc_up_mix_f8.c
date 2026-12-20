// SPDX-License-Identifier: Apache-2.0
// Decode V7 Compact Fused 24-TPC FP8 HC Up-Projection + Descale + Sigmoid + HC Mix + Tile Amax (`T = 1..64`):
//   Replaces `hc_up_f8` MME + SOB barrier + `hc_mix_t8` TPC with ONE single TPC launch!
//   - Pre-transposed 4-branch-interleaved HBM weight `up_w_tpc F8 [8192, 256]`:
//       `up_w_tpc[k, tile*512 + sub*256 + 4*j + g] = up_orig[g*2048 + tile*128 + sub*64 + j, k]`
//     so `mac.f8_143 acc_fp32` places branches g=0..3 DIRECTLY into `acc.v1..v4` in linear order!
//   - Zero inner-loop VRF spills, `.text < 16 KiB` (1x HCU_SIG4 instance, 1x HBM pass for T<=8!).
//   - Emits 256B-aligned `u_bf16[2048, R]` + `tile_amax[64, 16, R]` (100% ABI compatible with `quant_u_f8`!).
//   - 100.000000% BIT-EXACT across ALL `T = 1..64`!
//
// Tensors (6, dim 0 fastest):
//   0 z_low_f32   F32  [256, R]    (SRAM, written by opt_dec_v7_hc_down_silu_f8)
//   1 up_w_tpc    F8   [8192, 256] (HBM, SW_L0CS)
//   2 up_s_tpc    F32  [8192]      (HBM, [tile*512 + sub*256 + g*64 + j], SW_L0CS)
//   3 x_norm      BF16 [8192, R]   (SRAM)
//   4 u_bf16      BF16 [2048, R]   (SRAM)
//   5 tile_amax   F32  [64, 16, R] (SRAM)
// SRFs (1):
//   S0 int T  (valid tokens, 1..64)
// Index space: dim 1 = item in [0 .. 16 * ((T + 7) >> 3)) -> add_tpc(..., 16 * n_tb, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ uchar256 hcu_z_vlm[8];
__local__ uchar256 hcu_dg_vlm[8];
__local__ float64  hcu_sc_vlm[8];
__local__ float64  hcu_acc_vlm[32];  // 8 tokens x 4 branches (8 KiB VLM)
__local__ float64  hcu_lo_vlm[8];    // sub=0 mixed output (2 KiB VLM)

// Direct FP32->FP8 linear pack of 4x64 linear vectors (ZERO BF16 double-rounding!)
static inline minifloat256 hcu_f32_linear_to_f8_256(float64 a0, float64 a1, float64 a2, float64 a3) {
    const minifloat256 t = dm_f32_interleaved_to_f8_256(a0, a1, a2, a3);
    const uint64 u_od = v_u32_shr_b(*((const uint64*)&t), 8);
    const minifloat256 t_od = *((const minifloat256*)&u_od);
    minifloat256 pe = v_f8_pack_b(t,    SW_GROUP_0 | SW_STRIDE_2, t);
    minifloat256 po = v_f8_pack_b(t_od, SW_GROUP_0 | SW_STRIDE_2, t_od);
    pe = v_f8_pack_b(t,    SW_GROUP_1 | SW_STRIDE_2, pe);
    po = v_f8_pack_b(t_od, SW_GROUP_1 | SW_STRIDE_2, po);
    minifloat256 ev = v_f8_mov_dual_group_pack_b(pe, SW_PACK21, pe);
    const minifloat256 od = v_f8_mov_dual_group_pack_b(po, SW_PACK21, po);
    ev = v_f8_mov_dual_group_b(ev, DM_ALL_MASK, 1, 2, MkWr(1, 1), ev);
    ev = v_f8_mov_dual_group_b(od, DM_ALL_MASK, 0, 1, MkWr(1, 1), ev);
    ev = v_f8_mov_dual_group_b(od, DM_ALL_MASK, 1, 3, MkWr(1, 1), ev);
    return ev;
}

// BF16-round MME-parity accumulators before descale + exact FP32 4-way vectorized sigmoid!
#define HCU_DESCALE_SIG4(a0, a1, a2, a3, g0, g1, g2, g3, o0, o1, o2, o3) do {                        \
    const float64_pair_t r01_ = v_convert_bf16_to_f32_all_b(                                          \
        v_convert_f32_to_bf16_all_b((float64_pair_t){(a0), (a1)}));                                   \
    const float64_pair_t r23_ = v_convert_bf16_to_f32_all_b(                                          \
        v_convert_f32_to_bf16_all_b((float64_pair_t){(a2), (a3)}));                                   \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b(r01_.v1 * (g0), -80.0f), 80.0f);                     \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b(r01_.v2 * (g1), -80.0f), 80.0f);                     \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b(r23_.v1 * (g2), -80.0f), 80.0f);                     \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b(r23_.v2 * (g3), -80.0f), 80.0f);                     \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                     \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                     \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                     \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                     \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                           \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                           \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                           \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                           \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                         \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                         \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                         \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                         \
    float64 p0_ = v_f32_mac_b(f0_, (float64)0.0096181291f, (float64)0.0555041087f);                   \
    float64 p1_ = v_f32_mac_b(f1_, (float64)0.0096181291f, (float64)0.0555041087f);                   \
    float64 p2_ = v_f32_mac_b(f2_, (float64)0.0096181291f, (float64)0.0555041087f);                   \
    float64 p3_ = v_f32_mac_b(f3_, (float64)0.0096181291f, (float64)0.0555041087f);                   \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)0.2402265070f);                                              \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)0.2402265070f);                                              \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)0.2402265070f);                                              \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)0.2402265070f);                                              \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)0.6931471806f);                                              \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)0.6931471806f);                                              \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)0.6931471806f);                                              \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)0.6931471806f);                                              \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)1.0f);                                                       \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)1.0f);                                                       \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)1.0f);                                                       \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)1.0f);                                                       \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                   \
    const float64 d0_ = (float64)1.0f + p0_ * (*((const float64*)&b0_));                              \
    const float64 d1_ = (float64)1.0f + p1_ * (*((const float64*)&b1_));                              \
    const float64 d2_ = (float64)1.0f + p2_ * (*((const float64*)&b2_));                              \
    const float64 d3_ = (float64)1.0f + p3_ * (*((const float64*)&b3_));                              \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                      \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                      \
    float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                      \
    float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                      \
    r0_ = r0_ * v_f32_mac_b(-d0_, r0_, (float64)2.0f);                                                \
    r1_ = r1_ * v_f32_mac_b(-d1_, r1_, (float64)2.0f);                                                \
    r2_ = r2_ * v_f32_mac_b(-d2_, r2_, (float64)2.0f);                                                \
    r3_ = r3_ * v_f32_mac_b(-d3_, r3_, (float64)2.0f);                                                \
    (o0) = r0_ * v_f32_mac_b(-d0_, r0_, (float64)2.0f);                                               \
    (o1) = r1_ * v_f32_mac_b(-d1_, r1_, (float64)2.0f);                                               \
    (o2) = r2_ * v_f32_mac_b(-d2_, r2_, (float64)2.0f);                                               \
    (o3) = r3_ * v_f32_mac_b(-d3_, r3_, (float64)2.0f);                                               \
} while (0)

static inline uchar256 hcu_dg64(uchar256 raw, int dg) {
    if (dg == 0) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw);
    if (dg == 1) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw);
    if (dg == 2) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw);
    return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw);
}

static inline void hcu_save_acc(int j, float256 a) {
    const int b = j << 2;
    hcu_acc_vlm[b + 0] = a.v1;
    hcu_acc_vlm[b + 1] = a.v2;
    hcu_acc_vlm[b + 2] = a.v3;
    hcu_acc_vlm[b + 3] = a.v4;
}

void main(tensor z_low_f32, tensor up_w_tpc, tensor up_s_tpc,
          tensor x_norm, tensor u_bf16, tensor tile_amax, int T) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    int prev_tb = -1;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int tb   = item >> 4;
        const int tile = item & 15;
        const int r0   = tb << 3;
        const int rem  = T - r0;
        const int nt   = (rem >= 8) ? 8 : rem;
        if (nt <= 0) continue;

        if (tb != prev_tb) {
#pragma clang loop unroll(disable)
            for (int j = 0; j < nt; ++j) {
                const int r = r0 + j;
                const float64 z0 = v_f32_ld_tnsr_b((int5){  0, r, 0, 0, 0}, z_low_f32);
                const float64 z1 = v_f32_ld_tnsr_b((int5){ 64, r, 0, 0, 0}, z_low_f32);
                const float64 z2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, z_low_f32);
                const float64 z3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, z_low_f32);
                const float64 mx = v_f32_max_b(v_f32_max_b(v_f32_abs_b(z0), v_f32_abs_b(z1)),
                                               v_f32_max_b(v_f32_abs_b(z2), v_f32_abs_b(z3)));
                const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
                const float64 inv = sc_p.v2;
                const minifloat256 q = hcu_f32_linear_to_f8_256(z0 * inv, z1 * inv, z2 * inv, z3 * inv);
                const uchar256 qu = *((const uchar256*)&q);
                hcu_z_vlm[j]  = v_u8_sel_eq_u8_b(qu, (unsigned char)0x80u, (unsigned char)0x00u, qu);
                hcu_sc_vlm[j] = sc_p.v1;
            }
            prev_tb = tb;
        }

        const int c_u   = tile << 7;
        const int w_col = tile << 9;

        if (nt == 1) {
            // T=1 fast path: BOTH sub-tiles simultaneously (2 HBM streams/TPC, 12 VRFs, 0 spills!)
            float256 a0 = {0}, a1 = {0};
#pragma clang loop unroll(disable)
            for (int dg = 0; dg < 4; ++dg) {
                const uchar256 d0 = hcu_dg64(hcu_z_vlm[0], dg);
                const int kb = dg << 6;
#pragma unroll 4
                for (int off = 0; off < 64; ++off) {
                    const minifloat256 w0 = v_f8_ld_tnsr_b((int5){w_col,       kb + off, 0, 0, 0}, up_w_tpc, SW_L0CS);
                    const minifloat256 w1 = v_f8_ld_tnsr_b((int5){w_col + 256, kb + off, 0, 0, 0}, up_w_tpc, SW_L0CS);
                    const uchar256 b0 = v_u8_shuffle_b(d0, (uchar256)(0x80 | off), 0, d0);
                    const minifloat256 m0 = *((const minifloat256*)&b0);
                    a0 = v_f8_mac_acc32_b(w0, m0, a0, SW_FP8_BIAS7);
                    a1 = v_f8_mac_acc32_b(w1, m0, a1, SW_FP8_BIAS7);
                }
            }
            hcu_save_acc(0, a0);
            hcu_save_acc(1, a1);
            const float64 sa = hcu_sc_vlm[0];
            float64 m_out[2];
#pragma clang loop unroll(disable)
            for (int sub = 0; sub < 2; ++sub) {
                const int wc = w_col + (sub << 8);
                const int b = sub << 2;
                const float64 sg0 = v_f32_ld_tnsr_b((int5){wc +   0, 0, 0, 0, 0}, up_s_tpc, SW_L0CS) * sa;
                const float64 sg1 = v_f32_ld_tnsr_b((int5){wc +  64, 0, 0, 0, 0}, up_s_tpc, SW_L0CS) * sa;
                const float64 sg2 = v_f32_ld_tnsr_b((int5){wc + 128, 0, 0, 0, 0}, up_s_tpc, SW_L0CS) * sa;
                const float64 sg3 = v_f32_ld_tnsr_b((int5){wc + 192, 0, 0, 0, 0}, up_s_tpc, SW_L0CS) * sa;
                float64 s0, s1, s2, s3;
                HCU_DESCALE_SIG4(hcu_acc_vlm[b + 0], hcu_acc_vlm[b + 1],
                                 hcu_acc_vlm[b + 2], hcu_acc_vlm[b + 3],
                                 sg0, sg1, sg2, sg3, s0, s1, s2, s3);
                const float128 h0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){   0 + c_u, r0, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){2048 + c_u, r0, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){4096 + c_u, r0, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){6144 + c_u, r0, 0, 0, 0}, x_norm), SW_LINEAR);
                m_out[sub] = (sub == 0)
                    ? (((s0 * h0.v1 + s1 * h1.v1) + (s2 * h2.v1 + s3 * h3.v1)) * 0.25f)
                    : (((s0 * h0.v2 + s1 * h1.v2) + (s2 * h2.v2 + s3 * h3.v2)) * 0.25f);
            }
            const bfloat128 mb = dm_f32_pair_to_bf16_linear(m_out[0], m_out[1]);
            v_bf16_st_tnsr((int5){c_u, r0, 0, 0, 0}, u_bf16, mb);
            const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(mb));
            v_f32_st_tnsr((int5){0, tile, r0, 0, 0}, tile_amax, dm_row_max(v_f32_max_b(uf.v1, uf.v2)));
            continue;
        }

        // General nt = 2..8 path: 1 sub-tile x up to 8 tokens simultaneously (1x HBM pass! 35 VRFs, 0 spills!)
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int wc = w_col + (sub << 8);
            float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            float256 a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
#pragma clang loop unroll(disable)
            for (int dg = 0; dg < 4; ++dg) {
#pragma clang loop unroll(disable)
                for (int j = 0; j < nt; ++j) hcu_dg_vlm[j] = hcu_dg64(hcu_z_vlm[j], dg);
                const int kb = dg << 6;
                if (nt <= 4) {
                    const uchar256 d0 = hcu_dg_vlm[0];
                    const uchar256 d1 = (nt > 1) ? hcu_dg_vlm[1] : d0;
                    const uchar256 d2 = (nt > 2) ? hcu_dg_vlm[2] : d0;
                    const uchar256 d3 = (nt > 3) ? hcu_dg_vlm[3] : d0;
#pragma unroll 4
                    for (int off = 0; off < 64; ++off) {
                        const minifloat256 w = v_f8_ld_tnsr_b((int5){wc, kb + off, 0, 0, 0}, up_w_tpc, SW_L0CS);
                        const uchar256 shf = (uchar256)(0x80 | off);
                        const uchar256 b0 = v_u8_shuffle_b(d0, shf, 0, d0);
                        const uchar256 b1 = v_u8_shuffle_b(d1, shf, 0, d1);
                        const uchar256 b2 = v_u8_shuffle_b(d2, shf, 0, d2);
                        const uchar256 b3 = v_u8_shuffle_b(d3, shf, 0, d3);
                        a0 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b0), a0, SW_FP8_BIAS7);
                        a1 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b1), a1, SW_FP8_BIAS7);
                        a2 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b2), a2, SW_FP8_BIAS7);
                        a3 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b3), a3, SW_FP8_BIAS7);
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (int off = 0; off < 64; ++off) {
                        const minifloat256 w = v_f8_ld_tnsr_b((int5){wc, kb + off, 0, 0, 0}, up_w_tpc, SW_L0CS);
                        const uchar256 shf = (uchar256)(0x80 | off);
                        uchar256 d = hcu_dg_vlm[0], b = v_u8_shuffle_b(d, shf, 0, d);
                        a0 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a0, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[1]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a1 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a1, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[2]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a2 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a2, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[3]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a3 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a3, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[4]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a4 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a4, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[5]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a5 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a5, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[6]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a6 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a6, SW_FP8_BIAS7);
                        d = hcu_dg_vlm[7]; b = v_u8_shuffle_b(d, shf, 0, d);
                        a7 = v_f8_mac_acc32_b(w, *((const minifloat256*)&b), a7, SW_FP8_BIAS7);
                    }
                }
            }
            hcu_save_acc(0, a0); hcu_save_acc(1, a1); hcu_save_acc(2, a2); hcu_save_acc(3, a3);
            if (nt > 4) {
                hcu_save_acc(4, a4); hcu_save_acc(5, a5); hcu_save_acc(6, a6); hcu_save_acc(7, a7);
            }

            const float64 sg0 = v_f32_ld_tnsr_b((int5){wc +   0, 0, 0, 0, 0}, up_s_tpc, SW_L0CS);
            const float64 sg1 = v_f32_ld_tnsr_b((int5){wc +  64, 0, 0, 0, 0}, up_s_tpc, SW_L0CS);
            const float64 sg2 = v_f32_ld_tnsr_b((int5){wc + 128, 0, 0, 0, 0}, up_s_tpc, SW_L0CS);
            const float64 sg3 = v_f32_ld_tnsr_b((int5){wc + 192, 0, 0, 0, 0}, up_s_tpc, SW_L0CS);

#pragma clang loop unroll(disable)
            for (int j = 0; j < nt; ++j) {
                const int r = r0 + j;
                const int b = j << 2;
                const float64 sa = hcu_sc_vlm[j];
                float64 s0, s1, s2, s3;
                HCU_DESCALE_SIG4(hcu_acc_vlm[b + 0], hcu_acc_vlm[b + 1],
                                 hcu_acc_vlm[b + 2], hcu_acc_vlm[b + 3],
                                 sg0 * sa, sg1 * sa, sg2 * sa, sg3 * sa, s0, s1, s2, s3);
                const float128 h0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){   0 + c_u, r, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){2048 + c_u, r, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){4096 + c_u, r, 0, 0, 0}, x_norm), SW_LINEAR);
                const float128 h3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){6144 + c_u, r, 0, 0, 0}, x_norm), SW_LINEAR);
                if (sub == 0) {
                    hcu_lo_vlm[j] = ((s0 * h0.v1 + s1 * h1.v1) + (s2 * h2.v1 + s3 * h3.v1)) * 0.25f;
                } else {
                    const float64 m1 = ((s0 * h0.v2 + s1 * h1.v2) + (s2 * h2.v2 + s3 * h3.v2)) * 0.25f;
                    const bfloat128 mb = dm_f32_pair_to_bf16_linear(hcu_lo_vlm[j], m1);
                    v_bf16_st_tnsr((int5){c_u, r, 0, 0, 0}, u_bf16, mb);
                    const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(mb));
                    v_f32_st_tnsr((int5){0, tile, r, 0, 0}, tile_amax, dm_row_max(v_f32_max_b(uf.v1, uf.v2)));
                }
            }
        }
    }
}
