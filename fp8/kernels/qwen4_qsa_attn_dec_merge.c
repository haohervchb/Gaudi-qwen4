// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 FlashGQA Decode — Split-K Exact LSE Merge + Fused Sigmoid Gate + Optional FP8 Quant (< 14 KiB!).
//
// Merges `n_splits` partials from `qwen4_qsa_attn_dec_split` (`part_o/part_m/part_l`), applies fused `sigmoid(gate)`
// from `qkvg[5120..9215, r]`, writes `o_bf16 BF16 [4096, T]`, and optionally quantizes per-row FP8 E4M3-143
// (`o_f8 F8 [4096, T]`, `os_f32 F32 [1, T]`)!
//
// Grid modes:
//   - If `do_fp8 == 0`: dim 1 = `rk in [0 .. 2*T)` (`r = rk >> 1, kh = rk & 1`) -> 2x parallelism across 24 TPCs!
//   - If `do_fp8 == 1`: dim 1 = `r  in [0 .. T)`   (1 TPC owns both KV heads `kh=0,1` for exact 4096-elem row amax!)
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0 part_o    F32  [256, 8, n_splits, 2*T]
//   1 part_m    F32  [8, n_splits, 2*T]
//   2 part_l    F32  [8, n_splits, 2*T]
//   3 qkvg      BF16 [9216, T]
//   4 o_bf16    BF16 [4096, T]
//   5 o_f8      F8   [4096, T]      (written iff flags & 2)
//   6 os_f32    F32  [1, T]         (written iff flags & 2)
// Scalar SRFs (2):
//   S0 int n_splits
//   S1 int flags  (bit 0: apply_gate; bit 1: do_fp8)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64   qm_oe[2][8];    // 4 KiB
__local__ float64   qm_oo[2][8];    // 4 KiB
__local__ bfloat128 qm_bf[32];      // 8 KiB (all 16 heads x 256 BF16 for exact row FP8 quant)

#define QM_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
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

#define QM_SIGMOID4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                                \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                                \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                                \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                                \
    float64 ex0_, ex1_, ex2_, ex3_;                                                                    \
    QM_EXP2_4(zc0_ * -1.4426950408889634f, zc1_ * -1.4426950408889634f,                                \
              zc2_ * -1.4426950408889634f, zc3_ * -1.4426950408889634f,                                \
              ex0_, ex1_, ex2_, ex3_);                                                                 \
    const float64 d0_ = 1.0f + ex0_, d1_ = 1.0f + ex1_, d2_ = 1.0f + ex2_, d3_ = 1.0f + ex3_;          \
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

static inline float64 qm_merge_kv_head(
    int r, int kh, int sp_cnt, int apply_gate, int do_fp8,
    tensor part_o, tensor part_m, tensor part_l, tensor qkvg, tensor o_bf16)
{
    const int rk = (r << 1) | kh;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    float64 mv[8], lv[8];
#pragma nounroll
    for (int g = 0; g < 8; ++g) {
        mv[g] = neg_m;
        lv[g] = z0;
        qm_oe[0][g] = z0; qm_oo[0][g] = z0;
        qm_oe[1][g] = z0; qm_oo[1][g] = z0;
    }
#pragma nounroll
    for (int sp = 0; sp < sp_cnt; ++sp) {
        const float64 pm0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, sp, rk, 0, 0}, part_m));
        const float64 pm1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){1, sp, rk, 0, 0}, part_m));
        const float64 pm2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){2, sp, rk, 0, 0}, part_m));
        const float64 pm3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, sp, rk, 0, 0}, part_m));
        const float64 pm4 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){4, sp, rk, 0, 0}, part_m));
        const float64 pm5 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){5, sp, rk, 0, 0}, part_m));
        const float64 pm6 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){6, sp, rk, 0, 0}, part_m));
        const float64 pm7 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){7, sp, rk, 0, 0}, part_m));

        const float64 pl0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, sp, rk, 0, 0}, part_l));
        const float64 pl1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){1, sp, rk, 0, 0}, part_l));
        const float64 pl2 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){2, sp, rk, 0, 0}, part_l));
        const float64 pl3 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){3, sp, rk, 0, 0}, part_l));
        const float64 pl4 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){4, sp, rk, 0, 0}, part_l));
        const float64 pl5 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){5, sp, rk, 0, 0}, part_l));
        const float64 pl6 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){6, sp, rk, 0, 0}, part_l));
        const float64 pl7 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){7, sp, rk, 0, 0}, part_l));

        const float64 nm0 = v_f32_max_b(mv[0], pm0), nm1 = v_f32_max_b(mv[1], pm1);
        const float64 nm2 = v_f32_max_b(mv[2], pm2), nm3 = v_f32_max_b(mv[3], pm3);
        const float64 nm4 = v_f32_max_b(mv[4], pm4), nm5 = v_f32_max_b(mv[5], pm5);
        const float64 nm6 = v_f32_max_b(mv[6], pm6), nm7 = v_f32_max_b(mv[7], pm7);

        float64 a0, a1, a2, a3, b0, b1, b2, b3;
        QM_EXP2_4(mv[0] - nm0, mv[1] - nm1, mv[2] - nm2, mv[3] - nm3, a0, a1, a2, a3);
        QM_EXP2_4(pm0   - nm0, pm1   - nm1, pm2   - nm2, pm3   - nm3, b0, b1, b2, b3);
        float64 a4, a5, a6, a7, b4, b5, b6, b7;
        QM_EXP2_4(mv[4] - nm4, mv[5] - nm5, mv[6] - nm6, mv[7] - nm7, a4, a5, a6, a7);
        QM_EXP2_4(pm4   - nm4, pm5   - nm5, pm6   - nm6, pm7   - nm7, b4, b5, b6, b7);

        const float64 av[8]  = {a0, a1, a2, a3, a4, a5, a6, a7};
        const float64 bv[8]  = {b0, b1, b2, b3, b4, b5, b6, b7};
        const float64 nmv[8] = {nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7};
        const float64 plv[8] = {pl0, pl1, pl2, pl3, pl4, pl5, pl6, pl7};
#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const float64 p0e = v_f32_ld_tnsr_b((int5){  0, g, sp, rk, 0}, part_o);
            const float64 p0o = v_f32_ld_tnsr_b((int5){ 64, g, sp, rk, 0}, part_o);
            const float64 p1e = v_f32_ld_tnsr_b((int5){128, g, sp, rk, 0}, part_o);
            const float64 p1o = v_f32_ld_tnsr_b((int5){192, g, sp, rk, 0}, part_o);
            qm_oe[0][g] = v_f32_mac_b(bv[g], p0e, qm_oe[0][g] * av[g]);
            qm_oo[0][g] = v_f32_mac_b(bv[g], p0o, qm_oo[0][g] * av[g]);
            qm_oe[1][g] = v_f32_mac_b(bv[g], p1e, qm_oe[1][g] * av[g]);
            qm_oo[1][g] = v_f32_mac_b(bv[g], p1o, qm_oo[1][g] * av[g]);
            lv[g] = v_f32_mac_b(bv[g], plv[g], lv[g] * av[g]);
            mv[g] = nmv[g];
        }
    }

    float64 amax = 0.0f;
#pragma nounroll
    for (int g = 0; g < 8; ++g) {
        const float64 il = dm_rcp(v_f32_max_b(lv[g], 1.0e-30f));
        float64 ae0 = qm_oe[0][g] * il;
        float64 ao0 = qm_oo[0][g] * il;
        float64 ae1 = qm_oe[1][g] * il;
        float64 ao1 = qm_oo[1][g] * il;
        const int h = (kh << 3) + g;
        const int col = h << 8;
        if (apply_gate) {
            const float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){5120 + col,       r, 0, 0, 0}, qkvg));
            const float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){5120 + col + 128, r, 0, 0, 0}, qkvg));
            float64 sg0, sg1, sg2, sg3;
            QM_SIGMOID4_F32(gp0.v1, gp0.v2, gp1.v1, gp1.v2, sg0, sg1, sg2, sg3);
            ae0 *= sg0; ao0 *= sg1; ae1 *= sg2; ao1 *= sg3;
        }
        const bfloat128 b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){ae0, ao0});
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){ae1, ao1});
        v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, o_bf16, b0);
        v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, o_bf16, b1);
        if (do_fp8) {
            qm_bf[(h << 1) + 0] = b0;
            qm_bf[(h << 1) + 1] = b1;
            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
            amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
            amax = v_f32_max_b(amax, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
        }
    }
    return amax;
}

void main(tensor part_o, tensor part_m, tensor part_l, tensor qkvg,
          tensor o_bf16, tensor o_f8, tensor os_f32,
          int n_splits, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int sp_cnt = (n_splits > 1) ? n_splits : 1;
    const int apply_gate = flags & 1;
    const int do_fp8     = (flags >> 1) & 1;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r      = (do_fp8 != 0) ? item : (item >> 1);
        const int kh_beg = (do_fp8 != 0) ? 0    : (item & 1);
        const int kh_end = (do_fp8 != 0) ? 2    : (kh_beg + 1);
        float64 amax = 0.0f;
#pragma nounroll
        for (int kh = kh_beg; kh < kh_end; ++kh) {
            amax = v_f32_max_b(amax, qm_merge_kv_head(r, kh, sp_cnt, apply_gate, do_fp8,
                                                      part_o, part_m, part_l, qkvg, o_bf16));
        }
        if (do_fp8 != 0) {
            const float64_pair_t sc_p = dm_linear_scale(dm_row_max(amax), 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, os_f32, sc_p.v1, 0, 0);
#pragma nounroll
            for (int h = 0; h < 16; ++h) {
                const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(qm_bf[(h << 1) + 0]);
                const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(qm_bf[(h << 1) + 1]);
                v_f8_st_tnsr((int5){h << 8, r, 0, 0, 0}, o_f8,
                             dm_f32_interleaved_to_f8_256(q0.v1 * inv_s, q0.v2 * inv_s,
                                                          q1.v1 * inv_s, q1.v2 * inv_s));
            }
        }
    }
}
