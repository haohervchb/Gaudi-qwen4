// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   4-Row Lockstep Batched D=256 Online FlashGQA PV Accumulate + Finalize + Permuted Scatter + Sigmoid Gate
//   (`opt_pf_v5_qsa_ug_pv.o`).
//
// Upgrades over `opt_qsa_ug_pv_v2.o`:
//   - Supports ALL group sizes G in {1, 2, 4, 8, 16, 32} (`M = 8*G in {8, 16, 32, 64, 128, 256}`)!
//   - Supports arbitrary query permutation `perm_idx[T_chunk]` (`flags & 2`), reading Gate & scattering
//     finalized BF16 output directly back to original unpermuted token positions with ZERO extra pass!
//   - Uses 8-way interleaved `DM_F32_QUAD_TO_BF16_LINEAR` + 10-op BF16 `V5PV_SIGMOID4_BF16_FAST`!
//
// Tensors (8, dim 0 fastest):
//   0 work_meta I32  [B_grp * 4, n_work]
//   1 pv_in     F32  [256, rows_tot]
//   2 o_acc     F32  [256, rows_tot]
//   3 alpha_in  F32  [64, rows_tot / 4]
//   4 invl_in   F32  [64, rows_tot / 4]
//   5 qkvg      BF16 [9216, T_chunk]
//   6 out_bf16  BF16 [4096, T_chunk]
//   7 perm_idx  I32  [T_chunk]          (unread if !(flags & 2))
// Scalar SRFs (3):
//   S0 int w_idx
//   S1 int M      (8, 16, 32, 64, 128, or 256)
//   S2 int flags  (bit 0: apply_gate; bit 1: use_perm)
// Index space: dim 1 = g in [0 .. rows_tot / 4) -> add_tpc(..., rows_tot / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5PV_SIGMOID4_BF16_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                   \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                             \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                                \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                    \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                                \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                                    \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                                    \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                                    \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                                    \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;               \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;               \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;               \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;               \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                      \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                      \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                      \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                      \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                                  \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                                  \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                                  \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                                  \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                      \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                      \
    (o0) = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                     \
    (o1) = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                     \
    (o2) = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                     \
    (o3) = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                     \
} while (0)

static inline int v5pv_m_shift(int M) {
    if (M == 8)   return 3;
    if (M == 16)  return 4;
    if (M == 32)  return 5;
    if (M == 64)  return 6;
    if (M == 128) return 7;
    return 8;
}

void main(tensor work_meta, tensor pv_in, tensor o_acc, tensor alpha_in, tensor invl_in,
          tensor qkvg, tensor out_bf16, tensor perm_idx, int w_idx, int M, int flags) {
    // MME writes `pv_in` in SRAM and dynamic TPC grid scheduling reassigns cores across waves;
    // invalidate L0D unconditionally every wave so `pv_in`/`o_acc`/`alpha_in`/`invl_in` are never stale.
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_gate = flags & 1;
    const int use_perm   = (flags >> 1) & 1;
    const int M_mask     = M - 1;
    const int M_shift    = v5pv_m_shift(M);
    const int G          = M >> 3;
    const int T_chunk    = get_dim_size(out_bf16, 1);

    const uchar256 b_l0 = (unsigned char)0x80u;
    const uchar256 b_l1 = (unsigned char)0x81u;
    const uchar256 b_l2 = (unsigned char)0x82u;
    const uchar256 b_l3 = (unsigned char)0x83u;

    int last_s = -1;
    int gid = 0, is_first = 0, is_last = 0;

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        const int bi = r0 >> M_shift;
        const int s  = bi >> 1;
        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            const int sf = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta));
            is_first = sf & 1;
            is_last  = (sf >> 1) & 1;
        }

        if (!is_last) {
            if (is_first) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const float64 p0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 p1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 p2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 p3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 q0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 q1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 q2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 q3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    v_f32_st_tnsr((int5){  0, ra, 0, 0, 0}, o_acc, p0);
                    v_f32_st_tnsr((int5){ 64, ra, 0, 0, 0}, o_acc, p1);
                    v_f32_st_tnsr((int5){128, ra, 0, 0, 0}, o_acc, p2);
                    v_f32_st_tnsr((int5){192, ra, 0, 0, 0}, o_acc, p3);
                    v_f32_st_tnsr((int5){  0, rb, 0, 0, 0}, o_acc, q0);
                    v_f32_st_tnsr((int5){ 64, rb, 0, 0, 0}, o_acc, q1);
                    v_f32_st_tnsr((int5){128, rb, 0, 0, 0}, o_acc, q2);
                    v_f32_st_tnsr((int5){192, rb, 0, 0, 0}, o_acc, q3);
                }
            } else {
                const float64 al_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, alpha_in);
                const float64 al_arr[4] = {
                    v_f32_shuffle_b(al_vec, b_l0, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l1, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l2, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l3, 0, al_vec),
                };
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const float64 va = al_arr[k], vb = al_arr[k + 1];
                    const float64 p0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 p1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 p2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 p3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 a0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, o_acc);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, o_acc);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc);
                    const float64 q0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 q1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 q2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 q3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    const float64 b0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, o_acc);
                    const float64 b1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, o_acc);
                    const float64 b2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc);
                    const float64 b3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc);
                    v_f32_st_tnsr((int5){  0, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a0, va, p0));
                    v_f32_st_tnsr((int5){ 64, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a1, va, p1));
                    v_f32_st_tnsr((int5){128, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a2, va, p2));
                    v_f32_st_tnsr((int5){192, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a3, va, p3));
                    v_f32_st_tnsr((int5){  0, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b0, vb, q0));
                    v_f32_st_tnsr((int5){ 64, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b1, vb, q1));
                    v_f32_st_tnsr((int5){128, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b2, vb, q2));
                    v_f32_st_tnsr((int5){192, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b3, vb, q3));
                }
            }
        } else {
            const int r_loc0 = r0 & M_mask;
            const int tok_log = gid * G + (r_loc0 >> 3);
            if ((unsigned int)tok_log < (unsigned int)T_chunk) {
                const int tok = use_perm
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){tok_log, 0, 0, 0, 0}, perm_idx))
                    : tok_log;
                const int kh = bi & 1;
                const float64 invl_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, invl_in);
                const float64 al_vec   = is_first ? (float64)0.0f : v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, alpha_in);
                const float64 invl_arr[4] = {
                    v_f32_shuffle_b(invl_vec, b_l0, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l1, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l2, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l3, 0, invl_vec),
                };
                const float64 al_arr[4] = {
                    v_f32_shuffle_b(al_vec, b_l0, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l1, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l2, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l3, 0, al_vec),
                };
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const int cola = (kh << 11) + (((r_loc0 + k + 0) & 7) << 8);
                    const int colb = (kh << 11) + (((r_loc0 + k + 1) & 7) << 8);
                    const float64 pa0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 pa1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 pa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 pa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 pb0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 pb1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 pb2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 pb3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    float64 oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3;
                    if (is_first) {
                        oa0 = pa0; oa1 = pa1; oa2 = pa2; oa3 = pa3;
                        ob0 = pb0; ob1 = pb1; ob2 = pb2; ob3 = pb3;
                    } else {
                        const float64 ala = al_arr[k + 0], alb = al_arr[k + 1];
                        oa0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, o_acc), ala, pa0);
                        oa1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, o_acc), ala, pa1);
                        oa2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc), ala, pa2);
                        oa3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc), ala, pa3);
                        ob0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, o_acc), alb, pb0);
                        ob1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, o_acc), alb, pb1);
                        ob2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc), alb, pb2);
                        ob3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc), alb, pb3);
                    }
                    const float64 ila = invl_arr[k + 0], ilb = invl_arr[k + 1];
                    oa0 *= ila; oa1 *= ila; oa2 *= ila; oa3 *= ila;
                    ob0 *= ilb; ob1 *= ilb; ob2 *= ilb; ob3 *= ilb;
                    bfloat128 ba0, ba1, bb0, bb1;
                    DM_F32_QUAD_TO_BF16_LINEAR(oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, ba0, ba1, bb0, bb1);
                    if (apply_gate) {
                        const bfloat128 ga0 = v_bf16_ld_tnsr_b((int5){5120 + cola +   0, tok, 0, 0, 0}, qkvg);
                        const bfloat128 ga1 = v_bf16_ld_tnsr_b((int5){5120 + cola + 128, tok, 0, 0, 0}, qkvg);
                        const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){5120 + colb +   0, tok, 0, 0, 0}, qkvg);
                        const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){5120 + colb + 128, tok, 0, 0, 0}, qkvg);
                        bfloat128 sga0, sga1, sgb0, sgb1;
                        V5PV_SIGMOID4_BF16_FAST(ga0, ga1, gb0, gb1, sga0, sga1, sgb0, sgb1);
                        ba0 = v_bf16_mul_b(ba0, sga0);
                        ba1 = v_bf16_mul_b(ba1, sga1);
                        bb0 = v_bf16_mul_b(bb0, sgb0);
                        bb1 = v_bf16_mul_b(bb1, sgb1);
                    }
                    v_bf16_st_tnsr((int5){cola +   0, tok, 0, 0, 0}, out_bf16, ba0);
                    v_bf16_st_tnsr((int5){cola + 128, tok, 0, 0, 0}, out_bf16, ba1);
                    v_bf16_st_tnsr((int5){colb +   0, tok, 0, 0, 0}, out_bf16, bb0);
                    v_bf16_st_tnsr((int5){colb + 128, tok, 0, 0, 0}, out_bf16, bb1);
                }
            }
        }
    }
}
