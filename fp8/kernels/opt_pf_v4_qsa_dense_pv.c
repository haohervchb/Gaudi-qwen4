// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   4-Row Lockstep Dense/Bitm2B D=256 Online FlashGQA PV Accumulate + Finalize + Fast BF16 Sigmoid Gate
//   (`opt_pf_v4_qsa_dense_pv.o`).
//
// Upgrades over `opt_qsa_pf_pv.o`:
//   - Consumes packed [64, Q_rows/4] F32 `alpha_in`/`invl_in` (non-cached vector load -> ZERO cache_inv!).
//   - 2-row overlapped SRAM loads & stores + 10-op BF16 SIGMOID4_FAST (~3x faster than F32 sigmoid!).
//
// Tensors (6, dim 0 fastest):
//   0 pv_in     F32  [256, Rows]      partial PV tile from MME (in SRAM bank b)
//   1 o_acc     F32  [256, Rows]      running FP32 accumulator (in SRAM oacc)
//   2 alpha_in  F32  [64, Rows / 4]   packed 4-row repeated lanes [r0,r1,r2,r3,...]
//   3 invl_in   F32  [64, Rows / 4]   packed 4-row repeated lanes [r0,r1,r2,r3,...]
//   4 qkvg      BF16 [9216, T_full]   Gate at [5120..9215, tok] (unread if !(flags & 4))
//   5 out_bf16  BF16 [4096, T_full]   finalized BF16 output [16 * 256, T_full] (written iff is_last)
// Scalar SRFs (3):
//   S0 int tok_base
//   S1 int rows_per_kv
//   S2 int flags       (bit 0: is_first; bit 1: is_last; bit 2: apply_gate; bit 3: kh_offset)
// Index space: dim 1 = g in [0 .. Rows / 4) -> add_tpc(..., Rows / 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V4PV_SIGMOID4_BF16_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                   \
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

void main(tensor pv_in, tensor o_acc, tensor alpha_in, tensor invl_in, tensor qkvg, tensor out_bf16,
          int tok_base, int rows_per_kv, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_first   = flags & 1;
    const int is_last    = (flags >> 1) & 1;
    const int apply_gate = (flags >> 2) & 1;
    const int kh_offset  = (flags >> 3) & 1;

    const uchar256 b_l0 = (unsigned char)0x80u;
    const uchar256 b_l1 = (unsigned char)0x81u;
    const uchar256 b_l2 = (unsigned char)0x82u;
    const uchar256 b_l3 = (unsigned char)0x83u;

    if (!is_last) {
        if (is_first) {
            #pragma clang loop unroll(disable)
            for (int g = start[1]; g < end[1]; ++g) {
                const int r0 = g << 2;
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
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int g = start[1]; g < end[1]; ++g) {
                const int r0 = g << 2;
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
        }
        return;
    }

    // Finalize 4 rows: normalize + optional fast BF16 sigmoid gate + store BF16 -> out_bf16
    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        int r_in_kv = r0;
        int col_kh = (kh_offset != 0) ? 2048 : 0;
        if (r0 >= rows_per_kv) {
            r_in_kv = r0 - rows_per_kv;
            col_kh = 2048;
        }
        const int tok = tok_base + (r_in_kv >> 3);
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
            const int cola = col_kh + (((r_in_kv + k + 0) & 7) << 8);
            const int colb = col_kh + (((r_in_kv + k + 1) & 7) << 8);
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
                const float64 ala = al_arr[k], alb = al_arr[k + 1];
                const float64 aa0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, o_acc);
                const float64 aa1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, o_acc);
                const float64 aa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc);
                const float64 aa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc);
                const float64 ab0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, o_acc);
                const float64 ab1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, o_acc);
                const float64 ab2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc);
                const float64 ab3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc);
                oa0 = v_f32_mac_b(aa0, ala, pa0);
                oa1 = v_f32_mac_b(aa1, ala, pa1);
                oa2 = v_f32_mac_b(aa2, ala, pa2);
                oa3 = v_f32_mac_b(aa3, ala, pa3);
                ob0 = v_f32_mac_b(ab0, alb, pb0);
                ob1 = v_f32_mac_b(ab1, alb, pb1);
                ob2 = v_f32_mac_b(ab2, alb, pb2);
                ob3 = v_f32_mac_b(ab3, alb, pb3);
            }
            const float64 ila = invl_arr[k], ilb = invl_arr[k + 1];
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
                V4PV_SIGMOID4_BF16_FAST(ga0, ga1, gb0, gb1, sga0, sga1, sgb0, sgb1);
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
