// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A1 (v2): Interleaved GDN Mode-2 RMSNorm + Sigmoid(Z) + 4-Row Parallel FP8 Quant (`opt_pf_v4_gdn_out_m2_f8.o`)!
//   - Same zero-stall interleaved RMSNorm+Sigmoid pipeline as `opt_pf_gdn_out_m2.c`
//   - 4-row parallel row-max + 2-NR scale + FP8 E4M3-143 quant in 32 KiB VLM (`o4_vlm[128]`), ZERO serial stalls!
//   - Zero-branch inner loop for FP8-only mode (`write_bf16=0`, `param1=27` for c128 or `19` for c64)!
//   - ABI: 100% compatible with `opt_pf_gdn_out_m2.c` / `opt_pf_gdn_wy_post.c` Mode 2!
//     param1 bits: 0=apply_scale, 1=do_fp8, 3=is_c128, 4=skip_bf16
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 po_vlm[4];      //  1 KiB VLM: pipelined (o * nw_bf)
__local__ bfloat128 z_ws_vlm[32];   //  8 KiB VLM: preloaded BF16 w_s_int[8192..12287]
__local__ bfloat128 o4_vlm[128];    // 32 KiB VLM: 4 rows x 32 heads for 4-row parallel FP8 quant!

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define PACK_SQ4(O0, O1, O2, O3, S4_OUT) do {                                                    \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _q0 = v_bf16_mac_acc32_b((O0), (O0), _zf);                                    \
    const float128 _q1 = v_bf16_mac_acc32_b((O1), (O1), _zf);                                    \
    const float128 _q2 = v_bf16_mac_acc32_b((O2), (O2), _zf);                                    \
    const float128 _q3 = v_bf16_mac_acc32_b((O3), (O3), _zf);                                    \
    float64 _s0 = _q0.v1 + _q0.v2, _s1 = _q1.v1 + _q1.v2;                                        \
    float64 _s2 = _q2.v1 + _q2.v2, _s3 = _q3.v1 + _q3.v2;                                        \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t3);             \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t3);             \
    float64 _s4 = _s0;                                                                           \
    _s4 = v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), _s4);         \
    _s4 = v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), _s4);         \
    _s4 = v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), _s4);         \
    (S4_OUT) = _s4;                                                                              \
} while (0)

#define SIGMOID4_INTERLEAVED_RMS_TAIL(x0, x1, x2, x3, SG0, SG1, SG2, SG3, S4_IN, C4, C2, C1, INV_D, EPS, R0, R1, R2, R3) do { \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                          \
    float64 _s4 = (S4_IN), _t4 = 0.0f;                                                           \
    _s4 += v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t4);                                \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    _s4 += v_f32_shuffle_b(_s4, (C4), 0, _t4);                                                   \
    bfloat128 _m0 = v_bf16_mul_b(_z0, _cm128), _m1 = v_bf16_mul_b(_z1, _cm128);                  \
    bfloat128 _m2 = v_bf16_mul_b(_z2, _cm128), _m3 = v_bf16_mul_b(_z3, _cm128);                  \
    _s4 += v_f32_shuffle_b(_s4, (C2), 0, _t4);                                                   \
    short128 _e0 = v_convert_bf16_to_i16_b(_m0, SW_RHNE) + _cbias;                               \
    short128 _e1 = v_convert_bf16_to_i16_b(_m1, SW_RHNE) + _cbias;                               \
    short128 _e2 = v_convert_bf16_to_i16_b(_m2, SW_RHNE) + _cbias;                               \
    short128 _e3 = v_convert_bf16_to_i16_b(_m3, SW_RHNE) + _cbias;                               \
    _s4 += v_f32_shuffle_b(_s4, (C1), 0, _t4);                                                   \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    const float64 _v4 = _s4 * (INV_D) + (EPS);                                                   \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    float64 _g4 = as_float64((int64)0x5f375a86 - (as_int64(_v4) >> 1));                          \
    const float64 _h4 = _v4 * 0.5f;                                                              \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    const float64 _g2 = _g4 * _g4;                                                               \
    bfloat128 _q0 = v_bf16_mac_b(_d0, _r0, _c2, SW_NEG), _q1 = v_bf16_mac_b(_d1, _r1, _c2, SW_NEG); \
    bfloat128 _q2 = v_bf16_mac_b(_d2, _r2, _c2, SW_NEG), _q3 = v_bf16_mac_b(_d3, _r3, _c2, SW_NEG); \
    _g4 = _g4 * v_f32_mac_b(_h4, _g2, (float64)1.5f, SW_NEG);                                    \
    (SG0) = v_bf16_mul_b(_r0, _q0); (SG1) = v_bf16_mul_b(_r1, _q1);                              \
    (SG2) = v_bf16_mul_b(_r2, _q2); (SG3) = v_bf16_mul_b(_r3, _q3);                              \
    const float64 _pk = pack_bf16_pairs(_g4);                                                    \
    (R0) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _pk));\
    (R1) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _pk));\
    (R2) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _pk));\
    (R3) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _pk));\
} while (0)

static inline void emit_gn_f8_buf(tensor t7, int tok, int buf_off, bfloat128 inv_bf,
                                  bfloat128 c_n240, bfloat128 c_p240) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 8; ++k) {
        const int b = buf_off + (k << 2);
        const bfloat128 s0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o4_vlm[b + 0], inv_bf), c_n240), c_p240);
        const bfloat128 s1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o4_vlm[b + 1], inv_bf), c_n240), c_p240);
        const bfloat128 s2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o4_vlm[b + 2], inv_bf), c_n240), c_p240);
        const bfloat128 s3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o4_vlm[b + 3], inv_bf), c_n240), c_p240);
        minifloat256 q0, q1;
        DM_BF16_QUAD_TO_F8_256(s0, s1, s2, s3, q0, q1);
        v_f8_st_tnsr((int5){(k << 9) +   0, tok, 0, 0, 0}, t7, q4_clear_neg0_f8(q0));
        v_f8_st_tnsr((int5){(k << 9) + 256, tok, 0, 0, 0}, t7, q4_clear_neg0_f8(q1));
    }
}

static inline bfloat128 compute_gdn_out_row_f8only(tensor t0, tensor t1, tensor t2, tensor t4,
                                                   int tok, int buf_off, int apply_scale, int is_c128,
                                                   bfloat128 nw_bf, float inv_d, float eps,
                                                   uchar256 shf_c4, uchar256 shf_c2, uchar256 shf_c1) {
    const int ci = is_c128 ? (tok >> 7) : (tok >> 6);
    const int l  = is_c128 ? (tok & 127) : (tok & 63);
    const bfloat128 xs_bf = apply_scale
        ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, t4))
        : (bfloat128)1.0f;

    bfloat128 amax_a = (bfloat128)0.0f, amax_b = (bfloat128)0.0f;
    bfloat128 za0 = v_bf16_ld_tnsr_b((int5){8192 +   0, tok, 0, 0, 0}, t2);
    bfloat128 za1 = v_bf16_ld_tnsr_b((int5){8192 + 128, tok, 0, 0, 0}, t2);
    bfloat128 za2 = v_bf16_ld_tnsr_b((int5){8192 + 256, tok, 0, 0, 0}, t2);
    bfloat128 za3 = v_bf16_ld_tnsr_b((int5){8192 + 384, tok, 0, 0, 0}, t2);

    #define M2F8_ONE(HV_CUR, Z0, Z1, Z2, Z3) do {                                                  \
        const int _m0 = (ci << 5) + (HV_CUR);                                                      \
        const bfloat128 _o0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, _m0 + 0, 0, 0}, t0),      \
                                           v_bf16_ld_tnsr_b((int5){0, l, _m0 + 0, 0, 0}, t1));     \
        const bfloat128 _o1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, _m0 + 1, 0, 0}, t0),      \
                                           v_bf16_ld_tnsr_b((int5){0, l, _m0 + 1, 0, 0}, t1));     \
        const bfloat128 _o2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, _m0 + 2, 0, 0}, t0),      \
                                           v_bf16_ld_tnsr_b((int5){0, l, _m0 + 2, 0, 0}, t1));     \
        const bfloat128 _o3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, _m0 + 3, 0, 0}, t0),      \
                                           v_bf16_ld_tnsr_b((int5){0, l, _m0 + 3, 0, 0}, t1));     \
        po_vlm[0] = v_bf16_mul_b(_o0, nw_bf); po_vlm[1] = v_bf16_mul_b(_o1, nw_bf);                \
        po_vlm[2] = v_bf16_mul_b(_o2, nw_bf); po_vlm[3] = v_bf16_mul_b(_o3, nw_bf);                \
        float64 _ms4;                                                                              \
        PACK_SQ4(_o0, _o1, _o2, _o3, _ms4);                                                        \
        const bfloat128 _sz0 = v_bf16_mul_b((Z0), v_bf16_mul_b(z_ws_vlm[(HV_CUR) + 0], xs_bf));    \
        const bfloat128 _sz1 = v_bf16_mul_b((Z1), v_bf16_mul_b(z_ws_vlm[(HV_CUR) + 1], xs_bf));    \
        const bfloat128 _sz2 = v_bf16_mul_b((Z2), v_bf16_mul_b(z_ws_vlm[(HV_CUR) + 2], xs_bf));    \
        const bfloat128 _sz3 = v_bf16_mul_b((Z3), v_bf16_mul_b(z_ws_vlm[(HV_CUR) + 3], xs_bf));    \
        bfloat128 _sg0, _sg1, _sg2, _sg3, _mr0, _mr1, _mr2, _mr3;                                  \
        SIGMOID4_INTERLEAVED_RMS_TAIL(_sz0, _sz1, _sz2, _sz3, _sg0, _sg1, _sg2, _sg3,              \
                                      _ms4, shf_c4, shf_c2, shf_c1, inv_d, eps, _mr0, _mr1, _mr2, _mr3);\
        const bfloat128 _g0 = v_bf16_mul_b(po_vlm[0], v_bf16_mul_b(_mr0, _sg0));                   \
        const bfloat128 _g1 = v_bf16_mul_b(po_vlm[1], v_bf16_mul_b(_mr1, _sg1));                   \
        const bfloat128 _g2 = v_bf16_mul_b(po_vlm[2], v_bf16_mul_b(_mr2, _sg2));                   \
        const bfloat128 _g3 = v_bf16_mul_b(po_vlm[3], v_bf16_mul_b(_mr3, _sg3));                   \
        o4_vlm[buf_off + (HV_CUR) + 0] = _g0; o4_vlm[buf_off + (HV_CUR) + 1] = _g1;                \
        o4_vlm[buf_off + (HV_CUR) + 2] = _g2; o4_vlm[buf_off + (HV_CUR) + 3] = _g3;                \
        amax_a = v_bf16_max_b(amax_a, v_bf16_max_b(v_bf16_abs_b(_g0), v_bf16_abs_b(_g1)));         \
        amax_b = v_bf16_max_b(amax_b, v_bf16_max_b(v_bf16_abs_b(_g2), v_bf16_abs_b(_g3)));         \
    } while (0)

    #pragma clang loop unroll(disable)
    for (int hv = 0; hv < 32; hv += 8) {
        const int zc1 = 8192 + ((hv + 4) << 7);
        const bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){zc1 +   0, tok, 0, 0, 0}, t2);
        const bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){zc1 + 128, tok, 0, 0, 0}, t2);
        const bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){zc1 + 256, tok, 0, 0, 0}, t2);
        const bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){zc1 + 384, tok, 0, 0, 0}, t2);
        M2F8_ONE(hv, za0, za1, za2, za3);
        const int zc2 = 8192 + (((hv < 24) ? (hv + 8) : 28) << 7);
        za0 = v_bf16_ld_tnsr_b((int5){zc2 +   0, tok, 0, 0, 0}, t2);
        za1 = v_bf16_ld_tnsr_b((int5){zc2 + 128, tok, 0, 0, 0}, t2);
        za2 = v_bf16_ld_tnsr_b((int5){zc2 + 256, tok, 0, 0, 0}, t2);
        za3 = v_bf16_ld_tnsr_b((int5){zc2 + 384, tok, 0, 0, 0}, t2);
        M2F8_ONE(hv + 4, zb0, zb1, zb2, zb3);
    }
    #undef M2F8_ONE
    return v_bf16_max_b(amax_a, amax_b);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8,
          int mode, int param1, int param2, float eps) {
    (void)mode; (void)param2;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_scale = param1 & 1;
    const int do_fp8      = (param1 >> 1) & 1;
    const int is_c128     = (param1 >> 3) & 1;
    const int write_bf16  = ((param1 >> 4) & 1) == 0;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);
    const float64_pair_t nw_eo = dm_deinterleave_f32_128(
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, t3),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, t3), shuf_eo, pick_hi);
    const bfloat128 nw_bf = v_convert_f32_to_bf16_all_b(nw_eo);
    const float inv_d = 1.0f / 128.0f;

    if (apply_scale) {
        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; ++hv) {
            const int zc = 8192 + (hv << 7);
            const float64_pair_t sp = {
                v_f32_ld_tnsr_b((int5){zc,      0, 0, 0, 0}, t5),
                v_f32_ld_tnsr_b((int5){zc + 64, 0, 0, 0, 0}, t5)
            };
            z_ws_vlm[hv] = v_convert_f32_to_bf16_all_b(sp);
        }
        #pragma clang loop unroll(disable)
        for (int tok = start[1]; tok < end[1]; tok += 16) {
            prefetch((__global__ void*)gen_addr((int5){0, tok, 0, 0, 0}, t4));
        }
    } else {
        const bfloat128 one_bf = (bfloat128)1.0f;
        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; ++hv) z_ws_vlm[hv] = one_bf;
    }

    const bfloat128 c_n240 = (bfloat128)(-240.0f), c_p240 = (bfloat128)240.0f;
    int tok = start[1];
    #pragma clang loop unroll(disable)
    for (; tok + 3 < end[1]; tok += 4) {
        bfloat128 ma[4];
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 4; ++j) {
            ma[j] = compute_gdn_out_row_f8only(t0, t1, t2, t4, tok + j, j << 5, apply_scale, is_c128, nw_bf, inv_d, eps, shf_c4, shf_c2, shf_c1);
            if (write_bf16) {
                const int b = j << 5;
                #pragma clang loop unroll(disable)
                for (int hv = 0; hv < 32; hv += 4) {
                    v_bf16_st_tnsr((int5){(hv + 0) << 7, tok + j, 0, 0, 0}, t6, o4_vlm[b + hv + 0]);
                    v_bf16_st_tnsr((int5){(hv + 1) << 7, tok + j, 0, 0, 0}, t6, o4_vlm[b + hv + 1]);
                    v_bf16_st_tnsr((int5){(hv + 2) << 7, tok + j, 0, 0, 0}, t6, o4_vlm[b + hv + 2]);
                    v_bf16_st_tnsr((int5){(hv + 3) << 7, tok + j, 0, 0, 0}, t6, o4_vlm[b + hv + 3]);
                }
            }
        }
        if (do_fp8) {
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(ma[0]);
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(ma[1]);
            const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(ma[2]);
            const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(ma[3]);
            float64 v0 = v_f32_max_b(p0.v1, p0.v2), v1 = v_f32_max_b(p1.v1, p1.v2);
            float64 v2 = v_f32_max_b(p2.v1, p2.v2), v3 = v_f32_max_b(p3.v1, p3.v2);
            float64 u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, u0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, u1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, u2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, u3));
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, u0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, u1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, u2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, u3));
            v0 = v_f32_max_b(v0, v_f32_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, u0));
            v1 = v_f32_max_b(v1, v_f32_mov_group_b(v1, DM_ALL_MASK, DM_SWAP_GRP, u1));
            v2 = v_f32_max_b(v2, v_f32_mov_group_b(v2, DM_ALL_MASK, DM_SWAP_GRP, u2));
            v3 = v_f32_max_b(v3, v_f32_mov_group_b(v3, DM_ALL_MASK, DM_SWAP_GRP, u3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c4, 0, u0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c4, 0, u1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c4, 0, u2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c4, 0, u3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c2, 0, u0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c2, 0, u1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c2, 0, u2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c2, 0, u3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c1, 0, u0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c1, 0, u1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c1, 0, u2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c1, 0, u3));
            const float64 inv240 = (float64)(1.0f / 240.0f);
            const float64 sc0 = v_f32_max_b(v0 * inv240, 1.0e-12f);
            const float64 sc1 = v_f32_max_b(v1 * inv240, 1.0e-12f);
            const float64 sc2 = v_f32_max_b(v2 * inv240, 1.0e-12f);
            const float64 sc3 = v_f32_max_b(v3 * inv240, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, tok + 0, 0, 0, 0}, t8, sc0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, tok + 1, 0, 0, 0}, t8, sc1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, tok + 2, 0, 0, 0}, t8, sc2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, tok + 3, 0, 0, 0}, t8, sc3, 0, 0);
            const int64 cmag = (int64)0x7eeeeeee;
            const float64 c2 = 2.0f;
            float64 iv0 = as_float64(cmag - as_int64(sc0)), iv1 = as_float64(cmag - as_int64(sc1));
            float64 iv2 = as_float64(cmag - as_int64(sc2)), iv3 = as_float64(cmag - as_int64(sc3));
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG); iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG); iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG); iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG); iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);
            const bfloat128 ib[4] = {
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv2, iv2}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv3, iv3}),
            };
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 4; ++j) {
                emit_gn_f8_buf(t7, tok + j, j << 5, ib[j], c_n240, c_p240);
            }
        }
    }
    #pragma clang loop unroll(disable)
    for (; tok < end[1]; ++tok) {
        const bfloat128 ma = compute_gdn_out_row_f8only(t0, t1, t2, t4, tok, 0, apply_scale, is_c128, nw_bf, inv_d, eps, shf_c4, shf_c2, shf_c1);
        if (write_bf16) {
            #pragma clang loop unroll(disable)
            for (int hv = 0; hv < 32; hv += 4) {
                v_bf16_st_tnsr((int5){(hv + 0) << 7, tok, 0, 0, 0}, t6, o4_vlm[hv + 0]);
                v_bf16_st_tnsr((int5){(hv + 1) << 7, tok, 0, 0, 0}, t6, o4_vlm[hv + 1]);
                v_bf16_st_tnsr((int5){(hv + 2) << 7, tok, 0, 0, 0}, t6, o4_vlm[hv + 2]);
                v_bf16_st_tnsr((int5){(hv + 3) << 7, tok, 0, 0, 0}, t6, o4_vlm[hv + 3]);
            }
        }
        if (do_fp8) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(ma);
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale_2nr(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, tok, 0, 0, 0}, t8, sc_p.v1, 0, 0);
            emit_gn_f8_buf(t7, tok, 0, v_convert_f32_to_bf16_all_b((float64_pair_t){sc_p.v2, sc_p.v2}), c_n240, c_p240);
        }
    }
}
