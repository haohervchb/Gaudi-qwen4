// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   1-Step Pipelined, Interleaved RMSNorm-Tail + SW_NEG Sigmoid GDN Mode-2 (`opt_pf_gdn_out_m2.o`).
//   - Interleaves 100% of RMSNorm's serial rsqrt latency NOPs directly inside SIGMOID4_NEG!
//   - 2-way ping-pong HBM Z loads (zero register-copy mov stalls!) + <10 KiB .text!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 po_vlm[4];      // 1 KiB VLM: pipelined prev-step (o * nw_bf)
__local__ bfloat128 z_ws_vlm[32];   // 8 KiB VLM: preloaded BF16 w_s_int[8192..12287]
__local__ bfloat128 gn_out_vlm[32]; // 8 KiB VLM: per-token BF16 outputs for fused FP8 quant (param1 & 2)

static inline minifloat256 m2_clear_neg0_f8(minifloat256 q) {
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

// Interleaves ALL serial latency stalls of RMSNorm tail (mov_g, shf_c4/c2/c1, rsqrt + 1-NR)
// directly inside SW_NEG SIGMOID4 (ZERO NOPs!)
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

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8,
          int mode, int param1, int param2, float eps) {
    (void)mode; (void)param2;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_scale = param1 & 1;
    const int do_quant_f8 = (param1 >> 1) & 1;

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

    if (do_quant_f8) {
        // Fused GDN Mode-2 + Per-Token Dynamic FP8 Quant -> t7 (F8 [4096, T]) & t8 (F32 [1, T])!
        #pragma clang loop unroll(disable)
        for (int tok = start[1]; tok < end[1]; ++tok) {
            const int ci = tok >> 7;
            const int l  = tok & 127;
            const bfloat128 xs_bf = apply_scale
                ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, t4))
                : (bfloat128)1.0f;

            bfloat128 mb0 = (bfloat128)0.0f, mb1 = (bfloat128)0.0f;
            bfloat128 mb2 = (bfloat128)0.0f, mb3 = (bfloat128)0.0f;

            bfloat128 za0 = v_bf16_ld_tnsr_b((int5){8192 +   0, tok, 0, 0, 0}, t2);
            bfloat128 za1 = v_bf16_ld_tnsr_b((int5){8192 + 128, tok, 0, 0, 0}, t2);
            bfloat128 za2 = v_bf16_ld_tnsr_b((int5){8192 + 256, tok, 0, 0, 0}, t2);
            bfloat128 za3 = v_bf16_ld_tnsr_b((int5){8192 + 384, tok, 0, 0, 0}, t2);

            #define M2_ONE_F8(HV_CUR, Z0, Z1, Z2, Z3) do {                                                 \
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
                const bfloat128 _y0 = v_bf16_mul_b(po_vlm[0], v_bf16_mul_b(_mr0, _sg0));                   \
                const bfloat128 _y1 = v_bf16_mul_b(po_vlm[1], v_bf16_mul_b(_mr1, _sg1));                   \
                const bfloat128 _y2 = v_bf16_mul_b(po_vlm[2], v_bf16_mul_b(_mr2, _sg2));                   \
                const bfloat128 _y3 = v_bf16_mul_b(po_vlm[3], v_bf16_mul_b(_mr3, _sg3));                   \
                gn_out_vlm[(HV_CUR) + 0] = _y0; gn_out_vlm[(HV_CUR) + 1] = _y1;                            \
                gn_out_vlm[(HV_CUR) + 2] = _y2; gn_out_vlm[(HV_CUR) + 3] = _y3;                            \
                mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(_y0));                                                \
                mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(_y1));                                                \
                mb2 = v_bf16_max_b(mb2, v_bf16_abs_b(_y2));                                                \
                mb3 = v_bf16_max_b(mb3, v_bf16_abs_b(_y3));                                                \
            } while (0)

            #pragma clang loop unroll(disable)
            for (int hv = 0; hv < 32; hv += 8) {
                const int zc1 = 8192 + ((hv + 4) << 7);
                const bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){zc1 +   0, tok, 0, 0, 0}, t2);
                const bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){zc1 + 128, tok, 0, 0, 0}, t2);
                const bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){zc1 + 256, tok, 0, 0, 0}, t2);
                const bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){zc1 + 384, tok, 0, 0, 0}, t2);
                M2_ONE_F8(hv, za0, za1, za2, za3);
                const int zc2 = 8192 + (((hv < 24) ? (hv + 8) : 28) << 7);
                za0 = v_bf16_ld_tnsr_b((int5){zc2 +   0, tok, 0, 0, 0}, t2);
                za1 = v_bf16_ld_tnsr_b((int5){zc2 + 128, tok, 0, 0, 0}, t2);
                za2 = v_bf16_ld_tnsr_b((int5){zc2 + 256, tok, 0, 0, 0}, t2);
                za3 = v_bf16_ld_tnsr_b((int5){zc2 + 384, tok, 0, 0, 0}, t2);
                M2_ONE_F8(hv + 4, zb0, zb1, zb2, zb3);
            }
            #undef M2_ONE_F8

            const bfloat128 mb = v_bf16_max_b(v_bf16_max_b(mb0, mb1), v_bf16_max_b(mb2, mb3));
            const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mb);
            float64 am = v_f32_max_b(mp.v1, mp.v2);
            am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, am));
            am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, am));
            am = v_f32_max_b(am, v_f32_mov_group_b(am, DM_ALL_MASK, DM_SWAP_GRP, am));
            am = v_f32_max_b(am, v_f32_shuffle_b(am, shf_c4, 0, am));
            am = v_f32_max_b(am, v_f32_shuffle_b(am, shf_c2, 0, am));
            am = v_f32_max_b(am, v_f32_shuffle_b(am, shf_c1, 0, am));
            const float64 sc = v_f32_max_b(am, 1.0e-12f) * as_float64((int64)0x3b888889);
            float64 isc = as_float64((int64)0x7ef311c3 - as_int64(sc));
            isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
            isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
            v_f32_st_tnsr_partial((int5){0, tok, 0, 0, 0}, t8, sc, 0, 0);
            const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){isc, isc});

            #pragma clang loop unroll(disable)
            for (int hv = 0; hv < 32; hv += 4) {
                const bfloat128 q0 = v_bf16_mul_b(gn_out_vlm[hv + 0], inv_bf);
                const bfloat128 q1 = v_bf16_mul_b(gn_out_vlm[hv + 1], inv_bf);
                const bfloat128 q2 = v_bf16_mul_b(gn_out_vlm[hv + 2], inv_bf);
                const bfloat128 q3 = v_bf16_mul_b(gn_out_vlm[hv + 3], inv_bf);
                minifloat256 f0, f1;
                DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
                v_f8_st_tnsr((int5){(hv << 7) +   0, tok, 0, 0, 0}, t7, m2_clear_neg0_f8(f0));
                v_f8_st_tnsr((int5){(hv << 7) + 256, tok, 0, 0, 0}, t7, m2_clear_neg0_f8(f1));
            }
        }
        return;
    }

    #pragma clang loop unroll(disable)
    for (int tok = start[1]; tok < end[1]; ++tok) {
        const int ci = tok >> 7;
        const int l  = tok & 127;
        const bfloat128 xs_bf = apply_scale
            ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, t4))
            : (bfloat128)1.0f;

        // Pre-issue hv=0 HBM Z loads FIRST!
        bfloat128 za0 = v_bf16_ld_tnsr_b((int5){8192 +   0, tok, 0, 0, 0}, t2);
        bfloat128 za1 = v_bf16_ld_tnsr_b((int5){8192 + 128, tok, 0, 0, 0}, t2);
        bfloat128 za2 = v_bf16_ld_tnsr_b((int5){8192 + 256, tok, 0, 0, 0}, t2);
        bfloat128 za3 = v_bf16_ld_tnsr_b((int5){8192 + 384, tok, 0, 0, 0}, t2);

        // 2-way ping-pong across all 8 groups (hv = 0..28 step 8 -> 4 iterations, ZERO mov stalls!)
        #define M2_ONE(HV_CUR, Z0, Z1, Z2, Z3) do {                                                    \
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
            v_bf16_st_tnsr((int5){((HV_CUR) + 0) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(po_vlm[0], v_bf16_mul_b(_mr0, _sg0))); \
            v_bf16_st_tnsr((int5){((HV_CUR) + 1) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(po_vlm[1], v_bf16_mul_b(_mr1, _sg1))); \
            v_bf16_st_tnsr((int5){((HV_CUR) + 2) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(po_vlm[2], v_bf16_mul_b(_mr2, _sg2))); \
            v_bf16_st_tnsr((int5){((HV_CUR) + 3) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(po_vlm[3], v_bf16_mul_b(_mr3, _sg3))); \
        } while (0)

        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; hv += 8) {
            const int zc1 = 8192 + ((hv + 4) << 7);
            const bfloat128 zb0 = v_bf16_ld_tnsr_b((int5){zc1 +   0, tok, 0, 0, 0}, t2);
            const bfloat128 zb1 = v_bf16_ld_tnsr_b((int5){zc1 + 128, tok, 0, 0, 0}, t2);
            const bfloat128 zb2 = v_bf16_ld_tnsr_b((int5){zc1 + 256, tok, 0, 0, 0}, t2);
            const bfloat128 zb3 = v_bf16_ld_tnsr_b((int5){zc1 + 384, tok, 0, 0, 0}, t2);
            M2_ONE(hv, za0, za1, za2, za3);
            const int zc2 = 8192 + (((hv < 24) ? (hv + 8) : 28) << 7);
            za0 = v_bf16_ld_tnsr_b((int5){zc2 +   0, tok, 0, 0, 0}, t2);
            za1 = v_bf16_ld_tnsr_b((int5){zc2 + 128, tok, 0, 0, 0}, t2);
            za2 = v_bf16_ld_tnsr_b((int5){zc2 + 256, tok, 0, 0, 0}, t2);
            za3 = v_bf16_ld_tnsr_b((int5){zc2 + 384, tok, 0, 0, 0}, t2);
            M2_ONE(hv + 4, zb0, zb1, zb2, zb3);
        }
        #undef M2_ONE
    }
}
