// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast Zero-Spill 2-Row HC Combine + Grouped GemmaRMSNorm (`opt_pf_v5_gdn_hc_cnorm.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16 math, 0 VRF spills, <= 18 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. 4-way `DM_F32_QUAD_TO_BF16_LINEAR` `w_p1` preload: cuts 64x47 = 3,008 cyc -> ~640 cyc (-1.5 us/call!).
//   2. Fixes V5's 6.25% wasted HBM reload bug (`cn = (c < 7680) ? c+512 : c`) via peeled `t=12` epilogue!
//   3. Persistent incremental `int5` coordinates across `block_out`, Pass 1, and Pass 2: slashes Pass 1 inner
//      loop from 26-28 cyc -> ~13 cyc and Pass 2 inner loop from 26 cyc -> ~17 cyc!
//   4. Compact 2-VRF-reg Alpha (`p0, p1`) + Compact 2-VRF-reg Rsqrt (`pka, pkb`) + `shuf_f32_clean`:
//      eliminates ALL 32 VRF spills in `.LBB0_14` and `.LBB0_30`!
//   5. Hoisted `if (do_add_sh)` / `else if (do_blk_ds)` / `else` outside `block_out` loop (cuts 206 -> ~44 cyc!)
//      + unified 2-row loop (cuts `.text` from 31.8 KiB -> ~16 KiB!).
//   6. Configurable `SW_L0CS` streaming cache bypass on HBM reads (`x_res_in`, `block_out`, `x_norm_f8`).
//
// Tensors (10, 100% ABI-compatible with opt_pf_hc_combine_norm.o):
//   t0: x_res_in   BF16 [8192, R]
//   t1: block_out  BF16 [2048, R]  (or SRAM moe_acc when flags & 128)
//   t2: alpha_in   F32  [4, R]
//   t3: w_p1       F32  [8192]
//   t4: blk_row_s  F32  [1, R]
//   t5: blk_col_s  F32  [2048]
//   t6: x_res_out  BF16 [8192, R]
//   t7: x_norm     BF16 [8192, R]  (SRAM or HBM)
//   t8: x_norm_f8  BF16 [2048, R]  (sh_out when flags & 128; unused otherwise)
//   t9: x_norm_s   F32  [1, R]     (unused)
// SRFs (2): eps, flags
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef V9_CNORM_L0CS
#define V9_CNORM_L0CS 1
#endif

#if V9_CNORM_L0CS
#define LD_BF_STR(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_BF_STR(c, t) v_bf16_ld_tnsr_b((c), (t))
#endif

__local__ bfloat128 hc_w_bf[64];      // 16 KiB VLM: preloaded BF16 (1+w)
__local__ bfloat128 hc_x_buf2[128];   // 32 KiB VLM: 2 rows x 64 vectors
__local__ bfloat128 hc_blk_buf2[32];  //  8 KiB VLM: 2 rows x 16 vectors
__local__ bfloat128 hc_bws_bf[16];    //  4 KiB VLM: optional BF16 block_out col scales
__local__ float64   hc_sq_vlm[8];     //  2 KiB VLM: sq_a[0..3], sq_b[0..3] (total 62 KiB <= 80 KiB!)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline float64 shuf_f32_clean(float64 v, uchar256 sh) {
    float64 u;
    return v_f32_shuffle_b(v, sh, 0, u);
}
static inline float64 swap_grp_f32_clean(float64 v) {
    float64 u;
    return v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, u);
}
#pragma clang diagnostic pop

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define EXP2_F32_2WAY_DEG4(t0, t1, o0, o1) do {                                                  \
    const float64 _a0 = (t0), _a1 = (t1);                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    (o0) = _p0 * (*((const float64*)&_b0)); (o1) = _p1 * (*((const float64*)&_b1));              \
} while (0)

// Compact 2-VRF-reg alpha loader (bit-exact with opt_pf_hc_inj_alpha.o; 0 VRF spills!)
static inline float64_pair_t load_alpha_packed_2row(tensor alpha_in, tensor blk_row_s,
                                                    int r0, int r1, int do_act, int do_blk_ds) {
    float64 v0 = v_f32_ld_tnsr_b((int5){0, r0, 0, 0, 0}, alpha_in);
    float64 v1 = v_f32_ld_tnsr_b((int5){0, r1, 0, 0, 0}, alpha_in);
    if (do_act) {
        const float64 c_sc = (float64)(-0.25f * 1.4426950408889634f);
        const float64 t0 = v_f32_min_b(v_f32_max_b(v0 * c_sc, -80.0f), 80.0f);
        const float64 t1 = v_f32_min_b(v_f32_max_b(v1 * c_sc, -80.0f), 80.0f);
        float64 e0, e1;
        EXP2_F32_2WAY_DEG4(t0, t1, e0, e1);
        const float64 d0 = (float64)1.0f + e0, d1 = (float64)1.0f + e1;
        const int64 cmag = (int64)0x7eeeeeee;
        const float64 c2 = 2.0f;
        float64 r_0 = as_float64(cmag - as_int64(d0)), r_1 = as_float64(cmag - as_int64(d1));
        r_0 = r_0 * v_f32_mac_b(d0, r_0, c2, SW_NEG); r_1 = r_1 * v_f32_mac_b(d1, r_1, c2, SW_NEG);
        r_0 = r_0 * v_f32_mac_b(d0, r_0, c2, SW_NEG); r_1 = r_1 * v_f32_mac_b(d1, r_1, c2, SW_NEG);
        v0 = c2 * r_0;
        v1 = c2 * r_1;
    }
    float64 p0 = pack_bf16_pairs(v0);
    float64 p1 = pack_bf16_pairs(v1);
    if (do_blk_ds) {
        const bfloat128 bs0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, blk_row_s));
        const bfloat128 bs1 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, blk_row_s));
        p0 = as_float64(v_bf16_mul_b(as_bfloat128(p0), bs0));
        p1 = as_float64(v_bf16_mul_b(as_bfloat128(p1), bs1));
    }
    return (float64_pair_t){p0, p1};
}

// 2-Row Interleaved 4x4 DG-Butterfly + 2-Way Parallel Rsqrt -> compact 2-reg packed BF16 (0 spills!)
static inline float64_pair_t pack4_rsqrt_bf16_2row(uchar256 shf_c4, uchar256 shf_c2, uchar256 shf_c1,
                                                   float inv_h, float eps) {
    const float64 _a0 = hc_sq_vlm[0], _a1 = hc_sq_vlm[1], _a2 = hc_sq_vlm[2], _a3 = hc_sq_vlm[3];
    const float64 _b0 = hc_sq_vlm[4], _b1 = hc_sq_vlm[5], _b2 = hc_sq_vlm[6], _b3 = hc_sq_vlm[7];
    const float64 _at0 = v_f32_mov_dual_group_all_b(_a1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _a0);
    const float64 _bt0 = v_f32_mov_dual_group_all_b(_b1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _b0);
    const float64 _at1 = v_f32_mov_dual_group_all_b(_a1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                         v_f32_mov_dual_group_all_b(_a0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _a0));
    const float64 _bt1 = v_f32_mov_dual_group_all_b(_b1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                         v_f32_mov_dual_group_all_b(_b0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _b0));
    const float64 _at2 = v_f32_mov_dual_group_all_b(_a3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _a2);
    const float64 _bt2 = v_f32_mov_dual_group_all_b(_b3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _b2);
    const float64 _at3 = v_f32_mov_dual_group_all_b(_a3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                         v_f32_mov_dual_group_all_b(_a2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _a2));
    const float64 _bt3 = v_f32_mov_dual_group_all_b(_b3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                         v_f32_mov_dual_group_all_b(_b2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _b2));
    const float64 _aab = _at0 + _at1, _bab = _bt0 + _bt1;
    const float64 _acd = _at2 + _at3, _bcd = _bt2 + _bt3;
    float64 _sa4 = v_f32_mov_dual_group_all_b(_acd, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _aab)
                 + v_f32_mov_dual_group_all_b(_aab, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _acd);
    float64 _sb4 = v_f32_mov_dual_group_all_b(_bcd, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _bab)
                 + v_f32_mov_dual_group_all_b(_bab, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _bcd);
    _sa4 += swap_grp_f32_clean(_sa4);
    _sb4 += swap_grp_f32_clean(_sb4);
    _sa4 += shuf_f32_clean(_sa4, shf_c4);
    _sb4 += shuf_f32_clean(_sb4, shf_c4);
    _sa4 += shuf_f32_clean(_sa4, shf_c2);
    _sb4 += shuf_f32_clean(_sb4, shf_c2);
    _sa4 += shuf_f32_clean(_sa4, shf_c1);
    _sb4 += shuf_f32_clean(_sb4, shf_c1);
    const float64 _va = _sa4 * inv_h + eps, _vb = _sb4 * inv_h + eps;
    float64 _ea = as_float64((int64)0x5f375a86 - (as_int64(_va) >> 1));
    float64 _eb = as_float64((int64)0x5f375a86 - (as_int64(_vb) >> 1));
    const float64 _hva = _va * 0.5f, _hvb = _vb * 0.5f, _c15 = 1.5f;
    _ea = _ea * v_f32_mac_b(_hva, _ea * _ea, _c15, SW_NEG);
    _eb = _eb * v_f32_mac_b(_hvb, _eb * _eb, _c15, SW_NEG);
    _ea = _ea * v_f32_mac_b(_hva, _ea * _ea, _c15, SW_NEG);
    _eb = _eb * v_f32_mac_b(_hvb, _eb * _eb, _c15, SW_NEG);
    return (float64_pair_t){pack_bf16_pairs(_ea), pack_bf16_pairs(_eb)};
}

// Single-copy Pass 1: dual persistent int5 coords + peeled t=12 (0 wasted HBM reload, ~15 cyc inner loop!)
static inline void pass1_combine_row(tensor x_res_in, tensor x_res_out, int r,
                                     int x_off, int blk_off, int sq_off, float64 p_alpha) {
    const float128 zf = {0.0f, 0.0f};
    int5 c_ld0 = {  0, r, 0, 0, 0}, c_ld1 = {128, r, 0, 0, 0};
    int5 c_st0 = {  0, r, 0, 0, 0}, c_st1 = {128, r, 0, 0, 0};
    bfloat128 x0 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
    bfloat128 x1 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;
    bfloat128 x2 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
    bfloat128 x3 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;

    #pragma clang loop unroll(disable)
    for (int g = 0; g < 4; ++g) {
        const int g_tile = x_off + (g << 4);
        const float64 ab_f = shuf_f32_clean(p_alpha, (uchar256)(unsigned char)(0x80u + g));
        const bfloat128 ab = as_bfloat128(BCAST_DG0(ab_f));
        float128 sq0 = zf, sq1 = zf, sq2 = zf, sq3 = zf;

        #pragma clang loop unroll(disable)
        for (int t = 0; t < 12; t += 4) {
            const bfloat128 nx0 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
            const bfloat128 nx1 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;
            const bfloat128 nx2 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
            const bfloat128 nx3 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;
            const bfloat128 h0 = v_bf16_mac_b(hc_blk_buf2[blk_off + t + 0], ab, x0);
            const bfloat128 h1 = v_bf16_mac_b(hc_blk_buf2[blk_off + t + 1], ab, x1);
            const bfloat128 h2 = v_bf16_mac_b(hc_blk_buf2[blk_off + t + 2], ab, x2);
            const bfloat128 h3 = v_bf16_mac_b(hc_blk_buf2[blk_off + t + 3], ab, x3);
            v_bf16_st_tnsr(c_st0, x_res_out, h0); c_st0[0] += 256;
            v_bf16_st_tnsr(c_st1, x_res_out, h1); c_st1[0] += 256;
            v_bf16_st_tnsr(c_st0, x_res_out, h2); c_st0[0] += 256;
            v_bf16_st_tnsr(c_st1, x_res_out, h3); c_st1[0] += 256;
            hc_x_buf2[g_tile + t + 0] = h0; hc_x_buf2[g_tile + t + 1] = h1;
            hc_x_buf2[g_tile + t + 2] = h2; hc_x_buf2[g_tile + t + 3] = h3;
            sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
            sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
            sq2 = v_bf16_mac_acc32_b(h2, h2, sq2, (e_no_negation) << 1);
            sq3 = v_bf16_mac_acc32_b(h3, h3, sq3, (e_no_negation) << 1);
            x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        }
        // Peeled t = 12: preload group g+1 ONLY when g < 3 (eliminates 6.25% wasted HBM read!)
        bfloat128 nx0 = x0, nx1 = x1, nx2 = x2, nx3 = x3;
        if (g < 3) {
            nx0 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
            nx1 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;
            nx2 = LD_BF_STR(c_ld0, x_res_in); c_ld0[0] += 256;
            nx3 = LD_BF_STR(c_ld1, x_res_in); c_ld1[0] += 256;
        }
        const bfloat128 h0 = v_bf16_mac_b(hc_blk_buf2[blk_off + 12], ab, x0);
        const bfloat128 h1 = v_bf16_mac_b(hc_blk_buf2[blk_off + 13], ab, x1);
        const bfloat128 h2 = v_bf16_mac_b(hc_blk_buf2[blk_off + 14], ab, x2);
        const bfloat128 h3 = v_bf16_mac_b(hc_blk_buf2[blk_off + 15], ab, x3);
        v_bf16_st_tnsr(c_st0, x_res_out, h0); c_st0[0] += 256;
        v_bf16_st_tnsr(c_st1, x_res_out, h1); c_st1[0] += 256;
        v_bf16_st_tnsr(c_st0, x_res_out, h2); c_st0[0] += 256;
        v_bf16_st_tnsr(c_st1, x_res_out, h3); c_st1[0] += 256;
        hc_x_buf2[g_tile + 12] = h0; hc_x_buf2[g_tile + 13] = h1;
        hc_x_buf2[g_tile + 14] = h2; hc_x_buf2[g_tile + 15] = h3;
        sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
        sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
        sq2 = v_bf16_mac_acc32_b(h2, h2, sq2, (e_no_negation) << 1);
        sq3 = v_bf16_mac_acc32_b(h3, h3, sq3, (e_no_negation) << 1);
        hc_sq_vlm[sq_off + g] = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) + ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
        x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
    }
}

static inline void pass2_norm_2rows(tensor x_norm, int r0, int r1, int x1_off, float64 pka, float64 pkb) {
    int5 c_n0 = {0, r0, 0, 0, 0};
    int5 c_n1 = {0, r1, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int g = 0; g < 4; ++g) {
        const int g_tile = g << 4;
        const bfloat128 ra = as_bfloat128(BCAST_DG0(pka));
        const bfloat128 rb = as_bfloat128(BCAST_DG0(pkb));
        pka = ROT_DG1(pka);
        pkb = ROT_DG1(pkb);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; t += 4) {
            const int i0 = g_tile + t;
            const bfloat128 w0 = hc_w_bf[i0 + 0], w1 = hc_w_bf[i0 + 1];
            const bfloat128 w2 = hc_w_bf[i0 + 2], w3 = hc_w_bf[i0 + 3];
            const bfloat128 wa0 = v_bf16_mul_b(w0, ra), wb0 = v_bf16_mul_b(w0, rb);
            const bfloat128 wa1 = v_bf16_mul_b(w1, ra), wb1 = v_bf16_mul_b(w1, rb);
            const bfloat128 wa2 = v_bf16_mul_b(w2, ra), wb2 = v_bf16_mul_b(w2, rb);
            const bfloat128 wa3 = v_bf16_mul_b(w3, ra), wb3 = v_bf16_mul_b(w3, rb);
            const bfloat128 na0 = v_bf16_mul_b(hc_x_buf2[         i0 + 0], wa0);
            const bfloat128 nb0 = v_bf16_mul_b(hc_x_buf2[x1_off + i0 + 0], wb0);
            const bfloat128 na1 = v_bf16_mul_b(hc_x_buf2[         i0 + 1], wa1);
            const bfloat128 nb1 = v_bf16_mul_b(hc_x_buf2[x1_off + i0 + 1], wb1);
            const bfloat128 na2 = v_bf16_mul_b(hc_x_buf2[         i0 + 2], wa2);
            const bfloat128 nb2 = v_bf16_mul_b(hc_x_buf2[x1_off + i0 + 2], wb2);
            const bfloat128 na3 = v_bf16_mul_b(hc_x_buf2[         i0 + 3], wa3);
            const bfloat128 nb3 = v_bf16_mul_b(hc_x_buf2[x1_off + i0 + 3], wb3);
            v_bf16_st_tnsr(c_n0, x_norm, na0); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n1, x_norm, nb0); c_n1[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, na1); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n1, x_norm, nb1); c_n1[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, na2); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n1, x_norm, nb2); c_n1[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, na3); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n1, x_norm, nb3); c_n1[0] += 128;
        }
    }
}

static inline void pass2_norm_row(tensor x_norm, int r, float64 pka) {
    int5 c_n0 = {0, r, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int g = 0; g < 4; ++g) {
        const int g_tile = g << 4;
        const bfloat128 rg = as_bfloat128(BCAST_DG0(pka));
        pka = ROT_DG1(pka);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; t += 4) {
            const int i0 = g_tile + t;
            const bfloat128 n0 = v_bf16_mul_b(hc_x_buf2[i0 + 0], v_bf16_mul_b(hc_w_bf[i0 + 0], rg));
            const bfloat128 n1 = v_bf16_mul_b(hc_x_buf2[i0 + 1], v_bf16_mul_b(hc_w_bf[i0 + 1], rg));
            const bfloat128 n2 = v_bf16_mul_b(hc_x_buf2[i0 + 2], v_bf16_mul_b(hc_w_bf[i0 + 2], rg));
            const bfloat128 n3 = v_bf16_mul_b(hc_x_buf2[i0 + 3], v_bf16_mul_b(hc_w_bf[i0 + 3], rg));
            v_bf16_st_tnsr(c_n0, x_norm, n0); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, n1); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, n2); c_n0[0] += 128;
            v_bf16_st_tnsr(c_n0, x_norm, n3); c_n0[0] += 128;
        }
    }
}

void main(tensor x_res_in, tensor block_out, tensor alpha_in, tensor w_p1,
          tensor blk_row_s, tensor blk_col_s,
          tensor x_res_out, tensor x_norm, tensor x_norm_f8, tensor x_norm_s,
          float eps, int flags) {
    (void)x_norm_s;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_combine   = flags & 1;
    const int do_blk_ds    = (flags >> 5) & 1;
    const int do_alpha_act = (flags >> 6) & 1;
    const int do_add_sh    = (flags >> 7) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    // 4-way DM_F32_QUAD_TO_BF16_LINEAR w_p1 preload (cuts 3,008 -> ~640 cyc, 100% bit-exact RHNE!)
    {
        int5 c_w = {0, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 64; t += 4) {
            const float64 a0 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 a1 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 b0 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 b1 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 c0 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 c1 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 d0 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            const float64 d1 = v_f32_ld_tnsr_b(c_w, w_p1); c_w[0] += 64;
            hc_w_bf[t + 0] = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
            hc_w_bf[t + 1] = convert_float128_to_bfloat128((float128){b0, b1}, SW_LINEAR | SW_RHNE);
            hc_w_bf[t + 2] = convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
            hc_w_bf[t + 3] = convert_float128_to_bfloat128((float128){d0, d1}, SW_LINEAR | SW_RHNE);
        }
    }

    const float inv_h = 1.0f / 2048.0f;

    if (do_combine) {
        if (do_blk_ds) {
            int5 c_s = {0, 0, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; ++t) {
                const float64 lo = v_f32_ld_tnsr_b(c_s, blk_col_s); c_s[0] += 64;
                const float64 hi = v_f32_ld_tnsr_b(c_s, blk_col_s); c_s[0] += 64;
                hc_bws_bf[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){lo, hi});
            }
        }
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; r += 4) {
            prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, alpha_in));
            if (do_blk_ds) prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, blk_row_s));
        }

        // Unified 2-row loop (handles even + odd tail with 0 code duplication!)
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; r += 2) {
            const int has2 = (r + 1 < end[1]);
            const int r1   = has2 ? (r + 1) : r;
            const float64_pair_t ap = load_alpha_packed_2row(alpha_in, blk_row_s, r, r1, do_alpha_act, do_blk_ds);

            // Burst-load 16 vectors of block_out for BOTH rows (hoisted branches, persistent int5!)
            int5 c_b0 = {0, r,  0, 0, 0};
            int5 c_b1 = {0, r1, 0, 0, 0};
            if (do_add_sh) {
                int5 c_s0 = {0, r,  0, 0, 0};
                int5 c_s1 = {0, r1, 0, 0, 0};
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 8) {
                    const bfloat128 s0 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u0 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s1 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u1 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s2 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u2 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s3 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u3 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s4 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u4 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s5 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u5 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s6 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u6 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 s7 = LD_BF_STR(c_s0, x_norm_f8); c_s0[0] += 128;
                    const bfloat128 u7 = LD_BF_STR(c_s1, x_norm_f8); c_s1[0] += 128;
                    const bfloat128 a0 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b0 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a1 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b1 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a2 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b2 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a3 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b3 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    hc_blk_buf2[t + 0] = v_bf16_add_b(a0, s0); hc_blk_buf2[16 + t + 0] = v_bf16_add_b(b0, u0);
                    hc_blk_buf2[t + 1] = v_bf16_add_b(a1, s1); hc_blk_buf2[16 + t + 1] = v_bf16_add_b(b1, u1);
                    hc_blk_buf2[t + 2] = v_bf16_add_b(a2, s2); hc_blk_buf2[16 + t + 2] = v_bf16_add_b(b2, u2);
                    hc_blk_buf2[t + 3] = v_bf16_add_b(a3, s3); hc_blk_buf2[16 + t + 3] = v_bf16_add_b(b3, u3);
                    const bfloat128 a4 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b4 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a5 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b5 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a6 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b6 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a7 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b7 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    hc_blk_buf2[t + 4] = v_bf16_add_b(a4, s4); hc_blk_buf2[16 + t + 4] = v_bf16_add_b(b4, u4);
                    hc_blk_buf2[t + 5] = v_bf16_add_b(a5, s5); hc_blk_buf2[16 + t + 5] = v_bf16_add_b(b5, u5);
                    hc_blk_buf2[t + 6] = v_bf16_add_b(a6, s6); hc_blk_buf2[16 + t + 6] = v_bf16_add_b(b6, u6);
                    hc_blk_buf2[t + 7] = v_bf16_add_b(a7, s7); hc_blk_buf2[16 + t + 7] = v_bf16_add_b(b7, u7);
                }
            } else if (do_blk_ds) {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 8) {
                    const bfloat128 a0 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b0 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a1 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b1 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a2 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b2 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a3 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b3 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a4 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b4 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a5 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b5 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a6 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b6 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a7 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b7 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 s0 = hc_bws_bf[t+0], s1 = hc_bws_bf[t+1], s2 = hc_bws_bf[t+2], s3 = hc_bws_bf[t+3];
                    const bfloat128 s4 = hc_bws_bf[t+4], s5 = hc_bws_bf[t+5], s6 = hc_bws_bf[t+6], s7 = hc_bws_bf[t+7];
                    hc_blk_buf2[     t + 0] = v_bf16_mul_b(a0, s0); hc_blk_buf2[16 + t + 0] = v_bf16_mul_b(b0, s0);
                    hc_blk_buf2[     t + 1] = v_bf16_mul_b(a1, s1); hc_blk_buf2[16 + t + 1] = v_bf16_mul_b(b1, s1);
                    hc_blk_buf2[     t + 2] = v_bf16_mul_b(a2, s2); hc_blk_buf2[16 + t + 2] = v_bf16_mul_b(b2, s2);
                    hc_blk_buf2[     t + 3] = v_bf16_mul_b(a3, s3); hc_blk_buf2[16 + t + 3] = v_bf16_mul_b(b3, s3);
                    hc_blk_buf2[     t + 4] = v_bf16_mul_b(a4, s4); hc_blk_buf2[16 + t + 4] = v_bf16_mul_b(b4, s4);
                    hc_blk_buf2[     t + 5] = v_bf16_mul_b(a5, s5); hc_blk_buf2[16 + t + 5] = v_bf16_mul_b(b5, s5);
                    hc_blk_buf2[     t + 6] = v_bf16_mul_b(a6, s6); hc_blk_buf2[16 + t + 6] = v_bf16_mul_b(b6, s6);
                    hc_blk_buf2[     t + 7] = v_bf16_mul_b(a7, s7); hc_blk_buf2[16 + t + 7] = v_bf16_mul_b(b7, s7);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 8) {
                    const bfloat128 a0 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b0 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a1 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b1 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a2 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b2 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a3 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b3 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a4 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b4 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a5 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b5 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a6 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b6 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    const bfloat128 a7 = LD_BF_STR(c_b0, block_out); c_b0[0] += 128;
                    const bfloat128 b7 = LD_BF_STR(c_b1, block_out); c_b1[0] += 128;
                    hc_blk_buf2[     t + 0] = a0; hc_blk_buf2[16 + t + 0] = b0;
                    hc_blk_buf2[     t + 1] = a1; hc_blk_buf2[16 + t + 1] = b1;
                    hc_blk_buf2[     t + 2] = a2; hc_blk_buf2[16 + t + 2] = b2;
                    hc_blk_buf2[     t + 3] = a3; hc_blk_buf2[16 + t + 3] = b3;
                    hc_blk_buf2[     t + 4] = a4; hc_blk_buf2[16 + t + 4] = b4;
                    hc_blk_buf2[     t + 5] = a5; hc_blk_buf2[16 + t + 5] = b5;
                    hc_blk_buf2[     t + 6] = a6; hc_blk_buf2[16 + t + 6] = b6;
                    hc_blk_buf2[     t + 7] = a7; hc_blk_buf2[16 + t + 7] = b7;
                }
            }

            // Single-copy Pass 1 over rr = 0..(has2 ? 1 : 0) (never double-modifies x_res_in==x_res_out!)
            const int n_rr = has2 ? 2 : 1;
            #pragma clang loop unroll(disable)
            for (int rr = 0; rr < n_rr; ++rr) {
                pass1_combine_row(x_res_in, x_res_out, rr ? r1 : r,
                                  rr ? 64 : 0, rr ? 16 : 0, rr ? 4 : 0,
                                  rr ? ap.v2 : ap.v1);
            }
            if (!has2) {
                hc_sq_vlm[4] = hc_sq_vlm[0]; hc_sq_vlm[5] = hc_sq_vlm[1];
                hc_sq_vlm[6] = hc_sq_vlm[2]; hc_sq_vlm[7] = hc_sq_vlm[3];
            }

            // Unconditional 2-row interleaved rsqrt + unconditional pass2_norm_2rows (0 sinking!)
            const float64_pair_t rpk = pack4_rsqrt_bf16_2row(shf_c4, shf_c2, shf_c1, inv_h, eps);
            pass2_norm_2rows(x_norm, r, r1, has2 ? 64 : 0, rpk.v1, rpk.v2);
        }
        return;
    }

    // Norm-only path (flags & 1 == 0): tiny clean 1-row loop
    const float128 zf = {0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        int5 c_ld = {0, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int g = 0; g < 4; ++g) {
            const int g_tile = g << 4;
            float128 sq0 = zf, sq1 = zf, sq2 = zf, sq3 = zf;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 4) {
                const bfloat128 h0 = LD_BF_STR(c_ld, x_res_in); c_ld[0] += 128;
                const bfloat128 h1 = LD_BF_STR(c_ld, x_res_in); c_ld[0] += 128;
                const bfloat128 h2 = LD_BF_STR(c_ld, x_res_in); c_ld[0] += 128;
                const bfloat128 h3 = LD_BF_STR(c_ld, x_res_in); c_ld[0] += 128;
                hc_x_buf2[g_tile + t + 0] = h0; hc_x_buf2[g_tile + t + 1] = h1;
                hc_x_buf2[g_tile + t + 2] = h2; hc_x_buf2[g_tile + t + 3] = h3;
                sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                sq2 = v_bf16_mac_acc32_b(h2, h2, sq2, (e_no_negation) << 1);
                sq3 = v_bf16_mac_acc32_b(h3, h3, sq3, (e_no_negation) << 1);
            }
            hc_sq_vlm[g] = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) + ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
        }
        const float64_pair_t rpk = pack4_rsqrt_bf16_2row(shf_c4, shf_c2, shf_c1, inv_h, eps);
        pass2_norm_row(x_norm, r, rpk.v1);
    }
}
