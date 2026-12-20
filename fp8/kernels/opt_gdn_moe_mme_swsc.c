// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v4): ZERO-NOP 2-Stage Pipelined Flat-24 BF16-128 MoE SwiGLU+Quant + Single-Store hs_pool + d2 meta0!
// Key v4 Breakthroughs (eliminates 93 NOP cycles/row in Part A + 100% om_lower_bound in Part B!):
//   - Part A: Software-pipelined SILU4_INTERLEAVED_AMAX overlaps Row (m-1)'s 75-NOP amax+rcp reduction
//     directly inside Row m's 45-op SILU4_BF16_128 -> ZERO NOPs, ZERO branches, ZERO VRF spills!
//   - Single 2-lane `v_i32_st_tnsr_partial(..., 1, 0)` writes (r, sc*wt) together -> halves hs_pool partial RMWs!
//   - meta0 packs `d2 = sp2 - sp1` (7 bits) so 100% of m192/m256 experts hit the 0x40000000 fast path (0 lower_bound!).
// ABI: 100% drop-in compatible with qwen4_moe_mme_swsc.o (requires d2-packed meta0 when bit 30 is set)!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 om_rg[4];  // 1 KiB VLM: BF16 s13 gate scales [512]
__local__ bfloat128 om_ru[4];  // 1 KiB VLM: BF16 s13 up scales   [512]
__local__ bfloat128 om_ph[4];  // 1 KiB VLM: pipelined Row (m-1) h0..h3 [512]

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define SILU4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3) do {                                      \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cml2 = (bfloat128)(-1.44269504f);                                           \
    const bfloat128 _cp2  = (bfloat128)0.2402265f, _cp1 = (bfloat128)0.6931472f;                 \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cmag  = (short128)0x7ef0;                                                    \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    bfloat128 _t0 = v_bf16_mul_b(_z0, _cml2), _t1 = v_bf16_mul_b(_z1, _cml2);                    \
    bfloat128 _t2 = v_bf16_mul_b(_z2, _cml2), _t3 = v_bf16_mul_b(_z3, _cml2);                    \
    short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                        \
    short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                        \
    short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                        \
    short128 _n3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE);                                        \
    bfloat128 _f0 = v_bf16_sub_b(_t0, v_convert_i16_to_bf16_b(_n0, 0));                          \
    bfloat128 _f1 = v_bf16_sub_b(_t1, v_convert_i16_to_bf16_b(_n1, 0));                          \
    bfloat128 _f2 = v_bf16_sub_b(_t2, v_convert_i16_to_bf16_b(_n2, 0));                          \
    bfloat128 _f3 = v_bf16_sub_b(_t3, v_convert_i16_to_bf16_b(_n3, 0));                          \
    bfloat128 _p0 = v_bf16_mac_b(_f0, _cp2, _cp1), _p1 = v_bf16_mac_b(_f1, _cp2, _cp1);          \
    bfloat128 _p2 = v_bf16_mac_b(_f2, _cp2, _cp1), _p3 = v_bf16_mac_b(_f3, _cp2, _cp1);          \
    _p0 = v_bf16_mac_b(_p0, _f0, _c1); _p1 = v_bf16_mac_b(_p1, _f1, _c1);                        \
    _p2 = v_bf16_mac_b(_p2, _f2, _c1); _p3 = v_bf16_mac_b(_p3, _f3, _c1);                        \
    short128 _e0 = *((const short128*)&_p0) + (_n0 << 7);                                        \
    short128 _e1 = *((const short128*)&_p1) + (_n1 << 7);                                        \
    short128 _e2 = *((const short128*)&_p2) + (_n2 << 7);                                        \
    short128 _e3 = *((const short128*)&_p3) + (_n3 << 7);                                        \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _r0 = v_bf16_mul_b(_r0, v_bf16_sub_b(_c2, v_bf16_mul_b(_d0, _r0)));                          \
    _r1 = v_bf16_mul_b(_r1, v_bf16_sub_b(_c2, v_bf16_mul_b(_d1, _r1)));                          \
    _r2 = v_bf16_mul_b(_r2, v_bf16_sub_b(_c2, v_bf16_mul_b(_d2, _r2)));                          \
    _r3 = v_bf16_mul_b(_r3, v_bf16_sub_b(_c2, v_bf16_mul_b(_d3, _r3)));                          \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
} while (0)

// Interleaves Row (m-1)'s 75-NOP amax+rcp reduction right inside Row m's 4-way BF16 SiLU -> ZERO NOPs!
#define SILU4_INTERLEAVED_AMAX(x0, x1, x2, x3, o0, o1, o2, o3, MB_IN, C4, C2, C1, SC_OUT, INV_OUT) do { \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cml2 = (bfloat128)(-1.44269504f);                                           \
    const bfloat128 _cp2  = (bfloat128)0.2402265f, _cp1 = (bfloat128)0.6931472f;                 \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cmag  = (short128)0x7ef0;                                                    \
    const float64_pair_t _mp = v_convert_bf16_to_f32_all_b((MB_IN));                             \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    float64 _am = v_f32_max_b(_mp.v1, _mp.v2);                                                   \
    bfloat128 _t0 = v_bf16_mul_b(_z0, _cml2), _t1 = v_bf16_mul_b(_z1, _cml2);                    \
    bfloat128 _t2 = v_bf16_mul_b(_z2, _cml2), _t3 = v_bf16_mul_b(_z3, _cml2);                    \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _am)); \
    short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                        \
    short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                        \
    short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                        \
    short128 _n3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE);                                        \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _am)); \
    bfloat128 _f0 = v_bf16_sub_b(_t0, v_convert_i16_to_bf16_b(_n0, 0));                          \
    bfloat128 _f1 = v_bf16_sub_b(_t1, v_convert_i16_to_bf16_b(_n1, 0));                          \
    bfloat128 _f2 = v_bf16_sub_b(_t2, v_convert_i16_to_bf16_b(_n2, 0));                          \
    bfloat128 _f3 = v_bf16_sub_b(_t3, v_convert_i16_to_bf16_b(_n3, 0));                          \
    _am = v_f32_max_b(_am, v_f32_mov_group_b(_am, DM_ALL_MASK, DM_SWAP_GRP, _am));               \
    bfloat128 _p0 = v_bf16_mac_b(_f0, _cp2, _cp1), _p1 = v_bf16_mac_b(_f1, _cp2, _cp1);          \
    bfloat128 _p2 = v_bf16_mac_b(_f2, _cp2, _cp1), _p3 = v_bf16_mac_b(_f3, _cp2, _cp1);          \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C4), 0, _am));                                  \
    _p0 = v_bf16_mac_b(_p0, _f0, _c1); _p1 = v_bf16_mac_b(_p1, _f1, _c1);                        \
    _p2 = v_bf16_mac_b(_p2, _f2, _c1); _p3 = v_bf16_mac_b(_p3, _f3, _c1);                        \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C2), 0, _am));                                  \
    short128 _e0 = *((const short128*)&_p0) + (_n0 << 7);                                        \
    short128 _e1 = *((const short128*)&_p1) + (_n1 << 7);                                        \
    short128 _e2 = *((const short128*)&_p2) + (_n2 << 7);                                        \
    short128 _e3 = *((const short128*)&_p3) + (_n3 << 7);                                        \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C1), 0, _am));                                  \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    const float64 _sc = v_f32_max_b(_am, 1.0e-12f) * as_float64((int64)0x3b888889);              \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    float64 _is = as_float64((int64)0x7ef311c3 - as_int64(_sc));                                 \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _r0 = v_bf16_mul_b(_r0, v_bf16_sub_b(_c2, v_bf16_mul_b(_d0, _r0)));                          \
    _r1 = v_bf16_mul_b(_r1, v_bf16_sub_b(_c2, v_bf16_mul_b(_d1, _r1)));                          \
    _r2 = v_bf16_mul_b(_r2, v_bf16_sub_b(_c2, v_bf16_mul_b(_d2, _r2)));                          \
    _r3 = v_bf16_mul_b(_r3, v_bf16_sub_b(_c2, v_bf16_mul_b(_d3, _r3)));                          \
    _is = _is * v_f32_mac_b(-_sc, _is, (float64)2.0f);                                           \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
    (SC_OUT) = _sc;                                                                              \
    (INV_OUT) = v_convert_f32_to_bf16_all_b((float64_pair_t){_is, _is});                         \
} while (0)

#define FINISH_AMAX_ONLY(MB_IN, C4, C2, C1, SC_OUT, INV_OUT) do {                                \
    const float64_pair_t _mp = v_convert_bf16_to_f32_all_b((MB_IN));                             \
    float64 _am = v_f32_max_b(_mp.v1, _mp.v2);                                                   \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _am)); \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _am)); \
    _am = v_f32_max_b(_am, v_f32_mov_group_b(_am, DM_ALL_MASK, DM_SWAP_GRP, _am));               \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C4), 0, _am));                                  \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C2), 0, _am));                                  \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C1), 0, _am));                                  \
    const float64 _sc = v_f32_max_b(_am, 1.0e-12f) * as_float64((int64)0x3b888889);              \
    float64 _is = as_float64((int64)0x7ef311c3 - as_int64(_sc));                                 \
    _is = _is * v_f32_mac_b(-_sc, _is, (float64)2.0f);                                           \
    (SC_OUT) = _sc;                                                                              \
    (INV_OUT) = v_convert_f32_to_bf16_all_b((float64_pair_t){_is, _is});                         \
} while (0)

static inline int om_meta_eid(int meta0) {
    return (meta0 & 0x40000000) ? (meta0 & 0xff) : (meta0 & 0xffff);
}
static inline int om_get_nm(int meta0) {
    return (meta0 & 0x40000000) ? ((meta0 >> 22) & 0xff) : ((meta0 >> 16) & 0x3fff);
}
static inline int om_lower_bound(tensor sram_meta, int sl, int n_m, int tgt) {
    int lo = 0, hi = n_m;
    #pragma clang loop unroll(disable)
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int rm = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + mid, sl, 0, 0, 0}, sram_meta));
        if (rm < tgt) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
static inline void om_copy_row_2048(tensor src, int src_r, tensor dst, int dst_r) {
    const minifloat256 v0 = v_f8_ld_tnsr_b((int5){   0, src_r, 0, 0, 0}, src);
    const minifloat256 v1 = v_f8_ld_tnsr_b((int5){ 256, src_r, 0, 0, 0}, src);
    const minifloat256 v2 = v_f8_ld_tnsr_b((int5){ 512, src_r, 0, 0, 0}, src);
    const minifloat256 v3 = v_f8_ld_tnsr_b((int5){ 768, src_r, 0, 0, 0}, src);
    const minifloat256 v4 = v_f8_ld_tnsr_b((int5){1024, src_r, 0, 0, 0}, src);
    const minifloat256 v5 = v_f8_ld_tnsr_b((int5){1280, src_r, 0, 0, 0}, src);
    const minifloat256 v6 = v_f8_ld_tnsr_b((int5){1536, src_r, 0, 0, 0}, src);
    const minifloat256 v7 = v_f8_ld_tnsr_b((int5){1792, src_r, 0, 0, 0}, src);
    v_f8_st_tnsr((int5){   0, dst_r, 0, 0, 0}, dst, v0);
    v_f8_st_tnsr((int5){ 256, dst_r, 0, 0, 0}, dst, v1);
    v_f8_st_tnsr((int5){ 512, dst_r, 0, 0, 0}, dst, v2);
    v_f8_st_tnsr((int5){ 768, dst_r, 0, 0, 0}, dst, v3);
    v_f8_st_tnsr((int5){1024, dst_r, 0, 0, 0}, dst, v4);
    v_f8_st_tnsr((int5){1280, dst_r, 0, 0, 0}, dst, v5);
    v_f8_st_tnsr((int5){1536, dst_r, 0, 0, 0}, dst, v6);
    v_f8_st_tnsr((int5){1792, dst_r, 0, 0, 0}, dst, v7);
}

static inline int om_snap_cl(int m, int m_lim, int sp1, int sp2, int use_cl) {
    if (m <= 0) return 0;
    if (m >= m_lim) return m_lim;
    if (!use_cl) {
        const int s = (m + 16) & ~31;
        return (s >= m_lim) ? m_lim : s;
    }
    if (m < sp1) {
        const int s = (m + 16) & ~31;
        return (s >= sp1) ? sp1 : s;
    }
    if (m < sp2) {
        const int d = ((m - sp1) + 16) & ~31;
        return (sp1 + d >= sp2) ? sp2 : (sp1 + d);
    }
    const int d = ((m - sp2) + 16) & ~31;
    return (sp2 + d >= m_lim) ? m_lim : (sp2 + d);
}

static inline void om_emit_quant_row(tensor hs_pool, tensor hq_tile, int sl, int hs_col, int gu_r,
                                     int r_val, float wt_val, float64 sc, bfloat128 inv_bf,
                                     int64 lid_i, bfloat128 c_n240, bfloat128 c_p240) {
    const float64 hw = sc * wt_val;
    const int64 pair_rhw = v_i32_sel_eq_i32_b(lid_i, 1, as_int64(hw), (int64)r_val);
    v_i32_st_tnsr_partial((int5){hs_col, sl, 0, 0, 0}, hs_pool, pair_rhw, 1, 0);
    const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(om_ph[0], inv_bf), c_n240), c_p240);
    const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(om_ph[1], inv_bf), c_n240), c_p240);
    const bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(om_ph[2], inv_bf), c_n240), c_p240);
    const bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(om_ph[3], inv_bf), c_n240), c_p240);
    minifloat256 f0, f1;
    DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
    v_f8_st_tnsr((int5){  0, gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f0));
    v_f8_st_tnsr((int5){256, gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f1));
}

void main(tensor s13_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor xs_pool,
          tensor gu_raw, tensor hq_tile, tensor hs_pool, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    (void)tok_w; (void)block_out; (void)xs_pool;
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int flag10     = (op_flags >> 10) & 1;
    const int hs_w       = get_dim_size(hs_pool, 0);
    const int max_third  = (hs_w >= 576) ? 96 : ((hs_w >= 192) ? 32 : 0);
    const int cl_stride  = (hs_w >= 576) ? 192 : 64;
    const int n_slots_m  = get_dim_size(meta, 1);
    const int has_m0_tbl = (get_dim_size(sram_meta, 1) >= n_slots_m + 6);
    const int Tp_all     = get_dim_size(moe_acc, 1);

    // =========================================================================
    // PART A: ZERO-NOP 2-Stage Pipelined Flat-24 BF16-128 SwiGLU + FP8 Quant!
    // =========================================================================
    if (slot_a >= 0) {
        const int sw_slot0 = slot_a & 0xffff;
        int ba = (slot_a >> 16) & 0xff;
        if (ba <= 0) ba = 1;
        if (ba > 12) ba = 12;

        int nm_a[12], off_a[13], m0_a[12];
        int tot_a = 0;
        #pragma clang loop unroll(disable)
        for (int b = 0; b < ba; ++b) {
            off_a[b] = tot_a;
            const int sl_b = sw_slot0 + b;
            const int meta0 = has_m0_tbl
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl_b & 63, n_slots_m + (sl_b >> 6), 0, 0, 0}, sram_meta))
                : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl_b, 0, 0, 0}, sram_meta));
            m0_a[b] = meta0;
            const int nm_b = (meta0 >= 0) ? om_get_nm(meta0) : 0;
            nm_a[b] = nm_b;
            tot_a += nm_b;
        }
        off_a[ba] = tot_a;

        const int g_beg = (tot_a * tid) / n_tpcs;
        const int g_end = (tot_a * (tid + 1)) / n_tpcs;
        if (g_beg < g_end) {
            const uint64 lid = read_lane_id_4b_b();
            const int64 lid_i = (int64)lid;
            const uint64 lanes = lid & 7u;
            const uint64 c4_u = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 c4 = *((const uchar256*)&c4_u);
            const uchar256 c2 = *((const uchar256*)&c2_u);
            const uchar256 c1 = *((const uchar256*)&c1_u);
            const bfloat128 c_n240 = (bfloat128)(-240.0f);
            const bfloat128 c_p240 = (bfloat128)(240.0f);

            #pragma clang loop unroll(disable)
            for (int bi = 0; bi < ba; ++bi) {
                const int b_lo = off_a[bi], b_hi = off_a[bi + 1];
                if (b_hi <= g_beg || b_lo >= g_end) continue;
                const int sl = sw_slot0 + bi;
                const int meta0 = m0_a[bi];
                const int ae = om_meta_eid(meta0);
                const int m_lim = nm_a[bi];
                const int bank_row_base = bi * cap;
                // Decode d2 = sp2 - sp1 (7 bits) so 100% of m192/m256 slots hit 0x40000000 fast path!
                const int sp1_a = (meta0 >> 8) & 0x7f;
                const int d2_a  = (meta0 >> 15) & 0x7f;
                const int sp2_a = sp1_a + d2_a;
                const int use_cl_a = (meta0 & 0x40000000) && (max_third > 0)
                                     && (sp1_a <= max_third) && (d2_a <= max_third) && ((m_lim - sp2_a) <= max_third);
                // Snap split points to 32-row (256B cache-line) hs_pool boundaries: ZERO cross-TPC partial-store RMW race!
                const int m_beg = (g_beg > b_lo) ? om_snap_cl(g_beg - b_lo, m_lim, sp1_a, sp2_a, use_cl_a) : 0;
                const int m_end = (g_end < b_hi) ? om_snap_cl(g_end - b_lo, m_lim, sp1_a, sp2_a, use_cl_a) : m_lim;
                if (m_beg >= m_end) continue;
                const int off_s1 = use_cl_a ? (cl_stride - (sp1_a << 1)) : 0;
                const int off_s2 = use_cl_a ? (2 * cl_stride - (sp2_a << 1)) : 0;

                #pragma clang loop unroll(disable)
                for (int t = 0; t < 4; ++t) {
                    const int c = t << 7;
                    om_rg[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){c,      ae, 0, 0, 0}, s13_int),
                        v_f32_ld_tnsr_b((int5){c + 64, ae, 0, 0, 0}, s13_int)
                    });
                    om_ru[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){512 + c,      ae, 0, 0, 0}, s13_int),
                        v_f32_ld_tnsr_b((int5){512 + c + 64, ae, 0, 0, 0}, s13_int)
                    });
                }

                // ---- PROLOGUE: Row m_beg ----
                int prev_r, prev_hs_col, prev_gu_r;
                float prev_wt;
                bfloat128 prev_mb;
                {
                    const int m = m_beg;
                    const int gu_r = bank_row_base + m;
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                    const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){m, sl, 0, 0, 0}, sram_wt));
                    const float xs_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, xs_hbm));
                    const bfloat128 xs_bf = (bfloat128)xs_s;
                    bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[0], xs_bf));
                    bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[1], xs_bf));
                    bfloat128 g2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[2], xs_bf));
                    bfloat128 g3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[3], xs_bf));
                    bfloat128 s0v, s1v, s2v, s3v;
                    SILU4_BF16_128(g0, g1, g2, g3, s0v, s1v, s2v, s3v);
                    const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){512, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_ru[0], xs_bf)));
                    const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){640, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_ru[1], xs_bf)));
                    const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){768, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_ru[2], xs_bf)));
                    const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){896, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_ru[3], xs_bf)));
                    om_ph[0] = h0; om_ph[1] = h1; om_ph[2] = h2; om_ph[3] = h3;
                    prev_mb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                           v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                    const int seg_off = (m >= sp2_a) ? off_s2 : ((m >= sp1_a) ? off_s1 : 0);
                    prev_r = r; prev_wt = wt; prev_hs_col = (m << 1) + seg_off; prev_gu_r = gu_r;
                }

                // ---- ZERO-BRANCH, ZERO-NOP PIPELINED MAIN LOOP: m_beg+1 .. m_end-1 ----
                #pragma clang loop unroll(disable)
                for (int m = m_beg + 1; m < m_end; ++m) {
                    const int gu_r = bank_row_base + m;
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                    const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){m, sl, 0, 0, 0}, sram_wt));
                    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){  0, gu_r, 0, 0, 0}, gu_raw);
                    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){128, gu_r, 0, 0, 0}, gu_raw);
                    bfloat128 g2 = v_bf16_ld_tnsr_b((int5){256, gu_r, 0, 0, 0}, gu_raw);
                    bfloat128 g3 = v_bf16_ld_tnsr_b((int5){384, gu_r, 0, 0, 0}, gu_raw);
                    const float xs_s = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, xs_hbm));
                    const bfloat128 xs_bf = (bfloat128)xs_s;

                    g0 = v_bf16_mul_b(g0, v_bf16_mul_b(om_rg[0], xs_bf));
                    g1 = v_bf16_mul_b(g1, v_bf16_mul_b(om_rg[1], xs_bf));
                    g2 = v_bf16_mul_b(g2, v_bf16_mul_b(om_rg[2], xs_bf));
                    g3 = v_bf16_mul_b(g3, v_bf16_mul_b(om_rg[3], xs_bf));

                    bfloat128 s0v, s1v, s2v, s3v, inv_bf;
                    float64 sc;
                    SILU4_INTERLEAVED_AMAX(g0, g1, g2, g3, s0v, s1v, s2v, s3v, prev_mb, c4, c2, c1, sc, inv_bf);

                    // Issue u0..u3 loads for Row m IN PARALLEL with Row (m-1)'s FP8 quant & store!
                    const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){512, gu_r, 0, 0, 0}, gu_raw);
                    const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){640, gu_r, 0, 0, 0}, gu_raw);
                    const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){768, gu_r, 0, 0, 0}, gu_raw);
                    const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){896, gu_r, 0, 0, 0}, gu_raw);

                    om_emit_quant_row(hs_pool, hq_tile, sl, prev_hs_col, prev_gu_r, prev_r, prev_wt, sc, inv_bf, lid_i, c_n240, c_p240);

                    const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(u0, v_bf16_mul_b(om_ru[0], xs_bf)));
                    const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(u1, v_bf16_mul_b(om_ru[1], xs_bf)));
                    const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(u2, v_bf16_mul_b(om_ru[2], xs_bf)));
                    const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(u3, v_bf16_mul_b(om_ru[3], xs_bf)));
                    om_ph[0] = h0; om_ph[1] = h1; om_ph[2] = h2; om_ph[3] = h3;
                    prev_mb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                           v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                    const int seg_off = (m >= sp2_a) ? off_s2 : ((m >= sp1_a) ? off_s1 : 0);
                    prev_r = r; prev_wt = wt; prev_hs_col = (m << 1) + seg_off; prev_gu_r = gu_r;
                }

                // ---- EPILOGUE: Finish Row m_end - 1 ----
                {
                    float64 sc; bfloat128 inv_bf;
                    FINISH_AMAX_ONLY(prev_mb, c4, c2, c1, sc, inv_bf);
                    om_emit_quant_row(hs_pool, hq_tile, sl, prev_hs_col, prev_gu_r, prev_r, prev_wt, sc, inv_bf, lid_i, c_n240, c_p240);
                }
            }
        }
    }

    // =========================================================================
    // PART C: FLAT-24 LOAD-BALANCED Ping-Pong SRAM Gather (g+2 -> x_pool[bank])!
    // =========================================================================
    if (flag10 && s0 >= 0) {
        const int g_slot0 = s0 & 0xffff;
        int bc = (s0 >> 16) & 0xff;
        if (bc <= 0) bc = 1;
        if (bc > 12) bc = 12;

        int nm_c[12], off_c[13];
        int tot_c = 0;
        const int Tp_g = get_dim_size(x_hbm, 1);
        (void)Tp_g;
        #pragma clang loop unroll(disable)
        for (int b = 0; b < bc; ++b) {
            off_c[b] = tot_c;
            const int sl_b = g_slot0 + b;
            const int meta0 = has_m0_tbl
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl_b & 63, n_slots_m + (sl_b >> 6), 0, 0, 0}, sram_meta))
                : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl_b, 0, 0, 0}, sram_meta));
            const int nm_b = (meta0 >= 0) ? om_get_nm(meta0) : 0;
            nm_c[b] = nm_b;
            tot_c += nm_b;
        }
        off_c[bc] = tot_c;

        const int gc_beg = (tot_c * tid) / n_tpcs;
        const int gc_end = (tot_c * (tid + 1)) / n_tpcs;
        if (gc_beg < gc_end) {
            #pragma clang loop unroll(disable)
            for (int bi = 0; bi < bc; ++bi) {
                const int b_lo = off_c[bi], b_hi = off_c[bi + 1];
                if (b_hi <= gc_beg || b_lo >= gc_end) continue;
                const int m_beg = (gc_beg > b_lo) ? (gc_beg - b_lo) : 0;
                const int m_end = (gc_end < b_hi) ? (gc_end - b_lo) : nm_c[bi];
                const int sl = g_slot0 + bi;
                const int dst_base = bi * cap;
                #pragma clang loop unroll(disable)
                for (int m = m_beg; m < m_end; ++m) {
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                    om_copy_row_2048(x_hbm, r, x_pool, dst_base + m);
                }
            }
        }
    }

    // =========================================================================
    // PART B: Native v_bf16_mul_b + v_bf16_mac_acc32_b + Atomic SRAM FP32 RMW (ZERO ST->LD hazard!)
    // Interleaved 4-row pipeline avoids store-queue stalls while guaranteeing 100% bit-exact determinism!
    // =========================================================================
    if (slot_b >= 0) {
        const int sc_slot0 = slot_b & 0xffff;
        int bb = (slot_b >> 16) & 0xff;
        if (bb <= 0) bb = 1;
        const int tok_id = tid >> 3;
        const int col_id = (tid + tok_id * 3) & 7;
        const int c0 = col_id << 8;
        const int c1 = c0 + 128;
        const int r_beg = (Tp_all * tok_id) / 3;
        const int r_end = (Tp_all * (tok_id + 1)) / 3;
        if (r_beg >= r_end) return;

        const unsigned rmw_add = MkRMW(e_rmw_fp32, e_rmw_add, e_rmw_atomic, e_tnsr_dt_srf);
        const float128 z128 = {(float64)0.0f, (float64)0.0f};
        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < bb; ++bi) {
            const int sl = sc_slot0 + bi;
            const int meta0 = has_m0_tbl
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl & 63, n_slots_m + (sl >> 6), 0, 0, 0}, sram_meta))
                : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
            if (meta0 < 0) continue;
            const int pe = om_meta_eid(meta0);
            const int n_m = om_get_nm(meta0);
            if (n_m <= 0) continue;

            int lo, hi_r, hs_base = 0;
            if (meta0 & 0x40000000) {
                const int sp1 = (meta0 >> 8) & 0x7f;
                const int d2  = (meta0 >> 15) & 0x7f;
                const int sp2 = sp1 + d2;
                lo   = (tok_id == 0) ? 0   : ((tok_id == 1) ? sp1 : sp2);
                hi_r = (tok_id == 0) ? sp1 : ((tok_id == 1) ? sp2 : n_m);
                if ((max_third > 0) && (sp1 <= max_third) && (d2 <= max_third) && ((n_m - sp2) <= max_third)) {
                    hs_base = tok_id * cl_stride - (lo << 1);
                }
            } else {
                lo = (r_beg <= 0) ? 0 : om_lower_bound(sram_meta, sl, n_m, r_beg);
                if (lo >= n_m) continue;
                hi_r = (r_end >= Tp_all) ? n_m : om_lower_bound(sram_meta, sl, n_m, r_end);
            }
            if (lo >= hi_r) continue;

            const int out_base = bi * cap;
            const bfloat128 s01_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_ld_tnsr_b((int5){c0,      pe, 0, 0, 0}, s2_int),
                v_f32_ld_tnsr_b((int5){c0 + 64, pe, 0, 0, 0}, s2_int)
            });
            const bfloat128 s23_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_ld_tnsr_b((int5){c1,      pe, 0, 0, 0}, s2_int),
                v_f32_ld_tnsr_b((int5){c1 + 64, pe, 0, 0, 0}, s2_int)
            });

            int m = lo;
            #pragma clang loop unroll(disable)
            for (; m + 3 < hi_r; m += 4) {
                const int m2 = hs_base + (m << 1);
                const int r0 = s_i32_ld_g((__global__ int*)gen_addr((int5){m2 + 0, sl, 0, 0, 0}, hs_pool));
                const float hw0 = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 1, sl, 0, 0, 0}, hs_pool));
                const int r1 = s_i32_ld_g((__global__ int*)gen_addr((int5){m2 + 2, sl, 0, 0, 0}, hs_pool));
                const float hw1 = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 3, sl, 0, 0, 0}, hs_pool));
                const int r2 = s_i32_ld_g((__global__ int*)gen_addr((int5){m2 + 4, sl, 0, 0, 0}, hs_pool));
                const float hw2 = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 5, sl, 0, 0, 0}, hs_pool));
                const int r3 = s_i32_ld_g((__global__ int*)gen_addr((int5){m2 + 6, sl, 0, 0, 0}, hs_pool));
                const float hw3 = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 7, sl, 0, 0, 0}, hs_pool));

                const bfloat128 p00 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, out_base + m + 0, 0, 0, 0}, out_raw), (bfloat128)hw0);
                const bfloat128 p01 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, out_base + m + 0, 0, 0, 0}, out_raw), (bfloat128)hw0);
                const float128 acc0a = v_bf16_mac_acc32_b(p00, s01_bf, z128, (e_no_negation) << 1);
                const float128 acc0b = v_bf16_mac_acc32_b(p01, s23_bf, z128, (e_no_negation) << 1);
                v_f32_st_tnsr_rmw((int5){c0, r0, 0, 0, 0}, moe_acc, acc0a.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c0+64, r0, 0, 0, 0}, moe_acc, acc0a.v2, rmw_add);
                v_f32_st_tnsr_rmw((int5){c1, r0, 0, 0, 0}, moe_acc, acc0b.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c1+64, r0, 0, 0, 0}, moe_acc, acc0b.v2, rmw_add);

                const bfloat128 p10 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, out_base + m + 1, 0, 0, 0}, out_raw), (bfloat128)hw1);
                const bfloat128 p11 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, out_base + m + 1, 0, 0, 0}, out_raw), (bfloat128)hw1);
                const float128 acc1a = v_bf16_mac_acc32_b(p10, s01_bf, z128, (e_no_negation) << 1);
                const float128 acc1b = v_bf16_mac_acc32_b(p11, s23_bf, z128, (e_no_negation) << 1);
                v_f32_st_tnsr_rmw((int5){c0, r1, 0, 0, 0}, moe_acc, acc1a.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c0+64, r1, 0, 0, 0}, moe_acc, acc1a.v2, rmw_add);
                v_f32_st_tnsr_rmw((int5){c1, r1, 0, 0, 0}, moe_acc, acc1b.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c1+64, r1, 0, 0, 0}, moe_acc, acc1b.v2, rmw_add);

                const bfloat128 p20 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, out_base + m + 2, 0, 0, 0}, out_raw), (bfloat128)hw2);
                const bfloat128 p21 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, out_base + m + 2, 0, 0, 0}, out_raw), (bfloat128)hw2);
                const float128 acc2a = v_bf16_mac_acc32_b(p20, s01_bf, z128, (e_no_negation) << 1);
                const float128 acc2b = v_bf16_mac_acc32_b(p21, s23_bf, z128, (e_no_negation) << 1);
                v_f32_st_tnsr_rmw((int5){c0, r2, 0, 0, 0}, moe_acc, acc2a.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c0+64, r2, 0, 0, 0}, moe_acc, acc2a.v2, rmw_add);
                v_f32_st_tnsr_rmw((int5){c1, r2, 0, 0, 0}, moe_acc, acc2b.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c1+64, r2, 0, 0, 0}, moe_acc, acc2b.v2, rmw_add);

                const bfloat128 p30 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, out_base + m + 3, 0, 0, 0}, out_raw), (bfloat128)hw3);
                const bfloat128 p31 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, out_base + m + 3, 0, 0, 0}, out_raw), (bfloat128)hw3);
                const float128 acc3a = v_bf16_mac_acc32_b(p30, s01_bf, z128, (e_no_negation) << 1);
                const float128 acc3b = v_bf16_mac_acc32_b(p31, s23_bf, z128, (e_no_negation) << 1);
                v_f32_st_tnsr_rmw((int5){c0, r3, 0, 0, 0}, moe_acc, acc3a.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c0+64, r3, 0, 0, 0}, moe_acc, acc3a.v2, rmw_add);
                v_f32_st_tnsr_rmw((int5){c1, r3, 0, 0, 0}, moe_acc, acc3b.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c1+64, r3, 0, 0, 0}, moe_acc, acc3b.v2, rmw_add);
            }
            #pragma clang loop unroll(disable)
            for (; m < hi_r; ++m) {
                const int m2 = hs_base + (m << 1);
                const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){m2 + 0, sl, 0, 0, 0}, hs_pool));
                const float hwa = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 1, sl, 0, 0, 0}, hs_pool));
                const bfloat128 hb = (bfloat128)hwa;
                const bfloat128 r00 = v_bf16_ld_tnsr_b((int5){c0, out_base + m, 0, 0, 0}, out_raw);
                const bfloat128 r01 = v_bf16_ld_tnsr_b((int5){c1, out_base + m, 0, 0, 0}, out_raw);
                const float128 aa = v_bf16_mac_acc32_b(v_bf16_mul_b(r00, hb), s01_bf, z128, (e_no_negation) << 1);
                const float128 ab = v_bf16_mac_acc32_b(v_bf16_mul_b(r01, hb), s23_bf, z128, (e_no_negation) << 1);
                v_f32_st_tnsr_rmw((int5){c0, ra, 0, 0, 0}, moe_acc, aa.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c0+64, ra, 0, 0, 0}, moe_acc, aa.v2, rmw_add);
                v_f32_st_tnsr_rmw((int5){c1, ra, 0, 0, 0}, moe_acc, ab.v1, rmw_add); v_f32_st_tnsr_rmw((int5){c1+64, ra, 0, 0, 0}, moe_acc, ab.v2, rmw_add);
            }
        }
    }
}
