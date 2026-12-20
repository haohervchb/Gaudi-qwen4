// SPDX-License-Identifier: Apache-2.0
// Prefill v2 ULTRA-FAST MoE SwiGLU+Quant + Native BF16 Atomic RMW ScatterAdd + 2-Row Gather (`opt_pf_moe_swsc.o`):
//   1. Native BF16 Atomic RMW `moe_acc` (`BF16 [2048, T]` = 16 MiB @ T=4096!):
//        - Cuts Part B atomic RMW instructions & SRAM traffic 2x (2x v_bf16_st_tnsr_rmw vs 4x v_f32_st_tnsr_rmw)!
//        - Frees 16 MiB SRAM @ T=4096 -> x_sram (8 MiB) + s2_sram (2 MiB) + sb=6 (G=43 = 1 SINGLE WAVE!) all fit!
//   2. 16-Row Compact-Chunk 4-Bank `hs_wr`/`hs_rd` (`I32 [1024, super_b]`, 192 KiB total):
//        - Direct 16-row chunk load balance across 24 TPCs (exact 32 rows/TPC @ sb=6, nm=128; exact 16 @ sb=3)!
//        - 128B dense cache lines in Part B + 1 FULL non-partial 256B store per 16 rows in Part A!
//   3. xs factored out of up-proj (-4 mul.bf16/row) + 10-op BF16 SiLU + 1-row lookahead + 2-row Gather!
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

#define SILU4_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                          \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1 = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                \
    const short128 _cbias = (short128)0x3f7b, _cmag = (short128)0x7ef0;                          \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;         \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;         \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;         \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;         \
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
    _r0 = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                \
    _r1 = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                \
    _r2 = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                \
    _r3 = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
} while (0)

#define SILU4_FAST_INTERLEAVED_AMAX(x0, x1, x2, x3, o0, o1, o2, o3, MB_IN, C4, C2, C1, SC_OUT, INV_OUT) do { \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1 = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                \
    const short128 _cbias = (short128)0x3f7b, _cmag = (short128)0x7ef0;                          \
    const float64_pair_t _mp = v_convert_bf16_to_f32_all_b((MB_IN));                             \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    float64 _am = v_f32_max_b(_mp.v1, _mp.v2);                                                   \
    bfloat128 _t0 = v_bf16_mul_b(_z0, _cm128), _t1 = v_bf16_mul_b(_z1, _cm128);                  \
    bfloat128 _t2 = v_bf16_mul_b(_z2, _cm128), _t3 = v_bf16_mul_b(_z3, _cm128);                  \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _am)); \
    short128 _e0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE) + _cbias;                               \
    short128 _e1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE) + _cbias;                               \
    short128 _e2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE) + _cbias;                               \
    short128 _e3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE) + _cbias;                               \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _am)); \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    _am = v_f32_max_b(_am, v_f32_mov_group_b(_am, DM_ALL_MASK, DM_SWAP_GRP, _am));               \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C4), 0, _am));                                  \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C2), 0, _am));                                  \
    bfloat128 _q0 = v_bf16_mac_b(_d0, _r0, _c2, SW_NEG), _q1 = v_bf16_mac_b(_d1, _r1, _c2, SW_NEG); \
    bfloat128 _q2 = v_bf16_mac_b(_d2, _r2, _c2, SW_NEG), _q3 = v_bf16_mac_b(_d3, _r3, _c2, SW_NEG); \
    _am = v_f32_max_b(_am, v_f32_shuffle_b(_am, (C1), 0, _am));                                  \
    _r0 = v_bf16_mul_b(_r0, _q0); _r1 = v_bf16_mul_b(_r1, _q1);                                  \
    _r2 = v_bf16_mul_b(_r2, _q2); _r3 = v_bf16_mul_b(_r3, _q3);                                  \
    const float64 _sc = v_f32_max_b(_am, 1.0e-12f) * as_float64((int64)0x3b888889);              \
    float64 _is = as_float64((int64)0x7ef311c3 - as_int64(_sc));                                 \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
    _is = _is * v_f32_mac_b(_sc, _is, (float64)2.0f, SW_NEG);                                    \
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
    _is = _is * v_f32_mac_b(_sc, _is, (float64)2.0f, SW_NEG);                                    \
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

static inline void om_quant_hq_fast(tensor hq_tile, int gu_r, bfloat128 inv_bf) {
    const bfloat128 q0 = v_bf16_mul_b(om_ph[0], inv_bf);
    const bfloat128 q1 = v_bf16_mul_b(om_ph[1], inv_bf);
    const bfloat128 q2 = v_bf16_mul_b(om_ph[2], inv_bf);
    const bfloat128 q3 = v_bf16_mul_b(om_ph[3], inv_bf);
    minifloat256 f0, f1;
    DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
    v_f8_st_tnsr((int5){  0, gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f0));
    v_f8_st_tnsr((int5){256, gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f1));
}

void main(tensor s13_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor hs_rd,
          tensor gu_raw, tensor hq_tile, tensor hs_wr, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    (void)tok_w; (void)block_out;
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int flag10     = (op_flags >> 10) & 1;
    const int n_slots_m  = get_dim_size(meta, 1);
    const int has_m0_tbl = (get_dim_size(sram_meta, 1) >= n_slots_m + 6);
    const int Tp_all     = get_dim_size(moe_acc, 1);

    // =========================================================================
    // PART A: Direct 16-Row Chunk Load Balance + xs-Factored Fast SiLU + 1-Row Lookahead!
    // =========================================================================
    if (slot_a >= 0) {
        const int sw_slot0 = slot_a & 0xffff;
        int ba = (slot_a >> 16) & 0xff;
        if (ba <= 0) ba = 1;
        if (ba > 12) ba = 12;

        int nm_a[12], off_ch[13], m0_a[12];
        int tot_ch = 0;
        #pragma clang loop unroll(disable)
        for (int b = 0; b < ba; ++b) {
            off_ch[b] = tot_ch;
            const int sl_b = sw_slot0 + b;
            const int meta0 = has_m0_tbl
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl_b & 63, n_slots_m + (sl_b >> 6), 0, 0, 0}, sram_meta))
                : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl_b, 0, 0, 0}, sram_meta));
            m0_a[b] = meta0;
            const int nm_b = (meta0 >= 0) ? om_get_nm(meta0) : 0;
            nm_a[b] = nm_b;
            tot_ch += (nm_b + 15) >> 4;
        }
        off_ch[ba] = tot_ch;

        const int gc_beg = (tot_ch * tid) / n_tpcs;
        const int gc_end = (tot_ch * (tid + 1)) / n_tpcs;
        if (gc_beg < gc_end) {
            const uint64 lid = read_lane_id_4b_b();
            const int64 lid_i = *((const int64*)&lid);
            const uint64 lanes = lid & 7u;
            const uint64 c4_u = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 c4 = *((const uchar256*)&c4_u);
            const uchar256 c2 = *((const uchar256*)&c2_u);
            const uchar256 c1 = *((const uchar256*)&c1_u);

            #pragma clang loop unroll(disable)
            for (int bi = 0; bi < ba; ++bi) {
                const int b_lo = off_ch[bi], b_hi = off_ch[bi + 1];
                if (b_hi <= gc_beg || b_lo >= gc_end) continue;
                const int sl = sw_slot0 + bi;
                const int meta0 = m0_a[bi];
                const int ae = om_meta_eid(meta0);
                const int m_lim = nm_a[bi];
                const int bank_row_base = bi * cap;
                const int c_lo = (gc_beg > b_lo) ? (gc_beg - b_lo) : 0;
                const int c_hi = (gc_end < b_hi) ? (gc_end - b_lo) : (b_hi - b_lo);
                const int m_beg = c_lo << 4;
                const int m_end_raw = c_hi << 4;
                const int m_end = (m_end_raw < m_lim) ? m_end_raw : m_lim;
                if (m_beg >= m_end) continue;

                // Prefetch sram_meta & sram_wt cache lines for this TPC's slice BEFORE loading s13_int!
                #pragma clang loop unroll(disable)
                for (int p = m_beg; p < m_end; p += 16) {
                    prefetch((__global__ void*)gen_addr((int5){1 + p, sl, 0, 0, 0}, sram_meta));
                    prefetch((__global__ void*)gen_addr((int5){p,     sl, 0, 0, 0}, sram_wt));
                }
                prefetch((__global__ void*)gen_addr((int5){m_end, sl, 0, 0, 0}, sram_meta));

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

                // Process in 16-row chunks: 1 FULL non-partial 256B store per chunk, ZERO inner branches!
                #pragma clang loop unroll(disable)
                for (int c_beg = m_beg; c_beg < m_end; c_beg += 16) {
                    const int c_end = (c_beg + 16 < m_end) ? (c_beg + 16) : m_end;
                    const int chunk_col = (c_beg >> 4) << 6;
                    // Non-blocking hardware prefetch of ALL 16 random xs_hbm[r] lines in parallel!
                    #pragma clang loop unroll(disable)
                    for (int k = c_beg; k < c_end; ++k) {
                        const int rk = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + k, sl, 0, 0, 0}, sram_meta));
                        prefetch((__global__ void*)gen_addr((int5){0, rk, 0, 0, 0}, xs_hbm));
                    }
                    int64 hs_vec = (int64)0;
                    int pair_col = 0;

                    int cur_r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c_beg, sl, 0, 0, 0}, sram_meta));
                    float cur_wt = s_f32_ld_g((__global__ float*)gen_addr((int5){c_beg, sl, 0, 0, 0}, sram_wt));
                    float cur_xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, cur_r, 0, 0, 0}, xs_hbm));

                    int prev_r, prev_gu_r;
                    float prev_wxs;
                    bfloat128 prev_mb;
                    {
                        const int gu_r = bank_row_base + c_beg;
                        const bfloat128 xs_bf = (bfloat128)cur_xs;
                        bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[0], xs_bf));
                        bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[1], xs_bf));
                        bfloat128 g2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[2], xs_bf));
                        bfloat128 g3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[3], xs_bf));
                        bfloat128 s0v, s1v, s2v, s3v;
                        SILU4_FAST(g0, g1, g2, g3, s0v, s1v, s2v, s3v);
                        // xs factored out of up-proj! h_tilde = SiLU(g) * (u_raw * ru), hw = sc * (wt * xs)
                        const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){512, gu_r, 0, 0, 0}, gu_raw), om_ru[0]));
                        const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){640, gu_r, 0, 0, 0}, gu_raw), om_ru[1]));
                        const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){768, gu_r, 0, 0, 0}, gu_raw), om_ru[2]));
                        const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){896, gu_r, 0, 0, 0}, gu_raw), om_ru[3]));
                        om_ph[0] = h0; om_ph[1] = h1; om_ph[2] = h2; om_ph[3] = h3;
                        prev_mb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                               v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                        prev_r = cur_r; prev_wxs = cur_wt * cur_xs; prev_gu_r = gu_r;
                    }

                    if (c_beg + 1 < c_end) {
                        cur_r  = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c_beg + 1, sl, 0, 0, 0}, sram_meta));
                        cur_wt = s_f32_ld_g((__global__ float*)gen_addr((int5){c_beg + 1, sl, 0, 0, 0}, sram_wt));
                        cur_xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, cur_r, 0, 0, 0}, xs_hbm));
                    }

                    #pragma clang loop unroll(disable)
                    for (int m = c_beg + 1; m < c_end; ++m) {
                        const int gu_r = bank_row_base + m;
                        const bfloat128 xs_bf = (bfloat128)cur_xs;
                        const int this_r = cur_r;
                        const float this_wxs = cur_wt * cur_xs;
                        const int next_m = (m + 1 < c_end) ? (m + 1) : m;
                        const int nxt_r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + next_m, sl, 0, 0, 0}, sram_meta));
                        const float nxt_wt = s_f32_ld_g((__global__ float*)gen_addr((int5){next_m, sl, 0, 0, 0}, sram_wt));

                        bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[0], xs_bf));
                        bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[1], xs_bf));
                        bfloat128 g2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[2], xs_bf));
                        bfloat128 g3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, gu_r, 0, 0, 0}, gu_raw), v_bf16_mul_b(om_rg[3], xs_bf));

                        bfloat128 s0v, s1v, s2v, s3v, inv_bf;
                        float64 sc;
                        SILU4_FAST_INTERLEAVED_AMAX(g0, g1, g2, g3, s0v, s1v, s2v, s3v, prev_mb, c4, c2, c1, sc, inv_bf);

                        cur_xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, nxt_r, 0, 0, 0}, xs_hbm));
                        cur_r = nxt_r; cur_wt = nxt_wt;

                        const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){512, gu_r, 0, 0, 0}, gu_raw);
                        const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){640, gu_r, 0, 0, 0}, gu_raw);
                        const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){768, gu_r, 0, 0, 0}, gu_raw);
                        const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){896, gu_r, 0, 0, 0}, gu_raw);

                        const float64 hw_v = sc * (float64)prev_wxs;
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, pair_col, (int64)prev_r, hs_vec);
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, pair_col + 1, as_int64(hw_v), hs_vec);
                        pair_col += 2;

                        // Interleave prev quant with current xs-factored h0..h3!
                        const bfloat128 q0 = v_bf16_mul_b(om_ph[0], inv_bf);
                        const bfloat128 q1 = v_bf16_mul_b(om_ph[1], inv_bf);
                        const bfloat128 q2 = v_bf16_mul_b(om_ph[2], inv_bf);
                        const bfloat128 q3 = v_bf16_mul_b(om_ph[3], inv_bf);
                        const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(u0, om_ru[0]));
                        const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(u1, om_ru[1]));
                        const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(u2, om_ru[2]));
                        const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(u3, om_ru[3]));
                        om_ph[0] = h0; om_ph[1] = h1; om_ph[2] = h2; om_ph[3] = h3;

                        minifloat256 f0, f1;
                        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
                        prev_mb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                               v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                        v_f8_st_tnsr((int5){  0, prev_gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f0));
                        v_f8_st_tnsr((int5){256, prev_gu_r, 0, 0, 0}, hq_tile, q4_clear_neg0_f8(f1));

                        prev_r = this_r; prev_wxs = this_wxs; prev_gu_r = gu_r;
                    }

                    {
                        float64 sc; bfloat128 inv_bf;
                        FINISH_AMAX_ONLY(prev_mb, c4, c2, c1, sc, inv_bf);
                        const float64 hw_v = sc * (float64)prev_wxs;
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, pair_col, (int64)prev_r, hs_vec);
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, pair_col + 1, as_int64(hw_v), hs_vec);
                        om_quant_hq_fast(hq_tile, prev_gu_r, inv_bf);
                        v_i32_st_tnsr((int5){chunk_col, bi, 0, 0, 0}, hs_wr, hs_vec);
                    }
                }
            }
        }
    }

    // =========================================================================
    // PART C: FLAT-24 2-Row Pipelined Ping-Pong Gather (g+2 -> x_pool[bank])!
    // =========================================================================
    if (flag10 && s0 >= 0) {
        const int g_slot0 = s0 & 0xffff;
        int bc = (s0 >> 16) & 0xff;
        if (bc <= 0) bc = 1;
        if (bc > 12) bc = 12;

        int nm_c[12], off_c[13];
        int tot_c = 0;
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
                for (int p = m_beg; p < m_end; p += 16) {
                    prefetch((__global__ void*)gen_addr((int5){1 + p, sl, 0, 0, 0}, sram_meta));
                }
                int m = m_beg;
                #pragma clang loop unroll(disable)
                for (; m + 1 < m_end; m += 2) {
                    const int r0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m,     sl, 0, 0, 0}, sram_meta));
                    const int r1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m + 1, sl, 0, 0, 0}, sram_meta));
                    om_copy_row_2048(x_hbm, r0, x_pool, dst_base + m);
                    om_copy_row_2048(x_hbm, r1, x_pool, dst_base + m + 1);
                }
                if (m < m_end) {
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                    om_copy_row_2048(x_hbm, r, x_pool, dst_base + m);
                }
            }
        }
    }

    // =========================================================================
    // PART B: NATIVE BF16 ATOMIC RMW ScatterAdd reading 16-row `hs_rd [1024, sb]`!
    //   2x FEWER atomic RMWs & 2x LESS SRAM traffic than FP32!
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

        const unsigned rmw_bf16 = MkRMW(e_rmw_bf16, e_rmw_add, e_rmw_atomic, e_tnsr_dt_srf);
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

            int lo, hi_r;
            if (meta0 & 0x40000000) {
                const int sp1 = (meta0 >> 8) & 0x7f;
                const int d2  = (meta0 >> 15) & 0x7f;
                const int sp2 = sp1 + d2;
                lo   = (tok_id == 0) ? 0   : ((tok_id == 1) ? sp1 : sp2);
                hi_r = (tok_id == 0) ? sp1 : ((tok_id == 1) ? sp2 : n_m);
            } else {
                lo = (r_beg <= 0) ? 0 : om_lower_bound(sram_meta, sl, n_m, r_beg);
                if (lo >= n_m) continue;
                hi_r = (r_end >= Tp_all) ? n_m : om_lower_bound(sram_meta, sl, n_m, r_end);
            }
            if (lo >= hi_r) continue;

            // Non-blocking hardware prefetch of ALL hs_rd cache lines for this expert while loading s2_int!
            {
                const int b_first = lo >> 4;
                const int b_last  = (hi_r - 1) >> 4;
                #pragma clang loop unroll(disable)
                for (int b = b_first; b <= b_last; ++b) {
                    const int bb_col = b << 6;
                    prefetch((__global__ void*)gen_addr((int5){bb_col +  0, bi, 0, 0, 0}, hs_rd));
                    prefetch((__global__ void*)gen_addr((int5){bb_col + 16, bi, 0, 0, 0}, hs_rd));
                }
            }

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
            while (m < hi_r) {
                const int blk_end = ((m + 16) & ~15);
                const int seg_end = (blk_end < hi_r) ? blk_end : hi_r;
                const int blk_base = (m >> 4) << 6;
                #pragma clang loop unroll(disable)
                for (; m + 3 < seg_end; m += 4) {
                    const int col0 = blk_base + ((m & 15) << 1);
                    const int r0  = s_i32_ld_g((__global__ int*)gen_addr((int5){col0 + 0, bi, 0, 0, 0}, hs_rd));
                    const float hw0 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0 + 1, bi, 0, 0, 0}, hs_rd));
                    const int r1  = s_i32_ld_g((__global__ int*)gen_addr((int5){col0 + 2, bi, 0, 0, 0}, hs_rd));
                    const float hw1 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0 + 3, bi, 0, 0, 0}, hs_rd));
                    const int r2  = s_i32_ld_g((__global__ int*)gen_addr((int5){col0 + 4, bi, 0, 0, 0}, hs_rd));
                    const float hw2 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0 + 5, bi, 0, 0, 0}, hs_rd));
                    const int r3  = s_i32_ld_g((__global__ int*)gen_addr((int5){col0 + 6, bi, 0, 0, 0}, hs_rd));
                    const float hw3 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0 + 7, bi, 0, 0, 0}, hs_rd));

                    const bfloat128 x00 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 0, 0, 0, 0}, out_raw);
                    const bfloat128 x01 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 0, 0, 0, 0}, out_raw);
                    const bfloat128 x10 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 1, 0, 0, 0}, out_raw);
                    const bfloat128 x11 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 1, 0, 0, 0}, out_raw);
                    const bfloat128 h0b = (bfloat128)hw0, h1b = (bfloat128)hw1;
                    const bfloat128 a00 = v_bf16_mul_b(v_bf16_mul_b(x00, h0b), s01_bf);
                    const bfloat128 a01 = v_bf16_mul_b(v_bf16_mul_b(x01, h0b), s23_bf);
                    const bfloat128 a10 = v_bf16_mul_b(v_bf16_mul_b(x10, h1b), s01_bf);
                    const bfloat128 a11 = v_bf16_mul_b(v_bf16_mul_b(x11, h1b), s23_bf);
                    v_bf16_st_tnsr_rmw((int5){c0, r0, 0, 0, 0}, moe_acc, a00, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c1, r0, 0, 0, 0}, moe_acc, a01, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c0, r1, 0, 0, 0}, moe_acc, a10, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c1, r1, 0, 0, 0}, moe_acc, a11, rmw_bf16);

                    const bfloat128 x20 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 2, 0, 0, 0}, out_raw);
                    const bfloat128 x21 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 2, 0, 0, 0}, out_raw);
                    const bfloat128 x30 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 3, 0, 0, 0}, out_raw);
                    const bfloat128 x31 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 3, 0, 0, 0}, out_raw);
                    const bfloat128 h2b = (bfloat128)hw2, h3b = (bfloat128)hw3;
                    const bfloat128 a20 = v_bf16_mul_b(v_bf16_mul_b(x20, h2b), s01_bf);
                    const bfloat128 a21 = v_bf16_mul_b(v_bf16_mul_b(x21, h2b), s23_bf);
                    const bfloat128 a30 = v_bf16_mul_b(v_bf16_mul_b(x30, h3b), s01_bf);
                    const bfloat128 a31 = v_bf16_mul_b(v_bf16_mul_b(x31, h3b), s23_bf);
                    v_bf16_st_tnsr_rmw((int5){c0, r2, 0, 0, 0}, moe_acc, a20, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c1, r2, 0, 0, 0}, moe_acc, a21, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c0, r3, 0, 0, 0}, moe_acc, a30, rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c1, r3, 0, 0, 0}, moe_acc, a31, rmw_bf16);
                }
                #pragma clang loop unroll(disable)
                for (; m < seg_end; ++m) {
                    const int col = blk_base + ((m & 15) << 1);
                    const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){col + 0, bi, 0, 0, 0}, hs_rd));
                    const float hwa = s_f32_ld_g((__global__ float*)gen_addr((int5){col + 1, bi, 0, 0, 0}, hs_rd));
                    const bfloat128 hb = (bfloat128)hwa;
                    const bfloat128 r00 = v_bf16_ld_tnsr_b((int5){c0, out_base + m, 0, 0, 0}, out_raw);
                    const bfloat128 r01 = v_bf16_ld_tnsr_b((int5){c1, out_base + m, 0, 0, 0}, out_raw);
                    v_bf16_st_tnsr_rmw((int5){c0, ra, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(r00, hb), s01_bf), rmw_bf16);
                    v_bf16_st_tnsr_rmw((int5){c1, ra, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(r01, hb), s23_bf), rmw_bf16);
                }
            }
        }
    }
}
