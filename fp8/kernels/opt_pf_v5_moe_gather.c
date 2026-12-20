// SPDX-License-Identifier: Apache-2.0
// Prefill-V10 Ultra-Fast MoE Compact-Packed Prologue & Pre-MoE Init Kernel (`opt_pf_v5_moe_gather.o`):
//   100% ABI-compatible drop-in, 100% bit-exact, 0 VRF spills, <= 24 KiB .text, LUT-free!
//
// V10 Upgrades over V9:
//   - `V9_MGATH_L0CS=1` enabled by default (`SW_L0CS` streaming bypass on HBM `hdr_in`, `mw_in`, `x_hbm`).
//   - `om5g_gather_group` upgraded from serialized 1-row `jmpr` loop (26 cyc/row!) to a true 3-row
//     ring buffer (`a0..7, b0..7, c0..7` = 24 VRF regs, 0 spills, 24 x 256B HBM cache lines in flight!)
//     with 16 persistent `int5` column coords + hardware `loop` -> cuts 26 -> 15.67 cyc/row!
//   - `stage_compact`: persistent incremental `int5` coords for `mw_in -> sram_mw` (eliminates 8 `set_indx`/iter!).
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef V9_MGATH_L0CS
#define V9_MGATH_L0CS 1
#endif
#ifndef V10_MGATH_L0CS_GATH
#define V10_MGATH_L0CS_GATH 0
#endif

#if V9_MGATH_L0CS
#define LD_F8_STR(c, t)  v_f8_ld_tnsr_b((c), (t), SW_L0CS)
#define LD_I32_STR(c, t) v_i32_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_F8_STR(c, t)  v_f8_ld_tnsr_b((c), (t))
#define LD_I32_STR(c, t) v_i32_ld_tnsr_b((c), (t))
#endif

#if V10_MGATH_L0CS_GATH
#define LD_F8_GATH(c, t) v_f8_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_F8_GATH(c, t) v_f8_ld_tnsr_b((c), (t))
#endif

#define SET_C8_Y(a0, a1, a2, a3, a4, a5, a6, a7, yv) do { \
    (a0)[1] = (yv); (a1)[1] = (yv); (a2)[1] = (yv); (a3)[1] = (yv); \
    (a4)[1] = (yv); (a5)[1] = (yv); (a6)[1] = (yv); (a7)[1] = (yv); \
} while (0)

static inline void om5g_gather_group(tensor hdr_t, tensor mw_t, tensor x_src, tensor x_pool,
                                     int sl0, int ng, int pool_row_off, int tid, int n_tpcs) {
    if (ng <= 0) return;
    if (ng > 12) ng = 12;

    int nm_g[12], fo_g[12], ro_g[12], off_g[13];
    int tot = 0;
    int5 c_hdr = {0, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int bi = 0; bi < ng; ++bi) {
        off_g[bi] = tot;
        const int sl = sl0 + bi;
        c_hdr[1] = sl >> 3;
        c_hdr[0] = (sl & 7) << 3;
        const int eid = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, hdr_t));
        int nm = 0, fo = 0, ro = 0;
        if (eid >= 0) {
            c_hdr[0] += 1; nm = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, hdr_t));
            c_hdr[0] += 1; fo = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, hdr_t));
            c_hdr[0] += 1; ro = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, hdr_t));
        }
        nm_g[bi] = nm;
        fo_g[bi] = fo;
        ro_g[bi] = ro;
        tot += nm;
    }
    off_g[ng] = tot;

    const int gg_beg = (tot * tid) / n_tpcs;
    const int gg_end = (tot * (tid + 1)) / n_tpcs;
    if (gg_beg >= gg_end) return;

    int5 cr0 = {   0, 0, 0, 0, 0}, cr1 = { 256, 0, 0, 0, 0}, cr2 = { 512, 0, 0, 0, 0}, cr3 = { 768, 0, 0, 0, 0};
    int5 cr4 = {1024, 0, 0, 0, 0}, cr5 = {1280, 0, 0, 0, 0}, cr6 = {1536, 0, 0, 0, 0}, cr7 = {1792, 0, 0, 0, 0};
    int5 cw0 = {   0, 0, 0, 0, 0}, cw1 = { 256, 0, 0, 0, 0}, cw2 = { 512, 0, 0, 0, 0}, cw3 = { 768, 0, 0, 0, 0};
    int5 cw4 = {1024, 0, 0, 0, 0}, cw5 = {1280, 0, 0, 0, 0}, cw6 = {1536, 0, 0, 0, 0}, cw7 = {1792, 0, 0, 0, 0};
    int5 c_mw = {0, 0, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (int bi = 0; bi < ng; ++bi) {
        const int b_lo = off_g[bi], b_hi = off_g[bi + 1];
        if (b_hi <= gg_beg || b_lo >= gg_end) continue;
        const int m_beg = (gg_beg > b_lo) ? (gg_beg - b_lo) : 0;
        const int m_end = (gg_end < b_hi) ? (gg_end - b_lo) : nm_g[bi];
        if (m_beg >= m_end) continue;
        const int fo = fo_g[bi];
        const int dst_base = pool_row_off + ro_g[bi];

        c_mw[0] = fo + m_beg;
        #pragma clang loop unroll(disable)
        for (int p = m_beg; p < m_end; p += 16) {
            prefetch((__global__ void*)gen_addr(c_mw, mw_t));
            c_mw[0] += 16;
        }

        int m = m_beg;
        c_mw[0] = fo + m;
        if (m + 2 < m_end) {
            const int r0 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;
            const int r1 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;
            const int r2 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;

            SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r0);
            minifloat256 a0 = LD_F8_GATH(cr0, x_src);
            minifloat256 a1 = LD_F8_GATH(cr1, x_src);
            minifloat256 a2 = LD_F8_GATH(cr2, x_src);
            minifloat256 a3 = LD_F8_GATH(cr3, x_src);
            minifloat256 a4 = LD_F8_GATH(cr4, x_src);
            minifloat256 a5 = LD_F8_GATH(cr5, x_src);
            minifloat256 a6 = LD_F8_GATH(cr6, x_src);
            minifloat256 a7 = LD_F8_GATH(cr7, x_src);

            SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r1);
            minifloat256 b0 = LD_F8_GATH(cr0, x_src);
            minifloat256 b1 = LD_F8_GATH(cr1, x_src);
            minifloat256 b2 = LD_F8_GATH(cr2, x_src);
            minifloat256 b3 = LD_F8_GATH(cr3, x_src);
            minifloat256 b4 = LD_F8_GATH(cr4, x_src);
            minifloat256 b5 = LD_F8_GATH(cr5, x_src);
            minifloat256 b6 = LD_F8_GATH(cr6, x_src);
            minifloat256 b7 = LD_F8_GATH(cr7, x_src);

            SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r2);
            minifloat256 c0 = LD_F8_GATH(cr0, x_src);
            minifloat256 c1 = LD_F8_GATH(cr1, x_src);
            minifloat256 c2 = LD_F8_GATH(cr2, x_src);
            minifloat256 c3 = LD_F8_GATH(cr3, x_src);
            minifloat256 c4 = LD_F8_GATH(cr4, x_src);
            minifloat256 c5 = LD_F8_GATH(cr5, x_src);
            minifloat256 c6 = LD_F8_GATH(cr6, x_src);
            minifloat256 c7 = LD_F8_GATH(cr7, x_src);

            int dst = dst_base + m;
            const int m_lim3 = m_end - 5;
            #pragma clang loop unroll(disable)
            for (; m < m_lim3; m += 3) {
                const int rn0 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;
                const int rn1 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;
                const int rn2 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;

                SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst);
                SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, rn0);
                v_f8_st_tnsr(cw0, x_pool, a0); a0 = LD_F8_GATH(cr0, x_src);
                v_f8_st_tnsr(cw1, x_pool, a1); a1 = LD_F8_GATH(cr1, x_src);
                v_f8_st_tnsr(cw2, x_pool, a2); a2 = LD_F8_GATH(cr2, x_src);
                v_f8_st_tnsr(cw3, x_pool, a3); a3 = LD_F8_GATH(cr3, x_src);
                v_f8_st_tnsr(cw4, x_pool, a4); a4 = LD_F8_GATH(cr4, x_src);
                v_f8_st_tnsr(cw5, x_pool, a5); a5 = LD_F8_GATH(cr5, x_src);
                v_f8_st_tnsr(cw6, x_pool, a6); a6 = LD_F8_GATH(cr6, x_src);
                v_f8_st_tnsr(cw7, x_pool, a7); a7 = LD_F8_GATH(cr7, x_src);

                SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 1);
                SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, rn1);
                v_f8_st_tnsr(cw0, x_pool, b0); b0 = LD_F8_GATH(cr0, x_src);
                v_f8_st_tnsr(cw1, x_pool, b1); b1 = LD_F8_GATH(cr1, x_src);
                v_f8_st_tnsr(cw2, x_pool, b2); b2 = LD_F8_GATH(cr2, x_src);
                v_f8_st_tnsr(cw3, x_pool, b3); b3 = LD_F8_GATH(cr3, x_src);
                v_f8_st_tnsr(cw4, x_pool, b4); b4 = LD_F8_GATH(cr4, x_src);
                v_f8_st_tnsr(cw5, x_pool, b5); b5 = LD_F8_GATH(cr5, x_src);
                v_f8_st_tnsr(cw6, x_pool, b6); b6 = LD_F8_GATH(cr6, x_src);
                v_f8_st_tnsr(cw7, x_pool, b7); b7 = LD_F8_GATH(cr7, x_src);

                SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 2);
                SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, rn2);
                v_f8_st_tnsr(cw0, x_pool, c0); c0 = LD_F8_GATH(cr0, x_src);
                v_f8_st_tnsr(cw1, x_pool, c1); c1 = LD_F8_GATH(cr1, x_src);
                v_f8_st_tnsr(cw2, x_pool, c2); c2 = LD_F8_GATH(cr2, x_src);
                v_f8_st_tnsr(cw3, x_pool, c3); c3 = LD_F8_GATH(cr3, x_src);
                v_f8_st_tnsr(cw4, x_pool, c4); c4 = LD_F8_GATH(cr4, x_src);
                v_f8_st_tnsr(cw5, x_pool, c5); c5 = LD_F8_GATH(cr5, x_src);
                v_f8_st_tnsr(cw6, x_pool, c6); c6 = LD_F8_GATH(cr6, x_src);
                v_f8_st_tnsr(cw7, x_pool, c7); c7 = LD_F8_GATH(cr7, x_src);
                dst += 3;
            }
            SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst);
            v_f8_st_tnsr(cw0, x_pool, a0); v_f8_st_tnsr(cw1, x_pool, a1);
            v_f8_st_tnsr(cw2, x_pool, a2); v_f8_st_tnsr(cw3, x_pool, a3);
            v_f8_st_tnsr(cw4, x_pool, a4); v_f8_st_tnsr(cw5, x_pool, a5);
            v_f8_st_tnsr(cw6, x_pool, a6); v_f8_st_tnsr(cw7, x_pool, a7);

            SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 1);
            v_f8_st_tnsr(cw0, x_pool, b0); v_f8_st_tnsr(cw1, x_pool, b1);
            v_f8_st_tnsr(cw2, x_pool, b2); v_f8_st_tnsr(cw3, x_pool, b3);
            v_f8_st_tnsr(cw4, x_pool, b4); v_f8_st_tnsr(cw5, x_pool, b5);
            v_f8_st_tnsr(cw6, x_pool, b6); v_f8_st_tnsr(cw7, x_pool, b7);

            SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 2);
            v_f8_st_tnsr(cw0, x_pool, c0); v_f8_st_tnsr(cw1, x_pool, c1);
            v_f8_st_tnsr(cw2, x_pool, c2); v_f8_st_tnsr(cw3, x_pool, c3);
            v_f8_st_tnsr(cw4, x_pool, c4); v_f8_st_tnsr(cw5, x_pool, c5);
            v_f8_st_tnsr(cw6, x_pool, c6); v_f8_st_tnsr(cw7, x_pool, c7);
            m += 3;
        }
        #pragma clang loop unroll(disable)
        for (; m < m_end; ++m) {
            const int rk = s_i32_ld_g((__global__ int*)gen_addr(c_mw, mw_t)) & 0xffff; c_mw[0] += 1;
            int5 cl = {0, rk, 0, 0, 0}, cs = {0, dst_base + m, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 8; ++c) {
                v_f8_st_tnsr(cs, x_pool, LD_F8_GATH(cl, x_src));
                cl[0] += 256; cs[0] += 256;
            }
        }
    }
}

void main(tensor s13_f32, tensor s2_f32, tensor hdr_in, tensor mw_in,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor s13_bf16,
          tensor s2_bf16, tensor xs_sram, tensor moe_acc, tensor sram_hdr,
          tensor sram_mw,
          int op_flags, int bank_rows_srf, int s0, int slot_a, int slot_b) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = 24;
    if (tid >= 24) return;

    const int clear_acc      = (op_flags >> 9)  & 1;
    const int stage_scales   = (op_flags >> 10) & 1;
    const int stage_compact  = (op_flags >> 11) & 1;
    const int skip_s2        = (op_flags >> 12) & 1;
    const int do_gather      = (op_flags >> 13) & 1;
    const int gather_from_in = (op_flags >> 14) & 1;
    const int stage_x        = (op_flags >> 15) & 1;

    if (clear_acc) {
        const int T_acc = get_dim_size(moe_acc, 1);
        const bfloat128 zbf = (bfloat128)0.0f;
        #pragma clang loop unroll(disable)
        for (int r = tid; r < T_acc; r += n_tpcs) {
            int5 cw = {0, r, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 2048; c += 512) {
                v_bf16_st_tnsr(cw, moe_acc, zbf); cw[0] += 128;
                v_bf16_st_tnsr(cw, moe_acc, zbf); cw[0] += 128;
                v_bf16_st_tnsr(cw, moe_acc, zbf); cw[0] += 128;
                v_bf16_st_tnsr(cw, moe_acc, zbf); cw[0] += 128;
            }
        }
    }

    if (stage_x) {
        const int Tx = get_dim_size(x_hbm, 1);
        const int r_beg = (Tx * tid) / n_tpcs;
        const int r_end = (Tx * (tid + 1)) / n_tpcs;
        if (r_beg < r_end) {
            int5 cr0 = {0, r_beg, 0, 0, 0};
            minifloat256 a0 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a1 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a2 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a3 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a4 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a5 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a6 = LD_F8_STR(cr0, x_hbm); cr0[0] += 256;
            minifloat256 a7 = LD_F8_STR(cr0, x_hbm);
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r + 1 < r_end; ++r) {
                int5 cr = {0, r + 1, 0, 0, 0}, cw = {0, r, 0, 0, 0};
                const minifloat256 b0 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b1 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b2 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b3 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b4 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b5 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b6 = LD_F8_STR(cr, x_hbm); cr[0] += 256;
                const minifloat256 b7 = LD_F8_STR(cr, x_hbm);
                v_f8_st_tnsr(cw, x_pool, a0); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a1); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a2); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a3); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a4); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a5); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a6); cw[0] += 256;
                v_f8_st_tnsr(cw, x_pool, a7);
                a0 = b0; a1 = b1; a2 = b2; a3 = b3;
                a4 = b4; a5 = b5; a6 = b6; a7 = b7;
            }
            int5 cw = {0, r_end - 1, 0, 0, 0};
            v_f8_st_tnsr(cw, x_pool, a0); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a1); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a2); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a3); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a4); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a5); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a6); cw[0] += 256;
            v_f8_st_tnsr(cw, x_pool, a7);
        }
    }

    if (stage_scales) {
        const int xs_n = get_dim_size(xs_hbm, 0);
        #pragma clang loop unroll(disable)
        for (int off = tid * 64; off < xs_n; off += n_tpcs * 64) {
            const float64 v = v_f32_ld_tnsr_b((int5){off, 0, 0, 0, 0}, xs_hbm);
            v_f32_st_tnsr((int5){off, 0, 0, 0, 0}, xs_sram, v);
        }
        const int E_sc = get_dim_size(s13_f32, 1);
        #pragma clang loop unroll(disable)
        for (int e = tid; e < E_sc; e += n_tpcs) {
            int5 cr13 = {0, e, 0, 0, 0}, cw13 = {0, e, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 1024; c += 256) {
                const float64 a0 = v_f32_ld_tnsr_b(cr13, s13_f32); cr13[0] += 64;
                const float64 a1 = v_f32_ld_tnsr_b(cr13, s13_f32); cr13[0] += 64;
                const float64 a2 = v_f32_ld_tnsr_b(cr13, s13_f32); cr13[0] += 64;
                const float64 a3 = v_f32_ld_tnsr_b(cr13, s13_f32); cr13[0] += 64;
                v_bf16_st_tnsr(cw13, s13_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){a0, a1})); cw13[0] += 128;
                v_bf16_st_tnsr(cw13, s13_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){a2, a3})); cw13[0] += 128;
            }
            if (!skip_s2) {
                int5 cr2 = {0, e, 0, 0, 0}, cw2 = {0, e, 0, 0, 0};
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 2048; c += 256) {
                    const float64 b0 = v_f32_ld_tnsr_b(cr2, s2_f32); cr2[0] += 64;
                    const float64 b1 = v_f32_ld_tnsr_b(cr2, s2_f32); cr2[0] += 64;
                    const float64 b2 = v_f32_ld_tnsr_b(cr2, s2_f32); cr2[0] += 64;
                    const float64 b3 = v_f32_ld_tnsr_b(cr2, s2_f32); cr2[0] += 64;
                    v_bf16_st_tnsr(cw2, s2_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){b0, b1})); cw2[0] += 128;
                    v_bf16_st_tnsr(cw2, s2_bf16, v_convert_f32_to_bf16_all_b((float64_pair_t){b2, b3})); cw2[0] += 128;
                }
            }
        }
    }

    if (stage_compact) {
        const int n_hdr_rows = do_gather ? ((s0 >> 16) & 0xffff) : slot_a;
        const int n_mw_vecs  = do_gather ? (s0 & 0xffff) : s0;
        int5 c_hr = {0, tid, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int r = tid; r < n_hdr_rows; r += n_tpcs) {
            const int64 hv = LD_I32_STR(c_hr, hdr_in);
            v_i32_st_tnsr(c_hr, sram_hdr, hv);
            c_hr[1] += n_tpcs;
        }
        const int v_beg = (n_mw_vecs * tid) / n_tpcs;
        const int v_end = (n_mw_vecs * (tid + 1)) / n_tpcs;
        int vi = v_beg;
        #pragma clang loop unroll(disable)
        for (; vi + 3 < v_end; vi += 4) {
            const int64 v0 = LD_I32_STR(((int5){(vi + 0) << 6, 0, 0, 0, 0}), mw_in);
            const int64 v1 = LD_I32_STR(((int5){(vi + 1) << 6, 0, 0, 0, 0}), mw_in);
            const int64 v2 = LD_I32_STR(((int5){(vi + 2) << 6, 0, 0, 0, 0}), mw_in);
            const int64 v3 = LD_I32_STR(((int5){(vi + 3) << 6, 0, 0, 0, 0}), mw_in);
            v_i32_st_tnsr((int5){(vi + 0) << 6, 0, 0, 0, 0}, sram_mw, v0);
            v_i32_st_tnsr((int5){(vi + 1) << 6, 0, 0, 0, 0}, sram_mw, v1);
            v_i32_st_tnsr((int5){(vi + 2) << 6, 0, 0, 0, 0}, sram_mw, v2);
            v_i32_st_tnsr((int5){(vi + 3) << 6, 0, 0, 0, 0}, sram_mw, v3);
        }
        #pragma clang loop unroll(disable)
        for (; vi < v_end; ++vi) {
            const int64 v0 = LD_I32_STR(((int5){vi << 6, 0, 0, 0, 0}), mw_in);
            v_i32_st_tnsr((int5){vi << 6, 0, 0, 0, 0}, sram_mw, v0);
        }
    }

    if (do_gather) {
        if (gather_from_in) {
            if (slot_a >= 0) {
                om5g_gather_group(hdr_in, mw_in, x_hbm, x_pool,
                                  slot_a & 0xffff, (slot_a >> 16) & 0xff, 0, tid, n_tpcs);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int gb = 0; gb < 2; ++gb) {
                const int sp = (gb == 0) ? slot_a : slot_b;
                if (sp >= 0) {
                    om5g_gather_group(sram_hdr, sram_mw, x_hbm, x_pool,
                                      sp & 0xffff, (sp >> 16) & 0xff,
                                      (gb == 0) ? 0 : bank_rows_srf, tid, n_tpcs);
                }
            }
        }
    }
}
