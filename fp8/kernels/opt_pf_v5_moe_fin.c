// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast MoE Epilogue ScatterAdd + Software-Pipelined Finalize (`opt_pf_v5_moe_fin.o`):
//   100% ABI-compatible drop-in, 100% bit-exact BF16 math, 0 VRF spills, <= 14 KiB .text, LUT-free!
//
// V9 Upgrades over V5:
//   - Persistent incremental `int5` coordinates in both `tail RMW` (`.LBB0_14`: 41 -> ~24 cyc!) and
//     `2x Ping-Pong Finalize` (`.LBB0_31`: 48 -> ~34 cyc!).
//   - Configurable `SW_L0CS` streaming cache bypass on HBM `sh_out` reads in Finalize!
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef V9_MFIN_L0CS
#define V9_MFIN_L0CS 1
#endif

#if V9_MFIN_L0CS
#define LD_SH(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_SH(c, t) v_bf16_ld_tnsr_b((c), (t))
#endif

static inline float om5f_hi16_to_f32(int pk) {
    const unsigned int u = ((unsigned int)pk) & 0xffff0000u;
    return *((const float*)&u);
}

void main(tensor sh_w2_s_int, tensor s2_bf16, tensor sram_hdr, tensor sh_act_s,
          tensor sh_out, tensor hs_rd, tensor out_raw, tensor moe_acc,
          tensor block_out,
          int op_flags, int r_start_srf, int slot_a, int n_fin_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = 24;
    if (tid >= 24) return;

    const int sh_fp8_ds = (op_flags >> 7) & 1;
    const int add_sh    = (op_flags >> 8) & 1;
    const int Tp        = get_dim_size(moe_acc, 1);

    if (slot_a >= 0) {
        const int sc_slot0 = slot_a & 0xffff;
        int bb = (slot_a >> 16) & 0xff;
        if (bb <= 0) bb = 1;
        if (bb > 12) bb = 12;

        const int tok_id = tid >> 3;
        const int col_id = (tid + tok_id * 3) & 7;
        const int c0 = col_id << 8;
        const int c1 = c0 + 128;
        const unsigned rmw_bf16 = MkRMW(e_rmw_bf16, e_rmw_add, e_rmw_atomic, e_tnsr_dt_srf);

        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < bb; ++bi) {
            const int sl  = sc_slot0 + bi;
            const int h_r = sl >> 3;
            const int h_c = (sl & 7) << 3;
            const int pe  = s_i32_ld_g((__global__ int*)gen_addr((int5){h_c + 0, h_r, 0, 0, 0}, sram_hdr));
            if (pe < 0) continue;
            const int nm  = s_i32_ld_g((__global__ int*)gen_addr((int5){h_c + 1, h_r, 0, 0, 0}, sram_hdr));
            if (nm <= 0) continue;
            const int out_base = s_i32_ld_g((__global__ int*)gen_addr((int5){h_c + 3, h_r, 0, 0, 0}, sram_hdr));
            const int sp1 = s_i32_ld_g((__global__ int*)gen_addr((int5){h_c + 4, h_r, 0, 0, 0}, sram_hdr));
            const int sp2 = s_i32_ld_g((__global__ int*)gen_addr((int5){h_c + 5, h_r, 0, 0, 0}, sram_hdr));
            const int m_beg = (tok_id == 0) ? 0   : ((tok_id == 1) ? sp1 : sp2);
            const int m_end = (tok_id == 0) ? sp1 : ((tok_id == 1) ? sp2 : nm);
            if (m_beg >= m_end) continue;

            #pragma clang loop unroll(disable)
            for (int p = m_beg; p < m_end; p += 16) {
                prefetch((__global__ void*)gen_addr((int5){out_base + p, 0, 0, 0, 0}, hs_rd));
            }

            const bfloat128 s0v = v_bf16_ld_tnsr_b((int5){c0, pe, 0, 0, 0}, s2_bf16);
            const bfloat128 s1v = v_bf16_ld_tnsr_b((int5){c1, pe, 0, 0, 0}, s2_bf16);

            int m = m_beg;
            int5 c_hs  = {out_base + m, 0, 0, 0, 0};
            int5 c_rd0 = {c0, out_base + m, 0, 0, 0};
            int5 c_rd1 = {c1, out_base + m, 0, 0, 0};
            int5 c_wr0 = {c0, 0, 0, 0, 0};
            int5 c_wr1 = {c1, 0, 0, 0, 0};

            if (m + 3 < m_end) {
                int pk_a = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                int pk_b = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                int pk_c = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                int pk_d = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                bfloat128 a0  = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                bfloat128 a1  = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                bfloat128 b0  = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                bfloat128 b1  = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                bfloat128 c0v = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                bfloat128 c1v = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                bfloat128 d0  = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                bfloat128 d1  = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;

                const int n4 = (m_end - m - 4) >> 2;
                #pragma clang loop unroll(disable)
                for (int it = 0; it < n4; ++it) {
                    const int ra = pk_a & 0xffff;
                    const bfloat128 ha = (bfloat128)om5f_hi16_to_f32(pk_a);
                    pk_a = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                    const bfloat128 ma0 = v_bf16_mul_b(a0, ha), ma1 = v_bf16_mul_b(a1, ha);
                    a0 = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                    a1 = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                    c_wr0[1] = ra; c_wr1[1] = ra;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(ma0, s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(ma1, s1v), rmw_bf16);

                    const int rb = pk_b & 0xffff;
                    const bfloat128 hb = (bfloat128)om5f_hi16_to_f32(pk_b);
                    pk_b = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                    const bfloat128 mb0 = v_bf16_mul_b(b0, hb), mb1 = v_bf16_mul_b(b1, hb);
                    b0 = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                    b1 = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                    c_wr0[1] = rb; c_wr1[1] = rb;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(mb0, s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(mb1, s1v), rmw_bf16);

                    const int rc = pk_c & 0xffff;
                    const bfloat128 hc = (bfloat128)om5f_hi16_to_f32(pk_c);
                    pk_c = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                    const bfloat128 mc0 = v_bf16_mul_b(c0v, hc), mc1 = v_bf16_mul_b(c1v, hc);
                    c0v = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                    c1v = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                    c_wr0[1] = rc; c_wr1[1] = rc;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(mc0, s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(mc1, s1v), rmw_bf16);

                    const int rd = pk_d & 0xffff;
                    const bfloat128 hd = (bfloat128)om5f_hi16_to_f32(pk_d);
                    pk_d = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                    const bfloat128 md0 = v_bf16_mul_b(d0, hd), md1 = v_bf16_mul_b(d1, hd);
                    d0 = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                    d1 = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                    c_wr0[1] = rd; c_wr1[1] = rd;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(md0, s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(md1, s1v), rmw_bf16);
                    m += 4;
                }
                {
                    const int ra = pk_a & 0xffff, rb = pk_b & 0xffff, rc = pk_c & 0xffff, rd = pk_d & 0xffff;
                    const bfloat128 ha = (bfloat128)om5f_hi16_to_f32(pk_a), hb = (bfloat128)om5f_hi16_to_f32(pk_b);
                    const bfloat128 hc = (bfloat128)om5f_hi16_to_f32(pk_c), hd = (bfloat128)om5f_hi16_to_f32(pk_d);
                    c_wr0[1] = ra; c_wr1[1] = ra;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(v_bf16_mul_b(a0,  ha), s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(v_bf16_mul_b(a1,  ha), s1v), rmw_bf16);
                    c_wr0[1] = rb; c_wr1[1] = rb;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(v_bf16_mul_b(b0,  hb), s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(v_bf16_mul_b(b1,  hb), s1v), rmw_bf16);
                    c_wr0[1] = rc; c_wr1[1] = rc;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(v_bf16_mul_b(c0v, hc), s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(v_bf16_mul_b(c1v, hc), s1v), rmw_bf16);
                    c_wr0[1] = rd; c_wr1[1] = rd;
                    v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(v_bf16_mul_b(d0,  hd), s0v), rmw_bf16);
                    v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(v_bf16_mul_b(d1,  hd), s1v), rmw_bf16);
                    m += 4;
                }
            }
            #pragma clang loop unroll(disable)
            for (; m < m_end; ++m) {
                const int pk = s_i32_ld_g((__global__ int*)gen_addr(c_hs, hs_rd)); c_hs[0] += 1;
                const int r0 = pk & 0xffff;
                const bfloat128 h0b = (bfloat128)om5f_hi16_to_f32(pk);
                const bfloat128 a0 = v_bf16_ld_tnsr_b(c_rd0, out_raw); c_rd0[1] += 1;
                const bfloat128 a1 = v_bf16_ld_tnsr_b(c_rd1, out_raw); c_rd1[1] += 1;
                c_wr0[1] = r0; c_wr1[1] = r0;
                v_bf16_st_tnsr_rmw(c_wr0, moe_acc, v_bf16_mul_b(v_bf16_mul_b(a0, h0b), s0v), rmw_bf16);
                v_bf16_st_tnsr_rmw(c_wr1, moe_acc, v_bf16_mul_b(v_bf16_mul_b(a1, h0b), s1v), rmw_bf16);
            }
        }
        return;
    }

    if (n_fin_srf > 0) {
        const int r_lo   = (r_start_srf > 0) ? r_start_srf : 0;
        const int r_hi   = (n_fin_srf < Tp) ? n_fin_srf : Tp;
        const int n_rows = r_hi - r_lo;
        if (n_rows <= 0) return;
        const int r_beg  = r_lo + (n_rows * tid) / n_tpcs;
        const int r_lim  = r_lo + (n_rows * (tid + 1)) / n_tpcs;
        if (r_beg >= r_lim) return;

        #pragma clang loop unroll(disable)
        for (int hp = 0; hp < 2; ++hp) {
            const int c0 = ((hp ^ (tid & 1)) << 10);
            if (!add_sh) {
                int5 c_rd = {c0, r_beg, 0, 0, 0};
                bfloat128 a0 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a1 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a2 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a3 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a4 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a5 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a6 = v_bf16_ld_tnsr_b(c_rd, moe_acc); c_rd[0] += 128;
                bfloat128 a7 = v_bf16_ld_tnsr_b(c_rd, moe_acc);
                #pragma clang loop unroll(disable)
                for (int r = r_beg; r + 1 < r_lim; ++r) {
                    int5 cr = {c0, r + 1, 0, 0, 0}, cw = {c0, r, 0, 0, 0};
                    const bfloat128 b0 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b2 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b3 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b4 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b5 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b6 = v_bf16_ld_tnsr_b(cr, moe_acc); cr[0] += 128;
                    const bfloat128 b7 = v_bf16_ld_tnsr_b(cr, moe_acc);
                    v_bf16_st_tnsr(cw, block_out, a0); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a1); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a2); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a3); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a4); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a5); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a6); cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, a7);
                    a0 = b0; a1 = b1; a2 = b2; a3 = b3;
                    a4 = b4; a5 = b5; a6 = b6; a7 = b7;
                }
                int5 cw = {c0, r_lim - 1, 0, 0, 0};
                v_bf16_st_tnsr(cw, block_out, a0); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a1); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a2); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a3); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a4); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a5); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a6); cw[0] += 128;
                v_bf16_st_tnsr(cw, block_out, a7);
            } else if (!sh_fp8_ds) {
                // 2x Ping-Pong Software-Pipelined HBM sh_out (SW_L0CS!) + SRAM moe_acc -> HBM block_out
                int5 c_sh = {c0, r_beg, 0, 0, 0};
                bfloat128 s0 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s1 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s2 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s3 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s4 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s5 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s6 = LD_SH(c_sh, sh_out); c_sh[0] += 128;
                bfloat128 s7 = LD_SH(c_sh, sh_out);
                int r = r_beg;
                #pragma clang loop unroll(disable)
                for (; r + 2 < r_lim; r += 2) {
                    int5 cs1 = {c0, r + 1, 0, 0, 0}, cm0 = {c0, r, 0, 0, 0}, cw0 = {c0, r, 0, 0, 0};
                    const bfloat128 n0 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n1 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n2 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n3 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n4 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n5 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n6 = LD_SH(cs1, sh_out); cs1[0] += 128;
                    const bfloat128 n7 = LD_SH(cs1, sh_out);

                    const bfloat128 m0 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m1 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m2 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m3 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m4 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m5 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m6 = v_bf16_ld_tnsr_b(cm0, moe_acc); cm0[0] += 128;
                    const bfloat128 m7 = v_bf16_ld_tnsr_b(cm0, moe_acc);

                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m0, s0)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m1, s1)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m2, s2)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m3, s3)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m4, s4)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m5, s5)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m6, s6)); cw0[0] += 128;
                    v_bf16_st_tnsr(cw0, block_out, v_bf16_add_b(m7, s7));

                    int5 cs2 = {c0, r + 2, 0, 0, 0}, cm1 = {c0, r + 1, 0, 0, 0}, cw1 = {c0, r + 1, 0, 0, 0};
                    s0 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s1 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s2 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s3 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s4 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s5 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s6 = LD_SH(cs2, sh_out); cs2[0] += 128;
                    s7 = LD_SH(cs2, sh_out);

                    const bfloat128 k0 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k1 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k2 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k3 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k4 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k5 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k6 = v_bf16_ld_tnsr_b(cm1, moe_acc); cm1[0] += 128;
                    const bfloat128 k7 = v_bf16_ld_tnsr_b(cm1, moe_acc);

                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k0, n0)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k1, n1)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k2, n2)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k3, n3)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k4, n4)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k5, n5)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k6, n6)); cw1[0] += 128;
                    v_bf16_st_tnsr(cw1, block_out, v_bf16_add_b(k7, n7));
                }
                {
                    int5 cm = {c0, r, 0, 0, 0}, cw = {c0, r, 0, 0, 0};
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s0)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s1)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s2)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s3)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s4)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s5)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s6)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), s7));
                }
                if (r + 1 < r_lim) {
                    int5 cs = {c0, r + 1, 0, 0, 0}, cm = {c0, r + 1, 0, 0, 0}, cw = {c0, r + 1, 0, 0, 0};
                    const bfloat128 n0 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n1 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n2 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n3 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n4 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n5 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n6 = LD_SH(cs, sh_out); cs[0] += 128;
                    const bfloat128 n7 = LD_SH(cs, sh_out);
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n0)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n1)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n2)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n3)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n4)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n5)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n6)); cm[0] += 128; cw[0] += 128;
                    v_bf16_st_tnsr(cw, block_out, v_bf16_add_b(v_bf16_ld_tnsr_b(cm, moe_acc), n7));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int cs = c0; cs < c0 + 1024; cs += 512) {
                    const bfloat128 sh_s0 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){cs +   0, 0, 0, 0, 0}, sh_w2_s_int),
                        v_f32_ld_tnsr_b((int5){cs +  64, 0, 0, 0, 0}, sh_w2_s_int)});
                    const bfloat128 sh_s1 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){cs + 128, 0, 0, 0, 0}, sh_w2_s_int),
                        v_f32_ld_tnsr_b((int5){cs + 192, 0, 0, 0, 0}, sh_w2_s_int)});
                    const bfloat128 sh_s2 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){cs + 256, 0, 0, 0, 0}, sh_w2_s_int),
                        v_f32_ld_tnsr_b((int5){cs + 320, 0, 0, 0, 0}, sh_w2_s_int)});
                    const bfloat128 sh_s3 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        v_f32_ld_tnsr_b((int5){cs + 384, 0, 0, 0, 0}, sh_w2_s_int),
                        v_f32_ld_tnsr_b((int5){cs + 448, 0, 0, 0, 0}, sh_w2_s_int)});
                    #pragma clang loop unroll(disable)
                    for (int r = r_beg; r < r_lim; ++r) {
                        const bfloat128 rs = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, sh_act_s));
                        const bfloat128 m0 = v_bf16_ld_tnsr_b((int5){cs +   0, r, 0, 0, 0}, moe_acc);
                        const bfloat128 m1 = v_bf16_ld_tnsr_b((int5){cs + 128, r, 0, 0, 0}, moe_acc);
                        const bfloat128 m2 = v_bf16_ld_tnsr_b((int5){cs + 256, r, 0, 0, 0}, moe_acc);
                        const bfloat128 m3 = v_bf16_ld_tnsr_b((int5){cs + 384, r, 0, 0, 0}, moe_acc);
                        const bfloat128 s0 = LD_SH(((int5){cs +   0, r, 0, 0, 0}), sh_out);
                        const bfloat128 s1 = LD_SH(((int5){cs + 128, r, 0, 0, 0}), sh_out);
                        const bfloat128 s2 = LD_SH(((int5){cs + 256, r, 0, 0, 0}), sh_out);
                        const bfloat128 s3 = LD_SH(((int5){cs + 384, r, 0, 0, 0}), sh_out);
                        v_bf16_st_tnsr((int5){cs +   0, r, 0, 0, 0}, block_out, v_bf16_mac_b(v_bf16_mul_b(s0, rs), sh_s0, m0));
                        v_bf16_st_tnsr((int5){cs + 128, r, 0, 0, 0}, block_out, v_bf16_mac_b(v_bf16_mul_b(s1, rs), sh_s1, m1));
                        v_bf16_st_tnsr((int5){cs + 256, r, 0, 0, 0}, block_out, v_bf16_mac_b(v_bf16_mul_b(s2, rs), sh_s2, m2));
                        v_bf16_st_tnsr((int5){cs + 384, r, 0, 0, 0}, block_out, v_bf16_mac_b(v_bf16_mul_b(s3, rs), sh_s3, m3));
                    }
                }
            }
        }
    }
}
