// SPDX-License-Identifier: Apache-2.0
// Prefill-V11 16K Mega-Batch No-Scatter MoE SwiGLU+Quant + 3-Row Ring-Buffered Gather (`opt_pf_v11_moe_swsc_16k.o`):
//   - Drops Part B (BF16 atomic RMW scatter-add) completely -> `.text` ~16 KiB (HALF L1I footprint!)
//   - 100% SRAM for s13_bf16, sram_hdr, sram_mw, xs_sram, x_pool, gu_raw, hq_tile, hs_all!
//   - Part A writes packed `(bf16(sc * wt * xs) << 16) | tok_id` directly to `hs_all[dn_base + m]`
//     where `dn_base = hdr[4]` is the slot's global row offset in `d_dn_all_16k`!
//   - Uses 6-op VRF-shuffle BF16 Sigmoid `Q4_BF16_SIG6_4` (`qwen4_bf16_lut_w2.h`, MoE SwiGLU ONLY).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

#define LD_XHBM(c, t) v_f8_ld_tnsr_b((c), (t))
#define LD_SC(c, t)   v_bf16_ld_tnsr_b((c), (t))
#define LD_GU(c, t)   v_bf16_ld_tnsr_b((c), (t))

__local__ bfloat128 om11_rg[4];   // 1 KiB VLM: BF16 s13 gate scales [512]
__local__ bfloat128 om11_ru[4];   // 1 KiB VLM: BF16 s13 up scales   [512]
__local__ bfloat128 om11_ph[4];   // 1 KiB VLM: Stage-1 Row (m-1) h0..h3 [512]
__local__ bfloat128 om11_ph2[4];  // 1 KiB VLM: Stage-2 Row (m-2) h0..h3 [512]

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline float64 om11_shuf_f32_clean(float64 v, uchar256 sh) {
    float64 u;
    return v_f32_shuffle_b(v, sh, 0, u);
}
#pragma clang diagnostic pop

static inline minifloat256 om11_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float om11_hi16_to_f32(int pk) {
    const unsigned int u = ((unsigned int)pk) & 0xffff0000u;
    return *((const float*)&u);
}

#define V11_SILU4_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                        \
    bfloat128 _sg0, _sg1, _sg2, _sg3;                                                              \
    Q4_BF16_SIG6_4((x0), (x1), (x2), (x3), sig6_tc0, sig6_tc1, k272, _sg0, _sg1, _sg2, _sg3);      \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                              \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                              \
} while (0)

#define V11_AMAX_TO_SC_INV(MB_IN, C4, C2, C1, SC_OUT, INV_OUT) do {                                \
    const float64_pair_t _mp = v_convert_bf16_to_f32_all_b((MB_IN));                               \
    float64 _am = v_f32_max_b(_mp.v1, _mp.v2);                                                     \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _am)); \
    _am = v_f32_max_b(_am, v_f32_mov_dual_group_all_b(_am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _am)); \
    _am = v_f32_max_b(_am, v_f32_mov_group_b(_am, DM_ALL_MASK, DM_SWAP_GRP, _am));                 \
    _am = v_f32_max_b(_am, om11_shuf_f32_clean(_am, (C4)));                                        \
    _am = v_f32_max_b(_am, om11_shuf_f32_clean(_am, (C2)));                                        \
    _am = v_f32_max_b(_am, om11_shuf_f32_clean(_am, (C1)));                                        \
    const float64 _sc = v_f32_max_b(_am, 1.0e-12f) * as_float64((int64)0x3b888889);                \
    float64 _is = as_float64((int64)0x7ef311c3 - as_int64(_sc));                                   \
    _is = _is * v_f32_mac_b(_sc, _is, (float64)2.0f, SW_NEG);                                      \
    _is = _is * v_f32_mac_b(_sc, _is, (float64)2.0f, SW_NEG);                                      \
    (SC_OUT)  = _sc;                                                                               \
    (INV_OUT) = v_convert_f32_to_bf16_all_b((float64_pair_t){_is, _is});                           \
} while (0)

static inline void om11_quant_hq_v(tensor hq_tile, int5 c0, int5 c1,
                                   bfloat128 h0, bfloat128 h1, bfloat128 h2, bfloat128 h3,
                                   bfloat128 inv_bf) {
    minifloat256 f0, f1;
    DM_BF16_QUAD_TO_F8_256(v_bf16_mul_b(h0, inv_bf), v_bf16_mul_b(h1, inv_bf),
                           v_bf16_mul_b(h2, inv_bf), v_bf16_mul_b(h3, inv_bf), f0, f1);
    v_f8_st_tnsr(c0, hq_tile, om11_clear_neg0_f8(f0));
    v_f8_st_tnsr(c1, hq_tile, om11_clear_neg0_f8(f1));
}

#define SET_C8_Y(a0, a1, a2, a3, a4, a5, a6, a7, yv) do { \
    (a0)[1] = (yv); (a1)[1] = (yv); (a2)[1] = (yv); (a3)[1] = (yv); \
    (a4)[1] = (yv); (a5)[1] = (yv); (a6)[1] = (yv); (a7)[1] = (yv); \
} while (0)

// Tensors (10, dim 0 fastest):
//   0 s13_bf16  BF16 [1024, 256]     SRAM
//   1 sram_hdr  I32  [64, 64]        SRAM (slot sl -> hdr[0]=eid, [1]=nm, [2]=fo, [3]=ro, [4]=dn_base)
//   2 sram_mw   I32  [131072]        SRAM (packed (bf16_wt << 16) | tok_id)
//   3 x_hbm     F8   [2048, T]       HBM  (mlp_f8_16k)
//   4 xs_sram   F32  [T]             SRAM (mlp_s_16k)
//   5 x_pool    F8   [2048, br]      SRAM (s_x[bank] for g+2 gather)
//   6 gu_raw    BF16 [1024, br]      SRAM (s_gu[bank])
//   7 hq_tile   F8   [512,  br]      SRAM (s_hq[bank])
//   8 hs_all    I32  [max_dn_rows]   SRAM (global s_hs_all[dn_base + m])
//
// Scalar SRFs (4):
//   S0 op_flags  (bit 10: do_gather g+2)
//   S1 s0        (packed (bc<<16)|g_slot0 for g+2 gather, or -1)
//   S2 slot_a    (packed (ba<<16)|a_slot0 for Part A SwiGLU+Quant, or -1)
//   S3 reserved  (0)
void main(tensor s13_bf16, tensor sram_hdr, tensor sram_mw, tensor x_hbm,
          tensor xs_sram, tensor x_pool, tensor gu_raw, tensor hq_tile,
          tensor hs_all,
          int op_flags, int s0, int slot_a, int reserved) {
    (void)reserved;
    const int tid = get_index_space_offset()[1];
    if (tid >= 24) return;
    const int do_gather = (op_flags >> 10) & 1;

    // =========================================================================
    // PART A: 3-STAGE ZERO-NOP SW-PIPELINED SwiGLU + QUANT (100% SRAM!)
    // =========================================================================
    if (slot_a >= 0) {
        const int a_slot0 = slot_a & 0xffff;
        int ba = (slot_a >> 16) & 0xff;
        if (ba > 16) ba = 16;

        int eid_a[16], nm_a[16], fo_a[16], ro_a[16], dn_a[16], off_ch[17];
        int tot_ch = 0;
        int5 c_hdr = {0, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int b = 0; b < ba; ++b) {
            off_ch[b] = tot_ch;
            const int sl = a_slot0 + b;
            c_hdr[1] = sl >> 3;
            c_hdr[0] = (sl & 7) << 3;
            const int eid = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int nm  = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int fo  = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int ro  = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int dnb = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr));
            eid_a[b] = eid;
            nm_a[b]  = nm;
            fo_a[b]  = fo;
            ro_a[b]  = ro;
            dn_a[b]  = dnb;
            tot_ch += (nm + 3) >> 2;
        }
        off_ch[ba] = tot_ch;

        const int gc_beg = (tot_ch * tid) / 24;
        const int gc_end = (tot_ch * (tid + 1)) / 24;
        if (gc_beg < gc_end) {
            const uint64 lid   = read_lane_id_4b_b();
            const int64  lid_i = *((const int64*)&lid);
            const uint64 lanes = lid & 7u;
            const uint64 c4_u  = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u  = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u  = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 c4  = *((const uchar256*)&c4_u);
            const uchar256 c2  = *((const uchar256*)&c2_u);
            const uchar256 c1  = *((const uchar256*)&c1_u);
            bfloat128 sig6_tc0, sig6_tc1;
            Q4_BF16_SIG6_INIT(sig6_tc0, sig6_tc1);
            const bfloat128 k272 = (bf16)272.0f;

            int5 c_mw_a = {0, 0, 0, 0, 0};
            int5 c_xs_a = {0, 0, 0, 0, 0};
            int5 c_hq0  = {  0, 0, 0, 0, 0};
            int5 c_hq1  = {256, 0, 0, 0, 0};

            #pragma clang loop unroll(disable)
            for (int bi = 0; bi < ba; ++bi) {
                const int b_lo = off_ch[bi], b_hi = off_ch[bi + 1];
                if (b_hi <= gc_beg || b_lo >= gc_end) continue;
                const int ae    = eid_a[bi];
                const int m_lim = nm_a[bi];
                const int fo    = fo_a[bi];
                const int m_beg = ((gc_beg > b_lo) ? (gc_beg - b_lo) : 0) << 2;
                int m_end       = ((gc_end < b_hi) ? (gc_end - b_lo) : (b_hi - b_lo)) << 2;
                if (m_end > m_lim) m_end = m_lim;
                if (m_beg >= m_end) continue;

                const int bank_row_base = ro_a[bi];
                const int dn_row_base   = dn_a[bi];

                c_mw_a[0] = fo + m_beg;
                #pragma clang loop unroll(disable)
                for (int p = m_beg; p < m_end; p += 16) {
                    prefetch((__global__ void*)gen_addr(c_mw_a, sram_mw));
                    c_mw_a[0] += 16;
                }

                int5 c_s13 = {0, ae, 0, 0, 0};
                om11_rg[0] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_rg[1] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_rg[2] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_rg[3] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_ru[0] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_ru[1] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_ru[2] = LD_SC(c_s13, s13_bf16); c_s13[0] += 128;
                om11_ru[3] = LD_SC(c_s13, s13_bf16);

                #pragma clang loop unroll(disable)
                for (int blk_beg = m_beg; blk_beg < m_end; blk_beg += 64) {
                    const int blk_end = (blk_beg + 64 < m_end) ? (blk_beg + 64) : m_end;

                    const int pf_init_end = (blk_beg + 12 < blk_end) ? (blk_beg + 12) : blk_end;
                    c_mw_a[0] = fo + blk_beg;
                    #pragma clang loop unroll(disable)
                    for (int kp = blk_beg; kp < pf_init_end; ++kp) {
                        const int rk = s_i32_ld_g((__global__ int*)gen_addr(c_mw_a, sram_mw)) & 0xffff; c_mw_a[0] += 1;
                        c_xs_a[0] = rk; prefetch((__global__ void*)gen_addr(c_xs_a, xs_sram));
                    }

                    int64 hs_vec = (int64)0;
                    const int blk_len = blk_end - blk_beg;
                    int hs_lane = (blk_len >= 2) ? -1 : 0;

                    int r1, gur1, gur2;
                    float wxs1;
                    bfloat128 mb1;
                    bfloat128 inv2 = (bfloat128)0.0f;
                    int64 pk2 = (int64)0;

                    int5 c_gu = {0, bank_row_base + blk_beg, 0, 0, 0};

                    // Prologue (Row 0 -> Stage 1)
                    {
                        c_mw_a[0] = fo + blk_beg;
                        const int mw_p  = s_i32_ld_g((__global__ int*)gen_addr(c_mw_a, sram_mw));
                        const int rp    = mw_p & 0xffff;
                        const float wtp = om11_hi16_to_f32(mw_p);
                        c_xs_a[0] = rp;
                        const float xsp = s_f32_ld_g((__global__ float*)gen_addr(c_xs_a, xs_sram));
                        const int gu_r  = bank_row_base + blk_beg;
                        const bfloat128 xs_bf = (bfloat128)xsp;
                        const bfloat128 g0 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[0], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g1 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[1], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g2 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[2], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g3 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[3], xs_bf)); c_gu[0] += 128;
                        bfloat128 s0v, s1v, s2v, s3v;
                        V11_SILU4_FAST(g0, g1, g2, g3, s0v, s1v, s2v, s3v);
                        const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[0])); c_gu[0] += 128;
                        const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[1])); c_gu[0] += 128;
                        const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[2])); c_gu[0] += 128;
                        const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[3]));
                        c_gu[0] = 0; c_gu[1] += 1;
                        om11_ph[0] = h0; om11_ph[1] = h1; om11_ph[2] = h2; om11_ph[3] = h3;
                        om11_ph2[0] = (bfloat128)0.0f; om11_ph2[1] = (bfloat128)0.0f;
                        om11_ph2[2] = (bfloat128)0.0f; om11_ph2[3] = (bfloat128)0.0f;
                        mb1 = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                           v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                        r1 = rp; wxs1 = wtp * xsp; gur1 = gu_r; gur2 = gu_r;
                    }

                    int cur_r = 0; float cur_wt = 0.0f, cur_xs = 0.0f;
                    if (blk_len > 1) {
                        c_mw_a[0] = fo + blk_beg + 1;
                        const int cur_mw = s_i32_ld_g((__global__ int*)gen_addr(c_mw_a, sram_mw));
                        cur_r  = cur_mw & 0xffff;
                        cur_wt = om11_hi16_to_f32(cur_mw);
                        c_xs_a[0] = cur_r;
                        cur_xs = s_f32_ld_g((__global__ float*)gen_addr(c_xs_a, xs_sram));
                    }

                    int5 c_mwp = {0, 0, 0, 0, 0};
                    int5 c_xsp = {0, 0, 0, 0, 0};

                    #pragma clang loop unroll(disable)
                    for (int m = blk_beg + 1; m < blk_end; ++m) {
                        const int gu_r = bank_row_base + m;
                        const bfloat128 xs_bf = (bfloat128)cur_xs;
                        const int this_r = cur_r;
                        const float this_wxs = cur_wt * cur_xs;
                        const int next_m = (m + 1 < blk_end) ? (m + 1) : m;
                        const int pf_m   = (m + 12 < blk_end) ? (m + 12) : (blk_end - 1);
                        c_mw_a[0] = fo + next_m;
                        c_mwp[0]  = fo + pf_m;
                        const int nxt_mw = s_i32_ld_g((__global__ int*)gen_addr(c_mw_a, sram_mw));
                        const int pf_mw  = s_i32_ld_g((__global__ int*)gen_addr(c_mwp,  sram_mw));
                        const int nxt_r  = nxt_mw & 0xffff;
                        const int pf_r   = pf_mw  & 0xffff;

                        const bfloat128 q0 = v_bf16_mul_b(om11_ph2[0], inv2);
                        const bfloat128 q1 = v_bf16_mul_b(om11_ph2[1], inv2);
                        const bfloat128 q2 = v_bf16_mul_b(om11_ph2[2], inv2);
                        const bfloat128 q3 = v_bf16_mul_b(om11_ph2[3], inv2);
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, hs_lane, pk2, hs_vec);
                        ++hs_lane;

                        const bfloat128 g0 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[0], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g1 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[1], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g2 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[2], xs_bf)); c_gu[0] += 128;
                        const bfloat128 g3 = v_bf16_mul_b(LD_GU(c_gu, gu_raw), v_bf16_mul_b(om11_rg[3], xs_bf)); c_gu[0] += 128;
                        c_xsp[0] = pf_r;
                        prefetch((__global__ void*)gen_addr(c_xsp, xs_sram));

                        float64 sc_new; bfloat128 inv_new;
                        V11_AMAX_TO_SC_INV(mb1, c4, c2, c1, sc_new, inv_new);

                        minifloat256 f0, f1;
                        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
                        c_hq0[1] = gur2; c_hq1[1] = gur2;
                        v_f8_st_tnsr(c_hq0, hq_tile, om11_clear_neg0_f8(f0));
                        v_f8_st_tnsr(c_hq1, hq_tile, om11_clear_neg0_f8(f1));

                        bfloat128 s0v, s1v, s2v, s3v;
                        V11_SILU4_FAST(g0, g1, g2, g3, s0v, s1v, s2v, s3v);

                        c_xs_a[0] = nxt_r;
                        cur_xs = s_f32_ld_g((__global__ float*)gen_addr(c_xs_a, xs_sram));
                        cur_r  = nxt_r;
                        cur_wt = om11_hi16_to_f32(nxt_mw);

                        const bfloat128 h0 = v_bf16_mul_b(s0v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[0])); c_gu[0] += 128;
                        const bfloat128 h1 = v_bf16_mul_b(s1v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[1])); c_gu[0] += 128;
                        const bfloat128 h2 = v_bf16_mul_b(s2v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[2])); c_gu[0] += 128;
                        const bfloat128 h3 = v_bf16_mul_b(s3v, v_bf16_mul_b(LD_GU(c_gu, gu_raw), om11_ru[3]));
                        c_gu[0] = 0; c_gu[1] += 1;

                        const float64 hw_new = sc_new * (float64)wxs1;
                        const int64 pk_new = ((as_int64(hw_new) + (int64)0x7fff) & (int64)0xffff0000) | (int64)r1;

                        om11_ph2[0] = om11_ph[0]; om11_ph2[1] = om11_ph[1];
                        om11_ph2[2] = om11_ph[2]; om11_ph2[3] = om11_ph[3];
                        om11_ph[0] = h0; om11_ph[1] = h1; om11_ph[2] = h2; om11_ph[3] = h3;
                        mb1 = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(h0), v_bf16_abs_b(h1)),
                                           v_bf16_max_b(v_bf16_abs_b(h2), v_bf16_abs_b(h3)));
                        inv2 = inv_new; pk2 = pk_new; gur2 = gur1;
                        r1 = this_r; wxs1 = this_wxs; gur1 = gu_r;
                    }

                    float64 sc_l; bfloat128 inv_l;
                    if (blk_len >= 2) {
                        const bfloat128 q0 = v_bf16_mul_b(om11_ph2[0], inv2);
                        const bfloat128 q1 = v_bf16_mul_b(om11_ph2[1], inv2);
                        const bfloat128 q2 = v_bf16_mul_b(om11_ph2[2], inv2);
                        const bfloat128 q3 = v_bf16_mul_b(om11_ph2[3], inv2);
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, hs_lane, pk2, hs_vec);
                        ++hs_lane;

                        V11_AMAX_TO_SC_INV(mb1, c4, c2, c1, sc_l, inv_l);

                        minifloat256 f0, f1;
                        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
                        c_hq0[1] = gur2; c_hq1[1] = gur2;
                        v_f8_st_tnsr(c_hq0, hq_tile, om11_clear_neg0_f8(f0));
                        v_f8_st_tnsr(c_hq1, hq_tile, om11_clear_neg0_f8(f1));
                    } else {
                        V11_AMAX_TO_SC_INV(mb1, c4, c2, c1, sc_l, inv_l);
                    }
                    {
                        const float64 hw_l = sc_l * (float64)wxs1;
                        const int64 pk_l = ((as_int64(hw_l) + (int64)0x7fff) & (int64)0xffff0000) | (int64)r1;
                        hs_vec = v_i32_sel_eq_i32_b(lid_i, hs_lane, pk_l, hs_vec);
                        ++hs_lane;
                        c_hq0[1] = gur1; c_hq1[1] = gur1;
                        om11_quant_hq_v(hq_tile, c_hq0, c_hq1, om11_ph[0], om11_ph[1], om11_ph[2], om11_ph[3], inv_l);
                    }
                    v_i32_st_tnsr_partial((int5){dn_row_base + blk_beg, 0, 0, 0, 0}, hs_all, hs_vec, hs_lane - 1, 0);
                }
            }
        }
    }

    // =========================================================================
    // PART C: FLAT-24 TRUE 3-ROW RING-BUFFERED HBM GATHER (g+2 -> x_pool[bank])
    // =========================================================================
    if (do_gather && s0 >= 0) {
        const int g_slot0 = s0 & 0xffff;
        int bc = (s0 >> 16) & 0xff;
        if (bc > 16) bc = 16;

        int nm_c[16], fo_c[16], ro_c[16], off_c[17];
        int tot_c = 0;
        int5 c_hdr = {0, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int b = 0; b < bc; ++b) {
            off_c[b] = tot_c;
            const int sl = g_slot0 + b;
            c_hdr[1] = sl >> 3;
            c_hdr[0] = ((sl & 7) << 3) + 1;
            const int nm = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int fo = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr)); c_hdr[0] += 1;
            const int ro = s_i32_ld_g((__global__ int*)gen_addr(c_hdr, sram_hdr));
            nm_c[b] = nm;
            fo_c[b] = fo;
            ro_c[b] = ro;
            tot_c += nm;
        }
        off_c[bc] = tot_c;

        const int gc_beg = (tot_c * tid) / 24;
        const int gc_end = (tot_c * (tid + 1)) / 24;
        if (gc_beg < gc_end) {
            int5 cr0 = {   0, 0, 0, 0, 0}, cr1 = { 256, 0, 0, 0, 0}, cr2 = { 512, 0, 0, 0, 0}, cr3 = { 768, 0, 0, 0, 0};
            int5 cr4 = {1024, 0, 0, 0, 0}, cr5 = {1280, 0, 0, 0, 0}, cr6 = {1536, 0, 0, 0, 0}, cr7 = {1792, 0, 0, 0, 0};
            int5 cw0 = {   0, 0, 0, 0, 0}, cw1 = { 256, 0, 0, 0, 0}, cw2 = { 512, 0, 0, 0, 0}, cw3 = { 768, 0, 0, 0, 0};
            int5 cw4 = {1024, 0, 0, 0, 0}, cw5 = {1280, 0, 0, 0, 0}, cw6 = {1536, 0, 0, 0, 0}, cw7 = {1792, 0, 0, 0, 0};
            int5 c_mw = {0, 0, 0, 0, 0};

            #pragma clang loop unroll(disable)
            for (int bi = 0; bi < bc; ++bi) {
                const int b_lo = off_c[bi], b_hi = off_c[bi + 1];
                if (b_hi <= gc_beg || b_lo >= gc_end) continue;
                const int m_beg = (gc_beg > b_lo) ? (gc_beg - b_lo) : 0;
                const int m_end = (gc_end < b_hi) ? (gc_end - b_lo) : nm_c[bi];
                if (m_beg >= m_end) continue;
                const int fo = fo_c[bi];
                const int dst_base = ro_c[bi];

                c_mw[0] = fo + m_beg;
                int m = m_beg;
                if (m + 2 < m_end) {
                    const int r0 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                    const int r1 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                    const int r2 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;

                    SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r0);
                    minifloat256 a0 = LD_XHBM(cr0, x_hbm), a1 = LD_XHBM(cr1, x_hbm);
                    minifloat256 a2 = LD_XHBM(cr2, x_hbm), a3 = LD_XHBM(cr3, x_hbm);
                    minifloat256 a4 = LD_XHBM(cr4, x_hbm), a5 = LD_XHBM(cr5, x_hbm);
                    minifloat256 a6 = LD_XHBM(cr6, x_hbm), a7 = LD_XHBM(cr7, x_hbm);

                    SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r1);
                    minifloat256 b0 = LD_XHBM(cr0, x_hbm), b1 = LD_XHBM(cr1, x_hbm);
                    minifloat256 b2 = LD_XHBM(cr2, x_hbm), b3 = LD_XHBM(cr3, x_hbm);
                    minifloat256 b4 = LD_XHBM(cr4, x_hbm), b5 = LD_XHBM(cr5, x_hbm);
                    minifloat256 b6 = LD_XHBM(cr6, x_hbm), b7 = LD_XHBM(cr7, x_hbm);

                    SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, r2);
                    minifloat256 c0 = LD_XHBM(cr0, x_hbm), c1 = LD_XHBM(cr1, x_hbm);
                    minifloat256 c2 = LD_XHBM(cr2, x_hbm), c3 = LD_XHBM(cr3, x_hbm);
                    minifloat256 c4 = LD_XHBM(cr4, x_hbm), c5 = LD_XHBM(cr5, x_hbm);
                    minifloat256 c6 = LD_XHBM(cr6, x_hbm), c7 = LD_XHBM(cr7, x_hbm);

                    int dst = dst_base + m;
                    const int n3 = (m_end - m - 3) / 3;
                    #pragma clang loop unroll(disable)
                    for (int it = 0; it < n3; ++it) {
                        const int nr0 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                        SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst);
                        v_f8_st_tnsr(cw0, x_pool, a0); v_f8_st_tnsr(cw1, x_pool, a1);
                        v_f8_st_tnsr(cw2, x_pool, a2); v_f8_st_tnsr(cw3, x_pool, a3);
                        v_f8_st_tnsr(cw4, x_pool, a4); v_f8_st_tnsr(cw5, x_pool, a5);
                        v_f8_st_tnsr(cw6, x_pool, a6); v_f8_st_tnsr(cw7, x_pool, a7);
                        SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, nr0);
                        a0 = LD_XHBM(cr0, x_hbm); a1 = LD_XHBM(cr1, x_hbm);
                        a2 = LD_XHBM(cr2, x_hbm); a3 = LD_XHBM(cr3, x_hbm);
                        a4 = LD_XHBM(cr4, x_hbm); a5 = LD_XHBM(cr5, x_hbm);
                        a6 = LD_XHBM(cr6, x_hbm); a7 = LD_XHBM(cr7, x_hbm);

                        const int nr1 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                        SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 1);
                        v_f8_st_tnsr(cw0, x_pool, b0); v_f8_st_tnsr(cw1, x_pool, b1);
                        v_f8_st_tnsr(cw2, x_pool, b2); v_f8_st_tnsr(cw3, x_pool, b3);
                        v_f8_st_tnsr(cw4, x_pool, b4); v_f8_st_tnsr(cw5, x_pool, b5);
                        v_f8_st_tnsr(cw6, x_pool, b6); v_f8_st_tnsr(cw7, x_pool, b7);
                        SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, nr1);
                        b0 = LD_XHBM(cr0, x_hbm); b1 = LD_XHBM(cr1, x_hbm);
                        b2 = LD_XHBM(cr2, x_hbm); b3 = LD_XHBM(cr3, x_hbm);
                        b4 = LD_XHBM(cr4, x_hbm); b5 = LD_XHBM(cr5, x_hbm);
                        b6 = LD_XHBM(cr6, x_hbm); b7 = LD_XHBM(cr7, x_hbm);

                        const int nr2 = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                        SET_C8_Y(cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7, dst + 2);
                        v_f8_st_tnsr(cw0, x_pool, c0); v_f8_st_tnsr(cw1, x_pool, c1);
                        v_f8_st_tnsr(cw2, x_pool, c2); v_f8_st_tnsr(cw3, x_pool, c3);
                        v_f8_st_tnsr(cw4, x_pool, c4); v_f8_st_tnsr(cw5, x_pool, c5);
                        v_f8_st_tnsr(cw6, x_pool, c6); v_f8_st_tnsr(cw7, x_pool, c7);
                        SET_C8_Y(cr0, cr1, cr2, cr3, cr4, cr5, cr6, cr7, nr2);
                        c0 = LD_XHBM(cr0, x_hbm); c1 = LD_XHBM(cr1, x_hbm);
                        c2 = LD_XHBM(cr2, x_hbm); c3 = LD_XHBM(cr3, x_hbm);
                        c4 = LD_XHBM(cr4, x_hbm); c5 = LD_XHBM(cr5, x_hbm);
                        c6 = LD_XHBM(cr6, x_hbm); c7 = LD_XHBM(cr7, x_hbm);
                        dst += 3;
                        m   += 3;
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
                    const int rk = s_i32_ld_g((__global__ int*)gen_addr(c_mw, sram_mw)) & 0xffff; c_mw[0] += 1;
                    int5 cl = {0, rk, 0, 0, 0}, cs = {0, dst_base + m, 0, 0, 0};
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; ++c) {
                        v_f8_st_tnsr(cs, x_pool, LD_XHBM(cl, x_hbm));
                        cl[0] += 256; cs[0] += 256;
                    }
                }
            }
        }
    }
}
