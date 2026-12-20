// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   4K/8K MoE Epilogue ScatterAdd + Finalize with Folded FP8 `sh_w2` Descale (`opt_pf_v4_moe_fin.o`).
//
// Upgrades over `opt_pf_moe_fin.o`:
//   - Supports `cap` <= 512, `n_slots` <= 512 (`meta0` table +8 rows).
//   - `op_flags bit 15` (`no_rmw`): disjoint-owner `ld+add+st` for HBM `moe_acc`.
//   - `op_flags bit 7`  (`sh_fp8_ds`): folds FP8 `sh_w2` descale (`sh_out_raw * sh_act_s[r] * sh_w2_s_int[c]`)
//     directly into `moe_acc + sh_out -> block_out` (passes `sh_w2_s_int` in `t0` and `sh_act_s` in `t4`)!
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int omf4_meta_eid(int meta0) {
    return (meta0 & 0x40000000) ? (meta0 & 0xff) : (meta0 & 0xffff);
}
static inline int omf4_get_nm(tensor m_tnsr, int sl, int meta0, int cap, int Tp) {
    const int packed_nm = (meta0 & 0x40000000) ? ((meta0 >> 22) & 0xff) : ((meta0 >> 16) & 0x3fff);
    if (packed_nm > 0 && packed_nm <= cap) return packed_nm;
    int nm = 0;
    #pragma clang loop unroll(disable)
    for (int m = 0; m < cap; ++m) {
        const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, m_tnsr));
        if ((unsigned int)r >= (unsigned int)Tp) break;
        ++nm;
    }
    return nm;
}
static inline int omf4_lower_bound(tensor sram_meta, int sl, int n_m, int tgt) {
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

void main(tensor sh_w2_s_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor sh_act_s, tensor xs_hbm, tensor x_pool, tensor xs_pool,
          tensor gu_raw, tensor hq_tile, tensor hs_rd, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    (void)tok_w; (void)xs_hbm; (void)x_pool; (void)xs_pool;
    (void)hq_tile; (void)sram_wt; (void)s0;
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int lazy_stage = (op_flags >> 5) & 1;
    const int s2_bf16    = (op_flags >> 6) & 1;
    const int sh_fp8_ds  = (op_flags >> 7) & 1;
    const int add_shared = (op_flags >> 8) & 1;
    const int no_rmw     = (op_flags >> 15) & 1;
    if (no_rmw) {
        cache_invalidate(SW_D);
    }

    const int sc_slot0 = (slot_a >= 0) ? (slot_a & 0xffff) : -1;
    int bb = (slot_a >= 0) ? ((slot_a >> 16) & 0xff) : 0;
    if (slot_a >= 0 && bb <= 0) bb = 1;

    const int Tp = get_dim_size(moe_acc, 1);
    const int tok_id = tid >> 3;
    const int col_id = (tid + tok_id * 3) & 7;
    const int c0 = col_id << 8;
    const int c1 = c0 + 128;
    const int r_beg = (Tp * tok_id) / 3;
    const int r_end = (Tp * (tok_id + 1)) / 3;
    if (r_beg >= r_end) return;

    const int fin_col = slot_b;
    const int max_fin = get_dim_size(block_out, 1);
    int n_fin = (fin_col >= 0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, fin_col, 0, 0, 0}, sram_meta)) : 0;
    if (n_fin < 0) n_fin = 0;
    if (n_fin > max_fin) n_fin = max_fin;

    if (sc_slot0 >= 0 && bb > 0) {
        const int n_slots_m = get_dim_size(meta, 1);
        const int has_m0_tbl = (!lazy_stage) && (get_dim_size(sram_meta, 1) >= n_slots_m + 8);
        const unsigned rmw_bf16 = MkRMW(e_rmw_bf16, e_rmw_add, e_rmw_atomic, e_tnsr_dt_srf);
        #pragma clang loop unroll(disable)
        for (int bi = 0; bi < bb; ++bi) {
            const int sl = sc_slot0 + bi;
            const int meta0 = has_m0_tbl
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl & 63, n_slots_m + (sl >> 6), 0, 0, 0}, sram_meta))
                : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
            if (meta0 < 0) continue;
            const int pe = omf4_meta_eid(meta0);
            const int n_m = omf4_get_nm(sram_meta, sl, meta0, cap, Tp);
            if (n_m <= 0) continue;

            int lo, hi_r;
            if (meta0 & 0x40000000) {
                const int sp1 = (meta0 >> 8) & 0x7f;
                const int d2  = (meta0 >> 15) & 0x7f;
                const int sp2 = sp1 + d2;
                lo   = (tok_id == 0) ? 0   : ((tok_id == 1) ? sp1 : sp2);
                hi_r = (tok_id == 0) ? sp1 : ((tok_id == 1) ? sp2 : n_m);
            } else {
                lo = (r_beg <= 0) ? 0 : omf4_lower_bound(sram_meta, sl, n_m, r_beg);
                if (lo >= n_m) continue;
                hi_r = (r_end >= Tp) ? n_m : omf4_lower_bound(sram_meta, sl, n_m, r_end);
            }
            if (lo >= hi_r) continue;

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
            const bfloat128 s01_bf = s2_bf16
                ? v_bf16_ld_tnsr_b((int5){c0, pe, 0, 0, 0}, s2_int)
                : v_convert_f32_to_bf16_all_b((float64_pair_t){
                    v_f32_ld_tnsr_b((int5){c0,      pe, 0, 0, 0}, s2_int),
                    v_f32_ld_tnsr_b((int5){c0 + 64, pe, 0, 0, 0}, s2_int)
                  });
            const bfloat128 s23_bf = s2_bf16
                ? v_bf16_ld_tnsr_b((int5){c1, pe, 0, 0, 0}, s2_int)
                : v_convert_f32_to_bf16_all_b((float64_pair_t){
                    v_f32_ld_tnsr_b((int5){c1,      pe, 0, 0, 0}, s2_int),
                    v_f32_ld_tnsr_b((int5){c1 + 64, pe, 0, 0, 0}, s2_int)
                  });

            int m = lo;
            if (!no_rmw) {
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
                        v_bf16_st_tnsr_rmw((int5){c0, r0, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x00, h0b), s01_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c1, r0, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x01, h0b), s23_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c0, r1, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x10, h1b), s01_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c1, r1, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x11, h1b), s23_bf), rmw_bf16);

                        const bfloat128 x20 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 2, 0, 0, 0}, out_raw);
                        const bfloat128 x21 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 2, 0, 0, 0}, out_raw);
                        const bfloat128 x30 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 3, 0, 0, 0}, out_raw);
                        const bfloat128 x31 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 3, 0, 0, 0}, out_raw);
                        const bfloat128 h2b = (bfloat128)hw2, h3b = (bfloat128)hw3;
                        v_bf16_st_tnsr_rmw((int5){c0, r2, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x20, h2b), s01_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c1, r2, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x21, h2b), s23_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c0, r3, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x30, h3b), s01_bf), rmw_bf16);
                        v_bf16_st_tnsr_rmw((int5){c1, r3, 0, 0, 0}, moe_acc, v_bf16_mul_b(v_bf16_mul_b(x31, h3b), s23_bf), rmw_bf16);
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
            } else {
                #pragma clang loop unroll(disable)
                while (m < hi_r) {
                    const int blk_end = ((m + 16) & ~15);
                    const int seg_end = (blk_end < hi_r) ? blk_end : hi_r;
                    const int blk_base = (m >> 4) << 6;
                    #pragma clang loop unroll(disable)
                    for (; m < seg_end; ++m) {
                        const int col = blk_base + ((m & 15) << 1);
                        const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){col + 0, bi, 0, 0, 0}, hs_rd));
                        const float hwa = s_f32_ld_g((__global__ float*)gen_addr((int5){col + 1, bi, 0, 0, 0}, hs_rd));
                        const bfloat128 hb = (bfloat128)hwa;
                        const bfloat128 r00 = v_bf16_ld_tnsr_b((int5){c0, out_base + m, 0, 0, 0}, out_raw);
                        const bfloat128 r01 = v_bf16_ld_tnsr_b((int5){c1, out_base + m, 0, 0, 0}, out_raw);
                        const bfloat128 y00 = v_bf16_ld_tnsr_b((int5){c0, ra, 0, 0, 0}, moe_acc);
                        const bfloat128 y01 = v_bf16_ld_tnsr_b((int5){c1, ra, 0, 0, 0}, moe_acc);
                        v_bf16_st_tnsr((int5){c0, ra, 0, 0, 0}, moe_acc, v_bf16_mac_b(v_bf16_mul_b(r00, hb), s01_bf, y00));
                        v_bf16_st_tnsr((int5){c1, ra, 0, 0, 0}, moe_acc, v_bf16_mac_b(v_bf16_mul_b(r01, hb), s23_bf, y01));
                    }
                }
            }
        }
    }

    if (n_fin > 0) {
        if (no_rmw) cache_invalidate(SW_D);
        const int r_lim = (r_end < n_fin) ? r_end : n_fin;
        bfloat128 sh_s01 = (bfloat128)1.0f, sh_s23 = (bfloat128)1.0f;
        if (add_shared && sh_fp8_ds) {
            sh_s01 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, sh_w2_s_int),
                v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sh_w2_s_int)
            });
            sh_s23 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, sh_w2_s_int),
                v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, sh_w2_s_int)
            });
            #pragma clang loop unroll(disable)
            for (int rp = r_beg; rp < r_lim; rp += 16) {
                prefetch((__global__ void*)gen_addr((int5){rp, 0, 0, 0, 0}, sh_act_s));
            }
        }

        int r = r_beg;
        #pragma clang loop unroll(disable)
        for (; r + 3 < r_lim; r += 4) {
            bfloat128 m00 = v_bf16_ld_tnsr_b((int5){c0, r + 0, 0, 0, 0}, moe_acc);
            bfloat128 m01 = v_bf16_ld_tnsr_b((int5){c1, r + 0, 0, 0, 0}, moe_acc);
            bfloat128 m10 = v_bf16_ld_tnsr_b((int5){c0, r + 1, 0, 0, 0}, moe_acc);
            bfloat128 m11 = v_bf16_ld_tnsr_b((int5){c1, r + 1, 0, 0, 0}, moe_acc);
            bfloat128 m20 = v_bf16_ld_tnsr_b((int5){c0, r + 2, 0, 0, 0}, moe_acc);
            bfloat128 m21 = v_bf16_ld_tnsr_b((int5){c1, r + 2, 0, 0, 0}, moe_acc);
            bfloat128 m30 = v_bf16_ld_tnsr_b((int5){c0, r + 3, 0, 0, 0}, moe_acc);
            bfloat128 m31 = v_bf16_ld_tnsr_b((int5){c1, r + 3, 0, 0, 0}, moe_acc);
            if (add_shared) {
                if (sh_fp8_ds) {
                    const bfloat128 rs0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r + 0, 0, 0, 0, 0}, sh_act_s));
                    const bfloat128 rs1 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r + 1, 0, 0, 0, 0}, sh_act_s));
                    const bfloat128 rs2 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r + 2, 0, 0, 0, 0}, sh_act_s));
                    const bfloat128 rs3 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r + 3, 0, 0, 0, 0}, sh_act_s));
                    m00 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, r + 0, 0, 0, 0}, gu_raw), rs0), sh_s01, m00);
                    m01 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, r + 0, 0, 0, 0}, gu_raw), rs0), sh_s23, m01);
                    m10 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, r + 1, 0, 0, 0}, gu_raw), rs1), sh_s01, m10);
                    m11 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, r + 1, 0, 0, 0}, gu_raw), rs1), sh_s23, m11);
                    m20 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, r + 2, 0, 0, 0}, gu_raw), rs2), sh_s01, m20);
                    m21 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, r + 2, 0, 0, 0}, gu_raw), rs2), sh_s23, m21);
                    m30 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, r + 3, 0, 0, 0}, gu_raw), rs3), sh_s01, m30);
                    m31 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, r + 3, 0, 0, 0}, gu_raw), rs3), sh_s23, m31);
                } else {
                    m00 = v_bf16_add_b(m00, v_bf16_ld_tnsr_b((int5){c0, r + 0, 0, 0, 0}, gu_raw));
                    m01 = v_bf16_add_b(m01, v_bf16_ld_tnsr_b((int5){c1, r + 0, 0, 0, 0}, gu_raw));
                    m10 = v_bf16_add_b(m10, v_bf16_ld_tnsr_b((int5){c0, r + 1, 0, 0, 0}, gu_raw));
                    m11 = v_bf16_add_b(m11, v_bf16_ld_tnsr_b((int5){c1, r + 1, 0, 0, 0}, gu_raw));
                    m20 = v_bf16_add_b(m20, v_bf16_ld_tnsr_b((int5){c0, r + 2, 0, 0, 0}, gu_raw));
                    m21 = v_bf16_add_b(m21, v_bf16_ld_tnsr_b((int5){c1, r + 2, 0, 0, 0}, gu_raw));
                    m30 = v_bf16_add_b(m30, v_bf16_ld_tnsr_b((int5){c0, r + 3, 0, 0, 0}, gu_raw));
                    m31 = v_bf16_add_b(m31, v_bf16_ld_tnsr_b((int5){c1, r + 3, 0, 0, 0}, gu_raw));
                }
            }
            v_bf16_st_tnsr((int5){c0, r + 0, 0, 0, 0}, block_out, m00);
            v_bf16_st_tnsr((int5){c1, r + 0, 0, 0, 0}, block_out, m01);
            v_bf16_st_tnsr((int5){c0, r + 1, 0, 0, 0}, block_out, m10);
            v_bf16_st_tnsr((int5){c1, r + 1, 0, 0, 0}, block_out, m11);
            v_bf16_st_tnsr((int5){c0, r + 2, 0, 0, 0}, block_out, m20);
            v_bf16_st_tnsr((int5){c1, r + 2, 0, 0, 0}, block_out, m21);
            v_bf16_st_tnsr((int5){c0, r + 3, 0, 0, 0}, block_out, m30);
            v_bf16_st_tnsr((int5){c1, r + 3, 0, 0, 0}, block_out, m31);
        }
        #pragma clang loop unroll(disable)
        for (; r < r_lim; ++r) {
            bfloat128 m0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, moe_acc);
            bfloat128 m1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, moe_acc);
            if (add_shared) {
                if (sh_fp8_ds) {
                    const bfloat128 rs = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, sh_act_s));
                    m0 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu_raw), rs), sh_s01, m0);
                    m1 = v_bf16_mac_b(v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu_raw), rs), sh_s23, m1);
                } else {
                    m0 = v_bf16_add_b(m0, v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu_raw));
                    m1 = v_bf16_add_b(m1, v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu_raw));
                }
            }
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, block_out, m0);
            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, block_out, m1);
        }
    }
}
