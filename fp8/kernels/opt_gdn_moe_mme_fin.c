// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D: Ultra-Fast Native v_bf16_mac_acc32_b 2D ScatterAdd + 2-Row Finalize (op=2)!
// Matches opt_gdn_moe_mme_swsc.c hs_pool cl_stride=192 (up to cap=256) and 100% ABI-compatible!
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int om_meta_eid(int meta0) {
    return (meta0 & 0x40000000) ? (meta0 & 0xff) : (meta0 & 0xffff);
}
static inline int om_get_nm(tensor m_tnsr, int sl, int meta0, int cap, int Tp) {
    const int packed_nm = (meta0 & 0x40000000) ? ((meta0 >> 22) & 0xff) : (meta0 >> 16);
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

void main(tensor s13_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor xs_pool,
          tensor gu_raw, tensor hq_tile, tensor hs_pool, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    (void)s13_int; (void)tok_w; (void)x_hbm; (void)xs_hbm; (void)x_pool; (void)xs_pool;
    (void)hq_tile; (void)sram_wt; (void)s0;
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int add_shared = (op_flags >> 8) & 1;
    const int hs_w = get_dim_size(hs_pool, 0);
    const int max_third = (hs_w >= 576) ? 96 : ((hs_w >= 192) ? 32 : 0);
    const int cl_stride = (hs_w >= 576) ? 192 : 64;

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
        const int has_m0_tbl = (get_dim_size(sram_meta, 1) >= n_slots_m + 6);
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
            const int n_m = om_get_nm(sram_meta, sl, meta0, cap, Tp);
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
                hi_r = (r_end >= Tp) ? n_m : om_lower_bound(sram_meta, sl, n_m, r_end);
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

    // Zero-Sync 2-Row Finalize (+sh_out -> block_out BF16)!
    if (n_fin > 0) {
        const int r_lim = (r_end < n_fin) ? r_end : n_fin;
        int r = r_beg;
        #pragma clang loop unroll(disable)
        for (; r + 1 < r_lim; r += 2) {
            const int r1 = r + 1;
            float64 ma0 = v_f32_ld_tnsr_b((int5){c0,      r,  0, 0, 0}, moe_acc);
            float64 ma1 = v_f32_ld_tnsr_b((int5){c0 + 64, r,  0, 0, 0}, moe_acc);
            float64 ma2 = v_f32_ld_tnsr_b((int5){c1,      r,  0, 0, 0}, moe_acc);
            float64 ma3 = v_f32_ld_tnsr_b((int5){c1 + 64, r,  0, 0, 0}, moe_acc);
            float64 mb0 = v_f32_ld_tnsr_b((int5){c0,      r1, 0, 0, 0}, moe_acc);
            float64 mb1 = v_f32_ld_tnsr_b((int5){c0 + 64, r1, 0, 0, 0}, moe_acc);
            float64 mb2 = v_f32_ld_tnsr_b((int5){c1,      r1, 0, 0, 0}, moe_acc);
            float64 mb3 = v_f32_ld_tnsr_b((int5){c1 + 64, r1, 0, 0, 0}, moe_acc);
            if (add_shared) {
                const float64_pair_t sa0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r,  0, 0, 0}, gu_raw));
                const float64_pair_t sa1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r,  0, 0, 0}, gu_raw));
                const float64_pair_t sb0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r1, 0, 0, 0}, gu_raw));
                const float64_pair_t sb1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r1, 0, 0, 0}, gu_raw));
                ma0 += sa0.v1; ma1 += sa0.v2; ma2 += sa1.v1; ma3 += sa1.v2;
                mb0 += sb0.v1; mb1 += sb0.v2; mb2 += sb1.v1; mb3 += sb1.v2;
            }
            v_bf16_st_tnsr((int5){c0, r,  0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ma0, ma1}));
            v_bf16_st_tnsr((int5){c1, r,  0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ma2, ma3}));
            v_bf16_st_tnsr((int5){c0, r1, 0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){mb0, mb1}));
            v_bf16_st_tnsr((int5){c1, r1, 0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){mb2, mb3}));
        }
        if (r < r_lim) {
            float64 m0 = v_f32_ld_tnsr_b((int5){c0,      r, 0, 0, 0}, moe_acc);
            float64 m1 = v_f32_ld_tnsr_b((int5){c0 + 64, r, 0, 0, 0}, moe_acc);
            float64 m2 = v_f32_ld_tnsr_b((int5){c1,      r, 0, 0, 0}, moe_acc);
            float64 m3 = v_f32_ld_tnsr_b((int5){c1 + 64, r, 0, 0, 0}, moe_acc);
            if (add_shared) {
                const float64_pair_t sa0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu_raw));
                const float64_pair_t sa1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu_raw));
                m0 += sa0.v1; m1 += sa0.v2; m2 += sa1.v1; m3 += sa1.v2;
            }
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){m0, m1}));
            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){m2, m3}));
        }
    }
}
