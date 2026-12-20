// SPDX-License-Identifier: Apache-2.0
// Prefill v2 FLAT-24 Load-Balanced MoE MME Prologue (op=0) with `skip_x` (bit 13) for T_chunk=4096!
//   - Clears F32 [2048, T] SRAM moe_acc
//   - Copies xs_hbm -> xs_sram, s13_int -> s13_sram, optional x_hbm -> x_sram_f8 (skipped when op_flags bit 13=1!)
//     and optional s2_int -> s2_sram (skipped when op_flags bit 12=1!)
//   - Stages meta/tok_w -> sram_meta/sram_wt + compact meta0 table (up to 384 slots!)
//   - FLAT-24 gathers initial g=0,1 (up to 24 experts) from x_hbm -> x_pool
// ABI: 100% drop-in compatible with opt_gdn_moe_mme_gather.o!
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int omg_get_nm(tensor m_tnsr, int sl, int meta0, int cap, int Tp) {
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

static inline void omg_copy_row_2048(tensor src, int src_r, tensor dst, int dst_r) {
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

static inline void omg_stage_slot(tensor meta, tensor tok_w, tensor sram_meta, tensor sram_wt, int sl, int cap) {
    const int m_len = get_dim_size(meta, 0);
    #pragma clang loop unroll(disable)
    for (int off = 0; off < m_len; off += 64) {
        const int rem = m_len - off;
        const int64 mv = (rem >= 64)
            ? v_i32_ld_tnsr_b((int5){off, sl, 0, 0, 0}, meta)
            : v_i32_ld_tnsr_partial_b((int5){off, sl, 0, 0, 0}, meta, rem - 1, 0, 0, (int64)-1);
        v_i32_st_tnsr((int5){off, sl, 0, 0, 0}, sram_meta, mv);
    }
    #pragma clang loop unroll(disable)
    for (int off = 0; off < cap; off += 64) {
        const int rem = cap - off;
        const float64 wv = (rem >= 64)
            ? v_f32_ld_tnsr_b((int5){off, sl, 0, 0, 0}, tok_w)
            : v_f32_ld_tnsr_partial_b((int5){off, sl, 0, 0, 0}, tok_w, rem - 1, 0, 0, (float64)0.0f);
        v_f32_st_tnsr((int5){off, sl, 0, 0, 0}, sram_wt, wv);
    }
}

void main(tensor s13_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor xs_pool,
          tensor gu_raw, tensor hq_tile, tensor hs_pool, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    (void)xs_pool; (void)block_out;
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int clear_acc = (op_flags >> 9) & 1;
    const int flag10    = (op_flags >> 10) & 1;
    const int pp_mode   = (op_flags >> 11) & 1;
    const int skip_s2   = (op_flags >> 12) & 1;
    const int skip_x    = (op_flags >> 13) & 1;
    const int bf16_acc  = (op_flags >> 14) & 1;

    if (clear_acc) {
        const int T_acc = get_dim_size(moe_acc, 1);
        if (bf16_acc) {
            const bfloat128 zbf = (bfloat128)0.0f;
            #pragma clang loop unroll(disable)
            for (int r = tid; r < T_acc; r += n_tpcs) {
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 2048; c += 512) {
                    v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, moe_acc, zbf);
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, moe_acc, zbf);
                    v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, moe_acc, zbf);
                    v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, moe_acc, zbf);
                }
            }
        } else {
            const float64 zero = (float64)0.0f;
            #pragma clang loop unroll(disable)
            for (int r = tid; r < T_acc; r += n_tpcs) {
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 2048; c += 256) {
                    v_f32_st_tnsr((int5){c,       r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, moe_acc, zero);
                }
            }
        }
    }

    if (flag10) {
        const int Tp_c = get_dim_size(x_hbm, 1);
        if (!skip_x) {
            #pragma clang loop unroll(disable)
            for (int r = tid; r < Tp_c; r += n_tpcs) {
                omg_copy_row_2048(x_hbm, r, hq_tile, r);
            }
        }
        // Cache-line-exclusive (64-float = 256B per TPC) xs_hbm -> xs_sram copy: ZERO partial-store RMW race!
        #pragma clang loop unroll(disable)
        for (int r0 = tid * 64; r0 < Tp_c; r0 += n_tpcs * 64) {
            const int r_end = (r0 + 64 < Tp_c) ? (r0 + 64) : Tp_c;
            #pragma clang loop unroll(disable)
            for (int r = r0; r < r_end; ++r) {
                const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, xs_hbm);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs_pool, xs, 0, 0);
            }
        }
        if (pp_mode) {
            const int E_sc = get_dim_size(s2_int, 1);
            #pragma clang loop unroll(disable)
            for (int e = tid; e < E_sc; e += n_tpcs) {
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 1024; c += 256) {
                    const float64 a0 = v_f32_ld_tnsr_b((int5){c,       e, 0, 0, 0}, s13_int);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64,  e, 0, 0, 0}, s13_int);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, s13_int);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, s13_int);
                    v_f32_st_tnsr((int5){c,       e, 0, 0, 0}, gu_raw, a0);
                    v_f32_st_tnsr((int5){c + 64,  e, 0, 0, 0}, gu_raw, a1);
                    v_f32_st_tnsr((int5){c + 128, e, 0, 0, 0}, gu_raw, a2);
                    v_f32_st_tnsr((int5){c + 192, e, 0, 0, 0}, gu_raw, a3);
                }
                if (!skip_s2) {
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 2048; c += 256) {
                        const float64 b0 = v_f32_ld_tnsr_b((int5){c,       e, 0, 0, 0}, s2_int);
                        const float64 b1 = v_f32_ld_tnsr_b((int5){c + 64,  e, 0, 0, 0}, s2_int);
                        const float64 b2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, s2_int);
                        const float64 b3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, s2_int);
                        v_f32_st_tnsr((int5){c,       e, 0, 0, 0}, out_raw, b0);
                        v_f32_st_tnsr((int5){c + 64,  e, 0, 0, 0}, out_raw, b1);
                        v_f32_st_tnsr((int5){c + 128, e, 0, 0, 0}, out_raw, b2);
                        v_f32_st_tnsr((int5){c + 192, e, 0, 0, 0}, out_raw, b3);
                    }
                }
            }
        }
    }

    const int st_end = (slot_a > 0) ? slot_a : slot_b;
    if (st_end <= 0) return;
    const int n_slots = get_dim_size(meta, 1);
    const int sm_h = get_dim_size(sram_meta, 1);
    const int meta0_base = (sm_h >= n_slots + 6) ? n_slots : 0;
    #pragma clang loop unroll(disable)
    for (int gi = tid; gi < st_end; gi += n_tpcs) {
        omg_stage_slot(meta, tok_w, sram_meta, sram_wt, s0 + gi, cap);
    }
    // Cache-line-exclusive meta0 table write (1 TPC owns each entire 64-slot = 256B row!): ZERO partial-store RMW race!
    if (meta0_base > 0) {
        const int first_row = s0 >> 6;
        const int last_row  = (s0 + st_end - 1) >> 6;
        #pragma clang loop unroll(disable)
        for (int row = first_row + tid; row <= last_row; row += n_tpcs) {
            const int sl_lo = (row * 64 > s0) ? (row * 64) : s0;
            const int sl_hi = ((row + 1) * 64 < s0 + st_end) ? ((row + 1) * 64) : (s0 + st_end);
            #pragma clang loop unroll(disable)
            for (int sl = sl_lo; sl < sl_hi; ++sl) {
                const int m0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
                v_i32_st_tnsr_partial((int5){sl & 63, meta0_base + row, 0, 0, 0}, sram_meta, (int64)m0, 0, 0);
            }
        }
    }
    if (tid == n_tpcs - 1 && n_slots > 0) {
        const int fin_sl = n_slots - 1;
        const int64 fv = v_i32_ld_tnsr_partial_b((int5){0, fin_sl, 0, 0, 0}, meta, 0, 0, 0, (int64)0);
        v_i32_st_tnsr((int5){0, fin_sl, 0, 0, 0}, sram_meta, fv);
    }

    // FLAT-24 Load-Balanced Initial Gather of g=0,1 (up to 24 experts)!
    const int k_gather = slot_b;
    if (k_gather <= 0 || k_gather > 24) return;
    const int Tp = get_dim_size(x_hbm, 1);
    int nm_g[24], off_g[25];
    int tot_g = 0;
    #pragma clang loop unroll(disable)
    for (int gi = 0; gi < k_gather; ++gi) {
        off_g[gi] = tot_g;
        const int sl = s0 + gi;
        const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
        const int nm_b = (meta0 >= 0) ? omg_get_nm(meta, sl, meta0, cap, Tp) : 0;
        nm_g[gi] = nm_b;
        tot_g += nm_b;
    }
    off_g[k_gather] = tot_g;
    const int gg_beg = (tot_g * tid) / n_tpcs;
    const int gg_end = (tot_g * (tid + 1)) / n_tpcs;
    if (gg_beg < gg_end) {
        #pragma clang loop unroll(disable)
        for (int gi = 0; gi < k_gather; ++gi) {
            const int b_lo = off_g[gi], b_hi = off_g[gi + 1];
            if (b_hi <= gg_beg || b_lo >= gg_end) continue;
            const int m_beg = (gg_beg > b_lo) ? (gg_beg - b_lo) : 0;
            const int m_end = (gg_end < b_hi) ? (gg_end - b_lo) : nm_g[gi];
            const int sl = s0 + gi;
            const int dst_base = gi * cap;
            #pragma clang loop unroll(disable)
            for (int m = m_beg; m < m_end; ++m) {
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, meta));
                omg_copy_row_2048(x_hbm, r, x_pool, dst_base + m);
            }
        }
    }
}
