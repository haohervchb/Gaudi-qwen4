// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   FLAT-24 Load-Balanced MoE Prologue (op=0) supporting T_chunk=4096 & 8192, cap <= 512, n_slots <= 512,
//   and 64-float vectorized `xs_hbm -> xs_sram` copy (`opt_pf_v4_moe_gather.o`).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int omg4_get_nm(tensor m_tnsr, int sl, int meta0, int cap, int Tp) {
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

static inline void omg4_copy_row_2048(tensor src, int src_r, tensor dst, int dst_r) {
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

static inline void omg4_stage_slot(tensor meta, tensor tok_w, tensor sram_meta, tensor sram_wt, int sl, int cap, int Tp) {
    const int m_len = get_dim_size(meta, 0);
    const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
    if (meta0 < 0) {
        v_i32_st_tnsr_partial((int5){0, sl, 0, 0, 0}, sram_meta, (int64)meta0, 0, 0);
        return;
    }
    const int packed_nm = (meta0 & 0x40000000) ? ((meta0 >> 22) & 0xff) : ((meta0 >> 16) & 0x3fff);
    const int nm = (packed_nm > 0 && packed_nm <= cap) ? packed_nm : omg4_get_nm(meta, sl, meta0, cap, Tp);
    if (nm <= 0) {
        v_i32_st_tnsr_partial((int5){0, sl, 0, 0, 0}, sram_meta, (int64)meta0, 0, 0);
        return;
    }
    const int m_need = (nm + 2 < m_len) ? (nm + 2) : m_len;
    #pragma clang loop unroll(disable)
    for (int off = 0; off < m_need; off += 64) {
        const int rem = m_need - off;
        const int64 mv = (rem >= 64)
            ? v_i32_ld_tnsr_b((int5){off, sl, 0, 0, 0}, meta)
            : v_i32_ld_tnsr_partial_b((int5){off, sl, 0, 0, 0}, meta, rem - 1, 0, 0, (int64)-1);
        v_i32_st_tnsr((int5){off, sl, 0, 0, 0}, sram_meta, mv);
    }
    #pragma clang loop unroll(disable)
    for (int off = 0; off < nm; off += 64) {
        const int rem = nm - off;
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

    const int lazy_stage = (op_flags >> 5) & 1;
    const int s2_bf16   = (op_flags >> 6) & 1;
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
                omg4_copy_row_2048(x_hbm, r, hq_tile, r);
            }
        }
        // Fast vectorized 64-float copy when xs_hbm/hs_pool are 1D F32 [Tp_c], else safe per-row copy
        const int xs_d0 = get_dim_size(xs_hbm, 0);
        if (xs_d0 >= 64) {
            #pragma clang loop unroll(disable)
            for (int r0 = tid * 64; r0 < xs_d0; r0 += n_tpcs * 64) {
                const float64 xs = v_f32_ld_tnsr_b((int5){r0, 0, 0, 0, 0}, xs_hbm);
                v_f32_st_tnsr((int5){r0, 0, 0, 0, 0}, hs_pool, xs);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int r0 = tid * 64; r0 < Tp_c; r0 += n_tpcs * 64) {
                const int r_end = (r0 + 64 < Tp_c) ? (r0 + 64) : Tp_c;
                #pragma clang loop unroll(disable)
                for (int r = r0; r < r_end; ++r) {
                    const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, xs_hbm);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs_pool, xs, 0, 0);
                }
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
                    if (s2_bf16) {
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < 2048; c += 256) {
                            const float64 b0 = v_f32_ld_tnsr_b((int5){c,       e, 0, 0, 0}, s2_int);
                            const float64 b1 = v_f32_ld_tnsr_b((int5){c + 64,  e, 0, 0, 0}, s2_int);
                            const float64 b2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, s2_int);
                            const float64 b3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, s2_int);
                            v_bf16_st_tnsr((int5){c,       e, 0, 0, 0}, out_raw, v_convert_f32_to_bf16_all_b((float64_pair_t){b0, b1}));
                            v_bf16_st_tnsr((int5){c + 128, e, 0, 0, 0}, out_raw, v_convert_f32_to_bf16_all_b((float64_pair_t){b2, b3}));
                        }
                    } else {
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
    }

    const int st_end = (slot_a > 0) ? slot_a : slot_b;
    if (st_end <= 0) return;
    const int Tp = get_dim_size(x_hbm, 1);
    const int n_slots = get_dim_size(meta, 1);
    const int sm_h = get_dim_size(sram_meta, 1);
    const int meta0_base = (!lazy_stage && sm_h >= n_slots + 8) ? n_slots : 0;
    // Burst-prefetch meta0 headers over PCIe for all slots owned by this TPC before reading!
    #pragma clang loop unroll(disable)
    for (int gi = tid; gi < st_end; gi += n_tpcs) {
        prefetch((__global__ void*)gen_addr((int5){0, s0 + gi, 0, 0, 0}, meta));
    }
    #pragma clang loop unroll(disable)
    for (int gi = tid; gi < st_end; gi += n_tpcs) {
        omg4_stage_slot(meta, tok_w, sram_meta, sram_wt, s0 + gi, cap, Tp);
    }
    if (meta0_base > 0) {
        const int first_row = s0 >> 6;
        const int last_row  = (s0 + st_end - 1) >> 6;
        #pragma clang loop unroll(disable)
        for (int row = first_row + tid; row <= last_row; row += n_tpcs) {
            const int sl_lo = (row * 64 > s0) ? (row * 64) : s0;
            const int sl_hi = ((row + 1) * 64 < s0 + st_end) ? ((row + 1) * 64) : (s0 + st_end);
            // Burst-prefetch all 64 meta[0, sl] headers in parallel (overlaps 64 PCIe RTTs into 1!)
            #pragma clang loop unroll(disable)
            for (int sl = sl_lo; sl < sl_hi; ++sl) {
                prefetch((__global__ void*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
            }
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

    const int k_gather = slot_b;
    if (k_gather <= 0 || k_gather > 24) return;
    int nm_g[24], off_g[25];
    int tot_g = 0;
    #pragma clang loop unroll(disable)
    for (int gi = 0; gi < k_gather; ++gi) {
        prefetch((__global__ void*)gen_addr((int5){0, s0 + gi, 0, 0, 0}, meta));
    }
    #pragma clang loop unroll(disable)
    for (int gi = 0; gi < k_gather; ++gi) {
        off_g[gi] = tot_g;
        const int sl = s0 + gi;
        const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
        const int nm_b = (meta0 >= 0) ? omg4_get_nm(meta, sl, meta0, cap, Tp) : 0;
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
            for (int p = m_beg; p < m_end; p += 16) {
                prefetch((__global__ void*)gen_addr((int5){1 + p, sl, 0, 0, 0}, meta));
            }
            if (m_beg < m_end) {
                int r0 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m_beg, sl, 0, 0, 0}, meta));
                minifloat256 a0 = v_f8_ld_tnsr_b((int5){   0, r0, 0, 0, 0}, x_hbm);
                minifloat256 a1 = v_f8_ld_tnsr_b((int5){ 256, r0, 0, 0, 0}, x_hbm);
                minifloat256 a2 = v_f8_ld_tnsr_b((int5){ 512, r0, 0, 0, 0}, x_hbm);
                minifloat256 a3 = v_f8_ld_tnsr_b((int5){ 768, r0, 0, 0, 0}, x_hbm);
                minifloat256 a4 = v_f8_ld_tnsr_b((int5){1024, r0, 0, 0, 0}, x_hbm);
                minifloat256 a5 = v_f8_ld_tnsr_b((int5){1280, r0, 0, 0, 0}, x_hbm);
                minifloat256 a6 = v_f8_ld_tnsr_b((int5){1536, r0, 0, 0, 0}, x_hbm);
                minifloat256 a7 = v_f8_ld_tnsr_b((int5){1792, r0, 0, 0, 0}, x_hbm);
                int m = m_beg;
                #pragma clang loop unroll(disable)
                for (; m + 2 < m_end; m += 2) {
                    const int r1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m + 1, sl, 0, 0, 0}, meta));
                    const minifloat256 b0 = v_f8_ld_tnsr_b((int5){   0, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b1 = v_f8_ld_tnsr_b((int5){ 256, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b2 = v_f8_ld_tnsr_b((int5){ 512, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b3 = v_f8_ld_tnsr_b((int5){ 768, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b4 = v_f8_ld_tnsr_b((int5){1024, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b5 = v_f8_ld_tnsr_b((int5){1280, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b6 = v_f8_ld_tnsr_b((int5){1536, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b7 = v_f8_ld_tnsr_b((int5){1792, r1, 0, 0, 0}, x_hbm);
                    v_f8_st_tnsr((int5){   0, dst_base + m, 0, 0, 0}, x_pool, a0);
                    v_f8_st_tnsr((int5){ 256, dst_base + m, 0, 0, 0}, x_pool, a1);
                    v_f8_st_tnsr((int5){ 512, dst_base + m, 0, 0, 0}, x_pool, a2);
                    v_f8_st_tnsr((int5){ 768, dst_base + m, 0, 0, 0}, x_pool, a3);
                    v_f8_st_tnsr((int5){1024, dst_base + m, 0, 0, 0}, x_pool, a4);
                    v_f8_st_tnsr((int5){1280, dst_base + m, 0, 0, 0}, x_pool, a5);
                    v_f8_st_tnsr((int5){1536, dst_base + m, 0, 0, 0}, x_pool, a6);
                    v_f8_st_tnsr((int5){1792, dst_base + m, 0, 0, 0}, x_pool, a7);

                    const int r2 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m + 2, sl, 0, 0, 0}, meta));
                    a0 = v_f8_ld_tnsr_b((int5){   0, r2, 0, 0, 0}, x_hbm);
                    a1 = v_f8_ld_tnsr_b((int5){ 256, r2, 0, 0, 0}, x_hbm);
                    a2 = v_f8_ld_tnsr_b((int5){ 512, r2, 0, 0, 0}, x_hbm);
                    a3 = v_f8_ld_tnsr_b((int5){ 768, r2, 0, 0, 0}, x_hbm);
                    a4 = v_f8_ld_tnsr_b((int5){1024, r2, 0, 0, 0}, x_hbm);
                    a5 = v_f8_ld_tnsr_b((int5){1280, r2, 0, 0, 0}, x_hbm);
                    a6 = v_f8_ld_tnsr_b((int5){1536, r2, 0, 0, 0}, x_hbm);
                    a7 = v_f8_ld_tnsr_b((int5){1792, r2, 0, 0, 0}, x_hbm);
                    v_f8_st_tnsr((int5){   0, dst_base + m + 1, 0, 0, 0}, x_pool, b0);
                    v_f8_st_tnsr((int5){ 256, dst_base + m + 1, 0, 0, 0}, x_pool, b1);
                    v_f8_st_tnsr((int5){ 512, dst_base + m + 1, 0, 0, 0}, x_pool, b2);
                    v_f8_st_tnsr((int5){ 768, dst_base + m + 1, 0, 0, 0}, x_pool, b3);
                    v_f8_st_tnsr((int5){1024, dst_base + m + 1, 0, 0, 0}, x_pool, b4);
                    v_f8_st_tnsr((int5){1280, dst_base + m + 1, 0, 0, 0}, x_pool, b5);
                    v_f8_st_tnsr((int5){1536, dst_base + m + 1, 0, 0, 0}, x_pool, b6);
                    v_f8_st_tnsr((int5){1792, dst_base + m + 1, 0, 0, 0}, x_pool, b7);
                }
                if (m + 1 < m_end) {
                    const int r1 = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m + 1, sl, 0, 0, 0}, meta));
                    const minifloat256 b0 = v_f8_ld_tnsr_b((int5){   0, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b1 = v_f8_ld_tnsr_b((int5){ 256, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b2 = v_f8_ld_tnsr_b((int5){ 512, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b3 = v_f8_ld_tnsr_b((int5){ 768, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b4 = v_f8_ld_tnsr_b((int5){1024, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b5 = v_f8_ld_tnsr_b((int5){1280, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b6 = v_f8_ld_tnsr_b((int5){1536, r1, 0, 0, 0}, x_hbm);
                    const minifloat256 b7 = v_f8_ld_tnsr_b((int5){1792, r1, 0, 0, 0}, x_hbm);
                    v_f8_st_tnsr((int5){   0, dst_base + m, 0, 0, 0}, x_pool, a0);
                    v_f8_st_tnsr((int5){ 256, dst_base + m, 0, 0, 0}, x_pool, a1);
                    v_f8_st_tnsr((int5){ 512, dst_base + m, 0, 0, 0}, x_pool, a2);
                    v_f8_st_tnsr((int5){ 768, dst_base + m, 0, 0, 0}, x_pool, a3);
                    v_f8_st_tnsr((int5){1024, dst_base + m, 0, 0, 0}, x_pool, a4);
                    v_f8_st_tnsr((int5){1280, dst_base + m, 0, 0, 0}, x_pool, a5);
                    v_f8_st_tnsr((int5){1536, dst_base + m, 0, 0, 0}, x_pool, a6);
                    v_f8_st_tnsr((int5){1792, dst_base + m, 0, 0, 0}, x_pool, a7);
                    v_f8_st_tnsr((int5){   0, dst_base + m + 1, 0, 0, 0}, x_pool, b0);
                    v_f8_st_tnsr((int5){ 256, dst_base + m + 1, 0, 0, 0}, x_pool, b1);
                    v_f8_st_tnsr((int5){ 512, dst_base + m + 1, 0, 0, 0}, x_pool, b2);
                    v_f8_st_tnsr((int5){ 768, dst_base + m + 1, 0, 0, 0}, x_pool, b3);
                    v_f8_st_tnsr((int5){1024, dst_base + m + 1, 0, 0, 0}, x_pool, b4);
                    v_f8_st_tnsr((int5){1280, dst_base + m + 1, 0, 0, 0}, x_pool, b5);
                    v_f8_st_tnsr((int5){1536, dst_base + m + 1, 0, 0, 0}, x_pool, b6);
                    v_f8_st_tnsr((int5){1792, dst_base + m + 1, 0, 0, 0}, x_pool, b7);
                } else {
                    v_f8_st_tnsr((int5){   0, dst_base + m, 0, 0, 0}, x_pool, a0);
                    v_f8_st_tnsr((int5){ 256, dst_base + m, 0, 0, 0}, x_pool, a1);
                    v_f8_st_tnsr((int5){ 512, dst_base + m, 0, 0, 0}, x_pool, a2);
                    v_f8_st_tnsr((int5){ 768, dst_base + m, 0, 0, 0}, x_pool, a3);
                    v_f8_st_tnsr((int5){1024, dst_base + m, 0, 0, 0}, x_pool, a4);
                    v_f8_st_tnsr((int5){1280, dst_base + m, 0, 0, 0}, x_pool, a5);
                    v_f8_st_tnsr((int5){1536, dst_base + m, 0, 0, 0}, x_pool, a6);
                    v_f8_st_tnsr((int5){1792, dst_base + m, 0, 0, 0}, x_pool, a7);
                }
            }
        }
    }
}
