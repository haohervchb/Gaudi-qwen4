// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Dynamic Paged QSA Sparse-Prefill Union Gather v2 (`qwen4_qsa_pf_gather_paged_v2.o`)
//   (100% LUT-free, 0 VLM, small_vlm = 0, bit-exact parity vs build_qsapf_256k/qwen4_qsa_pf_gather_v2.o!).
//
// Translates each logical 4-token block `b = u_blk_ids[u]` via:
//   lp = b >> 6  (QSA_BLOCKS_PER_PAGE = 64; PAGE_SIZE = 256 tokens)
//   phys_page = page_table[lp, slot_id]  (cached across consecutive blocks in the same page!)
//   phys_b = (phys_page << 6) | (b & 63) -> gathers 4 contiguous tokens from k_cache/v_cache [1024, num_pages*64, 2].
// Preserves LOGICAL block ID `b` in out2 `s_blk_ids` and causal check `(b << 2) + j <= max_q_pos` so
// `qwen4_qsa_pf_fused_step_v2.o` runs 100% UNCHANGED!
//
// Tensors (13 <= 16 TPC limit, dim 0 fastest):
//   0  in0   k_cache       [1024, total_pool_blks, 2] BF16 (HBM; 4-tok reshaped view of [256, num_pages*256, 2])
//   1  in1   v_cache       [1024, total_pool_blks, 2] BF16 (HBM)
//   2  in2   u_blk_ids     [U_pad] I32                     (PCIe host or HBM; logical block IDs, -1 = padding)
//   3  in3   q_pos_in      [Rq] I32                        (PCIe host or HBM; packed: (q_orig << 20) | (qp & 0xFFFFF))
//   4  in4   q_blk_mask_in [64, Rq] U32                    (PCIe host or HBM)
//   5  in5   q_in          [256, 16, R_win] (q_mode==1) or [256, 8, R_tot, 2] (q_mode==2) BF16
//   6  in6   page_table    [1024, max_slots] I32           (dim0 = logical_page, dim1 = slot_id -> phys_page)
//   7  out0  s_k_gath      [1024, bpt, 2, n_tiles] BF16    (SRAM)
//   8  out1  s_v_gath      [1024, bpt, 2, n_tiles] BF16    (SRAM)
//   9  out2  s_blk_ids     [bpt, n_tiles] I32              (SRAM — logical block IDs; padding mapped to 0x1ffffff0)
//   10 out3  s_q_slice     [256, 8, Rq, 2] BF16            (SRAM — bit-exact BF16 copy)
//   11 out4  s_q_pos       [Rq] I32                        (SRAM — packed (q_orig << 20) | (qp & 0xFFFFF))
//   12 out5  s_q_blk_mask  [64, Rq] U32                    (SRAM)
//
// Scalar SRFs (6):
//   S0 int   Rq
//   S1 int   q_off         (window base query offset for grouped q_in; 0 when flat ptr patched to window start)
//   S2 int   cfg_word      (bits 0..7=q_mode [5=kv-only], bits 8..15=n_tiles_call, bits 16..19=tile_shift, bits 20..27=tile_offset)
//   S3 int   max_q_pos     (max valid logical query token pos; tokens > max_q_pos zeroed in s_k/s_v)
//   S4 float kl_scale      (unused in Rev-3: Q copied bit-exact BF16)
//   S5 int   slot_id       (active slot index in [0 .. max_slots - 1] for page_table lookup!)
//
// Grid: {1, n_tiles_call * bpt, 1, 1, 1} (24 TPCs).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    int Rq, int q_off, int cfg_word, int max_q_pos, float kl_scale, int slot_id)
{
    (void)kl_scale;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int u_lo = start[1];
    const int u_hi = end[1];
    if (u_lo >= u_hi) return;

    const bfloat128 z_bf = (bfloat128)0;
    const int q_mode     = cfg_word & 0xff;
    const int n_tiles    = (cfg_word >> 8) & 0xff;
    int tile_shift       = (cfg_word >> 16) & 0xf;
    if (tile_shift == 0) tile_shift = 6;
    const int tile_off   = (cfg_word >> 20) & 0xff;
    const int u_base     = tile_off << tile_shift;
    const int tile_blk_mask = (1 << tile_shift) - 1;
    const int u_pad      = n_tiles << tile_shift;

    // 1. Vectorized 64-int burst copy: logical u_blk_ids[u_base + u_rel] -> s_blk_ids (padding -> 0x1ffffff0)
    {
        const int n_v64 = u_pad >> 6;
        const int v_lo  = (u_lo * n_v64 + u_pad - 1) / u_pad;
        int v_hi        = (u_hi * n_v64 + u_pad - 1) / u_pad;
        if (v_hi > n_v64) v_hi = n_v64;
        const int64 sent_v = (int64)0x1ffffff0;
#pragma nounroll
        for (int v = v_lo; v < v_hi; ++v) {
            const int u0 = u_base + (v << 6);
            const int64 b64 = v_i32_ld_tnsr_b((int5){u0, 0, 0, 0, 0}, in2);
            const int64 cl  = v_i32_sel_less_i32_b(b64, 0, sent_v, b64);
            v_i32_st_tnsr((int5){u0 & tile_blk_mask, u0 >> tile_shift, 0, 0, 0}, out2, cl);
        }
    }

    // 2. Load-balanced per-query copy (mask + packed q_pos + bit-exact Q slice into SRAM)
    if (q_mode != 3 && q_mode != 5) {
        if (q_mode != 4) {
            const int n_qp64 = (Rq + 63) >> 6;
            const int p_lo = (u_lo * n_qp64 + u_pad - 1) / u_pad;
            int p_hi       = (u_hi * n_qp64 + u_pad - 1) / u_pad;
            if (p_hi > n_qp64) p_hi = n_qp64;
#pragma nounroll
            for (int p = p_lo; p < p_hi; ++p) {
                const int64 qp64 = v_i32_ld_tnsr_b((int5){p << 6, 0, 0, 0, 0}, in3);
                v_i32_st_tnsr((int5){p << 6, 0, 0, 0, 0}, out4, qp64);
            }
        }

        const int q_lo = (u_lo * Rq + u_pad - 1) / u_pad;
        int q_hi       = (u_hi * Rq + u_pad - 1) / u_pad;
        if (q_hi > Rq) q_hi = Rq;

#pragma nounroll
        for (int q = q_lo; q < q_hi; ++q) {
            const uint64 mv = v_u32_ld_tnsr_b((int5){0, q, 0, 0, 0}, in4);
            v_u32_st_tnsr((int5){0, q, 0, 0, 0}, out5, mv);

            if (q_mode == 1 || q_mode == 2) {
                const int packed = s_i32_ld_g((__global__ int*)gen_addr((int5){q, 0, 0, 0, 0}, in3));
                const int qr = q_off + (packed >> 20);
                if (q_mode == 1) {
                    int5 ci = {0, 0, qr, 0, 0};
                    int5 co = {0, 0, q,  0, 0};
#pragma nounroll
                    for (int h = 0; h < 8; ++h) {
                        ci[0] = 0;   ci[1] = h;     const bfloat128 q0l = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 128;                const bfloat128 q0h = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 0;   ci[1] = h + 8; const bfloat128 q1l = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 128;                const bfloat128 q1h = v_bf16_ld_tnsr_b(ci, in5);
                        co[0] = 0;   co[1] = h; co[3] = 0; v_bf16_st_tnsr(co, out3, q0l);
                        co[0] = 128;                       v_bf16_st_tnsr(co, out3, q0h);
                        co[0] = 0;              co[3] = 1; v_bf16_st_tnsr(co, out3, q1l);
                        co[0] = 128;                       v_bf16_st_tnsr(co, out3, q1h);
                    }
                } else {
                    int5 ci = {0, 0, qr, 0, 0};
                    int5 co = {0, 0, q,  0, 0};
#pragma nounroll
                    for (int h = 0; h < 8; ++h) {
                        ci[0] = 0;   ci[1] = h; ci[3] = 0; const bfloat128 q0l = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 128;                       const bfloat128 q0h = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 0;              ci[3] = 1; const bfloat128 q1l = v_bf16_ld_tnsr_b(ci, in5);
                        ci[0] = 128;                       const bfloat128 q1h = v_bf16_ld_tnsr_b(ci, in5);
                        co[0] = 0;   co[1] = h; co[3] = 0; v_bf16_st_tnsr(co, out3, q0l);
                        co[0] = 128;                       v_bf16_st_tnsr(co, out3, q0h);
                        co[0] = 0;              co[3] = 1; v_bf16_st_tnsr(co, out3, q1l);
                        co[0] = 128;                       v_bf16_st_tnsr(co, out3, q1h);
                    }
                }
            }
        }
    }

    // 3. Software-pipelined Paged 4-token-contiguous ([1024, total_pool_blks, 2]) KV gather!
    const int max_full_b = (max_q_pos - 3) >> 2;
    const int u_abs_lo = u_base + u_lo;
    const int u_abs_hi = u_base + u_hi;
    int cached_lp = -1, cached_pp = 0;
    int b = s_i32_ld_g((__global__ int*)gen_addr((int5){u_abs_lo, 0, 0, 0, 0}, in2));
#pragma nounroll
    for (int u = u_abs_lo; u < u_abs_hi; ++u) {
        const int tile   = u >> tile_shift;
        const int u_loc  = u & tile_blk_mask;
        const int b_next = (u + 1 < u_abs_hi)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){u + 1, 0, 0, 0, 0}, in2))
            : -1;

        if (b >= 0) {
            const int lp = b >> 6;
            if (lp != cached_lp) {
                cached_pp = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, slot_id, 0, 0, 0}, in6));
                cached_lp = lp;
            }
            const int phys_b = (cached_pp << 6) | (b & 63);

            if (b <= max_full_b) {
                int5 ci = {0, phys_b, 0, 0,    0};
                int5 co = {0, u_loc,  0, tile, 0};
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
                    ci[2] = kvg;
                    co[2] = kvg;
                    ci[0] = 0;   bfloat128 k0 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v0 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 128; bfloat128 k1 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v1 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 256; bfloat128 k2 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v2 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 384; bfloat128 k3 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v3 = v_bf16_ld_tnsr_b(ci, in1);

                    co[0] = 0;   v_bf16_st_tnsr(co, out0, k0); v_bf16_st_tnsr(co, out1, v0);
                    ci[0] = 512; k0 = v_bf16_ld_tnsr_b(ci, in0); v0 = v_bf16_ld_tnsr_b(ci, in1);
                    co[0] = 128; v_bf16_st_tnsr(co, out0, k1); v_bf16_st_tnsr(co, out1, v1);
                    ci[0] = 640; k1 = v_bf16_ld_tnsr_b(ci, in0); v1 = v_bf16_ld_tnsr_b(ci, in1);
                    co[0] = 256; v_bf16_st_tnsr(co, out0, k2); v_bf16_st_tnsr(co, out1, v2);
                    ci[0] = 768; k2 = v_bf16_ld_tnsr_b(ci, in0); v2 = v_bf16_ld_tnsr_b(ci, in1);
                    co[0] = 384; v_bf16_st_tnsr(co, out0, k3); v_bf16_st_tnsr(co, out1, v3);
                    ci[0] = 896; k3 = v_bf16_ld_tnsr_b(ci, in0); v3 = v_bf16_ld_tnsr_b(ci, in1);

                    co[0] = 512; v_bf16_st_tnsr(co, out0, k0); v_bf16_st_tnsr(co, out1, v0);
                    co[0] = 640; v_bf16_st_tnsr(co, out0, k1); v_bf16_st_tnsr(co, out1, v1);
                    co[0] = 768; v_bf16_st_tnsr(co, out0, k2); v_bf16_st_tnsr(co, out1, v2);
                    co[0] = 896; v_bf16_st_tnsr(co, out0, k3); v_bf16_st_tnsr(co, out1, v3);
                }
            } else {
                const int pos0 = b << 2; // logical pos for causal boundary!
                int5 ci = {0, phys_b, 0, 0,    0};
                int5 co = {0, u_loc,  0, tile, 0};
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
                    ci[2] = kvg;
                    co[2] = kvg;
#pragma nounroll
                    for (int j = 0; j < 4; ++j) {
                        const int off = j << 8;
                        if (pos0 + j <= max_q_pos) {
                            ci[0] = off;       const bfloat128 kl = v_bf16_ld_tnsr_b(ci, in0); const bfloat128 vl = v_bf16_ld_tnsr_b(ci, in1);
                            ci[0] = off + 128; const bfloat128 kh = v_bf16_ld_tnsr_b(ci, in0); const bfloat128 vh = v_bf16_ld_tnsr_b(ci, in1);
                            co[0] = off;       v_bf16_st_tnsr(co, out0, kl); v_bf16_st_tnsr(co, out1, vl);
                            co[0] = off + 128; v_bf16_st_tnsr(co, out0, kh); v_bf16_st_tnsr(co, out1, vh);
                        } else {
                            co[0] = off;       v_bf16_st_tnsr(co, out0, z_bf); v_bf16_st_tnsr(co, out1, z_bf);
                            co[0] = off + 128; v_bf16_st_tnsr(co, out0, z_bf); v_bf16_st_tnsr(co, out1, z_bf);
                        }
                    }
                }
            }
        } else {
            int5 co = {0, u_loc, 0, tile, 0};
#pragma nounroll
            for (int kvg = 0; kvg < 2; ++kvg) {
                co[2] = kvg;
#pragma nounroll
                for (int off = 0; off < 1024; off += 128) {
                    co[0] = off;
                    v_bf16_st_tnsr(co, out0, z_bf);
                    v_bf16_st_tnsr(co, out1, z_bf);
                }
            }
        }
        b = b_next;
    }
}
