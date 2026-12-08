// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Gaudi2 TPC-C Kernels: QSA Sparse Prefill 500K (up to 1M+ tokens, unbounded 16K+ clustering!)
//   - QSA5PF_OP == 0 (`qsa500k_pf_gather.o`):       Contiguous KV gather + SW_L0CS + 32-bit q_meta[Rq_pad, 2]
//   - QSA5PF_OP == 1 (`qsa500k_pf_gather_paged.o`): Dynamic Paged KV gather (`page_table[max_pages, max_slots]`)
//                                                   + 1-ahead pipelined page-table lookup + SW_L0CS!
//   - QSA5PF_OP == 2 (`qsa500k_pf_fused_step.o`):   Legacy 4-head BF16-score online softmax + PV accum + 2-head sigmoid epi
//   - QSA5PF_OP == 3 (`qsa500k_pf_step8_core.o`):   Wave 5 8-head-at-a-time (kvg-wide!) online softmax + PV accum
//                                                   (10 tensors, ZERO HBM/epi bloat, ZERO blk_base SRF patch -> <=15 KiB I$!)
//   - QSA5PF_OP == 4 (`qsa500k_pf_step8_epi.o`):    Wave 5 8-head-at-a-time PV accum + normalize + sigmoid gate + HBM store
//                                                   (7 tensors, ZERO softmax/LUT32 prologue -> <=8 KiB I$!)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef QSA5PF_OP
#define QSA5PF_OP 0
#endif

// =============================================================================
// OP 0 / OP 1: qsa500k_pf_gather / qsa500k_pf_gather_paged
//   Tensors (12 contiguous / 13 paged):
//     in0  k_cache       [1024, total_blks, 2] BF16 (HBM)
//     in1  v_cache       [1024, total_blks, 2] BF16 (HBM)
//     in2  u_blk_ids     [U_pad] I32                (PCIe or HBM; logical block IDs, -1 = padding)
//     in3  q_meta_in     [Rq_pad, 2] I32            (PCIe or HBM; y=0: 32-bit qp, y=1: 32-bit q_orig)
//     in4  q_blk_mask_in [64, Rq] U32               (PCIe or HBM)
//     in5  q_in          [256, 16, R_tot] (q_mode==1) or [256, 8, grouped_q_r, 2] (q_mode==2) BF16
//   [OP 1 only]:
//     in6  page_table    [max_pages, max_slots] I32 (HBM; dim0 = lp = b >> 6, dim1 = slot_id -> phys_page)
//     out0 s_k_gath      [1024, bpt, 2, n_tiles] BF16 (SRAM)
//     out1 s_v_gath      [1024, bpt, 2, n_tiles] BF16 (SRAM)
//     out2 s_blk_ids     [bpt, n_tiles] I32           (SRAM — logical block IDs; padding -> 0x3ffffff0)
//     out3 s_q_slice     [256, 8, Rq, 2] BF16         (SRAM — bit-exact BF16 copy)
//     out4 s_q_meta      [Rq_pad, 2] I32              (SRAM — y=0: qp, y=1: q_orig)
//     out5 s_q_blk_mask  [64, Rq] U32                 (SRAM)
//   SRFs (5 contiguous / 6 paged):
//     S0 int   Rq
//     S1 int   q_off       (window base query offset for grouped q_in; 0 when flat ptr patched)
//     S2 int   cfg_word    (bits 0..7=q_mode [5=kv-only], 8..15=n_tiles, 16..19=tile_shift, 20..27=tile_off)
//     S3 int   max_q_pos   (max valid logical query token pos; tokens > max_q_pos zeroed in s_k/s_v)
//     S4 int   blk_base    (stored to out4[0,4] when out4 dim1>=5 -> ZERO blk_base SRF patch in step8_core!)
//   [OP 1 only]:
//     S5 int   slot_id     (active slot index in [0 .. max_slots - 1])
// =============================================================================
#if (QSA5PF_OP == 0 || QSA5PF_OP == 1)

#if (QSA5PF_OP == 1)
void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    int Rq, int q_off, int cfg_word, int max_q_pos, int blk_base_in, int slot_id)
#else
void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    int Rq, int q_off, int cfg_word, int max_q_pos, int blk_base_in)
#endif
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int u_lo = start[1];
    const int u_hi = end[1];
    if (u_lo >= u_hi) return;
    cache_invalidate(SW_D);

    const int q_mode        = cfg_word & 0xff;
    const int n_tiles       = (cfg_word >> 8) & 0xff;
    int tile_shift          = (cfg_word >> 16) & 0xf;
    if (tile_shift == 0) tile_shift = 6;
    const int tile_off      = (cfg_word >> 20) & 0xff;
    const int u_base        = tile_off << tile_shift;
    const int tile_blk_mask = (1 << tile_shift) - 1;
    const int u_pad         = n_tiles << tile_shift;

    // Store relative blk_base once from TPC 0 into s_q_meta[0, 4] so step8_core needs ZERO SRF patches!
    if (u_lo == 0 && q_mode != 5 && get_dim_size(out4, 1) >= 5) {
        v_i32_st_tnsr_partial((int5){0, 4, 0, 0, 0}, out4, (int64)blk_base_in, 0, 0);
    }

    // 1. Vectorized 64-int burst copy: logical u_blk_ids[u_base + u_rel] -> s_blk_ids (padding -> 0x3ffffff0)
    {
        const int n_v64 = u_pad >> 6;
        const int v_lo  = (u_lo * n_v64 + u_pad - 1) / u_pad;
        int v_hi        = (u_hi * n_v64 + u_pad - 1) / u_pad;
        if (v_hi > n_v64) v_hi = n_v64;
        const int64 sent_v = (int64)0x3ffffff0;
#pragma nounroll
        for (int v = v_lo; v < v_hi; ++v) {
            const int u0    = u_base + (v << 6);
            const int64 b64 = v_i32_ld_tnsr_b((int5){u0, 0, 0, 0, 0}, in2, SW_L0CS);
            const int64 cl  = v_i32_sel_less_i32_b(b64, 0, sent_v, b64);
            v_i32_st_tnsr((int5){u0 & tile_blk_mask, u0 >> tile_shift, 0, 0, 0}, out2, cl);
        }
    }

    // 2. Load-balanced per-query copy (mask + 32-bit q_pos & q_orig + bit-exact Q slice into SRAM)
    if (q_mode != 3 && q_mode != 5) {
        if (q_mode != 4) {
            const int n_qp64 = (Rq + 63) >> 6;
            const int p_lo = (u_lo * n_qp64 + u_pad - 1) / u_pad;
            int p_hi       = (u_hi * n_qp64 + u_pad - 1) / u_pad;
            if (p_hi > n_qp64) p_hi = n_qp64;
#pragma nounroll
            for (int p = p_lo; p < p_hi; ++p) {
                const int64 qp64 = v_i32_ld_tnsr_b((int5){p << 6, 0, 0, 0, 0}, in3, SW_L0CS);
                const int64 qo64 = v_i32_ld_tnsr_b((int5){p << 6, 1, 0, 0, 0}, in3, SW_L0CS);
                v_i32_st_tnsr((int5){p << 6, 0, 0, 0, 0}, out4, qp64);
                v_i32_st_tnsr((int5){p << 6, 1, 0, 0, 0}, out4, qo64);
            }
        }

        const int q_lo = (u_lo * Rq + u_pad - 1) / u_pad;
        int q_hi       = (u_hi * Rq + u_pad - 1) / u_pad;
        if (q_hi > Rq) q_hi = Rq;

        // 2b. 2-Query Pipelined Mask Copy + 64-bit Non-Zero Mask-Word Bitmap
        {
            const uint64 raw_lid = read_lane_id_4b_b();
            const uint64 bit32   = (uint64)1u << (raw_lid & 31u);
            const uint64 l8      = raw_lid & 7u;
            const uint64 c4_u    = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u    = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u    = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 sh4   = *((const uchar256*)&c4_u);
            const uchar256 sh2   = *((const uchar256*)&c2_u);
            const uchar256 sh1   = *((const uchar256*)&c1_u);

            int q = q_lo;
#pragma nounroll
            for (; q + 1 < q_hi; q += 2) {
                const uint64 mv0 = v_u32_ld_tnsr_b((int5){0, q,     0, 0, 0}, in4, SW_L0CS);
                const uint64 mv1 = v_u32_ld_tnsr_b((int5){0, q + 1, 0, 0, 0}, in4, SW_L0CS);
                v_u32_st_tnsr((int5){0, q,     0, 0, 0}, out5, mv0);
                v_u32_st_tnsr((int5){0, q + 1, 0, 0, 0}, out5, mv1);

                uint64 nb0 = v_u32_sel_neq_u32_b(mv0, (uint64)0u, bit32, (uint64)0u);
                uint64 nb1 = v_u32_sel_neq_u32_b(mv1, (uint64)0u, bit32, (uint64)0u);
                nb0 |= v_u32_mov_dual_group_all_b(nb0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
                nb1 |= v_u32_mov_dual_group_all_b(nb1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
                nb0 |= v_u32_mov_group_b(nb0, DM_ALL_MASK, DM_SWAP_GRP, 0);
                nb1 |= v_u32_mov_group_b(nb1, DM_ALL_MASK, DM_SWAP_GRP, 0);
                nb0 |= v_u32_shuffle_b(nb0, sh4, 0, 0);
                nb1 |= v_u32_shuffle_b(nb1, sh4, 0, 0);
                nb0 |= v_u32_shuffle_b(nb0, sh2, 0, 0);
                nb1 |= v_u32_shuffle_b(nb1, sh2, 0, 0);
                nb0 |= v_u32_shuffle_b(nb0, sh1, 0, 0);
                nb1 |= v_u32_shuffle_b(nb1, sh1, 0, 0);
                const uint64 nh0 = v_u32_mov_dual_group_all_b(nb0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                const uint64 nh1 = v_u32_mov_dual_group_all_b(nb1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                v_u32_st_tnsr_partial((int5){q,     2, 0, 0, 0}, out4, nb0, 0, 0);
                v_u32_st_tnsr_partial((int5){q,     3, 0, 0, 0}, out4, nh0, 0, 0);
                v_u32_st_tnsr_partial((int5){q + 1, 2, 0, 0, 0}, out4, nb1, 0, 0);
                v_u32_st_tnsr_partial((int5){q + 1, 3, 0, 0, 0}, out4, nh1, 0, 0);
            }
            if (q < q_hi) {
                const uint64 mv = v_u32_ld_tnsr_b((int5){0, q, 0, 0, 0}, in4, SW_L0CS);
                v_u32_st_tnsr((int5){0, q, 0, 0, 0}, out5, mv);
                uint64 nz_b = v_u32_sel_neq_u32_b(mv, (uint64)0u, bit32, (uint64)0u);
                nz_b |= v_u32_mov_dual_group_all_b(nz_b, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
                nz_b |= v_u32_mov_group_b(nz_b, DM_ALL_MASK, DM_SWAP_GRP, 0);
                nz_b |= v_u32_shuffle_b(nz_b, sh4, 0, 0);
                nz_b |= v_u32_shuffle_b(nz_b, sh2, 0, 0);
                nz_b |= v_u32_shuffle_b(nz_b, sh1, 0, 0);
                const uint64 nz_hi = v_u32_mov_dual_group_all_b(nz_b, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
                v_u32_st_tnsr_partial((int5){q, 2, 0, 0, 0}, out4, nz_b,  0, 0);
                v_u32_st_tnsr_partial((int5){q, 3, 0, 0, 0}, out4, nz_hi, 0, 0);
            }
        }

        // 2c. Wave 5 Continuous 32-in-Flight (16+16 Double-Buffered) HBM Q Copy!
        //     Eliminates 8 serial HBM RTTs per query (+1.34 us -> ~0.20 us @ Q64!)
        if (q_mode == 1 || q_mode == 2) {
            const int kvg1_dh = (q_mode == 1) ? 8 : 0;
            const int kvg1_d3 = (q_mode == 1) ? 0 : 1;
            int q_dst[32];
            int q_src[32];
#pragma nounroll
            for (int qs = q_lo; qs < q_hi; qs += 32) {
                int qe = qs + 32;
                if (qe > q_hi) qe = q_hi;
                int n_vq = 0;
#pragma nounroll
                for (int q = qs; q < qe; ++q) {
                    const int qo = s_i32_ld_g((__global__ int*)gen_addr((int5){q, 1, 0, 0, 0}, in3));
                    if (qo >= 0) {
                        q_dst[n_vq] = q;
                        q_src[n_vq] = q_off + qo;
                        ++n_vq;
                    }
                }
                if (n_vq == 0) continue;

                int5 ci = {0, 0, q_src[0], 0, 0};
                int5 co = {0, 0, q_dst[0], 0, 0};
                // Prologue: 32 HBM loads (all 16 heads of query 0 = 8 KiB) in flight simultaneously!
                ci[1] = 0;           ci[3] = 0;       ci[0] = 0; bfloat128 a0  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a1  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 0 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 a2  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a3  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 1;           ci[3] = 0;       ci[0] = 0; bfloat128 a4  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a5  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 1 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 a6  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a7  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 2;           ci[3] = 0;       ci[0] = 0; bfloat128 a8  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a9  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 2 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 a10 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a11 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 3;           ci[3] = 0;       ci[0] = 0; bfloat128 a12 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a13 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 3 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 a14 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 a15 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);

                ci[1] = 4;           ci[3] = 0;       ci[0] = 0; bfloat128 b0  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b1  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 4 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 b2  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b3  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 5;           ci[3] = 0;       ci[0] = 0; bfloat128 b4  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b5  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 5 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 b6  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b7  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 6;           ci[3] = 0;       ci[0] = 0; bfloat128 b8  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b9  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 6 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 b10 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b11 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 7;           ci[3] = 0;       ci[0] = 0; bfloat128 b12 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b13 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                ci[1] = 7 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; bfloat128 b14 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; bfloat128 b15 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);

#pragma nounroll
                for (int m = 1; m < n_vq; ++m) {
                    ci[2] = q_src[m];
                    co[2] = q_dst[m - 1];
                    // Store A (prev h=0..3) interleaved with Load A (cur h=0..3) while B stays in flight!
                    co[1] = 0; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a0);  co[0] = 128; v_bf16_st_tnsr(co, out3, a1);
                    ci[1] = 0; ci[3] = 0; ci[0] = 0; a0  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a1  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 0; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a2);  co[0] = 128; v_bf16_st_tnsr(co, out3, a3);
                    ci[1] = 0 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; a2  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a3  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 1; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a4);  co[0] = 128; v_bf16_st_tnsr(co, out3, a5);
                    ci[1] = 1; ci[3] = 0; ci[0] = 0; a4  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a5  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 1; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a6);  co[0] = 128; v_bf16_st_tnsr(co, out3, a7);
                    ci[1] = 1 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; a6  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a7  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 2; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a8);  co[0] = 128; v_bf16_st_tnsr(co, out3, a9);
                    ci[1] = 2; ci[3] = 0; ci[0] = 0; a8  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a9  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 2; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a10); co[0] = 128; v_bf16_st_tnsr(co, out3, a11);
                    ci[1] = 2 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; a10 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a11 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 3; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a12); co[0] = 128; v_bf16_st_tnsr(co, out3, a13);
                    ci[1] = 3; ci[3] = 0; ci[0] = 0; a12 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a13 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 3; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a14); co[0] = 128; v_bf16_st_tnsr(co, out3, a15);
                    ci[1] = 3 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; a14 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; a15 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);

                    // Store B (prev h=4..7) interleaved with Load B (cur h=4..7) while A stays in flight!
                    co[1] = 4; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b0);  co[0] = 128; v_bf16_st_tnsr(co, out3, b1);
                    ci[1] = 4; ci[3] = 0; ci[0] = 0; b0  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b1  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 4; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b2);  co[0] = 128; v_bf16_st_tnsr(co, out3, b3);
                    ci[1] = 4 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; b2  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b3  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 5; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b4);  co[0] = 128; v_bf16_st_tnsr(co, out3, b5);
                    ci[1] = 5; ci[3] = 0; ci[0] = 0; b4  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b5  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 5; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b6);  co[0] = 128; v_bf16_st_tnsr(co, out3, b7);
                    ci[1] = 5 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; b6  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b7  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 6; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b8);  co[0] = 128; v_bf16_st_tnsr(co, out3, b9);
                    ci[1] = 6; ci[3] = 0; ci[0] = 0; b8  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b9  = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 6; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b10); co[0] = 128; v_bf16_st_tnsr(co, out3, b11);
                    ci[1] = 6 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; b10 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b11 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 7; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b12); co[0] = 128; v_bf16_st_tnsr(co, out3, b13);
                    ci[1] = 7; ci[3] = 0; ci[0] = 0; b12 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b13 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                    co[1] = 7; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b14); co[0] = 128; v_bf16_st_tnsr(co, out3, b15);
                    ci[1] = 7 + kvg1_dh; ci[3] = kvg1_d3; ci[0] = 0; b14 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS); ci[0] = 128; b15 = v_bf16_ld_tnsr_b(ci, in5, SW_L0CS);
                }

                // Epilogue: store last query's A & B!
                co[2] = q_dst[n_vq - 1];
                co[1] = 0; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a0);  co[0] = 128; v_bf16_st_tnsr(co, out3, a1);
                co[1] = 0; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a2);  co[0] = 128; v_bf16_st_tnsr(co, out3, a3);
                co[1] = 1; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a4);  co[0] = 128; v_bf16_st_tnsr(co, out3, a5);
                co[1] = 1; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a6);  co[0] = 128; v_bf16_st_tnsr(co, out3, a7);
                co[1] = 2; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a8);  co[0] = 128; v_bf16_st_tnsr(co, out3, a9);
                co[1] = 2; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a10); co[0] = 128; v_bf16_st_tnsr(co, out3, a11);
                co[1] = 3; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, a12); co[0] = 128; v_bf16_st_tnsr(co, out3, a13);
                co[1] = 3; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, a14); co[0] = 128; v_bf16_st_tnsr(co, out3, a15);
                co[1] = 4; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b0);  co[0] = 128; v_bf16_st_tnsr(co, out3, b1);
                co[1] = 4; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b2);  co[0] = 128; v_bf16_st_tnsr(co, out3, b3);
                co[1] = 5; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b4);  co[0] = 128; v_bf16_st_tnsr(co, out3, b5);
                co[1] = 5; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b6);  co[0] = 128; v_bf16_st_tnsr(co, out3, b7);
                co[1] = 6; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b8);  co[0] = 128; v_bf16_st_tnsr(co, out3, b9);
                co[1] = 6; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b10); co[0] = 128; v_bf16_st_tnsr(co, out3, b11);
                co[1] = 7; co[3] = 0; co[0] = 0; v_bf16_st_tnsr(co, out3, b12); co[0] = 128; v_bf16_st_tnsr(co, out3, b13);
                co[1] = 7; co[3] = 1; co[0] = 0; v_bf16_st_tnsr(co, out3, b14); co[0] = 128; v_bf16_st_tnsr(co, out3, b15);
            }
        }
    }

    // 3. Wave 5 Pre-Resolved SLM + Continuous 32-in-Flight (16+16 Double-Buffered, ZERO-Branch) HBM KV Gather!
    //    Keeps 8 KiB/TPC (192 KiB chip-wide) continuously in flight across kvg=0/1 & block k->k+1 -> 1.5-1.9 TB/s!
    const int max_full_b = (max_q_pos - 3) >> 2;
    const int u_abs_lo   = u_base + u_lo;
    const int u_abs_hi   = u_base + u_hi;

    int fast_phys[96];
    int fast_u[96];
    int slow_b[96];
    int slow_phys[96];
    int slow_u[96];
#if (QSA5PF_OP == 1)
    int cached_lp = -1;
    int cached_pp = 0;
#endif

#pragma nounroll
    for (int us = u_abs_lo; us < u_abs_hi; us += 96) {
        int ue = us + 96;
        if (ue > u_abs_hi) ue = u_abs_hi;
        int nf = 0;
        int ns = 0;

        // 3a. Pre-resolve logical -> physical block IDs into SLM (ZERO ld_g / branches inside KV hot loop!)
        int u = us;
#pragma nounroll
        for (; u + 3 < ue; u += 4) {
            const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){u + 0, 0, 0, 0, 0}, in2));
            const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){u + 1, 0, 0, 0, 0}, in2));
            const int b2 = s_i32_ld_g((__global__ int*)gen_addr((int5){u + 2, 0, 0, 0, 0}, in2));
            const int b3 = s_i32_ld_g((__global__ int*)gen_addr((int5){u + 3, 0, 0, 0, 0}, in2));
            const int bs[4] = {b0, b1, b2, b3};
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                const int bj = bs[j];
                const int uj = u + j;
                if (bj >= 0) {
#if (QSA5PF_OP == 1)
                    const int lp = bj >> 6;
                    if (lp != cached_lp) {
                        cached_pp = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, slot_id, 0, 0, 0}, in6));
                        cached_lp = lp;
                    }
                    const int pb = (cached_pp << 6) | (bj & 63);
#else
                    const int pb = bj;
#endif
                    if (bj <= max_full_b) {
                        fast_phys[nf] = pb;
                        fast_u[nf]    = uj;
                        ++nf;
                    } else {
                        slow_b[ns]    = bj;
                        slow_phys[ns] = pb;
                        slow_u[ns]    = uj;
                        ++ns;
                    }
                } else {
                    slow_b[ns]    = -1;
                    slow_phys[ns] = -1;
                    slow_u[ns]    = uj;
                    ++ns;
                }
            }
        }
#pragma nounroll
        for (; u < ue; ++u) {
            const int bj = s_i32_ld_g((__global__ int*)gen_addr((int5){u, 0, 0, 0, 0}, in2));
            if (bj >= 0) {
#if (QSA5PF_OP == 1)
                const int lp = bj >> 6;
                if (lp != cached_lp) {
                    cached_pp = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, slot_id, 0, 0, 0}, in6));
                    cached_lp = lp;
                }
                const int pb = (cached_pp << 6) | (bj & 63);
#else
                const int pb = bj;
#endif
                if (bj <= max_full_b) {
                    fast_phys[nf] = pb;
                    fast_u[nf]    = u;
                    ++nf;
                } else {
                    slow_b[ns]    = bj;
                    slow_phys[ns] = pb;
                    slow_u[ns]    = u;
                    ++ns;
                }
            } else {
                slow_b[ns]    = -1;
                slow_phys[ns] = -1;
                slow_u[ns]    = u;
                ++ns;
            }
        }

        // 3b. ZERO-Branch 32-in-Flight (16+16 Double-Buffered) Full-Block HBM->SRAM KV Stream!
        if (nf > 0) {
            int5 ci = {0, fast_phys[0], 0, 0, 0};
            // Prologue: fill A (k=0, kvg=0) + B (k=0, kvg=1) -> 32 HBM loads (8 KiB) immediately in flight!
            ci[0] = 0;   bfloat128 ak0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av0 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 128; bfloat128 ak1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av1 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 256; bfloat128 ak2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av2 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 384; bfloat128 ak3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av3 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 512; bfloat128 ak4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av4 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 640; bfloat128 ak5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av5 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 768; bfloat128 ak6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av6 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 896; bfloat128 ak7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 av7 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);

            ci[2] = 1;
            ci[0] = 0;   bfloat128 bk0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv0 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 128; bfloat128 bk1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv1 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 256; bfloat128 bk2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv2 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 384; bfloat128 bk3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv3 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 512; bfloat128 bk4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv4 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 640; bfloat128 bk5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv5 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 768; bfloat128 bk6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv6 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
            ci[0] = 896; bfloat128 bk7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bfloat128 bv7 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);

            int pu = fast_u[0];
#pragma nounroll
            for (int k = 1; k < nf; ++k) {
                int5 co = {0, pu & tile_blk_mask, 0, pu >> tile_shift, 0};
                ci[1] = fast_phys[k];
                ci[2] = 0;
                // Store prev kvg=0 interleaved with Load cur kvg=0 while B (prev kvg=1) stays in flight!
                co[0] = 0;   v_bf16_st_tnsr(co, out0, ak0); v_bf16_st_tnsr(co, out1, av0);
                ci[0] = 0;   ak0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av0 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 128; v_bf16_st_tnsr(co, out0, ak1); v_bf16_st_tnsr(co, out1, av1);
                ci[0] = 128; ak1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av1 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 256; v_bf16_st_tnsr(co, out0, ak2); v_bf16_st_tnsr(co, out1, av2);
                ci[0] = 256; ak2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av2 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 384; v_bf16_st_tnsr(co, out0, ak3); v_bf16_st_tnsr(co, out1, av3);
                ci[0] = 384; ak3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av3 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 512; v_bf16_st_tnsr(co, out0, ak4); v_bf16_st_tnsr(co, out1, av4);
                ci[0] = 512; ak4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av4 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 640; v_bf16_st_tnsr(co, out0, ak5); v_bf16_st_tnsr(co, out1, av5);
                ci[0] = 640; ak5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av5 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 768; v_bf16_st_tnsr(co, out0, ak6); v_bf16_st_tnsr(co, out1, av6);
                ci[0] = 768; ak6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av6 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 896; v_bf16_st_tnsr(co, out0, ak7); v_bf16_st_tnsr(co, out1, av7);
                ci[0] = 896; ak7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); av7 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);

                co[2] = 1;
                ci[2] = 1;
                // Store prev kvg=1 interleaved with Load cur kvg=1 while A (cur kvg=0) stays in flight!
                co[0] = 0;   v_bf16_st_tnsr(co, out0, bk0); v_bf16_st_tnsr(co, out1, bv0);
                ci[0] = 0;   bk0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv0 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 128; v_bf16_st_tnsr(co, out0, bk1); v_bf16_st_tnsr(co, out1, bv1);
                ci[0] = 128; bk1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv1 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 256; v_bf16_st_tnsr(co, out0, bk2); v_bf16_st_tnsr(co, out1, bv2);
                ci[0] = 256; bk2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv2 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 384; v_bf16_st_tnsr(co, out0, bk3); v_bf16_st_tnsr(co, out1, bv3);
                ci[0] = 384; bk3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv3 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 512; v_bf16_st_tnsr(co, out0, bk4); v_bf16_st_tnsr(co, out1, bv4);
                ci[0] = 512; bk4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv4 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 640; v_bf16_st_tnsr(co, out0, bk5); v_bf16_st_tnsr(co, out1, bv5);
                ci[0] = 640; bk5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv5 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 768; v_bf16_st_tnsr(co, out0, bk6); v_bf16_st_tnsr(co, out1, bv6);
                ci[0] = 768; bk6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv6 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                co[0] = 896; v_bf16_st_tnsr(co, out0, bk7); v_bf16_st_tnsr(co, out1, bv7);
                ci[0] = 896; bk7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); bv7 = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);

                pu = fast_u[k];
            }

            // Epilogue: store final block A (kvg=0) + B (kvg=1)
            int5 co = {0, pu & tile_blk_mask, 0, pu >> tile_shift, 0};
            co[0] = 0;   v_bf16_st_tnsr(co, out0, ak0); v_bf16_st_tnsr(co, out1, av0);
            co[0] = 128; v_bf16_st_tnsr(co, out0, ak1); v_bf16_st_tnsr(co, out1, av1);
            co[0] = 256; v_bf16_st_tnsr(co, out0, ak2); v_bf16_st_tnsr(co, out1, av2);
            co[0] = 384; v_bf16_st_tnsr(co, out0, ak3); v_bf16_st_tnsr(co, out1, av3);
            co[0] = 512; v_bf16_st_tnsr(co, out0, ak4); v_bf16_st_tnsr(co, out1, av4);
            co[0] = 640; v_bf16_st_tnsr(co, out0, ak5); v_bf16_st_tnsr(co, out1, av5);
            co[0] = 768; v_bf16_st_tnsr(co, out0, ak6); v_bf16_st_tnsr(co, out1, av6);
            co[0] = 896; v_bf16_st_tnsr(co, out0, ak7); v_bf16_st_tnsr(co, out1, av7);
            co[2] = 1;
            co[0] = 0;   v_bf16_st_tnsr(co, out0, bk0); v_bf16_st_tnsr(co, out1, bv0);
            co[0] = 128; v_bf16_st_tnsr(co, out0, bk1); v_bf16_st_tnsr(co, out1, bv1);
            co[0] = 256; v_bf16_st_tnsr(co, out0, bk2); v_bf16_st_tnsr(co, out1, bv2);
            co[0] = 384; v_bf16_st_tnsr(co, out0, bk3); v_bf16_st_tnsr(co, out1, bv3);
            co[0] = 512; v_bf16_st_tnsr(co, out0, bk4); v_bf16_st_tnsr(co, out1, bv4);
            co[0] = 640; v_bf16_st_tnsr(co, out0, bk5); v_bf16_st_tnsr(co, out1, bv5);
            co[0] = 768; v_bf16_st_tnsr(co, out0, bk6); v_bf16_st_tnsr(co, out1, bv6);
            co[0] = 896; v_bf16_st_tnsr(co, out0, bk7); v_bf16_st_tnsr(co, out1, bv7);
        }

        // 3c. Boundary Partial / Padding Blocks (cold path, zero VRF impact on 3b!)
        if (ns > 0) {
            const bfloat128 z_bf_s = (bfloat128)0;
#pragma nounroll
            for (int k = 0; k < ns; ++k) {
                const int b0     = slow_b[k];
                const int phys_b = slow_phys[k];
                const int uk     = slow_u[k];
                const int tile   = uk >> tile_shift;
                const int u_loc  = uk & tile_blk_mask;
                if (b0 >= 0) {
                    const int pos0 = b0 << 2;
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
                                ci[0] = off;       const bfloat128 kl = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); const bfloat128 vl = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                                ci[0] = off + 128; const bfloat128 kh = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS); const bfloat128 vh = v_bf16_ld_tnsr_b(ci, in1, SW_L0CS);
                                co[0] = off;       v_bf16_st_tnsr(co, out0, kl); v_bf16_st_tnsr(co, out1, vl);
                                co[0] = off + 128; v_bf16_st_tnsr(co, out0, kh); v_bf16_st_tnsr(co, out1, vh);
                            } else {
                                co[0] = off;       v_bf16_st_tnsr(co, out0, z_bf_s); v_bf16_st_tnsr(co, out1, z_bf_s);
                                co[0] = off + 128; v_bf16_st_tnsr(co, out0, z_bf_s); v_bf16_st_tnsr(co, out1, z_bf_s);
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
                            v_bf16_st_tnsr(co, out0, z_bf_s);
                            v_bf16_st_tnsr(co, out1, z_bf_s);
                        }
                    }
                }
            }
        }
    }
}

// =============================================================================
// OP 2: qsa500k_pf_fused_step
//   Tensors (12):
//     in0  s_s           [Ck, rows, 2] BF16    (SRAM)
//     in1  s_q_meta      [Rq_pad, 2] I32       (SRAM; y=0: 32-bit qp, y=1: 32-bit q_orig)
//     in2  s_blk_ids     [bpt, n_tiles] I32    (SRAM)
//     in3  s_q_blk_mask  [64, Rq] U32          (SRAM)
//     in4  s_pv          [256, rows, 2] F32    (SRAM)
//     in5  s_alpha_pv    [64, 4*Rq] F32        (SRAM)
//     in6  d_gate        [4096, R_tot] BF16    (HBM)
//     out0 s_p           [Ck, rows, 2] BF16    (SRAM — aliases s_s!)
//     out1 s_ml          [64, 4*Rq] F32        (SRAM)
//     out2 s_alpha_sm    [64, 4*Rq] F32        (SRAM)
//     out3 s_oacc        [256, rows, 2] F32    (SRAM — or s_pv[0] for zero-oacc 2-tile epi!)
//     out4 d_out         [4096, R_tot] BF16    (HBM)
//   SRFs (4):
//     S0 float kl_scale
//     S1 int   tile_idx
//     S2 int   flags
//     S3 int   blk_base  (max(0, min_q_blk - 1): relative uint16 block-ID shift -> exact to 2^31 tokens!)
// =============================================================================
#elif (QSA5PF_OP == 2)

__local__ bfloat128 vlm_bf[4][16];    // 16 KiB
__local__ uint64    vlm_blk_u32[16];  //  4 KiB
__local__ ushort128 vlm_ok_u16[16];   //  4 KiB (cached ok_m & ok_c across all 4 head-groups of q_idx!)
__local__ float64   vlm_lp[4];        //  1 KiB
__local__ float64   vlm_al[4];        //  1 KiB (total VLM = 26 KiB <= 80 KiB!)

// Ultra-fast 128-lane BF16 LUT32 exp2 for 4 heads simultaneously (cos >= 0.99994, 100% bit-exact!):
//   lut32_v stores (0x80 - lut32[j]); predicated shuffle.u8 with income=0x3f on odd bytes produces the exact
//   16-bit (0x3f80 - lut32[j]) in ONE op, eliminating 4 add.i16 + 4 mov.i8 per active word!
#define Q5P_EXP2_BF16_4(X0, X1, X2, X3, M0, M1, M2, M3, P0, P1, P2, P3) do {                              \
    const bfloat128 c0_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X0), (M0)), kl128_bf), min_u_bf);        \
    const bfloat128 c1_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X1), (M1)), kl128_bf), min_u_bf);        \
    const bfloat128 c2_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X2), (M2)), kl128_bf), min_u_bf);        \
    const bfloat128 c3_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X3), (M3)), kl128_bf), min_u_bf);        \
    const short128 k0_  = v_convert_bf16_to_i16_b(c0_, SW_RD);                                             \
    const short128 k1_  = v_convert_bf16_to_i16_b(c1_, SW_RD);                                             \
    const short128 k2_  = v_convert_bf16_to_i16_b(c2_, SW_RD);                                             \
    const short128 k3_  = v_convert_bf16_to_i16_b(c3_, SW_RD);                                             \
    const ushort128 u0_ = *((const ushort128*)&k0_);                                                       \
    const ushort128 u1_ = *((const ushort128*)&k1_);                                                       \
    const ushort128 u2_ = *((const ushort128*)&k2_);                                                       \
    const ushort128 u3_ = *((const ushort128*)&k3_);                                                       \
    const ushort128 i0_ = ((u0_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                    \
    const ushort128 i1_ = ((u1_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                    \
    const ushort128 i2_ = ((u2_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                    \
    const ushort128 i3_ = ((u3_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                    \
    const uchar256 e0_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i0_), 0, inc_3f, is_even_b, 0);     \
    const uchar256 e1_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i1_), 0, inc_3f, is_even_b, 0);     \
    const uchar256 e2_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i2_), 0, inc_3f, is_even_b, 0);     \
    const uchar256 e3_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i3_), 0, inc_3f, is_even_b, 0);     \
    const ushort128 b0_ = u0_ + (*((const ushort128*)&e0_));                                               \
    const ushort128 b1_ = u1_ + (*((const ushort128*)&e1_));                                               \
    const ushort128 b2_ = u2_ + (*((const ushort128*)&e2_));                                               \
    const ushort128 b3_ = u3_ + (*((const ushort128*)&e3_));                                               \
    (P0) = *((const bfloat128*)&b0_);                                                                      \
    (P1) = *((const bfloat128*)&b1_);                                                                      \
    (P2) = *((const bfloat128*)&b2_);                                                                      \
    (P3) = *((const bfloat128*)&b3_);                                                                      \
} while (0)

// Single-vector packed F32 degree-4 exp2(X) for 4 heads in lanes 0..3 (4x fewer ops & 0 NOPs vs EXP2_DEG4_4!)
#define Q5P_EXP2_DEG4_1(X, O) do {                                                                      \
    const float64 t_ = v_f32_max_b((X) + 127.0f, 0.0f);                                                 \
    const float64 r_ = t_ + magic_v;                                                                    \
    const float64 f_ = t_ - (r_ - magic_v);                                                             \
    float64 p_ = v_f32_mac_b(f_, (float64)0.0096181291f, (float64)0.0555041087f);                       \
    p_ = v_f32_mac_b(p_, f_, (float64)0.2402265070f);                                                   \
    p_ = v_f32_mac_b(p_, f_, (float64)0.6931471806f);                                                   \
    p_ = v_f32_mac_b(p_, f_, (float64)1.0f);                                                            \
    (O) = p_ * as_float64(as_int64(r_) << 23);                                                          \
} while (0)

#define Q5P_SIGMOID_X2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                           \
    const float64 knle_ = (float64)(-1.4426950408889634f);                                              \
    const float128 c0_  = {v_f32_min_b(v_f32_max_b((X0).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X0).v2, -87.0f), 87.0f)};                           \
    const float128 c1_  = {v_f32_min_b(v_f32_max_b((X1).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X1).v2, -87.0f), 87.0f)};                           \
    const float128 c2_  = {v_f32_min_b(v_f32_max_b((X2).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X2).v2, -87.0f), 87.0f)};                           \
    const float128 c3_  = {v_f32_min_b(v_f32_max_b((X3).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X3).v2, -87.0f), 87.0f)};                           \
    const float128 t0_  = v_f32_madd_x2_vvsv_b(c0_, knle_, 127.0f, knle_, 0);                           \
    const float128 t1_  = v_f32_madd_x2_vvsv_b(c1_, knle_, 127.0f, knle_, 0);                           \
    const float128 t2_  = v_f32_madd_x2_vvsv_b(c2_, knle_, 127.0f, knle_, 0);                           \
    const float128 t3_  = v_f32_madd_x2_vvsv_b(c3_, knle_, 127.0f, knle_, 0);                           \
    const float128 r0_  = v_f32_add_x2_b(t0_, magic_v, magic_v);                                        \
    const float128 r1_  = v_f32_add_x2_b(t1_, magic_v, magic_v);                                        \
    const float128 r2_  = v_f32_add_x2_b(t2_, magic_v, magic_v);                                        \
    const float128 r3_  = v_f32_add_x2_b(t3_, magic_v, magic_v);                                        \
    const float128 nf0_ = v_f32_sub_x2_b(r0_, magic_v, magic_v);                                        \
    const float128 nf1_ = v_f32_sub_x2_b(r1_, magic_v, magic_v);                                        \
    const float128 nf2_ = v_f32_sub_x2_b(r2_, magic_v, magic_v);                                        \
    const float128 nf3_ = v_f32_sub_x2_b(r3_, magic_v, magic_v);                                        \
    const float128 fr0_ = v_f32_sub_x2_b(t0_, nf0_.v1, nf0_.v2);                                        \
    const float128 fr1_ = v_f32_sub_x2_b(t1_, nf1_.v1, nf1_.v2);                                        \
    const float128 fr2_ = v_f32_sub_x2_b(t2_, nf2_.v1, nf2_.v2);                                        \
    const float128 fr3_ = v_f32_sub_x2_b(t3_, nf3_.v1, nf3_.v2);                                        \
    float128 p0_ = v_f32_madd_x2_vvsv_b(fr0_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p1_ = v_f32_madd_x2_vvsv_b(fr1_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p2_ = v_f32_madd_x2_vvsv_b(fr2_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p3_ = v_f32_madd_x2_vvsv_b(fr3_, c2_v, 0.7034453f, c2_v, 0);                               \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, fr0_.v1, 1.00044307f, fr0_.v2, 0);                                  \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, fr1_.v1, 1.00044307f, fr1_.v2, 0);                                  \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, fr2_.v1, 1.00044307f, fr2_.v2, 0);                                  \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, fr3_.v1, 1.00044307f, fr3_.v2, 0);                                  \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(r0_.v1) << 23), 1.0f, as_float64(as_int64(r0_.v2) << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(r1_.v1) << 23), 1.0f, as_float64(as_int64(r1_.v2) << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(r2_.v1) << 23), 1.0f, as_float64(as_int64(r2_.v2) << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(r3_.v1) << 23), 1.0f, as_float64(as_int64(r3_.v2) << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 q0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                             \
    float128 q1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                             \
    float128 q2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                             \
    float128 q3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                             \
    e0_ = v_f32_mul_x2_b(e0_, q0_.v1, q0_.v2); e1_ = v_f32_mul_x2_b(e1_, q1_.v1, q1_.v2);               \
    e2_ = v_f32_mul_x2_b(e2_, q2_.v1, q2_.v2); e3_ = v_f32_mul_x2_b(e3_, q3_.v1, q3_.v2);               \
    q0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                      \
    q1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                      \
    q2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                      \
    q3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                      \
    (O0) = v_f32_mul_x2_b(e0_, q0_.v1, q0_.v2); (O1) = v_f32_mul_x2_b(e1_, q1_.v1, q1_.v2);             \
    (O2) = v_f32_mul_x2_b(e2_, q2_.v1, q2_.v2); (O3) = v_f32_mul_x2_b(e3_, q3_.v1, q3_.v2);             \
} while (0)

#define Q5P_RMAX4_PACK(V0, V1, V2, V3, OUT_V) do {                                                        \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0)); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0)); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0)); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0)); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));       \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));       \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));       \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));       \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, 0));                          \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, 0));                          \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, 0));                          \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, 0));                          \
    float64 pk_ = v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), a0_);       \
    pk_         = v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pk_);       \
    pk_         = v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pk_);       \
    pk_ = v_f32_max_b(pk_, v_f32_shuffle_b(pk_, sh4, 0, 0));                                              \
    pk_ = v_f32_max_b(pk_, v_f32_shuffle_b(pk_, sh2, 0, 0));                                              \
    pk_ = v_f32_max_b(pk_, v_f32_shuffle_b(pk_, sh1, 0, 0));                                              \
    const float64 h1_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);          \
    const float64 h2_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);          \
    const float64 h3_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);          \
    const float64 p01_ = v_f32_sel_eq_i32_b(lid64, 1, h1_, pk_);                                          \
    const float64 p23_ = v_f32_sel_eq_i32_b(lid64, 3, h3_, h2_);                                          \
    (OUT_V) = v_f32_sel_less_i32_b(lid64, 2, p01_, p23_);                                                 \
} while (0)

#define Q5P_RSUM4_PACK(V0, V1, V2, V3, OUT_V) do {                                                        \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);         \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);         \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);         \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);         \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                        \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                        \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                        \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                        \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, 0);                                           \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, 0);                                           \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, 0);                                           \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, 0);                                           \
    float64 pk_ = v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), a0_);       \
    pk_         = v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pk_);       \
    pk_         = v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pk_);       \
    pk_ += v_f32_shuffle_b(pk_, sh4, 0, 0);                                                               \
    pk_ += v_f32_shuffle_b(pk_, sh2, 0, 0);                                                               \
    pk_ += v_f32_shuffle_b(pk_, sh1, 0, 0);                                                               \
    const float64 h1_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);          \
    const float64 h2_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);          \
    const float64 h3_  = v_f32_mov_dual_group_all_b(pk_, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);          \
    const float64 p01_ = v_f32_sel_eq_i32_b(lid64, 5, h1_, pk_);                                          \
    const float64 p23_ = v_f32_sel_eq_i32_b(lid64, 7, h3_, h2_);                                          \
    (OUT_V) = v_f32_sel_less_i32_b(lid64, 6, p01_, p23_);                                                 \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4,
    float kl_scale, int tile_idx, int flags, int blk_base)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int is_sm_first = flags & 1;
    const int mask_hi16   = flags & 2;
    const int do_pv       = flags & 4;
    const int is_pv_first = flags & 8;
    const int do_sm       = flags & 16;
    const int is_pv_final = flags & 32;
    const int skip_gate   = flags & 64;

    const int n_v128 = get_dim_size(in0, 0) >> 7;
    const int base_w = (tile_idx * n_v128) + (mask_hi16 ? 32 : 0);

    const float64 z0        = 0.0f;
    const float64 neg_m     = -1.0e30f;
    const float64 magic_v   = (float64)12582912.0f;
    const float64 c2_v      = (float64)0.23842697f;
    const bfloat128 z_bf    = (bfloat128)0;
    const bfloat128 neg_bf  = -3.0e38f;
    const bfloat128 kl128_bf = (bfloat128)(bf16)(kl_scale * 128.0f);
    const bfloat128 min_u_bf = (bfloat128)(bf16)(-16256.0f);

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64  lid64   = (int64)raw_lid;
    const uint64 lanes8  = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    const uchar256  lane_1b    = read_lane_id_1b_b();
    const bool256   is_even_b  = v_u8_cmp_eq_b(lane_1b & (unsigned char)1u, (unsigned char)0u);
    const uchar256  inc_3f     = (uchar256)(unsigned char)0x3fu;
    const uchar256  sh_mw_base = (uchar256)(unsigned char)0x80u | (lane_1b & (unsigned char)1u)
                               | v_u8_sel_geq_u8_b(lane_1b, (unsigned char)128u, (unsigned char)2u, (unsigned char)0u);
    // Pre-biased lut32_v[j] = 0x80 - lut32[j] (paired with inc_3f=0x3f on odd bytes -> exact 0x3f80 - lut32[j]!)
    uint64 lut_u32 = (uint64)0x7c7d7e80u;
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 1u, 0x79797a7bu, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 2u, 0x76777778u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 3u, 0x75757676u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 4u, 0x75757575u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 5u, 0x77767676u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 6u, 0x7a797878u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 7u, 0x7f7e7c7bu, lut_u32);
    const uchar256  lut32_v    = *((const uchar256*)&lut_u32);
    const ushort128 lid128        = read_lane_id_2b_b();
    const ushort128 lane_mod4_u16 = lid128 & (unsigned short)3u;
    const ushort128 bit16_mask    = (ushort128)(unsigned short)1u << ((lid128 >> 2) & (unsigned short)15u);

    // Prologue (ONCE per TPC!): relative blk_base shift -> 100% EXACT up to 2^31 tokens (zero >256K overflow!)
    if (do_sm != 0) {
        const uint64 grp_sel  = (raw_lid & 8u) << 2;
        const uint64 dup_lo_u = ((lanes8 >> 1) | grp_sel | 0x80u) * 0x01010101u;
        const uint64 dup_hi_u = ((4u + (lanes8 >> 1)) | grp_sel | 0x80u) * 0x01010101u;
        const uchar256 sh_dup_lo = *((const uchar256*)&dup_lo_u);
        const uchar256 sh_dup_hi = *((const uchar256*)&dup_hi_u);
        const int n_b64 = n_v128 >> 1;
        const int64 bb_v = (int64)blk_base;
#pragma nounroll
        for (int c = 0; c < n_b64; ++c) {
            const int64 b64   = v_i32_ld_tnsr_b((int5){c << 6, tile_idx, 0, 0, 0}, in2, SW_L0CS);
            const uint64 b16  = (uint64)v_i32_min_b(v_i32_max_b(b64 - bb_v, 0), 65535);
            const uint64 bdup = b16 | (b16 << 16);
            const uint64 lo   = v_u32_shuffle_b(bdup, sh_dup_lo, 0, 0);
            const uint64 hi   = v_u32_shuffle_b(bdup, sh_dup_hi, 0, 0);
            const uint64 lo_s = v_u32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, 0);
            const uint64 hi_s = v_u32_mov_group_b(hi, DM_ALL_MASK, DM_SWAP_GRP, 0);

            uint64 ev = v_u32_mov_dual_group_all_b(lo,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), lo);
            ev        = v_u32_mov_dual_group_all_b(lo_s, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), ev);
            ev        = v_u32_mov_dual_group_all_b(hi_s, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), ev);
            ev        = v_u32_mov_dual_group_all_b(hi,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), ev);
            vlm_blk_u32[(c << 1) + 0] = ev;

            uint64 od = v_u32_mov_dual_group_all_b(lo,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), lo);
            od        = v_u32_mov_dual_group_all_b(lo_s, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), od);
            od        = v_u32_mov_dual_group_all_b(hi_s, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), od);
            od        = v_u32_mov_dual_group_all_b(hi,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), od);
            vlm_blk_u32[(c << 1) + 1] = od;
        }
    }

    // Separate caches for Phase A (q_orig) & Phase B (mask + causal precompute shared across ALL 4 head-groups of q_idx!)
    int cached_q_qo = -1;
    int cached_qo   = -1;
    int cached_q_sm = -1;
    int cached_n_z  = 0;
    int cached_n_nz = 0;
    int z_v[16];
    int nz_v[16];

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        // Contiguous query-grouped mapping: keeps all 4 head-groups of q_idx consecutive AND sequential across TPCs
        // (100% contiguous L0D/SRAM lines for s_q_meta, s_q_blk_mask, s_alpha, s_ml, s_pv, s_oacc, d_gate, d_out!).
        const int q_idx  = g >> 2;
        const int kvg    = (g >> 1) & 1;
        const int h_half = g & 1;
        const int r0     = (q_idx << 3) + (h_half << 2);
        const int r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;

        // Phase A: ZERO-ld_g 2-Head Interleaved _x2_ Dual-Issue PV Accumulate / Fused Normalize + Sigmoid Gate Epilogue!
        if (do_pv != 0) {
            if (is_pv_first == 0) {
                const float64 alp_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, in5, SW_L0CS);
                vlm_al[0] = v_broadcast_element_f32(alp_v, 0);
                vlm_al[1] = v_broadcast_element_f32(alp_v, 1);
                vlm_al[2] = v_broadcast_element_f32(alp_v, 2);
                vlm_al[3] = v_broadcast_element_f32(alp_v, 3);
            }
            if (is_pv_final == 0) {
#pragma nounroll
                for (int h = 0; h < 4; h += 2) {
                    const int ra = r0 + h, rb = ra + 1;
                    float128 a01 = {v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, in4, SW_L0CS),
                                    v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, in4, SW_L0CS)};
                    float128 a23 = {v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, in4, SW_L0CS),
                                    v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, in4, SW_L0CS)};
                    float128 b01 = {v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, in4, SW_L0CS),
                                    v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, in4, SW_L0CS)};
                    float128 b23 = {v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, in4, SW_L0CS),
                                    v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, in4, SW_L0CS)};
                    if (is_pv_first == 0) {
                        const float64 ala = vlm_al[h + 0], alb = vlm_al[h + 1];
                        const float128 pa01 = {v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, out3, SW_L0CS),
                                               v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, out3, SW_L0CS)};
                        const float128 pa23 = {v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, out3, SW_L0CS),
                                               v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, out3, SW_L0CS)};
                        const float128 pb01 = {v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, out3, SW_L0CS),
                                               v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, out3, SW_L0CS)};
                        const float128 pb23 = {v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, out3, SW_L0CS),
                                               v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, out3, SW_L0CS)};
                        a01 = v_f32_mac_x2_b(pa01, ala, ala, a01, 0);
                        a23 = v_f32_mac_x2_b(pa23, ala, ala, a23, 0);
                        b01 = v_f32_mac_x2_b(pb01, alb, alb, b01, 0);
                        b23 = v_f32_mac_x2_b(pb23, alb, alb, b23, 0);
                    }
                    v_f32_st_tnsr((int5){0,   ra, kvg, 0, 0}, out3, a01.v1);
                    v_f32_st_tnsr((int5){64,  ra, kvg, 0, 0}, out3, a01.v2);
                    v_f32_st_tnsr((int5){128, ra, kvg, 0, 0}, out3, a23.v1);
                    v_f32_st_tnsr((int5){192, ra, kvg, 0, 0}, out3, a23.v2);
                    v_f32_st_tnsr((int5){0,   rb, kvg, 0, 0}, out3, b01.v1);
                    v_f32_st_tnsr((int5){64,  rb, kvg, 0, 0}, out3, b01.v2);
                    v_f32_st_tnsr((int5){128, rb, kvg, 0, 0}, out3, b23.v1);
                    v_f32_st_tnsr((int5){192, rb, kvg, 0, 0}, out3, b23.v2);
                }
            } else {
                if (q_idx != cached_q_qo) {
                    cached_qo   = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 1, 0, 0, 0}, in1));
                    cached_q_qo = q_idx;
                }
                const int q_out_row = cached_qo;
                if (q_out_row >= 0) {
                    const float64 ml_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, out1, SW_L0CS);
                    const float64 il_v = dm_rcp_2nr(v_f32_max_b(ml_v, 1.0e-30f));
                    vlm_lp[0] = v_broadcast_element_f32(il_v, 4);
                    vlm_lp[1] = v_broadcast_element_f32(il_v, 5);
                    vlm_lp[2] = v_broadcast_element_f32(il_v, 6);
                    vlm_lp[3] = v_broadcast_element_f32(il_v, 7);
                    const int h_base = (kvg << 3) + (r0 & 7);

#pragma nounroll
                    for (int h = 0; h < 4; h += 2) {
                        const int ra = r0 + h, rb = ra + 1;
                        float128 a01 = {v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, in4, SW_L0CS),
                                        v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, in4, SW_L0CS)};
                        float128 a23 = {v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, in4, SW_L0CS),
                                        v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, in4, SW_L0CS)};
                        float128 b01 = {v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, in4, SW_L0CS),
                                        v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, in4, SW_L0CS)};
                        float128 b23 = {v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, in4, SW_L0CS),
                                        v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, in4, SW_L0CS)};
                        if (is_pv_first == 0) {
                            const float64 ala = vlm_al[h + 0], alb = vlm_al[h + 1];
                            const float128 pa01 = {v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, out3, SW_L0CS),
                                                   v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, out3, SW_L0CS)};
                            const float128 pa23 = {v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, out3, SW_L0CS),
                                                   v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, out3, SW_L0CS)};
                            const float128 pb01 = {v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, out3, SW_L0CS),
                                                   v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, out3, SW_L0CS)};
                            const float128 pb23 = {v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, out3, SW_L0CS),
                                                   v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, out3, SW_L0CS)};
                            a01 = v_f32_mac_x2_b(pa01, ala, ala, a01, 0);
                            a23 = v_f32_mac_x2_b(pa23, ala, ala, a23, 0);
                            b01 = v_f32_mac_x2_b(pb01, alb, alb, b01, 0);
                            b23 = v_f32_mac_x2_b(pb23, alb, alb, b23, 0);
                        }
                        const float64 ila = vlm_lp[h + 0], ilb = vlm_lp[h + 1];
                        a01 = v_f32_mul_x2_b(a01, ila, ila);
                        a23 = v_f32_mul_x2_b(a23, ila, ila);
                        b01 = v_f32_mul_x2_b(b01, ilb, ilb);
                        b23 = v_f32_mul_x2_b(b23, ilb, ilb);

                        const int ca = (h_base + h) << 8;
                        const int cb = ca + 256;
                        if (skip_gate == 0) {
                            const float128 ga0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ca,       q_out_row, 0, 0, 0}, in6, SW_L0CS), SW_LINEAR);
                            const float128 ga1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ca + 128, q_out_row, 0, 0, 0}, in6, SW_L0CS), SW_LINEAR);
                            const float128 gb0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb,       q_out_row, 0, 0, 0}, in6, SW_L0CS), SW_LINEAR);
                            const float128 gb1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb + 128, q_out_row, 0, 0, 0}, in6, SW_L0CS), SW_LINEAR);
                            float128 s0_, s1_, s2_, s3_;
                            Q5P_SIGMOID_X2_4(ga0, ga1, gb0, gb1, s0_, s1_, s2_, s3_);
                            a01 = v_f32_mul_x2_b(a01, s0_.v1, s0_.v2);
                            a23 = v_f32_mul_x2_b(a23, s1_.v1, s1_.v2);
                            b01 = v_f32_mul_x2_b(b01, s2_.v1, s2_.v2);
                            b23 = v_f32_mul_x2_b(b23, s3_.v1, s3_.v2);
                        }
                        bfloat128 oal, oah, obl, obh;
                        DM_F32_QUAD_TO_BF16_LINEAR(a01.v1, a01.v2, a23.v1, a23.v2, b01.v1, b01.v2, b23.v1, b23.v2, oal, oah, obl, obh);
                        v_bf16_st_tnsr((int5){ca,       q_out_row, 0, 0, 0}, out4, oal);
                        v_bf16_st_tnsr((int5){ca + 128, q_out_row, 0, 0, 0}, out4, oah);
                        v_bf16_st_tnsr((int5){cb,       q_out_row, 0, 0, 0}, out4, obl);
                        v_bf16_st_tnsr((int5){cb + 128, q_out_row, 0, 0, 0}, out4, obh);
                    }
                }
            }
        }

        // Phase B: 4x-Query-Reused + 4-Wide Pipelined Mask + Single-Vector Packed ml + BF16 Online Softmax!
        if (do_sm == 0) continue;

        if (q_idx != cached_q_sm) {
            const unsigned int nz32 = s_u32_ld_g((__global__ unsigned int*)gen_addr(
                (int5){q_idx, (base_w >= 32) ? 3 : 2, 0, 0, 0}, in1));
            const unsigned int tile_nz = (nz32 >> (base_w & 31)) & ((1u << n_v128) - 1u);
            int zz = 0, nz = 0;
            if (tile_nz == 0u) {
#pragma nounroll
                for (int v = 0; v < n_v128; ++v) z_v[zz++] = v << 7;
            } else {
                const int qp        = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
                const int q_blk_rel = (qp >> 2) - blk_base;
                const int q_rem     = qp & 3;
                const bool128 rem_ok = v_u16_cmp_leq_b(lane_mod4_u16, (unsigned short)q_rem);
                // ZERO s_u32_ld_g(in3)! Load ALL 64 mask words in ONE 256B streaming vector load!
                const uint64 mw_all = v_u32_ld_tnsr_b((int5){0, q_idx, 0, 0, 0}, in3, SW_L0CS);
                const int dg = base_w >> 4;
                const uint64 mw_dg = (dg == 0) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0)
                                   : (dg == 1) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0)
                                   : (dg == 2) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0)
                                               : v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                const uint64 mw_sw  = v_u32_mov_group_b(mw_dg, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const bool64 in_lo8 = v_u32_cmp_less_b(raw_lid & 15u, 8u);
                const uint64 mw_lo8 = v_u32_mov_vb(mw_dg, 0, mw_sw, in_lo8, 0);
                const uint64 mw_hi8 = v_u32_mov_vb(mw_sw, 0, mw_dg, in_lo8, 0);
                const int bw_in_dg  = base_w & 15;
#pragma loop_unroll(1)
                for (int v = 0; v < n_v128; ++v) {
                    if ((tile_nz & (1u << v)) == 0u) {
                        z_v[zz++] = v << 7;
                    } else {
                        const int w_dg = bw_in_dg + v;
                        const uint64 src = (w_dg < 8) ? mw_lo8 : mw_hi8;
                        const uchar256 sh_m = sh_mw_base + (unsigned char)((w_dg & 7) << 2);
                        const uchar256 raw_b = v_u8_shuffle_b(*((const uchar256*)&src), sh_m, 0, (uchar256)0u);
                        const ushort128 mw_vec = *((const ushort128*)&raw_b);
                        const ushort128 bv = *((const ushort128*)&vlm_blk_u32[v]);
                        const bool128 ok_m = v_u16_cmp_neq_b(mw_vec & bit16_mask, (unsigned short)0u);
                        const bool128 ok_c = v_u16_cmp_less_b(bv, (unsigned short)q_blk_rel)
                                           | (v_u16_cmp_eq_b(bv, (unsigned short)q_blk_rel) & rem_ok);
                        vlm_ok_u16[nz] = v_u16_mov_vb((ushort128)(unsigned short)0xffffu, 0,
                                                      (ushort128)(unsigned short)0u, ok_m & ok_c, 0);
                        nz_v[nz++] = v << 7;
                    }
                }
            }
            cached_n_z  = zz;
            cached_n_nz = nz;
            cached_q_sm = q_idx;
        }

        const int n_z  = cached_n_z;
        const int n_nz = cached_n_nz;
        int5 cr0 = {0, r0, kvg, 0, 0};
        int5 cr1 = {0, r1, kvg, 0, 0};
        int5 cr2 = {0, r2, kvg, 0, 0};
        int5 cr3 = {0, r3, kvg, 0, 0};

        // Empty tile fast-exit: ZERO z_v[] ld_l stalls! Direct contiguous col += 128 burst zero-fill!
        if (n_nz == 0) {
            const int end_col = n_v128 << 7;
#pragma nounroll
            for (int col = 0; col < end_col; col += 128) {
                cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
                v_bf16_st_tnsr(cr0, out0, z_bf);
                v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf);
                v_bf16_st_tnsr(cr3, out0, z_bf);
            }
            if (is_sm_first != 0) {
                const float64 ml_init = v_f32_sel_less_i32_b(lid64, 4, neg_m, z0);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_init);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, z0);
            } else {
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, (float64)1.0f);
            }
            continue;
        }

        // 2x-unrolled zero-fill loop for mixed inactive 128-token blocks (hides ld_l latency!)
        {
            const int n_z2 = n_z & ~1;
#pragma nounroll
            for (int i = 0; i < n_z2; i += 2) {
                const int col0 = z_v[i];
                const int col1 = z_v[i + 1];
                cr0[0] = col0; cr1[0] = col0; cr2[0] = col0; cr3[0] = col0;
                v_bf16_st_tnsr(cr0, out0, z_bf);
                v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf);
                v_bf16_st_tnsr(cr3, out0, z_bf);
                cr0[0] = col1; cr1[0] = col1; cr2[0] = col1; cr3[0] = col1;
                v_bf16_st_tnsr(cr0, out0, z_bf);
                v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf);
                v_bf16_st_tnsr(cr3, out0, z_bf);
            }
            if (n_z & 1) {
                const int col = z_v[n_z - 1];
                cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
                v_bf16_st_tnsr(cr0, out0, z_bf);
                v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf);
                v_bf16_st_tnsr(cr3, out0, z_bf);
            }
        }

        // Branchless active load + cached mask + running max loop (4 SRAM loads issued together!)
        bfloat128 bm0 = neg_bf, bm1 = neg_bf, bm2 = neg_bf, bm3 = neg_bf;
#pragma nounroll
        for (int i = 0; i < n_nz; ++i) {
            const int col = nz_v[i];
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            const bfloat128 l0 = v_bf16_ld_tnsr_b(cr0, in0, SW_L0CS);
            const bfloat128 l1 = v_bf16_ld_tnsr_b(cr1, in0, SW_L0CS);
            const bfloat128 l2 = v_bf16_ld_tnsr_b(cr2, in0, SW_L0CS);
            const bfloat128 l3 = v_bf16_ld_tnsr_b(cr3, in0, SW_L0CS);
            const bool128 ok = v_u16_cmp_neq_b(vlm_ok_u16[i], (unsigned short)0u);
            const bfloat128 x0 = v_bf16_mov_vb(neg_bf, 0, l0, ok, 1);
            const bfloat128 x1 = v_bf16_mov_vb(neg_bf, 0, l1, ok, 1);
            const bfloat128 x2 = v_bf16_mov_vb(neg_bf, 0, l2, ok, 1);
            const bfloat128 x3 = v_bf16_mov_vb(neg_bf, 0, l3, ok, 1);
            vlm_bf[0][i] = x0; vlm_bf[1][i] = x1;
            vlm_bf[2][i] = x2; vlm_bf[3][i] = x3;
            bm0 = v_bf16_max_b(bm0, x0); bm1 = v_bf16_max_b(bm1, x1);
            bm2 = v_bf16_max_b(bm2, x2); bm3 = v_bf16_max_b(bm3, x3);
        }

        // 100% Bit-Exact BF16 Pre-Reduce (eliminates 3x bf16->f32 converts & 3x f32 maxes!)
        bm0 = v_bf16_max_b(bm0, v_bf16_mov_dual_group_all_b(bm0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm0 = v_bf16_max_b(bm0, v_bf16_mov_dual_group_all_b(bm0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm0 = v_bf16_max_b(bm0, v_bf16_mov_group_b(bm0, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_group_b(bm1, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_group_b(bm2, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_group_b(bm3, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bfloat128 pk_bf = v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), bm0);
        pk_bf           = v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pk_bf);
        pk_bf           = v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pk_bf);
        const float64_pair_t pf_m = v_convert_bf16_to_f32_all_b(pk_bf);
        float64 pk_m = v_f32_max_b(pf_m.v1, pf_m.v2);
        pk_m = v_f32_max_b(pk_m, v_f32_shuffle_b(pk_m, sh4, 0, 0));
        pk_m = v_f32_max_b(pk_m, v_f32_shuffle_b(pk_m, sh2, 0, 0));
        pk_m = v_f32_max_b(pk_m, v_f32_shuffle_b(pk_m, sh1, 0, 0));
        const float64 mh1_ = v_f32_mov_dual_group_all_b(pk_m, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
        const float64 mh2_ = v_f32_mov_dual_group_all_b(pk_m, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
        const float64 mh3_ = v_f32_mov_dual_group_all_b(pk_m, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
        const float64 mt_raw = v_f32_sel_less_i32_b(lid64, 2,
                                   v_f32_sel_eq_i32_b(lid64, 1, mh1_, pk_m),
                                   v_f32_sel_eq_i32_b(lid64, 3, mh3_, mh2_));
        const float64 mt_v = v_f32_max_b(mt_raw, neg_m);

        // Single-vector packed ml update in exact raw BF16 max units; interleave m_bf0..3 broadcasts with EXP2_DEG4_1!
        float64 mn_v = mt_v;
        float64 lp_v = z0;
        float64 al_v = z0;
        float64 ml_old = z0;
        if (is_sm_first == 0) {
            ml_old = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, out1, SW_L0CS);
            mn_v   = v_f32_max_b(ml_old, mt_v);
        }
        vlm_lp[0] = mn_v;
        const float64 m0 = v_broadcast_element_f32(mn_v, 0);
        const float64 m1 = v_broadcast_element_f32(mn_v, 1);
        const float64 m2 = v_broadcast_element_f32(mn_v, 2);
        const float64 m3 = v_broadcast_element_f32(mn_v, 3);
        const bfloat128 m_bf0 = v_convert_f32_to_bf16_all_b((float128){m0, m0});
        const bfloat128 m_bf1 = v_convert_f32_to_bf16_all_b((float128){m1, m1});
        const bfloat128 m_bf2 = v_convert_f32_to_bf16_all_b((float128){m2, m2});
        const bfloat128 m_bf3 = v_convert_f32_to_bf16_all_b((float128){m3, m3});
        if (is_sm_first == 0) {
            Q5P_EXP2_DEG4_1((ml_old - mn_v) * kl_scale, al_v);
            lp_v = ml_old * v_f32_shuffle_b(al_v, sh4, 0, 0);
        }
        vlm_lp[1] = lp_v;
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, al_v);

        bfloat128 sp0 = z_bf, sp1 = z_bf, sp2 = z_bf, sp3 = z_bf;
#pragma nounroll
        for (int i = 0; i < n_nz; ++i) {
            const int col = nz_v[i];
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            bfloat128 p0, p1, p2, p3;
            Q5P_EXP2_BF16_4(vlm_bf[0][i], vlm_bf[1][i], vlm_bf[2][i], vlm_bf[3][i],
                            m_bf0, m_bf1, m_bf2, m_bf3, p0, p1, p2, p3);
            sp0 = v_bf16_add_b(sp0, p0);
            sp1 = v_bf16_add_b(sp1, p1);
            sp2 = v_bf16_add_b(sp2, p2);
            sp3 = v_bf16_add_b(sp3, p3);
            v_bf16_st_tnsr(cr0, out0, p0);
            v_bf16_st_tnsr(cr1, out0, p1);
            v_bf16_st_tnsr(cr2, out0, p2);
            v_bf16_st_tnsr(cr3, out0, p3);
        }

        const float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(sp0);
        const float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(sp1);
        const float64_pair_t sf2 = v_convert_bf16_to_f32_all_b(sp2);
        const float64_pair_t sf3 = v_convert_bf16_to_f32_all_b(sp3);
        float64 rs_v;
        Q5P_RSUM4_PACK(sf0.v1 + sf0.v2, sf1.v1 + sf1.v2, sf2.v1 + sf2.v2, sf3.v1 + sf3.v2, rs_v);
        const float64 nl_v = vlm_lp[1] + rs_v;
        const float64 ml_pack = v_f32_sel_less_i32_b(lid64, 4, vlm_lp[0], nl_v);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_pack);
    }
}

// =============================================================================
// OP 3: qsa500k_pf_step8_core — Wave 5 8-Head-at-a-Time (kvg-wide!) Softmax + PV Accum
//   Tensors (10, ALL SRAM — ZERO HBM tensors, ZERO patched addrs, ZERO patched SRFs!):
//     in0  s_s           [Ck, rows, 2] BF16    (SRAM)
//     in1  s_q_meta      [Rq_pad, 5] I32       (SRAM; y=0: qp, y=1: q_orig, y=2: nz_lo, y=3: nz_hi, y=4: blk_base)
//     in2  s_blk_ids     [bpt, n_tiles] I32    (SRAM)
//     in3  s_q_blk_mask  [64, Rq] U32          (SRAM)
//     in4  s_pv          [256, rows, 2] F32    (SRAM)
//     in5  s_alpha_pv    [64, 2*Rq] F32        (SRAM; lanes 0..7 = alpha[0..7])
//     out0 s_p           [Ck, rows, 2] BF16    (SRAM — aliases s_s!)
//     out1 s_ml          [64, 2*Rq] F32        (SRAM; lanes 0..7 = m[0..7], lanes 8..15 = l[0..7])
//     out2 s_alpha_sm    [64, 2*Rq] F32        (SRAM; lanes 0..7 = alpha[0..7])
//     out3 s_oacc        [256, rows, 2] F32    (SRAM)
//   SRFs (3, ALL STATIC!):
//     S0 float kl_scale
//     S1 int   tile_idx
//     S2 int   flags  (1=is_sm_first, 2=mask_hi16, 4=do_pv, 8=is_pv_first, 16=do_sm)
// =============================================================================
#elif (QSA5PF_OP == 3)

__local__ bfloat128 vlm8_bf[8][16];    // 32 KiB
__local__ uint64    vlm8_blk_u32[16];  //  4 KiB
__local__ ushort128 vlm8_ok_u16[16];   //  4 KiB
__local__ float64   vlm8_al[8];        //  2 KiB
__local__ bfloat128 vlm8_mbf[8];       //  2 KiB
__local__ float64   vlm8_mn[2];        //  0.5 KiB (total VLM = 44.5 KiB <= 80 KiB, small_vlm = 0!)

#define Q5P8_EXP2_BF16_4(X0, X1, X2, X3, M0, M1, M2, M3, P0, P1, P2, P3) do {                             \
    const bfloat128 c0_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X0), (M0)), kl128_bf), min_u_bf);       \
    const bfloat128 c1_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X1), (M1)), kl128_bf), min_u_bf);       \
    const bfloat128 c2_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X2), (M2)), kl128_bf), min_u_bf);       \
    const bfloat128 c3_ = v_bf16_max_b(v_bf16_mul_b(v_bf16_sub_b((X3), (M3)), kl128_bf), min_u_bf);       \
    const short128 k0_  = v_convert_bf16_to_i16_b(c0_, SW_RD);                                            \
    const short128 k1_  = v_convert_bf16_to_i16_b(c1_, SW_RD);                                            \
    const short128 k2_  = v_convert_bf16_to_i16_b(c2_, SW_RD);                                            \
    const short128 k3_  = v_convert_bf16_to_i16_b(c3_, SW_RD);                                            \
    const ushort128 u0_ = *((const ushort128*)&k0_);                                                      \
    const ushort128 u1_ = *((const ushort128*)&k1_);                                                      \
    const ushort128 u2_ = *((const ushort128*)&k2_);                                                      \
    const ushort128 u3_ = *((const ushort128*)&k3_);                                                      \
    const ushort128 i0_ = ((u0_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                   \
    const ushort128 i1_ = ((u1_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                   \
    const ushort128 i2_ = ((u2_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                   \
    const ushort128 i3_ = ((u3_ >> 2) & (unsigned short)31u) | (unsigned short)0x0080u;                   \
    const uchar256 e0_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i0_), 0, inc_3f, is_even_b, 0);    \
    const uchar256 e1_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i1_), 0, inc_3f, is_even_b, 0);    \
    const uchar256 e2_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i2_), 0, inc_3f, is_even_b, 0);    \
    const uchar256 e3_  = v_u8_shuffle_vb(lut32_v, *((const uchar256*)&i3_), 0, inc_3f, is_even_b, 0);    \
    const ushort128 b0_ = u0_ + (*((const ushort128*)&e0_));                                              \
    const ushort128 b1_ = u1_ + (*((const ushort128*)&e1_));                                              \
    const ushort128 b2_ = u2_ + (*((const ushort128*)&e2_));                                              \
    const ushort128 b3_ = u3_ + (*((const ushort128*)&e3_));                                              \
    (P0) = *((const bfloat128*)&b0_);                                                                     \
    (P1) = *((const bfloat128*)&b1_);                                                                     \
    (P2) = *((const bfloat128*)&b2_);                                                                     \
    (P3) = *((const bfloat128*)&b3_);                                                                     \
} while (0)

#define Q5P8_EXP2_DEG4_1(X, O) do {                                                                       \
    const float64 t_ = v_f32_max_b((X) + 127.0f, 0.0f);                                                   \
    const float64 r_ = t_ + magic_v;                                                                      \
    const float64 f_ = t_ - (r_ - magic_v);                                                               \
    float64 p_ = v_f32_mac_b(f_, (float64)0.0096181291f, (float64)0.0555041087f);                         \
    p_ = v_f32_mac_b(p_, f_, (float64)0.2402265070f);                                                     \
    p_ = v_f32_mac_b(p_, f_, (float64)0.6931471806f);                                                     \
    p_ = v_f32_mac_b(p_, f_, (float64)1.0f);                                                              \
    (O) = p_ * as_float64(as_int64(r_) << 23);                                                            \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
    tensor out0, tensor out1, tensor out2, tensor out3,
    float kl_scale, int tile_idx, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int is_sm_first = flags & 1;
    const int mask_hi16   = flags & 2;
    const int do_pv       = flags & 4;
    const int is_pv_first = flags & 8;
    const int do_sm       = flags & 16;

    const int n_v128 = get_dim_size(in0, 0) >> 7;
    const int base_w = (tile_idx * n_v128) + (mask_hi16 ? 32 : 0);

    const float64 z0        = 0.0f;
    const float64 neg_m     = -1.0e30f;
    const float64 magic_v   = (float64)12582912.0f;
    const bfloat128 z_bf    = (bfloat128)0;
    const bfloat128 neg_bf  = -3.0e38f;
    const bfloat128 kl128_bf = (bfloat128)(bf16)(kl_scale * 128.0f);
    const bfloat128 min_u_bf = (bfloat128)(bf16)(-16256.0f);

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64  lid64   = (int64)raw_lid;
    const uint64 lanes8  = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    const uchar256  lane_1b    = read_lane_id_1b_b();
    const bool256   is_even_b  = v_u8_cmp_eq_b(lane_1b & (unsigned char)1u, (unsigned char)0u);
    const uchar256  inc_3f     = (uchar256)(unsigned char)0x3fu;
    const uchar256  sh_mw_base = (uchar256)(unsigned char)0x80u | (lane_1b & (unsigned char)1u)
                               | v_u8_sel_geq_u8_b(lane_1b, (unsigned char)128u, (unsigned char)2u, (unsigned char)0u);
    uint64 lut_u32 = (uint64)0x7c7d7e80u;
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 1u, 0x79797a7bu, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 2u, 0x76777778u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 3u, 0x75757676u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 4u, 0x75757575u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 5u, 0x77767676u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 6u, 0x7a797878u, lut_u32);
    lut_u32 = v_u32_sel_eq_u32_b(lanes8, 7u, 0x7f7e7c7bu, lut_u32);
    const uchar256  lut32_v    = *((const uchar256*)&lut_u32);
    const ushort128 lid128        = read_lane_id_2b_b();
    const ushort128 lane_mod4_u16 = lid128 & (unsigned short)3u;
    const ushort128 bit16_mask    = (ushort128)(unsigned short)1u << ((lid128 >> 2) & (unsigned short)15u);

    int blk_base = 0;
    if (do_sm != 0) {
        blk_base = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 4, 0, 0, 0}, in1));
        const uint64 grp_sel  = (raw_lid & 8u) << 2;
        const uint64 dup_lo_u = ((lanes8 >> 1) | grp_sel | 0x80u) * 0x01010101u;
        const uint64 dup_hi_u = ((4u + (lanes8 >> 1)) | grp_sel | 0x80u) * 0x01010101u;
        const uchar256 sh_dup_lo = *((const uchar256*)&dup_lo_u);
        const uchar256 sh_dup_hi = *((const uchar256*)&dup_hi_u);
        const int n_b64 = n_v128 >> 1;
        const int64 bb_v = (int64)blk_base;
#pragma nounroll
        for (int c = 0; c < n_b64; ++c) {
            const int64 b64   = v_i32_ld_tnsr_b((int5){c << 6, tile_idx, 0, 0, 0}, in2, SW_L0CS);
            const uint64 b16  = (uint64)v_i32_min_b(v_i32_max_b(b64 - bb_v, 0), 65535);
            const uint64 bdup = b16 | (b16 << 16);
            const uint64 lo   = v_u32_shuffle_b(bdup, sh_dup_lo, 0, 0);
            const uint64 hi   = v_u32_shuffle_b(bdup, sh_dup_hi, 0, 0);
            const uint64 lo_s = v_u32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, 0);
            const uint64 hi_s = v_u32_mov_group_b(hi, DM_ALL_MASK, DM_SWAP_GRP, 0);

            uint64 ev = v_u32_mov_dual_group_all_b(lo,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), lo);
            ev        = v_u32_mov_dual_group_all_b(lo_s, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), ev);
            ev        = v_u32_mov_dual_group_all_b(hi_s, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), ev);
            ev        = v_u32_mov_dual_group_all_b(hi,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), ev);
            vlm8_blk_u32[(c << 1) + 0] = ev;

            uint64 od = v_u32_mov_dual_group_all_b(lo,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), lo);
            od        = v_u32_mov_dual_group_all_b(lo_s, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), od);
            od        = v_u32_mov_dual_group_all_b(hi_s, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), od);
            od        = v_u32_mov_dual_group_all_b(hi,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), od);
            vlm8_blk_u32[(c << 1) + 1] = od;
        }
    }

    int cached_q_sm = -1;
    int cached_n_z  = 0;
    int cached_n_nz = 0;
    int z_v[16];
    int nz_v[16];

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int q_idx = g >> 1;
        const int kvg   = g & 1;
        const int r0    = q_idx << 3;

        // Phase A: 8-Head Dual-Issue _x2_ PV Accumulate (1 s_alpha load for all 8 heads!)
        if (do_pv != 0) {
            if (is_pv_first == 0) {
                const float64 alp_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, in5, SW_L0CS);
                vlm8_al[0] = v_broadcast_element_f32(alp_v, 0);
                vlm8_al[1] = v_broadcast_element_f32(alp_v, 1);
                vlm8_al[2] = v_broadcast_element_f32(alp_v, 2);
                vlm8_al[3] = v_broadcast_element_f32(alp_v, 3);
                vlm8_al[4] = v_broadcast_element_f32(alp_v, 4);
                vlm8_al[5] = v_broadcast_element_f32(alp_v, 5);
                vlm8_al[6] = v_broadcast_element_f32(alp_v, 6);
                vlm8_al[7] = v_broadcast_element_f32(alp_v, 7);
            }
            int5 ca0 = {0,   r0, kvg, 0, 0}, ca1 = {64,  r0, kvg, 0, 0};
            int5 ca2 = {128, r0, kvg, 0, 0}, ca3 = {192, r0, kvg, 0, 0};
            int5 cb0 = {0,   r0, kvg, 0, 0}, cb1 = {64,  r0, kvg, 0, 0};
            int5 cb2 = {128, r0, kvg, 0, 0}, cb3 = {192, r0, kvg, 0, 0};
#pragma nounroll
            for (int h = 0; h < 8; h += 2) {
                const int ra = r0 + h, rb = ra + 1;
                ca0[1] = ra; ca1[1] = ra; ca2[1] = ra; ca3[1] = ra;
                cb0[1] = rb; cb1[1] = rb; cb2[1] = rb; cb3[1] = rb;
                float128 a01 = {v_f32_ld_tnsr_b(ca0, in4, SW_L0CS), v_f32_ld_tnsr_b(ca1, in4, SW_L0CS)};
                float128 a23 = {v_f32_ld_tnsr_b(ca2, in4, SW_L0CS), v_f32_ld_tnsr_b(ca3, in4, SW_L0CS)};
                float128 b01 = {v_f32_ld_tnsr_b(cb0, in4, SW_L0CS), v_f32_ld_tnsr_b(cb1, in4, SW_L0CS)};
                float128 b23 = {v_f32_ld_tnsr_b(cb2, in4, SW_L0CS), v_f32_ld_tnsr_b(cb3, in4, SW_L0CS)};
                if (is_pv_first == 0) {
                    const float64 ala = vlm8_al[h + 0], alb = vlm8_al[h + 1];
                    const float128 pa01 = {v_f32_ld_tnsr_b(ca0, out3, SW_L0CS), v_f32_ld_tnsr_b(ca1, out3, SW_L0CS)};
                    const float128 pa23 = {v_f32_ld_tnsr_b(ca2, out3, SW_L0CS), v_f32_ld_tnsr_b(ca3, out3, SW_L0CS)};
                    const float128 pb01 = {v_f32_ld_tnsr_b(cb0, out3, SW_L0CS), v_f32_ld_tnsr_b(cb1, out3, SW_L0CS)};
                    const float128 pb23 = {v_f32_ld_tnsr_b(cb2, out3, SW_L0CS), v_f32_ld_tnsr_b(cb3, out3, SW_L0CS)};
                    a01 = v_f32_mac_x2_b(pa01, ala, ala, a01, 0);
                    a23 = v_f32_mac_x2_b(pa23, ala, ala, a23, 0);
                    b01 = v_f32_mac_x2_b(pb01, alb, alb, b01, 0);
                    b23 = v_f32_mac_x2_b(pb23, alb, alb, b23, 0);
                }
                v_f32_st_tnsr(ca0, out3, a01.v1); v_f32_st_tnsr(ca1, out3, a01.v2);
                v_f32_st_tnsr(ca2, out3, a23.v1); v_f32_st_tnsr(ca3, out3, a23.v2);
                v_f32_st_tnsr(cb0, out3, b01.v1); v_f32_st_tnsr(cb1, out3, b01.v2);
                v_f32_st_tnsr(cb2, out3, b23.v1); v_f32_st_tnsr(cb3, out3, b23.v2);
            }
        }

        if (do_sm == 0) continue;

        // Phase B: Query-Shared Mask Precompute (shared across kvg=0,1 of q_idx!)
        if (q_idx != cached_q_sm) {
            const unsigned int nz32 = s_u32_ld_g((__global__ unsigned int*)gen_addr(
                (int5){q_idx, (base_w >= 32) ? 3 : 2, 0, 0, 0}, in1));
            const unsigned int tile_nz = (nz32 >> (base_w & 31)) & ((1u << n_v128) - 1u);
            int zz = 0, nz = 0;
            if (tile_nz == 0u) {
#pragma nounroll
                for (int v = 0; v < n_v128; ++v) z_v[zz++] = v << 7;
            } else {
                const int qp        = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
                const int q_blk_rel = (qp >> 2) - blk_base;
                const int q_rem     = qp & 3;
                const bool128 rem_ok = v_u16_cmp_leq_b(lane_mod4_u16, (unsigned short)q_rem);
                const uint64 mw_all = v_u32_ld_tnsr_b((int5){0, q_idx, 0, 0, 0}, in3, SW_L0CS);
                const int dg = base_w >> 4;
                const uint64 mw_dg = (dg == 0) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, 0)
                                   : (dg == 1) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0)
                                   : (dg == 2) ? v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0)
                                               : v_u32_mov_dual_group_all_b(mw_all, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
                const uint64 mw_sw  = v_u32_mov_group_b(mw_dg, DM_ALL_MASK, DM_SWAP_GRP, 0);
                const bool64 in_lo8 = v_u32_cmp_less_b(raw_lid & 15u, 8u);
                const uint64 mw_lo8 = v_u32_mov_vb(mw_dg, 0, mw_sw, in_lo8, 0);
                const uint64 mw_hi8 = v_u32_mov_vb(mw_sw, 0, mw_dg, in_lo8, 0);
                const int bw_in_dg  = base_w & 15;
                const ushort128 b16m = bit16_mask;
#pragma loop_unroll(1)
                for (int v = 0; v < n_v128; ++v) {
                    if ((tile_nz & (1u << v)) == 0u) {
                        z_v[zz++] = v << 7;
                    } else {
                        const int w_dg = bw_in_dg + v;
                        const uint64 src = (w_dg < 8) ? mw_lo8 : mw_hi8;
                        const uchar256 sh_m = sh_mw_base + (unsigned char)((w_dg & 7) << 2);
                        const uchar256 raw_b = v_u8_shuffle_b(*((const uchar256*)&src), sh_m, 0, (uchar256)0u);
                        const ushort128 mw_vec = *((const ushort128*)&raw_b);
                        const ushort128 bv = *((const ushort128*)&vlm8_blk_u32[v]);
                        const bool128 ok_m = v_u16_cmp_neq_b(mw_vec & b16m, (unsigned short)0u);
                        const bool128 ok_c = v_u16_cmp_less_b(bv, (unsigned short)q_blk_rel)
                                           | (v_u16_cmp_eq_b(bv, (unsigned short)q_blk_rel) & rem_ok);
                        vlm8_ok_u16[nz] = v_u16_mov_vb((ushort128)(unsigned short)0xffffu, 0,
                                                       (ushort128)(unsigned short)0u, ok_m & ok_c, 0);
                        nz_v[nz++] = v << 7;
                    }
                }
            }
            cached_n_z  = zz;
            cached_n_nz = nz;
            cached_q_sm = q_idx;
        }

        const int n_z  = cached_n_z;
        const int n_nz = cached_n_nz;
        int5 cr0 = {0, r0 + 0, kvg, 0, 0}, cr1 = {0, r0 + 1, kvg, 0, 0};
        int5 cr2 = {0, r0 + 2, kvg, 0, 0}, cr3 = {0, r0 + 3, kvg, 0, 0};
        int5 cr4 = {0, r0 + 4, kvg, 0, 0}, cr5 = {0, r0 + 5, kvg, 0, 0};
        int5 cr6 = {0, r0 + 6, kvg, 0, 0}, cr7 = {0, r0 + 7, kvg, 0, 0};

        // Empty tile fast-exit across all 8 heads!
        if (n_nz == 0) {
            const int end_col = n_v128 << 7;
#pragma nounroll
            for (int col = 0; col < end_col; col += 128) {
                cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
                cr4[0] = col; cr5[0] = col; cr6[0] = col; cr7[0] = col;
                v_bf16_st_tnsr(cr0, out0, z_bf); v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf); v_bf16_st_tnsr(cr3, out0, z_bf);
                v_bf16_st_tnsr(cr4, out0, z_bf); v_bf16_st_tnsr(cr5, out0, z_bf);
                v_bf16_st_tnsr(cr6, out0, z_bf); v_bf16_st_tnsr(cr7, out0, z_bf);
            }
            if (is_sm_first != 0) {
                const float64 ml_init = v_f32_sel_less_i32_b(lid64, 8, neg_m, z0);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_init);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, z0);
            } else {
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, (float64)1.0f);
            }
            continue;
        }

        // Zero-fill inactive 128-token blocks for all 8 heads (8 contiguous stores hide ld_l latency!)
#pragma nounroll
        for (int i = 0; i < n_z; ++i) {
            const int col = z_v[i];
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            cr4[0] = col; cr5[0] = col; cr6[0] = col; cr7[0] = col;
            v_bf16_st_tnsr(cr0, out0, z_bf); v_bf16_st_tnsr(cr1, out0, z_bf);
            v_bf16_st_tnsr(cr2, out0, z_bf); v_bf16_st_tnsr(cr3, out0, z_bf);
            v_bf16_st_tnsr(cr4, out0, z_bf); v_bf16_st_tnsr(cr5, out0, z_bf);
            v_bf16_st_tnsr(cr6, out0, z_bf); v_bf16_st_tnsr(cr7, out0, z_bf);
        }

        // 8-Head Active Load + Mask + Running Max (ONE vlm8_ok_u16 load shared across all 8 heads!)
        bfloat128 bm0 = neg_bf, bm1 = neg_bf, bm2 = neg_bf, bm3 = neg_bf;
        bfloat128 bm4 = neg_bf, bm5 = neg_bf, bm6 = neg_bf, bm7 = neg_bf;
#pragma nounroll
        for (int i = 0; i < n_nz; ++i) {
            const int col = nz_v[i];
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            cr4[0] = col; cr5[0] = col; cr6[0] = col; cr7[0] = col;
            const bool128 ok = v_u16_cmp_neq_b(vlm8_ok_u16[i], (unsigned short)0u);
            const bfloat128 l0 = v_bf16_ld_tnsr_b(cr0, in0, SW_L0CS);
            const bfloat128 l1 = v_bf16_ld_tnsr_b(cr1, in0, SW_L0CS);
            const bfloat128 l2 = v_bf16_ld_tnsr_b(cr2, in0, SW_L0CS);
            const bfloat128 l3 = v_bf16_ld_tnsr_b(cr3, in0, SW_L0CS);
            const bfloat128 x0 = v_bf16_mov_vb(neg_bf, 0, l0, ok, 1);
            const bfloat128 x1 = v_bf16_mov_vb(neg_bf, 0, l1, ok, 1);
            const bfloat128 x2 = v_bf16_mov_vb(neg_bf, 0, l2, ok, 1);
            const bfloat128 x3 = v_bf16_mov_vb(neg_bf, 0, l3, ok, 1);
            vlm8_bf[0][i] = x0; vlm8_bf[1][i] = x1; vlm8_bf[2][i] = x2; vlm8_bf[3][i] = x3;
            bm0 = v_bf16_max_b(bm0, x0); bm1 = v_bf16_max_b(bm1, x1);
            bm2 = v_bf16_max_b(bm2, x2); bm3 = v_bf16_max_b(bm3, x3);

            const bfloat128 l4 = v_bf16_ld_tnsr_b(cr4, in0, SW_L0CS);
            const bfloat128 l5 = v_bf16_ld_tnsr_b(cr5, in0, SW_L0CS);
            const bfloat128 l6 = v_bf16_ld_tnsr_b(cr6, in0, SW_L0CS);
            const bfloat128 l7 = v_bf16_ld_tnsr_b(cr7, in0, SW_L0CS);
            const bfloat128 x4 = v_bf16_mov_vb(neg_bf, 0, l4, ok, 1);
            const bfloat128 x5 = v_bf16_mov_vb(neg_bf, 0, l5, ok, 1);
            const bfloat128 x6 = v_bf16_mov_vb(neg_bf, 0, l6, ok, 1);
            const bfloat128 x7 = v_bf16_mov_vb(neg_bf, 0, l7, ok, 1);
            vlm8_bf[4][i] = x4; vlm8_bf[5][i] = x5; vlm8_bf[6][i] = x6; vlm8_bf[7][i] = x7;
            bm4 = v_bf16_max_b(bm4, x4); bm5 = v_bf16_max_b(bm5, x5);
            bm6 = v_bf16_max_b(bm6, x6); bm7 = v_bf16_max_b(bm7, x7);
        }

        // 8-Head Interleaved BF16 Pre-Reduce -> Packed 8-Lane F32 Max (lanes 0..7, ZERO dead NOPs!)
        bm0 = v_bf16_max_b(bm0, v_bf16_mov_dual_group_all_b(bm0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm4 = v_bf16_max_b(bm4, v_bf16_mov_dual_group_all_b(bm4, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm5 = v_bf16_max_b(bm5, v_bf16_mov_dual_group_all_b(bm5, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm6 = v_bf16_max_b(bm6, v_bf16_mov_dual_group_all_b(bm6, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));
        bm7 = v_bf16_max_b(bm7, v_bf16_mov_dual_group_all_b(bm7, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0));

        bm0 = v_bf16_max_b(bm0, v_bf16_mov_dual_group_all_b(bm0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm4 = v_bf16_max_b(bm4, v_bf16_mov_dual_group_all_b(bm4, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm5 = v_bf16_max_b(bm5, v_bf16_mov_dual_group_all_b(bm5, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm6 = v_bf16_max_b(bm6, v_bf16_mov_dual_group_all_b(bm6, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));
        bm7 = v_bf16_max_b(bm7, v_bf16_mov_dual_group_all_b(bm7, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0));

        bm0 = v_bf16_max_b(bm0, v_bf16_mov_group_b(bm0, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm1 = v_bf16_max_b(bm1, v_bf16_mov_group_b(bm1, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm2 = v_bf16_max_b(bm2, v_bf16_mov_group_b(bm2, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm3 = v_bf16_max_b(bm3, v_bf16_mov_group_b(bm3, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm4 = v_bf16_max_b(bm4, v_bf16_mov_group_b(bm4, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm5 = v_bf16_max_b(bm5, v_bf16_mov_group_b(bm5, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm6 = v_bf16_max_b(bm6, v_bf16_mov_group_b(bm6, DM_ALL_MASK, DM_SWAP_GRP, 0));
        bm7 = v_bf16_max_b(bm7, v_bf16_mov_group_b(bm7, DM_ALL_MASK, DM_SWAP_GRP, 0));

        bfloat128 pkb0 = v_bf16_mov_dual_group_all_b(bm1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), bm0);
        bfloat128 pkb1 = v_bf16_mov_dual_group_all_b(bm5, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), bm4);
        pkb0 = v_bf16_mov_dual_group_all_b(bm2, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pkb0);
        pkb1 = v_bf16_mov_dual_group_all_b(bm6, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), pkb1);
        pkb0 = v_bf16_mov_dual_group_all_b(bm3, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pkb0);
        pkb1 = v_bf16_mov_dual_group_all_b(bm7, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), pkb1);

        const float64_pair_t pf0 = v_convert_bf16_to_f32_all_b(pkb0);
        const float64_pair_t pf1 = v_convert_bf16_to_f32_all_b(pkb1);
        float64 pm0 = v_f32_max_b(pf0.v1, pf0.v2);
        float64 pm1 = v_f32_max_b(pf1.v1, pf1.v2);
        pm0 = v_f32_max_b(pm0, v_f32_shuffle_b(pm0, sh4, 0, 0));
        pm1 = v_f32_max_b(pm1, v_f32_shuffle_b(pm1, sh4, 0, 0));
        pm0 = v_f32_max_b(pm0, v_f32_shuffle_b(pm0, sh2, 0, 0));
        pm1 = v_f32_max_b(pm1, v_f32_shuffle_b(pm1, sh2, 0, 0));
        pm0 = v_f32_max_b(pm0, v_f32_shuffle_b(pm0, sh1, 0, 0));
        pm1 = v_f32_max_b(pm1, v_f32_shuffle_b(pm1, sh1, 0, 0));

        const float64 mh1 = v_f32_mov_dual_group_all_b(pm0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
        const float64 mh2 = v_f32_mov_dual_group_all_b(pm0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
        const float64 mh3 = v_f32_mov_dual_group_all_b(pm0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
        const float64 mh5 = v_f32_mov_dual_group_all_b(pm1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
        const float64 mh6 = v_f32_mov_dual_group_all_b(pm1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
        const float64 mh7 = v_f32_mov_dual_group_all_b(pm1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
        const float64 p01 = v_f32_sel_eq_i32_b(lid64, 1, mh1, pm0);
        const float64 p23 = v_f32_sel_eq_i32_b(lid64, 3, mh3, mh2);
        const float64 p45 = v_f32_sel_eq_i32_b(lid64, 5, mh5, pm1);
        const float64 p67 = v_f32_sel_eq_i32_b(lid64, 7, mh7, mh6);
        const float64 m03 = v_f32_sel_less_i32_b(lid64, 2, p01, p23);
        const float64 m47 = v_f32_sel_less_i32_b(lid64, 6, p45, p67);
        const float64 mt_v = v_f32_max_b(v_f32_sel_less_i32_b(lid64, 4, m03, m47), neg_m);

        // Single-Vector 8-Head ml update + ONE EXP2_DEG4_1 for ALL 8 heads!
        float64 mn_v   = mt_v;
        float64 lp_v   = z0;
        float64 al_v   = z0;
        float64 ml_old = z0;
        if (is_sm_first == 0) {
            ml_old = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, out1, SW_L0CS);
            mn_v   = v_f32_max_b(ml_old, mt_v);
        }
        vlm8_mn[0] = mn_v;
        {
            const float64 b0 = v_broadcast_element_f32(mn_v, 0);
            const float64 b1 = v_broadcast_element_f32(mn_v, 1);
            const float64 b2 = v_broadcast_element_f32(mn_v, 2);
            const float64 b3 = v_broadcast_element_f32(mn_v, 3);
            const float64 b4 = v_broadcast_element_f32(mn_v, 4);
            const float64 b5 = v_broadcast_element_f32(mn_v, 5);
            const float64 b6 = v_broadcast_element_f32(mn_v, 6);
            const float64 b7 = v_broadcast_element_f32(mn_v, 7);
            vlm8_mbf[0] = v_convert_f32_to_bf16_all_b((float128){b0, b0});
            vlm8_mbf[1] = v_convert_f32_to_bf16_all_b((float128){b1, b1});
            vlm8_mbf[2] = v_convert_f32_to_bf16_all_b((float128){b2, b2});
            vlm8_mbf[3] = v_convert_f32_to_bf16_all_b((float128){b3, b3});
            vlm8_mbf[4] = v_convert_f32_to_bf16_all_b((float128){b4, b4});
            vlm8_mbf[5] = v_convert_f32_to_bf16_all_b((float128){b5, b5});
            vlm8_mbf[6] = v_convert_f32_to_bf16_all_b((float128){b6, b6});
            vlm8_mbf[7] = v_convert_f32_to_bf16_all_b((float128){b7, b7});
        }
        if (is_sm_first == 0) {
            Q5P8_EXP2_DEG4_1((ml_old - mn_v) * kl_scale, al_v);
            lp_v = ml_old * v_f32_mov_group_b(al_v, DM_ALL_MASK, DM_SWAP_GRP, 0);
        }
        vlm8_mn[1] = lp_v;
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, al_v);

        // 8-Head Online BF16 Exp2 + Sum + Store (shared nz_v[i], zero VRF spills!)
        bfloat128 sp0 = z_bf, sp1 = z_bf, sp2 = z_bf, sp3 = z_bf;
        bfloat128 sp4 = z_bf, sp5 = z_bf, sp6 = z_bf, sp7 = z_bf;
#pragma nounroll
        for (int i = 0; i < n_nz; ++i) {
            const int col = nz_v[i];
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            cr4[0] = col; cr5[0] = col; cr6[0] = col; cr7[0] = col;
            bfloat128 p0, p1, p2, p3;
            Q5P8_EXP2_BF16_4(vlm8_bf[0][i], vlm8_bf[1][i], vlm8_bf[2][i], vlm8_bf[3][i],
                             vlm8_mbf[0], vlm8_mbf[1], vlm8_mbf[2], vlm8_mbf[3], p0, p1, p2, p3);
            sp0 = v_bf16_add_b(sp0, p0); sp1 = v_bf16_add_b(sp1, p1);
            sp2 = v_bf16_add_b(sp2, p2); sp3 = v_bf16_add_b(sp3, p3);
            v_bf16_st_tnsr(cr0, out0, p0); v_bf16_st_tnsr(cr1, out0, p1);
            v_bf16_st_tnsr(cr2, out0, p2); v_bf16_st_tnsr(cr3, out0, p3);

            bfloat128 p4, p5, p6, p7;
            Q5P8_EXP2_BF16_4(vlm8_bf[4][i], vlm8_bf[5][i], vlm8_bf[6][i], vlm8_bf[7][i],
                             vlm8_mbf[4], vlm8_mbf[5], vlm8_mbf[6], vlm8_mbf[7], p4, p5, p6, p7);
            sp4 = v_bf16_add_b(sp4, p4); sp5 = v_bf16_add_b(sp5, p5);
            sp6 = v_bf16_add_b(sp6, p6); sp7 = v_bf16_add_b(sp7, p7);
            v_bf16_st_tnsr(cr4, out0, p4); v_bf16_st_tnsr(cr5, out0, p5);
            v_bf16_st_tnsr(cr6, out0, p6); v_bf16_st_tnsr(cr7, out0, p7);
        }

        // 8-Head Interleaved Sum Reduction -> Packed Lanes 8..15 (ZERO dead NOPs!)
        const float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(sp0);
        const float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(sp1);
        const float64_pair_t sf2 = v_convert_bf16_to_f32_all_b(sp2);
        const float64_pair_t sf3 = v_convert_bf16_to_f32_all_b(sp3);
        const float64_pair_t sf4 = v_convert_bf16_to_f32_all_b(sp4);
        const float64_pair_t sf5 = v_convert_bf16_to_f32_all_b(sp5);
        const float64_pair_t sf6 = v_convert_bf16_to_f32_all_b(sp6);
        const float64_pair_t sf7 = v_convert_bf16_to_f32_all_b(sp7);
        float64 a0 = sf0.v1 + sf0.v2, a1 = sf1.v1 + sf1.v2, a2 = sf2.v1 + sf2.v2, a3 = sf3.v1 + sf3.v2;
        float64 a4 = sf4.v1 + sf4.v2, a5 = sf5.v1 + sf5.v2, a6 = sf6.v1 + sf6.v2, a7 = sf7.v1 + sf7.v2;

        a0 += v_f32_mov_dual_group_all_b(a0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a1 += v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a2 += v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a3 += v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a4 += v_f32_mov_dual_group_all_b(a4, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a5 += v_f32_mov_dual_group_all_b(a5, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a6 += v_f32_mov_dual_group_all_b(a6, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
        a7 += v_f32_mov_dual_group_all_b(a7, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);

        a0 += v_f32_mov_dual_group_all_b(a0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a1 += v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a2 += v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a3 += v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a4 += v_f32_mov_dual_group_all_b(a4, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a5 += v_f32_mov_dual_group_all_b(a5, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a6 += v_f32_mov_dual_group_all_b(a6, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
        a7 += v_f32_mov_dual_group_all_b(a7, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);

        a0 += v_f32_mov_group_b(a0, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a1 += v_f32_mov_group_b(a1, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a2 += v_f32_mov_group_b(a2, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a3 += v_f32_mov_group_b(a3, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a4 += v_f32_mov_group_b(a4, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a5 += v_f32_mov_group_b(a5, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a6 += v_f32_mov_group_b(a6, DM_ALL_MASK, DM_SWAP_GRP, 0);
        a7 += v_f32_mov_group_b(a7, DM_ALL_MASK, DM_SWAP_GRP, 0);

        float64 ps0 = v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), a0);
        float64 ps1 = v_f32_mov_dual_group_all_b(a5, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), a4);
        ps0 = v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), ps0);
        ps1 = v_f32_mov_dual_group_all_b(a6, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), ps1);
        ps0 = v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), ps0);
        ps1 = v_f32_mov_dual_group_all_b(a7, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), ps1);
        ps0 += v_f32_shuffle_b(ps0, sh4, 0, 0); ps1 += v_f32_shuffle_b(ps1, sh4, 0, 0);
        ps0 += v_f32_shuffle_b(ps0, sh2, 0, 0); ps1 += v_f32_shuffle_b(ps1, sh2, 0, 0);
        ps0 += v_f32_shuffle_b(ps0, sh1, 0, 0); ps1 += v_f32_shuffle_b(ps1, sh1, 0, 0);

        const float64 sh1_ = v_f32_mov_dual_group_all_b(ps0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
        const float64 sh2_ = v_f32_mov_dual_group_all_b(ps0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
        const float64 sh3_ = v_f32_mov_dual_group_all_b(ps0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
        const float64 sh5_ = v_f32_mov_dual_group_all_b(ps1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, 0);
        const float64 sh6_ = v_f32_mov_dual_group_all_b(ps1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, 0);
        const float64 sh7_ = v_f32_mov_dual_group_all_b(ps1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, 0);
        const float64 q01 = v_f32_sel_eq_i32_b(lid64, 1, sh1_, ps0);
        const float64 q23 = v_f32_sel_eq_i32_b(lid64, 3, sh3_, sh2_);
        const float64 q45 = v_f32_sel_eq_i32_b(lid64, 5, sh5_, ps1);
        const float64 q67 = v_f32_sel_eq_i32_b(lid64, 7, sh7_, sh6_);
        const float64 s07 = v_f32_sel_less_i32_b(lid64, 4,
                                v_f32_sel_less_i32_b(lid64, 2, q01, q23),
                                v_f32_sel_less_i32_b(lid64, 6, q45, q67));
        const float64 rs_v = v_f32_mov_group_b(s07, DM_ALL_MASK, DM_SWAP_GRP, 0);
        const float64 nl_v = vlm8_mn[1] + rs_v;
        const float64 ml_pack = v_f32_sel_less_i32_b(lid64, 8, vlm8_mn[0], nl_v);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_pack);
    }
}

// =============================================================================
// OP 4: qsa500k_pf_step8_epi — Wave 5 8-Head Final PV Accum + Normalize + Sigmoid Gate + HBM Store
//   Tensors (7 — ZERO softmax/LUT32/mask bloat -> <= 8 KiB .text!):
//     in0  s_q_meta      [Rq_pad, 5] I32       (SRAM; y=1: q_orig)
//     in1  s_pv          [256, rows, 2] F32    (SRAM)
//     in2  s_alpha_pv    [64, 2*Rq] F32        (SRAM; lanes 0..7 = alpha[0..7])
//     in3  s_ml          [64, 2*Rq] F32        (SRAM; lanes 8..15 = l[0..7])
//     in4  d_gate        [4096, R_tot] BF16    (HBM)
//     out0 s_oacc        [256, rows, 2] F32    (SRAM — or s_pv[0] for zero-oacc 2-tile epi!)
//     out1 d_out         [4096, R_tot] BF16    (HBM)
//   SRFs (1):
//     S0 int flags (8=is_pv_first, 64=skip_gate)
// =============================================================================
#else

__local__ float64 vlm8e_al[8]; // 2 KiB
__local__ float64 vlm8e_lp[8]; // 2 KiB (total VLM = 4 KiB << 80 KiB, small_vlm = 0!)

#define Q5P8_SIGMOID_X2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                          \
    const float64 knle_ = (float64)(-1.4426950408889634f);                                              \
    const float128 c0_  = {v_f32_min_b(v_f32_max_b((X0).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X0).v2, -87.0f), 87.0f)};                           \
    const float128 c1_  = {v_f32_min_b(v_f32_max_b((X1).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X1).v2, -87.0f), 87.0f)};                           \
    const float128 c2_  = {v_f32_min_b(v_f32_max_b((X2).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X2).v2, -87.0f), 87.0f)};                           \
    const float128 c3_  = {v_f32_min_b(v_f32_max_b((X3).v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b((X3).v2, -87.0f), 87.0f)};                           \
    const float128 t0_  = v_f32_madd_x2_vvsv_b(c0_, knle_, 127.0f, knle_, 0);                           \
    const float128 t1_  = v_f32_madd_x2_vvsv_b(c1_, knle_, 127.0f, knle_, 0);                           \
    const float128 t2_  = v_f32_madd_x2_vvsv_b(c2_, knle_, 127.0f, knle_, 0);                           \
    const float128 t3_  = v_f32_madd_x2_vvsv_b(c3_, knle_, 127.0f, knle_, 0);                           \
    const float128 r0_  = v_f32_add_x2_b(t0_, magic_v, magic_v);                                        \
    const float128 r1_  = v_f32_add_x2_b(t1_, magic_v, magic_v);                                        \
    const float128 r2_  = v_f32_add_x2_b(t2_, magic_v, magic_v);                                        \
    const float128 r3_  = v_f32_add_x2_b(t3_, magic_v, magic_v);                                        \
    const float128 nf0_ = v_f32_sub_x2_b(r0_, magic_v, magic_v);                                        \
    const float128 nf1_ = v_f32_sub_x2_b(r1_, magic_v, magic_v);                                        \
    const float128 nf2_ = v_f32_sub_x2_b(r2_, magic_v, magic_v);                                        \
    const float128 nf3_ = v_f32_sub_x2_b(r3_, magic_v, magic_v);                                        \
    const float128 fr0_ = v_f32_sub_x2_b(t0_, nf0_.v1, nf0_.v2);                                        \
    const float128 fr1_ = v_f32_sub_x2_b(t1_, nf1_.v1, nf1_.v2);                                        \
    const float128 fr2_ = v_f32_sub_x2_b(t2_, nf2_.v1, nf2_.v2);                                        \
    const float128 fr3_ = v_f32_sub_x2_b(t3_, nf3_.v1, nf3_.v2);                                        \
    float128 p0_ = v_f32_madd_x2_vvsv_b(fr0_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p1_ = v_f32_madd_x2_vvsv_b(fr1_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p2_ = v_f32_madd_x2_vvsv_b(fr2_, c2_v, 0.7034453f, c2_v, 0);                               \
    float128 p3_ = v_f32_madd_x2_vvsv_b(fr3_, c2_v, 0.7034453f, c2_v, 0);                               \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, fr0_.v1, 1.00044307f, fr0_.v2, 0);                                  \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, fr1_.v1, 1.00044307f, fr1_.v2, 0);                                  \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, fr2_.v1, 1.00044307f, fr2_.v2, 0);                                  \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, fr3_.v1, 1.00044307f, fr3_.v2, 0);                                  \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, as_float64(as_int64(r0_.v1) << 23), 1.0f, as_float64(as_int64(r0_.v2) << 23), 0); \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, as_float64(as_int64(r1_.v1) << 23), 1.0f, as_float64(as_int64(r1_.v2) << 23), 0); \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, as_float64(as_int64(r2_.v1) << 23), 1.0f, as_float64(as_int64(r2_.v2) << 23), 0); \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, as_float64(as_int64(r3_.v1) << 23), 1.0f, as_float64(as_int64(r3_.v2) << 23), 0); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    float128 q0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                             \
    float128 q1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                             \
    float128 q2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                             \
    float128 q3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                             \
    e0_ = v_f32_mul_x2_b(e0_, q0_.v1, q0_.v2); e1_ = v_f32_mul_x2_b(e1_, q1_.v1, q1_.v2);               \
    e2_ = v_f32_mul_x2_b(e2_, q2_.v1, q2_.v2); e3_ = v_f32_mul_x2_b(e3_, q3_.v1, q3_.v2);               \
    q0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                      \
    q1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                      \
    q2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                      \
    q3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                      \
    (O0) = v_f32_mul_x2_b(e0_, q0_.v1, q0_.v2); (O1) = v_f32_mul_x2_b(e1_, q1_.v1, q1_.v2);             \
    (O2) = v_f32_mul_x2_b(e2_, q2_.v1, q2_.v2); (O3) = v_f32_mul_x2_b(e3_, q3_.v1, q3_.v2);             \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4,
    tensor out0, tensor out1,
    int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const float64 magic_v = (float64)12582912.0f;
    const float64 c2_v    = (float64)0.23842697f;

    int cached_q_qo = -1;
    int cached_qo   = -1;

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int q_idx = g >> 1;
        const int kvg   = g & 1;
        const int r0    = q_idx << 3;

        if (q_idx != cached_q_qo) {
            cached_qo   = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 1, 0, 0, 0}, in0));
            cached_q_qo = q_idx;
        }
        const int q_out_row = cached_qo;
        if (q_out_row < 0) continue;

        const float64 ml_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, in3, SW_L0CS);
        const float64 l_lo = v_f32_mov_group_b(ml_v, DM_ALL_MASK, DM_SWAP_GRP, 0);
        const float64 il_v = dm_rcp_2nr(v_f32_max_b(l_lo, 1.0e-30f));
        vlm8e_lp[0] = v_broadcast_element_f32(il_v, 0);
        vlm8e_lp[1] = v_broadcast_element_f32(il_v, 1);
        vlm8e_lp[2] = v_broadcast_element_f32(il_v, 2);
        vlm8e_lp[3] = v_broadcast_element_f32(il_v, 3);
        vlm8e_lp[4] = v_broadcast_element_f32(il_v, 4);
        vlm8e_lp[5] = v_broadcast_element_f32(il_v, 5);
        vlm8e_lp[6] = v_broadcast_element_f32(il_v, 6);
        vlm8e_lp[7] = v_broadcast_element_f32(il_v, 7);

        const int pv_acc_en = ((flags & 8) == 0);
        if (pv_acc_en) {
            const float64 alp_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, in2, SW_L0CS);
            vlm8e_al[0] = v_broadcast_element_f32(alp_v, 0);
            vlm8e_al[1] = v_broadcast_element_f32(alp_v, 1);
            vlm8e_al[2] = v_broadcast_element_f32(alp_v, 2);
            vlm8e_al[3] = v_broadcast_element_f32(alp_v, 3);
            vlm8e_al[4] = v_broadcast_element_f32(alp_v, 4);
            vlm8e_al[5] = v_broadcast_element_f32(alp_v, 5);
            vlm8e_al[6] = v_broadcast_element_f32(alp_v, 6);
            vlm8e_al[7] = v_broadcast_element_f32(alp_v, 7);
        }
        const int ca_base = (g << 11) & 2048;

        int5 ca0 = {0,   r0, kvg, 0, 0}, ca1 = {64,  r0, kvg, 0, 0};
        int5 ca2 = {128, r0, kvg, 0, 0}, ca3 = {192, r0, kvg, 0, 0};
        int5 cb0 = {0,   r0, kvg, 0, 0}, cb1 = {64,  r0, kvg, 0, 0};
        int5 cb2 = {128, r0, kvg, 0, 0}, cb3 = {192, r0, kvg, 0, 0};
        int5 cg0 = {0, q_out_row, 0, 0, 0}, cg1 = {0, q_out_row, 0, 0, 0};
        int5 cg2 = {0, q_out_row, 0, 0, 0}, cg3 = {0, q_out_row, 0, 0, 0};

#pragma nounroll
        for (int hp = 0; hp < 4; ++hp) {
            const int h  = hp << 1;
            const int ra = r0 + h, rb = ra + 1;
            ca0[1] = ra; ca1[1] = ra; ca2[1] = ra; ca3[1] = ra;
            cb0[1] = rb; cb1[1] = rb; cb2[1] = rb; cb3[1] = rb;
            float128 a01 = {v_f32_ld_tnsr_b(ca0, in1, SW_L0CS), v_f32_ld_tnsr_b(ca1, in1, SW_L0CS)};
            float128 a23 = {v_f32_ld_tnsr_b(ca2, in1, SW_L0CS), v_f32_ld_tnsr_b(ca3, in1, SW_L0CS)};
            float128 b01 = {v_f32_ld_tnsr_b(cb0, in1, SW_L0CS), v_f32_ld_tnsr_b(cb1, in1, SW_L0CS)};
            float128 b23 = {v_f32_ld_tnsr_b(cb2, in1, SW_L0CS), v_f32_ld_tnsr_b(cb3, in1, SW_L0CS)};
            if (pv_acc_en) {
                const float64 ala = vlm8e_al[h + 0], alb = vlm8e_al[h + 1];
                const float128 pa01 = {v_f32_ld_tnsr_b(ca0, out0, SW_L0CS), v_f32_ld_tnsr_b(ca1, out0, SW_L0CS)};
                const float128 pa23 = {v_f32_ld_tnsr_b(ca2, out0, SW_L0CS), v_f32_ld_tnsr_b(ca3, out0, SW_L0CS)};
                const float128 pb01 = {v_f32_ld_tnsr_b(cb0, out0, SW_L0CS), v_f32_ld_tnsr_b(cb1, out0, SW_L0CS)};
                const float128 pb23 = {v_f32_ld_tnsr_b(cb2, out0, SW_L0CS), v_f32_ld_tnsr_b(cb3, out0, SW_L0CS)};
                a01 = v_f32_mac_x2_b(pa01, ala, ala, a01, 0);
                a23 = v_f32_mac_x2_b(pa23, ala, ala, a23, 0);
                b01 = v_f32_mac_x2_b(pb01, alb, alb, b01, 0);
                b23 = v_f32_mac_x2_b(pb23, alb, alb, b23, 0);
            }
            const float64 ila = vlm8e_lp[h + 0], ilb = vlm8e_lp[h + 1];
            a01 = v_f32_mul_x2_b(a01, ila, ila);
            a23 = v_f32_mul_x2_b(a23, ila, ila);
            b01 = v_f32_mul_x2_b(b01, ilb, ilb);
            b23 = v_f32_mul_x2_b(b23, ilb, ilb);

            const int ca = ca_base + (hp << 9);
            cg0[0] = ca; cg1[0] = ca + 128; cg2[0] = ca + 256; cg3[0] = ca + 384;
            if ((flags & 64) == 0) {
                const float128 ga0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cg0, in4, SW_L0CS), SW_LINEAR);
                const float128 ga1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cg1, in4, SW_L0CS), SW_LINEAR);
                const float128 gb0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cg2, in4, SW_L0CS), SW_LINEAR);
                const float128 gb1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cg3, in4, SW_L0CS), SW_LINEAR);
                float128 s0_, s1_, s2_, s3_;
                Q5P8_SIGMOID_X2_4(ga0, ga1, gb0, gb1, s0_, s1_, s2_, s3_);
                a01 = v_f32_mul_x2_b(a01, s0_.v1, s0_.v2);
                a23 = v_f32_mul_x2_b(a23, s1_.v1, s1_.v2);
                b01 = v_f32_mul_x2_b(b01, s2_.v1, s2_.v2);
                b23 = v_f32_mul_x2_b(b23, s3_.v1, s3_.v2);
            }
            bfloat128 oal, oah, obl, obh;
            DM_F32_QUAD_TO_BF16_LINEAR(a01.v1, a01.v2, a23.v1, a23.v2, b01.v1, b01.v2, b23.v1, b23.v2, oal, oah, obl, obh);
            v_bf16_st_tnsr(cg0, out1, oal);
            v_bf16_st_tnsr(cg1, out1, oah);
            v_bf16_st_tnsr(cg2, out1, obl);
            v_bf16_st_tnsr(cg3, out1, obh);
        }
    }
}
#endif
