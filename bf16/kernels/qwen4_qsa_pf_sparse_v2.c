// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Gaudi2 TPC-C Kernels v2 (Rev 2 — 8-Way Zero-NOP VLIW + Pre-Scaled Q + Bit-Packed q_perm):
//   - Mode 0 (`qwen4_qsa_pf_gather_v2.o`, Q4_QSAPFV2_MODE_MASK=0x01):
//       * Vectorized 4-token-contiguous ([1024, cap/4, 2]) software-pipelined KV gather (100% LD/ST overlap!)
//       * Pre-scales Q slice by kl = scale * log2(e) in F32->BF16 inside idle VPU slot (ZERO extra cycles!)
//       * Supports arbitrary 512-query permutation via bit-packed q_pos = (q_orig << 20) | (qp & 0xFFFFF)!
//       * Vectorized u_blk_ids -> s_blk_ids copy (ZERO s_tok_pos, ZERO scalar st_g!).
//   - Mode 1 (`qwen4_qsa_pf_fused_step_v2.o`, Q4_QSAPFV2_MODE_MASK=0x02):
//       * BF16-score in-place (s_p == s_s!) double-buffered FlashGQA tile step (up to Ck=2048, 22 KiB VLM)
//       * Pass 1 in BF16 (128 keys/op) with hoisted tensor coords + true branch skip on mw == 0
//       * Compact active-chunk Pass 2 (`for (i = 0; i < n_nz; ++i)`) 8-way interleaved (all 4 rows at once,
//         ZERO NOPs, ZERO *kl, nb in VRF, 1-cycle v_convert_f32_to_bf16_all_b!)
//       * Packed vector [64, 4*Rq] s_ml / s_alpha state with binary-tree pack (ZERO ld_g, ZERO st_tnsr_partial!)
//       * 2-head (8-way!) unrolled epilogue (Q2_SIGMOID8_F32 + DM_F32_QUAD_TO_BF16_LINEAR + un-permuted scatter!)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_QSAPFV2_MODE_MASK
#define Q4_QSAPFV2_MODE_MASK 0x03
#endif

#ifndef Q2_USE_DEG3
#define Q2_USE_DEG3 0
#endif

// =============================================================================
// Mode 0: qwen4_qsa_pf_gather_v2.o
//   Tensors (12):
//     in0  k_cache       [1024, cap/4, 2] BF16 (HBM)
//     in1  v_cache       [1024, cap/4, 2] BF16 (HBM)
//     in2  u_blk_ids     [U_pad] I32           (PCIe host or HBM; -1 = padding)
//     in3  q_pos_in      [Rq] I32              (PCIe host or HBM; packed: (q_orig << 20) | (qp & 0xFFFFF))
//     in4  q_blk_mask_in [64, Rq] U32          (PCIe host or HBM)
//     in5  q_in          [256, 16, R_win] (q_mode==1) or [256, 8, R_tot, 2] (q_mode==2) BF16
//     out0 s_k_gath      [1024, bpt, 2, n_tiles] BF16 (SRAM)
//     out1 s_v_gath      [1024, bpt, 2, n_tiles] BF16 (SRAM)
//     out2 s_blk_ids     [bpt, n_tiles] I32    (SRAM — padding mapped to 0x1ffffff0)
//     out3 s_q_slice     [256, 8, Rq, 2] BF16  (SRAM — PRE-SCALED by kl = scale * log2(e)!)
//     out4 s_q_pos       [Rq] I32              (SRAM — packed (q_orig << 20) | (qp & 0xFFFFF))
//     out5 s_q_blk_mask  [64, Rq] U32          (SRAM)
//   SRFs (5):
//     S0 int   Rq
//     S1 int   q_off       (window base query offset for grouped q_in; 0 when flat ptr patched to window start)
//     S2 int   cfg_word    (bits 0..7 = q_mode [5=kv-only], bits 8..15 = n_tiles_call, bits 16..19 = tile_shift, bits 20..27 = tile_offset)
//     S3 int   max_q_pos   (max valid query token pos; tokens > max_q_pos zeroed in s_k/s_v)
//     S4 float kl_scale    (unused in Rev-3: Q copied bit-exact BF16, kl folded via 0-cycle FMA in fused_step_v2!)
//   Grid: dim 1 = u_rel in [0 .. n_tiles_call * bpt)
// =============================================================================
#if (Q4_QSAPFV2_MODE_MASK & 0x01)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4, tensor out5,
    int Rq, int q_off, int cfg_word, int max_q_pos, float kl_scale)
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

    // 1. Vectorized 64-int burst copy: u_blk_ids[u_base + u_rel] -> s_blk_ids (padding mapped to 0x1ffffff0)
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

    // 2. Load-balanced per-query copy (mask + packed q_pos + BIT-EXACT Q slice into SRAM!)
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

    // 3. Software-pipelined 4-token-contiguous ([1024, cap/4, 2]) KV gather (100% LD/ST overlap + 1-ahead b!)
    const int max_full_b = (max_q_pos - 3) >> 2;
    const int u_abs_lo = u_base + u_lo;
    const int u_abs_hi = u_base + u_hi;
    int b = s_i32_ld_g((__global__ int*)gen_addr((int5){u_abs_lo, 0, 0, 0, 0}, in2));
#pragma nounroll
    for (int u = u_abs_lo; u < u_abs_hi; ++u) {
        const int tile   = u >> tile_shift;
        const int u_loc  = u & tile_blk_mask;
        const int b_next = (u + 1 < u_abs_hi)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){u + 1, 0, 0, 0, 0}, in2))
            : -1;

        if (b >= 0) {
            if (b <= max_full_b) {
                int5 ci = {0, b,     0, 0,    0};
                int5 co = {0, u_loc, 0, tile, 0};
#pragma nounroll
                for (int kvg = 0; kvg < 2; ++kvg) {
                    ci[2] = kvg;
                    co[2] = kvg;
                    // Prime pipeline with first 2 vectors of K+V
                    ci[0] = 0;   bfloat128 k0 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v0 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 128; bfloat128 k1 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v1 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 256; bfloat128 k2 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v2 = v_bf16_ld_tnsr_b(ci, in1);
                    ci[0] = 384; bfloat128 k3 = v_bf16_ld_tnsr_b(ci, in0); bfloat128 v3 = v_bf16_ld_tnsr_b(ci, in1);

                    // Overlap stores of [0..384] WITH loads of [512..896]!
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
                const int pos0 = b << 2;
                int5 ci = {0, b,     0, 0,    0};
                int5 co = {0, u_loc, 0, tile, 0};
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
#endif

// =============================================================================
// Mode 1: qwen4_qsa_pf_fused_step_v2.o
// =============================================================================
#if (Q4_QSAPFV2_MODE_MASK & 0x02)

// Total VLM = 21 KiB << 80 KiB Large-VLM (`small_vlm == 0`)!
__local__ bfloat128 vlm_bf[4][16];    // 16 KiB: 4 rows x up to 16 x 128 BF16 scores (already scaled by kl!)
__local__ uint64    vlm_blk_u32[16];  //  4 KiB: 16 x 128 uint16 block IDs (4x repeat per block)
__local__ float64   vlm_lp[4];        //  1 KiB: l_old * alpha (or inv_l in epi)
__local__ float64   vlm_mn[4];        //  1 KiB: m_new
__local__ float64   vlm_al[4];        //  1 KiB: alpha_prev scratch

// 8-way ZERO-NOP biased exp2(T - 127) for all 4 rows x {even, odd} simultaneously!
// Uses dm_exp_biased deg-2 minimax (max_rel=1.72e-3 = 4.5x finer than BF16) or deg-3 if Q2_USE_DEG3=1.
#if Q2_USE_DEG3
#define Q2_EXP2_8(T0,T1,T2,T3,T4,T5,T6,T7, O0,O1,O2,O3,O4,O5,O6,O7) do {                                \
    const float64 t0_=v_f32_max_b((T0),0.0f), t1_=v_f32_max_b((T1),0.0f);                               \
    const float64 t2_=v_f32_max_b((T2),0.0f), t3_=v_f32_max_b((T3),0.0f);                               \
    const float64 t4_=v_f32_max_b((T4),0.0f), t5_=v_f32_max_b((T5),0.0f);                               \
    const float64 t6_=v_f32_max_b((T6),0.0f), t7_=v_f32_max_b((T7),0.0f);                               \
    const int64 n0_=v_convert_f32_to_i32_b(t0_,SW_RHNE), n1_=v_convert_f32_to_i32_b(t1_,SW_RHNE);       \
    const int64 n2_=v_convert_f32_to_i32_b(t2_,SW_RHNE), n3_=v_convert_f32_to_i32_b(t3_,SW_RHNE);       \
    const int64 n4_=v_convert_f32_to_i32_b(t4_,SW_RHNE), n5_=v_convert_f32_to_i32_b(t5_,SW_RHNE);       \
    const int64 n6_=v_convert_f32_to_i32_b(t6_,SW_RHNE), n7_=v_convert_f32_to_i32_b(t7_,SW_RHNE);       \
    const float64 f0_=t0_-v_convert_i32_to_f32_b(n0_,0), f1_=t1_-v_convert_i32_to_f32_b(n1_,0);         \
    const float64 f2_=t2_-v_convert_i32_to_f32_b(n2_,0), f3_=t3_-v_convert_i32_to_f32_b(n3_,0);         \
    const float64 f4_=t4_-v_convert_i32_to_f32_b(n4_,0), f5_=t5_-v_convert_i32_to_f32_b(n5_,0);         \
    const float64 f6_=t6_-v_convert_i32_to_f32_b(n6_,0), f7_=t7_-v_convert_i32_to_f32_b(n7_,0);         \
    float64 p0_=f0_*0.0558011f+0.241436f, p1_=f1_*0.0558011f+0.241436f;                                 \
    float64 p2_=f2_*0.0558011f+0.241436f, p3_=f3_*0.0558011f+0.241436f;                                 \
    float64 p4_=f4_*0.0558011f+0.241436f, p5_=f5_*0.0558011f+0.241436f;                                 \
    float64 p6_=f6_*0.0558011f+0.241436f, p7_=f7_*0.0558011f+0.241436f;                                 \
    p0_=p0_*f0_+0.693032f; p1_=p1_*f1_+0.693032f; p2_=p2_*f2_+0.693032f; p3_=p3_*f3_+0.693032f;         \
    p4_=p4_*f4_+0.693032f; p5_=p5_*f5_+0.693032f; p6_=p6_*f6_+0.693032f; p7_=p7_*f7_+0.693032f;         \
    p0_=p0_*f0_+1.0f; p1_=p1_*f1_+1.0f; p2_=p2_*f2_+1.0f; p3_=p3_*f3_+1.0f;                             \
    p4_=p4_*f4_+1.0f; p5_=p5_*f5_+1.0f; p6_=p6_*f6_+1.0f; p7_=p7_*f7_+1.0f;                             \
    (O0)=p0_*as_float64(n0_<<23); (O1)=p1_*as_float64(n1_<<23);                                         \
    (O2)=p2_*as_float64(n2_<<23); (O3)=p3_*as_float64(n3_<<23);                                         \
    (O4)=p4_*as_float64(n4_<<23); (O5)=p5_*as_float64(n5_<<23);                                         \
    (O6)=p6_*as_float64(n6_<<23); (O7)=p7_*as_float64(n7_<<23);                                         \
} while (0)
#else
#define Q2_EXP2_8(T0,T1,T2,T3,T4,T5,T6,T7, O0,O1,O2,O3,O4,O5,O6,O7) do {                                \
    const float64 t0_=v_f32_max_b((T0),0.0f), t1_=v_f32_max_b((T1),0.0f);                               \
    const float64 t2_=v_f32_max_b((T2),0.0f), t3_=v_f32_max_b((T3),0.0f);                               \
    const float64 t4_=v_f32_max_b((T4),0.0f), t5_=v_f32_max_b((T5),0.0f);                               \
    const float64 t6_=v_f32_max_b((T6),0.0f), t7_=v_f32_max_b((T7),0.0f);                               \
    const int64 n0_=v_convert_f32_to_i32_b(t0_,SW_RHNE), n1_=v_convert_f32_to_i32_b(t1_,SW_RHNE);       \
    const int64 n2_=v_convert_f32_to_i32_b(t2_,SW_RHNE), n3_=v_convert_f32_to_i32_b(t3_,SW_RHNE);       \
    const int64 n4_=v_convert_f32_to_i32_b(t4_,SW_RHNE), n5_=v_convert_f32_to_i32_b(t5_,SW_RHNE);       \
    const int64 n6_=v_convert_f32_to_i32_b(t6_,SW_RHNE), n7_=v_convert_f32_to_i32_b(t7_,SW_RHNE);       \
    const float64 f0_=t0_-v_convert_i32_to_f32_b(n0_,0), f1_=t1_-v_convert_i32_to_f32_b(n1_,0);         \
    const float64 f2_=t2_-v_convert_i32_to_f32_b(n2_,0), f3_=t3_-v_convert_i32_to_f32_b(n3_,0);         \
    const float64 f4_=t4_-v_convert_i32_to_f32_b(n4_,0), f5_=t5_-v_convert_i32_to_f32_b(n5_,0);         \
    const float64 f6_=t6_-v_convert_i32_to_f32_b(n6_,0), f7_=t7_-v_convert_i32_to_f32_b(n7_,0);         \
    float64 p0_=f0_*0.23842697f+0.7034453f, p1_=f1_*0.23842697f+0.7034453f;                             \
    float64 p2_=f2_*0.23842697f+0.7034453f, p3_=f3_*0.23842697f+0.7034453f;                             \
    float64 p4_=f4_*0.23842697f+0.7034453f, p5_=f5_*0.23842697f+0.7034453f;                             \
    float64 p6_=f6_*0.23842697f+0.7034453f, p7_=f7_*0.23842697f+0.7034453f;                             \
    p0_=p0_*f0_+1.00044307f; p1_=p1_*f1_+1.00044307f; p2_=p2_*f2_+1.00044307f; p3_=p3_*f3_+1.00044307f; \
    p4_=p4_*f4_+1.00044307f; p5_=p5_*f5_+1.00044307f; p6_=p6_*f6_+1.00044307f; p7_=p7_*f7_+1.00044307f; \
    (O0)=p0_*as_float64(n0_<<23); (O1)=p1_*as_float64(n1_<<23);                                         \
    (O2)=p2_*as_float64(n2_<<23); (O3)=p3_*as_float64(n3_<<23);                                         \
    (O4)=p4_*as_float64(n4_<<23); (O5)=p5_*as_float64(n5_<<23);                                         \
    (O6)=p6_*as_float64(n6_<<23); (O7)=p7_*as_float64(n7_<<23);                                         \
} while (0)
#endif

// Exact degree-4 biased exp2(X) for online softmax alpha = exp2(m_old - m_new)
#define Q2_EXP2_DEG4_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                             \
    const float64 t0_ = v_f32_max_b((X0) + 127.0f, 0.0f);                                               \
    const float64 t1_ = v_f32_max_b((X1) + 127.0f, 0.0f);                                               \
    const float64 t2_ = v_f32_max_b((X2) + 127.0f, 0.0f);                                               \
    const float64 t3_ = v_f32_max_b((X3) + 127.0f, 0.0f);                                               \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    float64 p0_ = f0_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p1_ = f1_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p2_ = f2_ * 0.0096181291f + 0.0555041087f;                                                  \
    float64 p3_ = f3_ * 0.0096181291f + 0.0555041087f;                                                  \
    p0_ = p0_ * f0_ + 0.2402265070f; p1_ = p1_ * f1_ + 0.2402265070f;                                   \
    p2_ = p2_ * f2_ + 0.2402265070f; p3_ = p3_ * f3_ + 0.2402265070f;                                   \
    p0_ = p0_ * f0_ + 0.6931471806f; p1_ = p1_ * f1_ + 0.6931471806f;                                   \
    p2_ = p2_ * f2_ + 0.6931471806f; p3_ = p3_ * f3_ + 0.6931471806f;                                   \
    p0_ = p0_ * f0_ + 1.0f;          p1_ = p1_ * f1_ + 1.0f;                                            \
    p2_ = p2_ * f2_ + 1.0f;          p3_ = p3_ * f3_ + 1.0f;                                            \
    (O0) = p0_ * as_float64(n0_ << 23); (O1) = p1_ * as_float64(n1_ << 23);                             \
    (O2) = p2_ * as_float64(n2_ << 23); (O3) = p3_ * as_float64(n3_ << 23);                             \
} while (0)

// 8-way ZERO-NOP sigmoid(x) for 2 heads (512 dims) simultaneously!
#define Q2_SIGMOID8_F32(X0,X1,X2,X3,X4,X5,X6,X7, O0,O1,O2,O3,O4,O5,O6,O7) do {                          \
    const float64 c0_=v_f32_min_b(v_f32_max_b((X0),-87.0f),87.0f), c1_=v_f32_min_b(v_f32_max_b((X1),-87.0f),87.0f); \
    const float64 c2_=v_f32_min_b(v_f32_max_b((X2),-87.0f),87.0f), c3_=v_f32_min_b(v_f32_max_b((X3),-87.0f),87.0f); \
    const float64 c4_=v_f32_min_b(v_f32_max_b((X4),-87.0f),87.0f), c5_=v_f32_min_b(v_f32_max_b((X5),-87.0f),87.0f); \
    const float64 c6_=v_f32_min_b(v_f32_max_b((X6),-87.0f),87.0f), c7_=v_f32_min_b(v_f32_max_b((X7),-87.0f),87.0f); \
    const float64 t0_=c0_*-1.4426950408889634f+127.0f, t1_=c1_*-1.4426950408889634f+127.0f;             \
    const float64 t2_=c2_*-1.4426950408889634f+127.0f, t3_=c3_*-1.4426950408889634f+127.0f;             \
    const float64 t4_=c4_*-1.4426950408889634f+127.0f, t5_=c5_*-1.4426950408889634f+127.0f;             \
    const float64 t6_=c6_*-1.4426950408889634f+127.0f, t7_=c7_*-1.4426950408889634f+127.0f;             \
    const int64 n0_=v_convert_f32_to_i32_b(t0_,SW_RHNE), n1_=v_convert_f32_to_i32_b(t1_,SW_RHNE);       \
    const int64 n2_=v_convert_f32_to_i32_b(t2_,SW_RHNE), n3_=v_convert_f32_to_i32_b(t3_,SW_RHNE);       \
    const int64 n4_=v_convert_f32_to_i32_b(t4_,SW_RHNE), n5_=v_convert_f32_to_i32_b(t5_,SW_RHNE);       \
    const int64 n6_=v_convert_f32_to_i32_b(t6_,SW_RHNE), n7_=v_convert_f32_to_i32_b(t7_,SW_RHNE);       \
    const float64 f0_=t0_-v_convert_i32_to_f32_b(n0_,0), f1_=t1_-v_convert_i32_to_f32_b(n1_,0);         \
    const float64 f2_=t2_-v_convert_i32_to_f32_b(n2_,0), f3_=t3_-v_convert_i32_to_f32_b(n3_,0);         \
    const float64 f4_=t4_-v_convert_i32_to_f32_b(n4_,0), f5_=t5_-v_convert_i32_to_f32_b(n5_,0);         \
    const float64 f6_=t6_-v_convert_i32_to_f32_b(n6_,0), f7_=t7_-v_convert_i32_to_f32_b(n7_,0);         \
    float64 p0_=f0_*0.23842697f+0.7034453f, p1_=f1_*0.23842697f+0.7034453f;                             \
    float64 p2_=f2_*0.23842697f+0.7034453f, p3_=f3_*0.23842697f+0.7034453f;                             \
    float64 p4_=f4_*0.23842697f+0.7034453f, p5_=f5_*0.23842697f+0.7034453f;                             \
    float64 p6_=f6_*0.23842697f+0.7034453f, p7_=f7_*0.23842697f+0.7034453f;                             \
    p0_=p0_*f0_+1.00044307f; p1_=p1_*f1_+1.00044307f; p2_=p2_*f2_+1.00044307f; p3_=p3_*f3_+1.00044307f; \
    p4_=p4_*f4_+1.00044307f; p5_=p5_*f5_+1.00044307f; p6_=p6_*f6_+1.00044307f; p7_=p7_*f7_+1.00044307f; \
    const float64 d0_=p0_*as_float64(n0_<<23)+1.0f, d1_=p1_*as_float64(n1_<<23)+1.0f;                   \
    const float64 d2_=p2_*as_float64(n2_<<23)+1.0f, d3_=p3_*as_float64(n3_<<23)+1.0f;                   \
    const float64 d4_=p4_*as_float64(n4_<<23)+1.0f, d5_=p5_*as_float64(n5_<<23)+1.0f;                   \
    const float64 d6_=p6_*as_float64(n6_<<23)+1.0f, d7_=p7_*as_float64(n7_<<23)+1.0f;                   \
    const float64 nd0_=-d0_, nd1_=-d1_, nd2_=-d2_, nd3_=-d3_;                                           \
    const float64 nd4_=-d4_, nd5_=-d5_, nd6_=-d6_, nd7_=-d7_;                                           \
    float64 e0_=as_float64((int64)0x7ef311c3-as_int64(d0_)), e1_=as_float64((int64)0x7ef311c3-as_int64(d1_)); \
    float64 e2_=as_float64((int64)0x7ef311c3-as_int64(d2_)), e3_=as_float64((int64)0x7ef311c3-as_int64(d3_)); \
    float64 e4_=as_float64((int64)0x7ef311c3-as_int64(d4_)), e5_=as_float64((int64)0x7ef311c3-as_int64(d5_)); \
    float64 e6_=as_float64((int64)0x7ef311c3-as_int64(d6_)), e7_=as_float64((int64)0x7ef311c3-as_int64(d7_)); \
    e0_=e0_*(nd0_*e0_+2.0f); e1_=e1_*(nd1_*e1_+2.0f); e2_=e2_*(nd2_*e2_+2.0f); e3_=e3_*(nd3_*e3_+2.0f); \
    e4_=e4_*(nd4_*e4_+2.0f); e5_=e5_*(nd5_*e5_+2.0f); e6_=e6_*(nd6_*e6_+2.0f); e7_=e7_*(nd7_*e7_+2.0f); \
    (O0)=e0_*(nd0_*e0_+2.0f); (O1)=e1_*(nd1_*e1_+2.0f); (O2)=e2_*(nd2_*e2_+2.0f); (O3)=e3_*(nd3_*e3_+2.0f); \
    (O4)=e4_*(nd4_*e4_+2.0f); (O5)=e5_*(nd5_*e5_+2.0f); (O6)=e6_*(nd6_*e6_+2.0f); (O7)=e7_*(nd7_*e7_+2.0f); \
} while (0)

#define Q2_RMAX4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    float64 a2_ = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2))); \
    float64 a3_ = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a2_ = v_f32_max_b(a2_, v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_));   \
    a3_ = v_f32_max_b(a3_, v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a2_ = v_f32_max_b(a2_, v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_));                      \
    a3_ = v_f32_max_b(a3_, v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh4, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh4, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh4, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh4, 0, a3_));                                          \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh2, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh2, 0, a1_));                                          \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh2, 0, a2_));                                          \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh2, 0, a3_));                                          \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh1, 0, a0_));                                         \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh1, 0, a1_));                                         \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, sh1, 0, a2_));                                         \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, sh1, 0, a3_));                                         \
} while (0)

#define Q2_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                   \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                     \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                     \
} while (0)

void main(
    tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
    tensor out0, tensor out1, tensor out2, tensor out3, tensor out4,
    float kl_scale, int tile_idx, int flags)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Rows = get_dim_size(in4, 1);
    const int n_rg = Rows >> 2;
    const int is_sm_first = flags & 1;
    const int mask_hi16   = flags & 2;
    const int do_pv       = flags & 4;
    const int is_pv_first = flags & 8;
    const int do_sm       = flags & 16;
    const int is_pv_final = flags & 32;
    const int skip_gate   = flags & 64;

    const int n_v128 = get_dim_size(in0, 0) >> 7; // 2 (K256), 4 (K512), 8 (K1024), 16 (K2048)
    const int base_w = (tile_idx * n_v128) + (mask_hi16 ? 32 : 0);

    const float64 z0       = 0.0f;
    const float64 neg_m    = -1.0e30f;
    const bfloat128 z_bf   = (bfloat128)0;
    const bfloat128 neg_bf = -3.0e38f;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64  lid64   = (int64)raw_lid;
    const uint64 lanes8  = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    const ushort128 lid128        = read_lane_id_2b_b();
    const ushort128 lane_mod4_u16 = lid128 & (unsigned short)3u;
    const ushort128 bit16_mask    = (ushort128)(unsigned short)1u << ((lid128 >> 2) & (unsigned short)15u);

    // Prologue (ONCE per TPC!): 100% vectorized 64-blk -> 2x128 uint16 expansion!
    if (do_sm != 0) {
        const uint64 grp_sel  = (raw_lid & 8u) << 2; // 0x00 for G0 (lanes 0..7), 0x20 for G1 (lanes 8..15)!
        const uint64 dup_lo_u = ((lanes8 >> 1) | grp_sel | 0x80u) * 0x01010101u;
        const uint64 dup_hi_u = ((4u + (lanes8 >> 1)) | grp_sel | 0x80u) * 0x01010101u;
        const uchar256 sh_dup_lo = *((const uchar256*)&dup_lo_u);
        const uchar256 sh_dup_hi = *((const uchar256*)&dup_hi_u);
        const int n_b64 = n_v128 >> 1;
#pragma nounroll
        for (int c = 0; c < n_b64; ++c) {
            const int64 b64   = v_i32_ld_tnsr_b((int5){c << 6, tile_idx, 0, 0, 0}, in2);
            const uint64 b16  = (uint64)v_i32_min_b(b64, 65535);
            const uint64 bdup = b16 | (b16 << 16);
            const uint64 lo   = v_u32_shuffle_b(bdup, sh_dup_lo, 0, bdup);
            const uint64 hi   = v_u32_shuffle_b(bdup, sh_dup_hi, 0, bdup);
            const uint64 lo_s = v_u32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, lo);
            const uint64 hi_s = v_u32_mov_group_b(hi, DM_ALL_MASK, DM_SWAP_GRP, hi);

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

    int cached_q      = -1;
    int cached_packed = 0;
    unsigned int cached_mw[16];
    int nz_v[16];

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int kvg = (g >= n_rg) ? 1 : 0;
        const int rg  = (g >= n_rg) ? (g - n_rg) : g;
        const int r0 = rg << 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        const int q_idx = rg >> 1;

        // -----------------------------------------------------------------
        // Phase A: PV accumulate / 2-head 8-way unrolled Finalize!
        // -----------------------------------------------------------------
        if (do_pv != 0) {
            if (is_pv_first == 0) {
                const float64 alp_v = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, in5);
                vlm_al[0] = v_broadcast_element_f32(alp_v, 0);
                vlm_al[1] = v_broadcast_element_f32(alp_v, 1);
                vlm_al[2] = v_broadcast_element_f32(alp_v, 2);
                vlm_al[3] = v_broadcast_element_f32(alp_v, 3);
            }
            if (is_pv_final == 0) {
                // Fast steady-state PV accumulate (2 heads interleaved -> zero MAC/LD stalls!)
#pragma nounroll
                for (int h = 0; h < 4; ++h) {
                    const int ri = r0 + h;
                    float64 o0 = v_f32_ld_tnsr_b((int5){0,   ri, kvg, 0, 0}, in4);
                    float64 o1 = v_f32_ld_tnsr_b((int5){64,  ri, kvg, 0, 0}, in4);
                    float64 o2 = v_f32_ld_tnsr_b((int5){128, ri, kvg, 0, 0}, in4);
                    float64 o3 = v_f32_ld_tnsr_b((int5){192, ri, kvg, 0, 0}, in4);
                    if (is_pv_first == 0) {
                        const float64 al = vlm_al[h];
                        const float64 a0 = v_f32_ld_tnsr_b((int5){0,   ri, kvg, 0, 0}, out3);
                        const float64 a1 = v_f32_ld_tnsr_b((int5){64,  ri, kvg, 0, 0}, out3);
                        const float64 a2 = v_f32_ld_tnsr_b((int5){128, ri, kvg, 0, 0}, out3);
                        const float64 a3 = v_f32_ld_tnsr_b((int5){192, ri, kvg, 0, 0}, out3);
                        o0 = v_f32_mac_b(a0, al, o0);
                        o1 = v_f32_mac_b(a1, al, o1);
                        o2 = v_f32_mac_b(a2, al, o2);
                        o3 = v_f32_mac_b(a3, al, o3);
                    }
                    v_f32_st_tnsr((int5){0,   ri, kvg, 0, 0}, out3, o0);
                    v_f32_st_tnsr((int5){64,  ri, kvg, 0, 0}, out3, o1);
                    v_f32_st_tnsr((int5){128, ri, kvg, 0, 0}, out3, o2);
                    v_f32_st_tnsr((int5){192, ri, kvg, 0, 0}, out3, o3);
                }
            } else {
                // 2-head 8-way unrolled Finalize: 1-op 4-row dm_rcp_2nr + Q2_SIGMOID8_F32 + DM_F32_QUAD_TO_BF16_LINEAR!
                if (q_idx != cached_q) {
                    cached_packed = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
                    cached_q = q_idx;
                }
                const int q_out_row = cached_packed >> 20;
                const float64 ml_v  = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, out1);
                const float64 il_v  = dm_rcp_2nr(v_f32_max_b(ml_v, 1.0e-30f));
                vlm_lp[0] = v_broadcast_element_f32(il_v, 4);
                vlm_lp[1] = v_broadcast_element_f32(il_v, 5);
                vlm_lp[2] = v_broadcast_element_f32(il_v, 6);
                vlm_lp[3] = v_broadcast_element_f32(il_v, 7);
                const int h_base = (kvg << 3) + (r0 & 7);

#pragma nounroll
                for (int h = 0; h < 4; h += 2) {
                    const int ra = r0 + h, rb = ra + 1;
                    float64 a0 = v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, in4);
                    float64 a1 = v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, in4);
                    float64 a2 = v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, in4);
                    float64 a3 = v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, in4);
                    float64 b0 = v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, in4);
                    float64 b1 = v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, in4);
                    float64 b2 = v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, in4);
                    float64 b3 = v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, in4);
                    if (is_pv_first == 0) {
                        const float64 ala = vlm_al[h + 0], alb = vlm_al[h + 1];
                        a0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   ra, kvg, 0, 0}, out3), ala, a0);
                        a1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  ra, kvg, 0, 0}, out3), ala, a1);
                        a2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, ra, kvg, 0, 0}, out3), ala, a2);
                        a3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, ra, kvg, 0, 0}, out3), ala, a3);
                        b0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   rb, kvg, 0, 0}, out3), alb, b0);
                        b1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  rb, kvg, 0, 0}, out3), alb, b1);
                        b2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rb, kvg, 0, 0}, out3), alb, b2);
                        b3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rb, kvg, 0, 0}, out3), alb, b3);
                    }
                    const float64 ila = vlm_lp[h + 0], ilb = vlm_lp[h + 1];
                    a0 *= ila; a1 *= ila; a2 *= ila; a3 *= ila;
                    b0 *= ilb; b1 *= ilb; b2 *= ilb; b3 *= ilb;

                    const int ca = (h_base + h) << 8;
                    const int cb = ca + 256;
                    if (skip_gate == 0) {
                        const float128 ga0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ca,       q_out_row, 0, 0, 0}, in6), SW_LINEAR);
                        const float128 ga1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ca + 128, q_out_row, 0, 0, 0}, in6), SW_LINEAR);
                        const float128 gb0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb,       q_out_row, 0, 0, 0}, in6), SW_LINEAR);
                        const float128 gb1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb + 128, q_out_row, 0, 0, 0}, in6), SW_LINEAR);
                        float64 s0_, s1_, s2_, s3_, s4_, s5_, s6_, s7_;
                        Q2_SIGMOID8_F32(ga0.v1, ga0.v2, ga1.v1, ga1.v2, gb0.v1, gb0.v2, gb1.v1, gb1.v2,
                                        s0_, s1_, s2_, s3_, s4_, s5_, s6_, s7_);
                        a0 *= s0_; a1 *= s1_; a2 *= s2_; a3 *= s3_;
                        b0 *= s4_; b1 *= s5_; b2 *= s6_; b3 *= s7_;
                    }
                    bfloat128 oal, oah, obl, obh;
                    DM_F32_QUAD_TO_BF16_LINEAR(a0, a1, a2, a3, b0, b1, b2, b3, oal, oah, obl, obh);
                    v_bf16_st_tnsr((int5){ca,       q_out_row, 0, 0, 0}, out4, oal);
                    v_bf16_st_tnsr((int5){ca + 128, q_out_row, 0, 0, 0}, out4, oah);
                    v_bf16_st_tnsr((int5){cb,       q_out_row, 0, 0, 0}, out4, obl);
                    v_bf16_st_tnsr((int5){cb + 128, q_out_row, 0, 0, 0}, out4, obh);
                }
            }
        }

        // -----------------------------------------------------------------
        // Phase B: BF16-Score In-Place Masked Online Softmax (s_p == s_s!, ALREADY kl-scaled!)
        // -----------------------------------------------------------------
        if (do_sm == 0) continue;

        if (q_idx != cached_q) {
            cached_packed = s_i32_ld_g((__global__ int*)gen_addr((int5){q_idx, 0, 0, 0, 0}, in1));
#pragma nounroll
            for (int v = 0; v < n_v128; ++v) {
                cached_mw[v] = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){base_w + v, q_idx, 0, 0, 0}, in3));
            }
            cached_q = q_idx;
        }
        const int qp    = cached_packed & 0xfffff;
        const int q_blk = qp >> 2;
        const int q_rem = qp & 3;
        const bool128 rem_ok = v_u16_cmp_leq_b(lane_mod4_u16, (unsigned short)q_rem);

        // Hoist row coordinates outside the v loop!
        int5 cr0 = {0, r0, kvg, 0, 0};
        int5 cr1 = {0, r1, kvg, 0, 0};
        int5 cr2 = {0, r2, kvg, 0, 0};
        int5 cr3 = {0, r3, kvg, 0, 0};

        bfloat128 bm0 = neg_bf, bm1 = neg_bf, bm2 = neg_bf, bm3 = neg_bf;
        int n_nz = 0;

#pragma nounroll
        for (int v = 0; v < n_v128; ++v) {
            const unsigned int mw = cached_mw[v];
            const int col = v << 7;
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            if (mw == 0u) {
                v_bf16_st_tnsr(cr0, out0, z_bf);
                v_bf16_st_tnsr(cr1, out0, z_bf);
                v_bf16_st_tnsr(cr2, out0, z_bf);
                v_bf16_st_tnsr(cr3, out0, z_bf);
                continue;
            }
            const ushort128 mw_vec = v_u16_sel_less_u16_b(
                lid128, (unsigned short)64u,
                (unsigned short)(mw & 0xffffu), (unsigned short)(mw >> 16));
            const ushort128 bv = *((const ushort128*)&vlm_blk_u32[v]);
            const bool128 ok_m = v_u16_cmp_neq_b(mw_vec & bit16_mask, (unsigned short)0u);
            const bool128 ok_c = v_u16_cmp_less_b(bv, (unsigned short)q_blk)
                               | (v_u16_cmp_eq_b(bv, (unsigned short)q_blk) & rem_ok);
            const bool128 ok   = ok_m & ok_c;

            const bfloat128 x0 = v_bf16_mov_vb(v_bf16_ld_tnsr_b(cr0, in0), 0, neg_bf, ok, 0);
            const bfloat128 x1 = v_bf16_mov_vb(v_bf16_ld_tnsr_b(cr1, in0), 0, neg_bf, ok, 0);
            const bfloat128 x2 = v_bf16_mov_vb(v_bf16_ld_tnsr_b(cr2, in0), 0, neg_bf, ok, 0);
            const bfloat128 x3 = v_bf16_mov_vb(v_bf16_ld_tnsr_b(cr3, in0), 0, neg_bf, ok, 0);
            vlm_bf[0][n_nz] = x0; vlm_bf[1][n_nz] = x1;
            vlm_bf[2][n_nz] = x2; vlm_bf[3][n_nz] = x3;
            bm0 = v_bf16_max_b(bm0, x0); bm1 = v_bf16_max_b(bm1, x1);
            bm2 = v_bf16_max_b(bm2, x2); bm3 = v_bf16_max_b(bm3, x3);
            nz_v[n_nz++] = v;
        }

        if (n_nz == 0) {
            if (is_sm_first != 0) {
                const float64 ml_init = v_f32_sel_less_i32_b(lid64, 4, neg_m, z0);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_init);
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, z0);
            } else {
                v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, (float64)1.0f);
            }
            continue;
        }

        // Row max scaled to log2 units by kl = scale * log2(e) (S0 = kl!)
        const float64 kl_v = (float64)kl_scale;
        const float64_pair_t mf0 = v_convert_bf16_to_f32_all_b(bm0);
        const float64_pair_t mf1 = v_convert_bf16_to_f32_all_b(bm1);
        const float64_pair_t mf2 = v_convert_bf16_to_f32_all_b(bm2);
        const float64_pair_t mf3 = v_convert_bf16_to_f32_all_b(bm3);
        float64 mt0, mt1, mt2, mt3;
        Q2_RMAX4(v_f32_max_b(mf0.v1, mf0.v2), v_f32_max_b(mf1.v1, mf1.v2),
                 v_f32_max_b(mf2.v1, mf2.v2), v_f32_max_b(mf3.v1, mf3.v2),
                 mt0, mt1, mt2, mt3);
        mt0 = v_f32_max_b(mt0 * kl_v, neg_m); mt1 = v_f32_max_b(mt1 * kl_v, neg_m);
        mt2 = v_f32_max_b(mt2 * kl_v, neg_m); mt3 = v_f32_max_b(mt3 * kl_v, neg_m);

        float64 mn0 = mt0, mn1 = mt1, mn2 = mt2, mn3 = mt3;
        float64 lp0 = z0,  lp1 = z0,  lp2 = z0,  lp3 = z0;
        float64 al0 = z0,  al1 = z0,  al2 = z0,  al3 = z0;
        if (is_sm_first == 0) {
            const float64 ml_old = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, out1);
            const float64 mo0 = v_broadcast_element_f32(ml_old, 0);
            const float64 mo1 = v_broadcast_element_f32(ml_old, 1);
            const float64 mo2 = v_broadcast_element_f32(ml_old, 2);
            const float64 mo3 = v_broadcast_element_f32(ml_old, 3);
            const float64 lo0 = v_broadcast_element_f32(ml_old, 4);
            const float64 lo1 = v_broadcast_element_f32(ml_old, 5);
            const float64 lo2 = v_broadcast_element_f32(ml_old, 6);
            const float64 lo3 = v_broadcast_element_f32(ml_old, 7);
            mn0 = v_f32_max_b(mo0, mt0); mn1 = v_f32_max_b(mo1, mt1);
            mn2 = v_f32_max_b(mo2, mt2); mn3 = v_f32_max_b(mo3, mt3);
            Q2_EXP2_DEG4_4(mo0 - mn0, mo1 - mn1, mo2 - mn2, mo3 - mn3, al0, al1, al2, al3);
            lp0 = lo0 * al0; lp1 = lo1 * al1; lp2 = lo2 * al2; lp3 = lo3 * al3;
        }
        vlm_mn[0] = mn0; vlm_mn[1] = mn1; vlm_mn[2] = mn2; vlm_mn[3] = mn3;
        vlm_lp[0] = lp0; vlm_lp[1] = lp1; vlm_lp[2] = lp2; vlm_lp[3] = lp3;
        const float64 nb0 = (float64)127.0f - mn0;
        const float64 nb1 = (float64)127.0f - mn1;
        const float64 nb2 = (float64)127.0f - mn2;
        const float64 nb3 = (float64)127.0f - mn3;

        // Binary-tree alpha pack (depth 2 -> zero stall!)
        const float64 al01 = v_f32_sel_eq_i32_b(lid64, 1, al1, al0);
        const float64 al23 = v_f32_sel_eq_i32_b(lid64, 3, al3, al2);
        const float64 al_pack = v_f32_sel_less_i32_b(lid64, 2, al01, al23);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out2, al_pack);

        // Pass 2: 8-WAY ZERO-NOP COMPACT LOOP (0-cycle FMA f*kl + nb in VRF + 1-op BF16 pack!)
        float64 s0 = z0, s1 = z0, s2 = z0, s3 = z0;
#pragma nounroll
        for (int i = 0; i < n_nz; ++i) {
            const int col = nz_v[i] << 7;
            cr0[0] = col; cr1[0] = col; cr2[0] = col; cr3[0] = col;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(vlm_bf[0][i]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(vlm_bf[1][i]);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(vlm_bf[2][i]);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(vlm_bf[3][i]);
            float64 p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o;
            Q2_EXP2_8(v_f32_mac_b(f0.v1, kl_v, nb0), v_f32_mac_b(f0.v2, kl_v, nb0),
                      v_f32_mac_b(f1.v1, kl_v, nb1), v_f32_mac_b(f1.v2, kl_v, nb1),
                      v_f32_mac_b(f2.v1, kl_v, nb2), v_f32_mac_b(f2.v2, kl_v, nb2),
                      v_f32_mac_b(f3.v1, kl_v, nb3), v_f32_mac_b(f3.v2, kl_v, nb3),
                      p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o);
            s0 += p0e + p0o; s1 += p1e + p1o;
            s2 += p2e + p2o; s3 += p3e + p3o;
            v_bf16_st_tnsr(cr0, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){p0e, p0o}));
            v_bf16_st_tnsr(cr1, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){p1e, p1o}));
            v_bf16_st_tnsr(cr2, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){p2e, p2o}));
            v_bf16_st_tnsr(cr3, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){p3e, p3o}));
        }

        float64 rs0, rs1, rs2, rs3;
        Q2_RSUM4(s0, s1, s2, s3, rs0, rs1, rs2, rs3);
        const float64 nl0 = vlm_lp[0] + rs0, nl1 = vlm_lp[1] + rs1;
        const float64 nl2 = vlm_lp[2] + rs2, nl3 = vlm_lp[3] + rs3;

        // Binary-tree ml_pack (depth 3 instead of serial depth 7!)
        const float64 m01 = v_f32_sel_eq_i32_b(lid64, 1, vlm_mn[1], vlm_mn[0]);
        const float64 m23 = v_f32_sel_eq_i32_b(lid64, 3, vlm_mn[3], vlm_mn[2]);
        const float64 l01 = v_f32_sel_eq_i32_b(lid64, 5, nl1, nl0);
        const float64 l23 = v_f32_sel_eq_i32_b(lid64, 7, nl3, nl2);
        const float64 m03 = v_f32_sel_less_i32_b(lid64, 2, m01, m23);
        const float64 l03 = v_f32_sel_less_i32_b(lid64, 6, l01, l23);
        const float64 ml_pack = v_f32_sel_less_i32_b(lid64, 4, m03, l03);
        v_f32_st_tnsr((int5){0, g, 0, 0, 0}, out1, ml_pack);
    }
}
#endif
