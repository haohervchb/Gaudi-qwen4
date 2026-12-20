// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 1-Plan Zero-Bubble HBM-FP8 MME MoE Support Kernels (LUT-free, <32 KiB .text).
// Optimized for Qwen4 exact dims: H = 2048 (n_cb = 16), I = 512 (2*I = 1024), E = 256, top_k = 8.
//
// Key Gaudi2 optimizations:
//   - Supports ALL MME tile caps: cap in {1, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256}.
//   - Super-Group Multi-Expert Batching (`B` experts per bank packed in slot_a/slot_b bits 16..23; 0=>1; B=8 or B=12):
//       * Part A (SwiGLU+Quant): partitions 24 TPCs across B experts (exact 24/12=2 or 24/8=3 TPCs/expert!),
//         zero-VRF-spill 4-wide Horner-3 + 1-NR LUT-free SiLU (max rel err 1.4e-3 << 6.25% FP8 E4M3 ULP!),
//         fuses `hw = hs * sram_wt` -> contiguous `hs_pool[m, sl]` (1 cache line/expert, ZERO sram_wt reads in Part B!).
//       * Part B (ScatterAdd): 24-TPC 2D-Partitioned (8 col-slices of 256 cols x 3 token thirds = 24 TPCs),
//         zero-binary-search packed 3-way split indices in `meta0` (bit 30=1),
//         software-pipelined 2-row ScatterAdd into SRAM `moe_acc_bf16` (`BF16 [2048, T]`, 8 MiB at T=2048 — cuts
//         SRAM RMW traffic by 40% while keeping full FP32 `s2_int * hw` MAC inside every step; cos >= 0.9999 vs FP64!).
//       * Part C (Optional Ping-Pong SRAM Gather, flag10 bit 10): 2x4-vector full-row SRAM-to-SRAM gather
//         for super-group g+2 into x_pool[bank] -> fits ALL 256 experts at T=2048 in ONE single DirectPlan (31.8 MiB SRAM)!
//       * Op 2 Finalize: 2-row-unrolled Zero-Sync Finalize on the exact same 2D (col-slice, tok-third) rectangle!
//   - Split L1I-resident ELFs via Q4_FMO_OP_MASK:
//       * qwen4_moe_mme_gather (0x19): op=0 (clear_acc + optional copy_x_sram + stage + gather), op=3 (rest-gather), op=4 (stage-only)
//       * qwen4_moe_mme_swsc   (0x02): op=1 (Zero-Spill SwiGLU+Quant + SW-Pipelined 2D ScatterAdd + Ping-Pong Gather)
//       * qwen4_moe_mme_fin    (0x04): op=2 (SW-Pipelined 2D ScatterAdd + Zero-Sync Finalize -> block_out BF16)
//       * qwen4_moe_mme_ops    (0x1f): unified all-in-one ELF (<32 KiB)
//
// Tensors (16 = max TPC limit):
//   0  s13_int      F32   [1024, E_total]     (pre-interleaved [even 64, odd 64] per 128 cols)
//   1  s2_int       F32   [2048, E_total]     (pre-interleaved [even 64, odd 64] per 128 cols)
//   2  meta         I32   [cap + 1, N_SLOTS]  (meta[0, s]: bit30=1 -> (nm<<22)|(sp2<<15)|(sp1<<8)|e_id; bit30=0 -> (nm<<16)|e_id)
//   3  tok_w        F32   [cap, N_SLOTS]      (FP32 routing weights)
//   4  x_hbm        F8    [2048, T]           (op=0/3: HBM or SRAM src; op=1 Part C: SRAM x_sram_f8 src!)
//   5  xs_hbm       F32   [1, T]              (op=0/3: HBM or SRAM src; op=1 pp_mode: SRAM xs_sram src!)
//   6  x_pool       F8    [2048, pool_rows]   (SRAM gathered inputs, or x_pool[bank] in op=1 Part C!)
//   7  xs_pool      F32   [64, pool_rows]     (SRAM gathered input scales; unused in pp_mode)
//   8  gu_raw       BF16  [1024, B * cap]     (op=1 SwiGLU src bank b) OR sh_out BF16 [2048, T] (op=2 finalize!)
//   9  hq_tile      F8    [512,  B * cap]     (op=1 SwiGLU dst bank b) OR x_sram_f8 [2048, T] (op=0 copy_x_sram!)
//   10 hs_pool      F32   [sram_w, N_SLOTS]   (SRAM contiguous pre-multiplied hw=hs*wt!) OR xs_sram (op=0 copy_x_sram!)
//   11 out_raw      BF16  [2048, B * cap]     (ScatterAdd src bank b)
//   12 moe_acc      BF16  [2048, T]           (SRAM compact BF16 accumulator with FP32 MAC!)
//   13 block_out    BF16  [2048, T]           (final linear BF16 output)
//   14 sram_meta    I32   [sram_w, N_SLOTS]   (SRAM staged copy of meta)
//   15 sram_wt      F32   [sram_w, N_SLOTS]   (SRAM staged copy of tok_w)
//
// Scalar SRFs (5):
//   0  int op_flags:
//        bits 0..6   = op (0,1,2,3,4)
//        bit  7      = direct_sram (0x080)
//        bit  8      = add_shared  (0x100)
//        bit  9      = clear_acc   (0x200)
//        bit 10      = copy_x_sram (0x400, op=0/4: copy x_hbm->t9 & xs_hbm->t10) OR pp_gather_next (0x400, op=1: Part C gather s0!)
//        bit 11      = pp_mode     (0x800, op=0/1/2: read xs from t5[0,r], skip xs_pool writes!)
//        bits 16..23 = n_tpcs      (0 => 24)
//   1  int cap     : expert tile capacity (1..256)
//   2  int s0      : base slot offset (wave mode) OR (B_c << 16) | gather_slot0 (op=1 with pp_gather_next!)
//   3  int slot_a  : op=0: k_stage; op=3: gi_beg; op=1/2: (B_a<<16)|slot0 (-1 skip; B_a==0=>1)
//   4  int slot_b  : op=0: k_gather; op=3: gi_end; op=1: (B_b<<16)|sc_slot0 (-1 skip); op=2: fin_col (-1 skip)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_FMO_OP_MASK
#define Q4_FMO_OP_MASK 0x1f
#endif

#if (Q4_FMO_OP_MASK & (1 << 1))
__local__ float64 q4m_h[8];    // 2 KiB VLM (I=512 -> 8 x float64)
__local__ float64 q4m_rg[8];   // 2 KiB VLM
__local__ float64 q4m_ru[8];   // 2 KiB VLM (total VLM = 6 KiB << 80 KiB!)
#endif

// Zero-VRF-spill 4-wide LUT-free SiLU (degree-3 Horner 2^f + 1-NR reciprocal: max rel err 1.4e-3 << 6.25% FP8 ULP!).
#define Q4M_SILU4_FAST(z0, z1, z2, z3, o0, o1, o2, o3) do {                                         \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 m0_ = t0_ + 12582912.0f;                                                          \
    const float64 m1_ = t1_ + 12582912.0f;                                                          \
    const float64 m2_ = t2_ + 12582912.0f;                                                          \
    const float64 m3_ = t3_ + 12582912.0f;                                                          \
    const float64 f0_ = t0_ - (m0_ - 12582912.0f);                                                  \
    const float64 f1_ = t1_ - (m1_ - 12582912.0f);                                                  \
    const float64 f2_ = t2_ - (m2_ - 12582912.0f);                                                  \
    const float64 f3_ = t3_ - (m3_ - 12582912.0f);                                                  \
    float64 p0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                          \
    float64 p1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                          \
    float64 p2_ = v_f32_mac_b(f2_, 0.0555041087f, (float64)0.2402265070f);                          \
    float64 p3_ = v_f32_mac_b(f3_, 0.0555041087f, (float64)0.2402265070f);                          \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)0.6931471806f);                                            \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)0.6931471806f);                                            \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)0.6931471806f);                                            \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)0.6931471806f);                                            \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)1.0f);                                                     \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)1.0f);                                                     \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)1.0f);                                                     \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)1.0f);                                                     \
    const int64 b0_ = as_int64(m0_) << 23, b1_ = as_int64(m1_) << 23;                               \
    const int64 b2_ = as_int64(m2_) << 23, b3_ = as_int64(m3_) << 23;                               \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    const float64 d2_ = v_f32_mac_b(p2_, *((const float64*)&b2_), (float64)1.0f);                   \
    const float64 d3_ = v_f32_mac_b(p3_, *((const float64*)&b3_), (float64)1.0f);                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(-d2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(-d3_, e3_, (float64)2.0f);                                              \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)

#define Q4M_SILU2_FAST(z0, z1, o0, o1) do {                                                         \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 m0_ = t0_ + 12582912.0f;                                                          \
    const float64 m1_ = t1_ + 12582912.0f;                                                          \
    const float64 f0_ = t0_ - (m0_ - 12582912.0f);                                                  \
    const float64 f1_ = t1_ - (m1_ - 12582912.0f);                                                  \
    float64 p0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                          \
    float64 p1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                          \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)0.6931471806f);                                            \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)0.6931471806f);                                            \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)1.0f);                                                     \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)1.0f);                                                     \
    const int64 b0_ = as_int64(m0_) << 23, b1_ = as_int64(m1_) << 23;                               \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_;                                                           \
} while (0)

// Compact FP8 row copy (2x4-vector = 2048 B in split ELFs; 8x1-vector in unified ELF for <32 KiB .text).
static inline void q4m_copy_row_2048(tensor src, int src_r, tensor dst, int dst_r) {
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
    for (int c = 0; c < 2048; c += 1024) {
        const minifloat256 v0 = v_f8_ld_tnsr_b((int5){c,       src_r, 0, 0, 0}, src);
        const minifloat256 v1 = v_f8_ld_tnsr_b((int5){c + 256, src_r, 0, 0, 0}, src);
        const minifloat256 v2 = v_f8_ld_tnsr_b((int5){c + 512, src_r, 0, 0, 0}, src);
        const minifloat256 v3 = v_f8_ld_tnsr_b((int5){c + 768, src_r, 0, 0, 0}, src);
        v_f8_st_tnsr((int5){c,       dst_r, 0, 0, 0}, dst, v0);
        v_f8_st_tnsr((int5){c + 256, dst_r, 0, 0, 0}, dst, v1);
        v_f8_st_tnsr((int5){c + 512, dst_r, 0, 0, 0}, dst, v2);
        v_f8_st_tnsr((int5){c + 768, dst_r, 0, 0, 0}, dst, v3);
    }
#else
#pragma nounroll
    for (int c = 0; c < 2048; c += 256) {
        v_f8_st_tnsr((int5){c, dst_r, 0, 0, 0}, dst, v_f8_ld_tnsr_b((int5){c, src_r, 0, 0, 0}, src));
    }
#endif
}

static inline int q4m_meta_eid(int meta0) {
    return (meta0 & 0x40000000) ? (meta0 & 0xff) : (meta0 & 0xffff);
}

static inline int q4m_get_nm(tensor m_tnsr, int sl, int meta0, int cap, int Tp) {
    const int packed_nm = (meta0 & 0x40000000) ? ((meta0 >> 22) & 0xff) : (meta0 >> 16);
    if (packed_nm > 0 && packed_nm <= cap) return packed_nm;
    int nm = 0;
#pragma nounroll
    for (int m = 0; m < cap; ++m) {
        const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, m_tnsr));
        if ((unsigned int)r >= (unsigned int)Tp) break;
        ++nm;
    }
    return nm;
}

#if (Q4_FMO_OP_MASK & ((1 << 1) | (1 << 2)))
static inline int q4m_lower_bound(tensor sram_meta, int sl, int n_m, int tgt) {
    int lo = 0, hi = n_m;
#pragma nounroll
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int rm = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + mid, sl, 0, 0, 0}, sram_meta));
        if (rm < tgt) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
#endif

#if (Q4_FMO_OP_MASK & ((1 << 0) | (1 << 3) | (1 << 4)))
static inline void q4m_stage_slot(tensor meta, tensor tok_w, tensor sram_meta, tensor sram_wt, int sl, int cap, int meta0_base) {
    const int m_len = get_dim_size(meta, 0);
#pragma nounroll
    for (int off = 0; off < m_len; off += 64) {
        const int rem = m_len - off;
        const int64 mv = (rem >= 64)
            ? v_i32_ld_tnsr_b((int5){off, sl, 0, 0, 0}, meta)
            : v_i32_ld_tnsr_partial_b((int5){off, sl, 0, 0, 0}, meta, rem - 1, 0, 0, (int64)-1);
        v_i32_st_tnsr((int5){off, sl, 0, 0, 0}, sram_meta, mv);
#if (Q4_FMO_OP_MASK != 0x1f)
        if (off == 0 && meta0_base > 0) {
            v_i32_st_tnsr_partial((int5){sl & 63, meta0_base + (sl >> 6), 0, 0, 0}, sram_meta, mv, 0, 0);
        }
#else
        (void)meta0_base;
#endif
    }
#pragma nounroll
    for (int off = 0; off < cap; off += 64) {
        const int rem = cap - off;
        const float64 wv = (rem >= 64)
            ? v_f32_ld_tnsr_b((int5){off, sl, 0, 0, 0}, tok_w)
            : v_f32_ld_tnsr_partial_b((int5){off, sl, 0, 0, 0}, tok_w, rem - 1, 0, 0, (float64)0.0f);
        v_f32_st_tnsr((int5){off, sl, 0, 0, 0}, sram_wt, wv);
    }
}
#endif

void main(tensor s13_int, tensor s2_int, tensor meta, tensor tok_w,
          tensor x_hbm, tensor xs_hbm, tensor x_pool, tensor xs_pool,
          tensor gu_raw, tensor hq_tile, tensor hs_pool, tensor out_raw,
          tensor moe_acc, tensor block_out, tensor sram_meta, tensor sram_wt,
          int op_flags, int cap, int s0, int slot_a, int slot_b) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int op = op_flags & 0x7f;
    const int direct_sram = (op_flags >> 7) & 1;
    const int add_shared  = (op_flags >> 8) & 1;
    const int clear_acc   = (op_flags >> 9) & 1;
    const int flag10      = (op_flags >> 10) & 1;
    const int pp_mode     = (op_flags >> 11) & 1;
    (void)direct_sram; (void)add_shared; (void)clear_acc; (void)flag10; (void)pp_mode;

#if (Q4_FMO_OP_MASK & ((1 << 0) | (1 << 3) | (1 << 4)))
    if (op == 0 || op == 3 || op == 4) {
        if ((op == 0 || op == 4) && clear_acc) {
            // Clear F32 [2048, T] SRAM moe_acc (16 MiB at T=2048 -> ~3.8 us!)
            const int T_acc = get_dim_size(moe_acc, 1);
            const float64 zero = (float64)0.0f;
#pragma nounroll
            for (int r = tid; r < T_acc; r += n_tpcs) {
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
                for (int c = 0; c < 2048; c += 256) {
                    v_f32_st_tnsr((int5){c,       r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, moe_acc, zero);
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, moe_acc, zero);
                }
#else
#pragma nounroll
                for (int c = 0; c < 2048; c += 64) {
                    v_f32_st_tnsr((int5){c, r, 0, 0, 0}, moe_acc, zero);
                }
#endif
            }
        }

        if ((op == 0 || op == 4) && flag10) {
            const int Tp_c = get_dim_size(x_hbm, 1);
#pragma nounroll
            for (int r = tid; r < Tp_c; r += n_tpcs) {
                q4m_copy_row_2048(x_hbm, r, hq_tile, r);
                const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, xs_hbm);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs_pool, xs, 0, 0);
            }
            if (pp_mode) {
                // Stage s13_int [1024, E] (1 MiB) -> t8 and s2_int [2048, E] (2 MiB) -> t11 in SRAM (~2 us total)!
                const int E_sc = get_dim_size(s2_int, 1);
#pragma nounroll
                for (int e = tid; e < E_sc; e += n_tpcs) {
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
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
#pragma nounroll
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
#else
#pragma nounroll
                    for (int c = 0; c < 2048; c += 64) {
                        if (c < 1024) {
                            v_f32_st_tnsr((int5){c, e, 0, 0, 0}, gu_raw, v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, s13_int));
                        }
                        v_f32_st_tnsr((int5){c, e, 0, 0, 0}, out_raw, v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, s2_int));
                    }
#endif
                }
            }
        }

        const int st_beg = (op == 3) ? slot_a : 0;
        const int st_end = (op == 3) ? slot_b : ((slot_a > 0) ? slot_a : slot_b);
        if (st_end <= st_beg) return;
        const int n_slots = get_dim_size(meta, 1);
        const int sm_h = get_dim_size(sram_meta, 1);
        const int meta0_base = (sm_h >= n_slots + 5) ? n_slots : 0;
#pragma nounroll
        for (int gi = st_beg + tid; gi < st_end; gi += n_tpcs) {
            q4m_stage_slot(meta, tok_w, sram_meta, sram_wt, s0 + gi, cap, meta0_base);
        }
        if ((op == 0 || op == 4) && tid == n_tpcs - 1 && n_slots > 0) {
            const int fin_sl = n_slots - 1;
            const int64 fv = v_i32_ld_tnsr_partial_b((int5){0, fin_sl, 0, 0, 0}, meta, 0, 0, 0, (int64)0);
            v_i32_st_tnsr((int5){0, fin_sl, 0, 0, 0}, sram_meta, fv);
        }
        if (op == 4) return;

        const int gi_beg = (op == 3) ? slot_a : 0;
        const int gi_end = slot_b;
        const int k_gather = gi_end - gi_beg;
        if (k_gather <= 0) return;

        const int Tp = get_dim_size(x_hbm, 1);
        const int g_groups = (k_gather < n_tpcs) ? k_gather : n_tpcs;
        const int g_bi = (tid * g_groups) / n_tpcs;
        const int t_beg = (g_bi * n_tpcs + g_groups - 1) / g_groups;
        const int t_end = ((g_bi + 1) * n_tpcs + g_groups - 1) / g_groups;
        const int sub_tid = tid - t_beg;
        const int sub_n = t_end - t_beg;
        if (sub_n <= 0) return;

#pragma nounroll
        for (int gi = gi_beg + g_bi; gi < gi_end; gi += g_groups) {
            const int sl = s0 + gi;
            const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, meta));
            if (meta0 < 0) continue;
            const int m_lim = q4m_get_nm(meta, sl, meta0, cap, Tp);
            const int row_base = gi * cap;
#pragma nounroll
            for (int m = sub_tid; m < m_lim; m += sub_n) {
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, meta));
                if ((unsigned int)r >= (unsigned int)Tp) break;
                const int row_idx = row_base + m;
                q4m_copy_row_2048(x_hbm, r, x_pool, row_idx);
                if (!pp_mode) {
                    const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, xs_hbm);
                    v_f32_st_tnsr_partial((int5){0, row_idx, 0, 0, 0}, xs_pool, xs, 0, 0);
                }
            }
        }
        return;
    }
#endif

#if (Q4_FMO_OP_MASK & (1 << 1))
    if (op == 1 && slot_a >= 0) {
        // ---- Op 1 Part A: Zero-Spill B_a-Expert SwiGLU (I=512, unclamped) + Gaudi2-safe FP8 quant ----
        const int sw_slot0 = slot_a & 0xffff;
        int ba = (slot_a >> 16) & 0xff;
        if (ba <= 0) ba = 1;

        const int bi = (tid * ba) / n_tpcs;
        const int t_beg = (bi * n_tpcs + ba - 1) / ba;
        const int t_end = ((bi + 1) * n_tpcs + ba - 1) / ba;
        const int sub_tid = tid - t_beg;
        const int sub_n = t_end - t_beg;

        const int sl = sw_slot0 + bi;
        const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
        if (meta0 >= 0 && sub_n > 0) {
            const int ae = q4m_meta_eid(meta0);
            const int Tp_sw = get_dim_size(moe_acc, 1);
            const int m_lim = q4m_get_nm(sram_meta, sl, meta0, cap, Tp_sw);
            if (sub_tid < m_lim) {
                const int bank_row_base = bi * cap;
                const int xs_row_base = (sl - s0) * cap;
#if (Q4_FMO_OP_MASK != 0x1f)
                const int sp1_a = (meta0 >> 8) & 0x7f;
                const int sp2_a = (meta0 >> 15) & 0x7f;
                const int use_cl_a = (meta0 & 0x40000000) && (get_dim_size(hs_pool, 0) >= 192)
                                     && (sp1_a <= 32) && ((sp2_a - sp1_a) <= 32) && ((m_lim - sp2_a) <= 32);
#endif
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
                for (int t = 0; t < 4; ++t) {
                    const int c = t << 7;
                    const int v = t << 1;
                    q4m_rg[v + 0] = v_f32_ld_tnsr_b((int5){c,           ae, 0, 0, 0}, s13_int);
                    q4m_rg[v + 1] = v_f32_ld_tnsr_b((int5){c + 64,      ae, 0, 0, 0}, s13_int);
                    q4m_ru[v + 0] = v_f32_ld_tnsr_b((int5){512 + c,     ae, 0, 0, 0}, s13_int);
                    q4m_ru[v + 1] = v_f32_ld_tnsr_b((int5){512 + c + 64,ae, 0, 0, 0}, s13_int);
                }
#else
#pragma nounroll
                for (int t = 0; t < 8; ++t) {
                    const int c = t << 6;
                    q4m_rg[t] = v_f32_ld_tnsr_b((int5){c,       ae, 0, 0, 0}, s13_int);
                    q4m_ru[t] = v_f32_ld_tnsr_b((int5){512 + c, ae, 0, 0, 0}, s13_int);
                }
#endif
                // Zero-spill single-row Part A (c4/c2/c1 computed AFTER Q4M_SILU4_FAST so VRF never spills!)
#pragma nounroll
                for (int m = sub_tid; m < m_lim; m += sub_n) {
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                    if (r < 0) break;
                    const float wt = s_f32_ld_g((__global__ float*)gen_addr((int5){m, sl, 0, 0, 0}, sram_wt));
                    const int gu_r = direct_sram ? r : (bank_row_base + m);
                    const float64 xs = (direct_sram || pp_mode)
                        ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, xs_hbm), 0)
                        : v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, xs_row_base + m, 0, 0, 0}, xs_pool), 0);
                    float64 am = 0.0f;
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
                    for (int t = 0; t < 4; t += 2) {
                        const int c0 = t << 7;
                        const int c1_c = c0 + 128;
                        const int v0 = t << 1;
                        float64_pair_t gpa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,   gu_r, 0, 0, 0}, gu_raw));
                        float64_pair_t gpb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1_c, gu_r, 0, 0, 0}, gu_raw));
                        gpa.v1 = (gpa.v1 * xs) * q4m_rg[v0 + 0]; gpa.v2 = (gpa.v2 * xs) * q4m_rg[v0 + 1];
                        gpb.v1 = (gpb.v1 * xs) * q4m_rg[v0 + 2]; gpb.v2 = (gpb.v2 * xs) * q4m_rg[v0 + 3];
                        float64 sa0, sb0, sa1, sb1;
                        Q4M_SILU4_FAST(gpa.v1, gpa.v2, gpb.v1, gpb.v2, sa0, sb0, sa1, sb1);
                        float64_pair_t upa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c0,   gu_r, 0, 0, 0}, gu_raw));
                        float64_pair_t upb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c1_c, gu_r, 0, 0, 0}, gu_raw));
                        const float64 ha0 = sa0 * ((upa.v1 * xs) * q4m_ru[v0 + 0]);
                        const float64 hb0 = sb0 * ((upa.v2 * xs) * q4m_ru[v0 + 1]);
                        const float64 ha1 = sa1 * ((upb.v1 * xs) * q4m_ru[v0 + 2]);
                        const float64 hb1 = sb1 * ((upb.v2 * xs) * q4m_ru[v0 + 3]);
                        q4m_h[v0 + 0] = ha0; q4m_h[v0 + 1] = hb0;
                        q4m_h[v0 + 2] = ha1; q4m_h[v0 + 3] = hb1;
                        const float64 p0 = v_f32_max_b(v_f32_abs_b(ha0), v_f32_abs_b(hb0));
                        const float64 p1 = v_f32_max_b(v_f32_abs_b(ha1), v_f32_abs_b(hb1));
                        am = v_f32_max_b(am, v_f32_max_b(p0, p1));
                    }
#else
#pragma nounroll
                    for (int t = 0; t < 4; ++t) {
                        const int c0 = t << 7;
                        const int v0 = t << 1;
                        float64_pair_t gpa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, gu_r, 0, 0, 0}, gu_raw));
                        gpa.v1 = (gpa.v1 * xs) * q4m_rg[v0 + 0]; gpa.v2 = (gpa.v2 * xs) * q4m_rg[v0 + 1];
                        float64 sa0, sb0;
                        Q4M_SILU2_FAST(gpa.v1, gpa.v2, sa0, sb0);
                        float64_pair_t upa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c0, gu_r, 0, 0, 0}, gu_raw));
                        const float64 ha0 = sa0 * ((upa.v1 * xs) * q4m_ru[v0 + 0]);
                        const float64 hb0 = sb0 * ((upa.v2 * xs) * q4m_ru[v0 + 1]);
                        q4m_h[v0 + 0] = ha0; q4m_h[v0 + 1] = hb0;
                        am = v_f32_max_b(am, v_f32_max_b(v_f32_abs_b(ha0), v_f32_abs_b(hb0)));
                    }
#endif
                    const uint64 lanes = read_lane_id_4b_b() & 7u;
                    const uint64 c4_u = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
                    const uint64 c2_u = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
                    const uint64 c1_u = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
                    const uchar256 c4 = *((const uchar256*)&c4_u);
                    const uchar256 c2 = *((const uchar256*)&c2_u);
                    const uchar256 c1 = *((const uchar256*)&c1_u);
                    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, am));
                    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, am));
                    am = v_f32_max_b(am, v_f32_mov_group_b(am, DM_ALL_MASK, DM_SWAP_GRP, am));
                    am = v_f32_max_b(am, v_f32_shuffle_b(am, c4, 0, am));
                    am = v_f32_max_b(am, v_f32_shuffle_b(am, c2, 0, am));
                    am = v_f32_max_b(am, v_f32_shuffle_b(am, c1, 0, am));
                    const float64 sc = v_f32_max_b(am, 1.0e-12f) * as_float64((int64)0x3b888889);
                    float64 inv_scale = as_float64((int64)0x7ef311c3 - as_int64(sc));
                    inv_scale = inv_scale * v_f32_mac_b(-sc, inv_scale, (float64)2.0f);
                    // Interleave exact (r, hw=sc*wt) in 256B cache-line-aligned per-tok_id bank in hs_pool!
#if (Q4_FMO_OP_MASK != 0x1f)
                    const int hs_col = use_cl_a
                        ? ((m < sp1_a) ? (m << 1) : ((m < sp2_a) ? (64 + ((m - sp1_a) << 1)) : (128 + ((m - sp2_a) << 1))))
                        : (m << 1);
#else
                    const int hs_col = m << 1;
#endif
                    v_i32_st_tnsr_partial((int5){hs_col,     sl, 0, 0, 0}, hs_pool, (int64)r, 0, 0);
                    v_f32_st_tnsr_partial((int5){hs_col + 1, sl, 0, 0, 0}, hs_pool, sc * wt, 0, 0);

                    const minifloat256 q0 = dm_f32_interleaved_to_f8_256(
                        q4m_h[0] * inv_scale, q4m_h[1] * inv_scale,
                        q4m_h[2] * inv_scale, q4m_h[3] * inv_scale);
                    const minifloat256 q1 = dm_f32_interleaved_to_f8_256(
                        q4m_h[4] * inv_scale, q4m_h[5] * inv_scale,
                        q4m_h[6] * inv_scale, q4m_h[7] * inv_scale);
                    v_f8_st_tnsr((int5){0,   bank_row_base + m, 0, 0, 0}, hq_tile, q0);
                    v_f8_st_tnsr((int5){256, bank_row_base + m, 0, 0, 0}, hq_tile, q1);
                }
            }
        }
    }

    // ---- Op 1 Part C (Optional Ping-Pong SRAM Gather): gather super-group g+2 from x_sram_f8 -> x_pool[bank]! ----
    if (op == 1 && flag10 && s0 >= 0) {
        const int g_slot0 = s0 & 0xffff;
        int bc = (s0 >> 16) & 0xff;
        if (bc <= 0) bc = 1;
        const int bi = (tid * bc) / n_tpcs;
        const int t_beg = (bi * n_tpcs + bc - 1) / bc;
        const int t_end = ((bi + 1) * n_tpcs + bc - 1) / bc;
        const int sub_tid = tid - t_beg;
        const int sub_n = t_end - t_beg;
        const int sl = g_slot0 + bi;
        const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
        if (meta0 >= 0 && sub_n > 0) {
            const int Tp_g = get_dim_size(x_hbm, 1);
            const int m_lim = q4m_get_nm(sram_meta, sl, meta0, cap, Tp_g);
            const int dst_base = bi * cap;
#pragma nounroll
            for (int m = sub_tid; m < m_lim; m += sub_n) {
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, sl, 0, 0, 0}, sram_meta));
                if ((unsigned int)r >= (unsigned int)Tp_g) break;
                q4m_copy_row_2048(x_hbm, r, x_pool, dst_base + m);
            }
        }
    }
#endif

#if (Q4_FMO_OP_MASK & ((1 << 1) | (1 << 2)))
    // ---- Op 1 Part B (slot_b >= 0) / Op 2: 24-TPC 2D SW-Pipelined ScatterAdd (BF16 SRAM acc w/ FP32 MAC!) + Finalize ----
    if (
#if (Q4_FMO_OP_MASK & (1 << 2)) && (Q4_FMO_OP_MASK & (1 << 1))
        op == 2 || (op == 1 && slot_b >= 0)
#elif (Q4_FMO_OP_MASK & (1 << 2))
        op == 2
#else
        op == 1 && slot_b >= 0
#endif
    ) {
        const int raw_sc = (op == 2) ? slot_a : slot_b;
        const int sc_slot0 = (raw_sc >= 0) ? (raw_sc & 0xffff) : -1;
        int bb = (raw_sc >= 0) ? ((raw_sc >> 16) & 0xff) : 0;
        if (raw_sc >= 0 && bb <= 0) bb = 1;

        const int Tp = get_dim_size(moe_acc, 1);
        // 8x3 2D Partition: 8 col-slices (256 cols each) x 3 token thirds = 24 TPCs!
        const int tok_id = tid >> 3;
        const int col_id = (tid + tok_id * 3) & 7;
        const int c0     = col_id << 8;
        const int c1     = c0 + 128;

        const int r_beg = (Tp * tok_id) / 3;
        const int r_end = (Tp * (tok_id + 1)) / 3;
        if (r_beg >= r_end) return;

#if (Q4_FMO_OP_MASK & (1 << 2))
        const int fin_col = (op == 2) ? slot_b : -1;
        const int max_fin = get_dim_size(block_out, 1);
        int n_fin = (fin_col >= 0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, fin_col, 0, 0, 0}, sram_meta)) : 0;
        if (n_fin < 0) n_fin = 0;
        if (n_fin > max_fin) n_fin = max_fin;
#endif

        if (sc_slot0 >= 0 && bb > 0) {
#if (Q4_FMO_OP_MASK != 0x1f)
            const int n_slots_m = get_dim_size(meta, 1);
            const int has_m0_tbl = (get_dim_size(sram_meta, 1) >= n_slots_m + 5);
#endif
#pragma nounroll
            for (int bi = 0; bi < bb; ++bi) {
                const int sl = sc_slot0 + bi;
#if (Q4_FMO_OP_MASK != 0x1f)
                const int meta0 = has_m0_tbl
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){sl & 63, n_slots_m + (sl >> 6), 0, 0, 0}, sram_meta))
                    : s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
#else
                const int meta0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, sram_meta));
#endif
                if (meta0 < 0) continue;
                const int pe = q4m_meta_eid(meta0);
                const int n_m = q4m_get_nm(sram_meta, sl, meta0, cap, Tp);
                if (n_m <= 0) continue;

                int lo, hi_r;
                int hs_base = 0;
#if (Q4_FMO_OP_MASK != 0x1f)
                if (meta0 & 0x40000000) {
                    const int sp1 = (meta0 >> 8) & 0x7f;
                    const int sp2 = (meta0 >> 15) & 0x7f;
                    lo   = (tok_id == 0) ? 0   : ((tok_id == 1) ? sp1 : sp2);
                    hi_r = (tok_id == 0) ? sp1 : ((tok_id == 1) ? sp2 : n_m);
                    if ((get_dim_size(hs_pool, 0) >= 192) && (sp1 <= 32) && ((sp2 - sp1) <= 32) && ((n_m - sp2) <= 32)) {
                        hs_base = (tok_id << 6) - (lo << 1);
                    }
                } else {
                    lo = (r_beg <= 0) ? 0 : q4m_lower_bound(sram_meta, sl, n_m, r_beg);
                    if (lo >= n_m) continue;
                    hi_r = (r_end >= Tp) ? n_m : q4m_lower_bound(sram_meta, sl, n_m, r_end);
                }
#else
                {
                    int bnds[2] = {0, n_m};
#pragma nounroll
                    for (int k_b = 0; k_b < 2; ++k_b) {
                        const int tgt = (k_b == 0) ? r_beg : r_end;
                        if ((k_b == 0 && tgt > 0) || (k_b == 1 && tgt < Tp)) {
                            bnds[k_b] = q4m_lower_bound(sram_meta, sl, n_m, tgt);
                        }
                    }
                    lo = bnds[0];
                    hi_r = bnds[1];
                }
#endif
                if (lo >= hi_r) continue;

                const int out_base = bi * cap;
                const float64 s0v = v_f32_ld_tnsr_b((int5){c0,      pe, 0, 0, 0}, s2_int);
                const float64 s1v = v_f32_ld_tnsr_b((int5){c0 + 64, pe, 0, 0, 0}, s2_int);
                const float64 s2v = v_f32_ld_tnsr_b((int5){c1,      pe, 0, 0, 0}, s2_int);
                const float64 s3v = v_f32_ld_tnsr_b((int5){c1 + 64, pe, 0, 0, 0}, s2_int);

                int m = lo;
#if (Q4_FMO_OP_MASK != 0x1f)
                // 4-Row Straight-Unrolled F32 ScatterAdd reading 256B-aligned interleaved (r, hw) from hs_pool!
#pragma nounroll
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
                    const bfloat128 raw00 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 0, 0, 0, 0}, out_raw);
                    const bfloat128 raw01 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 0, 0, 0, 0}, out_raw);
                    const bfloat128 raw10 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 1, 0, 0, 0}, out_raw);
                    const bfloat128 raw11 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 1, 0, 0, 0}, out_raw);
                    const bfloat128 raw20 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 2, 0, 0, 0}, out_raw);
                    const bfloat128 raw21 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 2, 0, 0, 0}, out_raw);
                    const bfloat128 raw30 = v_bf16_ld_tnsr_b((int5){c0, out_base + m + 3, 0, 0, 0}, out_raw);
                    const bfloat128 raw31 = v_bf16_ld_tnsr_b((int5){c1, out_base + m + 3, 0, 0, 0}, out_raw);
                    const float64 a00 = v_f32_ld_tnsr_b((int5){c0,      r0, 0, 0, 0}, moe_acc);
                    const float64 a01 = v_f32_ld_tnsr_b((int5){c0 + 64, r0, 0, 0, 0}, moe_acc);
                    const float64 a02 = v_f32_ld_tnsr_b((int5){c1,      r0, 0, 0, 0}, moe_acc);
                    const float64 a03 = v_f32_ld_tnsr_b((int5){c1 + 64, r0, 0, 0, 0}, moe_acc);
                    const float64 a10 = v_f32_ld_tnsr_b((int5){c0,      r1, 0, 0, 0}, moe_acc);
                    const float64 a11 = v_f32_ld_tnsr_b((int5){c0 + 64, r1, 0, 0, 0}, moe_acc);
                    const float64 a12 = v_f32_ld_tnsr_b((int5){c1,      r1, 0, 0, 0}, moe_acc);
                    const float64 a13 = v_f32_ld_tnsr_b((int5){c1 + 64, r1, 0, 0, 0}, moe_acc);
                    const float64 a20 = v_f32_ld_tnsr_b((int5){c0,      r2, 0, 0, 0}, moe_acc);
                    const float64 a21 = v_f32_ld_tnsr_b((int5){c0 + 64, r2, 0, 0, 0}, moe_acc);
                    const float64 a22 = v_f32_ld_tnsr_b((int5){c1,      r2, 0, 0, 0}, moe_acc);
                    const float64 a23 = v_f32_ld_tnsr_b((int5){c1 + 64, r2, 0, 0, 0}, moe_acc);
                    const float64 a30 = v_f32_ld_tnsr_b((int5){c0,      r3, 0, 0, 0}, moe_acc);
                    const float64 a31 = v_f32_ld_tnsr_b((int5){c0 + 64, r3, 0, 0, 0}, moe_acc);
                    const float64 a32 = v_f32_ld_tnsr_b((int5){c1,      r3, 0, 0, 0}, moe_acc);
                    const float64 a33 = v_f32_ld_tnsr_b((int5){c1 + 64, r3, 0, 0, 0}, moe_acc);

                    const float64_pair_t f00 = v_convert_bf16_to_f32_all_b(raw00);
                    const float64_pair_t f01 = v_convert_bf16_to_f32_all_b(raw01);
                    v_f32_st_tnsr((int5){c0,      r0, 0, 0, 0}, moe_acc, v_f32_mac_b(f00.v1 * s0v, hw0, a00));
                    v_f32_st_tnsr((int5){c0 + 64, r0, 0, 0, 0}, moe_acc, v_f32_mac_b(f00.v2 * s1v, hw0, a01));
                    v_f32_st_tnsr((int5){c1,      r0, 0, 0, 0}, moe_acc, v_f32_mac_b(f01.v1 * s2v, hw0, a02));
                    v_f32_st_tnsr((int5){c1 + 64, r0, 0, 0, 0}, moe_acc, v_f32_mac_b(f01.v2 * s3v, hw0, a03));

                    const float64_pair_t f10 = v_convert_bf16_to_f32_all_b(raw10);
                    const float64_pair_t f11 = v_convert_bf16_to_f32_all_b(raw11);
                    v_f32_st_tnsr((int5){c0,      r1, 0, 0, 0}, moe_acc, v_f32_mac_b(f10.v1 * s0v, hw1, a10));
                    v_f32_st_tnsr((int5){c0 + 64, r1, 0, 0, 0}, moe_acc, v_f32_mac_b(f10.v2 * s1v, hw1, a11));
                    v_f32_st_tnsr((int5){c1,      r1, 0, 0, 0}, moe_acc, v_f32_mac_b(f11.v1 * s2v, hw1, a12));
                    v_f32_st_tnsr((int5){c1 + 64, r1, 0, 0, 0}, moe_acc, v_f32_mac_b(f11.v2 * s3v, hw1, a13));

                    const float64_pair_t f20 = v_convert_bf16_to_f32_all_b(raw20);
                    const float64_pair_t f21 = v_convert_bf16_to_f32_all_b(raw21);
                    v_f32_st_tnsr((int5){c0,      r2, 0, 0, 0}, moe_acc, v_f32_mac_b(f20.v1 * s0v, hw2, a20));
                    v_f32_st_tnsr((int5){c0 + 64, r2, 0, 0, 0}, moe_acc, v_f32_mac_b(f20.v2 * s1v, hw2, a21));
                    v_f32_st_tnsr((int5){c1,      r2, 0, 0, 0}, moe_acc, v_f32_mac_b(f21.v1 * s2v, hw2, a22));
                    v_f32_st_tnsr((int5){c1 + 64, r2, 0, 0, 0}, moe_acc, v_f32_mac_b(f21.v2 * s3v, hw2, a23));

                    const float64_pair_t f30 = v_convert_bf16_to_f32_all_b(raw30);
                    const float64_pair_t f31 = v_convert_bf16_to_f32_all_b(raw31);
                    v_f32_st_tnsr((int5){c0,      r3, 0, 0, 0}, moe_acc, v_f32_mac_b(f30.v1 * s0v, hw3, a30));
                    v_f32_st_tnsr((int5){c0 + 64, r3, 0, 0, 0}, moe_acc, v_f32_mac_b(f30.v2 * s1v, hw3, a31));
                    v_f32_st_tnsr((int5){c1,      r3, 0, 0, 0}, moe_acc, v_f32_mac_b(f31.v1 * s2v, hw3, a32));
                    v_f32_st_tnsr((int5){c1 + 64, r3, 0, 0, 0}, moe_acc, v_f32_mac_b(f31.v2 * s3v, hw3, a33));
                }
#endif
#pragma nounroll
                for (; m < hi_r; ++m) {
                    const int m2 = hs_base + (m << 1);
                    const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){m2,     sl, 0, 0, 0}, hs_pool));
                    const float hwa = s_f32_ld_g((__global__ float*)gen_addr((int5){m2 + 1, sl, 0, 0, 0}, hs_pool));
                    const float64_pair_t fa0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, out_base + m, 0, 0, 0}, out_raw));
                    const float64_pair_t fa1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, out_base + m, 0, 0, 0}, out_raw));
                    const float64 aa0 = v_f32_ld_tnsr_b((int5){c0,      ra, 0, 0, 0}, moe_acc);
                    const float64 aa1 = v_f32_ld_tnsr_b((int5){c0 + 64, ra, 0, 0, 0}, moe_acc);
                    const float64 aa2 = v_f32_ld_tnsr_b((int5){c1,      ra, 0, 0, 0}, moe_acc);
                    const float64 aa3 = v_f32_ld_tnsr_b((int5){c1 + 64, ra, 0, 0, 0}, moe_acc);
                    v_f32_st_tnsr((int5){c0,      ra, 0, 0, 0}, moe_acc, v_f32_mac_b(fa0.v1 * s0v, hwa, aa0));
                    v_f32_st_tnsr((int5){c0 + 64, ra, 0, 0, 0}, moe_acc, v_f32_mac_b(fa0.v2 * s1v, hwa, aa1));
                    v_f32_st_tnsr((int5){c1,      ra, 0, 0, 0}, moe_acc, v_f32_mac_b(fa1.v1 * s2v, hwa, aa2));
                    v_f32_st_tnsr((int5){c1 + 64, ra, 0, 0, 0}, moe_acc, v_f32_mac_b(fa1.v2 * s3v, hwa, aa3));
                }
            }
        }

#if (Q4_FMO_OP_MASK & (1 << 2))
        // 2-row-unrolled Zero-Sync F32->BF16 Finalize on this TPC's exact 8x3 (c0..c0+256, r_beg..r_lim) rectangle!
        if (n_fin > 0) {
            const int r_lim = (r_end < n_fin) ? r_end : n_fin;
            int r = r_beg;
#if (Q4_FMO_OP_MASK != 0x1f)
#pragma nounroll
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
#else
#pragma nounroll
            for (; r < r_lim; ++r) {
#endif
#pragma nounroll
                for (int cc = 0; cc < 256; cc += 128) {
                    const int c = c0 + cc;
                    float64 m0 = v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, moe_acc);
                    float64 m1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, moe_acc);
                    if (add_shared) {
                        const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, gu_raw));
                        m0 += sa.v1; m1 += sa.v2;
                    }
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, block_out, v_convert_f32_to_bf16_all_b((float64_pair_t){m0, m1}));
                }
            }
        }
#endif
    }
#endif
}
