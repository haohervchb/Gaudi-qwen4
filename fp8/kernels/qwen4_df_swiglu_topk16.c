// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-Dflash2 SwiGLU (I=6144) + 24-TPC Exact Top-16 Candidate Extractor (`V = 248320`, `7` draft rows).
//   LUT-free (uses_hw_lut = 0), < 32 KiB .text per compiled variant.
//
// Compile variants via -DDF_ST_MODE:
//   DF_ST_MODE=1 (`qwen4_df_swiglu.o`):
//     Fused SwiGLU (`silu(gate) * up`, I=6144) + Optional FP8 Dequant (`sx * sw_int`) + BF16 / Gaudi2-Safe FP8 Quant.
//     Tensors: 0 in_gu BF16 [12288, R], 1 dq_sx F32 [1, R], 2 dq_sw F32 [12288],
//              3 out_bf16 BF16 [6144, R], 4 out_f8 F8 [6144, R], 5 out_sx F32 [1, R]
//     SRFs: S0 p0 (unused), S1 p1 (unused), S2 flags (bit 0: fold_dq, bit 1: write_bf16, bit 2: do_fp8)
//
//   DF_ST_MODE=2 (`qwen4_df_topk16.o`):
//     100% Pure-VRF VLM-Cached Exact 32-bit FP32 Radix-4 Top-16 + Dual Hardware Squeeze-Store (`st_tnsr_sqz`):
//     - Stage 1 (flags & 1 == 0): 24-TPC partitioned exact Top-16 (0 V->S, 0 SRAM reloads, 100% exact on ties & negatives!).
//         Grid R = n_rows * n_parts (e.g. 7 * 24 = 168 items = 7 waves on 24 TPCs; max 81 tiles/part <= 112 VLM slots!).
//         Tensors: 0 logits BF16 [V_tile, n_rows], 1 dq_sx F32 [1, R_sx], 2 dq_sw F32 [V_tile] (pre-interleaved s_int),
//                  3 out_vals F32 [64, n_parts_total, n_rows], 4 out_ids I32 [64, n_parts_total, n_rows], 5 dummy
//         SRFs: S0 p0 = vocab_off (e.g. tile_idx * V_tile),
//               S1 p1 = (n_parts_per_tile << 16) | (part_out_base << 8) | sx_row_off,
//               S2 flags (bit 0 = 0 [Stage 1], bit 1 = fold_dq)
//     - Stage 2 (flags & 1 == 1): Exact Top-16 merge across `n_parts_total` partials -> sorted descending [16, n_rows]!
//         Grid R = n_rows (7 TPCs, 1 per draft row!).
//         Tensors: 0 part_vals F32 [64, n_parts_total, n_rows], 1 part_ids I32 [64, n_parts_total, n_rows], 2 dummy,
//                  3 out_vals F32 [16, n_rows], 4 out_ids I32 [16, n_rows], 5 dummy
//         SRFs: S0 p0 = n_parts_total, S1 p1 = 0, S2 flags = 1 [Stage 2]
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DF_ST_MODE
#define DF_ST_MODE 1
#endif

#if (DF_ST_MODE == 1)
__local__ bfloat128 dfs_buf[48];  // 48 * 128 BF16 = 6144 elems = 12 KiB VLM (small_vlm = 1!)

static inline minifloat256 dfs_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}
#endif

#if (DF_ST_MODE == 2)
#define DFT_CACHE_TILES 112  // 112 * 128 = 14,336 elems/part (56 KiB VLM < 64 KiB Gaudi2 VLM; V=248320/24 = 81 tiles!)

__local__ ushort128 dft_hi_cache[DFT_CACHE_TILES];  // 28 KiB VLM
__local__ ushort128 dft_lo_cache[DFT_CACHE_TILES];  // 28 KiB VLM

__local__ float dft_top_v[16];  // 64 B SLM (Stage 2)
__local__ int   dft_top_i[16];  // 64 B SLM (Stage 2)
__local__ float dft_min_v;
__local__ int   dft_min_i;
__local__ int   dft_min_k;

static inline ushort128 dft_pack_u16_lo64(uint64 x) {
    const ushort128 s = *((const ushort128*)&x);
    ushort128 pk = v_u16_pack_b(s, SW_GROUP_0 | SW_STRIDE_2, s);
    pk = v_u16_pack_b(s, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline ushort128 dft_pack_u16_128(uint64 u0, uint64 u1) {
    ushort128 p0 = dft_pack_u16_lo64(u0);
    const ushort128 p1 = dft_pack_u16_lo64(u1);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_u16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// IEEE-754 F32 -> monotonic unsigned int32 (exact total order for all finite floats including negatives!)
static inline uint64 dft_f32_to_ord_u32(float64 x) {
    const int64 bits = as_int64(x);
    const uint64 mask = as_uint64(bits >> 31) | (uint64)0x80000000u;
    return as_uint64(bits) ^ mask;
}

// Exact inverse: monotonic unsigned int32 -> IEEE-754 F32 bit pattern (as int64 for st_tnsr_sqz!)
static inline int64 dft_ord_u32_to_f32_bits(uint64 u) {
    const int64 s = ~(as_int64(u) >> 31);
    const uint64 mask = as_uint64(s) | (uint64)0x80000000u;
    return as_int64(u ^ mask);
}

static inline int64 dft_sum_bcast_i32(int64 v, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, sh4, 0, 0);
    v += v_i32_shuffle_b(v, sh2, 0, 0);
    v += v_i32_shuffle_b(v, sh1, 0, 0);
    return v;
}

#define DFT_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                         \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                           \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                           \
    (V0) += v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V1) += v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V2) += v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0);                                              \
    (V0) += v_i32_shuffle_b((V0), (SH4), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH4), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH4), 0, 0);                                                                \
    (V0) += v_i32_shuffle_b((V0), (SH2), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH2), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH2), 0, 0);                                                                \
    (V0) += v_i32_shuffle_b((V0), (SH1), 0, 0);                                                                \
    (V1) += v_i32_shuffle_b((V1), (SH1), 0, 0);                                                                \
    (V2) += v_i32_shuffle_b((V2), (SH1), 0, 0);                                                                \
} while (0)

#define DFT_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                                 \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                                 \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define DFT_SHUF_U16(X, MAP)                                                                                   \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))
#define DFT_SHR_MAP(BYTES) (grp_b | ((lane_1b - (unsigned char)(BYTES)) & (unsigned char)31u))

#define DFT_EXACT_TAKE(IS_GT, IS_EQ, TAKE_OUT) do {                                                            \
    const ushort128 eqc__ = v_u16_mov_vb((ushort128)1u, 0, z16, (IS_EQ), 0);                                   \
    ushort128 ps__ = eqc__;                                                                                    \
    ps__ = v_u16_add_vb(ps__, DFT_SHUF_U16(ps__, DFT_SHR_MAP(2)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u), 0); \
    ps__ = v_u16_add_vb(ps__, DFT_SHUF_U16(ps__, DFT_SHR_MAP(4)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u), 0); \
    ps__ = v_u16_add_vb(ps__, DFT_SHUF_U16(ps__, DFT_SHR_MAP(8)),  0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u), 0); \
    ps__ = v_u16_add_vb(ps__, DFT_SHUF_U16(ps__, DFT_SHR_MAP(16)), 0, ps__, v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u), 0); \
    const ushort128 gtot__ = DFT_SHUF_U16(ps__, sh_bcast15);                                                   \
    const ushort128 gsw__ = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                            \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                                       \
    ushort128 dgt__ = gtot__ + gsw__;                                                                          \
    dgt__ += DFT_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                            \
    dgt__ += DFT_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                            \
    ps__ += DFT_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                             \
    const ushort128 pseq__ = ps__ - eqc__;                                                                     \
    const ushort128 toteq__ = DFT_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                           \
    (TAKE_OUT) = (IS_GT) | ((IS_EQ) & v_u16_cmp_less_b(pseq__, rem_eq_v));                                     \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq__, rem_eq_v - toteq__, z16);                                \
} while (0)

static inline void dft_reset(float ninf_s) {
#pragma nounroll
    for (int k = 0; k < 16; ++k) {
        dft_top_v[k] = ninf_s;
        dft_top_i[k] = 0x7fffffff;
    }
    dft_min_v = ninf_s;
    dft_min_i = 0x7fffffff;
    dft_min_k = 0;
}

static inline void dft_insert(float v, int idx) {
    if (v > dft_min_v || (v == dft_min_v && idx < dft_min_i)) {
        dft_top_v[dft_min_k] = v;
        dft_top_i[dft_min_k] = idx;
        float mv = dft_top_v[0];
        int   mi = dft_top_i[0];
        int   mk = 0;
#pragma nounroll
        for (int k = 1; k < 16; ++k) {
            const float tv = dft_top_v[k];
            const int   ti = dft_top_i[k];
            if (tv < mv || (tv == mv && ti > mi)) {
                mv = tv; mi = ti; mk = k;
            }
        }
        dft_min_v = mv;
        dft_min_i = mi;
        dft_min_k = mk;
    }
}

static inline void dft_sort_desc(void) {
#pragma nounroll
    for (int a = 1; a < 16; ++a) {
        const float kv = dft_top_v[a];
        const int   ki = dft_top_i[a];
        int b = a - 1;
        while (b >= 0 && (dft_top_v[b] < kv || (dft_top_v[b] == kv && dft_top_i[b] > ki))) {
            dft_top_v[b + 1] = dft_top_v[b];
            dft_top_i[b + 1] = dft_top_i[b];
            --b;
        }
        dft_top_v[b + 1] = kv;
        dft_top_i[b + 1] = ki;
    }
}
#endif

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
          int p0, int p1, int flags) {
    (void)t5; (void)p0; (void)p1;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#if (DF_ST_MODE == 1)
    // ---- SwiGLU (I = 6144) + Optional FP8 Dequant + BF16 / Gaudi2-Safe FP8 Quant ----
    const int fold_dq    = flags & 1;
    const int write_bf16 = (flags >> 1) & 1;
    const int do_fp8     = (flags >> 2) & 1;
    const int I = get_dim_size(t0, 0) >> 1;  // 6144
    const int NQ256 = I >> 8;                // 24

    for (int r = start[1]; r < end[1]; ++r) {
        float64 mx0 = 0.0f, mx1 = 0.0f;
        if (fold_dq) {
            const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, t1));
#pragma nounroll
            for (int q = 0; q < NQ256; ++q) {
                const int c0 = q << 8;
                const int c1 = c0 + 128;
                const int idx0 = q << 1;
                float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, t0));
                float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1,     r, 0, 0, 0}, t0));
                float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, t0));
                float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, t0));
                g0.v1 *= xs * v_f32_ld_tnsr_b((int5){c0,          0, 0, 0, 0}, t2);
                g0.v2 *= xs * v_f32_ld_tnsr_b((int5){c0 + 64,     0, 0, 0, 0}, t2);
                g1.v1 *= xs * v_f32_ld_tnsr_b((int5){c1,          0, 0, 0, 0}, t2);
                g1.v2 *= xs * v_f32_ld_tnsr_b((int5){c1 + 64,     0, 0, 0, 0}, t2);
                u0.v1 *= xs * v_f32_ld_tnsr_b((int5){I + c0,      0, 0, 0, 0}, t2);
                u0.v2 *= xs * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, t2);
                u1.v1 *= xs * v_f32_ld_tnsr_b((int5){I + c1,      0, 0, 0, 0}, t2);
                u1.v2 *= xs * v_f32_ld_tnsr_b((int5){I + c1 + 64, 0, 0, 0, 0}, t2);
                g0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0));
                g1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g1));
                u0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0));
                u1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u1));

                float64 s0e, s0o, s1e, s1o;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0e, s0o, s1e, s1o);
                float64_pair_t h0 = {s0e * u0.v1, s0o * u0.v2};
                float64_pair_t h1 = {s1e * u1.v1, s1o * u1.v2};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(h0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(h1);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, t3, b0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, t3, b1);
                }
                if (do_fp8) {
                    dfs_buf[idx0]     = b0;
                    dfs_buf[idx0 + 1] = b1;
                    const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                    mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                    mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                }
            }
        } else {
#pragma nounroll
            for (int q = 0; q < NQ256; ++q) {
                const int c0 = q << 8;
                const int c1 = c0 + 128;
                const int idx0 = q << 1;
                const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,     r, 0, 0, 0}, t0));
                const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1,     r, 0, 0, 0}, t0));
                const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, t0));
                const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, t0));
                float64 s0e, s0o, s1e, s1o;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0e, s0o, s1e, s1o);
                float64_pair_t h0 = {s0e * u0.v1, s0o * u0.v2};
                float64_pair_t h1 = {s1e * u1.v1, s1o * u1.v2};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(h0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(h1);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, t3, b0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, t3, b1);
                }
                if (do_fp8) {
                    dfs_buf[idx0]     = b0;
                    dfs_buf[idx0 + 1] = b1;
                    const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                    mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                    mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                }
            }
        }
        if (do_fp8) {
            const float64 amax = dm_row_max(v_f32_max_b(mx0, mx1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t5, sc_p.v1, 0, 0);
#pragma nounroll
            for (int q = 0; q < NQ256; ++q) {
                const int idx0 = q << 1;
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfs_buf[idx0]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfs_buf[idx0 + 1]);
                v_f8_st_tnsr((int5){q << 8, r, 0, 0, 0}, t4, dfs_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
#endif

#if (DF_ST_MODE == 2)
    // ---- Exact 24-TPC Top-16 Candidate Extractor (Stage 1: VLM-Cached Radix-4 + Dual Squeeze; Stage 2: Exact Merge) ----
    const int stage   = flags & 1;
    const int fold_dq = (flags >> 1) & 1;
    const float ninf_s = -3.402823466e38f;

    if (stage == 0) {
        const int V = get_dim_size(t0, 0);
        const int n_blks = V >> 7;
        const int vocab_off = p0;
        const int n_parts = ((p1 >> 16) & 0xff) > 0 ? ((p1 >> 16) & 0xff) : 24;
        const int part_out_base = (p1 >> 8) & 0xff;
        const int sx_row_off = p1 & 0xff;

        const uint64 lanes_u = read_lane_id_4b_b();
        const int64 lane2x = as_int64(lanes_u) << 1;
        const uint64 l8_u = lanes_u & 7u;
        const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 sh4 = *((const uchar256*)&sh4_u);
        const uchar256 sh2 = *((const uchar256*)&sh2_u);
        const uchar256 sh1 = *((const uchar256*)&sh1_u);

        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
        const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 z16 = (ushort128)0u;
        const bool128 all_true128 = v_u16_cmp_eq_b(z16, z16);

        int sqz_pair = 0;

        for (int work = start[1]; work < end[1]; ++work) {
            const int r    = work / n_parts;
            const int part = work - r * n_parts;
            const int b_beg = (n_blks * part) / n_parts;
            const int b_end = (n_blks * (part + 1)) / n_parts;
            const int n_tiles = b_end - b_beg;
            const int c_beg = b_beg << 7;
            const int dst_part = part_out_base + part;

            if (n_tiles <= 0) {
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    s_f32_st_g((__global__ float*)gen_addr((int5){k, dst_part, r, 0, 0}, t3), ninf_s);
                    s_i32_st_g((__global__ int*)  gen_addr((int5){k, dst_part, r, 0, 0}, t4), 0x7fffffff);
                }
                continue;
            }

            float64 xs = 1.0f;
            if (fold_dq) {
                xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + sx_row_off, 0, 0, 0}, t1));
            }

            // Pass 0: Load all `n_tiles` ONCE into VLM `(hi16, lo16)` + accumulate shift=14 radix counts!
            const ushort128 tr1_14 = (ushort128)0x4000u;
            const ushort128 tr2_14 = (ushort128)0x8000u;
            const ushort128 tr3_14 = (ushort128)0xc000u;
            short128 r1_14 = 0, r2_14 = 0, r3_14 = 0;
            const int n_t = (n_tiles <= DFT_CACHE_TILES) ? n_tiles : DFT_CACHE_TILES;

            if (fold_dq) {
#pragma nounroll
                for (int ti = 0; ti < n_t; ++ti) {
                    const int c = c_beg + (ti << 7);
                    const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    const float64 ve = a.v1 * (xs * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, t2));
                    const float64 vo = a.v2 * (xs * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2));
                    const uint64 u0 = dft_f32_to_ord_u32(ve);
                    const uint64 u1 = dft_f32_to_ord_u32(vo);
                    const ushort128 hi = dft_pack_u16_128(u0 >> 16, u1 >> 16);
                    dft_hi_cache[ti] = hi;
                    dft_lo_cache[ti] = dft_pack_u16_128(u0, u1);
                    r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, v_u16_cmp_geq_b(hi, tr1_14), 0);
                    r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, v_u16_cmp_geq_b(hi, tr2_14), 0);
                    r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, v_u16_cmp_geq_b(hi, tr3_14), 0);
                }
            } else {
#pragma nounroll
                for (int ti = 0; ti < n_t; ++ti) {
                    const int c = c_beg + (ti << 7);
                    const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    const uint64 u0 = dft_f32_to_ord_u32(a.v1);
                    const uint64 u1 = dft_f32_to_ord_u32(a.v2);
                    const ushort128 hi = dft_pack_u16_128(u0 >> 16, u1 >> 16);
                    dft_hi_cache[ti] = hi;
                    dft_lo_cache[ti] = dft_pack_u16_128(u0, u1);
                    r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, v_u16_cmp_geq_b(hi, tr1_14), 0);
                    r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, v_u16_cmp_geq_b(hi, tr2_14), 0);
                    r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, v_u16_cmp_geq_b(hi, tr3_14), 0);
                }
            }

            // 2-Level Pure-VRF VLM-Resident Radix-4 Threshold Search (exact K = 16; 2x-unrolled VLM loops!)
            ushort128 th_hi16 = z16;
            ushort128 th_lo16 = z16;
            int64 target_v = (int64)16;
            const int n_t2 = n_t & ~1;
            const int n_levels = fold_dq ? 2 : 1;

#pragma nounroll
            for (int level = 0; level < n_levels; ++level) {
                uint64 th_u = 0;
#pragma nounroll
                for (int shift = 14; shift >= 0; shift -= 2) {
                    const uint64 t1_32 = th_u | ((uint64)1u << shift);
                    const uint64 t2_32 = th_u | ((uint64)2u << shift);
                    const uint64 t3_32 = th_u | ((uint64)3u << shift);
                    short128 c1 = 0, c2 = 0, c3 = 0;
                    if (level == 0 && shift == 14) {
                        c1 = r1_14; c2 = r2_14; c3 = r3_14;
                    } else {
                        const uint64 t1_d = t1_32 | (t1_32 << 16);
                        const uint64 t2_d = t2_32 | (t2_32 << 16);
                        const uint64 t3_d = t3_32 | (t3_32 << 16);
                        const ushort128 tr1 = *((const ushort128*)&t1_d);
                        const ushort128 tr2 = *((const ushort128*)&t2_d);
                        const ushort128 tr3 = *((const ushort128*)&t3_d);
                        short128 c1b = 0, c2b = 0, c3b = 0;
                        if (level == 0) {
#pragma nounroll
                            for (int ti = 0; ti < n_t2; ti += 2) {
                                const ushort128 kv0 = dft_hi_cache[ti];
                                const ushort128 kv1 = dft_hi_cache[ti + 1];
                                c1  = v_i16_add_vb(c1,  1, 0, c1,  v_u16_cmp_geq_b(kv0, tr1), 0);
                                c2  = v_i16_add_vb(c2,  1, 0, c2,  v_u16_cmp_geq_b(kv0, tr2), 0);
                                c3  = v_i16_add_vb(c3,  1, 0, c3,  v_u16_cmp_geq_b(kv0, tr3), 0);
                                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(kv1, tr1), 0);
                                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(kv1, tr2), 0);
                                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(kv1, tr3), 0);
                            }
                            if (n_t & 1) {
                                const ushort128 kv = dft_hi_cache[n_t2];
                                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(kv, tr1), 0);
                                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(kv, tr2), 0);
                                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(kv, tr3), 0);
                            }
                        } else {
#pragma nounroll
                            for (int ti = 0; ti < n_t2; ti += 2) {
                                const bool128 em0 = v_u16_cmp_eq_b(dft_hi_cache[ti],     th_hi16);
                                const bool128 em1 = v_u16_cmp_eq_b(dft_hi_cache[ti + 1], th_hi16);
                                const ushort128 kv0 = dft_lo_cache[ti];
                                const ushort128 kv1 = dft_lo_cache[ti + 1];
                                c1  = v_i16_add_vb(c1,  1, 0, c1,  em0 & v_u16_cmp_geq_b(kv0, tr1), 0);
                                c2  = v_i16_add_vb(c2,  1, 0, c2,  em0 & v_u16_cmp_geq_b(kv0, tr2), 0);
                                c3  = v_i16_add_vb(c3,  1, 0, c3,  em0 & v_u16_cmp_geq_b(kv0, tr3), 0);
                                c1b = v_i16_add_vb(c1b, 1, 0, c1b, em1 & v_u16_cmp_geq_b(kv1, tr1), 0);
                                c2b = v_i16_add_vb(c2b, 1, 0, c2b, em1 & v_u16_cmp_geq_b(kv1, tr2), 0);
                                c3b = v_i16_add_vb(c3b, 1, 0, c3b, em1 & v_u16_cmp_geq_b(kv1, tr3), 0);
                            }
                            if (n_t & 1) {
                                const bool128 em = v_u16_cmp_eq_b(dft_hi_cache[n_t2], th_hi16);
                                const ushort128 kv = dft_lo_cache[n_t2];
                                c1 = v_i16_add_vb(c1, 1, 0, c1, em & v_u16_cmp_geq_b(kv, tr1), 0);
                                c2 = v_i16_add_vb(c2, 1, 0, c2, em & v_u16_cmp_geq_b(kv, tr2), 0);
                                c3 = v_i16_add_vb(c3, 1, 0, c3, em & v_u16_cmp_geq_b(kv, tr3), 0);
                            }
                        }
                        c1 += c1b; c2 += c2b; c3 += c3b;
                    }
                    const int128 w1 = convert_short128_to_int128(c1, 0);
                    const int128 w2 = convert_short128_to_int128(c2, 0);
                    const int128 w3 = convert_short128_to_int128(c3, 0);
                    int64 s1 = w1.v1 + w1.v2;
                    int64 s2 = w2.v1 + w2.v2;
                    int64 s3 = w3.v1 + w3.v2;
                    DFT_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
                    th_u = v_u32_sel_geq_i32_b(s1, target_v, t1_32, th_u);
                    th_u = v_u32_sel_geq_i32_b(s2, target_v, t2_32, th_u);
                    th_u = v_u32_sel_geq_i32_b(s3, target_v, t3_32, th_u);
                }
                const uint64 th_d = th_u | (th_u << 16);
                const ushort128 th16 = *((const ushort128*)&th_d);
                if (level == 0) th_hi16 = th16;
                else            th_lo16 = th16;

                short128 gt_a = 0, gt_b = 0;
                if (level == 0) {
#pragma nounroll
                    for (int ti = 0; ti < n_t2; ti += 2) {
                        gt_a = v_i16_add_vb(gt_a, 1, 0, gt_a, v_u16_cmp_grt_b(dft_hi_cache[ti],     th16), 0);
                        gt_b = v_i16_add_vb(gt_b, 1, 0, gt_b, v_u16_cmp_grt_b(dft_hi_cache[ti + 1], th16), 0);
                    }
                    if (n_t & 1) gt_a = v_i16_add_vb(gt_a, 1, 0, gt_a, v_u16_cmp_grt_b(dft_hi_cache[n_t2], th16), 0);
                } else {
#pragma nounroll
                    for (int ti = 0; ti < n_t2; ti += 2) {
                        const bool128 em0 = v_u16_cmp_eq_b(dft_hi_cache[ti],     th_hi16);
                        const bool128 em1 = v_u16_cmp_eq_b(dft_hi_cache[ti + 1], th_hi16);
                        gt_a = v_i16_add_vb(gt_a, 1, 0, gt_a, em0 & v_u16_cmp_grt_b(dft_lo_cache[ti],     th16), 0);
                        gt_b = v_i16_add_vb(gt_b, 1, 0, gt_b, em1 & v_u16_cmp_grt_b(dft_lo_cache[ti + 1], th16), 0);
                    }
                    if (n_t & 1) {
                        const bool128 em = v_u16_cmp_eq_b(dft_hi_cache[n_t2], th_hi16);
                        gt_a = v_i16_add_vb(gt_a, 1, 0, gt_a, em & v_u16_cmp_grt_b(dft_lo_cache[n_t2], th16), 0);
                    }
                }
                const int128 gtw = convert_short128_to_int128(gt_a + gt_b, 0);
                const int64 gt_v = dft_sum_bcast_i32(gtw.v1 + gtw.v2, sh4, sh2, sh1);
                target_v = v_i32_max_b(target_v - gt_v, (int64)0);
            }
            if (!fold_dq) {
                // Exact BF16 lo16 is 0x0000 for non-negative (hi >= 0x8000) and 0xffff for negative (hi < 0x8000)!
                th_lo16 = v_u16_sel_geq_u16_b(th_hi16, (ushort128)0x8000u, (ushort128)0x0000u, (ushort128)0xffffu);
            }

            const uint64 rem_eq_32 = (uint64)target_v;
            const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
            ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

            // Final Single-Pass Dual Hardware Squeeze-Store -> EXACTLY 16 (val_f32_bits, id_i32) pairs!
            const int pair_id = sqz_pair++ & 1;
            const int5 dst_c = (int5){0, dst_part, r, 0, 0};
            if (pair_id == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else              { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

            const int64 base_off = (int64)(c_beg + vocab_off);
            (void)all_true128;

#pragma nounroll
            for (int ti = 0; ti < n_t; ++ti) {
                const ushort128 hi = dft_hi_cache[ti];
                const ushort128 lo = dft_lo_cache[ti];
                const bool128 igt_hi = v_u16_cmp_grt_b(hi, th_hi16);
                const bool128 ieq_hi = v_u16_cmp_eq_b(hi, th_hi16);
                const bool128 igt = igt_hi | (ieq_hi & v_u16_cmp_grt_b(lo, th_lo16));
                const bool128 ieq = ieq_hi & v_u16_cmp_eq_b(lo, th_lo16);
                bool128 tk;
                DFT_EXACT_TAKE(igt, ieq, tk);

                const short128 m16 = v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0);
                const int128 m32 = convert_short128_to_int128(m16, SW_LINEAR);
                const bool256 b_e = v_i8_cmp_neq_b(*((const char256*)&m32.v1), (char256)0);
                const bool256 b_o = v_i8_cmp_neq_b(*((const char256*)&m32.v2), (char256)0);

                // Reconstruct exact original IEEE-754 F32 bit patterns from (hi, lo) in VLM (0 SRAM reloads!)
                const uint128 hw = convert_ushort128_to_uint128(hi, SW_LINEAR);
                const uint128 lw = convert_ushort128_to_uint128(lo, SW_LINEAR);
                const int64 fbits_e = dft_ord_u32_to_f32_bits((hw.v1 << 16) | lw.v1);
                const int64 fbits_o = dft_ord_u32_to_f32_bits((hw.v2 << 16) | lw.v2);
                const int64 idx_e = base_off + (int64)(ti << 7) + lane2x;
                const int64 idx_o = idx_e + 1;

                if (pair_id == 0) {
                    v_i32_st_tnsr_sqz(dst_c, t3, 0, fbits_e, 0, b_e, 0);
                    v_i32_st_tnsr_sqz(dst_c, t3, 0, fbits_o, 0, b_o, 0);
                    v_i32_st_tnsr_sqz(dst_c, t4, 1, idx_e,   0, b_e, 0);
                    v_i32_st_tnsr_sqz(dst_c, t4, 1, idx_o,   0, b_o, 0);
                } else {
                    v_i32_st_tnsr_sqz(dst_c, t3, 2, fbits_e, 0, b_e, 0);
                    v_i32_st_tnsr_sqz(dst_c, t3, 2, fbits_o, 0, b_o, 0);
                    v_i32_st_tnsr_sqz(dst_c, t4, 3, idx_e,   0, b_e, 0);
                    v_i32_st_tnsr_sqz(dst_c, t4, 3, idx_o,   0, b_o, 0);
                }
            }
            if (pair_id == 0) {
                v_i32_st_tnsr_sqz(dst_c, t3, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t4, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
            } else {
                v_i32_st_tnsr_sqz(dst_c, t3, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, t4, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
            }
        }
    } else {
        // ---- Stage 2: Exact Top-16 Merge across `n_parts_total` partials -> sorted descending [16, n_rows] ----
        const int n_parts_tot = (p0 > 0) ? p0 : 24;
        for (int r = start[1]; r < end[1]; ++r) {
            dft_reset(ninf_s);
#pragma nounroll
            for (int p = 0; p < n_parts_tot; ++p) {
#pragma nounroll
                for (int k = 0; k < 16; ++k) {
                    const float v = s_f32_ld_g((__global__ float*)gen_addr((int5){k, p, r, 0, 0}, t0));
                    const int idx = s_i32_ld_g((__global__ int*)  gen_addr((int5){k, p, r, 0, 0}, t1));
                    dft_insert(v, idx);
                }
            }
            dft_sort_desc();
#pragma nounroll
            for (int k = 0; k < 16; ++k) {
                s_f32_st_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, t3), dft_top_v[k]);
                s_i32_st_g((__global__ int*)  gen_addr((int5){k, r, 0, 0, 0}, t4), dft_top_i[k]);
            }
        }
    }
#endif
}
