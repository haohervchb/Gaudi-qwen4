// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4-35B-A3B-Dflash2 QK-Norm + NeoX Full RoPE-128 + SWA-2048 Ring KV Scatter.
//   LUT-free (uses_hw_lut = 0), zero-shuffle linear BF16 load (`SW_UNPACK | SW_UNPCK_16_TO_32`), < 32 KiB .text.
//
// Modes (flags & 1):
//   Mode 0: Context KV Update (1 or 5 stacked layers -> SWA-2048 ring K_cache/V_cache [128, 2048, 2, 5])
//           Grid R = T_ctx * n_layers (idx -> t = idx / n_layers, li = idx % n_layers).
//           qkv_in BF16 [512 * n_layers, T_ctx] where layer li occupies [li*512 .. li*512+255 K, +256..+511 V].
//           k_norm F32 [128, n_layers] (UNSHIFTED * w!).
//           meta_or_pos I32 [T_ctx]: exact sequence position per context token (< 0 skips scatter).
//   Mode 1: Draft Block QKV (single layer, T_blk = 8, 16Q/2KV -> 16 items: item = t*2 + kh for t=0..7, kh=0..1)
//           qkv_in BF16 [2560, 8] ([Q(16*128=2048), K(2*128=256), V(2*128=256)]).
//           q_norm F32 [128], k_norm F32 [128] (UNSHIFTED * w!).
//           meta_or_pos I32 [4]: {ctx_len, rope_base_pos, causal, swa_window}; pos(t) = rope_base_pos + t.
//           Writes Q_blk BF16 [128, 8, 8, 2] ([D=128, g=0..7, t=0..7, kh=0..1]),
//                  K_blk BF16 [128, 8, 2], V_blk BF16 [128, 8, 2] (ctx_kv untouched!).
//
// Tensors (11 <= 16 TPC limit, dim 0 fastest):
//   0  qkv_in      BF16 [2560, R] (or [512, R] if n_layers=1)
//   1  q_norm      F32  [128] (Mode 1; dummy in Mode 0)
//   2  k_norm      F32  [128, n_layers] (Mode 0) or [128] (Mode 1)
//   3  dq_sx       F32  [1, R] (if fold_dq=1)
//   4  dq_sw       F32  [2560] (linear column scale `s`, NOT interleaved, if fold_dq=1)
//   5  cos_tab     F32  [64, max_rope_seq]
//   6  sin_tab     F32  [64, max_rope_seq]
//   7  meta_or_pos I32  [T_ctx] (Mode 0) or I32 [4] (Mode 1)
//   8  q_blk_out   BF16 [128, 8, 8, 2] (Mode 1; dummy in Mode 0)
//   9  k_out       BF16 [128, 2048, 2, 5] (Mode 0) or BF16 [128, 8, 2] (Mode 1)
//   10 v_out       BF16 [128, 2048, 2, 5] (Mode 0) or BF16 [128, 8, 2] (Mode 1)
//
// Scalar SRFs:
//   S0 float eps      (1e-6f)
//   S1 int   n_layers (Mode 0: 5 for stacked kv5, or 1 for single layer; Mode 1: unused)
//   S2 int   layer_id (Mode 0 with n_layers=1: target layer index 0..4; otherwise 0)
//   S3 int   flags    (bit 0: mode [0=ctx_kv, 1=draft_qkv]; bit 1: fold_dq)
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 df_qk_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

static inline bfloat128 df_qk_norm_rope128(float64 lo, float64 hi,
                                           float64 nw_lo, float64 nw_hi,
                                           float64 c_v, float64 s_v, float eps) {
    const float64 sum_sq = dm_row_sum(v_f32_mac_b(lo, lo, hi * hi));
    const float64 rrms = dm_rsqrt(sum_sq * (1.0f / 128.0f) + eps);
    const float64 n_lo = dm_bf16_round64((lo * rrms) * nw_lo);
    const float64 n_hi = dm_bf16_round64((hi * rrms) * nw_hi);
    const float64 r_lo = n_lo * c_v - n_hi * s_v;
    const float64 r_hi = n_hi * c_v + n_lo * s_v;
    return dm_f32_pair_to_bf16_linear(r_lo, r_hi);
}

static inline void df_ctx_kv_one_head(int kh, int base_col, int t, int slot, int dst_li,
                                      int fold_dq, float64 xs,
                                      float64 kn_lo, float64 kn_hi, float64 c_v, float64 s_v, float eps,
                                      tensor qkv_in, tensor dq_sw, tensor k_out, tensor v_out) {
    const int kcol = base_col + (kh << 7);
    const int vcol = base_col + 256 + (kh << 7);

    float64 klo = df_qk_ld_bf16_lin64((int5){kcol,      t, 0, 0, 0}, qkv_in);
    float64 khi = df_qk_ld_bf16_lin64((int5){kcol + 64, t, 0, 0, 0}, qkv_in);
    if (fold_dq) {
        klo = dm_bf16_round64(klo * (xs * v_f32_ld_tnsr_b((int5){kcol,      0, 0, 0, 0}, dq_sw)));
        khi = dm_bf16_round64(khi * (xs * v_f32_ld_tnsr_b((int5){kcol + 64, 0, 0, 0, 0}, dq_sw)));
    }
    v_bf16_st_tnsr((int5){0, slot, kh, dst_li, 0}, k_out,
                   df_qk_norm_rope128(klo, khi, kn_lo, kn_hi, c_v, s_v, eps));

    if (fold_dq) {
        float64 vlo = df_qk_ld_bf16_lin64((int5){vcol,      t, 0, 0, 0}, qkv_in);
        float64 vhi = df_qk_ld_bf16_lin64((int5){vcol + 64, t, 0, 0, 0}, qkv_in);
        vlo *= xs * v_f32_ld_tnsr_b((int5){vcol,      0, 0, 0, 0}, dq_sw);
        vhi *= xs * v_f32_ld_tnsr_b((int5){vcol + 64, 0, 0, 0, 0}, dq_sw);
        v_bf16_st_tnsr((int5){0, slot, kh, dst_li, 0}, v_out, dm_f32_pair_to_bf16_linear(vlo, vhi));
    } else {
        v_bf16_st_tnsr((int5){0, slot, kh, dst_li, 0}, v_out, v_bf16_ld_tnsr_b((int5){vcol, t, 0, 0, 0}, qkv_in));
    }
}

static inline void df_draft_qkv_range(int s_beg, int s_end, int fold_dq, int max_rope, float eps,
                                      tensor qkv_in, tensor q_norm, tensor k_norm, tensor dq_sx, tensor dq_sw,
                                      tensor cos_tab, tensor sin_tab, tensor meta_or_pos,
                                      tensor q_blk_out, tensor k_out, tensor v_out) {
    const int rope_base = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, meta_or_pos));
    const float64 qn_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, q_norm);
    const float64 qn_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, q_norm);
    const float64 kn_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, k_norm);
    const float64 kn_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, k_norm);

    for (int item = s_beg; item < s_end; ++item) {
        const int kh = item >> 3;
        const int t  = item & 7;
        int rpos = rope_base + t;
        if (rpos < 0) rpos = 0;
        if (rpos > max_rope) rpos = max_rope;

        const float64 c_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, cos_tab);
        const float64 s_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, sin_tab);

        float64 xs = 1.0f;
        if (fold_dq) {
            xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, dq_sx));
        }

        const int q_base = kh << 10;
#pragma nounroll
        for (int g = 0; g < 8; ++g) {
            const int qcol = q_base + (g << 7);
            float64 qlo = df_qk_ld_bf16_lin64((int5){qcol,      t, 0, 0, 0}, qkv_in);
            float64 qhi = df_qk_ld_bf16_lin64((int5){qcol + 64, t, 0, 0, 0}, qkv_in);
            if (fold_dq) {
                qlo = dm_bf16_round64(qlo * (xs * v_f32_ld_tnsr_b((int5){qcol,      0, 0, 0, 0}, dq_sw)));
                qhi = dm_bf16_round64(qhi * (xs * v_f32_ld_tnsr_b((int5){qcol + 64, 0, 0, 0, 0}, dq_sw)));
            }
            v_bf16_st_tnsr((int5){0, g, t, kh, 0}, q_blk_out,
                           df_qk_norm_rope128(qlo, qhi, qn_lo, qn_hi, c_v, s_v, eps));
        }

        const int kcol = 2048 + (kh << 7);
        const int vcol = 2304 + (kh << 7);
        float64 klo = df_qk_ld_bf16_lin64((int5){kcol,      t, 0, 0, 0}, qkv_in);
        float64 khi = df_qk_ld_bf16_lin64((int5){kcol + 64, t, 0, 0, 0}, qkv_in);
        if (fold_dq) {
            klo = dm_bf16_round64(klo * (xs * v_f32_ld_tnsr_b((int5){kcol,      0, 0, 0, 0}, dq_sw)));
            khi = dm_bf16_round64(khi * (xs * v_f32_ld_tnsr_b((int5){kcol + 64, 0, 0, 0, 0}, dq_sw)));
        }
        v_bf16_st_tnsr((int5){0, t, kh, 0, 0}, k_out,
                       df_qk_norm_rope128(klo, khi, kn_lo, kn_hi, c_v, s_v, eps));

        if (fold_dq) {
            float64 vlo = df_qk_ld_bf16_lin64((int5){vcol,      t, 0, 0, 0}, qkv_in);
            float64 vhi = df_qk_ld_bf16_lin64((int5){vcol + 64, t, 0, 0, 0}, qkv_in);
            vlo *= xs * v_f32_ld_tnsr_b((int5){vcol,      0, 0, 0, 0}, dq_sw);
            vhi *= xs * v_f32_ld_tnsr_b((int5){vcol + 64, 0, 0, 0, 0}, dq_sw);
            v_bf16_st_tnsr((int5){0, t, kh, 0, 0}, v_out, dm_f32_pair_to_bf16_linear(vlo, vhi));
        } else {
            v_bf16_st_tnsr((int5){0, t, kh, 0, 0}, v_out, v_bf16_ld_tnsr_b((int5){vcol, t, 0, 0, 0}, qkv_in));
        }
    }
}

void main(tensor qkv_in, tensor q_norm, tensor k_norm, tensor dq_sx, tensor dq_sw,
          tensor cos_tab, tensor sin_tab, tensor meta_or_pos,
          tensor q_blk_out, tensor k_out, tensor v_out,
          float eps, int n_layers, int layer_id, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 1;
    const int fold_dq = (flags >> 1) & 1;
    const int max_rope = get_dim_size(cos_tab, 1) - 1;

    if (mode == 0) {
        const int NL = (n_layers > 1) ? n_layers : 1;
        for (int item = start[1]; item < end[1]; ++item) {
            int t = item;
            int li = 0;
            int dst_li = layer_id;
            if (NL > 1) {
                t = item / NL;
                li = item - t * NL;
                dst_li = li;
            }
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, meta_or_pos));
            if (pos < 0) continue;

            const int rpos = (pos <= max_rope) ? pos : max_rope;
            const int slot = pos & 2047;
            const float64 c_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, cos_tab);
            const float64 s_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, sin_tab);
            const float64 kn_lo = v_f32_ld_tnsr_b((int5){0,  li, 0, 0, 0}, k_norm);
            const float64 kn_hi = v_f32_ld_tnsr_b((int5){64, li, 0, 0, 0}, k_norm);

            float64 xs = 1.0f;
            if (fold_dq) {
                xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, dq_sx));
            }
            const int base_col = li << 9;
            df_ctx_kv_one_head(0, base_col, t, slot, dst_li, fold_dq, xs, kn_lo, kn_hi, c_v, s_v, eps, qkv_in, dq_sw, k_out, v_out);
            df_ctx_kv_one_head(1, base_col, t, slot, dst_li, fold_dq, xs, kn_lo, kn_hi, c_v, s_v, eps, qkv_in, dq_sw, k_out, v_out);
        }
    } else {
        if (fold_dq) {
            df_draft_qkv_range(start[1], end[1], 1, max_rope, eps,
                               qkv_in, q_norm, k_norm, dq_sx, dq_sw, cos_tab, sin_tab, meta_or_pos,
                               q_blk_out, k_out, v_out);
        } else {
            df_draft_qkv_range(start[1], end[1], 0, max_rope, eps,
                               qkv_in, q_norm, k_norm, dq_sx, dq_sw, cos_tab, sin_tab, meta_or_pos,
                               q_blk_out, k_out, v_out);
        }
    }
}
