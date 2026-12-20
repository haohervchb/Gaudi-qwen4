// SPDX-License-Identifier: Apache-2.0
// Standalone Qwen4-35B-A3B-FP8 MTP Pre-FC GemmaRMSNorm (e_next [2048, T] + H_prev [8192, T], grouped=0 or 1).
//
// Tensors (TPC dims, fastest first):
//   0  e_next   BF16  [2048, T]
//   1  H_prev   BF16  [8192, T]
//   2  w_emb    F32   [2048]      (pre-shifted 1+w by default; set grouped bit 1 for raw weights)
//   3  w_hid    F32   [8192]      (pre-shifted 1+w by default; set grouped bit 1 for raw weights)
//   4  e_norm   BF16  [2048, T]
//   5  h_norm   BF16  [8192, T]   (identical layout to [2048, 4*T] for mtp_fc_4x_bf16 MME)
// SRFs:
//   0  int grouped  (bit 0: 0=ungrouped 8192, 1=grouped 2048; bit 1: 0=pre-shifted 1+w, 1=add +1.0f)
//   1  float eps    (1e-6f)
//   2  int n_tpcs   (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 q4_mtp_pn_vbuf[64];

static inline void q4_pn_slice(tensor src, tensor w_tnsr, tensor dst,
                               int tok, int src_col0, int w_col0, int dst_col0,
                               int n_tiles128, float inv_dim, float eps, int add_one) {
    float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
#pragma nounroll
    for (int t = 0; t < n_tiles128; t += 4) {
        const int c = src_col0 + (t << 7);
        const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, src);
        const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, src);
        const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){c + 256, tok, 0, 0, 0}, src);
        const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){c + 384, tok, 0, 0, 0}, src);
        q4_mtp_pn_vbuf[t + 0] = h0;
        q4_mtp_pn_vbuf[t + 1] = h1;
        q4_mtp_pn_vbuf[t + 2] = h2;
        q4_mtp_pn_vbuf[t + 3] = h3;
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(h0);
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(h1);
        const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(h2);
        const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(h3);
        sq0 = v_f32_mac_b(f0.v1, f0.v1, v_f32_mac_b(f0.v2, f0.v2, sq0));
        sq1 = v_f32_mac_b(f1.v1, f1.v1, v_f32_mac_b(f1.v2, f1.v2, sq1));
        sq2 = v_f32_mac_b(f2.v1, f2.v1, v_f32_mac_b(f2.v2, f2.v2, sq2));
        sq3 = v_f32_mac_b(f3.v1, f3.v1, v_f32_mac_b(f3.v2, f3.v2, sq3));
    }
    const float64 sum_sq = dm_row_sum((sq0 + sq1) + (sq2 + sq3));
    const float64 rrms = dm_rsqrt(v_f32_mac_b(sum_sq, inv_dim, (float64)eps));

#pragma nounroll
    for (int t = 0; t < n_tiles128; t += 2) {
        const int off = t << 7;
        const float128 x0 = convert_bfloat128_to_float128(q4_mtp_pn_vbuf[t + 0], SW_LINEAR);
        const float128 x1 = convert_bfloat128_to_float128(q4_mtp_pn_vbuf[t + 1], SW_LINEAR);
        float64 w00 = v_f32_ld_tnsr_b((int5){w_col0 + off,       0, 0, 0, 0}, w_tnsr);
        float64 w01 = v_f32_ld_tnsr_b((int5){w_col0 + off + 64,  0, 0, 0, 0}, w_tnsr);
        float64 w10 = v_f32_ld_tnsr_b((int5){w_col0 + off + 128, 0, 0, 0, 0}, w_tnsr);
        float64 w11 = v_f32_ld_tnsr_b((int5){w_col0 + off + 192, 0, 0, 0, 0}, w_tnsr);
        if (add_one) {
            w00 += 1.0f; w01 += 1.0f;
            w10 += 1.0f; w11 += 1.0f;
        }
        v_bf16_st_tnsr((int5){dst_col0 + off,       tok, 0, 0, 0}, dst,
                       dm_f32_pair_to_bf16_linear((x0.v1 * rrms) * w00, (x0.v2 * rrms) * w01));
        v_bf16_st_tnsr((int5){dst_col0 + off + 128, tok, 0, 0, 0}, dst,
                       dm_f32_pair_to_bf16_linear((x1.v1 * rrms) * w10, (x1.v2 * rrms) * w11));
    }
}

void main(tensor e_next, tensor H_prev, tensor w_emb, tensor w_hid, tensor e_norm, tensor h_norm,
          int grouped_flags, float eps, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int T = get_dim_size(e_next, 1);
    const int grouped = grouped_flags & 1;
    const int add_one = (grouped_flags >> 1) & 1;

    if (grouped) {
        const int total_items = T * 5;
#pragma nounroll
        for (int item = tid; item < total_items; item += n_tpcs) {
            const int tok = item / 5;
            const int branch = item - tok * 5;
            if (branch == 4) {
                q4_pn_slice(e_next, w_emb, e_norm, tok, 0, 0, 0, 16, 1.0f / 2048.0f, eps, add_one);
            } else {
                const int col0 = branch << 11;
                q4_pn_slice(H_prev, w_hid, h_norm, tok, col0, col0, col0, 16, 1.0f / 2048.0f, eps, add_one);
            }
        }
    } else {
        const int total_items = T << 1;
#pragma nounroll
        for (int item = tid; item < total_items; item += n_tpcs) {
            const int tok = item >> 1;
            if ((item & 1) == 0) {
                q4_pn_slice(e_next, w_emb, e_norm, tok, 0, 0, 0, 16, 1.0f / 2048.0f, eps, add_one);
            } else {
                q4_pn_slice(H_prev, w_hid, h_norm, tok, 0, 0, 0, 64, 1.0f / 8192.0f, eps, add_one);
            }
        }
    }
}
