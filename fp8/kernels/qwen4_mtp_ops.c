// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 MTP Fusion Kernels (LUT-free, <16 KiB .text):
//   - op == 0 (qwen4_mtp_pre_norm):
//       e_norm[t] = GemmaRMSNorm(e_next[t], w_emb_p1 [2048], eps)
//       h_norm[t] = PreFcNormHidden(H_prev[t], w_hid_p1 [8192], eps, grouped)
//         grouped bit 0 == 0: ungrouped single variance across all 8192 elements (upstream Alibaba vLLM)
//         grouped bit 0 == 1: grouped independent variance per 2048 branch c=0..3 (deepinfer-gaudi)
//         grouped bit 1 == 0: weights are pre-shifted (1.0 + w) from pack_qwen4_weights.py
//         grouped bit 1 == 1: weights are raw checkpoint weights (adds +1.0f on the fly)
//   - op == 1 (qwen4_mtp_add_bcast):
//       x_mtp[t, c*2048 + j] = bf16(f32(e_proj[t, j]) + f32(h_proj[t, c*2048 + j])) for c = 0..3
//       (reuses tensor 0 = e_proj, tensor 1 = h_proj, tensor 5 = x_mtp!)
//
// Tensors (TPC dims, fastest first):
//   0  e_in     BF16  [2048, T]   (op=0: e_next; op=1: e_proj)
//   1  h_in     BF16  [8192, T]   (op=0: H_prev; op=1: h_proj)
//   2  w_emb    F32   [2048]      (op=0 only)
//   3  w_hid    F32   [8192]      (op=0 only)
//   4  e_out    BF16  [2048, T]   (op=0: e_norm)
//   5  h_out    BF16  [8192, T]   (op=0: h_norm [8192, T] == [2048, 4*T]; op=1: x_mtp [8192, T])
// SRFs:
//   0  int op_flags  (bits 0..7 = op: 0=pre_norm, 1=add_bcast; bits 16..23 = n_tpcs (0=>24))
//   1  int grouped   (bit 0: 0=ungrouped 8192, 1=grouped 2048; bit 1: 0=pre-shifted 1+w, 1=add +1.0f)
//   2  float eps     (e.g. 1e-6f)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 q4_mtp_vbuf[64];  // 8192 BF16 = 16 KiB VLM (well within 80 KiB Large-VLM)

static inline void q4_mtp_norm_slice(tensor src, tensor w_tnsr, tensor dst,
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
        q4_mtp_vbuf[t + 0] = h0;
        q4_mtp_vbuf[t + 1] = h1;
        q4_mtp_vbuf[t + 2] = h2;
        q4_mtp_vbuf[t + 3] = h3;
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
        const float128 x0 = convert_bfloat128_to_float128(q4_mtp_vbuf[t + 0], SW_LINEAR);
        const float128 x1 = convert_bfloat128_to_float128(q4_mtp_vbuf[t + 1], SW_LINEAR);
        float64 w00 = v_f32_ld_tnsr_b((int5){w_col0 + off,       0, 0, 0, 0}, w_tnsr);
        float64 w01 = v_f32_ld_tnsr_b((int5){w_col0 + off + 64,  0, 0, 0, 0}, w_tnsr);
        float64 w10 = v_f32_ld_tnsr_b((int5){w_col0 + off + 128, 0, 0, 0, 0}, w_tnsr);
        float64 w11 = v_f32_ld_tnsr_b((int5){w_col0 + off + 192, 0, 0, 0, 0}, w_tnsr);
        if (add_one) {
            w00 += 1.0f; w01 += 1.0f;
            w10 += 1.0f; w11 += 1.0f;
        }
        const float64 y00 = (x0.v1 * rrms) * w00;
        const float64 y01 = (x0.v2 * rrms) * w01;
        const float64 y10 = (x1.v1 * rrms) * w10;
        const float64 y11 = (x1.v2 * rrms) * w11;
        v_bf16_st_tnsr((int5){dst_col0 + off,       tok, 0, 0, 0}, dst, dm_f32_pair_to_bf16_linear(y00, y01));
        v_bf16_st_tnsr((int5){dst_col0 + off + 128, tok, 0, 0, 0}, dst, dm_f32_pair_to_bf16_linear(y10, y11));
    }
}

void main(tensor e_in, tensor h_in, tensor w_emb, tensor w_hid, tensor e_out, tensor h_out,
          int op_flags, int grouped_flags, float eps) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs_srf = (op_flags >> 16) & 0xff;
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int op = op_flags & 0xff;
    const int T = get_dim_size(e_in, 1);

    if (op == 0) {
        const int grouped = grouped_flags & 1;
        const int add_one = (grouped_flags >> 1) & 1;
        if (grouped) {
            // 5 independent 2048-dim RMSNorms per token (4 hidden branches + 1 embedding)
            const int total_items = T * 5;
#pragma nounroll
            for (int item = tid; item < total_items; item += n_tpcs) {
                const int tok = item / 5;
                const int branch = item - tok * 5;
                if (branch == 4) {
                    q4_mtp_norm_slice(e_in, w_emb, e_out, tok, 0, 0, 0, 16, 1.0f / 2048.0f, eps, add_one);
                } else {
                    const int col0 = branch << 11;  // branch * 2048
                    q4_mtp_norm_slice(h_in, w_hid, h_out, tok, col0, col0, col0, 16, 1.0f / 2048.0f, eps, add_one);
                }
            }
        } else {
            // 2 independent items per token: item%2==0 -> e_next[2048], item%2==1 -> H_prev[8192]
            const int total_items = T << 1;
#pragma nounroll
            for (int item = tid; item < total_items; item += n_tpcs) {
                const int tok = item >> 1;
                if ((item & 1) == 0) {
                    q4_mtp_norm_slice(e_in, w_emb, e_out, tok, 0, 0, 0, 16, 1.0f / 2048.0f, eps, add_one);
                } else {
                    q4_mtp_norm_slice(h_in, w_hid, h_out, tok, 0, 0, 0, 64, 1.0f / 8192.0f, eps, add_one);
                }
            }
        }
        return;
    }

    if (op == 1) {
        // Broadcast-add e_proj [2048, T] into all 4 branches of h_proj [8192, T] -> x_mtp [8192, T] (0 shuffles!)
        const int total_tiles = T << 4;  // T * 16 tiles of 128 cols
#pragma nounroll
        for (int item = tid; item < total_tiles; item += n_tpcs) {
            const int tok = item >> 4;
            const int c = (item & 15) << 7;
            const float64_pair_t ep = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, tok, 0, 0, 0}, e_in));
            const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 0,    tok, 0, 0, 0}, h_in));
            const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 2048, tok, 0, 0, 0}, h_in));
            const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 4096, tok, 0, 0, 0}, h_in));
            const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 6144, tok, 0, 0, 0}, h_in));
            v_bf16_st_tnsr((int5){c + 0,    tok, 0, 0, 0}, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h0.v1, ep.v2 + h0.v2}));
            v_bf16_st_tnsr((int5){c + 2048, tok, 0, 0, 0}, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h1.v1, ep.v2 + h1.v2}));
            v_bf16_st_tnsr((int5){c + 4096, tok, 0, 0, 0}, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h2.v1, ep.v2 + h2.v2}));
            v_bf16_st_tnsr((int5){c + 6144, tok, 0, 0, 0}, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h3.v1, ep.v2 + h3.v2}));
        }
    }
}
