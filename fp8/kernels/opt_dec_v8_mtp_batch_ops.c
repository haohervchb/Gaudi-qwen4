// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Batched & Fast C=1 MTP Helper Ops (`opt_dec_v8_mtp_batch_ops.o`).
//
// Two compact SRAM-speed ops controlled by SRF `op`:
//   op == 0: Batched H=2048 token embedding gather (`token_ids[T]` -> `dst_a [2048, T]`)
//            + optional zeroing of `dst_b [D_aux, T]` (e.g. `attn_gated`) for `positions[r] < 0`
//            padding rows when `(flags & 2)`.
//   op == 1: Batched last-row gather of `src_mh [8192, T_tot]` & `src_xn [8192, T_tot]`
//            indexed by `token_ids[bi]` (`row_idx[bi]`) -> `dst_a [8192, B]` & `dst_b [8192, B]`
//            (must be disjoint from `src_mh` / `src_xn`!).
//
// Tensors (7, dim 0 fastest):
//   0 token_ids     I32  [T_or_B]       (op=0: token IDs; op=1: src row indices)
//   1 embed_tokens  BF16 [2048, V]      (op=0: HBM embedding table)
//   2 positions     I32  [T_or_B]       (op=0: per-row positions for optional aux zero)
//   3 src_mh        BF16 [8192, T_tot]  (op=1: Step 0 MTP multi-hidden output)
//   4 src_xn        BF16 [8192, T_tot]  (op=1: Step 0 MTP final_hc pre-norm output)
//   5 dst_a         BF16 [2048|8192, N] (op=0: mtp_e_init; op=1: compact mtp_h_in)
//   6 dst_b         BF16 [4096|8192, N] (op=0: attn_gated aux zero; op=1: compact mtp_h_norm)
//
// Scalar SRFs (3):
//   S0 int op       (0 = embed gather + opt aux zero; 1 = last-row mh+xn gather)
//   S1 int flags    (op=0: bit 0 = clamp OOB [always enforced], bit 1 = zero dst_b when pos < 0)
//   S2 int n_parts  (column partitions per row >= 1)
//
// Index space: dim 1 = item in [0 .. N * n_parts) -> add_tpc(..., N * n_parts, 24).
#pragma clang fp contract(off)

void main(tensor token_ids, tensor embed_tokens, tensor positions,
          tensor src_mh, tensor src_xn, tensor dst_a, tensor dst_b,
          int op, int flags, int n_parts) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int parts = (n_parts > 1) ? n_parts : 1;
    const bfloat128 z_bf = (bfloat128)0;

    if (op == 0) {
        const int H           = get_dim_size(embed_tokens, 0);
        const int V           = get_dim_size(embed_tokens, 1);
        const int T_rows      = get_dim_size(dst_a, 1);
        const int total_tiles = H >> 7;  // H = 2048 -> 16 tiles of 128 BF16
        const int zero_pad    = (flags >> 1) & 1;
        const int aux_cols    = zero_pad ? get_dim_size(dst_b, 0) : 0;
        const int aux_rows    = zero_pad ? get_dim_size(dst_b, 1) : 0;
        const int aux_tiles   = aux_cols >> 7;

#pragma nounroll
        for (int item = start[1]; item < end[1]; ++item) {
            const int r    = (parts == 1) ? item : (item / parts);
            if ((unsigned int)r >= (unsigned int)T_rows) continue;
            const int part = (parts == 1) ? 0 : (item - r * parts);
            const int t_beg = (total_tiles * part) / parts;
            const int t_end = (total_tiles * (part + 1)) / parts;

            const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, token_ids));
            const int oob = ((unsigned int)tok >= (unsigned int)V);

            int t = t_beg;
            if (oob) {
#pragma nounroll
                for (; t < t_end; ++t) {
                    v_bf16_st_tnsr((int5){t << 7, r, 0, 0, 0}, dst_a, z_bf);
                }
            } else {
#pragma nounroll
                for (; t + 3 < t_end; t += 4) {
                    const int c0 = t << 7;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0,       tok, 0, 0, 0}, embed_tokens);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c0 + 128, tok, 0, 0, 0}, embed_tokens);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c0 + 256, tok, 0, 0, 0}, embed_tokens);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c0 + 384, tok, 0, 0, 0}, embed_tokens);
                    v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, dst_a, v0);
                    v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, dst_a, v1);
                    v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, dst_a, v2);
                    v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, dst_a, v3);
                }
#pragma nounroll
                for (; t < t_end; ++t) {
                    const int c0 = t << 7;
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, dst_a,
                                   v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, embed_tokens));
                }
            }

            if (zero_pad && part == 0 && ((unsigned int)r < (unsigned int)aux_rows)) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                if (pos < 0) {
#pragma nounroll
                    for (int at = 0; at < aux_tiles; ++at) {
                        v_bf16_st_tnsr((int5){at << 7, r, 0, 0, 0}, dst_b, z_bf);
                    }
                }
            }
        }
        return;
    }

    // op == 1: Batched last-row gather of `src_mh` + `src_xn` (`[8192, T_tot]`) -> `dst_a` + `dst_b` (`[8192, B]`)
    const int D           = get_dim_size(src_mh, 0);
    const int T_src       = get_dim_size(src_mh, 1);
    const int B_dst       = get_dim_size(dst_a, 1);
    const int total_tiles = D >> 7;  // D = 8192 -> 64 tiles of 128 BF16

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int bi   = (parts == 1) ? item : (item / parts);
        if ((unsigned int)bi >= (unsigned int)B_dst) continue;
        const int part = (parts == 1) ? 0 : (item - bi * parts);
        const int t_beg = (total_tiles * part) / parts;
        const int t_end = (total_tiles * (part + 1)) / parts;

        int src_r = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, token_ids));
        if ((unsigned int)src_r >= (unsigned int)T_src) src_r = 0;

        int t = t_beg;
#pragma nounroll
        for (; t + 3 < t_end; t += 4) {
            const int c0 = t << 7;
            const bfloat128 m0 = v_bf16_ld_tnsr_b((int5){c0,       src_r, 0, 0, 0}, src_mh);
            const bfloat128 m1 = v_bf16_ld_tnsr_b((int5){c0 + 128, src_r, 0, 0, 0}, src_mh);
            const bfloat128 m2 = v_bf16_ld_tnsr_b((int5){c0 + 256, src_r, 0, 0, 0}, src_mh);
            const bfloat128 m3 = v_bf16_ld_tnsr_b((int5){c0 + 384, src_r, 0, 0, 0}, src_mh);
            v_bf16_st_tnsr((int5){c0,       bi, 0, 0, 0}, dst_a, m0);
            v_bf16_st_tnsr((int5){c0 + 128, bi, 0, 0, 0}, dst_a, m1);
            v_bf16_st_tnsr((int5){c0 + 256, bi, 0, 0, 0}, dst_a, m2);
            v_bf16_st_tnsr((int5){c0 + 384, bi, 0, 0, 0}, dst_a, m3);

            const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c0,       src_r, 0, 0, 0}, src_xn);
            const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c0 + 128, src_r, 0, 0, 0}, src_xn);
            const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c0 + 256, src_r, 0, 0, 0}, src_xn);
            const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c0 + 384, src_r, 0, 0, 0}, src_xn);
            v_bf16_st_tnsr((int5){c0,       bi, 0, 0, 0}, dst_b, x0);
            v_bf16_st_tnsr((int5){c0 + 128, bi, 0, 0, 0}, dst_b, x1);
            v_bf16_st_tnsr((int5){c0 + 256, bi, 0, 0, 0}, dst_b, x2);
            v_bf16_st_tnsr((int5){c0 + 384, bi, 0, 0, 0}, dst_b, x3);
        }
#pragma nounroll
        for (; t < t_end; ++t) {
            const int c0 = t << 7;
            v_bf16_st_tnsr((int5){c0, bi, 0, 0, 0}, dst_a,
                           v_bf16_ld_tnsr_b((int5){c0, src_r, 0, 0, 0}, src_mh));
            v_bf16_st_tnsr((int5){c0, bi, 0, 0, 0}, dst_b,
                           v_bf16_ld_tnsr_b((int5){c0, src_r, 0, 0, 0}, src_xn));
        }
    }
}
