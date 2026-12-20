// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Token Embedding Gather + 4-Stream HC Residual Init.
//
// Exact Qwen4-35B-A3B math:
//   e[r, j]             = embed_tokens[token_ids[r], j]   (BF16, H = 2048)
//   x_res[r, c*H + j]   = e[r, j]                         for c = 0..3 (tiled 4x -> [8192, T])
//
// Supports n_parts column partitioning along dim 1 for full 24-TPC saturation even at T = 1..8!
//
// Tensors (dim 0 fastest):
//   0 token_ids     I32  [T]        input token IDs
//   1 embed_tokens  BF16 [H, V]     HBM token embedding table (H % 128 == 0, e.g. 2048, V = 248320)
//   2 x_res         BF16 [4*H, T]   initialized 4-stream HC residual [e, e, e, e] in SRAM/HBM
// Scalar SRFs:
//   S0 int flags    (bit 0: clamp_oob_zero -> zero output if token_id >= V or < 0)
//   S1 int n_parts  (column partitions per row >= 1; e.g. 16 for T=1, 4 for T=5, 1 for T>=24)
// Index space: dim 1 = item in [0 .. T * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, T * n_parts, 24).
#pragma clang fp contract(off)

void main(tensor token_ids, tensor embed_tokens, tensor x_res, int flags, int n_parts) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(embed_tokens, 0);
    const int V = get_dim_size(embed_tokens, 1);
    const int H2 = H << 1;
    const int H3 = H + H2;
    const int total_tiles = H >> 7;  // H = 2048 -> 16 tiles of 128 BF16
    const int clamp_oob = flags & 1;
    const int parts = (n_parts > 1) ? n_parts : 1;
    const bfloat128 z_bf = (bfloat128)0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);
        const int t_beg = (total_tiles * part) / parts;
        const int t_end = (total_tiles * (part + 1)) / parts;

        const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, token_ids));
        const int oob = clamp_oob && ((unsigned int)tok >= (unsigned int)V);

        int t = t_beg;
        if (oob) {
#pragma nounroll
            for (; t < t_end; ++t) {
                const int col = t << 7;
                v_bf16_st_tnsr((int5){col,      r, 0, 0, 0}, x_res, z_bf);
                v_bf16_st_tnsr((int5){H  + col, r, 0, 0, 0}, x_res, z_bf);
                v_bf16_st_tnsr((int5){H2 + col, r, 0, 0, 0}, x_res, z_bf);
                v_bf16_st_tnsr((int5){H3 + col, r, 0, 0, 0}, x_res, z_bf);
            }
            continue;
        }

#pragma nounroll
        for (; t + 3 < t_end; t += 4) {
            const int c0 = t << 7;
            const int c1 = c0 + 128;
            const int c2 = c0 + 256;
            const int c3 = c0 + 384;
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, embed_tokens);
            const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c1, tok, 0, 0, 0}, embed_tokens);
            const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c2, tok, 0, 0, 0}, embed_tokens);
            const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c3, tok, 0, 0, 0}, embed_tokens);

            v_bf16_st_tnsr((int5){c0,      r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){c1,      r, 0, 0, 0}, x_res, v1);
            v_bf16_st_tnsr((int5){c2,      r, 0, 0, 0}, x_res, v2);
            v_bf16_st_tnsr((int5){c3,      r, 0, 0, 0}, x_res, v3);

            v_bf16_st_tnsr((int5){H  + c0, r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H  + c1, r, 0, 0, 0}, x_res, v1);
            v_bf16_st_tnsr((int5){H  + c2, r, 0, 0, 0}, x_res, v2);
            v_bf16_st_tnsr((int5){H  + c3, r, 0, 0, 0}, x_res, v3);

            v_bf16_st_tnsr((int5){H2 + c0, r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H2 + c1, r, 0, 0, 0}, x_res, v1);
            v_bf16_st_tnsr((int5){H2 + c2, r, 0, 0, 0}, x_res, v2);
            v_bf16_st_tnsr((int5){H2 + c3, r, 0, 0, 0}, x_res, v3);

            v_bf16_st_tnsr((int5){H3 + c0, r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H3 + c1, r, 0, 0, 0}, x_res, v1);
            v_bf16_st_tnsr((int5){H3 + c2, r, 0, 0, 0}, x_res, v2);
            v_bf16_st_tnsr((int5){H3 + c3, r, 0, 0, 0}, x_res, v3);
        }
#pragma nounroll
        for (; t < t_end; ++t) {
            const int c0 = t << 7;
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, embed_tokens);
            v_bf16_st_tnsr((int5){c0,      r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H  + c0, r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H2 + c0, r, 0, 0, 0}, x_res, v0);
            v_bf16_st_tnsr((int5){H3 + c0, r, 0, 0, 0}, x_res, v0);
        }
    }
}
