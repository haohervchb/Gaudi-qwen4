// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B DFlash-2 Prefill Tap Packer (`qwen4_df2_tap_pack.o`, < 4 KiB, small_vlm = 0).
//
// Replaces 40,000 synchronous 4 KiB PDMA copies with ONE ~10 us 24-TPC dispatch per tap layer!
//
// Exact ABI:
//   Tensors (2, dim 0 fastest):
//     0: src  BF16 [2048, src_rows]        (e.g., d_mega_xin_)
//     1: dst  BF16 [2048, 5, dst_rows]     (row-major [dst_rows, 5, 2048] at d_df2_prefill_tap_)
//   SRFs (4):
//     S0 = int src_row0   (first source row in src)
//     S1 = int dst_row0   (first dest row in dst)
//     S2 = int n_rows     (rows to copy, 1..2048)
//     S3 = int tap_idx    (0..4)
//   Grid: {1, n_rows, 1, 1, 1} across 24 TPCs.
//   Copies 2048 BF16 (16 x bfloat128 = 4 KiB/row) from src[:, src_row0 + r] -> dst[:, tap_idx, dst_row0 + r].

#pragma clang fp contract(off)

void main(tensor src, tensor dst,
          int src_row0, int dst_row0, int n_rows, int tap_idx) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int r_beg = start[1];
    const int r_end = (end[1] < n_rows) ? end[1] : n_rows;
    if (r_beg >= r_end) return;

#pragma nounroll
    for (int r = r_beg; r < r_end; ++r) {
        const int sr = src_row0 + r;
        const int dr = dst_row0 + r;

        // First 1024 BF16 (2 KiB burst: 8 x bfloat128)
        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){   0, sr, 0, 0, 0}, src);
        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){ 128, sr, 0, 0, 0}, src);
        const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){ 256, sr, 0, 0, 0}, src);
        const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){ 384, sr, 0, 0, 0}, src);
        const bfloat128 a4 = v_bf16_ld_tnsr_b((int5){ 512, sr, 0, 0, 0}, src);
        const bfloat128 a5 = v_bf16_ld_tnsr_b((int5){ 640, sr, 0, 0, 0}, src);
        const bfloat128 a6 = v_bf16_ld_tnsr_b((int5){ 768, sr, 0, 0, 0}, src);
        const bfloat128 a7 = v_bf16_ld_tnsr_b((int5){ 896, sr, 0, 0, 0}, src);

        // Second 1024 BF16 (2 KiB burst: 8 x bfloat128) overlapped with first-half stores!
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){1024, sr, 0, 0, 0}, src);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){1152, sr, 0, 0, 0}, src);
        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){1280, sr, 0, 0, 0}, src);
        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){1408, sr, 0, 0, 0}, src);
        const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){1536, sr, 0, 0, 0}, src);
        const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){1664, sr, 0, 0, 0}, src);
        const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){1792, sr, 0, 0, 0}, src);
        const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){1920, sr, 0, 0, 0}, src);

        v_bf16_st_tnsr((int5){   0, tap_idx, dr, 0, 0}, dst, a0);
        v_bf16_st_tnsr((int5){ 128, tap_idx, dr, 0, 0}, dst, a1);
        v_bf16_st_tnsr((int5){ 256, tap_idx, dr, 0, 0}, dst, a2);
        v_bf16_st_tnsr((int5){ 384, tap_idx, dr, 0, 0}, dst, a3);
        v_bf16_st_tnsr((int5){ 512, tap_idx, dr, 0, 0}, dst, a4);
        v_bf16_st_tnsr((int5){ 640, tap_idx, dr, 0, 0}, dst, a5);
        v_bf16_st_tnsr((int5){ 768, tap_idx, dr, 0, 0}, dst, a6);
        v_bf16_st_tnsr((int5){ 896, tap_idx, dr, 0, 0}, dst, a7);

        v_bf16_st_tnsr((int5){1024, tap_idx, dr, 0, 0}, dst, b0);
        v_bf16_st_tnsr((int5){1152, tap_idx, dr, 0, 0}, dst, b1);
        v_bf16_st_tnsr((int5){1280, tap_idx, dr, 0, 0}, dst, b2);
        v_bf16_st_tnsr((int5){1408, tap_idx, dr, 0, 0}, dst, b3);
        v_bf16_st_tnsr((int5){1536, tap_idx, dr, 0, 0}, dst, b4);
        v_bf16_st_tnsr((int5){1664, tap_idx, dr, 0, 0}, dst, b5);
        v_bf16_st_tnsr((int5){1792, tap_idx, dr, 0, 0}, dst, b6);
        v_bf16_st_tnsr((int5){1920, tap_idx, dr, 0, 0}, dst, b7);
    }
}
