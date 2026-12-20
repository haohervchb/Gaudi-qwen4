// SPDX-License-Identifier: Apache-2.0
// Decode V8 Ultra-Fast 16*T-TPC Tile-Parallel HC Mix + Tile Amax (`Q4_BF16_Q25SIG_INIT` 8-op LUT!):
//   Replaces 60-op FP32 `HMT8_SIG4` x 2 with 8-op VRF-shuffle BF16 `0.25*sigmoid` (`Q4_BF16_SIG4`)!
//   - Folds `* 0.25f` directly into LUT (`BIAS = 0.125f`), zero VPU RAW stalls, `.text < 6 KiB`!
//   - 100% ABI-compatible with `opt_dec_v2_hc_mix_t8.o`!
//
// Tensors (6, dim 0 fastest):
//   0 up_out     BF16 [8192, T]
//   1 x_norm     BF16 [8192, T]
//   2 row_s      F32  [64, T]     (z_low_s per row)
//   3 col_s_int  F32  [8192]      (hc_up interleaved col scales)
//   4 u_bf16     BF16 [2048, T]
//   5 tile_amax  F32  [64, T]
// SRFs (1): S0 int do_descale (0 or 1)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor tile_amax, int do_descale) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_Q25SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r    = item >> 4;
        const int tile = item & 15;
        const int c    = tile << 7;
        bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, up_out);
        bfloat128 b1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, up_out);
        bfloat128 b2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, up_out);
        bfloat128 b3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, up_out);
        if (do_descale) {
            const float64 sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(b2);
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(b3);
            b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                u0.v1 * (v_f32_ld_tnsr_b((int5){c,        0, 0, 0, 0}, col_s_int) * sa),
                u0.v2 * (v_f32_ld_tnsr_b((int5){c + 64,   0, 0, 0, 0}, col_s_int) * sa)});
            b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                u1.v1 * (v_f32_ld_tnsr_b((int5){2048 + c, 0, 0, 0, 0}, col_s_int) * sa),
                u1.v2 * (v_f32_ld_tnsr_b((int5){2112 + c, 0, 0, 0, 0}, col_s_int) * sa)});
            b2 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                u2.v1 * (v_f32_ld_tnsr_b((int5){4096 + c, 0, 0, 0, 0}, col_s_int) * sa),
                u2.v2 * (v_f32_ld_tnsr_b((int5){4160 + c, 0, 0, 0, 0}, col_s_int) * sa)});
            b3 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                u3.v1 * (v_f32_ld_tnsr_b((int5){6144 + c, 0, 0, 0, 0}, col_s_int) * sa),
                u3.v2 * (v_f32_ld_tnsr_b((int5){6208 + c, 0, 0, 0, 0}, col_s_int) * sa)});
        }
        bfloat128 q0, q1, q2, q3;
        Q4_BF16_SIG4(b0, b1, b2, b3, sig_tc0, sig_tc1, sig_k256, (bf16)0.125f, q0, q1, q2, q3);

        const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c,        r, 0, 0, 0}, x_norm);
        const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_norm);
        const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_norm);
        const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_norm);
        float128 acc0 = v_bf16_mul_acc32_b(q0, h0);
        float128 acc1 = v_bf16_mul_acc32_b(q2, h2);
        acc0 = v_bf16_mac_acc32_b(q1, h1, acc0);
        acc1 = v_bf16_mac_acc32_b(q3, h3, acc1);
        const bfloat128 mb = v_convert_f32_to_bf16_all_b((float64_pair_t){acc0.v1 + acc1.v1, acc0.v2 + acc1.v2});
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
        const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_abs_b(mb));
        v_f32_st_tnsr((int5){0, tile, r, 0, 0}, tile_amax, dm_row_max(v_f32_max_b(uf.v1, uf.v2)));
    }
}
