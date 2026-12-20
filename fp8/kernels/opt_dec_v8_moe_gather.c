// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: 24-TPC Zero-PDMA PCIe Bin-Meta FP8 Activation Gather for Paired 1-Engine All-MME MoE.
//
// Reads `bin_meta` directly from PCIe-mapped host RAM (`cache_invalidate(SW_D)` -> ZERO PDMA upload!),
// gathers `u_f8` [2048, T] and `u_s` [64, T] into contiguous SRAM wave bank `[2048, K_bank * cap]`!
//
// Tensors (5):
//   0  u_f8      F8  [2048, T_total]       (SRAM A.u_f8)
//   1  u_s       F32 [64,   T_total]       (SRAM A.u_s)
//   2  bin_meta  I32 [2 + cap, 256]        (PCIe host RAM: row b = [eid, take, tok_0..tok_{cap-1}])
//   3  x_ga      F8  [2048, K_bank * cap]  (SRAM bank A/B)
//   4  xs_ga     F32 [64,   K_bank * cap]  (SRAM bank A/B)
// SRFs (2): S0 int bin_off, S1 int cap_shift (1..6 for cap=2..64)
// Grid: dim 1 = row in [0 .. K_bank * cap) on 24 TPCs.
#pragma clang fp contract(off)

void main(tensor u_f8, tensor u_s, tensor bin_meta, tensor x_ga, tensor xs_ga,
          int bin_off, int cap_shift) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int cap_mask = (1 << cap_shift) - 1;
    const uchar256 z_u8 = (uchar256)0u;

#pragma clang loop unroll(disable)
    for (int row = start[1]; row < end[1]; ++row) {
        const int j    = row >> cap_shift;
        const int r    = row & cap_mask;
        const int b    = bin_off + j;
        const int take = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        if (r < take) {
            const int src = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + r, b, 0, 0, 0}, bin_meta));

            const uchar256 x0 = v_u8_ld_tnsr_b((int5){   0, src, 0, 0, 0}, u_f8);
            const uchar256 x1 = v_u8_ld_tnsr_b((int5){ 256, src, 0, 0, 0}, u_f8);
            const uchar256 x2 = v_u8_ld_tnsr_b((int5){ 512, src, 0, 0, 0}, u_f8);
            const uchar256 x3 = v_u8_ld_tnsr_b((int5){ 768, src, 0, 0, 0}, u_f8);
            const uchar256 x4 = v_u8_ld_tnsr_b((int5){1024, src, 0, 0, 0}, u_f8);
            const uchar256 x5 = v_u8_ld_tnsr_b((int5){1280, src, 0, 0, 0}, u_f8);
            const uchar256 x6 = v_u8_ld_tnsr_b((int5){1536, src, 0, 0, 0}, u_f8);
            const uchar256 x7 = v_u8_ld_tnsr_b((int5){1792, src, 0, 0, 0}, u_f8);
            const float64  xs = v_f32_ld_tnsr_b((int5){  0, src, 0, 0, 0}, u_s);

            v_u8_st_tnsr((int5){   0, row, 0, 0, 0}, x_ga, x0);
            v_u8_st_tnsr((int5){ 256, row, 0, 0, 0}, x_ga, x1);
            v_u8_st_tnsr((int5){ 512, row, 0, 0, 0}, x_ga, x2);
            v_u8_st_tnsr((int5){ 768, row, 0, 0, 0}, x_ga, x3);
            v_u8_st_tnsr((int5){1024, row, 0, 0, 0}, x_ga, x4);
            v_u8_st_tnsr((int5){1280, row, 0, 0, 0}, x_ga, x5);
            v_u8_st_tnsr((int5){1536, row, 0, 0, 0}, x_ga, x6);
            v_u8_st_tnsr((int5){1792, row, 0, 0, 0}, x_ga, x7);
            v_f32_st_tnsr((int5){  0, row, 0, 0, 0}, xs_ga, xs);
        } else {
            v_u8_st_tnsr((int5){   0, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){ 256, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){ 512, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){ 768, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){1024, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){1280, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){1536, row, 0, 0, 0}, x_ga, z_u8);
            v_u8_st_tnsr((int5){1792, row, 0, 0, 0}, x_ga, z_u8);
        }
    }
}
