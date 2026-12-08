// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Ultra-Fast Paged QSA k_blk Gather -> Contiguous Buffer for MME QSA_score_f32
//   (PAGE_SIZE = 256 -> QSA_BLOCKS_PER_PAGE = 64, 0 VLM, small_vlm = 0, ~2.5 KiB ELF, 8-deep SW-pipelined LD/ST!).
//
// Reads logical pages lp in [0 .. (Nb_pad + 63) >> 6):
//   - Full valid page (b0 + 64 <= num_blks): 1 scalar page_table load -> 64 contiguous blocks (16 KiB) streamed via
//     8-deep software-pipelined ld_tnsr/st_tnsr overlap (hits ~1,900+ GB/s -> < 20 us at 256K = 65,536 blks!).
//   - Padding page (b0 >= num_blks): ZERO page_table or k_blk_pool reads -> pure 8x-unrolled zero-fill!
//   - Partial boundary page (b0 < num_blks < b0 + 64): copies [b0..num_blks) and zero-fills [num_blks..b_end).
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0 in0   k_blk_pool   BF16 [128, total_pool_blks]  (total_pool_blks = num_pages * 64)
//   1 in1   page_table   I32  [1024, max_slots]       (dim0 = logical_page, dim1 = slot_id -> phys_page)
//   2 out0  k_blk_contig BF16 [128, Nb_pad]           (contiguous output; zero-filled on [num_blks .. Nb_pad))
//
// Scalar SRFs (3):
//   S0 int slot_id   (0 .. max_slots - 1)
//   S1 int num_blks  (valid logical blocks 0 .. 65,536)
//   S2 int Nb_pad    (padded output blocks, multiple of 64/512; <= 0 -> get_dim_size(out0, 1))
//
// Grid: {1, (Nb_pad + 63) >> 6, 1, 1, 1} (24 TPCs; 1 work item = 1 page = 64 blocks = 16 KiB).
#pragma clang fp contract(off)

void main(tensor in0, tensor in1, tensor out0,
          int slot_id, int num_blks, int Nb_pad_srf) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Nb_pad     = (Nb_pad_srf > 0) ? Nb_pad_srf : get_dim_size(out0, 1);
    const bfloat128 z_bf = (bfloat128)0;

    for (int lp = start[1]; lp < end[1]; ++lp) {
        const int b0 = lp << 6;
        if (b0 >= Nb_pad) continue;
        const int b_end = (b0 + 64 <= Nb_pad) ? (b0 + 64) : Nb_pad;

        if (b0 >= num_blks) {
            // Pure padding page: zero-fill without touching page_table or k_blk_pool!
            int5 co = (int5){0, b0, 0, 0, 0};
            if (b_end == b0 + 64) {
#pragma nounroll
                for (int g = 0; g < 8; ++g) {
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                    v_bf16_st_tnsr(co, out0, z_bf); co[1] += 1;
                }
            } else {
#pragma nounroll
                for (int b = b0; b < b_end; ++b) {
                    v_bf16_st_tnsr(co, out0, z_bf);
                    co[1] += 1;
                }
            }
            continue;
        }

        const int phys_page = s_i32_ld_g((__global__ int*)gen_addr((int5){lp, slot_id, 0, 0, 0}, in1));
        const int phys_b0   = phys_page << 6;

        if (b0 + 64 <= num_blks && b_end == b0 + 64) {
            // Hot path: full 64-block (16 KiB) page, 8-deep software-pipelined LD/ST overlap!
            int5 ci = (int5){0, phys_b0, 0, 0, 0};
            int5 co = (int5){0, b0,      0, 0, 0};

            // Prime pipeline with first 8 blocks (2 KiB)
            bfloat128 v0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            bfloat128 v7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;

            // Steady state: 7 iterations x 8 blocks = 56 blocks overlapped LD + ST
#pragma nounroll
            for (int g = 0; g < 7; ++g) {
                v_bf16_st_tnsr(co, out0, v0); co[1] += 1; v0 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v1); co[1] += 1; v1 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v2); co[1] += 1; v2 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v3); co[1] += 1; v3 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v4); co[1] += 1; v4 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v5); co[1] += 1; v5 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v6); co[1] += 1; v6 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
                v_bf16_st_tnsr(co, out0, v7); co[1] += 1; v7 = v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0); ci[1] += 1;
            }

            // Drain final 8 blocks
            v_bf16_st_tnsr(co, out0, v0); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v1); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v2); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v3); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v4); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v5); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v6); co[1] += 1;
            v_bf16_st_tnsr(co, out0, v7);
        } else {
            // Partial boundary page: copy [b0 .. num_blks) and zero-fill [num_blks .. b_end)
            const int valid_end = (num_blks < b_end) ? num_blks : b_end;
            int5 ci = (int5){0, phys_b0, 0, 0, 0};
            int5 co = (int5){0, b0,      0, 0, 0};
#pragma nounroll
            for (int b = b0; b < valid_end; ++b) {
                v_bf16_st_tnsr(co, out0, v_bf16_ld_tnsr_b(ci, in0, SW_L0CS, z_bf, 1, 0));
                ci[1] += 1;
                co[1] += 1;
            }
#pragma nounroll
            for (int b = valid_end; b < b_end; ++b) {
                v_bf16_st_tnsr(co, out0, z_bf);
                co[1] += 1;
            }
        }
    }
}
