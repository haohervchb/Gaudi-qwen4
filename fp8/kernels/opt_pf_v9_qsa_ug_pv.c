// SPDX-License-Identifier: Apache-2.0
// Prefill v9/v10 Direct-SCAL Gaudi2 TPC-C Kernel:
//   4-Row Lockstep Batched D=256 Online FlashGQA PV Accumulate + Finalize + Sigmoid Gate
//   for G in {32, 64, 128} (`M in {256, 512, 1024}`) and split_kh (`B_ug=1`) (`opt_pf_v9_qsa_ug_pv.o`).
//   V10 upgrade:
//     - `flags & 8` (`single_tile`, is_first && is_last): strips dead o_acc / alpha_in loads,
//       hoists work_meta loads outside for(g), and half-group (4-vec) SW-pipelines `qkvg` HBM
//       gate loads with ZERO VRF spills (<= 26 VRFs peak)!
//
// Tensors (8, dim 0 fastest):
//   0 work_meta I32  [stride, n_work]
//   1 pv_in     F32  [256, rows_tot]
//   2 o_acc     F32  [256, rows_tot]
//   3 alpha_in  F32  [64, rows_tot / 4]
//   4 invl_in   F32  [64, rows_tot / 4]
//   5 qkvg      BF16 [9216, T_chunk]
//   6 out_bf16  BF16 [4096, T_chunk]
//   7 perm_idx  I32  [T_chunk]          (unread if !(flags & 2))
// Scalar SRFs (3):
//   S0 int w_idx
//   S1 int M      (256, 512, or 1024)
//   S2 int flags  (bit 0: apply_gate; bit 1: use_perm; bit 2: split_kh [B_ug=1];
//                  bit 3: single_tile [n_wt==1]; bit 4: b_grp1 [B_grp==1])
// Grid: dim 1 = g in [0 .. rows_tot / 4) -> add_tpc(..., rows_tot / 4, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#define V9PV_SIGMOID4_BF16_FAST(x0, x1, x2, x3, o0, o1, o2, o3) \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f, (o0), (o1), (o2), (o3))

static inline int v9pv_m_shift(int M) {
    int sh = 10;
    if (M <= 512) sh = 9;
    if (M <= 256) sh = 8;
    if (M <= 128) sh = 7;
    if (M <= 64)  sh = 6;
    return sh;
}

void main(tensor work_meta, tensor pv_in, tensor o_acc, tensor alpha_in, tensor invl_in,
          tensor qkvg, tensor out_bf16, tensor perm_idx, int w_idx, int M, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_gate  = flags & 1;
    const int use_perm    = (flags >> 1) & 1;
    const int split_kh    = (flags >> 2) & 1;
    const int single_tile = (flags >> 3) & 1;
    const int b_grp1      = ((flags >> 4) & 1) | split_kh;
    const int M_mask      = M - 1;
    const int M_shift     = v9pv_m_shift(M);
    const int G           = M >> 3;
    const int T_chunk     = get_dim_size(out_bf16, 1);

    const uchar256 b_l0 = (unsigned char)0x80u;
    const uchar256 b_l1 = (unsigned char)0x81u;
    const uchar256 b_l2 = (unsigned char)0x82u;
    const uchar256 b_l3 = (unsigned char)0x83u;
    bfloat128 sig_tc0 = (bfloat128)0, sig_tc1 = (bfloat128)0;
    const bfloat128 k256 = (bf16)256.0f;
    if (apply_gate) {
        Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    }

    // Fast V10 single-tile gated path: half-group (4-vec) SW-pipelined qkvg HBM loads, 0 VRF spills!
    if (single_tile && apply_gate && !use_perm) {
        const bfloat128 zbf = (bfloat128)0;
        const int gid0   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, w_idx, 0, 0, 0}, work_meta));
        const int sf0    = s_i32_ld_g((__global__ int*)gen_addr((int5){3, w_idx, 0, 0, 0}, work_meta));
        const int sf_kh0 = (sf0 >> 4) & 1;
        const int gid1   = b_grp1 ? gid0 : s_i32_ld_g((__global__ int*)gen_addr((int5){4, w_idx, 0, 0, 0}, work_meta));

        // Prologue: issue first half (4 qkvg loads) for g = start[1]
        int cur_tok, cur_col, cur_val;
        {
            const int r0     = start[1] << 2;
            const int bi     = r0 >> M_shift;
            const int s      = b_grp1 ? 0 : (bi >> 1);
            const int gid    = s ? gid1 : gid0;
            const int r_loc0 = r0 & M_mask;
            const int kh     = split_kh ? sf_kh0 : (bi & 1);
            cur_tok = gid * G + (r_loc0 >> 3);
            cur_col = (kh << 11) + ((r_loc0 & 7) << 8);
            cur_val = ((unsigned int)cur_tok < (unsigned int)T_chunk);
        }
        bfloat128 g0a = zbf, g0b = zbf, g1a = zbf, g1b = zbf;
        if (cur_val) {
            const int gc = 5120 + cur_col;
            g0a = v_bf16_ld_tnsr_b((int5){gc +   0, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
            g0b = v_bf16_ld_tnsr_b((int5){gc + 128, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
            g1a = v_bf16_ld_tnsr_b((int5){gc + 256, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
            g1b = v_bf16_ld_tnsr_b((int5){gc + 384, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
        }

        #pragma clang loop unroll(disable)
        for (int g = start[1]; g < end[1]; ++g) {
            const int r0 = g << 2;
            bfloat128 g2a = zbf, g2b = zbf, g3a = zbf, g3b = zbf;
            float64 invl_vec = (float64)0.0f;

            // Half 0: issue 2nd-half qkvg loads FIRST, then finalize rows {0,1} while they fly!
            if (cur_val) {
                const int gc = 5120 + cur_col;
                g2a = v_bf16_ld_tnsr_b((int5){gc + 512, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
                g2b = v_bf16_ld_tnsr_b((int5){gc + 640, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
                g3a = v_bf16_ld_tnsr_b((int5){gc + 768, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);
                g3b = v_bf16_ld_tnsr_b((int5){gc + 896, cur_tok, 0, 0, 0}, qkvg, SW_L0CS);

                invl_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, invl_in);
                const float64 il0 = v_f32_shuffle_b(invl_vec, b_l0, 0, invl_vec);
                const float64 il1 = v_f32_shuffle_b(invl_vec, b_l1, 0, invl_vec);
                const float64 p00 = v_f32_ld_tnsr_b((int5){  0, r0 + 0, 0, 0, 0}, pv_in) * il0;
                const float64 p01 = v_f32_ld_tnsr_b((int5){ 64, r0 + 0, 0, 0, 0}, pv_in) * il0;
                const float64 p02 = v_f32_ld_tnsr_b((int5){128, r0 + 0, 0, 0, 0}, pv_in) * il0;
                const float64 p03 = v_f32_ld_tnsr_b((int5){192, r0 + 0, 0, 0, 0}, pv_in) * il0;
                const float64 p10 = v_f32_ld_tnsr_b((int5){  0, r0 + 1, 0, 0, 0}, pv_in) * il1;
                const float64 p11 = v_f32_ld_tnsr_b((int5){ 64, r0 + 1, 0, 0, 0}, pv_in) * il1;
                const float64 p12 = v_f32_ld_tnsr_b((int5){128, r0 + 1, 0, 0, 0}, pv_in) * il1;
                const float64 p13 = v_f32_ld_tnsr_b((int5){192, r0 + 1, 0, 0, 0}, pv_in) * il1;
                bfloat128 sg0a, sg0b, sg1a, sg1b;
                const bfloat128 b0a = convert_float128_to_bfloat128((float128){p00, p01}, SW_LINEAR | SW_RHNE);
                const bfloat128 b0b = convert_float128_to_bfloat128((float128){p02, p03}, SW_LINEAR | SW_RHNE);
                const bfloat128 b1a = convert_float128_to_bfloat128((float128){p10, p11}, SW_LINEAR | SW_RHNE);
                const bfloat128 b1b = convert_float128_to_bfloat128((float128){p12, p13}, SW_LINEAR | SW_RHNE);
                V9PV_SIGMOID4_BF16_FAST(g0a, g0b, g1a, g1b, sg0a, sg0b, sg1a, sg1b);
                v_bf16_st_tnsr((int5){cur_col +   0, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b0a, sg0a));
                v_bf16_st_tnsr((int5){cur_col + 128, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b0b, sg0b));
                v_bf16_st_tnsr((int5){cur_col + 256, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b1a, sg1a));
                v_bf16_st_tnsr((int5){cur_col + 384, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b1b, sg1b));
            }

            // Half 1: issue 1st-half qkvg loads for g+1 FIRST (g0a..g1b are dead!), then finalize rows {2,3}!
            int nxt_tok = 0, nxt_col = 0, nxt_val = 0;
            if (g + 1 < end[1]) {
                const int nr0     = (g + 1) << 2;
                const int nbi     = nr0 >> M_shift;
                const int ns      = b_grp1 ? 0 : (nbi >> 1);
                const int ngid    = ns ? gid1 : gid0;
                const int nr_loc0 = nr0 & M_mask;
                const int nkh     = split_kh ? sf_kh0 : (nbi & 1);
                nxt_tok = ngid * G + (nr_loc0 >> 3);
                nxt_col = (nkh << 11) + ((nr_loc0 & 7) << 8);
                nxt_val = ((unsigned int)nxt_tok < (unsigned int)T_chunk);
                if (nxt_val) {
                    const int ngc = 5120 + nxt_col;
                    g0a = v_bf16_ld_tnsr_b((int5){ngc +   0, nxt_tok, 0, 0, 0}, qkvg, SW_L0CS);
                    g0b = v_bf16_ld_tnsr_b((int5){ngc + 128, nxt_tok, 0, 0, 0}, qkvg, SW_L0CS);
                    g1a = v_bf16_ld_tnsr_b((int5){ngc + 256, nxt_tok, 0, 0, 0}, qkvg, SW_L0CS);
                    g1b = v_bf16_ld_tnsr_b((int5){ngc + 384, nxt_tok, 0, 0, 0}, qkvg, SW_L0CS);
                }
            }

            if (cur_val) {
                const float64 il2 = v_f32_shuffle_b(invl_vec, b_l2, 0, invl_vec);
                const float64 il3 = v_f32_shuffle_b(invl_vec, b_l3, 0, invl_vec);
                const float64 p20 = v_f32_ld_tnsr_b((int5){  0, r0 + 2, 0, 0, 0}, pv_in) * il2;
                const float64 p21 = v_f32_ld_tnsr_b((int5){ 64, r0 + 2, 0, 0, 0}, pv_in) * il2;
                const float64 p22 = v_f32_ld_tnsr_b((int5){128, r0 + 2, 0, 0, 0}, pv_in) * il2;
                const float64 p23 = v_f32_ld_tnsr_b((int5){192, r0 + 2, 0, 0, 0}, pv_in) * il2;
                const float64 p30 = v_f32_ld_tnsr_b((int5){  0, r0 + 3, 0, 0, 0}, pv_in) * il3;
                const float64 p31 = v_f32_ld_tnsr_b((int5){ 64, r0 + 3, 0, 0, 0}, pv_in) * il3;
                const float64 p32 = v_f32_ld_tnsr_b((int5){128, r0 + 3, 0, 0, 0}, pv_in) * il3;
                const float64 p33 = v_f32_ld_tnsr_b((int5){192, r0 + 3, 0, 0, 0}, pv_in) * il3;
                bfloat128 sg2a, sg2b, sg3a, sg3b;
                const bfloat128 b2a = convert_float128_to_bfloat128((float128){p20, p21}, SW_LINEAR | SW_RHNE);
                const bfloat128 b2b = convert_float128_to_bfloat128((float128){p22, p23}, SW_LINEAR | SW_RHNE);
                const bfloat128 b3a = convert_float128_to_bfloat128((float128){p30, p31}, SW_LINEAR | SW_RHNE);
                const bfloat128 b3b = convert_float128_to_bfloat128((float128){p32, p33}, SW_LINEAR | SW_RHNE);
                V9PV_SIGMOID4_BF16_FAST(g2a, g2b, g3a, g3b, sg2a, sg2b, sg3a, sg3b);
                v_bf16_st_tnsr((int5){cur_col + 512, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b2a, sg2a));
                v_bf16_st_tnsr((int5){cur_col + 640, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b2b, sg2b));
                v_bf16_st_tnsr((int5){cur_col + 768, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b3a, sg3a));
                v_bf16_st_tnsr((int5){cur_col + 896, cur_tok, 0, 0, 0}, out_bf16, v_bf16_mul_b(b3b, sg3b));
            }
            cur_tok = nxt_tok; cur_col = nxt_col; cur_val = nxt_val;
        }
        return;
    }

    int last_s = -1;
    int gid = 0, is_first = 0, is_last = 0, sf_kh = 0;

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 2;
        const int bi = r0 >> M_shift;
        const int s  = split_kh ? 0 : (bi >> 1);
        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            const int sf = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta));
            is_first = sf & 1;
            is_last  = (sf >> 1) & 1;
            sf_kh    = (sf >> 4) & 1;
        }

        if (!is_last) {
            if (is_first) {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const float64 p0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 p1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 p2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 p3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 q0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 q1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 q2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 q3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    v_f32_st_tnsr((int5){  0, ra, 0, 0, 0}, o_acc, p0);
                    v_f32_st_tnsr((int5){ 64, ra, 0, 0, 0}, o_acc, p1);
                    v_f32_st_tnsr((int5){128, ra, 0, 0, 0}, o_acc, p2);
                    v_f32_st_tnsr((int5){192, ra, 0, 0, 0}, o_acc, p3);
                    v_f32_st_tnsr((int5){  0, rb, 0, 0, 0}, o_acc, q0);
                    v_f32_st_tnsr((int5){ 64, rb, 0, 0, 0}, o_acc, q1);
                    v_f32_st_tnsr((int5){128, rb, 0, 0, 0}, o_acc, q2);
                    v_f32_st_tnsr((int5){192, rb, 0, 0, 0}, o_acc, q3);
                }
            } else {
                const float64 al_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, alpha_in);
                const float64 al_arr[4] = {
                    v_f32_shuffle_b(al_vec, b_l0, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l1, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l2, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l3, 0, al_vec),
                };
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const float64 va = al_arr[k], vb = al_arr[k + 1];
                    const float64 p0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 p1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 p2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 p3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 a0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, o_acc);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, o_acc);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc);
                    const float64 q0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 q1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 q2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 q3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    const float64 b0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, o_acc);
                    const float64 b1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, o_acc);
                    const float64 b2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc);
                    const float64 b3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc);
                    v_f32_st_tnsr((int5){  0, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a0, va, p0));
                    v_f32_st_tnsr((int5){ 64, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a1, va, p1));
                    v_f32_st_tnsr((int5){128, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a2, va, p2));
                    v_f32_st_tnsr((int5){192, ra, 0, 0, 0}, o_acc, v_f32_mac_b(a3, va, p3));
                    v_f32_st_tnsr((int5){  0, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b0, vb, q0));
                    v_f32_st_tnsr((int5){ 64, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b1, vb, q1));
                    v_f32_st_tnsr((int5){128, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b2, vb, q2));
                    v_f32_st_tnsr((int5){192, rb, 0, 0, 0}, o_acc, v_f32_mac_b(b3, vb, q3));
                }
            }
        } else {
            const int r_loc0 = r0 & M_mask;
            const int tok_log = gid * G + (r_loc0 >> 3);
            if ((unsigned int)tok_log < (unsigned int)T_chunk) {
                const int tok = use_perm
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){tok_log, 0, 0, 0, 0}, perm_idx))
                    : tok_log;
                const int kh = split_kh ? sf_kh : (bi & 1);
                const float64 invl_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, invl_in);
                const float64 al_vec   = is_first ? (float64)0.0f : v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, alpha_in);
                const float64 invl_arr[4] = {
                    v_f32_shuffle_b(invl_vec, b_l0, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l1, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l2, 0, invl_vec),
                    v_f32_shuffle_b(invl_vec, b_l3, 0, invl_vec),
                };
                const float64 al_arr[4] = {
                    v_f32_shuffle_b(al_vec, b_l0, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l1, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l2, 0, al_vec),
                    v_f32_shuffle_b(al_vec, b_l3, 0, al_vec),
                };
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 4; k += 2) {
                    const int ra = r0 + k, rb = ra + 1;
                    const int cola = (kh << 11) + (((r_loc0 + k + 0) & 7) << 8);
                    const int colb = (kh << 11) + (((r_loc0 + k + 1) & 7) << 8);
                    const float64 pa0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
                    const float64 pa1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
                    const float64 pa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
                    const float64 pa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
                    const float64 pb0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
                    const float64 pb1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
                    const float64 pb2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
                    const float64 pb3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);
                    float64 oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3;
                    if (is_first) {
                        oa0 = pa0; oa1 = pa1; oa2 = pa2; oa3 = pa3;
                        ob0 = pb0; ob1 = pb1; ob2 = pb2; ob3 = pb3;
                    } else {
                        const float64 ala = al_arr[k + 0], alb = al_arr[k + 1];
                        oa0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, o_acc), ala, pa0);
                        oa1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, o_acc), ala, pa1);
                        oa2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc), ala, pa2);
                        oa3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc), ala, pa3);
                        ob0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, o_acc), alb, pb0);
                        ob1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, o_acc), alb, pb1);
                        ob2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc), alb, pb2);
                        ob3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc), alb, pb3);
                    }
                    const float64 ila = invl_arr[k + 0], ilb = invl_arr[k + 1];
                    oa0 *= ila; oa1 *= ila; oa2 *= ila; oa3 *= ila;
                    ob0 *= ilb; ob1 *= ilb; ob2 *= ilb; ob3 *= ilb;
                    bfloat128 ba0 = convert_float128_to_bfloat128((float128){oa0, oa1}, SW_LINEAR | SW_RHNE);
                    bfloat128 ba1 = convert_float128_to_bfloat128((float128){oa2, oa3}, SW_LINEAR | SW_RHNE);
                    bfloat128 bb0 = convert_float128_to_bfloat128((float128){ob0, ob1}, SW_LINEAR | SW_RHNE);
                    bfloat128 bb1 = convert_float128_to_bfloat128((float128){ob2, ob3}, SW_LINEAR | SW_RHNE);
                    if (apply_gate) {
                        const bfloat128 ga0 = v_bf16_ld_tnsr_b((int5){5120 + cola +   0, tok, 0, 0, 0}, qkvg);
                        const bfloat128 ga1 = v_bf16_ld_tnsr_b((int5){5120 + cola + 128, tok, 0, 0, 0}, qkvg);
                        const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){5120 + colb +   0, tok, 0, 0, 0}, qkvg);
                        const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){5120 + colb + 128, tok, 0, 0, 0}, qkvg);
                        bfloat128 sga0, sga1, sgb0, sgb1;
                        V9PV_SIGMOID4_BF16_FAST(ga0, ga1, gb0, gb1, sga0, sga1, sgb0, sgb1);
                        ba0 = v_bf16_mul_b(ba0, sga0);
                        ba1 = v_bf16_mul_b(ba1, sga1);
                        bb0 = v_bf16_mul_b(bb0, sgb0);
                        bb1 = v_bf16_mul_b(bb1, sgb1);
                    }
                    v_bf16_st_tnsr((int5){cola +   0, tok, 0, 0, 0}, out_bf16, ba0);
                    v_bf16_st_tnsr((int5){cola + 128, tok, 0, 0, 0}, out_bf16, ba1);
                    v_bf16_st_tnsr((int5){colb +   0, tok, 0, 0, 0}, out_bf16, bb0);
                    v_bf16_st_tnsr((int5){colb + 128, tok, 0, 0, 0}, out_bf16, bb1);
                }
            }
        }
    }
}
