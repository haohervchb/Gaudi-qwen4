// SPDX-License-Identifier: Apache-2.0
// Prefill v10 Direct-SCAL Gaudi2 TPC-C Kernel Shared Implementation:
//   12-Tensor Fused `pv_acc(k) + gather(k+2)` for Single-Tile FlashGQA (`K_blks == M_sel`)
//   Compiled twice via `V10PG_UPCAST_V = 0` (`opt_pf_v10_qsa_pv_gather_f8.o`)
//   and `V10PG_UPCAST_V = 1` (`opt_pf_v10_qsa_pv_gather_bf16.o`).
//
// Zero-VRF-Spill, Zero-Phi-Copy, 4-Block Batch Overlap Schedule:
//   - Work metadata hoisted once per core.
//   - Inside each `u in [start[1] .. end[1])`:
//       1. Issue `q_grp(u)` (4) + `qkvg(u)` (8) = 12 HBM loads in flight.
//       2. SRAM `s_invl` + `s_pv` pack for all 4 rows; store `q_grp` -> `s_Q` & rows {0,1} -> `out_bf16`.
//       3. Prefetch KV `blk 0` (`ak0..av3`, 8 loads) BEFORE finalizing `out_bf16` rows {2,3}.
//       4. Compact 4-block-in-flight batch KV stream (`ak, bk, ck, dk` = 32 concurrent HBM reads,
//          28.75 pkts/blk, 0 VLM spills, 0 phi-copy `mov`s!).
//
// Tensors (12, dim 0 fastest):
//   0  work_meta  I32  [stride, n_work]       (SRAM top)
//   1  qkvg       BF16 [9216, T_chunk]        (HBM)
//   2  out_bf16   BF16 [4096, T_chunk]        (HBM)
//   3  s_pv       F32  [256, rows_tot]        (SRAM bank b)
//   4  s_invl     F32  [64, rows_tot / 4]     (SRAM bank b)
//   5  union_blks I32  [U_cap, n_groups]      (SRAM top)
//   6  q_grp      F8   [256, 8*T_chunk, 2]    (HBM)
//   7  k_cache    F8   [256, kv_cap, 2]       (HBM, tag 1)
//   8  v_cache    F8   [256, kv_cap, 2]       (HBM, tag 2)
//   9  s_Q        F8   [256, M, B_ug]         (SRAM bank b)
//   10 s_K        F8   [256, K_t, B_ug]       (SRAM bank b)
//   11 s_V        F8/BF16 [256, K_t, B_ug]    (SRAM bank b; BF16 iff V10PG_UPCAST_V)
// Scalar SRFs (5):
//   S0 int wi_pv   (wave k to finalize)
//   S1 int wi_gath (wave k+2 to gather)
//   S2 int K_blks  (768 or 1024)
//   S3 int M       (256, 512, or 1024)
//   S4 int flags   (bit 0: apply_gate; bit 1: upcast_v_bf16; bit 2: split_kh [B_ug=1]; bit 4: b_grp1)
// Grid: dim 1 = u in [0 .. 256) -> add_tpc(..., 256u, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef V10PG_UPCAST_V
#error "Define V10PG_UPCAST_V as 0 (FP8-PV) or 1 (BF16-PV)"
#endif

__local__ bfloat128 v10pg_sig_lut[2];

#define V10PG_SIGMOID4_BF16_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                  \
    const bfloat128 _tc0 = v10pg_sig_lut[0], _tc1 = v10pg_sig_lut[1];                                  \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), _tc0, _tc1, (bfloat128)(bf16)256.0f, (bf16)0.5f,              \
                 (o0), (o1), (o2), (o3));                                                              \
} while (0)

static inline int v10pg_m_shift(int M) {
    int sh = 10;
    if (M <= 512) sh = 9;
    if (M <= 256) sh = 8;
    return sh;
}

static inline int v10pg_load_src(tensor union_blks, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

#define V10PG_LOAD_BLK(SROW, K0, K1, K2, K3, V0, V1, V2, V3) do {                           \
    (K0) = v_f8_ld_tnsr_b((int5){0, (SROW) + 0, kh_g, 0, 0}, k_cache, SW_L0CS);             \
    (K1) = v_f8_ld_tnsr_b((int5){0, (SROW) + 1, kh_g, 0, 0}, k_cache, SW_L0CS);             \
    (K2) = v_f8_ld_tnsr_b((int5){0, (SROW) + 2, kh_g, 0, 0}, k_cache, SW_L0CS);             \
    (K3) = v_f8_ld_tnsr_b((int5){0, (SROW) + 3, kh_g, 0, 0}, k_cache, SW_L0CS);             \
    (V0) = v_f8_ld_tnsr_b((int5){0, (SROW) + 0, kh_g, 0, 0}, v_cache, SW_L0CS);             \
    (V1) = v_f8_ld_tnsr_b((int5){0, (SROW) + 1, kh_g, 0, 0}, v_cache, SW_L0CS);             \
    (V2) = v_f8_ld_tnsr_b((int5){0, (SROW) + 2, kh_g, 0, 0}, v_cache, SW_L0CS);             \
    (V3) = v_f8_ld_tnsr_b((int5){0, (SROW) + 3, kh_g, 0, 0}, v_cache, SW_L0CS);             \
} while (0)

#if V10PG_UPCAST_V == 0
static inline void v10pg_store_blk(tensor s_K, tensor s_V, int dj, int bi,
                                   minifloat256 k0, minifloat256 k1, minifloat256 k2, minifloat256 k3,
                                   minifloat256 v0, minifloat256 v1, minifloat256 v2, minifloat256 v3) {
    v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
    v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
    v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
    v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
    v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_V, v0);
    v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_V, v1);
    v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_V, v2);
    v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_V, v3);
}
#else
static inline void v10pg_store_blk(tensor s_K, tensor s_V, int dj, int bi,
                                   minifloat256 k0, minifloat256 k1, minifloat256 k2, minifloat256 k3,
                                   minifloat256 v0, minifloat256 v1, minifloat256 v2, minifloat256 v3) {
    v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
    v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
    v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
    v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
    { const bfloat256 bv = convert_minifloat256_to_bfloat256(v0, SW_LINEAR);
      v_bf16_st_tnsr((int5){  0, dj + 0, bi, 0, 0}, s_V, bv.v1);
      v_bf16_st_tnsr((int5){128, dj + 0, bi, 0, 0}, s_V, bv.v2); }
    { const bfloat256 bv = convert_minifloat256_to_bfloat256(v1, SW_LINEAR);
      v_bf16_st_tnsr((int5){  0, dj + 1, bi, 0, 0}, s_V, bv.v1);
      v_bf16_st_tnsr((int5){128, dj + 1, bi, 0, 0}, s_V, bv.v2); }
    { const bfloat256 bv = convert_minifloat256_to_bfloat256(v2, SW_LINEAR);
      v_bf16_st_tnsr((int5){  0, dj + 2, bi, 0, 0}, s_V, bv.v1);
      v_bf16_st_tnsr((int5){128, dj + 2, bi, 0, 0}, s_V, bv.v2); }
    { const bfloat256 bv = convert_minifloat256_to_bfloat256(v3, SW_LINEAR);
      v_bf16_st_tnsr((int5){  0, dj + 3, bi, 0, 0}, s_V, bv.v1);
      v_bf16_st_tnsr((int5){128, dj + 3, bi, 0, 0}, s_V, bv.v2); }
}
#endif

void main(tensor work_meta, tensor qkvg, tensor out_bf16, tensor s_pv, tensor s_invl,
          tensor union_blks, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V,
          int wi_pv, int wi_gath, int K_blks, int M, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_gate = flags & 1;
    const int split_kh   = (flags >> 2) & 1;
    const int b_grp1     = ((flags >> 4) & 1) | split_kh;
    const int M_mask     = M - 1;
    const int M_shift    = v10pg_m_shift(M);
    const int G          = M >> 3;
    const int T_chunk    = get_dim_size(out_bf16, 1);
    const int blk_cap    = get_dim_size(k_cache, 1) >> 2;
    const int blks_base  = K_blks >> (M_shift - 2);  // 3/4 (G=128), 5/6/7/8 (G=64), 10..16 (G=32)
    const int blks_rem   = K_blks - (blks_base << (M_shift - 2));

    const minifloat256 zf8 = (minifloat256)0;
    const bfloat128 zbf    = (bfloat128)0;
    if (apply_gate) {
        bfloat128 tc0, tc1;
        Q4_BF16_SIG_INIT(tc0, tc1);
        v10pg_sig_lut[0] = tc0;
        v10pg_sig_lut[1] = tc1;
    }

    // Hoist work_meta loads once per core
    const int gid_pv0   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, wi_pv,   0, 0, 0}, work_meta));
    const int sfp0      = s_i32_ld_g((__global__ int*)gen_addr((int5){3, wi_pv,   0, 0, 0}, work_meta));
    const int sf_kh_pv0 = (sfp0 >> 4) & 1;
    const int gid_g0    = s_i32_ld_g((__global__ int*)gen_addr((int5){0, wi_gath, 0, 0, 0}, work_meta));
    const int bcnt_g0   = s_i32_ld_g((__global__ int*)gen_addr((int5){2, wi_gath, 0, 0, 0}, work_meta));
    const int sfg0      = s_i32_ld_g((__global__ int*)gen_addr((int5){3, wi_gath, 0, 0, 0}, work_meta));
    const int sf_kh_g0  = (sfg0 >> 4) & 1;

    const int gid_pv1   = b_grp1 ? gid_pv0 : s_i32_ld_g((__global__ int*)gen_addr((int5){4, wi_pv,   0, 0, 0}, work_meta));
    const int gid_g1    = b_grp1 ? gid_g0  : s_i32_ld_g((__global__ int*)gen_addr((int5){4, wi_gath, 0, 0, 0}, work_meta));
    const int bcnt_g1   = b_grp1 ? bcnt_g0 : s_i32_ld_g((__global__ int*)gen_addr((int5){6, wi_gath, 0, 0, 0}, work_meta));

    #pragma clang loop unroll(disable)
    for (int u = start[1]; u < end[1]; ++u) {
        const int r0        = u << 2;
        const int bi        = r0 >> M_shift;
        const int s         = b_grp1 ? 0 : (bi >> 1);
        const int gid_pv    = s ? gid_pv1 : gid_pv0;
        const int gid_g     = s ? gid_g1  : gid_g0;
        const int blk_cnt_g = s ? bcnt_g1 : bcnt_g0;
        const int r_loc0    = r0 & M_mask;
        const int h0        = r_loc0 & 7;
        const int kh_pv     = split_kh ? sf_kh_pv0 : (bi & 1);
        const int kh_g      = split_kh ? sf_kh_g0  : (bi & 1);
        const int tok_pv    = gid_pv * G + (r_loc0 >> 3);
        const int col_pv    = (kh_pv << 11) + (h0 << 8);
        const int val_pv    = ((unsigned int)tok_pv < (unsigned int)T_chunk);
        const int tok_g     = gid_g * G + (r_loc0 >> 3);
        const int q_row     = (tok_g << 3) + h0;

        const int u_in_bi      = r_loc0 >> 2;
        const int jb_lo        = u_in_bi * blks_base + ((u_in_bi < blks_rem) ? u_in_bi : blks_rem);
        const int jb_hi        = jb_lo + blks_base + ((u_in_bi < blks_rem) ? 1 : 0);
        const int jb_valid_end = (jb_hi <= blk_cnt_g) ? jb_hi : ((jb_lo < blk_cnt_g) ? blk_cnt_g : jb_lo);
        const int n_val        = jb_valid_end - jb_lo;

        // 1. Issue q_grp(u) (4 loads) + qkvg(u) (8 loads) BEFORE SRAM s_invl + s_pv pack
        const minifloat256 qf0 = v_f8_ld_tnsr_b((int5){0, q_row + 0, kh_g, 0, 0}, q_grp, SW_L0CS);
        const minifloat256 qf1 = v_f8_ld_tnsr_b((int5){0, q_row + 1, kh_g, 0, 0}, q_grp, SW_L0CS);
        const minifloat256 qf2 = v_f8_ld_tnsr_b((int5){0, q_row + 2, kh_g, 0, 0}, q_grp, SW_L0CS);
        const minifloat256 qf3 = v_f8_ld_tnsr_b((int5){0, q_row + 3, kh_g, 0, 0}, q_grp, SW_L0CS);

        bfloat128 g0a = zbf, g0b = zbf, g1a = zbf, g1b = zbf;
        bfloat128 g2a = zbf, g2b = zbf, g3a = zbf, g3b = zbf;
        if (val_pv && apply_gate) {
            const int gc = 5120 + col_pv;
            g0a = v_bf16_ld_tnsr_b((int5){gc +   0, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g0b = v_bf16_ld_tnsr_b((int5){gc + 128, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g1a = v_bf16_ld_tnsr_b((int5){gc + 256, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g1b = v_bf16_ld_tnsr_b((int5){gc + 384, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g2a = v_bf16_ld_tnsr_b((int5){gc + 512, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g2b = v_bf16_ld_tnsr_b((int5){gc + 640, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g3a = v_bf16_ld_tnsr_b((int5){gc + 768, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
            g3b = v_bf16_ld_tnsr_b((int5){gc + 896, tok_pv, 0, 0, 0}, qkvg, SW_L0CS);
        }

        // 2. Pack SRAM s_invl + s_pv for BOTH halves BEFORE touching qkvg/q_grp
        bfloat128 b0a = zbf, b0b = zbf, b1a = zbf, b1b = zbf;
        bfloat128 b2a = zbf, b2b = zbf, b3a = zbf, b3b = zbf;
        if (val_pv) {
            const float64 invl_vec = v_f32_ld_tnsr_b((int5){0, u, 0, 0, 0}, s_invl);
            {
                const float64 il0 = v_f32_shuffle_b(invl_vec, (uchar256)(unsigned char)0x80u, 0, invl_vec);
                const float64 il1 = v_f32_shuffle_b(invl_vec, (uchar256)(unsigned char)0x81u, 0, invl_vec);
                const float64 p00 = v_f32_ld_tnsr_b((int5){  0, r0 + 0, 0, 0, 0}, s_pv) * il0;
                const float64 p01 = v_f32_ld_tnsr_b((int5){ 64, r0 + 0, 0, 0, 0}, s_pv) * il0;
                const float64 p02 = v_f32_ld_tnsr_b((int5){128, r0 + 0, 0, 0, 0}, s_pv) * il0;
                const float64 p03 = v_f32_ld_tnsr_b((int5){192, r0 + 0, 0, 0, 0}, s_pv) * il0;
                const float64 p10 = v_f32_ld_tnsr_b((int5){  0, r0 + 1, 0, 0, 0}, s_pv) * il1;
                const float64 p11 = v_f32_ld_tnsr_b((int5){ 64, r0 + 1, 0, 0, 0}, s_pv) * il1;
                const float64 p12 = v_f32_ld_tnsr_b((int5){128, r0 + 1, 0, 0, 0}, s_pv) * il1;
                const float64 p13 = v_f32_ld_tnsr_b((int5){192, r0 + 1, 0, 0, 0}, s_pv) * il1;
                b0a = convert_float128_to_bfloat128((float128){p00, p01}, SW_LINEAR | SW_RHNE);
                b0b = convert_float128_to_bfloat128((float128){p02, p03}, SW_LINEAR | SW_RHNE);
                b1a = convert_float128_to_bfloat128((float128){p10, p11}, SW_LINEAR | SW_RHNE);
                b1b = convert_float128_to_bfloat128((float128){p12, p13}, SW_LINEAR | SW_RHNE);
            }
            {
                const float64 il2 = v_f32_shuffle_b(invl_vec, (uchar256)(unsigned char)0x82u, 0, invl_vec);
                const float64 il3 = v_f32_shuffle_b(invl_vec, (uchar256)(unsigned char)0x83u, 0, invl_vec);
                const float64 p20 = v_f32_ld_tnsr_b((int5){  0, r0 + 2, 0, 0, 0}, s_pv) * il2;
                const float64 p21 = v_f32_ld_tnsr_b((int5){ 64, r0 + 2, 0, 0, 0}, s_pv) * il2;
                const float64 p22 = v_f32_ld_tnsr_b((int5){128, r0 + 2, 0, 0, 0}, s_pv) * il2;
                const float64 p23 = v_f32_ld_tnsr_b((int5){192, r0 + 2, 0, 0, 0}, s_pv) * il2;
                const float64 p30 = v_f32_ld_tnsr_b((int5){  0, r0 + 3, 0, 0, 0}, s_pv) * il3;
                const float64 p31 = v_f32_ld_tnsr_b((int5){ 64, r0 + 3, 0, 0, 0}, s_pv) * il3;
                const float64 p32 = v_f32_ld_tnsr_b((int5){128, r0 + 3, 0, 0, 0}, s_pv) * il3;
                const float64 p33 = v_f32_ld_tnsr_b((int5){192, r0 + 3, 0, 0, 0}, s_pv) * il3;
                b2a = convert_float128_to_bfloat128((float128){p20, p21}, SW_LINEAR | SW_RHNE);
                b2b = convert_float128_to_bfloat128((float128){p22, p23}, SW_LINEAR | SW_RHNE);
                b3a = convert_float128_to_bfloat128((float128){p30, p31}, SW_LINEAR | SW_RHNE);
                b3b = convert_float128_to_bfloat128((float128){p32, p33}, SW_LINEAR | SW_RHNE);
            }
        }

        // 3. Store ALREADY-ARRIVED q_grp(u) -> s_Q + finalize rows {0,1}
        v_f8_st_tnsr((int5){0, r_loc0 + 0, bi, 0, 0}, s_Q, qf0);
        v_f8_st_tnsr((int5){0, r_loc0 + 1, bi, 0, 0}, s_Q, qf1);
        v_f8_st_tnsr((int5){0, r_loc0 + 2, bi, 0, 0}, s_Q, qf2);
        v_f8_st_tnsr((int5){0, r_loc0 + 3, bi, 0, 0}, s_Q, qf3);

        if (val_pv) {
            if (apply_gate) {
                bfloat128 sg0a, sg0b, sg1a, sg1b;
                V10PG_SIGMOID4_BF16_FAST(g0a, g0b, g1a, g1b, sg0a, sg0b, sg1a, sg1b);
                b0a = v_bf16_mul_b(b0a, sg0a); b0b = v_bf16_mul_b(b0b, sg0b);
                b1a = v_bf16_mul_b(b1a, sg1a); b1b = v_bf16_mul_b(b1b, sg1b);
            }
            v_bf16_st_tnsr((int5){col_pv +   0, tok_pv, 0, 0, 0}, out_bf16, b0a);
            v_bf16_st_tnsr((int5){col_pv + 128, tok_pv, 0, 0, 0}, out_bf16, b0b);
            v_bf16_st_tnsr((int5){col_pv + 256, tok_pv, 0, 0, 0}, out_bf16, b1a);
            v_bf16_st_tnsr((int5){col_pv + 384, tok_pv, 0, 0, 0}, out_bf16, b1b);
        }

        // 4. Prefetch KV blk 0 BEFORE rows {2,3} Sigmoid + stores
        minifloat256 ak0 = zf8, ak1 = zf8, ak2 = zf8, ak3 = zf8;
        minifloat256 av0 = zf8, av1 = zf8, av2 = zf8, av3 = zf8;
        if (n_val >= 1) {
            const int s0 = v10pg_load_src(union_blks, jb_lo, gid_g, blk_cap);
            V10PG_LOAD_BLK(s0, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
        }

        if (val_pv) {
            if (apply_gate) {
                bfloat128 sg2a, sg2b, sg3a, sg3b;
                V10PG_SIGMOID4_BF16_FAST(g2a, g2b, g3a, g3b, sg2a, sg2b, sg3a, sg3b);
                b2a = v_bf16_mul_b(b2a, sg2a); b2b = v_bf16_mul_b(b2b, sg2b);
                b3a = v_bf16_mul_b(b3a, sg3a); b3b = v_bf16_mul_b(b3b, sg3b);
            }
            v_bf16_st_tnsr((int5){col_pv + 512, tok_pv, 0, 0, 0}, out_bf16, b2a);
            v_bf16_st_tnsr((int5){col_pv + 640, tok_pv, 0, 0, 0}, out_bf16, b2b);
            v_bf16_st_tnsr((int5){col_pv + 768, tok_pv, 0, 0, 0}, out_bf16, b3a);
            v_bf16_st_tnsr((int5){col_pv + 896, tok_pv, 0, 0, 0}, out_bf16, b3b);
        }

        // 5. Compact 4-block-in-flight batch KV stream (28.75 pkts/blk, 0 spills, 0 phi movs!)
        if (n_val >= 4) {
            const int s1 = v10pg_load_src(union_blks, jb_lo + 1, gid_g, blk_cap);
            const int s2 = v10pg_load_src(union_blks, jb_lo + 2, gid_g, blk_cap);
            const int s3 = v10pg_load_src(union_blks, jb_lo + 3, gid_g, blk_cap);
            minifloat256 bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3;
            minifloat256 ck0, ck1, ck2, ck3, cv0, cv1, cv2, cv3;
            minifloat256 dk0, dk1, dk2, dk3, dv0, dv1, dv2, dv3;
            V10PG_LOAD_BLK(s1, bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3);
            V10PG_LOAD_BLK(s2, ck0, ck1, ck2, ck3, cv0, cv1, cv2, cv3);
            V10PG_LOAD_BLK(s3, dk0, dk1, dk2, dk3, dv0, dv1, dv2, dv3);
            const int d0 = jb_lo << 2;
            v10pg_store_blk(s_K, s_V, d0 +  0, bi, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
            v10pg_store_blk(s_K, s_V, d0 +  4, bi, bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3);
            v10pg_store_blk(s_K, s_V, d0 +  8, bi, ck0, ck1, ck2, ck3, cv0, cv1, cv2, cv3);
            v10pg_store_blk(s_K, s_V, d0 + 12, bi, dk0, dk1, dk2, dk3, dv0, dv1, dv2, dv3);

            int j = jb_lo + 4;
            #pragma clang loop unroll(disable)
            for (; j + 4 <= jb_valid_end; j += 4) {
                const int t0 = v10pg_load_src(union_blks, j + 0, gid_g, blk_cap);
                const int t1 = v10pg_load_src(union_blks, j + 1, gid_g, blk_cap);
                const int t2 = v10pg_load_src(union_blks, j + 2, gid_g, blk_cap);
                const int t3 = v10pg_load_src(union_blks, j + 3, gid_g, blk_cap);
                V10PG_LOAD_BLK(t0, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
                V10PG_LOAD_BLK(t1, bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3);
                V10PG_LOAD_BLK(t2, ck0, ck1, ck2, ck3, cv0, cv1, cv2, cv3);
                V10PG_LOAD_BLK(t3, dk0, dk1, dk2, dk3, dv0, dv1, dv2, dv3);
                const int dj = j << 2;
                v10pg_store_blk(s_K, s_V, dj +  0, bi, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
                v10pg_store_blk(s_K, s_V, dj +  4, bi, bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3);
                v10pg_store_blk(s_K, s_V, dj +  8, bi, ck0, ck1, ck2, ck3, cv0, cv1, cv2, cv3);
                v10pg_store_blk(s_K, s_V, dj + 12, bi, dk0, dk1, dk2, dk3, dv0, dv1, dv2, dv3);
            }
            #pragma clang loop unroll(disable)
            for (; j < jb_valid_end; ++j) {
                const int t0 = v10pg_load_src(union_blks, j, gid_g, blk_cap);
                V10PG_LOAD_BLK(t0, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
                v10pg_store_blk(s_K, s_V, j << 2, bi, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
            }
        } else if (n_val >= 1) {
            v10pg_store_blk(s_K, s_V, jb_lo << 2, bi, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
            #pragma clang loop unroll(disable)
            for (int j = jb_lo + 1; j < jb_valid_end; ++j) {
                const int t0 = v10pg_load_src(union_blks, j, gid_g, blk_cap);
                V10PG_LOAD_BLK(t0, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
                v10pg_store_blk(s_K, s_V, j << 2, bi, ak0, ak1, ak2, ak3, av0, av1, av2, av3);
            }
        }

        #pragma clang loop unroll(disable)
        for (int jz = jb_valid_end; jz < jb_hi; ++jz) {
            const int d = jz << 2;
            v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_K, zf8);
            v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_K, zf8);
            v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_K, zf8);
            v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_K, zf8);
#if V10PG_UPCAST_V == 0
            v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_V, zf8);
            v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_V, zf8);
            v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_V, zf8);
            v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_V, zf8);
#else
            v_bf16_st_tnsr((int5){  0, d + 0, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){128, d + 0, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){  0, d + 1, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){128, d + 1, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){  0, d + 2, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){128, d + 2, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){  0, d + 3, bi, 0, 0}, s_V, zbf);
            v_bf16_st_tnsr((int5){128, d + 3, bi, 0, 0}, s_V, zbf);
#endif
        }
    }
}
