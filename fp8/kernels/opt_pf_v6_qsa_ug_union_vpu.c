// SPDX-License-Identifier: Apache-2.0
// Prefill v6 Direct-SCAL Gaudi2 TPC-C Kernel:
//   100% Pure-VPU O(1)-in-Context Bitonic-Sort + Segmented-Prefix-OR + Squeeze-Store Union
//   (`opt_pf_v6_qsa_ug_union_vpu.o` v3 — 16-lane dual-group shuffle, zero VPRED spills, zero ST_TNSR->LD_G!).
//
// Features:
//   - Supports G in {4, 8, 16} (vpu_k[128] = 32 KiB VLM, total VLM < 36 KiB << 64 KiB!).
//   - 100% Pure-VPU tail merge & valid_lim & overflow sentinel (ZERO scalar readbacks!).
//   - Uses Gaudi 2 native 16-lane dual-group `shuffle.i32` (`0x80..0x8F`) -> zero `mov_g` in shifts/bcasts!
//   - Uses hardware predicate polarity (`up0..up5` only, ZERO `dn0..dn5` / ZERO VPRED VLM spills!).
//   - Strictly sorted ascending `union_blks` -> higher HBM DRAM row-buffer locality in KV gather!
//
// Tensors (7, dim 0 fastest — exact drop-in ABI with opt_pf_v6_qsa_ug_union.o):
//   0 blk_ids    I32 [512, T_full]        Q8 indexer output block IDs
//   1 pos        I32 [T_full]             token KV positions (-1 = padded)
//   2 s_gmask    I32 [kMaskCap, 24]       unused (kept for ABI compatibility)
//   3 union_blks I32 [U_cap, n_groups]    output sorted union block IDs
//   4 local_mask I32 [U_cap, n_groups]    output per-block G-bit token masks
//   5 valid_lim  I32 [G, n_groups]        output per-token valid token limits
//   6 ucnt_out   I32 [n_groups]           output union block counts (PCIe host-mapped)
// Scalar SRFs (5): S0 tok_off, S1 G (4, 8, or 16), S2 pos0_blk (unused), S3 n_vis_max, S4 real_len.
// Index space: dim 1 = cid in [0 .. 24) -> add_tpc(..., 24u, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int64 vpu_k[128];     // 32 KiB VLM: up to 16*512 = 8,192 keys `(blk << 5) | tok`
__local__ int   v6v_nvis[16];   //  64 B SLM
__local__ int   v6v_tcnt[16];   //  64 B SLM

#define V6V_SENT_KEY  0x7ffffff0
#define V6V_SENT_BLK  0x03ffffff

#define V6V_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                         \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

#define V6V_OR_BCAST1(V, SH4, SH2, SH1) do {                                                          \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) |= v_u32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

#define V6V_CE2_SHF(V0, V1, SHF, M0, POL0, M1, POL1) do {                                             \
    const int64 _p0 = v_i32_shuffle_b((V0), (SHF), 0, (V0));                                          \
    const int64 _p1 = v_i32_shuffle_b((V1), (SHF), 0, (V1));                                          \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), (POL0));                                                   \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M1), (POL1));                                                   \
} while (0)

#define V6V_CE2_GRP(V0, V1, M0, POL0, M1, POL1) do {                                                  \
    const int64 _p0 = v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                        \
    const int64 _p1 = v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                        \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), (POL0));                                                   \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M1), (POL1));                                                   \
} while (0)

#define V6V_CE2_DG(V0, V1, D0, D1, D2, D3, M0, POL0, M1, POL1) do {                                   \
    const int64 _p0 = v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V0)); \
    const int64 _p1 = v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V1)); \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), (POL0));                                                   \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M1), (POL1));                                                   \
} while (0)

#define V6V_CE4_SHF(V0, V1, V2, V3, SHF, M0, M1) do {                                                 \
    const int64 _p0 = v_i32_shuffle_b((V0), (SHF), 0, (V0));                                          \
    const int64 _p1 = v_i32_shuffle_b((V1), (SHF), 0, (V1));                                          \
    const int64 _p2 = v_i32_shuffle_b((V2), (SHF), 0, (V2));                                          \
    const int64 _p3 = v_i32_shuffle_b((V3), (SHF), 0, (V3));                                          \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    const int64 _n2 = v_i32_min_b((V2), _p2), _x2 = v_i32_max_b((V2), _p2);                           \
    const int64 _n3 = v_i32_min_b((V3), _p3), _x3 = v_i32_max_b((V3), _p3);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), 0);                                                        \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M0), 0);                                                        \
    (V2) = v_i32_mov_vb(_x2, 0, _n2, (M1), 0);                                                        \
    (V3) = v_i32_mov_vb(_x3, 0, _n3, (M1), 0);                                                        \
} while (0)

#define V6V_CE4_GRP(V0, V1, V2, V3, M0, M1) do {                                                      \
    const int64 _p0 = v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                        \
    const int64 _p1 = v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                        \
    const int64 _p2 = v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                        \
    const int64 _p3 = v_i32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                        \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    const int64 _n2 = v_i32_min_b((V2), _p2), _x2 = v_i32_max_b((V2), _p2);                           \
    const int64 _n3 = v_i32_min_b((V3), _p3), _x3 = v_i32_max_b((V3), _p3);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), 0);                                                        \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M0), 0);                                                        \
    (V2) = v_i32_mov_vb(_x2, 0, _n2, (M1), 0);                                                        \
    (V3) = v_i32_mov_vb(_x3, 0, _n3, (M1), 0);                                                        \
} while (0)

#define V6V_CE4_DG(V0, V1, V2, V3, D0, D1, D2, D3, M0, M1) do {                                       \
    const int64 _p0 = v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V0)); \
    const int64 _p1 = v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V1)); \
    const int64 _p2 = v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V2)); \
    const int64 _p3 = v_i32_mov_dual_group_all_b((V3), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (V3)); \
    const int64 _n0 = v_i32_min_b((V0), _p0), _x0 = v_i32_max_b((V0), _p0);                           \
    const int64 _n1 = v_i32_min_b((V1), _p1), _x1 = v_i32_max_b((V1), _p1);                           \
    const int64 _n2 = v_i32_min_b((V2), _p2), _x2 = v_i32_max_b((V2), _p2);                           \
    const int64 _n3 = v_i32_min_b((V3), _p3), _x3 = v_i32_max_b((V3), _p3);                           \
    (V0) = v_i32_mov_vb(_x0, 0, _n0, (M0), 0);                                                        \
    (V1) = v_i32_mov_vb(_x1, 0, _n1, (M0), 0);                                                        \
    (V2) = v_i32_mov_vb(_x2, 0, _n2, (M1), 0);                                                        \
    (V3) = v_i32_mov_vb(_x3, 0, _n3, (M1), 0);                                                        \
} while (0)

// Gaudi 2 `shuffle.i32` index byte for lane `idx16` in [0..15] within a 16-lane dual group:
//   bit 7 (0x80) = write enable, bit 5 (0x20) = group select (idx16 >> 3), bits [2:0] = elem in group (idx16 & 7)!
#define V6V_SHF16_U32(IDX16) ((((IDX16) & 7u) | (((IDX16) & 8u) << 2) | 0x80u) * 0x01010101u)

// Intra-group shuffle + mov_g + mov_dg shift right by k in {1, 2, 4} (100% Gaudi 2 bit-5 safe!)
static inline int64 v6v_shr_shf(int64 x, uchar256 shf_r, bool64 p_g1, bool64 p_dg, bool64 p_lo, int64 fill) {
    const int64 s_in = v_i32_shuffle_b(x, shf_r, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,  0, s_in, p_g1, 0);
    r       = v_i32_mov_vb(s_dg, 0, r,    p_dg, 0);
    return    v_i32_mov_vb(fill, 0, r,    p_lo, 0);
}

static inline int64 v6v_shr8(int64 x, bool64 p_dg, bool64 p_lo8, int64 fill) {
    const int64 s_g  = v_i32_mov_group_b(x, DM_ALL_MASK, DM_SWAP_GRP, x);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, s_g);
    const int64 r    = v_i32_mov_vb(s_dg, 0, s_g, p_dg,  0);
    return             v_i32_mov_vb(fill, 0, r,   p_lo8, 0);
}

// Intra-group shuffle + mov_g + mov_dg shift left by 1
static inline int64 v6v_shl1(int64 x, uchar256 shf_l1, bool64 p_g0, bool64 p_dg, bool64 p_l63, int64 next0) {
    const int64 s_in = v_i32_shuffle_b(x, shf_l1, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,   0, s_in, p_g0,  0);
    r       = v_i32_mov_vb(s_dg,  0, r,    p_dg,  0);
    return    v_i32_mov_vb(next0, 0, r,    p_l63, 0);
}

static inline int64 v6v_rev64(int64 x, uchar256 sh_rev) {
    const int64 a = v_i32_shuffle_b(x, sh_rev, 0, x);
    const int64 b = v_i32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, a);
    return v_i32_mov_dual_group_all_b(b, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, b);
}

static inline int64 v6v_bcast_l0(int64 x, uchar256 sh_l0) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, x);
    return          v_i32_shuffle_b(v, sh_l0, 0, v);
}

static inline int64 v6v_bcast_l63(int64 x, uchar256 sh_l15) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, x);
    return          v_i32_shuffle_b(v, sh_l15, 0, v);
}

#define V6V_SQZ_ST(PAIR, COORD, T_BLK, T_MSK, VAL_B, VAL_M, PRED) do {                                \
    if ((PAIR) == 0) {                                                                                \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, (VAL_B), 0, (PRED), 0);                                \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, (VAL_M), 0, (PRED), 0);                                \
    } else {                                                                                          \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, (VAL_B), 0, (PRED), 0);                                \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, (VAL_M), 0, (PRED), 0);                                \
    }                                                                                                 \
} while (0)

void main(tensor blk_ids, tensor pos, tensor s_gmask,
          tensor union_blks, tensor local_mask, tensor valid_lim, tensor ucnt_out,
          int tok_off, int G, int pos0_blk, int n_vis_max, int real_len) {
    (void)s_gmask;
    const int inputs_sorted = pos0_blk & 1;
    cache_invalidate(SW_D);

    const int cid = get_index_space_offset()[1];
    if (cid >= 24) return;

    const int U_cap      = get_dim_size(union_blks, 0);
    const int n_groups   = get_dim_size(union_blks, 1);
    const int V          = G << 3;  // 32 (G=4), 64 (G=8), 128 (G=16)
    const int K_log      = (G == 16) ? 7 : ((G == 8) ? 6 : 5);
    const int max_tail_d = (G >> 2) + 2;
    const int n_vis_cl   = n_vis_max;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
    const uint64 l8      = lanes_u & 7u;
    const uint64 l16     = lanes_u & 15u;
    const uint64 gbit    = l16 & 8u;  // keeps bit 5 uniform per group (0 in G0, 0x20 in G1)!

    // Gaudi 2 `shuffle.i32` indexes within each 8-lane group (bit 5 = G1, bits [2:0] = elem in group)!
    const uint64 sh4_u   = V6V_SHF16_U32(gbit | (l8 ^ 4u));
    const uint64 sh2_u   = V6V_SHF16_U32(gbit | (l8 ^ 2u));
    const uint64 sh1_u   = V6V_SHF16_U32(gbit | (l8 ^ 1u));
    const uint64 shrev_u = V6V_SHF16_U32(gbit | (7u - l8));
    const uchar256 sh4    = *((const uchar256*)&sh4_u);
    const uchar256 sh2    = *((const uchar256*)&sh2_u);
    const uchar256 sh1    = *((const uchar256*)&sh1_u);
    const uchar256 sh_rev = *((const uchar256*)&shrev_u);

    const uint64 bl0_u  = (uint64)0x80808080u;  // DG0 G0 elem 0 (lane 0)
    const uint64 bl15_u = (uint64)0xa7a7a7a7u;  // DG3 G1 elem 7 (lane 63)
    const uchar256 sh_l0  = *((const uchar256*)&bl0_u);
    const uchar256 sh_l15 = *((const uchar256*)&bl15_u);

    const uint64 sr1_u = V6V_SHF16_U32(gbit | ((l8 - 1u) & 7u));
    const uint64 sr2_u = V6V_SHF16_U32(gbit | ((l8 - 2u) & 7u));
    const uint64 sr4_u = V6V_SHF16_U32(gbit | ((l8 - 4u) & 7u));
    const uint64 sl1_u = V6V_SHF16_U32(gbit | ((l8 + 1u) & 7u));
    const uchar256 sh_r1 = *((const uchar256*)&sr1_u);
    const uchar256 sh_r2 = *((const uchar256*)&sr2_u);
    const uchar256 sh_r4 = *((const uchar256*)&sr4_u);
    const uchar256 sh_l1 = *((const uchar256*)&sl1_u);

    // Keep ONLY the 6 base predicates (`up0..up5`) in VPRED registers — ZERO VLM spills!
    const bool64 up0 = v_u32_cmp_neq_b(lanes_u &  1u, 0u);
    const bool64 up1 = v_u32_cmp_neq_b(lanes_u &  2u, 0u);
    const bool64 up2 = v_u32_cmp_neq_b(lanes_u &  4u, 0u);
    const bool64 up3 = v_u32_cmp_neq_b(lanes_u &  8u, 0u);
    const bool64 up4 = v_u32_cmp_neq_b(lanes_u & 16u, 0u);
    const bool64 up5 = v_u32_cmp_neq_b(lanes_u & 32u, 0u);

    const int64  sent_kv = (int64)V6V_SENT_KEY;
    const int64  sent_bv = (int64)V6V_SENT_BLK;
    const uint64 z_u     = (uint64)0u;
    const int64  z_i     = (int64)0;
    const int64  one_i   = (int64)1;
    const int64  m1_i    = (int64)(-1);
    const int64  cap_lim = (int64)(U_cap - 80);

    int sqz_pair = 0;

    #pragma clang loop unroll(disable)
    for (int g = cid; g < n_groups; g += 24) {
        int g_min_blk = n_vis_cl;
        int first_t   = -1;
        int n_real_t  = 0;
        unsigned int ok_mask = 0u;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < G; ++t) {
            const int q_loc = g * G + t;
            int p = -1;
            if (q_loc < real_len) {
                p = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + q_loc, 0, 0, 0, 0}, pos));
            }
            if (p >= 0) {
                const int nv = (p + 1) >> 2;
                const int tc = (p + 1) & 3;
                v6v_nvis[t] = nv;
                v6v_tcnt[t] = tc;
                ok_mask |= (1u << t);
                ++n_real_t;
                if (nv < g_min_blk) g_min_blk = nv;
                if (first_t < 0) first_t = t;
            } else {
                v6v_nvis[t] = -1;
                v6v_tcnt[t] = 0;
            }
        }

        if (first_t < 0) {
            v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, z_i, G - 1, 0);
            v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out,  z_i, 0,     0);
            continue;
        }

        // ---- Stage 1: 256B Vector Load into VLM (+ Intra-64 Sort ONLY if !inputs_sorted!) ----
        if (inputs_sorted) {
            // Each token's 512 blk_ids are ALREADY strictly ascending -> load even tokens ASC, odd tokens DESC!
            // Skips ALL of Stage 1 (21 CE/vec) + Stage 2 ks=0..2 (3 full stages) -> 2.6x faster!
            #pragma clang loop unroll(disable)
            for (int t = 0; t < G; ++t) {
                const int nv = v6v_nvis[t];
                const int vbase = t << 3;
                if (nv < 0) {
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; ++c) vpu_k[vbase + c] = sent_kv;
                } else {
                    const int q = tok_off + g * G + t;
                    const unsigned int nv_lim = (nv < n_vis_cl) ? (unsigned int)nv : (unsigned int)n_vis_cl;
                    const int64 tv = (int64)t;
                    if ((t & 1) == 0) {
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < 8; ++c) {
                            const int64 b0 = v_i32_ld_tnsr_b((int5){c << 6, q, 0, 0, 0}, blk_ids);
                            vpu_k[vbase + c] = v_i32_mov_vb((b0 << 5) | tv, 0, sent_kv, v_u32_cmp_less_b(as_uint64(b0), nv_lim), 0);
                        }
                    } else {
                        #pragma clang loop unroll(disable)
                        for (int c = 0; c < 8; ++c) {
                            const int64 b0 = v_i32_ld_tnsr_b((int5){c << 6, q, 0, 0, 0}, blk_ids);
                            const int64 v0 = v_i32_mov_vb((b0 << 5) | tv, 0, sent_kv, v_u32_cmp_less_b(as_uint64(b0), nv_lim), 0);
                            vpu_k[vbase + (7 - c)] = v6v_rev64(v0, sh_rev);
                        }
                    }
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < G; ++t) {
                const int nv = v6v_nvis[t];
                const int vbase = t << 3;
                if (nv < 0) {
                    #pragma clang loop unroll(disable)
                    for (int c = 0; c < 8; ++c) vpu_k[vbase + c] = sent_kv;
                } else {
                    const int q = tok_off + g * G + t;
                    const unsigned int nv_lim = (nv < n_vis_cl) ? (unsigned int)nv : (unsigned int)n_vis_cl;
                    const int64 tv = (int64)t;
                    #pragma clang loop unroll(disable)
                    for (int c2 = 0; c2 < 8; c2 += 2) {
                        const int64 b0 = v_i32_ld_tnsr_b((int5){(c2 + 0) << 6, q, 0, 0, 0}, blk_ids);
                        const int64 b1 = v_i32_ld_tnsr_b((int5){(c2 + 1) << 6, q, 0, 0, 0}, blk_ids);
                        int64 v0 = v_i32_mov_vb((b0 << 5) | tv, 0, sent_kv, v_u32_cmp_less_b(as_uint64(b0), nv_lim), 0);
                        int64 v1 = v_i32_mov_vb((b1 << 5) | tv, 0, sent_kv, v_u32_cmp_less_b(as_uint64(b1), nv_lim), 0);

                        // Bitonic sub-stages k=1..5 using 1-cycle on-the-fly VPRED XORs (`up_k ^ up_j`)!
                        { const bool64 m = up1 ^ up0; V6V_CE2_SHF(v0, v1, sh1, m, 0, m, 0); }

                        { const bool64 m = up2 ^ up1; V6V_CE2_SHF(v0, v1, sh2, m, 0, m, 0); }
                        { const bool64 m = up2 ^ up0; V6V_CE2_SHF(v0, v1, sh1, m, 0, m, 0); }

                        { const bool64 m = up3 ^ up2; V6V_CE2_SHF(v0, v1, sh4, m, 0, m, 0); }
                        { const bool64 m = up3 ^ up1; V6V_CE2_SHF(v0, v1, sh2, m, 0, m, 0); }
                        { const bool64 m = up3 ^ up0; V6V_CE2_SHF(v0, v1, sh1, m, 0, m, 0); }

                        { const bool64 m = up4 ^ up3; V6V_CE2_GRP(v0, v1,      m, 0, m, 0); }
                        { const bool64 m = up4 ^ up2; V6V_CE2_SHF(v0, v1, sh4, m, 0, m, 0); }
                        { const bool64 m = up4 ^ up1; V6V_CE2_SHF(v0, v1, sh2, m, 0, m, 0); }
                        { const bool64 m = up4 ^ up0; V6V_CE2_SHF(v0, v1, sh1, m, 0, m, 0); }

                        { const bool64 m = up5 ^ up4; V6V_CE2_DG (v0, v1, 1, 0, 3, 2, m, 0, m, 0); }
                        { const bool64 m = up5 ^ up3; V6V_CE2_GRP(v0, v1,             m, 0, m, 0); }
                        { const bool64 m = up5 ^ up2; V6V_CE2_SHF(v0, v1, sh4,        m, 0, m, 0); }
                        { const bool64 m = up5 ^ up1; V6V_CE2_SHF(v0, v1, sh2,        m, 0, m, 0); }
                        { const bool64 m = up5 ^ up0; V6V_CE2_SHF(v0, v1, sh1,        m, 0, m, 0); }

                        // Final intra-64 merge: v0 ASC (pol=0), v1 DESC (pol=1)
                        V6V_CE2_DG (v0, v1, 2, 3, 0, 1, up5, 0, up5, 1);
                        V6V_CE2_DG (v0, v1, 1, 0, 3, 2, up4, 0, up4, 1);
                        V6V_CE2_GRP(v0, v1,             up3, 0, up3, 1);
                        V6V_CE2_SHF(v0, v1, sh4,        up2, 0, up2, 1);
                        V6V_CE2_SHF(v0, v1, sh2,        up1, 0, up1, 1);
                        V6V_CE2_SHF(v0, v1, sh1,        up0, 0, up0, 1);

                        vpu_k[vbase + c2 + 0] = v0;
                        vpu_k[vbase + c2 + 1] = v1;
                    }
                }
            }
        }

        // ---- Stage 2: Cross-Vector Bitonic Merge (`k_stage = (inputs_sorted ? 3 : 0) .. K_log - 1`) ----
        const int ks_start = inputs_sorted ? 3 : 0;
        #pragma clang loop unroll(disable)
        for (int ks = ks_start; ks < K_log; ++ks) {
            const int dir_sh = ks + 1;
            #pragma clang loop unroll(disable)
            for (int st = ks; st >= 0; --st) {
                const int stride = 1 << st;
                const int span   = stride << 1;
                if (stride >= 2) {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < V; base += span) {
                        const int asc = ((base >> dir_sh) & 1) == 0;
                        #pragma clang loop unroll(disable)
                        for (int j = 0; j < stride; j += 2) {
                            const int64 a0 = vpu_k[base + j + 0], b0 = vpu_k[base + j + 0 + stride];
                            const int64 a1 = vpu_k[base + j + 1], b1 = vpu_k[base + j + 1 + stride];
                            const int64 n0 = v_i32_min_b(a0, b0), x0 = v_i32_max_b(a0, b0);
                            const int64 n1 = v_i32_min_b(a1, b1), x1 = v_i32_max_b(a1, b1);
                            vpu_k[base + j + 0]          = asc ? n0 : x0;
                            vpu_k[base + j + 0 + stride] = asc ? x0 : n0;
                            vpu_k[base + j + 1]          = asc ? n1 : x1;
                            vpu_k[base + j + 1 + stride] = asc ? x1 : n1;
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < V; base += 4) {
                        const int asc0 = ((base >> dir_sh) & 1) == 0;
                        const int asc1 = (((base + 2) >> dir_sh) & 1) == 0;
                        const int64 a0 = vpu_k[base + 0], b0 = vpu_k[base + 1];
                        const int64 a1 = vpu_k[base + 2], b1 = vpu_k[base + 3];
                        const int64 n0 = v_i32_min_b(a0, b0), x0 = v_i32_max_b(a0, b0);
                        const int64 n1 = v_i32_min_b(a1, b1), x1 = v_i32_max_b(a1, b1);
                        vpu_k[base + 0] = asc0 ? n0 : x0; vpu_k[base + 1] = asc0 ? x0 : n0;
                        vpu_k[base + 2] = asc1 ? n1 : x1; vpu_k[base + 3] = asc1 ? x1 : n1;
                    }
                }
            }

            // Single compact L1I-resident intra-64 merge pass (~26 KiB total kernel, ZERO VPRED spills!)
            #pragma clang loop unroll(disable)
            for (int vi = 0; vi < V; vi += 4) {
                const bool64 flip0 = (bool64)(int)(((vi >> dir_sh) & 1) != 0);
                const bool64 flip1 = (bool64)(int)((((vi + 2) >> dir_sh) & 1) != 0);
                int64 v0 = vpu_k[vi + 0], v1 = vpu_k[vi + 1], v2 = vpu_k[vi + 2], v3 = vpu_k[vi + 3];
                V6V_CE4_DG (v0, v1, v2, v3, 2, 3, 0, 1, up5 ^ flip0, up5 ^ flip1);
                V6V_CE4_DG (v0, v1, v2, v3, 1, 0, 3, 2, up4 ^ flip0, up4 ^ flip1);
                V6V_CE4_GRP(v0, v1, v2, v3,             up3 ^ flip0, up3 ^ flip1);
                V6V_CE4_SHF(v0, v1, v2, v3, sh4,        up2 ^ flip0, up2 ^ flip1);
                V6V_CE4_SHF(v0, v1, v2, v3, sh2,        up1 ^ flip0, up1 ^ flip1);
                V6V_CE4_SHF(v0, v1, v2, v3, sh1,        up0 ^ flip0, up0 ^ flip1);
                vpu_k[vi + 0] = v0; vpu_k[vi + 1] = v1; vpu_k[vi + 2] = v2; vpu_k[vi + 3] = v3;
            }
        }

        // ---- Stage 3: 100% Pure-VPU Segmented-Prefix-OR + Squeeze-Store + Pure-VPU Tail Merge ----
        const int pair_id = sqz_pair++ & 1;
        const int5 dst    = (int5){0, g, 0, 0, 0};
        if (pair_id == 0) {
            reset_sqz_cntr(0, 0);
            reset_sqz_cntr(1, 0);
        } else {
            reset_sqz_cntr(2, 0);
            reset_sqz_cntr(3, 0);
        }

        const bool64 pr1_g1  = v_u32_cmp_eq_b(l16, 8u);
        const bool64 pr1_dg  = v_u32_cmp_eq_b(l16, 0u);
        const bool64 pr1_lo  = v_u32_cmp_eq_b(lanes_u, 0u);
        const bool64 pr2_g1  = v_u32_cmp_geq_b(l16, 8u) & v_u32_cmp_less_b(l16, 10u);
        const bool64 pr2_dg  = v_u32_cmp_less_b(l16, 2u);
        const bool64 pr2_lo  = v_u32_cmp_less_b(lanes_u, 2u);
        const bool64 pr4_g1  = v_u32_cmp_geq_b(l16, 8u) & v_u32_cmp_less_b(l16, 12u);
        const bool64 pr4_dg  = v_u32_cmp_less_b(l16, 4u);
        const bool64 pr4_lo  = v_u32_cmp_less_b(lanes_u, 4u);
        const bool64 pr8_dg  = v_u32_cmp_less_b(l16, 8u);
        const bool64 pr8_lo  = v_u32_cmp_less_b(lanes_u, 8u);
        const bool64 pl1_g0  = v_u32_cmp_eq_b(l16, 7u);
        const bool64 pl1_dg  = v_u32_cmp_eq_b(l16, 15u);
        const bool64 pl1_l63 = v_u32_cmp_eq_b(lanes_u, 63u);

        int64  prev_blk  = sent_bv;
        uint64 prev_mask = z_u;
        int64  u_old_v   = z_i;
        uint64 tailm_v   = z_u;
        const int64 gmin_v = (int64)g_min_blk;
        const int n_real_v = n_real_t << 3;
        const int tail_vi0 = (g_min_blk >= 512 && n_real_v > max_tail_d) ? (n_real_v - max_tail_d) : 0;

        #pragma clang loop unroll(disable)
        for (int vi = 0; vi < V; ++vi) {
            const int64 kv = vpu_k[vi];
            const int64 B  = kv >> 5;
            uint64 M       = (uint64)1u << (as_uint64(kv) & 31u);

            {
                const int64  b1 = v6v_shr_shf(B, sh_r1, pr1_g1, pr1_dg, pr1_lo, sent_bv);
                const uint64 m1 = as_uint64(v6v_shr_shf(as_int64(M), sh_r1, pr1_g1, pr1_dg, pr1_lo, z_i));
                M = v_u32_or_vb(M, m1, 0, M, v_i32_cmp_eq_b(B, b1), 0);
            }
            {
                const int64  b2 = v6v_shr_shf(B, sh_r2, pr2_g1, pr2_dg, pr2_lo, sent_bv);
                const uint64 m2 = as_uint64(v6v_shr_shf(as_int64(M), sh_r2, pr2_g1, pr2_dg, pr2_lo, z_i));
                M = v_u32_or_vb(M, m2, 0, M, v_i32_cmp_eq_b(B, b2), 0);
            }
            if (G >= 8) {
                const int64  b4 = v6v_shr_shf(B, sh_r4, pr4_g1, pr4_dg, pr4_lo, sent_bv);
                const uint64 m4 = as_uint64(v6v_shr_shf(as_int64(M), sh_r4, pr4_g1, pr4_dg, pr4_lo, z_i));
                M = v_u32_or_vb(M, m4, 0, M, v_i32_cmp_eq_b(B, b4), 0);
            }
            if (G >= 16) {
                const int64  b8 = v6v_shr8(B, pr8_dg, pr8_lo, sent_bv);
                const uint64 m8 = as_uint64(v6v_shr8(as_int64(M), pr8_dg, pr8_lo, z_i));
                M = v_u32_or_vb(M, m8, 0, M, v_i32_cmp_eq_b(B, b8), 0);
            }

            M = v_u32_or_vb(M, prev_mask, 0, M, v_i32_cmp_eq_b(B, prev_blk), 0);

            const int64 next0 = (vi + 1 < V) ? v6v_bcast_l0(vpu_k[vi + 1] >> 5, sh_l0) : sent_bv;
            const int64 B_nxt = v6v_shl1(B, sh_l1, pl1_g0, pl1_dg, pl1_l63, next0);
            const bool64 valid_b = v_i32_cmp_less_b(B, sent_bv);
            const bool64 emit    = valid_b & v_i32_cmp_neq_b(B, B_nxt);
            bool64 em_old        = emit & v_i32_cmp_less_b(B, gmin_v);

            prev_blk  = v6v_bcast_l63(B, sh_l15);
            prev_mask = as_uint64(v6v_bcast_l63(as_int64(M), sh_l15));

            if (((vi + 1) << 6) >= (U_cap - 80)) {
                int64 chk = u_old_v;
                V6V_SUM_BCAST1(chk, sh4, sh2, sh1);
                em_old = em_old & v_i32_cmp_less_b(chk, cap_lim);
            }

            const int64 m32 = v_i32_mov_vb(m1_i, 0, z_i, em_old, 0);
            const bool256 pred256 = v_i8_cmp_neq_b(*((const char256*)&m32), (char256)0);
            V6V_SQZ_ST(pair_id, dst, union_blks, local_mask, B, as_int64(M), pred256);
            u_old_v = v_i32_add_vb(u_old_v, one_i, 0, u_old_v, em_old, 0);

            if (vi >= tail_vi0 && vi < n_real_v) {
                const bool64 em_tail = emit & v_i32_cmp_geq_b(B, gmin_v);
                #pragma clang loop unroll(disable)
                for (int d = 0; d <= max_tail_d; ++d) {
                    uint64 dm = v_u32_mov_vb(M, 0, z_u, em_tail & v_i32_cmp_eq_b(B, (int64)(g_min_blk + d)), 0);
                    V6V_OR_BCAST1(dm, sh4, sh2, sh1);
                    tailm_v = v_u32_or_vb(tailm_v, dm, 0, tailm_v, v_i32_cmp_eq_b(lane_i, (int64)d), 0);
                }
            }
        }

        #pragma clang loop unroll(disable)
        for (int t = 0; t < G; ++t) {
            if (v6v_tcnt[t] > 0) {
                const int d = v6v_nvis[t] - g_min_blk;
                tailm_v = v_u32_or_vb(tailm_v, (uint64)(1u << t), 0, tailm_v, v_i32_cmp_eq_b(lane_i, (int64)d), 0);
            }
        }

        const bool64 t_ok  = v_u32_cmp_neq_b(tailm_v, 0u);
        int64 vlim_v       = m1_i;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < G; ++t) {
            const int tc = v6v_tcnt[t];
            if (tc > 0) {
                const int rel = v6v_nvis[t] - g_min_blk;
                const bool64 bel = t_ok & v_i32_cmp_less_b(lane_i, (int64)rel);
                int64 tot = v_i32_add_vb(u_old_v, one_i, 0, u_old_v, bel, 0);
                V6V_SUM_BCAST1(tot, sh4, sh2, sh1);
                vlim_v = v_i32_sel_eq_i32_b(lane_i, (int64)t, (tot << 2) + (int64)tc, vlim_v);
            }
        }

        int64 u_old_sum = u_old_v;
        V6V_SUM_BCAST1(u_old_sum, sh4, sh2, sh1);
        const bool64 not_ovf = v_i32_cmp_less_b(u_old_sum, cap_lim);
        const bool64 t_emit  = t_ok & not_ovf;
        const int64 tm32     = v_i32_mov_vb(m1_i, 0, z_i, t_emit, 0);
        const bool256 tpred  = v_i8_cmp_neq_b(*((const char256*)&tm32), (char256)0);
        V6V_SQZ_ST(pair_id, dst, union_blks, local_mask, lane_i + gmin_v, as_int64(tailm_v), tpred);

        if (pair_id == 0) {
            v_i32_st_tnsr_sqz(dst, union_blks, 0, z_i, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 1, z_i, SW_FLUSH, (bool256)0, 0);
        } else {
            v_i32_st_tnsr_sqz(dst, union_blks, 2, z_i, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst, local_mask, 3, z_i, SW_FLUSH, (bool256)0, 0);
        }

        int64 u_tot_v = v_i32_add_vb(u_old_v, one_i, 0, u_old_v, t_ok, 0);
        V6V_SUM_BCAST1(u_tot_v, sh4, sh2, sh1);
        const int64 u_out = v_i32_mov_vb(u_tot_v, 0, m1_i, not_ovf, 0);
        v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, u_out, 0, 0);

        const int64 full_toks_v = u_tot_v << 2;
        const bool64 ok_v = v_u32_cmp_neq_b(((uint64)ok_mask) & bit_sel, 0u);
        int64 vlim_out = v_i32_sel_geq_i32_b(vlim_v, z_i, vlim_v, full_toks_v);
        vlim_out = v_i32_mov_vb(vlim_out, 0, z_i, ok_v, 0);
        v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, vlim_out, G - 1, 0);
    }
}
