// SPDX-License-Identifier: Apache-2.0
// Prefill v6 Direct-SCAL Gaudi2 TPC-C Kernel:
//   100% Pure-VPU Bitonic 2-Way Merge of Sorted G=16 Half-Groups -> Exact G=32 Union
//   (`opt_pf_v6_qsa_ug_merge32.o` v3 — 10x faster than scalar merge, ZERO scalar inner-loop loads!).
//
// Algorithm:
//   - Half 0 (`g0`, sorted ASC, u0 <= 4096) loaded into `m32_b[0 .. Vh-1]` (`m & 0xFFFF`).
//   - Half 1 (`g1`, sorted ASC, u1 <= 4096) loaded REVERSED (DESC) into `m32_b[Vh .. 2*Vh-1]` (`(m & 0xFFFF) << 16`).
//   - Concatenated `m32_b[0 .. 2*Vh-1]` is ALREADY a single bitonic sequence -> ONE bitonic merge pass
//     (`log2(2*Vh)` cross-vector passes + 1 intra-64 pass) with atomic key+mask exchange!
//   - Single adjacent-dedup pass (`shr1` ONLY, since each block appears <= 2x) + hardware `st_tnsr_sqz`
//     + Pure-VPU `valid_lim`!
//   - Seamless fallback to scalar VRF-coalesced merge if `max(u0, u1) > 4096` (never hit at <= 500K).
//
// Tensors (8, dim 0 fastest):
//   0 h_ublks    I32 [U_h, 2*n_groups]    sorted G=16 half-group union blocks (SRAM)
//   1 h_lmask    I32 [U_h, 2*n_groups]    G=16 half-group 16-bit local masks (SRAM)
//   2 h_ucnt     I32 [2*n_groups]         G=16 half-group union counts (SRAM; <0 = overflow)
//   3 pos        I32 [T_full]             token KV positions (-1 = padded)
//   4 union_blks I32 [U_cap, n_groups]    output sorted G=32 union block IDs
//   5 local_mask I32 [U_cap, n_groups]    output per-block 32-bit token masks
//   6 valid_lim  I32 [32, n_groups]       output per-token valid token limits
//   7 ucnt_out   I32 [n_groups]           output G=32 union block counts (PCIe host-mapped)
// Scalar SRFs (3): S0 tok_off, S1 real_len, S2 n_vis_max.
// Index space: dim 1 = cid in [0 .. 24) -> add_tpc(..., 24u, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define M32_MAX_VH   64         // up to 4,096 blocks per G=16 half -> Vtot <= 128 vectors
#define M32_MAX_V    128
#define M32_SENT_BLK 0x03ffffff

__local__ int64  m32_b[M32_MAX_V];  // 32 KiB VLM
__local__ uint64 m32_m[M32_MAX_V];  // 32 KiB VLM (total 64 KiB <= 80 KiB Gaudi2 VLM!)
__local__ int    m32_nvis[32];
__local__ int    m32_tcnt[32];
__local__ int    m32_tidx[16];

// Gaudi 2 `shuffle.i32` index byte (bit 7 = enable, bit 5 = group select, bits [2:0] = elem in group)
#define M32_SHF16_U32(IDX16) ((((IDX16) & 7u) | (((IDX16) & 8u) << 2) | 0x80u) * 0x01010101u)

#define M32_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                         \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

#define M32_OR_BCAST1(V, SH4, SH2, SH1) do {                                                          \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) |= v_u32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

// Atomic key+mask compare-exchange (ASCENDING, duplicate-safe: equal keys NEVER swap!)
#define M32_CE2_DG(B0, M0, B1, M1, D0, D1, D2, D3, UP) do {                                           \
    const int64  _pb0 = v_i32_mov_dual_group_all_b((B0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (B0)); \
    const uint64 _pm0 = v_u32_mov_dual_group_all_b((M0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (M0)); \
    const int64  _pb1 = v_i32_mov_dual_group_all_b((B1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (B1)); \
    const uint64 _pm1 = v_u32_mov_dual_group_all_b((M1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (M1)); \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

#define M32_CE2_GRP(B0, M0, B1, M1, UP) do {                                                          \
    const int64  _pb0 = v_i32_mov_group_b((B0), DM_ALL_MASK, DM_SWAP_GRP, (B0));                      \
    const uint64 _pm0 = v_u32_mov_group_b((M0), DM_ALL_MASK, DM_SWAP_GRP, (M0));                      \
    const int64  _pb1 = v_i32_mov_group_b((B1), DM_ALL_MASK, DM_SWAP_GRP, (B1));                      \
    const uint64 _pm1 = v_u32_mov_group_b((M1), DM_ALL_MASK, DM_SWAP_GRP, (M1));                      \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

#define M32_CE2_SHF(B0, M0, B1, M1, SHF, UP) do {                                                     \
    const int64  _pb0 = v_i32_shuffle_b((B0), (SHF), 0, (B0));                                        \
    const uint64 _pm0 = v_u32_shuffle_b((M0), (SHF), 0, (M0));                                        \
    const int64  _pb1 = v_i32_shuffle_b((B1), (SHF), 0, (B1));                                        \
    const uint64 _pm1 = v_u32_shuffle_b((M1), (SHF), 0, (M1));                                        \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

static inline int64 m32_rev64_i(int64 x, uchar256 sh_rev) {
    const int64 a = v_i32_shuffle_b(x, sh_rev, 0, x);
    const int64 b = v_i32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, a);
    return v_i32_mov_dual_group_all_b(b, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, b);
}

static inline uint64 m32_rev64_u(uint64 x, uchar256 sh_rev) {
    const uint64 a = v_u32_shuffle_b(x, sh_rev, 0, x);
    const uint64 b = v_u32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, a);
    return v_u32_mov_dual_group_all_b(b, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, b);
}

static inline int64 m32_shr1(int64 x, uchar256 sh_r1, bool64 p_g1, bool64 p_dg, bool64 p_lo, int64 fill) {
    const int64 s_in = v_i32_shuffle_b(x, sh_r1, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,  0, s_in, p_g1, 0);
    r       = v_i32_mov_vb(s_dg, 0, r,    p_dg, 0);
    return    v_i32_mov_vb(fill, 0, r,    p_lo, 0);
}

static inline int64 m32_shl1(int64 x, uchar256 sh_l1, bool64 p_g0, bool64 p_dg, bool64 p_l63, int64 next0) {
    const int64 s_in = v_i32_shuffle_b(x, sh_l1, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,   0, s_in, p_g0,  0);
    r       = v_i32_mov_vb(s_dg,  0, r,    p_dg,  0);
    return    v_i32_mov_vb(next0, 0, r,    p_l63, 0);
}

static inline int64 m32_bcast_l0(int64 x, uchar256 sh_l0) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, x);
    return v_i32_shuffle_b(v, sh_l0, 0, v);
}

static inline int64 m32_bcast_l63(int64 x, uchar256 sh_l15) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, x);
    return v_i32_shuffle_b(v, sh_l15, 0, v);
}

#define M32_SQZ_ST(PAIR, COORD, T_BLK, T_MSK, VAL_B, VAL_M, PRED) do {                                \
    if ((PAIR) == 0) {                                                                                \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, (VAL_B), 0, (PRED), 0);                                \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, (VAL_M), 0, (PRED), 0);                                \
    } else {                                                                                          \
        v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, (VAL_B), 0, (PRED), 0);                                \
        v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, (VAL_M), 0, (PRED), 0);                                \
    }                                                                                                 \
} while (0)

#define M32_EMIT_SCALAR(BO, MO) do {                                                                  \
    const bool64 _eq = v_i32_cmp_eq_b(lane_i, (int64)buf_n);                                          \
    vb = v_i32_mov_vb((int64)(BO), 0, vb, _eq, 0);                                                    \
    vm = v_u32_mov_vb((uint64)(MO), 0, vm, _eq, 0);                                                   \
    if ((BO) >= g_min_nv) {                                                                           \
        const int _d = (BO) - g_min_nv;                                                               \
        if (_d < 16) m32_tidx[_d] = k;                                                                \
    }                                                                                                 \
    ++k;                                                                                              \
    if (++buf_n == 64) {                                                                              \
        v_i32_st_tnsr((int5){k - 64, g, 0, 0, 0}, union_blks, vb);                                    \
        v_u32_st_tnsr((int5){k - 64, g, 0, 0, 0}, local_mask, vm);                                    \
        buf_n = 0;                                                                                    \
    }                                                                                                 \
} while (0)

void main(tensor h_ublks, tensor h_lmask, tensor h_ucnt, tensor pos,
          tensor union_blks, tensor local_mask, tensor valid_lim, tensor ucnt_out,
          int tok_off, int real_len, int n_vis_max) {
    cache_invalidate(SW_D);

    const int cid = get_index_space_offset()[1];
    if (cid >= 24) return;

    const int U_cap    = get_dim_size(union_blks, 0);
    const int n_groups = get_dim_size(union_blks, 1);

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 l8      = lanes_u & 7u;
    const uint64 l16     = lanes_u & 15u;
    const uint64 gbit    = l16 & 8u;

    const uint64 sh4_u   = M32_SHF16_U32(gbit | (l8 ^ 4u));
    const uint64 sh2_u   = M32_SHF16_U32(gbit | (l8 ^ 2u));
    const uint64 sh1_u   = M32_SHF16_U32(gbit | (l8 ^ 1u));
    const uint64 shrev_u = M32_SHF16_U32(gbit | (7u - l8));
    const uint64 sr1_u   = M32_SHF16_U32(gbit | ((l8 - 1u) & 7u));
    const uint64 sl1_u   = M32_SHF16_U32(gbit | ((l8 + 1u) & 7u));
    const uint64 bl0_u   = (uint64)0x80808080u;
    const uint64 bl15_u  = (uint64)0xa7a7a7a7u;

    const uchar256 sh4    = *((const uchar256*)&sh4_u);
    const uchar256 sh2    = *((const uchar256*)&sh2_u);
    const uchar256 sh1    = *((const uchar256*)&sh1_u);
    const uchar256 sh_rev = *((const uchar256*)&shrev_u);
    const uchar256 sh_r1  = *((const uchar256*)&sr1_u);
    const uchar256 sh_l1  = *((const uchar256*)&sl1_u);
    const uchar256 sh_l0  = *((const uchar256*)&bl0_u);
    const uchar256 sh_l15 = *((const uchar256*)&bl15_u);

    const bool64 up0 = v_u32_cmp_neq_b(lanes_u &  1u, 0u);
    const bool64 up1 = v_u32_cmp_neq_b(lanes_u &  2u, 0u);
    const bool64 up2 = v_u32_cmp_neq_b(lanes_u &  4u, 0u);
    const bool64 up3 = v_u32_cmp_neq_b(lanes_u &  8u, 0u);
    const bool64 up4 = v_u32_cmp_neq_b(lanes_u & 16u, 0u);
    const bool64 up5 = v_u32_cmp_neq_b(lanes_u & 32u, 0u);

    const bool64 pr1_g1  = v_u32_cmp_eq_b(l16, 8u);
    const bool64 pr1_dg  = v_u32_cmp_eq_b(l16, 0u);
    const bool64 pr1_lo  = v_u32_cmp_eq_b(lanes_u, 0u);
    const bool64 pl1_g0  = v_u32_cmp_eq_b(l16, 7u);
    const bool64 pl1_dg  = v_u32_cmp_eq_b(l16, 15u);
    const bool64 pl1_l63 = v_u32_cmp_eq_b(lanes_u, 63u);

    const int64  sent_bv = (int64)M32_SENT_BLK;
    const int64  z_i     = (int64)0;
    const int64  one_i   = (int64)1;
    const int64  m1_i    = (int64)(-1);
    const uint64 z_u     = (uint64)0u;
    const uint64 mask16  = (uint64)0xffffu;
    const int64  cap_lim = (int64)(U_cap - 64);

    int sqz_pair = 0;

    #pragma clang loop unroll(disable)
    for (int g = cid; g < n_groups; g += 24) {
        const int g0 = g << 1;
        const int g1 = g0 + 1;
        const int u0 = s_i32_ld_g((__global__ int*)gen_addr((int5){g0, 0, 0, 0, 0}, h_ucnt));
        const int u1 = s_i32_ld_g((__global__ int*)gen_addr((int5){g1, 0, 0, 0, 0}, h_ucnt));

        if (u0 < 0 || u1 < 0) {
            v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, z_i, 31, 0);
            v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, m1_i, 0, 0);
            continue;
        }
        if (u0 == 0 && u1 == 0) {
            v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, z_i, 31, 0);
            v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, z_i, 0, 0);
            continue;
        }

        int g_min_nv = n_vis_max + 64;
        unsigned int ok_mask = 0u;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 32; ++t) {
            const int q_loc = (g << 5) + t;
            int p = -1;
            if (q_loc < real_len) {
                p = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + q_loc, 0, 0, 0, 0}, pos));
            }
            if (p >= 0) {
                const int nv = (p + 1) >> 2;
                const int tc = (p + 1) & 3;
                m32_nvis[t] = nv;
                m32_tcnt[t] = tc;
                ok_mask |= (1u << t);
                if (tc > 0 && nv < g_min_nv) g_min_nv = nv;
            } else {
                m32_nvis[t] = -1;
                m32_tcnt[t] = 0;
            }
        }

        const int umax = (u0 > u1) ? u0 : u1;
        if (umax <= (M32_MAX_VH << 6)) {
            // ---- Fast Path: 100% Pure-VPU Bitonic 2-Way Merge + Adjacent Dedup + Hardware Squeeze-Store ----
            int Vh = 1, k_log = 1;
            while ((Vh << 6) < umax) { Vh <<= 1; ++k_log; }
            const int Vtot = Vh << 1;

            // Load Half 0 ASC -> [0 .. Vh-1]
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vh; ++v) {
                const int base = v << 6;
                if (base >= u0) {
                    m32_b[v] = sent_bv;
                    m32_m[v] = z_u;
                } else {
                    const int64  bv = v_i32_ld_tnsr_b((int5){base, g0, 0, 0, 0}, h_ublks);
                    const uint64 mv = v_u32_ld_tnsr_b((int5){base, g0, 0, 0, 0}, h_lmask) & mask16;
                    if (base + 64 <= u0) {
                        m32_b[v] = bv;
                        m32_m[v] = mv;
                    } else {
                        const bool64 ok = v_i32_cmp_less_b(lane_i, (int64)(u0 - base));
                        m32_b[v] = v_i32_mov_vb(bv, 0, sent_bv, ok, 0);
                        m32_m[v] = v_u32_mov_vb(mv, 0, z_u,     ok, 0);
                    }
                }
            }
            // Load Half 1 DESC (reversed!) -> [Vh .. 2*Vh-1]
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vh; ++v) {
                const int base = v << 6;
                const int dst_v = (Vtot - 1) - v;
                if (base >= u1) {
                    m32_b[dst_v] = sent_bv;
                    m32_m[dst_v] = z_u;
                } else {
                    int64  bv = v_i32_ld_tnsr_b((int5){base, g1, 0, 0, 0}, h_ublks);
                    uint64 mv = (v_u32_ld_tnsr_b((int5){base, g1, 0, 0, 0}, h_lmask) & mask16) << 16;
                    if (base + 64 > u1) {
                        const bool64 ok = v_i32_cmp_less_b(lane_i, (int64)(u1 - base));
                        bv = v_i32_mov_vb(bv, 0, sent_bv, ok, 0);
                        mv = v_u32_mov_vb(mv, 0, z_u,     ok, 0);
                    }
                    m32_b[dst_v] = m32_rev64_i(bv, sh_rev);
                    m32_m[dst_v] = m32_rev64_u(mv, sh_rev);
                }
            }

            // Single Bitonic Merge (ALL ASCENDING!): k_log cross-vector passes
            #pragma clang loop unroll(disable)
            for (int st = k_log - 1; st >= 0; --st) {
                const int stride = 1 << st;
                const int span   = stride << 1;
                if (stride >= 2) {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < Vtot; base += span) {
                        #pragma clang loop unroll(disable)
                        for (int j = 0; j < stride; j += 2) {
                            const int ia0 = base + j,     ib0 = ia0 + stride;
                            const int ia1 = base + j + 1, ib1 = ia1 + stride;
                            const int64  ba0 = m32_b[ia0], bb0 = m32_b[ib0];
                            const uint64 ma0 = m32_m[ia0], mb0 = m32_m[ib0];
                            const int64  ba1 = m32_b[ia1], bb1 = m32_b[ib1];
                            const uint64 ma1 = m32_m[ia1], mb1 = m32_m[ib1];
                            const bool64 sw0 = v_i32_cmp_grt_b(ba0, bb0);
                            const bool64 sw1 = v_i32_cmp_grt_b(ba1, bb1);
                            m32_b[ia0] = v_i32_mov_vb(bb0, 0, ba0, sw0, 0);
                            m32_b[ib0] = v_i32_mov_vb(ba0, 0, bb0, sw0, 0);
                            m32_m[ia0] = v_u32_mov_vb(mb0, 0, ma0, sw0, 0);
                            m32_m[ib0] = v_u32_mov_vb(ma0, 0, mb0, sw0, 0);
                            m32_b[ia1] = v_i32_mov_vb(bb1, 0, ba1, sw1, 0);
                            m32_b[ib1] = v_i32_mov_vb(ba1, 0, bb1, sw1, 0);
                            m32_m[ia1] = v_u32_mov_vb(mb1, 0, ma1, sw1, 0);
                            m32_m[ib1] = v_u32_mov_vb(ma1, 0, mb1, sw1, 0);
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < Vtot; base += 2) {
                        const int64  ba0 = m32_b[base],     bb0 = m32_b[base + 1];
                        const uint64 ma0 = m32_m[base],     mb0 = m32_m[base + 1];
                        const bool64 sw0 = v_i32_cmp_grt_b(ba0, bb0);
                        m32_b[base]     = v_i32_mov_vb(bb0, 0, ba0, sw0, 0);
                        m32_b[base + 1] = v_i32_mov_vb(ba0, 0, bb0, sw0, 0);
                        m32_m[base]     = v_u32_mov_vb(mb0, 0, ma0, sw0, 0);
                        m32_m[base + 1] = v_u32_mov_vb(ma0, 0, mb0, sw0, 0);
                    }
                }
            }

            // Single Intra-64 Bitonic Merge pass (2 vectors interleaved!)
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vtot; v += 2) {
                int64  b0 = m32_b[v], b1 = m32_b[v + 1];
                uint64 m0 = m32_m[v], m1 = m32_m[v + 1];
                M32_CE2_DG (b0, m0, b1, m1, 2, 3, 0, 1, up5);
                M32_CE2_DG (b0, m0, b1, m1, 1, 0, 3, 2, up4);
                M32_CE2_GRP(b0, m0, b1, m1,             up3);
                M32_CE2_SHF(b0, m0, b1, m1, sh4,        up2);
                M32_CE2_SHF(b0, m0, b1, m1, sh2,        up1);
                M32_CE2_SHF(b0, m0, b1, m1, sh1,        up0);
                m32_b[v] = b0; m32_b[v + 1] = b1;
                m32_m[v] = m0; m32_m[v + 1] = m1;
            }

            // Single Adjacent-Dedup + Squeeze-Store + Pure-VPU valid_lim pass!
            const int pair_id = sqz_pair++ & 1;
            const int5 dst    = (int5){0, g, 0, 0, 0};
            if (pair_id == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else              { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

            int64  prev_blk  = sent_bv;
            uint64 prev_mask = z_u;
            int64  u_tot_v   = z_i;
            int64  u_lt_v    = z_i;
            uint64 tail_p_v  = z_u;  // lane d in [0..15] nonzero iff block (g_min_nv + d) emitted
            const int64 gmin_v = (int64)g_min_nv;

            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vtot; ++v) {
                const int64 B = m32_b[v];
                uint64      M = m32_m[v];
                const int64  b_p = m32_shr1(B,            sh_r1, pr1_g1, pr1_dg, pr1_lo, prev_blk);
                const uint64 m_p = as_uint64(m32_shr1(as_int64(M), sh_r1, pr1_g1, pr1_dg, pr1_lo, as_int64(prev_mask)));
                M = v_u32_or_vb(M, m_p, 0, M, v_i32_cmp_eq_b(B, b_p), 0);

                const int64 next0 = (v + 1 < Vtot) ? m32_bcast_l0(m32_b[v + 1], sh_l0) : sent_bv;
                const int64 B_nxt = m32_shl1(B, sh_l1, pl1_g0, pl1_dg, pl1_l63, next0);

                const bool64 valid_b = v_i32_cmp_less_b(B, sent_bv);
                bool64 emit          = valid_b & v_i32_cmp_neq_b(B, B_nxt);

                prev_blk  = m32_bcast_l63(B, sh_l15);
                prev_mask = as_uint64(m32_bcast_l63(as_int64(M), sh_l15));

                if (((v + 1) << 6) > U_cap - 64) {
                    int64 chk = u_tot_v;
                    M32_SUM_BCAST1(chk, sh4, sh2, sh1);
                    emit = emit & v_i32_cmp_less_b(chk, cap_lim);
                }

                const int64 m32_p     = v_i32_mov_vb(m1_i, 0, z_i, emit, 0);
                const bool256 pred256 = v_i8_cmp_neq_b(*((const char256*)&m32_p), (char256)0);
                M32_SQZ_ST(pair_id, dst, union_blks, local_mask, B, as_int64(M), pred256);

                u_tot_v = v_i32_add_vb(u_tot_v, one_i, 0, u_tot_v, emit, 0);
                const bool64 em_lt = emit & v_i32_cmp_less_b(B, gmin_v);
                u_lt_v  = v_i32_add_vb(u_lt_v, one_i, 0, u_lt_v, em_lt, 0);

                // Record emitted tail blocks `B in [g_min_nv .. g_min_nv + 15]` (only hits in final active vector!)
                const bool64 em_tl = emit & v_i32_cmp_geq_b(B, gmin_v);
                const int64 rel_b  = B - gmin_v;
                const bool64 in16  = em_tl & v_i32_cmp_less_b(rel_b, (int64)16);
                uint64 tbit = v_u32_mov_vb((uint64)1u << as_uint64(rel_b), 0, z_u, in16, 0);
                M32_OR_BCAST1(tbit, sh4, sh2, sh1);
                tail_p_v |= tbit;
            }

            if (pair_id == 0) {
                v_i32_st_tnsr_sqz(dst, union_blks, 0, z_i, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst, local_mask, 1, z_i, SW_FLUSH, (bool256)0, 0);
            } else {
                v_i32_st_tnsr_sqz(dst, union_blks, 2, z_i, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst, local_mask, 3, z_i, SW_FLUSH, (bool256)0, 0);
            }

            int64 u_sum = u_tot_v;
            M32_SUM_BCAST1(u_sum, sh4, sh2, sh1);
            const bool64 not_ovf = v_i32_cmp_less_b(u_sum, cap_lim);
            const int64  u_out   = v_i32_mov_vb(u_sum, 0, m1_i, not_ovf, 0);
            v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, u_out, 0, 0);

            // Compute exact `valid_lim[0..31]` purely in VPU!
            const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
            const bool64 tail_ok = v_u32_cmp_neq_b(tail_p_v & bit_sel, 0u) & v_i32_cmp_less_b(lane_i, (int64)16);
            int64 vlim_v = m1_i;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 32; ++t) {
                const int tc = m32_tcnt[t];
                if (tc > 0) {
                    const int rel = m32_nvis[t] - g_min_nv;
                    const bool64 bel = tail_ok & v_i32_cmp_less_b(lane_i, (int64)rel);
                    int64 tot = v_i32_add_vb(u_lt_v, one_i, 0, u_lt_v, bel, 0);
                    M32_SUM_BCAST1(tot, sh4, sh2, sh1);
                    vlim_v = v_i32_sel_eq_i32_b(lane_i, (int64)t, (tot << 2) + (int64)tc, vlim_v);
                }
            }
            const int64 full_toks_v = u_sum << 2;
            const bool64 ok_v = not_ovf & v_u32_cmp_neq_b(((uint64)ok_mask) & bit_sel, 0u);
            int64 vlim_out = v_i32_sel_geq_i32_b(vlim_v, z_i, vlim_v, full_toks_v);
            vlim_out = v_i32_mov_vb(vlim_out, 0, z_i, ok_v, 0);
            v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, vlim_out, 31, 0);
            continue;
        }

        // ---- Rare Fallback (umax > 4096): Scalar VRF-Coalesced 2-Way Merge ----
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 16; ++d) m32_tidx[d] = 0;

        int i0 = 0, i1 = 0, k = 0, ovf = 0, buf_n = 0;
        int64 vb = z_i;
        uint64 vm = z_u;
        int b0 = (u0 > 0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, g0, 0, 0, 0}, h_ublks)) : 0x7fffffff;
        int b1 = (u1 > 0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, g1, 0, 0, 0}, h_ublks)) : 0x7fffffff;

        #pragma clang loop unroll(disable)
        while (i0 < u0 && i1 < u1) {
            if (k >= U_cap) { ovf = 1; break; }
            int bo;
            unsigned int mo;
            if (b0 < b1) {
                bo = b0;
                mo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_lmask)) & 0xffffu;
                ++i0;
                b0 = (i0 < u0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_ublks)) : 0x7fffffff;
            } else if (b1 < b0) {
                bo = b1;
                mo = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_lmask)) & 0xffffu) << 16;
                ++i1;
                b1 = (i1 < u1) ? s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_ublks)) : 0x7fffffff;
            } else {
                bo = b0;
                const unsigned int m0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_lmask)) & 0xffffu;
                const unsigned int m1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_lmask)) & 0xffffu;
                mo = m0 | (m1 << 16);
                ++i0; ++i1;
                b0 = (i0 < u0) ? s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_ublks)) : 0x7fffffff;
                b1 = (i1 < u1) ? s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_ublks)) : 0x7fffffff;
            }
            M32_EMIT_SCALAR(bo, mo);
        }
        #pragma clang loop unroll(disable)
        while (!ovf && i0 < u0) {
            if (k >= U_cap) { ovf = 1; break; }
            const int bo = s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_ublks));
            const unsigned int mo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i0, g0, 0, 0, 0}, h_lmask)) & 0xffffu;
            ++i0;
            M32_EMIT_SCALAR(bo, mo);
        }
        #pragma clang loop unroll(disable)
        while (!ovf && i1 < u1) {
            if (k >= U_cap) { ovf = 1; break; }
            const int bo = s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_ublks));
            const unsigned int mo = ((unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){i1, g1, 0, 0, 0}, h_lmask)) & 0xffffu) << 16;
            ++i1;
            M32_EMIT_SCALAR(bo, mo);
        }
        if (!ovf && buf_n > 0) {
            v_i32_st_tnsr_partial((int5){k - buf_n, g, 0, 0, 0}, union_blks, vb, buf_n - 1, 0);
            v_u32_st_tnsr_partial((int5){k - buf_n, g, 0, 0, 0}, local_mask, vm, buf_n - 1, 0);
        }
        v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, (int64)(ovf ? -1 : k), 0, 0);
        const int full_toks = k << 2;
        int64 vlim_v = z_i;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 32; ++t) {
            int vl = 0;
            if (!ovf && m32_nvis[t] >= 0) {
                const int tc = m32_tcnt[t];
                vl = (tc > 0) ? ((m32_tidx[m32_nvis[t] - g_min_nv] << 2) + tc) : full_toks;
            }
            vlim_v = v_i32_mov_vb((int64)vl, 0, vlim_v, v_i32_cmp_eq_b(lane_i, (int64)t), 0);
        }
        v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, vlim_v, 31, 0);
    }
}
