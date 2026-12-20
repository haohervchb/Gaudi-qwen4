// SPDX-License-Identifier: Apache-2.0
// Prefill v5.8 Direct-SCAL Gaudi2 TPC-C Kernel:
//   <= 32 KiB L1I-Resident! V1 Fast Gather + 4-Row Zero-NOP Softmax + 4-Head Vectorized PV-Fin + Balanced 20h/20-4/21-3
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 g1m_s[64];

#define G1M_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                             \
    float64 _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    float64 _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    float64 _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                 \
    float64 _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                 \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    _t2 = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    _t3 = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C4), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C4), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C2), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C2), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C1), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C1), 0, (V3));                   \
    (V0) = v_f32_max_b((V0), _t0); (V1) = v_f32_max_b((V1), _t1);                                             \
    (V2) = v_f32_max_b((V2), _t2); (V3) = v_f32_max_b((V3), _t3);                                             \
} while (0)

#define G1M_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                             \
    float64 _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                 \
    float64 _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                 \
    float64 _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                 \
    float64 _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                 \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    _t1 = v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    _t2 = v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    _t3 = v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    _t1 = v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    _t2 = v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    _t3 = v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C4), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C4), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C4), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C4), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C2), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C2), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C2), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C2), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
    _t0 = v_f32_shuffle_b((V0), (C1), 0, (V0)); _t1 = v_f32_shuffle_b((V1), (C1), 0, (V1));                   \
    _t2 = v_f32_shuffle_b((V2), (C1), 0, (V2)); _t3 = v_f32_shuffle_b((V3), (C1), 0, (V3));                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                                       \
} while (0)

#define G1M_MAX1(V0, C4, C2, C1) do {                                                                         \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0)));     \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0)));     \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0)));                        \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C4), 0, (V0)));                                           \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C2), 0, (V0)));                                           \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C1), 0, (V0)));                                           \
} while (0)

#define G1M_SUM1(V0, C4, C2, C1) do {                                                                         \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                       \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                       \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                          \
    (V0) += v_f32_shuffle_b((V0), (C4), 0, (V0));                                                             \
    (V0) += v_f32_shuffle_b((V0), (C2), 0, (V0));                                                             \
    (V0) += v_f32_shuffle_b((V0), (C1), 0, (V0));                                                             \
} while (0)

#define G1M_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                       \
    const float64 _t0 = v_f32_max_b((X0) + (float64)126.942695f, 0.0f) * (float64)8388608.0f;                 \
    const float64 _t1 = v_f32_max_b((X1) + (float64)126.942695f, 0.0f) * (float64)8388608.0f;                 \
    const float64 _t2 = v_f32_max_b((X2) + (float64)126.942695f, 0.0f) * (float64)8388608.0f;                 \
    const float64 _t3 = v_f32_max_b((X3) + (float64)126.942695f, 0.0f) * (float64)8388608.0f;                 \
    (O0) = as_float64(v_convert_f32_to_i32_b(_t0, SW_RHNE));                                                  \
    (O1) = as_float64(v_convert_f32_to_i32_b(_t1, SW_RHNE));                                                  \
    (O2) = as_float64(v_convert_f32_to_i32_b(_t2, SW_RHNE));                                                  \
    (O3) = as_float64(v_convert_f32_to_i32_b(_t3, SW_RHNE));                                                  \
} while (0)

#define G1M_RCP4_2NR(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                     \
    const float64 _d0 = v_f32_max_b((V0), 1.0e-30f), _d1 = v_f32_max_b((V1), 1.0e-30f);                       \
    const float64 _d2 = v_f32_max_b((V2), 1.0e-30f), _d3 = v_f32_max_b((V3), 1.0e-30f);                       \
    const float64 _n0 = -_d0, _n1 = -_d1, _n2 = -_d2, _n3 = -_d3;                                             \
    float64 _r0 = as_float64((int64)0x7ef311c3 - as_int64(_d0));                                              \
    float64 _r1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                                              \
    float64 _r2 = as_float64((int64)0x7ef311c3 - as_int64(_d2));                                              \
    float64 _r3 = as_float64((int64)0x7ef311c3 - as_int64(_d3));                                              \
    _r0 = _r0 * v_f32_mac_b(_n0, _r0, (float64)2.0f);                                                         \
    _r1 = _r1 * v_f32_mac_b(_n1, _r1, (float64)2.0f);                                                         \
    _r2 = _r2 * v_f32_mac_b(_n2, _r2, (float64)2.0f);                                                         \
    _r3 = _r3 * v_f32_mac_b(_n3, _r3, (float64)2.0f);                                                         \
    (O0) = _r0 * v_f32_mac_b(_n0, _r0, (float64)2.0f);                                                        \
    (O1) = _r1 * v_f32_mac_b(_n1, _r1, (float64)2.0f);                                                        \
    (O2) = _r2 * v_f32_mac_b(_n2, _r2, (float64)2.0f);                                                        \
    (O3) = _r3 * v_f32_mac_b(_n3, _r3, (float64)2.0f);                                                        \
} while (0)

#define G1M_SIGMOID4_BF16(x0, x1, x2, x3, o0, o1, o2, o3) do {                                                \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                                    \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                                       \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                           \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                                       \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                                           \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                                           \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                                           \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                                           \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;                      \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;                      \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;                      \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;                      \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                             \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                             \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                             \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                             \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                                         \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                                         \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                                         \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                                         \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                             \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                             \
    (o0) = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                            \
    (o1) = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                            \
    (o2) = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                            \
    (o3) = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                            \
} while (0)

static inline int g1m_blk_fast(tensor blk_ids, int j, int tok) {
    return s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, blk_ids)) << 2;
}

static inline bfloat128 g1m_f32_to_bf16_bcast(float64 v) {
    return convert_float128_to_bfloat128((float128){v, v}, SW_RHNE);
}

void main(tensor blk_ids, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor pos, tensor qkvg, tensor out_bf16,
          tensor s_Q_w, tensor s_K_b, tensor s_V_b,
          tensor s_sc_b, tensor s_P_b, tensor s_ml_sm,
          tensor s_pv_b, tensor s_ml_pv, tensor s_Q_pv,
          float scale, int tok_k, int tok_v, int tok_pv, int gath_pack, int flags) {
    if (flags & 2) cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int cid     = start[1];
    const int n_gath  = gath_pack & 0xff;
    const int gath_q  = (gath_pack >> 8) & 0xfff;
    const int gath_r  = (gath_pack >> 20) & 0xfff;
    const int is_hyb  = (flags >> 2) & 1;
    const int B_ug    = get_dim_size(s_K_b, 2);
    const int B_tok   = B_ug >> 1;
    const int T_chunk = get_dim_size(out_bf16, 1);

    if ((cid < n_gath) || (is_hyb && (cid == n_gath))) {
        const int kv_cap  = get_dim_size(k_cache, 1);
        const int blk_cap = kv_cap >> 2;
        const minifloat256 zf8 = (minifloat256)0;

        if (tok_k >= 0 && cid < n_gath) {
            #pragma clang loop unroll(disable)
            for (int bi = cid; bi < B_ug; bi += n_gath) {
                const int tok = tok_k + (bi >> 1);
                if (tok < T_chunk) {
                    const int kh = bi & 1, q_row = tok << 3;
                    #pragma clang loop unroll(disable)
                    for (int qh = 0; qh < 8; ++qh) {
                        v_f8_st_tnsr((int5){0, qh, bi, 0, 0}, s_Q_w, v_f8_ld_tnsr_b((int5){0, q_row + qh, kh, 0, 0}, q_grp));
                    }
                }
            }
        }
        if (tok_k >= 0 || tok_v >= 0) {
            int fast_both = 0;
            if (tok_k >= 0 && tok_v >= 0 && (tok_k + B_tok) <= T_chunk && (tok_v + B_tok) <= T_chunk) {
                const int pk  = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_k, 0, 0, 0, 0}, pos));
                const int pk1 = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_k + B_tok - 1, 0, 0, 0, 0}, pos));
                const int pv  = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_v, 0, 0, 0, 0}, pos));
                const int pv1 = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_v + B_tok - 1, 0, 0, 0, 0}, pos));
                fast_both = (pk >= 2047) & (pk1 >= 2047) & (pv >= 2047) & (pv1 >= 2047);
            }

            int cur, idx_hi;
            if (is_hyb) {
                if (cid < n_gath) { cur = cid * gath_q; idx_hi = cur + gath_q; }
                else              { cur = n_gath * gath_q; idx_hi = B_tok << 9; }
            } else {
                cur = (cid < gath_r) ? (cid * (gath_q + 1)) : (gath_r * (gath_q + 1) + (cid - gath_r) * gath_q);
                idx_hi = cur + ((cid < gath_r) ? (gath_q + 1) : gath_q);
            }

            #pragma clang loop unroll(disable)
            while (cur < idx_hi) {
                const int t_in    = cur >> 9;
                const int j_lo    = cur & 511;
                const int rem_tok = 512 - j_lo;
                const int rem_tot = idx_hi - cur;
                const int take    = (rem_tot < rem_tok) ? rem_tot : rem_tok;
                const int j_hi    = j_lo + take;
                const int bi0     = t_in << 1;
                const int bi1     = bi0 | 1;
                cur += take;

                if (fast_both) {
                    const int tk = tok_k + t_in;
                    const int tv = tok_v + t_in;
                    #pragma clang loop unroll(disable)
                    for (int jp = j_lo; jp < j_hi; jp += 16) {
                        prefetch((__global__ void*)gen_addr((int5){jp, tk, 0, 0, 0}, blk_ids));
                        prefetch((__global__ void*)gen_addr((int5){jp, tv, 0, 0, 0}, blk_ids));
                    }

                    int sk_cur = g1m_blk_fast(blk_ids, j_lo, tk);
                    int sv_cur = g1m_blk_fast(blk_ids, j_lo, tv);
                    int sk_nxt = (take >= 2) ? g1m_blk_fast(blk_ids, j_lo + 1, tk) : sk_cur;
                    int sv_nxt = (take >= 2) ? g1m_blk_fast(blk_ids, j_lo + 1, tv) : sv_cur;

                    minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, sk_cur + 0, 0, 0, 0}, k_cache, SW_L0CS);
                    minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, sk_cur + 1, 0, 0, 0}, k_cache, SW_L0CS);
                    minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, sk_cur + 2, 0, 0, 0}, k_cache, SW_L0CS);
                    minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, sk_cur + 3, 0, 0, 0}, k_cache, SW_L0CS);
                    minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, sv_cur + 0, 0, 0, 0}, v_cache, SW_L0CS);
                    minifloat256 v1 = v_f8_ld_tnsr_b((int5){0, sv_cur + 1, 0, 0, 0}, v_cache, SW_L0CS);
                    minifloat256 v2 = v_f8_ld_tnsr_b((int5){0, sv_cur + 2, 0, 0, 0}, v_cache, SW_L0CS);
                    minifloat256 v3 = v_f8_ld_tnsr_b((int5){0, sv_cur + 3, 0, 0, 0}, v_cache, SW_L0CS);

                    const int j_pipe = j_hi - 1;
                    #pragma clang loop unroll(disable)
                    for (int j = j_lo; j < j_pipe; ++j) {
                        const int dj = j << 2;
                        const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0, sk_cur + 0, 1, 0, 0}, k_cache, SW_L0CS);
                        const minifloat256 b1 = v_f8_ld_tnsr_b((int5){0, sk_cur + 1, 1, 0, 0}, k_cache, SW_L0CS);
                        const minifloat256 b2 = v_f8_ld_tnsr_b((int5){0, sk_cur + 2, 1, 0, 0}, k_cache, SW_L0CS);
                        const minifloat256 b3 = v_f8_ld_tnsr_b((int5){0, sk_cur + 3, 1, 0, 0}, k_cache, SW_L0CS);
                        const minifloat256 w0 = v_f8_ld_tnsr_b((int5){0, sv_cur + 0, 1, 0, 0}, v_cache, SW_L0CS);
                        const minifloat256 w1 = v_f8_ld_tnsr_b((int5){0, sv_cur + 1, 1, 0, 0}, v_cache, SW_L0CS);
                        const minifloat256 w2 = v_f8_ld_tnsr_b((int5){0, sv_cur + 2, 1, 0, 0}, v_cache, SW_L0CS);
                        const minifloat256 w3 = v_f8_ld_tnsr_b((int5){0, sv_cur + 3, 1, 0, 0}, v_cache, SW_L0CS);

                        const int j2    = ((j + 2) < j_hi) ? (j + 2) : j_pipe;
                        const int sk_n2 = g1m_blk_fast(blk_ids, j2, tk);
                        const int sv_n2 = g1m_blk_fast(blk_ids, j2, tv);

                        v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_K_b, a0);
                        v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_K_b, a1);
                        v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_K_b, a2);
                        v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_K_b, a3);
                        v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_V_b, v0);
                        v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_V_b, v1);
                        v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_V_b, v2);
                        v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_V_b, v3);

                        a0 = v_f8_ld_tnsr_b((int5){0, sk_nxt + 0, 0, 0, 0}, k_cache, SW_L0CS);
                        a1 = v_f8_ld_tnsr_b((int5){0, sk_nxt + 1, 0, 0, 0}, k_cache, SW_L0CS);
                        a2 = v_f8_ld_tnsr_b((int5){0, sk_nxt + 2, 0, 0, 0}, k_cache, SW_L0CS);
                        a3 = v_f8_ld_tnsr_b((int5){0, sk_nxt + 3, 0, 0, 0}, k_cache, SW_L0CS);
                        v0 = v_f8_ld_tnsr_b((int5){0, sv_nxt + 0, 0, 0, 0}, v_cache, SW_L0CS);
                        v1 = v_f8_ld_tnsr_b((int5){0, sv_nxt + 1, 0, 0, 0}, v_cache, SW_L0CS);
                        v2 = v_f8_ld_tnsr_b((int5){0, sv_nxt + 2, 0, 0, 0}, v_cache, SW_L0CS);
                        v3 = v_f8_ld_tnsr_b((int5){0, sv_nxt + 3, 0, 0, 0}, v_cache, SW_L0CS);

                        v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_K_b, b0);
                        v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_K_b, b1);
                        v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_K_b, b2);
                        v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_K_b, b3);
                        v_f8_st_tnsr((int5){0, dj + 0, bi1, 0, 0}, s_V_b, w0);
                        v_f8_st_tnsr((int5){0, dj + 1, bi1, 0, 0}, s_V_b, w1);
                        v_f8_st_tnsr((int5){0, dj + 2, bi1, 0, 0}, s_V_b, w2);
                        v_f8_st_tnsr((int5){0, dj + 3, bi1, 0, 0}, s_V_b, w3);

                        sk_cur = sk_nxt; sv_cur = sv_nxt;
                        sk_nxt = sk_n2;  sv_nxt = sv_n2;
                    }
                    const int dj = j_pipe << 2;
                    v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_K_b, a0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_K_b, a1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_K_b, a2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_K_b, a3);
                    v_f8_st_tnsr((int5){0, dj + 0, bi0, 0, 0}, s_V_b, v0);
                    v_f8_st_tnsr((int5){0, dj + 1, bi0, 0, 0}, s_V_b, v1);
                    v_f8_st_tnsr((int5){0, dj + 2, bi0, 0, 0}, s_V_b, v2);
                    v_f8_st_tnsr((int5){0, dj + 3, bi0, 0, 0}, s_V_b, v3);
                    #pragma clang loop unroll(disable)
                    for (int q = 0; q < 4; ++q) {
                        v_f8_st_tnsr((int5){0, dj + q, bi1, 0, 0}, s_K_b, v_f8_ld_tnsr_b((int5){0, sk_cur + q, 1, 0, 0}, k_cache));
                        v_f8_st_tnsr((int5){0, dj + q, bi1, 0, 0}, s_V_b, v_f8_ld_tnsr_b((int5){0, sv_cur + q, 1, 0, 0}, v_cache));
                    }
                } else {
                    const int tk = (tok_k >= 0) ? (tok_k + t_in) : -1;
                    const int tv = (tok_v >= 0) ? (tok_v + t_in) : -1;
                    const int tk_ok = ((unsigned int)tk < (unsigned int)T_chunk) &&
                        (s_i32_ld_g((__global__ int*)gen_addr((int5){tk, 0, 0, 0, 0}, pos)) >= 0);
                    const int tv_ok = ((unsigned int)tv < (unsigned int)T_chunk) &&
                        (s_i32_ld_g((__global__ int*)gen_addr((int5){tv, 0, 0, 0, 0}, pos)) >= 0);
                    if (!tk_ok && !tv_ok) continue;
                    #pragma clang loop unroll(disable)
                    for (int j = j_lo; j < j_hi; ++j) {
                        const int dj = j << 2;
                        const int bk = tk_ok ? s_i32_ld_g((__global__ int*)gen_addr((int5){j, tk, 0, 0, 0}, blk_ids)) : -1;
                        const int bv = tv_ok ? s_i32_ld_g((__global__ int*)gen_addr((int5){j, tv, 0, 0, 0}, blk_ids)) : -1;
                        const int okk = ((unsigned int)bk < (unsigned int)blk_cap);
                        const int okv = ((unsigned int)bv < (unsigned int)blk_cap);
                        const int sk = okk ? (bk << 2) : 0;
                        const int sv = okv ? (bv << 2) : 0;
                        #pragma clang loop unroll(disable)
                        for (int kh = 0; kh < 2; ++kh) {
                            const int bi = bi0 | kh;
                            #pragma clang loop unroll(disable)
                            for (int q = 0; q < 4; ++q) {
                                if (tk_ok) v_f8_st_tnsr((int5){0, dj + q, bi, 0, 0}, s_K_b, okk ? v_f8_ld_tnsr_b((int5){0, sk + q, kh, 0, 0}, k_cache) : zf8);
                                if (tv_ok) v_f8_st_tnsr((int5){0, dj + q, bi, 0, 0}, s_V_b, okv ? v_f8_ld_tnsr_b((int5){0, sv + q, kh, 0, 0}, v_cache) : zf8);
                            }
                        }
                    }
                }
            }
        }
        if (cid < n_gath) return;
    }

    // =========================================================================
    // ROLE 2: 4-Row Zero-NOP Softmax + 4-Head Vectorized Tail-Dot/RCP PV-Finalize
    // =========================================================================
    const int n_pairs = B_ug << 2;
    int sm_start, sm_end, sm_step;
    int pv_start, pv_end, pv_step, perm4;
    if (is_hyb) {
        const int hyb_sm0 = (flags >> 8) & 0xff;
        const int hyb_pv0 = (flags >> 16) & 0xff;
        if (cid == n_gath) {
            sm_start = hyb_sm0; sm_end = n_pairs; sm_step = 1;
            pv_start = hyb_pv0; pv_end = B_ug;    pv_step = 1; perm4 = 0;
        } else {
            const int n_fc = 23 - n_gath;
            const int fc   = cid - (n_gath + 1);
            if (n_fc == 3) {
                const int q_pv = hyb_pv0 / 3;
                const int r_pv = hyb_pv0 - q_pv * 3;
                const int off  = (fc < r_pv) ? (fc * (q_pv + 1)) : (r_pv * (q_pv + 1) + (fc - r_pv) * q_pv);
                pv_start = off;
                pv_end   = off + ((fc < r_pv) ? (q_pv + 1) : q_pv);
                pv_step  = 1;
                perm4    = 0;
                // Balance SM against +1 PV on cores fc < r_pv (all even SM -> 0 odd fallback!)
                const int sm_b = ((hyb_sm0 + (r_pv << 2)) / 3) & ~1;
                const int s0   = sm_b - ((r_pv > 0) ? 4 : 0);
                const int s1   = sm_b - ((r_pv > 1) ? 4 : 0);
                if (fc == 0)      { sm_start = 0;       sm_end = s0;       }
                else if (fc == 1) { sm_start = s0;      sm_end = s0 + s1;  }
                else              { sm_start = s0 + s1; sm_end = hyb_sm0;  }
                sm_step = 1;
            } else {
                sm_start = fc;              sm_end = hyb_sm0; sm_step = n_fc;
                pv_start = n_fc - 1 - fc;   pv_end = hyb_pv0; pv_step = n_fc;
                perm4    = (n_fc == 4) && ((hyb_pv0 & 3) == 0);
            }
        }
    } else {
        const int n_comp = 24 - n_gath;
        const int cc     = cid - n_gath;
        if (n_comp == 4 && B_ug == 22) {
            if (cc == 0)      { sm_start =  0; sm_end = 26; sm_step = 1; pv_start =  0; pv_end =  5; pv_step = 1; }
            else if (cc == 1) { sm_start = 26; sm_end = 52; sm_step = 1; pv_start =  5; pv_end = 10; pv_step = 1; }
            else if (cc == 2) { sm_start = 52; sm_end = 70; sm_step = 1; pv_start = 10; pv_end = 16; pv_step = 1; }
            else              { sm_start = 70; sm_end = 88; sm_step = 1; pv_start = 16; pv_end = 22; pv_step = 1; }
            perm4 = 0;
        } else if (n_comp == 3 && B_ug == 22) {
            if (cc == 0)      { sm_start =  0; sm_end = 30; sm_step = 1; pv_start =  0; pv_end =  7; pv_step = 1; }
            else if (cc == 1) { sm_start = 30; sm_end = 60; sm_step = 1; pv_start =  7; pv_end = 14; pv_step = 1; }
            else              { sm_start = 60; sm_end = 88; sm_step = 1; pv_start = 14; pv_end = 22; pv_step = 1; }
            perm4 = 0;
        } else {
            sm_start = cc;              sm_end = n_pairs; sm_step = n_comp;
            pv_start = n_comp - 1 - cc; pv_end = B_ug;    pv_step = n_comp;
            perm4    = (n_comp == 4) && ((B_ug & 3) == 0);
        }
    }

    const float kl     = scale * 1.44269504088896341f;
    const uint64 lid32 = read_lane_id_4b_b();
    const bool64 p_odd = v_u32_cmp_neq_b(lid32 & 1u, 0u);
    const uint64 lanes8 = lid32 & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    // 2A. Softmax sm(w-2): 4-row fast path + ultra-compact 1-row cold fallback (< 32 KiB L1I!)
    if (tok_v >= 0) {
        const bf16 kl_s            = (bf16)(kl * 128.0f);
        const bf16 nkl_s           = (bf16)(-kl * 128.0f);
        const float64 neg_inf      = -1.0e30f;
        const bfloat128 neg_inf_bf = (bfloat128)(-1.0e20f);
        const float64 z0           = 0.0f;
        const bfloat128 zbf        = (bfloat128)0;
        const minifloat256 zf8     = (minifloat256)0;
        const short128 c_bias      = (short128)0x42fb;
        const short128 z_i16       = (short128)0;
        const ushort128 lid16      = read_lane_id_2b_b();

        const int sm_all_valid = ((tok_v + B_tok) <= T_chunk) &&
            (s_i32_ld_g((__global__ int*)gen_addr((int5){tok_v, 0, 0, 0, 0}, pos)) >= 2047) &&
            (s_i32_ld_g((__global__ int*)gen_addr((int5){tok_v + B_tok - 1, 0, 0, 0, 0}, pos)) >= 2047);

        int g = sm_start;
        if (sm_all_valid) {
            const int sm_step2 = sm_step << 1;
            #pragma clang loop unroll(disable)
            for (; g + sm_step < sm_end; g += sm_step2) {
                const int ga = g, gb = g + sm_step;
                const int ra0 = ga << 1, ra1 = ra0 + 1, rb0 = gb << 1, rb1 = rb0 + 1;
                bfloat128 m0 = neg_inf_bf, m1 = neg_inf_bf, m2 = neg_inf_bf, m3 = neg_inf_bf;
                bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, ra0, 0, 0, 0}, s_sc_b);
                bfloat128 l1 = v_bf16_ld_tnsr_b((int5){0, ra1, 0, 0, 0}, s_sc_b);
                bfloat128 l2 = v_bf16_ld_tnsr_b((int5){0, rb0, 0, 0, 0}, s_sc_b);
                bfloat128 l3 = v_bf16_ld_tnsr_b((int5){0, rb1, 0, 0, 0}, s_sc_b);
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 15; ++c) {
                    const int cn = (c + 1) << 7, b = c << 2;
                    const bfloat128 p0 = l0; l0 = v_bf16_ld_tnsr_b((int5){cn, ra0, 0, 0, 0}, s_sc_b);
                    const bfloat128 p1 = l1; l1 = v_bf16_ld_tnsr_b((int5){cn, ra1, 0, 0, 0}, s_sc_b);
                    const bfloat128 p2 = l2; l2 = v_bf16_ld_tnsr_b((int5){cn, rb0, 0, 0, 0}, s_sc_b);
                    const bfloat128 p3 = l3; l3 = v_bf16_ld_tnsr_b((int5){cn, rb1, 0, 0, 0}, s_sc_b);
                    g1m_s[b + 0] = p0; g1m_s[b + 1] = p1; g1m_s[b + 2] = p2; g1m_s[b + 3] = p3;
                    m0 = v_bf16_max_b(m0, p0); m1 = v_bf16_max_b(m1, p1);
                    m2 = v_bf16_max_b(m2, p2); m3 = v_bf16_max_b(m3, p3);
                }
                g1m_s[60] = l0; g1m_s[61] = l1; g1m_s[62] = l2; g1m_s[63] = l3;
                m0 = v_bf16_max_b(m0, l0); m1 = v_bf16_max_b(m1, l1);
                m2 = v_bf16_max_b(m2, l2); m3 = v_bf16_max_b(m3, l3);

                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m0), f1 = v_convert_bf16_to_f32_all_b(m1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(m2), f3 = v_convert_bf16_to_f32_all_b(m3);
                float64 sm0 = v_f32_max_b(f0.v1, f0.v2), sm1 = v_f32_max_b(f1.v1, f1.v2);
                float64 sm2 = v_f32_max_b(f2.v1, f2.v2), sm3 = v_f32_max_b(f3.v1, f3.v2);
                G1M_MAX4(sm0, sm1, sm2, sm3, c4, c2, c1);
                v_f32_st_tnsr((int5){0, ga, 0, 0, 0}, s_ml_sm, v_f32_mov_vb(sm1, 0, sm0, p_odd, 0));
                v_f32_st_tnsr((int5){0, gb, 0, 0, 0}, s_ml_sm, v_f32_mov_vb(sm3, 0, sm2, p_odd, 0));

                const bfloat128 bs0 = v_bf16_mul_b(g1m_f32_to_bf16_bcast(sm0), nkl_s);
                const bfloat128 bs1 = v_bf16_mul_b(g1m_f32_to_bf16_bcast(sm1), nkl_s);
                const bfloat128 bs2 = v_bf16_mul_b(g1m_f32_to_bf16_bcast(sm2), nkl_s);
                const bfloat128 bs3 = v_bf16_mul_b(g1m_f32_to_bf16_bcast(sm3), nkl_s);

                bfloat128 s0 = zbf, s1 = zbf, s2 = zbf, s3 = zbf;
                #pragma clang loop unroll(disable)
                for (int p2 = 0; p2 < 8; ++p2) {
                    const int b = p2 << 3, cp = p2 << 8;
                    const short128 ea0 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+0], kl_s, bs0), SW_RHNE) + c_bias, z_i16);
                    const short128 ea1 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+1], kl_s, bs1), SW_RHNE) + c_bias, z_i16);
                    const short128 ea2 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+2], kl_s, bs2), SW_RHNE) + c_bias, z_i16);
                    const short128 ea3 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+3], kl_s, bs3), SW_RHNE) + c_bias, z_i16);
                    const short128 ec0 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+4], kl_s, bs0), SW_RHNE) + c_bias, z_i16);
                    const short128 ec1 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+5], kl_s, bs1), SW_RHNE) + c_bias, z_i16);
                    const short128 ec2 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+6], kl_s, bs2), SW_RHNE) + c_bias, z_i16);
                    const short128 ec3 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b+7], kl_s, bs3), SW_RHNE) + c_bias, z_i16);

                    const bfloat128 pa0 = *((const bfloat128*)&ea0), pa1 = *((const bfloat128*)&ea1);
                    const bfloat128 pa2 = *((const bfloat128*)&ea2), pa3 = *((const bfloat128*)&ea3);
                    const bfloat128 pc0 = *((const bfloat128*)&ec0), pc1 = *((const bfloat128*)&ec1);
                    const bfloat128 pc2 = *((const bfloat128*)&ec2), pc3 = *((const bfloat128*)&ec3);

                    v_f8_st_tnsr((int5){cp, ra0, 0, 0, 0}, s_P_b, convert_bfloat256_to_minifloat256((bfloat256){pa0, pc0}, SW_LINEAR | SW_CLIP_FP));
                    v_f8_st_tnsr((int5){cp, ra1, 0, 0, 0}, s_P_b, convert_bfloat256_to_minifloat256((bfloat256){pa1, pc1}, SW_LINEAR | SW_CLIP_FP));
                    v_f8_st_tnsr((int5){cp, rb0, 0, 0, 0}, s_P_b, convert_bfloat256_to_minifloat256((bfloat256){pa2, pc2}, SW_LINEAR | SW_CLIP_FP));
                    v_f8_st_tnsr((int5){cp, rb1, 0, 0, 0}, s_P_b, convert_bfloat256_to_minifloat256((bfloat256){pa3, pc3}, SW_LINEAR | SW_CLIP_FP));

                    s0 = v_bf16_add_b(s0, v_bf16_add_b(pa0, pc0)); s1 = v_bf16_add_b(s1, v_bf16_add_b(pa1, pc1));
                    s2 = v_bf16_add_b(s2, v_bf16_add_b(pa2, pc2)); s3 = v_bf16_add_b(s3, v_bf16_add_b(pa3, pc3));
                }
                const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(s0), sp1 = v_convert_bf16_to_f32_all_b(s1);
                const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(s2), sp3 = v_convert_bf16_to_f32_all_b(s3);
                float64 sr0 = sp0.v1 + sp0.v2, sr1 = sp1.v1 + sp1.v2, sr2 = sp2.v1 + sp2.v2, sr3 = sp3.v1 + sp3.v2;
                G1M_SUM4(sr0, sr1, sr2, sr3, c4, c2, c1);
                v_f32_st_tnsr((int5){0, n_pairs + ga, 0, 0, 0}, s_ml_sm, v_f32_mov_vb(sr1, 0, sr0, p_odd, 0));
                v_f32_st_tnsr((int5){0, n_pairs + gb, 0, 0, 0}, s_ml_sm, v_f32_mov_vb(sr3, 0, sr2, p_odd, 0));
            }
        }
        // Ultra-compact 1-row-at-a-time cold fallback (NEVER runs in steady-state 500K!) -> keeps .text <= 32 KiB L1I!
        #pragma clang loop unroll(disable)
        for (; g < sm_end; g += sm_step) {
            int vc = 2048;
            if (!sm_all_valid) {
                const int tok = tok_v + (g >> 3);
                vc = 0;
                if ((unsigned int)tok < (unsigned int)T_chunk) {
                    const int p_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
                    const int n_vis = (p_tok >= 0) ? ((p_tok + 1) >> 2) : 0;
                    vc = (n_vis >= 512) ? 2048 : (n_vis << 2);
                }
            }
            float64 sm_pair = neg_inf, sr_pair = z0;
            #pragma clang loop unroll(disable)
            for (int rr = 0; rr < 2; ++rr) {
                const int row = (g << 1) | rr;
                if (vc == 0) {
                    #pragma clang loop unroll(disable)
                    for (int p2 = 0; p2 < 8; ++p2) v_f8_st_tnsr((int5){p2 << 8, row, 0, 0, 0}, s_P_b, zf8);
                    continue;
                }
                bfloat128 mb = neg_inf_bf;
                #pragma clang loop unroll(disable)
                for (int c = 0; c < 16; ++c) {
                    const int col = c << 7, rem = vc - col;
                    const int n_ok = (rem >= 128) ? 128 : ((rem > 0) ? rem : 0);
                    const bool128 bok = v_u16_cmp_less_b(lid16, (unsigned short)n_ok);
                    const bfloat128 a = (n_ok > 0) ? v_bf16_mov_vb(v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, s_sc_b), 0, neg_inf_bf, bok, 0) : neg_inf_bf;
                    g1m_s[c] = a;
                    mb = v_bf16_max_b(mb, a);
                }
                const float64_pair_t fp = v_convert_bf16_to_f32_all_b(mb);
                float64 sm = v_f32_max_b(fp.v1, fp.v2);
                G1M_MAX1(sm, c4, c2, c1);
                const bfloat128 bs = v_bf16_mul_b(g1m_f32_to_bf16_bcast(sm), nkl_s);
                bfloat128 sum = zbf;
                #pragma clang loop unroll(disable)
                for (int p2 = 0; p2 < 8; ++p2) {
                    const int b = p2 << 1;
                    const short128 e0 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b + 0], kl_s, bs), SW_RHNE) + c_bias, z_i16);
                    const short128 e1 = v_i16_max_b(v_convert_bf16_to_i16_b(v_bf16_mac_b(g1m_s[b + 1], kl_s, bs), SW_RHNE) + c_bias, z_i16);
                    const bfloat128 p0 = *((const bfloat128*)&e0), p1 = *((const bfloat128*)&e1);
                    v_f8_st_tnsr((int5){p2 << 8, row, 0, 0, 0}, s_P_b, convert_bfloat256_to_minifloat256((bfloat256){p0, p1}, SW_LINEAR | SW_CLIP_FP));
                    sum = v_bf16_add_b(sum, v_bf16_add_b(p0, p1));
                }
                const float64_pair_t sp = v_convert_bf16_to_f32_all_b(sum);
                float64 sr = sp.v1 + sp.v2;
                G1M_SUM1(sr, c4, c2, c1);
                sm_pair = (rr == 0) ? sm : v_f32_mov_vb(sm, 0, sm_pair, p_odd, 0);
                sr_pair = (rr == 0) ? sr : v_f32_mov_vb(sr, 0, sr_pair, p_odd, 0);
            }
            v_f32_st_tnsr((int5){0, g, 0, 0, 0}, s_ml_sm, sm_pair);
            v_f32_st_tnsr((int5){0, n_pairs + g, 0, 0, 0}, s_ml_sm, sr_pair);
        }
    }

    // 2B. PV Finalize: 4-Head Vectorized Tail-Dot + Unified Single RCP4 (< 32 KiB L1I!)
    if (tok_pv >= 0) {
        const int apply_gate = flags & 1;
        const uchar256 b_l0  = (unsigned char)0x80u;
        const uchar256 b_l1  = (unsigned char)0x81u;
        __local__ float64* v_f32_s  = (__local__ float64*)&g1m_s[6];   // [6..17]
        __local__ float64* tw_f32_s = (__local__ float64*)&g1m_s[36];  // [36..47]
        __local__ float64* so_f32_s = (__local__ float64*)&g1m_s[48];  // [48..51]

        #pragma clang loop unroll(disable)
        for (int idx = pv_start; idx < pv_end; idx += pv_step) {
            const int bi  = perm4 ? ((idx & ~3) | ((idx + (idx >> 2)) & 3)) : idx;
            const int tok = tok_pv + (bi >> 1);
            if ((unsigned int)tok >= (unsigned int)T_chunk) continue;

            const int kh       = bi & 1;
            const int col_kh   = kh << 11;
            const int p_tok    = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
            const int tail_cnt = (p_tok >= 0) ? ((p_tok + 1) & 3) : 0;
            const int t_tail0  = (p_tok + 1) & ~3;

            minifloat256 kf0 = (minifloat256)0, vf0 = (minifloat256)0;
            minifloat256 kf1 = (minifloat256)0, vf1 = (minifloat256)0;
            minifloat256 kf2 = (minifloat256)0, vf2 = (minifloat256)0;
            if (tail_cnt >= 1) { kf0 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 0, kh, 0, 0}, k_cache); vf0 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 0, kh, 0, 0}, v_cache); }
            if (tail_cnt >= 2) { kf1 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 1, kh, 0, 0}, k_cache); vf1 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 1, kh, 0, 0}, v_cache); }
            if (tail_cnt == 3) { kf2 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 2, kh, 0, 0}, k_cache); vf2 = v_f8_ld_tnsr_b((int5){0, t_tail0 + 2, kh, 0, 0}, v_cache); }

            if (apply_gate) {
                const int gbase0 = 5120 + col_kh;
                #pragma clang loop unroll(disable)
                for (int qb = 0; qb < 4; ++qb) {
                    const int gbase = gbase0 + (qb << 9), vo = 20 + (qb << 2);
                    const bfloat128 qg0 = v_bf16_ld_tnsr_b((int5){gbase +   0, tok, 0, 0, 0}, qkvg, SW_L0CS);
                    const bfloat128 qg1 = v_bf16_ld_tnsr_b((int5){gbase + 128, tok, 0, 0, 0}, qkvg, SW_L0CS);
                    const bfloat128 qg2 = v_bf16_ld_tnsr_b((int5){gbase + 256, tok, 0, 0, 0}, qkvg, SW_L0CS);
                    const bfloat128 qg3 = v_bf16_ld_tnsr_b((int5){gbase + 384, tok, 0, 0, 0}, qkvg, SW_L0CS);
                    bfloat128 sg0, sg1, sg2, sg3;
                    G1M_SIGMOID4_BF16(qg0, qg1, qg2, qg3, sg0, sg1, sg2, sg3);
                    g1m_s[vo + 0] = sg0; g1m_s[vo + 1] = sg1; g1m_s[vo + 2] = sg2; g1m_s[vo + 3] = sg3;
                }
            }

            #pragma clang loop unroll(disable)
            for (int jt = 0; jt < tail_cnt; ++jt) {
                const minifloat256 kfj = (jt == 0) ? kf0 : ((jt == 1) ? kf1 : kf2);
                const minifloat256 vfj = (jt == 0) ? vf0 : ((jt == 1) ? vf1 : vf2);
                const bfloat256 kbj = convert_minifloat256_to_bfloat256(kfj, 0);
                const bfloat256 vbj = convert_minifloat256_to_bfloat256(vfj, SW_LINEAR);
                const float128 va = convert_bfloat128_to_float128(vbj.v1, SW_LINEAR);
                const float128 vc = convert_bfloat128_to_float128(vbj.v2, SW_LINEAR);
                const int j2 = jt << 1, j4 = jt << 2;
                g1m_s[j2 + 0] = kbj.v1; g1m_s[j2 + 1] = kbj.v2;
                v_f32_s[j4 + 0] = va.v1; v_f32_s[j4 + 1] = va.v2;
                v_f32_s[j4 + 2] = vc.v1; v_f32_s[j4 + 3] = vc.v2;
            }

            #pragma clang loop unroll(disable)
            for (int g4 = 0; g4 < 2; ++g4) {
                const int p0  = g4 << 1;
                const int ga  = (bi << 2) | p0;
                const int gb  = ga + 1;
                const int h00 = g4 << 2;

                const float64 lv_a = v_f32_ld_tnsr_b((int5){0, n_pairs + ga, 0, 0, 0}, s_ml_pv);
                const float64 lv_b = v_f32_ld_tnsr_b((int5){0, n_pairs + gb, 0, 0, 0}, s_ml_pv);
                float64 lf0 = v_f32_shuffle_b(lv_a, b_l0, 0, lv_a);
                float64 lf1 = v_f32_shuffle_b(lv_a, b_l1, 0, lv_a);
                float64 lf2 = v_f32_shuffle_b(lv_b, b_l0, 0, lv_b);
                float64 lf3 = v_f32_shuffle_b(lv_b, b_l1, 0, lv_b);
                float64 al0 = (float64)1.0f, al1 = (float64)1.0f, al2 = (float64)1.0f, al3 = (float64)1.0f;

                if (tail_cnt > 0) {
                    const float64 mv_a = v_f32_ld_tnsr_b((int5){0, ga, 0, 0, 0}, s_ml_pv);
                    const float64 mv_b = v_f32_ld_tnsr_b((int5){0, gb, 0, 0, 0}, s_ml_pv);
                    const float64 m0 = v_f32_shuffle_b(mv_a, b_l0, 0, mv_a);
                    const float64 m1 = v_f32_shuffle_b(mv_a, b_l1, 0, mv_a);
                    const float64 m2 = v_f32_shuffle_b(mv_b, b_l0, 0, mv_b);
                    const float64 m3 = v_f32_shuffle_b(mv_b, b_l1, 0, mv_b);

                    const bfloat256 q0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, h00 + 0, bi, 0, 0}, s_Q_pv), 0);
                    const bfloat256 q1 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, h00 + 1, bi, 0, 0}, s_Q_pv), 0);
                    const bfloat256 q2 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, h00 + 2, bi, 0, 0}, s_Q_pv), 0);
                    const bfloat256 q3 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, h00 + 3, bi, 0, 0}, s_Q_pv), 0);

                    float64 mf0 = m0, mf1 = m1, mf2 = m2, mf3 = m3;
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < tail_cnt; ++j) {
                        const int j2 = j << 1, j4 = j << 2;
                        const bfloat128 kb_lo = g1m_s[j2 + 0], kb_hi = g1m_s[j2 + 1];
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(v_bf16_mul_b(q0.v1, kb_lo), v_bf16_mul_b(q0.v2, kb_hi)));
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(v_bf16_mul_b(q1.v1, kb_lo), v_bf16_mul_b(q1.v2, kb_hi)));
                        const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(v_bf16_mul_b(q2.v1, kb_lo), v_bf16_mul_b(q2.v2, kb_hi)));
                        const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(v_bf16_mul_b(q3.v1, kb_lo), v_bf16_mul_b(q3.v2, kb_hi)));
                        float64 d0 = f0.v1 + f0.v2, d1 = f1.v1 + f1.v2, d2 = f2.v1 + f2.v2, d3 = f3.v1 + f3.v2;
                        G1M_SUM4(d0, d1, d2, d3, c4, c2, c1);
                        mf0 = v_f32_max_b(mf0, d0); mf1 = v_f32_max_b(mf1, d1);
                        mf2 = v_f32_max_b(mf2, d2); mf3 = v_f32_max_b(mf3, d3);
                        tw_f32_s[j4 + 0] = d0; tw_f32_s[j4 + 1] = d1;
                        tw_f32_s[j4 + 2] = d2; tw_f32_s[j4 + 3] = d3;
                    }
                    G1M_EXP2_4((m0 - mf0) * kl, (m1 - mf1) * kl, (m2 - mf2) * kl, (m3 - mf3) * kl, al0, al1, al2, al3);
                    lf0 *= al0; lf1 *= al1; lf2 *= al2; lf3 *= al3;
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < tail_cnt; ++j) {
                        const int j4 = j << 2;
                        float64 e0, e1, e2, e3;
                        G1M_EXP2_4((tw_f32_s[j4 + 0] - mf0) * kl, (tw_f32_s[j4 + 1] - mf1) * kl,
                                   (tw_f32_s[j4 + 2] - mf2) * kl, (tw_f32_s[j4 + 3] - mf3) * kl,
                                   e0, e1, e2, e3);
                        const float64 w0 = (float64)128.0f * e0, w1 = (float64)128.0f * e1;
                        const float64 w2 = (float64)128.0f * e2, w3 = (float64)128.0f * e3;
                        lf0 += w0; lf1 += w1; lf2 += w2; lf3 += w3;
                        tw_f32_s[j4 + 0] = w0; tw_f32_s[j4 + 1] = w1;
                        tw_f32_s[j4 + 2] = w2; tw_f32_s[j4 + 3] = w3;
                    }
                }

                float64 il0, il1, il2, il3;
                G1M_RCP4_2NR(lf0, lf1, lf2, lf3, il0, il1, il2, il3);
                so_f32_s[0] = al0 * il0; so_f32_s[1] = al1 * il1;
                so_f32_s[2] = al2 * il2; so_f32_s[3] = al3 * il3;
                #pragma clang loop unroll(disable)
                for (int j = 0; j < tail_cnt; ++j) {
                    const int j4 = j << 2;
                    tw_f32_s[j4 + 0] *= il0; tw_f32_s[j4 + 1] *= il1;
                    tw_f32_s[j4 + 2] *= il2; tw_f32_s[j4 + 3] *= il3;
                }

                #pragma clang loop unroll(disable)
                for (int pi = 0; pi < 2; ++pi) {
                    const int p    = p0 + pi;
                    const int g    = (bi << 2) | p;
                    const int ra   = g << 1, rb = ra + 1, h0 = p << 1;
                    const int cola = col_kh + (h0 << 8), colb = cola + 256;
                    const int p2   = pi << 1;

                    const float64 sa = so_f32_s[p2 + 0], sb = so_f32_s[p2 + 1];
                    float64 oa0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, s_pv_b) * sa;
                    float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, s_pv_b) * sa;
                    float64 oa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, s_pv_b) * sa;
                    float64 oa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, s_pv_b) * sa;
                    float64 ob0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, s_pv_b) * sb;
                    float64 ob1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, s_pv_b) * sb;
                    float64 ob2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, s_pv_b) * sb;
                    float64 ob3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, s_pv_b) * sb;

                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < tail_cnt; ++j) {
                        const int j4 = j << 2;
                        const float64 wa = tw_f32_s[j4 + p2 + 0], wb = tw_f32_s[j4 + p2 + 1];
                        const float64 vv0 = v_f32_s[j4 + 0], vv1 = v_f32_s[j4 + 1];
                        const float64 vv2 = v_f32_s[j4 + 2], vv3 = v_f32_s[j4 + 3];
                        oa0 = v_f32_mac_b(vv0, wa, oa0); oa1 = v_f32_mac_b(vv1, wa, oa1);
                        oa2 = v_f32_mac_b(vv2, wa, oa2); oa3 = v_f32_mac_b(vv3, wa, oa3);
                        ob0 = v_f32_mac_b(vv0, wb, ob0); ob1 = v_f32_mac_b(vv1, wb, ob1);
                        ob2 = v_f32_mac_b(vv2, wb, ob2); ob3 = v_f32_mac_b(vv3, wb, ob3);
                    }

                    bfloat128 ba0, ba1, bb0, bb1;
                    DM_F32_QUAD_TO_BF16_LINEAR(oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, ba0, ba1, bb0, bb1);
                    if (apply_gate) {
                        const int gi = 20 + (p << 2);
                        ba0 = v_bf16_mul_b(ba0, g1m_s[gi + 0]); ba1 = v_bf16_mul_b(ba1, g1m_s[gi + 1]);
                        bb0 = v_bf16_mul_b(bb0, g1m_s[gi + 2]); bb1 = v_bf16_mul_b(bb1, g1m_s[gi + 3]);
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
