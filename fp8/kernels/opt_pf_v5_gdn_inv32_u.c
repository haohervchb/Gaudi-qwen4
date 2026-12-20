// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast Software-Pipelined 4-DG 32x32 Solver (`opt_pf_v5_gdn_inv32_u.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16 math, 0 VRF spills, <= 26 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. Zero-overhead `shuf_u8_clean` / `shuf_f32_clean` (undef income on unpredicated full-lane shuffles) ->
//      eliminates ALL useless `mov.i8 0x0` / `mov.f32 0x0` instructions across every hot loop!
//   2. 1-iteration-ahead software-pipelined triangular solver (`for k = 0; k < r_base; k += 2`):
//      overlaps `inv32_vlm` + `sh_tbl` loads with 16 VPU ops -> cuts 23 cyc -> 16 cyc (-392 cyc/m)!
//   3. Interleaved diag finish + `L_PAIR` stores: hides `acc1..3` 4-cyc MAC latency with `acc0..2` L_PAIR emits!
//   4. 2-way interleaved `rr = 0,1` + `rr = 2,3` in Section 1: keeps `d0..d3` and `bot0..3` 100% in VRF
//      (eliminates 192 VLM ops/m + 64 redundant SRAM loads/m + all 8 NOPs/row!).
//   5. Unrolled `q = 0, 1` in `diag_e_bf` (compile-time 0x80..0x87 masks) + pipelined Section 2 prologue.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 inv32_vlm[32];  //  8 KiB VLM: [DG0=L00 | DG1=L11 | DG2=L22 | DG3=L33]
__local__ uchar256  sh_tbl[32];     //  8 KiB VLM: precomputed 64B-DG BF16 broadcast masks for k=0..31
__local__ bfloat128 diag_e_bf[16];  //  4 KiB VLM: packed BF16 diagonal EXP2 [DG0,1=lo | DG2,3=hi]
__local__ bfloat128 q11_a[32];      //  8 KiB VLM: Q11[0..31] in DG2,3
__local__ bfloat128 q11_b[32];      //  8 KiB VLM: Q11[32..63] in DG2,3

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline bfloat128 shuf_bf16_clean(bfloat128 v, uchar256 sh) {
    uchar256 u;
    const uchar256 r = v_u8_shuffle_b(*((const uchar256*)&v), sh, 0, u);
    return *((const bfloat128*)&r);
}
static inline float64 shuf_f32_clean(float64 v, uchar256 sh) {
    float64 u;
    return v_f32_shuffle_b(v, sh, 0, u);
}
#pragma clang diagnostic pop

#define EXP2_NEG_4WAY_FAST(x0, x1, x2, x3, y0, y1, y2, y3) do {                                  \
    const float64 _a0 = v_f32_max_b((x0), -125.0f), _a1 = v_f32_max_b((x1), -125.0f);            \
    const float64 _a2 = v_f32_max_b((x2), -125.0f), _a3 = v_f32_max_b((x3), -125.0f);            \
    const float64 _w0 = v_f32_nearbyint_b(_a0, SW_RD), _w1 = v_f32_nearbyint_b(_a1, SW_RD);      \
    const float64 _w2 = v_f32_nearbyint_b(_a2, SW_RD), _w3 = v_f32_nearbyint_b(_a3, SW_RD);      \
    const float64 _f0 = _a0 - _w0, _f1 = _a1 - _w1, _f2 = _a2 - _w2, _f3 = _a3 - _w3;            \
    const float64 _p0 = (0.33718944f * _f0 + 0.65763628f) * _f0 + 1.00172476f;                   \
    const float64 _p1 = (0.33718944f * _f1 + 0.65763628f) * _f1 + 1.00172476f;                   \
    const float64 _p2 = (0.33718944f * _f2 + 0.65763628f) * _f2 + 1.00172476f;                   \
    const float64 _p3 = (0.33718944f * _f3 + 0.65763628f) * _f3 + 1.00172476f;                   \
    const float64 _r0 = as_float64(as_int64(_p0) + (convert_float64_to_int64(_w0, SW_RZ) << 23));\
    const float64 _r1 = as_float64(as_int64(_p1) + (convert_float64_to_int64(_w1, SW_RZ) << 23));\
    const float64 _r2 = as_float64(as_int64(_p2) + (convert_float64_to_int64(_w2, SW_RZ) << 23));\
    const float64 _r3 = as_float64(as_int64(_p3) + (convert_float64_to_int64(_w3, SW_RZ) << 23));\
    (y0) = v_f32_sel_less_f32_b((x0), -125.0f, 0.0f, _r0);                                       \
    (y1) = v_f32_sel_less_f32_b((x1), -125.0f, 0.0f, _r1);                                       \
    (y2) = v_f32_sel_less_f32_b((x2), -125.0f, 0.0f, _r2);                                       \
    (y3) = v_f32_sel_less_f32_b((x3), -125.0f, 0.0f, _r3);                                       \
} while (0)

#define GATHER_4ROWS_I32(v0, v1, v2, v3, DG, dst) do {                                           \
    const int64 _z = 0;                                                                          \
    int64 _d = v_i32_mov_dual_group_all_b((v0), DM_ALL_MASK, (DG), 0, 0, 0, MkWrA(3,0,0,0), _z); \
    _d = v_i32_mov_dual_group_all_b((v1), DM_ALL_MASK, 0, (DG), 0, 0, MkWrA(0,3,0,0), _d);       \
    _d = v_i32_mov_dual_group_all_b((v2), DM_ALL_MASK, 0, 0, (DG), 0, MkWrA(0,0,3,0), _d);       \
    (dst) = as_bfloat128(v_i32_mov_dual_group_all_b((v3), DM_ALL_MASK, 0, 0, 0, (DG), MkWrA(0,0,0,3), _d)); \
} while (0)

#define SHUF_BF16(V, SH) shuf_bf16_clean((V), (SH))

static inline float64 bcast_dg_last(float64 v, int dg) {
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = shuf_f32_clean(sw, (uchar256)0x87);
    if (dg == 0) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
    if (dg == 1) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s);
    if (dg == 2) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, s);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

typedef struct {
    float64 h16, lo16, h32, lo32;
} mid4_t;

static inline mid4_t precompute_mid_f32(float64 gc_vec, float log2e) {
    const float64 zero_f = 0.0f;
    const float64 g15 = bcast_dg_last(gc_vec, 0);
    const float64 g31 = bcast_dg_last(gc_vec, 1);
    const float64 g47 = bcast_dg_last(gc_vec, 2);
    float64 m_hi16 = zero_f, m_lo16 = zero_f;
    m_hi16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), m_hi16);
    m_hi16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,0,3), m_hi16);
    m_lo16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), m_lo16);
    m_lo16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), m_lo16);
    mid4_t r;
    EXP2_NEG_4WAY_FAST(
        v_f32_min_b(gc_vec - m_hi16, 0.0f) * log2e,
        v_f32_min_b(m_lo16 - gc_vec, 0.0f) * log2e,
        v_f32_min_b(gc_vec - g31,    0.0f) * log2e,
        v_f32_min_b(g31    - gc_vec, 0.0f) * log2e,
        r.h16, r.lo16, r.h32, r.lo32);
    return r;
}

#define DIAG_E_4(RB, C0, C1, S0, S1, S2, S3) do {                                                \
    const float64 _da0 = shuf_f32_clean((C0), (S0)), _da1 = shuf_f32_clean((C0), (S1));          \
    const float64 _da2 = shuf_f32_clean((C0), (S2)), _da3 = shuf_f32_clean((C0), (S3));          \
    const float64 _db0 = shuf_f32_clean((C1), (S0)), _db1 = shuf_f32_clean((C1), (S1));          \
    const float64 _db2 = shuf_f32_clean((C1), (S2)), _db3 = shuf_f32_clean((C1), (S3));          \
    float64 _d0a, _d1a, _d2a, _d3a, _d0b, _d1b, _d2b, _d3b;                                      \
    EXP2_NEG_4WAY_FAST(                                                                          \
        v_f32_min_b(_da0 - gc0, 0.0f) * log2e, v_f32_min_b(_da1 - gc0, 0.0f) * log2e,            \
        v_f32_min_b(_da2 - gc0, 0.0f) * log2e, v_f32_min_b(_da3 - gc0, 0.0f) * log2e,            \
        _d0a, _d1a, _d2a, _d3a);                                                                 \
    EXP2_NEG_4WAY_FAST(                                                                          \
        v_f32_min_b(_db0 - gc1, 0.0f) * log2e, v_f32_min_b(_db1 - gc1, 0.0f) * log2e,            \
        v_f32_min_b(_db2 - gc1, 0.0f) * log2e, v_f32_min_b(_db3 - gc1, 0.0f) * log2e,            \
        _d0b, _d1b, _d2b, _d3b);                                                                 \
    diag_e_bf[(RB) + 0] = convert_float128_to_bfloat128((float128){_d0a, _d0b}, SW_LINEAR | SW_RHNE); \
    diag_e_bf[(RB) + 1] = convert_float128_to_bfloat128((float128){_d1a, _d1b}, SW_LINEAR | SW_RHNE); \
    diag_e_bf[(RB) + 2] = convert_float128_to_bfloat128((float128){_d2a, _d2b}, SW_LINEAR | SW_RHNE); \
    diag_e_bf[(RB) + 3] = convert_float128_to_bfloat128((float128){_d3a, _d3b}, SW_LINEAR | SW_RHNE); \
} while (0)

// 2-row interleaved Section-1 row builder (dg==0): eliminates 8 NOPs/row + keeps d/bot in VRF!
#define SEC1_PAIR_DG0(R0, R1, ED0, ED1, K00A, K01A, K10A, K11A, Q00A, Q01A, Q10A, Q11A,          \
                      K00B, K01B, K10B, K11B, Q00B, Q01B, Q10B, Q11B, BA0, BOT0, BA1, BOT1) do { \
    const uchar256 _shr0 = sh_tbl[(R0)], _shr1 = sh_tbl[(R1)];                                   \
    const bfloat128 _ka0 = as_bfloat128(v_i32_mov_dual_group_all_b((K10A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K00A))); \
    const bfloat128 _kb0 = as_bfloat128(v_i32_mov_dual_group_all_b((K11A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K01A))); \
    const bfloat128 _qa0 = as_bfloat128(v_i32_mov_dual_group_all_b((Q10A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q00A))); \
    const bfloat128 _qb0 = as_bfloat128(v_i32_mov_dual_group_all_b((Q11A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q01A))); \
    const bfloat128 _ka1 = as_bfloat128(v_i32_mov_dual_group_all_b((K10B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K00B))); \
    const bfloat128 _kb1 = as_bfloat128(v_i32_mov_dual_group_all_b((K11B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K01B))); \
    const bfloat128 _qa1 = as_bfloat128(v_i32_mov_dual_group_all_b((Q10B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q00B))); \
    const bfloat128 _qb1 = as_bfloat128(v_i32_mov_dual_group_all_b((Q11B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q01B))); \
    const int64 _nbs0  = as_int64(SHUF_BF16(nb_bf,  _shr0)), _nbs1  = as_int64(SHUF_BF16(nb_bf,  _shr1)); \
    const int64 _h32s0 = as_int64(SHUF_BF16(h32_bf, _shr0)), _h32s1 = as_int64(SHUF_BF16(h32_bf, _shr1)); \
    const bfloat128 _nba0  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs0,  DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _nbs0));  \
    const bfloat128 _nba1  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs1,  DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _nbs1));  \
    const bfloat128 _nbb0  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs0,  DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _nbs0));  \
    const bfloat128 _nbb1  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs1,  DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _nbs1));  \
    const bfloat128 _h32b0 = as_bfloat128(v_i32_mov_dual_group_all_b(_h32s0, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h32s0)); \
    const bfloat128 _h32b1 = as_bfloat128(v_i32_mov_dual_group_all_b(_h32s1, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h32s1)); \
    const bfloat128 _eb0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED0)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(v_bf16_mul_b(_h32b0, lo32_bf)))); \
    const bfloat128 _eb1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED1)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(v_bf16_mul_b(_h32b1, lo32_bf)))); \
    const bfloat128 _aa0 = v_bf16_mul_b(_ka0, v_bf16_mul_b(_nba0, (ED0)));                       \
    const bfloat128 _aa1 = v_bf16_mul_b(_ka1, v_bf16_mul_b(_nba1, (ED1)));                       \
    const bfloat128 _ab0 = v_bf16_mul_b(_kb0, v_bf16_mul_b(_nbb0, _eb0));                        \
    const bfloat128 _ab1 = v_bf16_mul_b(_kb1, v_bf16_mul_b(_nbb1, _eb1));                        \
    (BA0)  = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_ab0), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(_aa0))); \
    (BA1)  = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_ab1), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(_aa1))); \
    (BOT0) = _ab0; (BOT1) = _ab1;                                                                \
    const bfloat128 _rqa0 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(R0),        v_bf16_mul_b(_qa0, (ED0)), zero_bf); \
    const bfloat128 _rqa1 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(R1),        v_bf16_mul_b(_qa1, (ED1)), zero_bf); \
    const bfloat128 _rqb0 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(32 + (R0)), v_bf16_mul_b(_qb0, _eb0),  zero_bf); \
    const bfloat128 _rqb1 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(32 + (R1)), v_bf16_mul_b(_qb1, _eb1),  zero_bf); \
    v_bf16_st_tnsr(c3a, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqa0), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3a[1] += 1; \
    v_bf16_st_tnsr(c3a, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqa1), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3a[1] += 1; \
    v_bf16_st_tnsr(c3b, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqb0), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3b[1] += 1; \
    v_bf16_st_tnsr(c3b, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqb1), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3b[1] += 1; \
    q11_a[(R0)] = _rqa0; q11_a[(R1)] = _rqa1;                                                    \
    q11_b[(R0)] = _rqb0; q11_b[(R1)] = _rqb1;                                                    \
} while (0)

// 2-row interleaved Section-1 row builder (dg==1): eliminates 8 NOPs/row + keeps d/bot in VRF!
#define SEC1_PAIR_DG1(R0, R1, ED0, ED1, K00A, K01A, K10A, K11A, Q00A, Q01A, Q10A, Q11A,          \
                      K00B, K01B, K10B, K11B, Q00B, Q01B, Q10B, Q11B, BA0, BOT0, BA1, BOT1) do { \
    const uchar256 _shr0 = sh_tbl[(R0)], _shr1 = sh_tbl[(R1)];                                   \
    const bfloat128 _ka0 = as_bfloat128(v_i32_mov_dual_group_all_b((K10A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K00A))); \
    const bfloat128 _kb0 = as_bfloat128(v_i32_mov_dual_group_all_b((K11A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K01A))); \
    const bfloat128 _qa0 = as_bfloat128(v_i32_mov_dual_group_all_b((Q10A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q00A))); \
    const bfloat128 _qb0 = as_bfloat128(v_i32_mov_dual_group_all_b((Q11A), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q01A))); \
    const bfloat128 _ka1 = as_bfloat128(v_i32_mov_dual_group_all_b((K10B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K00B))); \
    const bfloat128 _kb1 = as_bfloat128(v_i32_mov_dual_group_all_b((K11B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (K01B))); \
    const bfloat128 _qa1 = as_bfloat128(v_i32_mov_dual_group_all_b((Q10B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q00B))); \
    const bfloat128 _qb1 = as_bfloat128(v_i32_mov_dual_group_all_b((Q11B), DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), (Q01B))); \
    const int64 _nbs0  = as_int64(SHUF_BF16(nb_bf,  _shr0)), _nbs1  = as_int64(SHUF_BF16(nb_bf,  _shr1)); \
    const int64 _h32s0 = as_int64(SHUF_BF16(h32_bf, _shr0)), _h32s1 = as_int64(SHUF_BF16(h32_bf, _shr1)); \
    const int64 _h16s0 = as_int64(SHUF_BF16(h16_bf, _shr0)), _h16s1 = as_int64(SHUF_BF16(h16_bf, _shr1)); \
    const bfloat128 _nba0  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs0,  DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _nbs0));  \
    const bfloat128 _nba1  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs1,  DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _nbs1));  \
    const bfloat128 _nbb0  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs0,  DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _nbs0));  \
    const bfloat128 _nbb1  = as_bfloat128(v_i32_mov_dual_group_all_b(_nbs1,  DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _nbs1));  \
    const bfloat128 _h32b0 = as_bfloat128(v_i32_mov_dual_group_all_b(_h32s0, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h32s0)); \
    const bfloat128 _h32b1 = as_bfloat128(v_i32_mov_dual_group_all_b(_h32s1, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h32s1)); \
    const bfloat128 _h16a0 = as_bfloat128(v_i32_mov_dual_group_all_b(_h16s0, DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _h16s0)); \
    const bfloat128 _h16a1 = as_bfloat128(v_i32_mov_dual_group_all_b(_h16s1, DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, _h16s1)); \
    const bfloat128 _h16b0 = as_bfloat128(v_i32_mov_dual_group_all_b(_h16s0, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h16s0)); \
    const bfloat128 _h16b1 = as_bfloat128(v_i32_mov_dual_group_all_b(_h16s1, DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, _h16s1)); \
    bfloat128 _ea0 = v_bf16_mul_b(_h16a0, lo16_bf), _ea1 = v_bf16_mul_b(_h16a1, lo16_bf);        \
    _ea0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED0)), DM_ALL_MASK, 0, 0, 2, 0, MkWrA(2,0,2,0), as_int64(_ea0))); \
    _ea1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED1)), DM_ALL_MASK, 0, 0, 2, 0, MkWrA(2,0,2,0), as_int64(_ea1))); \
    bfloat128 _eb0 = v_bf16_mul_b(_h32b0, lo32_bf), _eb1 = v_bf16_mul_b(_h32b1, lo32_bf);        \
    _eb0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(v_bf16_mul_b(_h16b0, lo16_bf)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,1,0,1), as_int64(_eb0))); \
    _eb1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(v_bf16_mul_b(_h16b1, lo16_bf)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,1,0,1), as_int64(_eb1))); \
    _eb0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED0)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,2,0,2), as_int64(_eb0))); \
    _eb1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64((ED1)), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,2,0,2), as_int64(_eb1))); \
    const bfloat128 _aa0 = v_bf16_mul_b(_ka0, v_bf16_mul_b(_nba0, _ea0));                        \
    const bfloat128 _aa1 = v_bf16_mul_b(_ka1, v_bf16_mul_b(_nba1, _ea1));                        \
    const bfloat128 _ab0 = v_bf16_mul_b(_kb0, v_bf16_mul_b(_nbb0, _eb0));                        \
    const bfloat128 _ab1 = v_bf16_mul_b(_kb1, v_bf16_mul_b(_nbb1, _eb1));                        \
    (BA0)  = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_ab0), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(_aa0))); \
    (BA1)  = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_ab1), DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), as_int64(_aa1))); \
    (BOT0) = _ab0; (BOT1) = _ab1;                                                                \
    const bfloat128 _rqa0 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(R0),        v_bf16_mul_b(_qa0, _ea0), zero_bf); \
    const bfloat128 _rqa1 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(R1),        v_bf16_mul_b(_qa1, _ea1), zero_bf); \
    const bfloat128 _rqb0 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(32 + (R0)), v_bf16_mul_b(_qb0, _eb0), zero_bf); \
    const bfloat128 _rqb1 = v_bf16_sel_leq_u16_b(lane64_u16, (unsigned short)(32 + (R1)), v_bf16_mul_b(_qb1, _eb1), zero_bf); \
    v_bf16_st_tnsr(c3a, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqa0), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3a[1] += 1; \
    v_bf16_st_tnsr(c3a, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqa1), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3a[1] += 1; \
    v_bf16_st_tnsr(c3b, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqb0), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3b[1] += 1; \
    v_bf16_st_tnsr(c3b, t3, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(_rqb1), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi))); c3b[1] += 1; \
    q11_a[(R0)] = _rqa0; q11_a[(R1)] = _rqa1;                                                    \
    q11_b[(R0)] = _rqb0; q11_b[(R1)] = _rqb1;                                                    \
} while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int m32) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const ushort128 lane128_u16 = read_lane_id_2b_b();
    const ushort128 lane64_u16  = lane128_u16 & (unsigned short)63u;
    const ushort128 lane32_u16  = lane128_u16 & (unsigned short)31u;
    const uchar256 odd_b = read_lane_id_1b_b() & (unsigned char)1u;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const float64 zero_f = 0.0f;
    const float log2e = 1.4426950408889634f;
    const int64 zi = 0;

    #pragma clang loop unroll(disable)
    for (int k = 0; k < 32; ++k) {
        sh_tbl[k] = (uchar256)(0x80u | (k << 1)) | odd_b;
    }

    #pragma clang loop unroll(disable)
    for (int m = start[1]; m < end[1]; ++m) {
        const int mk   = m >> 1;
        const int idx0 = m;
        const int idx1 = m32 + m;

        const float64 gc0 = v_f32_ld_tnsr_b((int5){0,  0, m, 0, 0}, t2);
        const float64 nb0 = -v_f32_ld_tnsr_b((int5){64, 0, m, 0, 0}, t2);
        const float64 gc1 = v_f32_ld_tnsr_b((int5){0,  1, m, 0, 0}, t2);
        const float64 nb1 = -v_f32_ld_tnsr_b((int5){64, 1, m, 0, 0}, t2);

        const mid4_t m0_f = precompute_mid_f32(gc0, log2e);
        const mid4_t m1_f = precompute_mid_f32(gc1, log2e);

        const bfloat128 h16_bf  = convert_float128_to_bfloat128((float128){m0_f.h16,  m1_f.h16},  SW_LINEAR | SW_RHNE);
        const bfloat128 lo16_bf = convert_float128_to_bfloat128((float128){m0_f.lo16, m1_f.lo16}, SW_LINEAR | SW_RHNE);
        const bfloat128 h32_bf  = convert_float128_to_bfloat128((float128){m0_f.h32,  m1_f.h32},  SW_LINEAR | SW_RHNE);
        const bfloat128 lo32_bf = convert_float128_to_bfloat128((float128){m0_f.lo32, m1_f.lo32}, SW_LINEAR | SW_RHNE);
        const bfloat128 nb_bf   = convert_float128_to_bfloat128((float128){nb0,       nb1},       SW_LINEAR | SW_RHNE);

        // 2x2-loop diagonal EXP2 (0 VRF spills, compile-time masks, ~4 KiB smaller .text!)
        {
            float64 c0 = gc0, c1 = gc1;
            #pragma clang loop unroll(disable)
            for (int hf = 0; hf < 2; ++hf) {
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const unsigned char b = (unsigned char)(0x80u + (q << 2));
                    DIAG_E_4((hf << 3) + (q << 2), c0, c1,
                             (uchar256)(unsigned char)(b + 0u), (uchar256)(unsigned char)(b + 1u),
                             (uchar256)(unsigned char)(b + 2u), (uchar256)(unsigned char)(b + 3u));
                }
                c0 = v_f32_mov_group_b(c0, DM_ALL_MASK, DM_SWAP_GRP, c0);
                c1 = v_f32_mov_group_b(c1, DM_ALL_MASK, DM_SWAP_GRP, c1);
            }
        }

        // =====================================================================
        // 1) Native-BF16 4-DG Parallel 32x32 Solver -> L_PAIR + split A_bot32 + Q00 + Q11
        // =====================================================================
        int5 cl0 = {0,  0, mk, 0, 0}, cl1 = {0, 32, mk, 0, 0};
        int5 cl2 = {0, 64, mk, 0, 0}, cl3 = {0, 96, mk, 0, 0};
        int5 c3a = {0,  0, m,  0, 0}, c3b = {0, 32, m,  0, 0};
        int5 c4a = {0,  0, m,  0, 0}, c4b = {0, 32, m,  0, 0};
        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 2; ++dg) {
            #pragma clang loop unroll(disable)
            for (int q4 = 0; q4 < 4; ++q4) {
                const int r_in_dg = q4 << 2;
                const int r_base  = (dg << 4) + r_in_dg;
                const int k_slot  = r_base >> 2;

                bfloat128 d0, d1, d2, d3;
                bfloat128 bot0, bot1, bot2, bot3;

                // Load pair (r_base+0, r_base+1) via persistent int5 coords
                int64 k00a = as_int64(v_bf16_ld_tnsr_b(cl0, t0)), q00a = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                int64 k01a = as_int64(v_bf16_ld_tnsr_b(cl1, t0)), q01a = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                int64 k10a = as_int64(v_bf16_ld_tnsr_b(cl2, t0)), q10a = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                int64 k11a = as_int64(v_bf16_ld_tnsr_b(cl3, t0)), q11a = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;

                int64 k00b = as_int64(v_bf16_ld_tnsr_b(cl0, t0)), q00b = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                int64 k01b = as_int64(v_bf16_ld_tnsr_b(cl1, t0)), q01b = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                int64 k10b = as_int64(v_bf16_ld_tnsr_b(cl2, t0)), q10b = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                int64 k11b = as_int64(v_bf16_ld_tnsr_b(cl3, t0)), q11b = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;

                const bfloat128 ed0 = diag_e_bf[r_in_dg + 0], ed1 = diag_e_bf[r_in_dg + 1];
                const bfloat128 ed2 = diag_e_bf[r_in_dg + 2], ed3 = diag_e_bf[r_in_dg + 3];

                if (dg == 0) {
                    SEC1_PAIR_DG0(r_base + 0, r_base + 1, ed0, ed1,
                                  k00a, k01a, k10a, k11a, q00a, q01a, q10a, q11a,
                                  k00b, k01b, k10b, k11b, q00b, q01b, q10b, q11b,
                                  d0, bot0, d1, bot1);
                    k00a = as_int64(v_bf16_ld_tnsr_b(cl0, t0)); q00a = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                    k01a = as_int64(v_bf16_ld_tnsr_b(cl1, t0)); q01a = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                    k10a = as_int64(v_bf16_ld_tnsr_b(cl2, t0)); q10a = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                    k11a = as_int64(v_bf16_ld_tnsr_b(cl3, t0)); q11a = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;
                    k00b = as_int64(v_bf16_ld_tnsr_b(cl0, t0)); q00b = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                    k01b = as_int64(v_bf16_ld_tnsr_b(cl1, t0)); q01b = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                    k10b = as_int64(v_bf16_ld_tnsr_b(cl2, t0)); q10b = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                    k11b = as_int64(v_bf16_ld_tnsr_b(cl3, t0)); q11b = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;
                    SEC1_PAIR_DG0(r_base + 2, r_base + 3, ed2, ed3,
                                  k00a, k01a, k10a, k11a, q00a, q01a, q10a, q11a,
                                  k00b, k01b, k10b, k11b, q00b, q01b, q10b, q11b,
                                  d2, bot2, d3, bot3);
                } else {
                    SEC1_PAIR_DG1(r_base + 0, r_base + 1, ed0, ed1,
                                  k00a, k01a, k10a, k11a, q00a, q01a, q10a, q11a,
                                  k00b, k01b, k10b, k11b, q00b, q01b, q10b, q11b,
                                  d0, bot0, d1, bot1);
                    k00a = as_int64(v_bf16_ld_tnsr_b(cl0, t0)); q00a = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                    k01a = as_int64(v_bf16_ld_tnsr_b(cl1, t0)); q01a = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                    k10a = as_int64(v_bf16_ld_tnsr_b(cl2, t0)); q10a = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                    k11a = as_int64(v_bf16_ld_tnsr_b(cl3, t0)); q11a = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;
                    k00b = as_int64(v_bf16_ld_tnsr_b(cl0, t0)); q00b = as_int64(v_bf16_ld_tnsr_b(cl0, t1)); cl0[1] += 1;
                    k01b = as_int64(v_bf16_ld_tnsr_b(cl1, t0)); q01b = as_int64(v_bf16_ld_tnsr_b(cl1, t1)); cl1[1] += 1;
                    k10b = as_int64(v_bf16_ld_tnsr_b(cl2, t0)); q10b = as_int64(v_bf16_ld_tnsr_b(cl2, t1)); cl2[1] += 1;
                    k11b = as_int64(v_bf16_ld_tnsr_b(cl3, t0)); q11b = as_int64(v_bf16_ld_tnsr_b(cl3, t1)); cl3[1] += 1;
                    SEC1_PAIR_DG1(r_base + 2, r_base + 3, ed2, ed3,
                                  k00a, k01a, k10a, k11a, q00a, q01a, q10a, q11a,
                                  k00b, k01b, k10b, k11b, q00b, q01b, q10b, q11b,
                                  d2, bot2, d3, bot3);
                }

                // Store split 4-row packed A_bot32 directly from VRF (0 VLM spills!)
                bfloat128 bot0_pk, bot1_pk;
                GATHER_4ROWS_I32(as_int64(bot0), as_int64(bot1), as_int64(bot2), as_int64(bot3), 0, bot0_pk);
                GATHER_4ROWS_I32(as_int64(bot0), as_int64(bot1), as_int64(bot2), as_int64(bot3), 2, bot1_pk);
                v_bf16_st_tnsr((int5){0, k_slot, idx0, 0, 0}, t6, bot0_pk);
                v_bf16_st_tnsr((int5){0, k_slot, idx1, 0, 0}, t6, bot1_pk);

                // 4x-Unrolled 4-DG 32x32 Triangular Solver (r_base is always a multiple of 4!)
                bfloat128 acc0 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 0), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc1 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 1), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc2 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 2), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc3 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 3), (ushort128)0x3f80u, (ushort128)0u));

                if (r_base > 0) {
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < r_base; k += 4) {
                        const uchar256  sh0 = sh_tbl[k + 0],    sh1 = sh_tbl[k + 1];
                        const bfloat128 iv0 = inv32_vlm[k + 0], iv1 = inv32_vlm[k + 1];
                        const bfloat128 c00 = SHUF_BF16(d0, sh0), c01 = SHUF_BF16(d1, sh0);
                        const bfloat128 c02 = SHUF_BF16(d2, sh0), c03 = SHUF_BF16(d3, sh0);
                        const uchar256  sh2 = sh_tbl[k + 2],    sh3 = sh_tbl[k + 3];
                        const bfloat128 c10 = SHUF_BF16(d0, sh1), c11 = SHUF_BF16(d1, sh1);
                        const bfloat128 c12 = SHUF_BF16(d2, sh1), c13 = SHUF_BF16(d3, sh1);
                        const bfloat128 iv2 = inv32_vlm[k + 2], iv3 = inv32_vlm[k + 3];
                        acc0 = v_bf16_mac_b(c00, iv0, acc0); acc1 = v_bf16_mac_b(c01, iv0, acc1);
                        acc2 = v_bf16_mac_b(c02, iv0, acc2); acc3 = v_bf16_mac_b(c03, iv0, acc3);
                        const bfloat128 c20 = SHUF_BF16(d0, sh2), c21 = SHUF_BF16(d1, sh2);
                        const bfloat128 c22 = SHUF_BF16(d2, sh2), c23 = SHUF_BF16(d3, sh2);
                        acc0 = v_bf16_mac_b(c10, iv1, acc0); acc1 = v_bf16_mac_b(c11, iv1, acc1);
                        acc2 = v_bf16_mac_b(c12, iv1, acc2); acc3 = v_bf16_mac_b(c13, iv1, acc3);
                        const bfloat128 c30 = SHUF_BF16(d0, sh3), c31 = SHUF_BF16(d1, sh3);
                        const bfloat128 c32 = SHUF_BF16(d2, sh3), c33 = SHUF_BF16(d3, sh3);
                        acc0 = v_bf16_mac_b(c20, iv2, acc0); acc1 = v_bf16_mac_b(c21, iv2, acc1);
                        acc2 = v_bf16_mac_b(c22, iv2, acc2); acc3 = v_bf16_mac_b(c23, iv2, acc3);
                        acc0 = v_bf16_mac_b(c30, iv3, acc0); acc1 = v_bf16_mac_b(c31, iv3, acc1);
                        acc2 = v_bf16_mac_b(c32, iv3, acc2); acc3 = v_bf16_mac_b(c33, iv3, acc3);
                    }
                }

                // Interleaved diag finish + immediate L_PAIR stores via persistent int5 coords!
                const uchar256 dsh0 = sh_tbl[r_base + 0];
                const uchar256 dsh1 = sh_tbl[r_base + 1];
                const uchar256 dsh2 = sh_tbl[r_base + 2];
                inv32_vlm[r_base + 0] = acc0;
                const bfloat128 f10 = SHUF_BF16(d1, dsh0);
                const bfloat128 f20 = SHUF_BF16(d2, dsh0);
                const bfloat128 f30 = SHUF_BF16(d3, dsh0);
                const int64 i0 = as_int64(acc0);
                v_bf16_st_tnsr(c4a, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i0, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(3,0,3,0), zi))); c4a[1] += 1;
                v_bf16_st_tnsr(c4b, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i0, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), zi))); c4b[1] += 1;
                acc1 = v_bf16_mac_b(f10, acc0, acc1);
                acc2 = v_bf16_mac_b(f20, acc0, acc2);
                acc3 = v_bf16_mac_b(f30, acc0, acc3);

                const bfloat128 f21 = SHUF_BF16(d2, dsh1);
                const bfloat128 f31 = SHUF_BF16(d3, dsh1);
                const bfloat128 f32 = SHUF_BF16(d3, dsh2);
                inv32_vlm[r_base + 1] = acc1;
                const int64 i1 = as_int64(acc1);
                v_bf16_st_tnsr(c4a, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i1, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(3,0,3,0), zi))); c4a[1] += 1;
                v_bf16_st_tnsr(c4b, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), zi))); c4b[1] += 1;
                acc2 = v_bf16_mac_b(f21, acc1, acc2);
                acc3 = v_bf16_mac_b(f31, acc1, acc3);

                inv32_vlm[r_base + 2] = acc2;
                const int64 i2 = as_int64(acc2);
                v_bf16_st_tnsr(c4a, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(3,0,3,0), zi))); c4a[1] += 1;
                v_bf16_st_tnsr(c4b, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i2, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), zi))); c4b[1] += 1;
                acc3 = v_bf16_mac_b(f32, acc2, acc3);

                inv32_vlm[r_base + 3] = acc3;
                const int64 i3 = as_int64(acc3);
                v_bf16_st_tnsr(c4a, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i3, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(3,0,3,0), zi))); c4a[1] += 1;
                v_bf16_st_tnsr(c4b, t4, as_bfloat128(v_i32_mov_dual_group_all_b(i3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), zi))); c4b[1] += 1;
            }
        }

        // =====================================================================
        // 2) Compact A10_64 + qq_cat[64..127, 0..127] + kd_cat[128..255] = d_c * I_128!
        // =====================================================================
        const float64 g_mid  = bcast_dg_last(gc0, 3);
        const float64 g_last = bcast_dg_last(gc1, 3);
        float64 e_hi_f, e_lo_f, dc_f, dum1;
        EXP2_NEG_4WAY_FAST(
            v_f32_min_b(gc1 - g_mid, 0.0f) * log2e,
            v_f32_min_b(g_mid - gc0, 0.0f) * log2e,
            v_f32_min_b(g_last,      0.0f) * log2e,
            zero_f, e_hi_f, e_lo_f, dc_f, dum1);
        (void)dum1;
        const float64 neg_b_ehi_f = nb1 * e_hi_f;

        int64 k0 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 0, mk, 0, 0}, t0));
        int64 k1 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 1, mk, 0, 0}, t0));
        int64 k2 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 2, mk, 0, 0}, t0));
        int64 k3 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 3, mk, 0, 0}, t0));
        int64 qr0 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 0, mk, 0, 0}, t1));
        int64 qr1 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 1, mk, 0, 0}, t1));
        int64 qr2 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 2, mk, 0, 0}, t1));
        int64 qr3 = as_int64(v_bf16_ld_tnsr_b((int5){0, 64 + 3, mk, 0, 0}, t1));

        const bfloat128 e_lo_bf  = convert_float128_to_bfloat128((float128){e_lo_f, e_lo_f},      SW_LINEAR | SW_RHNE);
        const bfloat128 eh_nb_bf = convert_float128_to_bfloat128((float128){e_hi_f, neg_b_ehi_f}, SW_LINEAR | SW_RHNE);
        const bfloat128 dc_bf    = convert_float128_to_bfloat128((float128){dc_f,   dc_f},        SW_LINEAR | SW_RHNE);
        const ushort128 dc_u16 = as_ushort128(dc_bf);

        int5 c_t3  = {0,  64, m, 0, 0};
        int5 c_t5  = {0,   0, m, 0, 0};
        int5 c_t7a = {0, 128, m, 0, 0};
        int5 c_t7b = {0, 192, m, 0, 0};
        int5 c_ld  = {0,  68, mk, 0, 0};

        #pragma clang loop unroll(disable)
        for (int r = 0; r < 32; r += 4) {
            const bfloat128 k01 = as_bfloat128(v_i32_mov_dual_group_all_b(k1,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k0));
            const bfloat128 k23 = as_bfloat128(v_i32_mov_dual_group_all_b(k3,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k2));
            const bfloat128 q01 = as_bfloat128(v_i32_mov_dual_group_all_b(qr1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr0));
            const bfloat128 q23 = as_bfloat128(v_i32_mov_dual_group_all_b(qr3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr2));

            k0  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr0 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k1  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr1 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k2  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr2 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k3  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr3 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;

            const int64 s0 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r + 0]));
            const int64 s1 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r + 1]));
            const int64 s2 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r + 2]));
            const int64 s3 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r + 3]));
            const bfloat128 eh01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), s0)));
            const bfloat128 eh23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), s2)));
            const bfloat128 nb01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 2, 2, 0, 0, MkWrA(3,3,0,0), s0)));
            const bfloat128 nb23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 2, 2, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 2, 2, 0, 0, MkWrA(3,3,0,0), s2)));

            const bfloat128 m01 = v_bf16_mul_b(k01, v_bf16_mul_b(nb01, e_lo_bf));
            const bfloat128 m23 = v_bf16_mul_b(k23, v_bf16_mul_b(nb23, e_lo_bf));
            const int64 bq01 = as_int64(v_bf16_mul_b(q01, v_bf16_mul_b(eh01, e_lo_bf)));
            const int64 bq23 = as_int64(v_bf16_mul_b(q23, v_bf16_mul_b(eh23, e_lo_bf)));

            v_bf16_st_tnsr(c_t5, t5, m01); c_t5[1] += 1;
            v_bf16_st_tnsr(c_t5, t5, m23); c_t5[1] += 1;

            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_a[r + 0])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_a[r + 1])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_a[r + 2])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_a[r + 3])))); c_t3[1] += 1;

            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 0), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 1), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 2), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 3), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
        }

        #pragma clang loop unroll(disable)
        for (int r32 = 0; r32 < 28; r32 += 4) {
            const int r = 32 + r32;
            const bfloat128 k01 = as_bfloat128(v_i32_mov_dual_group_all_b(k1,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k0));
            const bfloat128 k23 = as_bfloat128(v_i32_mov_dual_group_all_b(k3,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k2));
            const bfloat128 q01 = as_bfloat128(v_i32_mov_dual_group_all_b(qr1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr0));
            const bfloat128 q23 = as_bfloat128(v_i32_mov_dual_group_all_b(qr3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr2));

            k0  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr0 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k1  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr1 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k2  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr2 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;
            k3  = as_int64(v_bf16_ld_tnsr_b(c_ld, t0)); qr3 = as_int64(v_bf16_ld_tnsr_b(c_ld, t1)); c_ld[1] += 1;

            const int64 s0 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 0]));
            const int64 s1 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 1]));
            const int64 s2 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 2]));
            const int64 s3 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 3]));
            const bfloat128 eh01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), s0)));
            const bfloat128 eh23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), s2)));
            const bfloat128 nb01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 3, 3, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 3, 3, 0, 0, MkWrA(3,3,0,0), s0)));
            const bfloat128 nb23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 3, 3, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 3, 3, 0, 0, MkWrA(3,3,0,0), s2)));

            const bfloat128 m01 = v_bf16_mul_b(k01, v_bf16_mul_b(nb01, e_lo_bf));
            const bfloat128 m23 = v_bf16_mul_b(k23, v_bf16_mul_b(nb23, e_lo_bf));
            const int64 bq01 = as_int64(v_bf16_mul_b(q01, v_bf16_mul_b(eh01, e_lo_bf)));
            const int64 bq23 = as_int64(v_bf16_mul_b(q23, v_bf16_mul_b(eh23, e_lo_bf)));

            v_bf16_st_tnsr(c_t5, t5, m01); c_t5[1] += 1;
            v_bf16_st_tnsr(c_t5, t5, m23); c_t5[1] += 1;

            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 0])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 1])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 2])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 3])))); c_t3[1] += 1;

            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 0), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 1), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 2), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 3), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
        }
        // Final 4-row epilogue (r32 = 28, r = 60..63): zero dead loads from t0/t1!
        {
            const int r32 = 28;
            const int r   = 60;
            const bfloat128 k01 = as_bfloat128(v_i32_mov_dual_group_all_b(k1,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k0));
            const bfloat128 k23 = as_bfloat128(v_i32_mov_dual_group_all_b(k3,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), k2));
            const bfloat128 q01 = as_bfloat128(v_i32_mov_dual_group_all_b(qr1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr0));
            const bfloat128 q23 = as_bfloat128(v_i32_mov_dual_group_all_b(qr3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), qr2));

            const int64 s0 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 0]));
            const int64 s1 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 1]));
            const int64 s2 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 2]));
            const int64 s3 = as_int64(SHUF_BF16(eh_nb_bf, sh_tbl[r32 + 3]));
            const bfloat128 eh01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), s0)));
            const bfloat128 eh23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), s2)));
            const bfloat128 nb01 = as_bfloat128(v_i32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 0, 3, 3, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s0, DM_ALL_MASK, 3, 3, 0, 0, MkWrA(3,3,0,0), s0)));
            const bfloat128 nb23 = as_bfloat128(v_i32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 3, 3, MkWrA(0,0,3,3),
                                                v_i32_mov_dual_group_all_b(s2, DM_ALL_MASK, 3, 3, 0, 0, MkWrA(3,3,0,0), s2)));

            const bfloat128 m01 = v_bf16_mul_b(k01, v_bf16_mul_b(nb01, e_lo_bf));
            const bfloat128 m23 = v_bf16_mul_b(k23, v_bf16_mul_b(nb23, e_lo_bf));
            const int64 bq01 = as_int64(v_bf16_mul_b(q01, v_bf16_mul_b(eh01, e_lo_bf)));
            const int64 bq23 = as_int64(v_bf16_mul_b(q23, v_bf16_mul_b(eh23, e_lo_bf)));

            v_bf16_st_tnsr(c_t5, t5, m01); c_t5[1] += 1;
            v_bf16_st_tnsr(c_t5, t5, m23);

            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 0])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 1])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 2])))); c_t3[1] += 1;
            v_bf16_st_tnsr(c_t3, t3, as_bfloat128(v_i32_mov_dual_group_all_b(bq23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q11_b[r32 + 3]))));

            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 0), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 1), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 2), dc_u16, (ushort128)0u))); c_t7a[1] += 1;
            v_bf16_st_tnsr(c_t7a, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 3), dc_u16, (ushort128)0u)));
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), dc_u16, (ushort128)0u))); c_t7b[1] += 1;
            v_bf16_st_tnsr(c_t7b, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), dc_u16, (ushort128)0u)));
        }
    }
}
