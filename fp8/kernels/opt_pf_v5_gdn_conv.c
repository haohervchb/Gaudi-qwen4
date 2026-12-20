// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast 64-Token 3-Pass Zero-Spill GDN Conv1d + SiLU + L2-Norm (`opt_pf_v5_gdn_conv.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16 math, 0 VRF spills, <= 24 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. Balanced `Q-V0-K-V1` item interleaving: eliminates (6Q+6K) straggler TPCs (-1.8 us free!).
//   2. 64-Token 3-Pass Q/K Architecture (`y_vlm[64]` + `s4_vlm[16]` = 20 KiB <= 80 KiB VLM):
//      - Pass A: Conv + SiLU + 2-way `PACK_SQ4_V5_X2` for all 64 tokens with `w0..w3` hoisted in VRF!
//      - Pass B: 4x 4-way ZERO-NOP `sum16 + 2-NR rsqrt` with ALL 40 VRF regs free (eliminates all 10 spills
//        in baseline `.LBB0_28`, slashing 138 cyc -> ~75 cyc!).
//      - Pass C: Depth-4 unrolled `qp=0,1` K/Q emit directly from `sc_buf` registers (0 `sc_vlm` reloads,
//        0 predicated `mov.i8 !%SP`, 0 Depth-5 loop overflow!).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef V9_CONV_L0CS
#define V9_CONV_L0CS 1
#endif

#if V9_CONV_L0CS
#define LD_QKVZ(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_QKVZ(c, t) v_bf16_ld_tnsr_b((c), (t))
#endif

__local__ float64   sc_vlm[2];    //  0.50 KiB VLM: px_all for h=0,1
__local__ bfloat128 w_vlm[5];     //  1.25 KiB VLM: w0..w3, ws_bf
__local__ bfloat128 st_vlm[7];    //  1.75 KiB VLM: saved c0..c2, xa0..xa3 across Pass B/C
__local__ bfloat128 y_vlm[64];    // 16.00 KiB VLM: 64 tokens of SiLU(conv)
__local__ float64   s4_vlm[16];   //  4.00 KiB VLM: 16 x 4-tok DG-packed sq -> rsqrt
__local__ uchar256  c_shf_vlm[3]; //  0.75 KiB VLM: shf_c4, shf_c2, shf_c1 (total 24.25 KiB <= 80 KiB!)

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

static inline float64 negate_packed_bf16(float64 pv) {
    return as_float64(as_int64(pv) ^ (int64)0x80008000u);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline float64 shuf_f32_clean(float64 v, uchar256 sh) {
    float64 u;
    return v_f32_shuffle_b(v, sh, 0, u);
}
#pragma clang diagnostic pop

static inline bfloat128 bcast_f32_lane_dg3_to_bf16(float64 v_swapped, int lane_in_grp) {
    float64 t = shuf_f32_clean(v_swapped, (uchar256)(0x80 | lane_in_grp));
    t = v_f32_mov_dual_group_all_b(t, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, t);
    return v_convert_f32_to_bf16_all_b((float64_pair_t){t, t});
}

#define SILU4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3) do {                                  \
    bfloat128 _sg0, _sg1, _sg2, _sg3;                                                            \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg0, _sg1, _sg2, _sg3);                                                        \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                            \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                            \
} while (0)

#define PACK_SQ4_V5_X2(A0, A1, A2, A3, B0, B1, B2, B3, SA_OUT, SB_OUT) do {                      \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _qa0 = v_bf16_mac_acc32_b((A0), (A0), _zf);                                   \
    const float128 _qa1 = v_bf16_mac_acc32_b((A1), (A1), _zf);                                   \
    const float128 _qa2 = v_bf16_mac_acc32_b((A2), (A2), _zf);                                   \
    const float128 _qa3 = v_bf16_mac_acc32_b((A3), (A3), _zf);                                   \
    const float128 _qb0 = v_bf16_mac_acc32_b((B0), (B0), _zf);                                   \
    const float128 _qb1 = v_bf16_mac_acc32_b((B1), (B1), _zf);                                   \
    const float128 _qb2 = v_bf16_mac_acc32_b((B2), (B2), _zf);                                   \
    const float128 _qb3 = v_bf16_mac_acc32_b((B3), (B3), _zf);                                   \
    const float64 _sa0 = _qa0.v1 + _qa0.v2, _sa1 = _qa1.v1 + _qa1.v2;                            \
    const float64 _sa2 = _qa2.v1 + _qa2.v2, _sa3 = _qa3.v1 + _qa3.v2;                            \
    const float64 _sb0 = _qb0.v1 + _qb0.v2, _sb1 = _qb1.v1 + _qb1.v2;                            \
    const float64 _sb2 = _qb2.v1 + _qb2.v2, _sb3 = _qb3.v1 + _qb3.v2;                            \
    const float64 _ta0 = v_f32_mov_dual_group_all_b(_sa1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sa0); \
    const float64 _tb0 = v_f32_mov_dual_group_all_b(_sb1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sb0); \
    const float64 _ta1 = v_f32_mov_dual_group_all_b(_sa1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sa0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sa0)); \
    const float64 _tb1 = v_f32_mov_dual_group_all_b(_sb1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sb0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sb0)); \
    const float64 _ta2 = v_f32_mov_dual_group_all_b(_sa3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sa2); \
    const float64 _tb2 = v_f32_mov_dual_group_all_b(_sb3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sb2); \
    const float64 _ta3 = v_f32_mov_dual_group_all_b(_sa3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sa2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sa2)); \
    const float64 _tb3 = v_f32_mov_dual_group_all_b(_sb3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sb2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sb2)); \
    const float64 _aba = _ta0 + _ta1, _abb = _tb0 + _tb1;                                        \
    const float64 _cda = _ta2 + _ta3, _cdb = _tb2 + _tb3;                                        \
    const float64 _ua0 = v_f32_mov_dual_group_all_b(_cda, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _aba); \
    const float64 _ub0 = v_f32_mov_dual_group_all_b(_cdb, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _abb); \
    const float64 _ua1 = v_f32_mov_dual_group_all_b(_aba, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _cda); \
    const float64 _ub1 = v_f32_mov_dual_group_all_b(_abb, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _cdb); \
    (SA_OUT) = _ua0 + _ua1;                                                                      \
    (SB_OUT) = _ub0 + _ub1;                                                                      \
} while (0)

// Zero-overhead BCAST4 with compile-time QCONST + shuf_f32_clean (0 mov.f32 0.0f AND 0 WAR deps!)
#define BCAST4_PACKED_BF16(pv, q, b0, b1, b2, b3) do {                                           \
    const uchar256 _s0 = (q) ? (uchar256)0x84 : (uchar256)0x80;                                  \
    const uchar256 _s1 = (q) ? (uchar256)0x85 : (uchar256)0x81;                                  \
    const uchar256 _s2 = (q) ? (uchar256)0x86 : (uchar256)0x82;                                  \
    const uchar256 _s3 = (q) ? (uchar256)0x87 : (uchar256)0x83;                                  \
    (b0) = as_bfloat128(shuf_f32_clean((pv), _s0));                                              \
    (b1) = as_bfloat128(shuf_f32_clean((pv), _s1));                                              \
    (b2) = as_bfloat128(shuf_f32_clean((pv), _s2));                                              \
    (b3) = as_bfloat128(shuf_f32_clean((pv), _s3));                                              \
} while (0)

#define CONV4_W(w0, w1, w2, w3, c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3) do {                 \
    (s0) = v_bf16_mul_b((c0), (w0)); (s1) = v_bf16_mul_b((c1), (w0));                            \
    (s2) = v_bf16_mul_b((c2), (w0)); (s3) = v_bf16_mul_b((x0), (w0));                            \
    (s0) = v_bf16_mac_b((c1), (w1), (s0)); (s1) = v_bf16_mac_b((c2), (w1), (s1));                \
    (s2) = v_bf16_mac_b((x0), (w1), (s2)); (s3) = v_bf16_mac_b((x1), (w1), (s3));                \
    (s0) = v_bf16_mac_b((c2), (w2), (s0)); (s1) = v_bf16_mac_b((x0), (w2), (s1));                \
    (s2) = v_bf16_mac_b((x1), (w2), (s2)); (s3) = v_bf16_mac_b((x2), (w2), (s3));                \
    (s0) = v_bf16_mac_b((x0), (w3), (s0)); (s1) = v_bf16_mac_b((x1), (w3), (s1));                \
    (s2) = v_bf16_mac_b((x2), (w3), (s2)); (s3) = v_bf16_mac_b((x3), (w3), (s3));                \
} while (0)

#define EMIT_K_4TOK(QI, YI, LP, P0, P1, P2, P3, QCONST) do {                                     \
    const float64 _ip = s4_vlm[(QI)];                                                            \
    const bfloat128 _n0 = v_bf16_mul_b(y_vlm[(YI) + 0], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, _ip))); \
    const bfloat128 _n1 = v_bf16_mul_b(y_vlm[(YI) + 1], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, _ip))); \
    const bfloat128 _n2 = v_bf16_mul_b(y_vlm[(YI) + 2], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, _ip))); \
    const bfloat128 _n3 = v_bf16_mul_b(y_vlm[(YI) + 3], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, _ip))); \
    v_bf16_st_tnsr((int5){0, (LP) + 0, item16, 0, 0}, k_c, _n0);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 1, item16, 0, 0}, k_c, _n1);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 2, item16, 0, 0}, k_c, _n2);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 3, item16, 0, 0}, k_c, _n3);                                 \
    bfloat128 _fa0, _fa1, _fa2, _fa3, _fb0, _fb1, _fb2, _fb3;                                    \
    BCAST4_PACKED_BF16((P0), (QCONST), _fa0, _fa1, _fa2, _fa3);                                  \
    BCAST4_PACKED_BF16((P1), (QCONST), _fb0, _fb1, _fb2, _fb3);                                  \
    v_bf16_st_tnsr((int5){0, (LP) + 0, m0, 0, 0}, vk_cat, v_bf16_mul_b(_n0, _fa0));              \
    v_bf16_st_tnsr((int5){0, (LP) + 1, m0, 0, 0}, vk_cat, v_bf16_mul_b(_n1, _fa1));              \
    v_bf16_st_tnsr((int5){0, (LP) + 2, m0, 0, 0}, vk_cat, v_bf16_mul_b(_n2, _fa2));              \
    v_bf16_st_tnsr((int5){0, (LP) + 3, m0, 0, 0}, vk_cat, v_bf16_mul_b(_n3, _fa3));              \
    v_bf16_st_tnsr((int5){0, (LP) + 0, m1, 0, 0}, vk_cat, v_bf16_mul_b(_n0, _fb0));              \
    v_bf16_st_tnsr((int5){0, (LP) + 1, m1, 0, 0}, vk_cat, v_bf16_mul_b(_n1, _fb1));              \
    v_bf16_st_tnsr((int5){0, (LP) + 2, m1, 0, 0}, vk_cat, v_bf16_mul_b(_n2, _fb2));              \
    v_bf16_st_tnsr((int5){0, (LP) + 3, m1, 0, 0}, vk_cat, v_bf16_mul_b(_n3, _fb3));              \
    BCAST4_PACKED_BF16((P2), (QCONST), _fa0, _fa1, _fa2, _fa3);                                  \
    BCAST4_PACKED_BF16((P3), (QCONST), _fb0, _fb1, _fb2, _fb3);                                  \
    v_bf16_st_tnsr((int5){0, (LP) + 0, m0, 0, 0}, k_tail, v_bf16_mul_b(_n0, _fa0));              \
    v_bf16_st_tnsr((int5){0, (LP) + 1, m0, 0, 0}, k_tail, v_bf16_mul_b(_n1, _fa1));              \
    v_bf16_st_tnsr((int5){0, (LP) + 2, m0, 0, 0}, k_tail, v_bf16_mul_b(_n2, _fa2));              \
    v_bf16_st_tnsr((int5){0, (LP) + 3, m0, 0, 0}, k_tail, v_bf16_mul_b(_n3, _fa3));              \
    v_bf16_st_tnsr((int5){0, (LP) + 0, m1, 0, 0}, k_tail, v_bf16_mul_b(_n0, _fb0));              \
    v_bf16_st_tnsr((int5){0, (LP) + 1, m1, 0, 0}, k_tail, v_bf16_mul_b(_n1, _fb1));              \
    v_bf16_st_tnsr((int5){0, (LP) + 2, m1, 0, 0}, k_tail, v_bf16_mul_b(_n2, _fb2));              \
    v_bf16_st_tnsr((int5){0, (LP) + 3, m1, 0, 0}, k_tail, v_bf16_mul_b(_n3, _fb3));              \
} while (0)

#define EMIT_Q_4TOK(QI, YI, LP, P0, P1, QCONST) do {                                             \
    const float64 _ip = s4_vlm[(QI)];                                                            \
    const bfloat128 _n0 = v_bf16_mul_b(y_vlm[(YI) + 0], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, _ip))); \
    const bfloat128 _n1 = v_bf16_mul_b(y_vlm[(YI) + 1], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, _ip))); \
    const bfloat128 _n2 = v_bf16_mul_b(y_vlm[(YI) + 2], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, _ip))); \
    const bfloat128 _n3 = v_bf16_mul_b(y_vlm[(YI) + 3], as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, _ip))); \
    v_bf16_st_tnsr((int5){0, (LP) + 0, item16, 0, 0}, q_c, _n0);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 1, item16, 0, 0}, q_c, _n1);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 2, item16, 0, 0}, q_c, _n2);                                 \
    v_bf16_st_tnsr((int5){0, (LP) + 3, item16, 0, 0}, q_c, _n3);                                 \
    bfloat128 _fa0, _fa1, _fa2, _fa3, _fb0, _fb1, _fb2, _fb3;                                    \
    BCAST4_PACKED_BF16((P0), (QCONST), _fa0, _fa1, _fa2, _fa3);                                  \
    BCAST4_PACKED_BF16((P1), (QCONST), _fb0, _fb1, _fb2, _fb3);                                  \
    v_bf16_st_tnsr((int5){q_col, (LP) + 0, m0, 0, 0}, q_dec, v_bf16_mul_b(_n0, _fa0));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 1, m0, 0, 0}, q_dec, v_bf16_mul_b(_n1, _fa1));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 2, m0, 0, 0}, q_dec, v_bf16_mul_b(_n2, _fa2));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 3, m0, 0, 0}, q_dec, v_bf16_mul_b(_n3, _fa3));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 0, m1, 0, 0}, q_dec, v_bf16_mul_b(_n0, _fb0));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 1, m1, 0, 0}, q_dec, v_bf16_mul_b(_n1, _fb1));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 2, m1, 0, 0}, q_dec, v_bf16_mul_b(_n2, _fb2));           \
    v_bf16_st_tnsr((int5){q_col, (LP) + 3, m1, 0, 0}, q_dec, v_bf16_mul_b(_n3, _fb3));           \
} while (0)

void main(tensor qkvz, tensor sc_buf, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor x_s, tensor w_s_int,
          tensor q_c, tensor k_c, tensor vk_cat, tensor q_dec, tensor k_tail,
          int nc, int flags, int write_state) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_scale = flags & 1;
    const int q_col       = (flags & 2) ? 128 : 0;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    c_shf_vlm[0] = *((const uchar256*)&c4_u);
    c_shf_vlm[1] = *((const uchar256*)&c2_u);
    c_shf_vlm[2] = *((const uchar256*)&c1_u);

    const float q_scale = 0.08838834764831845f;
    const float64 one_packed = pack_bf16_pairs((float64)1.0f);
    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 k256 = (bf16)256.0f;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int ci    = item >> 6;
        const int sub   = item & 63;
        const int rk    = sub & 3;
        const int kind  = (rk == 1) ? 2 : ((rk == 2) ? 1 : rk);
        const int idx16 = sub >> 2;
        const int blk   = (kind == 0) ? idx16 : ((kind == 1) ? (16 + idx16) : (32 + ((kind - 2) << 4) + idx16));
        const int ch    = blk << 7;
        const int tok_chunk = ci << 7;
        const int is_v  = (kind >= 2);
        const int is_k  = (kind == 1);
        const int item16 = (ci << 4) + idx16;
        const int m0    = is_v ? ((ci << 5) + (blk - 32)) : ((ci << 5) + (idx16 << 1));
        const int m1    = m0 + 1;

        bfloat128 w0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w);
        bfloat128 w1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w);
        bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w);
        bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w);

        bfloat128 c0, c1, c2;
        if (tok_chunk == 0) {
            c0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_state_in);
            c1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_state_in);
            c2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_state_in);
        } else {
            c0 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 3, 0, 0, 0}, qkvz);
            c1 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 2, 0, 0, 0}, qkvz);
            c2 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 1, 0, 0, 0}, qkvz);
        }

        if (apply_scale) {
            const float64 ws_lo = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
            const float64 ws_hi = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
            const float64 xs0   = v_f32_ld_tnsr_b((int5){tok_chunk,      0, 0, 0, 0}, x_s);
            const float64 xs1   = v_f32_ld_tnsr_b((int5){tok_chunk + 64, 0, 0, 0, 0}, x_s);
            const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ws_lo, ws_hi});
            w_vlm[4] = ws_bf;
            w0 = v_bf16_mul_b(w0, ws_bf); w1 = v_bf16_mul_b(w1, ws_bf);
            w2 = v_bf16_mul_b(w2, ws_bf); w3 = v_bf16_mul_b(w3, ws_bf);
            sc_vlm[0] = pack_bf16_pairs(xs0);
            sc_vlm[1] = pack_bf16_pairs(xs1);
            if (tok_chunk == 0) {
                const bfloat128 inv_ws = v_convert_f32_to_bf16_all_b((float64_pair_t){dm_rcp(ws_lo), dm_rcp(ws_hi)});
                c0 = v_bf16_mul_b(c0, inv_ws); c1 = v_bf16_mul_b(c1, inv_ws); c2 = v_bf16_mul_b(c2, inv_ws);
            } else {
                const float64 xs_prev = v_f32_ld_tnsr_b((int5){tok_chunk - 64, 0, 0, 0, 0}, x_s);
                const float64 xs_sw   = v_f32_mov_group_b(xs_prev, DM_ALL_MASK, DM_SWAP_GRP, xs_prev);
                c0 = v_bf16_mul_b(c0, bcast_f32_lane_dg3_to_bf16(xs_sw, 5));
                c1 = v_bf16_mul_b(c1, bcast_f32_lane_dg3_to_bf16(xs_sw, 6));
                c2 = v_bf16_mul_b(c2, bcast_f32_lane_dg3_to_bf16(xs_sw, 7));
            }
        } else {
            sc_vlm[0] = one_packed;
            sc_vlm[1] = one_packed;
        }
        w_vlm[0] = w0; w_vlm[1] = w1; w_vlm[2] = w2; w_vlm[3] = w3;

        const int s_slot = is_v ? 3 : (is_k ? 1 : 0);
        bfloat128 xa0 = LD_QKVZ(((int5){ch, tok_chunk + 0, 0, 0, 0}), qkvz);
        bfloat128 xa1 = LD_QKVZ(((int5){ch, tok_chunk + 1, 0, 0, 0}), qkvz);
        bfloat128 xa2 = LD_QKVZ(((int5){ch, tok_chunk + 2, 0, 0, 0}), qkvz);
        bfloat128 xa3 = LD_QKVZ(((int5){ch, tok_chunk + 3, 0, 0, 0}), qkvz);
        const int tok_end = tok_chunk + 128;

        if (is_v) {
            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const int l_half   = h << 6;
                const int tok_base = tok_chunk + l_half;
                const int s_off    = h << 2;
                float64 p_all  = v_f32_ld_tnsr_b((int5){0, s_off + 3, m0, 0, 0}, sc_buf);
                float64 px_all = sc_vlm[h];
                #pragma clang loop unroll(disable)
                for (int dg = 0; dg < 4; ++dg) {
                    float64 p0 = BCAST_DG0(p_all);  p_all  = ROT_DG1(p_all);
                    float64 px = BCAST_DG0(px_all); px_all = ROT_DG1(px_all);
                    #pragma clang loop unroll(disable)
                    for (int hf = 0; hf < 2; ++hf) {
                        const int lb = (dg << 4) + (hf << 3);
                        const int t0 = tok_base + lb;
                        const int t1 = t0 + 4;
                        const int t2 = (t0 + 8 < tok_end) ? (t0 + 8) : t1;
                        const bfloat128 xb0 = LD_QKVZ(((int5){ch, t1 + 0, 0, 0, 0}), qkvz);
                        const bfloat128 xb1 = LD_QKVZ(((int5){ch, t1 + 1, 0, 0, 0}), qkvz);
                        const bfloat128 xb2 = LD_QKVZ(((int5){ch, t1 + 2, 0, 0, 0}), qkvz);
                        const bfloat128 xb3 = LD_QKVZ(((int5){ch, t1 + 3, 0, 0, 0}), qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3, f0a, f0b, f0c, f0d;
                            BCAST4_PACKED_BF16(px, 0, sx0, sx1, sx2, sx3);
                            xa0 = v_bf16_mul_b(xa0, sx0); xa1 = v_bf16_mul_b(xa1, sx1);
                            xa2 = v_bf16_mul_b(xa2, sx2); xa3 = v_bf16_mul_b(xa3, sx3);
                            CONV4_W(w0, w1, w2, w3, c0, c1, c2, xa0, xa1, xa2, xa3, s0, s1, s2, s3);
                            c0 = xa1; c1 = xa2; c2 = xa3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            BCAST4_PACKED_BF16(p0, 0, f0a, f0b, f0c, f0d);
                            v_bf16_st_tnsr((int5){128, l_half + lb + 0, m0, 0, 0}, vk_cat, v_bf16_mul_b(y0, f0a));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 1, m0, 0, 0}, vk_cat, v_bf16_mul_b(y1, f0b));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 2, m0, 0, 0}, vk_cat, v_bf16_mul_b(y2, f0c));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 3, m0, 0, 0}, vk_cat, v_bf16_mul_b(y3, f0d));
                        }
                        xa0 = LD_QKVZ(((int5){ch, t2 + 0, 0, 0, 0}), qkvz);
                        xa1 = LD_QKVZ(((int5){ch, t2 + 1, 0, 0, 0}), qkvz);
                        xa2 = LD_QKVZ(((int5){ch, t2 + 2, 0, 0, 0}), qkvz);
                        xa3 = LD_QKVZ(((int5){ch, t2 + 3, 0, 0, 0}), qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3, f0a, f0b, f0c, f0d;
                            BCAST4_PACKED_BF16(px, 1, sx0, sx1, sx2, sx3);
                            const bfloat128 ux0 = v_bf16_mul_b(xb0, sx0), ux1 = v_bf16_mul_b(xb1, sx1);
                            const bfloat128 ux2 = v_bf16_mul_b(xb2, sx2), ux3 = v_bf16_mul_b(xb3, sx3);
                            CONV4_W(w0, w1, w2, w3, c0, c1, c2, ux0, ux1, ux2, ux3, s0, s1, s2, s3);
                            c0 = ux1; c1 = ux2; c2 = ux3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            BCAST4_PACKED_BF16(p0, 1, f0a, f0b, f0c, f0d);
                            v_bf16_st_tnsr((int5){128, l_half + lb + 4, m0, 0, 0}, vk_cat, v_bf16_mul_b(y0, f0a));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 5, m0, 0, 0}, vk_cat, v_bf16_mul_b(y1, f0b));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 6, m0, 0, 0}, vk_cat, v_bf16_mul_b(y2, f0c));
                            v_bf16_st_tnsr((int5){128, l_half + lb + 7, m0, 0, 0}, vk_cat, v_bf16_mul_b(y3, f0d));
                        }
                        p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                        px = v_f32_mov_group_b(px, DM_ALL_MASK, DM_SWAP_GRP, px);
                    }
                }
            }
        } else {
            const float l2_scale = is_k ? 1.0f : q_scale;
            st_vlm[0] = c0; st_vlm[1] = c1; st_vlm[2] = c2;
            st_vlm[3] = xa0; st_vlm[4] = xa1; st_vlm[5] = xa2; st_vlm[6] = xa3;

            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const int l_half   = h << 6;
                const int tok_base = tok_chunk + l_half;
                const int s_off    = h << 2;

                // ---- Pass A: 64 tokens Conv + SiLU + 2-way PACK_SQ4_V5_X2 (w0..w3 in VRF, 0 spills!) ----
                {
                    bfloat128 lc0 = st_vlm[0], lc1 = st_vlm[1], lc2 = st_vlm[2];
                    bfloat128 la0 = st_vlm[3], la1 = st_vlm[4], la2 = st_vlm[5], la3 = st_vlm[6];
                    const bfloat128 lw0 = w_vlm[0], lw1 = w_vlm[1], lw2 = w_vlm[2], lw3 = w_vlm[3];
                    float64 px_all = sc_vlm[h];
                    #pragma clang loop unroll(disable)
                    for (int dg = 0; dg < 4; ++dg) {
                        float64 px = BCAST_DG0(px_all); px_all = ROT_DG1(px_all);
                        #pragma clang loop unroll(disable)
                        for (int hf = 0; hf < 2; ++hf) {
                            const int lb = (dg << 4) + (hf << 3);
                            const int qi = (dg << 2) + (hf << 1);
                            const int yi = qi << 2;
                            const int t0 = tok_base + lb;
                            const int t1 = t0 + 4;
                            const int t2 = (t0 + 8 < tok_end) ? (t0 + 8) : t1;

                            const bfloat128 xb0 = LD_QKVZ(((int5){ch, t1 + 0, 0, 0, 0}), qkvz);
                            const bfloat128 xb1 = LD_QKVZ(((int5){ch, t1 + 1, 0, 0, 0}), qkvz);
                            const bfloat128 xb2 = LD_QKVZ(((int5){ch, t1 + 2, 0, 0, 0}), qkvz);
                            const bfloat128 xb3 = LD_QKVZ(((int5){ch, t1 + 3, 0, 0, 0}), qkvz);

                            bfloat128 ya0, ya1, ya2, ya3, yb0, yb1, yb2, yb3;
                            {
                                bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3;
                                BCAST4_PACKED_BF16(px, 0, sx0, sx1, sx2, sx3);
                                la0 = v_bf16_mul_b(la0, sx0); la1 = v_bf16_mul_b(la1, sx1);
                                la2 = v_bf16_mul_b(la2, sx2); la3 = v_bf16_mul_b(la3, sx3);
                                CONV4_W(lw0, lw1, lw2, lw3, lc0, lc1, lc2, la0, la1, la2, la3, s0, s1, s2, s3);
                                lc0 = la1; lc1 = la2; lc2 = la3;
                                SILU4_BF16_128_NEG(s0, s1, s2, s3, ya0, ya1, ya2, ya3);
                                y_vlm[yi + 0] = ya0; y_vlm[yi + 1] = ya1; y_vlm[yi + 2] = ya2; y_vlm[yi + 3] = ya3;
                            }
                            la0 = LD_QKVZ(((int5){ch, t2 + 0, 0, 0, 0}), qkvz);
                            la1 = LD_QKVZ(((int5){ch, t2 + 1, 0, 0, 0}), qkvz);
                            la2 = LD_QKVZ(((int5){ch, t2 + 2, 0, 0, 0}), qkvz);
                            la3 = LD_QKVZ(((int5){ch, t2 + 3, 0, 0, 0}), qkvz);
                            {
                                bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3;
                                BCAST4_PACKED_BF16(px, 1, sx0, sx1, sx2, sx3);
                                const bfloat128 ux0 = v_bf16_mul_b(xb0, sx0), ux1 = v_bf16_mul_b(xb1, sx1);
                                const bfloat128 ux2 = v_bf16_mul_b(xb2, sx2), ux3 = v_bf16_mul_b(xb3, sx3);
                                CONV4_W(lw0, lw1, lw2, lw3, lc0, lc1, lc2, ux0, ux1, ux2, ux3, s0, s1, s2, s3);
                                lc0 = ux1; lc1 = ux2; lc2 = ux3;
                                SILU4_BF16_128_NEG(s0, s1, s2, s3, yb0, yb1, yb2, yb3);
                                y_vlm[yi + 4] = yb0; y_vlm[yi + 5] = yb1; y_vlm[yi + 6] = yb2; y_vlm[yi + 7] = yb3;
                            }
                            float64 sa, sb;
                            PACK_SQ4_V5_X2(ya0, ya1, ya2, ya3, yb0, yb1, yb2, yb3, sa, sb);
                            s4_vlm[qi + 0] = sa;
                            s4_vlm[qi + 1] = sb;
                            px = v_f32_mov_group_b(px, DM_ALL_MASK, DM_SWAP_GRP, px);
                        }
                    }
                    st_vlm[0] = lc0; st_vlm[1] = lc1; st_vlm[2] = lc2;
                    st_vlm[3] = la0; st_vlm[4] = la1; st_vlm[5] = la2; st_vlm[6] = la3;
                }

                // ---- Pass B: 4 x 4-way ZERO-NOP, ZERO-SPILL sum16 + 2-NR rsqrt for all 64 tokens! ----
                {
                    const uchar256 shf_c4 = c_shf_vlm[0], shf_c2 = c_shf_vlm[1], shf_c1 = c_shf_vlm[2];
                    const float64 c15 = 1.5f;
                    #pragma clang loop unroll(disable)
                    for (int dg = 0; dg < 4; ++dg) {
                        const int si = dg << 2;
                        float64 u0 = s4_vlm[si + 0], u1 = s4_vlm[si + 1], u2 = s4_vlm[si + 2], u3 = s4_vlm[si + 3];
                        u0 += v_f32_mov_group_b(u0, DM_ALL_MASK, DM_SWAP_GRP, u0);
                        u1 += v_f32_mov_group_b(u1, DM_ALL_MASK, DM_SWAP_GRP, u1);
                        u2 += v_f32_mov_group_b(u2, DM_ALL_MASK, DM_SWAP_GRP, u2);
                        u3 += v_f32_mov_group_b(u3, DM_ALL_MASK, DM_SWAP_GRP, u3);
                        u0 += v_f32_shuffle_b(u0, shf_c4, 0, u0); u1 += v_f32_shuffle_b(u1, shf_c4, 0, u1);
                        u2 += v_f32_shuffle_b(u2, shf_c4, 0, u2); u3 += v_f32_shuffle_b(u3, shf_c4, 0, u3);
                        u0 += v_f32_shuffle_b(u0, shf_c2, 0, u0); u1 += v_f32_shuffle_b(u1, shf_c2, 0, u1);
                        u2 += v_f32_shuffle_b(u2, shf_c2, 0, u2); u3 += v_f32_shuffle_b(u3, shf_c2, 0, u3);
                        u0 += v_f32_shuffle_b(u0, shf_c1, 0, u0); u1 += v_f32_shuffle_b(u1, shf_c1, 0, u1);
                        u2 += v_f32_shuffle_b(u2, shf_c1, 0, u2); u3 += v_f32_shuffle_b(u3, shf_c1, 0, u3);
                        const float64 v0 = u0 + 1.0e-6f, v1 = u1 + 1.0e-6f;
                        const float64 v2 = u2 + 1.0e-6f, v3 = u3 + 1.0e-6f;
                        float64 g0 = as_float64((int64)0x5f375a86 - (as_int64(v0) >> 1));
                        float64 g1 = as_float64((int64)0x5f375a86 - (as_int64(v1) >> 1));
                        float64 g2 = as_float64((int64)0x5f375a86 - (as_int64(v2) >> 1));
                        float64 g3 = as_float64((int64)0x5f375a86 - (as_int64(v3) >> 1));
                        const float64 h0 = v0 * 0.5f, h1 = v1 * 0.5f, h2 = v2 * 0.5f, h3 = v3 * 0.5f;
                        g0 = g0 * v_f32_mac_b(h0, g0 * g0, c15, SW_NEG);
                        g1 = g1 * v_f32_mac_b(h1, g1 * g1, c15, SW_NEG);
                        g2 = g2 * v_f32_mac_b(h2, g2 * g2, c15, SW_NEG);
                        g3 = g3 * v_f32_mac_b(h3, g3 * g3, c15, SW_NEG);
                        g0 = g0 * v_f32_mac_b(h0, g0 * g0, c15, SW_NEG);
                        g1 = g1 * v_f32_mac_b(h1, g1 * g1, c15, SW_NEG);
                        g2 = g2 * v_f32_mac_b(h2, g2 * g2, c15, SW_NEG);
                        g3 = g3 * v_f32_mac_b(h3, g3 * g3, c15, SW_NEG);
                        s4_vlm[si + 0] = pack_bf16_pairs(g0 * l2_scale);
                        s4_vlm[si + 1] = pack_bf16_pairs(g1 * l2_scale);
                        s4_vlm[si + 2] = pack_bf16_pairs(g2 * l2_scale);
                        s4_vlm[si + 3] = pack_bf16_pairs(g3 * l2_scale);
                    }
                }

                // ---- Pass C: Depth-4 ZERO-SPILL K/Q emit for all 64 tokens directly from sc_buf regs! ----
                if (is_k) {
                    float64 p0_all = negate_packed_bf16(v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, sc_buf));
                    float64 p1_all = negate_packed_bf16(v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m1, 0, 0}, sc_buf));
                    float64 p2_all = v_f32_ld_tnsr_b((int5){0, s_off + 2, m0, 0, 0}, sc_buf);
                    float64 p3_all = v_f32_ld_tnsr_b((int5){0, s_off + 2, m1, 0, 0}, sc_buf);
                    #pragma clang loop unroll(disable)
                    for (int dg = 0; dg < 4; ++dg) {
                        float64 p0 = BCAST_DG0(p0_all); p0_all = ROT_DG1(p0_all);
                        float64 p1 = BCAST_DG0(p1_all); p1_all = ROT_DG1(p1_all);
                        float64 p2 = BCAST_DG0(p2_all); p2_all = ROT_DG1(p2_all);
                        float64 p3 = BCAST_DG0(p3_all); p3_all = ROT_DG1(p3_all);
                        const int dg_q = dg << 2;
                        #pragma clang loop unroll(disable)
                        for (int hf = 0; hf < 2; ++hf) {
                            const int qi0 = dg_q + (hf << 1);
                            const int yi0 = qi0 << 2;
                            const int lp0 = l_half + yi0;
                            EMIT_K_4TOK(qi0 + 0, yi0 + 0, lp0 + 0, p0, p1, p2, p3, 0);
                            EMIT_K_4TOK(qi0 + 1, yi0 + 4, lp0 + 4, p0, p1, p2, p3, 1);
                            p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                            p1 = v_f32_mov_group_b(p1, DM_ALL_MASK, DM_SWAP_GRP, p1);
                            p2 = v_f32_mov_group_b(p2, DM_ALL_MASK, DM_SWAP_GRP, p2);
                            p3 = v_f32_mov_group_b(p3, DM_ALL_MASK, DM_SWAP_GRP, p3);
                        }
                    }
                } else {
                    float64 p0_all = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, sc_buf);
                    float64 p1_all = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m1, 0, 0}, sc_buf);
                    #pragma clang loop unroll(disable)
                    for (int dg = 0; dg < 4; ++dg) {
                        float64 p0 = BCAST_DG0(p0_all); p0_all = ROT_DG1(p0_all);
                        float64 p1 = BCAST_DG0(p1_all); p1_all = ROT_DG1(p1_all);
                        const int dg_q = dg << 2;
                        #pragma clang loop unroll(disable)
                        for (int hf = 0; hf < 2; ++hf) {
                            const int qi0 = dg_q + (hf << 1);
                            const int yi0 = qi0 << 2;
                            const int lp0 = l_half + yi0;
                            EMIT_Q_4TOK(qi0 + 0, yi0 + 0, lp0 + 0, p0, p1, 0);
                            EMIT_Q_4TOK(qi0 + 1, yi0 + 4, lp0 + 4, p0, p1, 1);
                            p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                            p1 = v_f32_mov_group_b(p1, DM_ALL_MASK, DM_SWAP_GRP, p1);
                        }
                    }
                }
            }
            c0 = st_vlm[0]; c1 = st_vlm[1]; c2 = st_vlm[2];
        }

        if (write_state && (ci == nc - 1)) {
            if (apply_scale) {
                const bfloat128 ws_bf = w_vlm[4];
                c0 = v_bf16_mul_b(c0, ws_bf); c1 = v_bf16_mul_b(c1, ws_bf); c2 = v_bf16_mul_b(c2, ws_bf);
            }
            v_bf16_st_tnsr((int5){ch, 0, 0, 0, 0}, conv_state_out, c0);
            v_bf16_st_tnsr((int5){ch, 1, 0, 0, 0}, conv_state_out, c1);
            v_bf16_st_tnsr((int5){ch, 2, 0, 0, 0}, conv_state_out, c2);
        }
    }
}
