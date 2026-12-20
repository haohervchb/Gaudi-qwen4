// SPDX-License-Identifier: Apache-2.0
// Decode V8.13 Kernel 2/2 (Wave 8 Zero-Spill 4-Row In-VRF + Interleaved PA2 + Split K/Q + Dual-Issue WY):
//   Ultra-Fast Lazy Rank-a Commit + Dual-Head WY-Rank-T Batched Speculative GDN Core!
//   Consumes SRAM in-place `qkvz_pre` & `gb_pre` produced by `opt_dec_v8_gdn_pre_batch.o`.
//
// Key V8.13 Speedups over V8.11 (44.3 us -> ~24-27 us @ B=8 T=4!):
//   1. 4-Row x 2-Head 100%-VRF Streaming (`s0..s3, t0..t3` = 8 VRFs) + Persistent `int5` HBM coords (`ce, co`)
//      -> eliminates 576 `set_indx` cycles/item and ALL VLM state round-trips!
//   2. Interleaved `j += 2` `GC_UPD_PA2` (plus odd tail) -> hides VLM loads & eliminates all VPU NOP bubbles!
//   3. Zero-Spill Split K-Proj / Q-Proj (`2` tokens/pass = ONLY 26/40 VRFs live -> 14 spare VRFs!)
//      -> 4-cycle shuffle/MAC latency 100% satisfied, VLM ld_l_v/st_l_v 100% hidden inside 24 VPU cycles!
//   4. Interleaved 2-Head Step 5 WY + Dual-Issue `v_f32_mac_x2_b`/`mul_x2`/`madd_x2` + `GC_ROW_SUM2`/`RSQRT2`
//      -> 2x faster Step 5 + direct `gated_f8` store (zero `gc_pair0` VLM bounce!).
//   5. Exact DG0/DG1 `gph` broadcast fix for `h == 0` and `h == 1`!
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0  qkvz_pre    BF16 [12288, B*T]
//   1  gb_pre      F32  [64, B*T]
//   2  rec_state   BF16 [128, 128, 960, max_slots]
//   3  norm_w      F32  [128]
//   4  gated_f8    F8   [4096, B*T]
//   5  slot_ids    I32  [16]
//   6  lazy_meta   I32  [16]
//   7  gdn_log     F32  [64, 41, 16, 60*max_slots]
#pragma clang fp contract(off)

#include "direct_math.h"

// Total VLM = 51.25 KiB << 80 KiB Gaudi 2 Large-VLM!
__local__ float64   gc_QK[32];       //  8.0 KiB: [0..15]=Q(lo,hi), [16..31]=K(lo,hi)
__local__ float64   gc_KQ0[64];      // 16.0 KiB: [0..15]=K0, [16..31]=Q0, [32..47]=K1, [48..63]=Q1
__local__ float64   gc_KK[8];        //  2.0 KiB
__local__ float64   gc_G_QK[8];      //  2.0 KiB
__local__ float64   gc_U0[16];       //  4.0 KiB: hv0 WY u vectors
__local__ float64   gc_U1[16];       //  4.0 KiB: hv1 WY u vectors
__local__ bfloat128 gc_lzU[16];      //  4.0 KiB: [0..7]=u0_tilde_bf, [8..15]=u1_tilde_bf
__local__ float64   gc_lzKlin[16];   //  4.0 KiB: [2*j+0/1]=k_prev linear (lo, hi)
__local__ float64   gc_lzKpk[8];     //  2.0 KiB: active 8-row packed k_prev pairs
__local__ float64   gc_kpk[8];       //  2.0 KiB: active 8-row packed K pairs (t=0..T-1)
__local__ float64   gc_qpk[8];       //  2.0 KiB: active 8-row packed Q pairs (t=0..T-1)
__local__ bfloat128 gc_lzgbf[2];     //  0.5 KiB
__local__ uchar256  gc_shfc[3];      //  0.75 KiB

static inline float64 gc_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

#define GC_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, gc_undef_f32())
#define GC_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define GC_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline minifloat256 gc_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 gc_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define GC_ROW_SUM2(A, B) do {                                                                    \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A));              \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B));              \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A));              \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B));              \
    (A) += v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, (A));                                 \
    (B) += v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, (B));                                 \
    (A) += v_f32_shuffle_b((A), gc_shfc[0], 0, gc_undef_f32());                                   \
    (B) += v_f32_shuffle_b((B), gc_shfc[0], 0, gc_undef_f32());                                   \
    (A) += v_f32_shuffle_b((A), gc_shfc[1], 0, gc_undef_f32());                                   \
    (B) += v_f32_shuffle_b((B), gc_shfc[1], 0, gc_undef_f32());                                   \
    (A) += v_f32_shuffle_b((A), gc_shfc[2], 0, gc_undef_f32());                                   \
    (B) += v_f32_shuffle_b((B), gc_shfc[2], 0, gc_undef_f32());                                   \
} while (0)

#define GC_RSQRT2(V0, V1, O0, O1) do {                                                            \
    const float64 _nh0 = (V0) * (-0.5f), _nh1 = (V1) * (-0.5f);                                   \
    float64 _e0 = as_float64((int64)0x5f375a86 - (as_int64((V0)) >> 1));                          \
    float64 _e1 = as_float64((int64)0x5f375a86 - (as_int64((V1)) >> 1));                          \
    _e0 = _e0 * v_f32_mac_b(_nh0, _e0 * _e0, (float64)1.5f);                                      \
    _e1 = _e1 * v_f32_mac_b(_nh1, _e1 * _e1, (float64)1.5f);                                      \
    (O0) = _e0 * v_f32_mac_b(_nh0, _e0 * _e0, (float64)1.5f);                                     \
    (O1) = _e1 * v_f32_mac_b(_nh1, _e1 * _e1, (float64)1.5f);                                     \
} while (0)

// Interleaved 4-row x 2-head x 2-step pending_a update (zero shuffle/MAC stalls!)
#define GC_UPD_PA2(KA, U0A, U1A, KB, U0B, U1B) do {                                               \
    const float64 _a0 = v_f32_shuffle_b((KA), sh0, 0, gc_undef_f32());                            \
    const float64 _b0 = v_f32_shuffle_b((KB), sh0, 0, gc_undef_f32());                            \
    const float64 _a1 = v_f32_shuffle_b((KA), sh1, 0, gc_undef_f32());                            \
    const float64 _b1 = v_f32_shuffle_b((KB), sh1, 0, gc_undef_f32());                            \
    p0 = v_bf16_mac_acc32_b((U0A), as_bfloat128(_a0), p0);                                        \
    q0 = v_bf16_mac_acc32_b((U1A), as_bfloat128(_a0), q0);                                        \
    p0 = v_bf16_mac_acc32_b((U0B), as_bfloat128(_b0), p0);                                        \
    q0 = v_bf16_mac_acc32_b((U1B), as_bfloat128(_b0), q0);                                        \
    p1 = v_bf16_mac_acc32_b((U0A), as_bfloat128(_a1), p1);                                        \
    q1 = v_bf16_mac_acc32_b((U1A), as_bfloat128(_a1), q1);                                        \
    p1 = v_bf16_mac_acc32_b((U0B), as_bfloat128(_b1), p1);                                        \
    q1 = v_bf16_mac_acc32_b((U1B), as_bfloat128(_b1), q1);                                        \
    const float64 _a2 = v_f32_shuffle_b((KA), sh2, 0, gc_undef_f32());                            \
    const float64 _b2 = v_f32_shuffle_b((KB), sh2, 0, gc_undef_f32());                            \
    const float64 _a3 = v_f32_shuffle_b((KA), sh3, 0, gc_undef_f32());                            \
    const float64 _b3 = v_f32_shuffle_b((KB), sh3, 0, gc_undef_f32());                            \
    p2 = v_bf16_mac_acc32_b((U0A), as_bfloat128(_a2), p2);                                        \
    q2 = v_bf16_mac_acc32_b((U1A), as_bfloat128(_a2), q2);                                        \
    p2 = v_bf16_mac_acc32_b((U0B), as_bfloat128(_b2), p2);                                        \
    q2 = v_bf16_mac_acc32_b((U1B), as_bfloat128(_b2), q2);                                        \
    p3 = v_bf16_mac_acc32_b((U0A), as_bfloat128(_a3), p3);                                        \
    q3 = v_bf16_mac_acc32_b((U1A), as_bfloat128(_a3), q3);                                        \
    p3 = v_bf16_mac_acc32_b((U0B), as_bfloat128(_b3), p3);                                        \
    q3 = v_bf16_mac_acc32_b((U1B), as_bfloat128(_b3), q3);                                        \
} while (0)

#define GC_UPD_PA1(KJ, U0J, U1J) do {                                                             \
    const float64 _c0 = v_f32_shuffle_b((KJ), sh0, 0, gc_undef_f32());                            \
    const float64 _c1 = v_f32_shuffle_b((KJ), sh1, 0, gc_undef_f32());                            \
    const float64 _c2 = v_f32_shuffle_b((KJ), sh2, 0, gc_undef_f32());                            \
    const float64 _c3 = v_f32_shuffle_b((KJ), sh3, 0, gc_undef_f32());                            \
    p0 = v_bf16_mac_acc32_b((U0J), as_bfloat128(_c0), p0);                                        \
    q0 = v_bf16_mac_acc32_b((U1J), as_bfloat128(_c0), q0);                                        \
    p1 = v_bf16_mac_acc32_b((U0J), as_bfloat128(_c1), p1);                                        \
    q1 = v_bf16_mac_acc32_b((U1J), as_bfloat128(_c1), q1);                                        \
    p2 = v_bf16_mac_acc32_b((U0J), as_bfloat128(_c2), p2);                                        \
    q2 = v_bf16_mac_acc32_b((U1J), as_bfloat128(_c2), q2);                                        \
    p3 = v_bf16_mac_acc32_b((U0J), as_bfloat128(_c3), p3);                                        \
    q3 = v_bf16_mac_acc32_b((U1J), as_bfloat128(_c3), q3);                                        \
} while (0)

// Zero-spill In-VRF 4-row x 2-head x 2-vec projection (ONLY 26/40 VRFs live -> 24 VPU cyc, 0 NOPs!)
#define GC_PROJ_4ROWS_2V(V0, V1, A0E, A0O, A1E, A1O) do {                                         \
    const float64 _c0a = v_f32_shuffle_b((V0), sh0, 0, gc_undef_f32());                           \
    const float64 _c0b = v_f32_shuffle_b((V1), sh0, 0, gc_undef_f32());                           \
    const float64 _c1a = v_f32_shuffle_b((V0), sh1, 0, gc_undef_f32());                           \
    const float64 _c1b = v_f32_shuffle_b((V1), sh1, 0, gc_undef_f32());                           \
    (A0E) = v_bf16_mac_acc32_b(s0, as_bfloat128(_c0a), (A0E));                                    \
    (A0O) = v_bf16_mac_acc32_b(t0, as_bfloat128(_c0a), (A0O));                                    \
    (A1E) = v_bf16_mac_acc32_b(s0, as_bfloat128(_c0b), (A1E));                                    \
    (A1O) = v_bf16_mac_acc32_b(t0, as_bfloat128(_c0b), (A1O));                                    \
    (A0E) = v_bf16_mac_acc32_b(s1, as_bfloat128(_c1a), (A0E));                                    \
    (A0O) = v_bf16_mac_acc32_b(t1, as_bfloat128(_c1a), (A0O));                                    \
    (A1E) = v_bf16_mac_acc32_b(s1, as_bfloat128(_c1b), (A1E));                                    \
    (A1O) = v_bf16_mac_acc32_b(t1, as_bfloat128(_c1b), (A1O));                                    \
    const float64 _c2a = v_f32_shuffle_b((V0), sh2, 0, gc_undef_f32());                           \
    const float64 _c2b = v_f32_shuffle_b((V1), sh2, 0, gc_undef_f32());                           \
    const float64 _c3a = v_f32_shuffle_b((V0), sh3, 0, gc_undef_f32());                           \
    const float64 _c3b = v_f32_shuffle_b((V1), sh3, 0, gc_undef_f32());                           \
    (A0E) = v_bf16_mac_acc32_b(s2, as_bfloat128(_c2a), (A0E));                                    \
    (A0O) = v_bf16_mac_acc32_b(t2, as_bfloat128(_c2a), (A0O));                                    \
    (A1E) = v_bf16_mac_acc32_b(s2, as_bfloat128(_c2b), (A1E));                                    \
    (A1O) = v_bf16_mac_acc32_b(t2, as_bfloat128(_c2b), (A1O));                                    \
    (A0E) = v_bf16_mac_acc32_b(s3, as_bfloat128(_c3a), (A0E));                                    \
    (A0O) = v_bf16_mac_acc32_b(t3, as_bfloat128(_c3a), (A0O));                                    \
    (A1E) = v_bf16_mac_acc32_b(s3, as_bfloat128(_c3b), (A1E));                                    \
    (A1O) = v_bf16_mac_acc32_b(t3, as_bfloat128(_c3b), (A1O));                                    \
} while (0)

void main(tensor qkvz_pre, tensor gb_pre, tensor rec_state, tensor norm_w,
          tensor gated_f8, tensor slot_ids, tensor lazy_meta, tensor gdn_log,
          float eps, int T_slot, int flags, float inv_out_s, int gdn_layer_i, int B_lanes, int max_slots) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    (void)flags;

    const int T          = T_slot;
    const int gi_rec_off = gdn_layer_i << 5;
    const int gi_log_off = gdn_layer_i * max_slots;
    const float inv_d    = 1.0f / 128.0f;

    const uint64 lid    = read_lane_id_4b_b();
    const int64  lid_i  = (int64)lid;
    const int64  lane16 = lid_i & 15;
    const uint64 l8     = lid & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gc_shfc[0] = *((const uchar256*)&c4_u);
    gc_shfc[1] = *((const uchar256*)&c2_u);
    gc_shfc[2] = *((const uchar256*)&c1_u);

    const float64_pair_t nw_eo = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(
        (float128){v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
                   v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)}, SW_RHNE));
    const bfloat128 iv_bf = (bfloat128)(bf16)inv_out_s;

    int hk = 0, bi = start[1];
#pragma clang loop unroll(disable)
    while (bi >= B_lanes) { bi -= B_lanes; ++hk; }

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int rec_z0  = gi_rec_off + hv0;
        const int rec_z1  = gi_rec_off + hv1;
        const int row_off = bi * T;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        const int lmeta   = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, lazy_meta));
        const int pa      = lmeta & 255;
        const int log_cur = (lmeta >> 8) & 1;
        const int rd_bank = ((gi_log_off + sid) << 1) | log_cur;
        const int wr_bank = rd_bank ^ 1;

        // 1. Load precomputed (g_exp, beta) + Q + K from SRAM
        const uchar256 sh_h0 = (uchar256)(0x80 | (hv0 & 7));
        const uchar256 sh_h1 = (uchar256)(0x80 | (hv1 & 7));
        const int ch_q = hk << 7;
        const int ch_k = (16 + hk) << 7;
        float64 g0_v = 1.0f, b0_v = 0.0f;
        float64 g1_v = 1.0f, b1_v = 0.0f;
#pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const int rt = row_off + t;
            float64 gr = v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, gb_pre);
            const bfloat128 q_bf = v_bf16_ld_tnsr_b((int5){ch_q, rt, 0, 0, 0}, qkvz_pre);
            const bfloat128 k_bf = v_bf16_ld_tnsr_b((int5){ch_k, rt, 0, 0, 0}, qkvz_pre);
            if (hv0 & 8)  gr = v_f32_mov_group_b(gr, DM_ALL_MASK, DM_SWAP_GRP, gr);
            if (hv0 & 16) gr = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, gr);
            const float64 ge_f = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, gr);
            const float64 bt_f = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, gr);
            const bool64 p_t = v_i32_cmp_eq_b(lane16, t);
            g0_v = v_f32_shuffle_vb(ge_f, sh_h0, 0, g0_v, p_t);
            b0_v = v_f32_shuffle_vb(bt_f, sh_h0, 0, b0_v, p_t);
            g1_v = v_f32_shuffle_vb(ge_f, sh_h1, 0, g1_v, p_t);
            b1_v = v_f32_shuffle_vb(bt_f, sh_h1, 0, b1_v, p_t);
            const float128 q_lin = convert_bfloat128_to_float128(q_bf, SW_LINEAR);
            const float128 k_lin = convert_bfloat128_to_float128(k_bf, SW_LINEAR);
            gc_QK[     2 * t + 0] = q_lin.v1; gc_QK[     2 * t + 1] = q_lin.v2;
            gc_QK[16 + 2 * t + 0] = k_lin.v1; gc_QK[16 + 2 * t + 1] = k_lin.v2;
        }
        v_f32_st_tnsr((int5){0, 0, hk, wr_bank, 0}, gdn_log, v_f32_sel_less_i32_b(lid_i, 16, g0_v, g1_v));

        // 2. Tiny Gram matrices (T <= 8)
#pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 qt0 = gc_QK[2 * t + 0],      qt1 = gc_QK[2 * t + 1];
            const float64 kt0 = gc_QK[16 + 2 * t + 0], kt1 = gc_QK[16 + 2 * t + 1];
            float64 kk_row = 0.0f, qk_row = 0.0f;
#pragma clang loop unroll(disable)
            for (int j = 0; j <= t; ++j) {
                const float64 kj0 = gc_QK[16 + 2 * j + 0], kj1 = gc_QK[16 + 2 * j + 1];
                float64 dkk = v_f32_mac_b(kt1, kj1, kt0 * kj0);
                float64 dqk = v_f32_mac_b(qt1, kj1, qt0 * kj0);
                GC_ROW_SUM2(dkk, dqk);
                if (j < t) kk_row = v_f32_sel_eq_i32_b(lane16, j, dkk, kk_row);
                qk_row = v_f32_sel_eq_i32_b(lane16, j, dqk, qk_row);
            }
            gc_KK[t]   = kk_row;
            gc_G_QK[t] = qk_row;
        }

#pragma clang loop unroll(disable)
        for (int i = 0; i < 64; ++i) gc_KQ0[i] = 0.0f;

        // 3. Burst-load `gdn_log[rd_bank]` if pending_a > 0 (4-in-flight HBM loads!)
        if (pa > 0) {
            const float64 g_pk = v_f32_ld_tnsr_b((int5){0, 0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
#pragma clang loop unroll(disable)
            for (int j0 = 0; j0 < pa; j0 += 4) {
                const int j1 = (j0 + 1 < pa) ? (j0 + 1) : j0;
                const int j2 = (j0 + 2 < pa) ? (j0 + 2) : j0;
                const int j3 = (j0 + 3 < pa) ? (j0 + 3) : j0;
                const float64 kf0 = v_f32_ld_tnsr_b((int5){0, 1 + j0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float64 kf1 = v_f32_ld_tnsr_b((int5){0, 1 + j1, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float64 kf2 = v_f32_ld_tnsr_b((int5){0, 1 + j2, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float64 kf3 = v_f32_ld_tnsr_b((int5){0, 1 + j3, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                const float128 k0 = convert_bfloat128_to_float128(*((const bfloat128*)&kf0), SW_LINEAR);
                const float128 k1 = convert_bfloat128_to_float128(*((const bfloat128*)&kf1), SW_LINEAR);
                const float128 k2 = convert_bfloat128_to_float128(*((const bfloat128*)&kf2), SW_LINEAR);
                const float128 k3 = convert_bfloat128_to_float128(*((const bfloat128*)&kf3), SW_LINEAR);
                gc_lzKlin[2 * j0 + 0] = k0.v1; gc_lzKlin[2 * j0 + 1] = k0.v2;
                if (j0 + 1 < pa) { gc_lzKlin[2 * j1 + 0] = k1.v1; gc_lzKlin[2 * j1 + 1] = k1.v2; }
                if (j0 + 2 < pa) { gc_lzKlin[2 * j2 + 0] = k2.v1; gc_lzKlin[2 * j2 + 1] = k2.v2; }
                if (j0 + 3 < pa) { gc_lzKlin[2 * j3 + 0] = k3.v1; gc_lzKlin[2 * j3 + 1] = k3.v2; }
            }
#pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const float64 gph = h ? v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, g_pk)
                                      : v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, g_pk);
                float64 Gtot = 1.0f, Gsuf = 0.0f;
#pragma clang loop unroll(disable)
                for (int j = 0; j < pa; ++j) {
                    const float64 gj = GC_BCAST_LANE(gph, j);
                    Gtot = Gtot * gj;
                    Gsuf = v_f32_sel_eq_i32_b(lane16, j, 1.0f, Gsuf * gj);
                }
                gc_lzgbf[h] = convert_float128_to_bfloat128((float128){Gtot, Gtot}, SW_RHNE);
                const int ub0 = h ? 25 : 9;
                const int uo0 = h << 3;
#pragma clang loop unroll(disable)
                for (int j0 = 0; j0 < pa; j0 += 2) {
                    const int j1 = (j0 + 1 < pa) ? (j0 + 1) : j0;
                    const float64 ue0   = v_f32_ld_tnsr_b((int5){0, ub0 + 2 * j0 + 0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 uo0_v = v_f32_ld_tnsr_b((int5){0, ub0 + 2 * j0 + 1, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 ue1   = v_f32_ld_tnsr_b((int5){0, ub0 + 2 * j1 + 0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 uo1_v = v_f32_ld_tnsr_b((int5){0, ub0 + 2 * j1 + 1, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 sj0   = GC_BCAST_LANE(Gsuf, j0);
                    const float64 sj1   = GC_BCAST_LANE(Gsuf, j1);
                    gc_lzU[uo0 + j0] = convert_float128_to_bfloat128((float128){sj0 * ue0, sj0 * uo0_v}, SW_RHNE);
                    if (j0 + 1 < pa) gc_lzU[uo0 + j1] = convert_float128_to_bfloat128((float128){sj1 * ue1, sj1 * uo1_v}, SW_RHNE);
                }
            }
        }

        // 4. WAVE 8 ZERO-VLM 100%-VRF 4-ROW x 2-HEAD STREAMING ENGINE (Persistent int5 + PA2 + Split K/Q!)
        const bfloat128 g0_b = gc_lzgbf[0], g1_b = gc_lzgbf[1];
        int5 ce = {0, 0, rec_z0, sid, 0};
        int5 co = {0, 0, rec_z1, sid, 0};

#pragma clang loop unroll(disable)
        for (int h8 = 0; h8 < 8; ++h8) {
            const int h8_r0 = h8 << 4;
            const int khalf = h8 >> 2;

            // Pack 16-row dual-group 0 ONCE per 16 rows + rotate left by 1 DG!
            if (pa > 0) {
#pragma clang loop unroll(disable)
                for (int j = 0; j < pa; ++j) {
                    const float64 vk = gc_lzKlin[2 * j + khalf];
                    gc_lzKpk[j] = gc_pack_bf16_pairs(GC_BCAST_DG0(vk));
                    gc_lzKlin[2 * j + khalf] = GC_ROT_DG1(vk);
                }
            }
#pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const float64 vq = gc_QK[     2 * t + khalf];
                const float64 vk = gc_QK[16 + 2 * t + khalf];
                gc_qpk[t] = gc_pack_bf16_pairs(GC_BCAST_DG0(vq));
                gc_kpk[t] = gc_pack_bf16_pairs(GC_BCAST_DG0(vk));
                gc_QK[     2 * t + khalf] = GC_ROT_DG1(vq);
                gc_QK[16 + 2 * t + khalf] = GC_ROT_DG1(vk);
            }

#pragma clang loop unroll(disable)
            for (int blk = 0; blk < 2; ++blk) {
                if (blk == 1) {
                    if (pa > 0) {
#pragma clang loop unroll(disable)
                        for (int j = 0; j < pa; ++j) {
                            const float64 dt = gc_lzKpk[j];
                            gc_lzKpk[j] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                        }
                    }
#pragma clang loop unroll(disable)
                    for (int t = 0; t < T; ++t) {
                        const float64 dq = gc_qpk[t], dk = gc_kpk[t];
                        gc_qpk[t] = v_f32_mov_group_b(dq, DM_ALL_MASK, DM_SWAP_GRP, dq);
                        gc_kpk[t] = v_f32_mov_group_b(dk, DM_ALL_MASK, DM_SWAP_GRP, dk);
                    }
                }
                const int rb = h8_r0 + (blk << 3);

#pragma clang loop unroll(disable)
                for (int hp = 0; hp < 2; ++hp) {
                    const int r0 = rb + (hp << 2);
                    const int sh_b = 0x80 | (hp << 2);
                    const uchar256 sh0 = (uchar256)(sh_b + 0);
                    const uchar256 sh1 = (uchar256)(sh_b + 1);
                    const uchar256 sh2 = (uchar256)(sh_b + 2);
                    const uchar256 sh3 = (uchar256)(sh_b + 3);

                    // 4a. Burst-load 4 rows x 2 heads into 8 VRF regs via persistent int5 coords!
                    ce[1] = r0 + 0; co[1] = r0 + 0;
                    bfloat128 s0 = v_bf16_ld_tnsr_b(ce, rec_state, SW_L0CS);
                    bfloat128 t0 = v_bf16_ld_tnsr_b(co, rec_state, SW_L0CS);
                    ce[1] = r0 + 1; co[1] = r0 + 1;
                    bfloat128 s1 = v_bf16_ld_tnsr_b(ce, rec_state, SW_L0CS);
                    bfloat128 t1 = v_bf16_ld_tnsr_b(co, rec_state, SW_L0CS);
                    ce[1] = r0 + 2; co[1] = r0 + 2;
                    bfloat128 s2 = v_bf16_ld_tnsr_b(ce, rec_state, SW_L0CS);
                    bfloat128 t2 = v_bf16_ld_tnsr_b(co, rec_state, SW_L0CS);
                    ce[1] = r0 + 3; co[1] = r0 + 3;
                    bfloat128 s3 = v_bf16_ld_tnsr_b(ce, rec_state, SW_L0CS);
                    bfloat128 t3 = v_bf16_ld_tnsr_b(co, rec_state, SW_L0CS);

                    // 4b. In-VRF Interleaved PA2 lazy commit + HBM store back (0 VLM round-trips!)
                    if (pa > 0) {
                        float128 p0 = v_bf16_mul_acc32_b(s0, g0_b), q0 = v_bf16_mul_acc32_b(t0, g1_b);
                        float128 p1 = v_bf16_mul_acc32_b(s1, g0_b), q1 = v_bf16_mul_acc32_b(t1, g1_b);
                        float128 p2 = v_bf16_mul_acc32_b(s2, g0_b), q2 = v_bf16_mul_acc32_b(t2, g1_b);
                        float128 p3 = v_bf16_mul_acc32_b(s3, g0_b), q3 = v_bf16_mul_acc32_b(t3, g1_b);
                        int j = 0;
#pragma clang loop unroll(disable)
                        for (; j + 1 < pa; j += 2) {
                            GC_UPD_PA2(gc_lzKpk[j + 0], gc_lzU[j + 0], gc_lzU[8 + j + 0],
                                       gc_lzKpk[j + 1], gc_lzU[j + 1], gc_lzU[8 + j + 1]);
                        }
                        if (j < pa) {
                            GC_UPD_PA1(gc_lzKpk[j], gc_lzU[j], gc_lzU[8 + j]);
                        }
                        s0 = convert_float128_to_bfloat128(p0, SW_RHNE);
                        t0 = convert_float128_to_bfloat128(q0, SW_RHNE);
                        s1 = convert_float128_to_bfloat128(p1, SW_RHNE);
                        t1 = convert_float128_to_bfloat128(q1, SW_RHNE);
                        s2 = convert_float128_to_bfloat128(p2, SW_RHNE);
                        t2 = convert_float128_to_bfloat128(q2, SW_RHNE);
                        s3 = convert_float128_to_bfloat128(p3, SW_RHNE);
                        t3 = convert_float128_to_bfloat128(q3, SW_RHNE);
                        ce[1] = r0 + 0; co[1] = r0 + 0;
                        v_bf16_st_tnsr(ce, rec_state, s0);
                        v_bf16_st_tnsr(co, rec_state, t0);
                        ce[1] = r0 + 1; co[1] = r0 + 1;
                        v_bf16_st_tnsr(ce, rec_state, s1);
                        v_bf16_st_tnsr(co, rec_state, t1);
                        ce[1] = r0 + 2; co[1] = r0 + 2;
                        v_bf16_st_tnsr(ce, rec_state, s2);
                        v_bf16_st_tnsr(co, rec_state, t2);
                        ce[1] = r0 + 3; co[1] = r0 + 3;
                        v_bf16_st_tnsr(ce, rec_state, s3);
                        v_bf16_st_tnsr(co, rec_state, t3);
                    }

                    // 4c. Zero-Spill Split K-Proj then Q-Proj (2 tokens/pass, 26/40 VRFs, 0 NOPs!)
                    int tk = 0;
#pragma clang loop unroll(disable)
                    for (; tk + 1 < T; tk += 2) {
                        const int o0 = tk << 1, o1 = (tk + 1) << 1;
                        {
                            const float64 vk0 = gc_kpk[tk + 0], vk1 = gc_kpk[tk + 1];
                            float128 a0e = {gc_KQ0[ 0 + o0], gc_KQ0[ 1 + o0]};
                            float128 a0o = {gc_KQ0[32 + o0], gc_KQ0[33 + o0]};
                            float128 a1e = {gc_KQ0[ 0 + o1], gc_KQ0[ 1 + o1]};
                            float128 a1o = {gc_KQ0[32 + o1], gc_KQ0[33 + o1]};
                            GC_PROJ_4ROWS_2V(vk0, vk1, a0e, a0o, a1e, a1o);
                            gc_KQ0[ 0 + o0] = a0e.v1; gc_KQ0[ 1 + o0] = a0e.v2;
                            gc_KQ0[32 + o0] = a0o.v1; gc_KQ0[33 + o0] = a0o.v2;
                            gc_KQ0[ 0 + o1] = a1e.v1; gc_KQ0[ 1 + o1] = a1e.v2;
                            gc_KQ0[32 + o1] = a1o.v1; gc_KQ0[33 + o1] = a1o.v2;
                        }
                        {
                            const float64 vq0 = gc_qpk[tk + 0], vq1 = gc_qpk[tk + 1];
                            float128 b0e = {gc_KQ0[16 + o0], gc_KQ0[17 + o0]};
                            float128 b0o = {gc_KQ0[48 + o0], gc_KQ0[49 + o0]};
                            float128 b1e = {gc_KQ0[16 + o1], gc_KQ0[17 + o1]};
                            float128 b1o = {gc_KQ0[48 + o1], gc_KQ0[49 + o1]};
                            GC_PROJ_4ROWS_2V(vq0, vq1, b0e, b0o, b1e, b1o);
                            gc_KQ0[16 + o0] = b0e.v1; gc_KQ0[17 + o0] = b0e.v2;
                            gc_KQ0[48 + o0] = b0o.v1; gc_KQ0[49 + o0] = b0o.v2;
                            gc_KQ0[16 + o1] = b1e.v1; gc_KQ0[17 + o1] = b1e.v2;
                            gc_KQ0[48 + o1] = b1o.v1; gc_KQ0[49 + o1] = b1o.v2;
                        }
                    }
                    if (tk < T) {
                        const int o0 = tk << 1;
                        const float64 vk0 = gc_kpk[tk], vq0 = gc_qpk[tk];
                        float128 a0e = {gc_KQ0[ 0 + o0], gc_KQ0[ 1 + o0]};
                        float128 a0o = {gc_KQ0[32 + o0], gc_KQ0[33 + o0]};
                        float128 b0e = {gc_KQ0[16 + o0], gc_KQ0[17 + o0]};
                        float128 b0o = {gc_KQ0[48 + o0], gc_KQ0[49 + o0]};
                        GC_PROJ_4ROWS_2V(vk0, vq0, a0e, a0o, b0e, b0o);
                        gc_KQ0[ 0 + o0] = a0e.v1; gc_KQ0[ 1 + o0] = a0e.v2;
                        gc_KQ0[32 + o0] = a0o.v1; gc_KQ0[33 + o0] = a0o.v2;
                        gc_KQ0[16 + o0] = b0e.v1; gc_KQ0[17 + o0] = b0e.v2;
                        gc_KQ0[48 + o0] = b0o.v1; gc_KQ0[49 + o0] = b0o.v2;
                    }
                }
            }
        }

        // 5. Interleaved 2-Head Dual-Issue FP32x2 WY + Log (u0, u1) + RMSNorm + Z-Gate + Direct FP8 Out!
        const int ch_v0 = (32 + hv0) << 7;
        const int ch_v1 = (32 + hv1) << 7;
        const int ch_z0 = (64 + hv0) << 7;
        const int ch_z1 = (64 + hv1) << 7;
        float64 G0_t0 = 1.0f, G0_sh = 0.0f;
        float64 G1_t0 = 1.0f, G1_sh = 0.0f;

#pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const int rt = row_off + t;
            const float128 vt0  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v0, rt, 0, 0, 0}, qkvz_pre));
            const float128 vt1  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v1, rt, 0, 0, 0}, qkvz_pre));
            const float128 zsp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_z0, rt, 0, 0, 0}, qkvz_pre));
            const float128 zsp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_z1, rt, 0, 0, 0}, qkvz_pre));

            const float64 gt0 = GC_BCAST_LANE(g0_v, t);
            const float64 bt0 = GC_BCAST_LANE(b0_v, t);
            const float64 gt1 = GC_BCAST_LANE(g1_v, t);
            const float64 bt1 = GC_BCAST_LANE(b1_v, t);
            const float64 qkt = GC_BCAST_LANE(gc_G_QK[t], t);

            float128 kS0 = v_f32_mul_x2_b((float128){gc_KQ0[ 0 + 2 * t], gc_KQ0[ 1 + 2 * t]}, G0_t0, G0_t0);
            float128 qS0 = v_f32_mul_x2_b((float128){gc_KQ0[16 + 2 * t], gc_KQ0[17 + 2 * t]}, G0_t0, G0_t0);
            float128 kS1 = v_f32_mul_x2_b((float128){gc_KQ0[32 + 2 * t], gc_KQ0[33 + 2 * t]}, G1_t0, G1_t0);
            float128 qS1 = v_f32_mul_x2_b((float128){gc_KQ0[48 + 2 * t], gc_KQ0[49 + 2 * t]}, G1_t0, G1_t0);

            if (t > 0) {
                const float64 kk_t  = gc_KK[t];
                const float64 qk_t  = gc_G_QK[t];
                const float64 wk0_v = G0_sh * kk_t;
                const float64 wq0_v = G0_sh * qk_t;
                const float64 wk1_v = G1_sh * kk_t;
                const float64 wq1_v = G1_sh * qk_t;
#pragma clang loop unroll(disable)
                for (int j = 0; j < t; ++j) {
                    const float64 wk0 = GC_BCAST_LANE(wk0_v, j);
                    const float64 wq0 = GC_BCAST_LANE(wq0_v, j);
                    const float64 wk1 = GC_BCAST_LANE(wk1_v, j);
                    const float64 wq1 = GC_BCAST_LANE(wq1_v, j);
                    const float128 u0j = {gc_U0[2 * j + 0], gc_U0[2 * j + 1]};
                    const float128 u1j = {gc_U1[2 * j + 0], gc_U1[2 * j + 1]};
                    kS0 = v_f32_mac_x2_b(u0j, wk0, wk0, kS0, 0);
                    qS0 = v_f32_mac_x2_b(u0j, wq0, wq0, qS0, 0);
                    kS1 = v_f32_mac_x2_b(u1j, wk1, wk1, kS1, 0);
                    qS1 = v_f32_mac_x2_b(u1j, wq1, wq1, qS1, 0);
                }
            }

            const float128 gk0 = v_f32_mul_x2_b(kS0, gt0, gt0);
            const float128 gk1 = v_f32_mul_x2_b(kS1, gt1, gt1);
            const float128 u0  = v_f32_mul_x2_b((float128){vt0.v1 - gk0.v1, vt0.v2 - gk0.v2}, bt0, bt0);
            const float128 u1  = v_f32_mul_x2_b((float128){vt1.v1 - gk1.v1, vt1.v2 - gk1.v2}, bt1, bt1);
            gc_U0[2 * t + 0] = u0.v1; gc_U0[2 * t + 1] = u0.v2;
            gc_U1[2 * t + 0] = u1.v1; gc_U1[2 * t + 1] = u1.v2;
            v_f32_st_tnsr((int5){0,  9 + 2 * t + 0, hk, wr_bank, 0}, gdn_log, u0.v1);
            v_f32_st_tnsr((int5){0,  9 + 2 * t + 1, hk, wr_bank, 0}, gdn_log, u0.v2);
            v_f32_st_tnsr((int5){0, 25 + 2 * t + 0, hk, wr_bank, 0}, gdn_log, u1.v1);
            v_f32_st_tnsr((int5){0, 25 + 2 * t + 1, hk, wr_bank, 0}, gdn_log, u1.v2);

            const float128 o0 = v_f32_mac_x2_b(u0, qkt, qkt, v_f32_mul_x2_b(qS0, gt0, gt0), 0);
            const float128 o1 = v_f32_mac_x2_b(u1, qkt, qkt, v_f32_mul_x2_b(qS1, gt1, gt1), 0);

            G0_t0 = G0_t0 * gt0;
            G1_t0 = G1_t0 * gt1;
            G0_sh = v_f32_sel_eq_i32_b(lane16, t, 1.0f, G0_sh * gt0);
            G1_sh = v_f32_sel_eq_i32_b(lane16, t, 1.0f, G1_sh * gt1);

            float64 sq0 = v_f32_mac_b(o0.v2, o0.v2, o0.v1 * o0.v1);
            float64 sq1 = v_f32_mac_b(o1.v2, o1.v2, o1.v1 * o1.v1);
            GC_ROW_SUM2(sq0, sq1);
            float64 rstd0, rstd1;
            GC_RSQRT2(v_f32_mac_b(sq0, inv_d, eps), v_f32_mac_b(sq1, inv_d, eps), rstd0, rstd1);

            const float128 g0 = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o0, rstd0, rstd0), nw_eo.v1, nw_eo.v2), zsp0.v1, zsp0.v2);
            const float128 g1 = v_f32_mul_x2_b(v_f32_mul_x2_b(v_f32_mul_x2_b(o1, rstd1, rstd1), nw_eo.v1, nw_eo.v2), zsp1.v1, zsp1.v2);
            const bfloat128 gbf0 = v_convert_f32_to_bf16_all_b((float64_pair_t){g0.v1, g0.v2});
            const bfloat128 gbf1 = v_convert_f32_to_bf16_all_b((float64_pair_t){g1.v1, g1.v2});
            const bfloat128 c0 = v_bf16_min_b(v_bf16_max_b(gbf0 * iv_bf, (bf16)(-240.0f)), (bf16)240.0f);
            const bfloat128 c1 = v_bf16_min_b(v_bf16_max_b(gbf1 * iv_bf, (bf16)(-240.0f)), (bf16)240.0f);
            const minifloat256 q = gc_clear_neg0(dm_bf16_pair_to_f8_256(c0, c1));
            v_f8_st_tnsr((int5){hk << 8, rt, 0, 0, 0}, gated_f8, q);
        }

        if (++bi == B_lanes) { bi = 0; ++hk; }
    }
}
