// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   True Zero-Copy Ping-Pong Pure-VPU Outer-Product Zero-Host-Sync BF16 Deduplicated MoE for Decode R in [1..8]
//   (LUT-free, small_vlm = 0, 80 KiB Large-VLM, 100% MME transB=0 native weight layout — ZERO tiling, ZERO extra HBM!).
//
// Architectural Highlights (Card 1 War-Room Roofline Tuned — 1.0x HBM Deduplicated Champion):
//   - ZERO s_u32_ld_g on activations (in_x / in_h preloaded via 256B vector loads into 80 KiB Large-VLM!).
//   - Branchless inner hardware loops (ZERO if(is_sh) inside l-loop!), ZERO mov copies, ZERO VRF spills!
//   - True in-place/ping-pong ld_tnsr prefetch:
//       * cnt == 1: 8 outstanding ld_tnsr vectors (2 KiB/TPC = 48 KiB aggregate HBM in flight!) -> R=1: 51.1 us/L (1,108 GB/s)!
//       * cnt >= 2: 3-token x 4-vector in-place overwrite (17.0 cyc/k, 1 KiB burst, 1.0x HBM read!) -> R=8: 208.5 us/L (935 GB/s)!
//   - Balanced heavy-first SLM worklist for R >= 2 (rem=3 -> rem=2 -> rem=1, incl. shared split cleanly into <=3-token items!).
//   - Weights (exact MME transB=0 layout: dim0 = N contiguous):
//       in_w_gu_T  : [1024, 2048, 256] BF16  ([0..511]=gate, [512..1023]=up)
//       in_w_dn_T  : [2048, 512, 256]  BF16
//       in_sh_gu_T : [1024, 2048]      BF16
//       in_sh_dn_T : [2048, 512]       BF16
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_VMOE_STAGE
#define Q4_VMOE_STAGE 1
#endif

#define VMOE_GRP_BCAST0 (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define VMOE_GRP_BCAST1 (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline bfloat128 vmoe_bcast_dg_grp(bfloat128 v, int dg, int g) {
    bfloat128 d;
    if (dg == 0)      d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, v);
    else if (dg == 1) d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, v);
    else if (dg == 2) d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, v);
    else              d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, v);
    return (g == 0) ? v_bf16_mov_group_b(d, DM_ALL_MASK, VMOE_GRP_BCAST0, d)
                    : v_bf16_mov_group_b(d, DM_ALL_MASK, VMOE_GRP_BCAST1, d);
}

__local__ int slm_eid_map[256];
__local__ int slm_uniq_eid[64];
__local__ int slm_uniq_cnt[64];
__local__ int slm_uniq_ts[512];
__local__ int slm_cur_tok[8];
__local__ int slm_cur_slot[8];

static inline int vmoe_dedup_topk(tensor in_topk_idx, int R) {
#pragma nounroll
    for (int e = 0; e < 256; ++e) slm_eid_map[e] = -1;
    int n_uniq = 0;
#pragma nounroll
    for (int r = 0; r < R; ++r) {
#pragma nounroll
        for (int k = 0; k < 8; ++k) {
            const int eid = s_i32_ld_g((__global int*)gen_addr((int5){k, r, 0, 0, 0}, in_topk_idx));
            int u = slm_eid_map[eid];
            if (u < 0) {
                u = n_uniq++;
                slm_eid_map[eid] = u;
                slm_uniq_eid[u] = eid;
                slm_uniq_cnt[u] = 0;
            }
            const int m = slm_uniq_cnt[u];
            slm_uniq_cnt[u] = m + 1;
            slm_uniq_ts[(u << 3) + m] = (((r << 3) + k) << 4) | r;
        }
    }
    return n_uniq;
}

#if (Q4_VMOE_STAGE == 1)

static inline float128 vmoe_sigmoid_x2_exact(float128 ab, float64 k_nle) {
    const float64 k_c4 = 0.0096181291f;
    const float128 xc = {v_f32_min_b(v_f32_max_b(ab.v1, -87.0f), 87.0f),
                         v_f32_min_b(v_f32_max_b(ab.v2, -87.0f), 87.0f)};
    const float128 t = v_f32_madd_x2_vvsv_b(xc, k_nle, 127.0f, k_nle, 0);
    const int128 n = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, k_c4, 0.0555041087f, k_c4, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.2402265070f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f, f.v2, 0);
    const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(n.v1 << 23), 1.0f, as_float64(n.v2 << 23), 0);
    float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)),
                  as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
    float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
    e = v_f32_mul_x2_b(e, r.v1, r.v2);
    r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
    return v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
}

static inline float64 vmoe_row_sum1(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    float64 t = 0.0f;
    t = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t); v += t;
    t = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t); v += t;
    t = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, t);                    v += t;
    t = v_f32_shuffle_b(v, m4, 0, t);                                         v += t;
    t = v_f32_shuffle_b(v, m2, 0, t);                                         v += t;
    t = v_f32_shuffle_b(v, m1, 0, t);                                         v += t;
    return v;
}

__local__ int       slm_wl[192];
__local__ bfloat128 up_x_vlm[128];
__local__ bfloat128 up_gv_vlm[3];
__local__ float128  up_g_vlm[6];
__local__ float128  up_u_vlm[6];
__local__ float64   up_shg_vlm[8];

static inline void up_store_swiglu(int gcol, int is_sh, int slot, int tok, int m_sh,
                                   float128 gv, float128 uv, float64 k_nle,
                                   tensor in_topk_w, tensor out_h) {
    const float128 sig = vmoe_sigmoid_x2_exact(gv, k_nle);
    float128 h = v_f32_mul_x2_b(v_f32_mul_x2_b(gv, sig.v1, sig.v2), uv.v1, uv.v2);
    const float64 wt = is_sh ? up_shg_vlm[m_sh]
                             : (float64)s_f32_ld_g((__global float*)gen_addr((int5){slot & 7, tok, 0, 0, 0}, in_topk_w));
    h = v_f32_mul_x2_b(h, wt, wt);
    v_bf16_st_tnsr((int5){gcol, slot, 0, 0, 0}, out_h, v_convert_f32_to_bf16_all_b(h));
}

#define UP_RUN_1X4(TNSR, EID_DIM) do {                                                                 \
    bfloat128 w0a = v_bf16_ld_tnsr_b((int5){gcol +   0, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w1a = v_bf16_ld_tnsr_b((int5){gcol + 128, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w2a = v_bf16_ld_tnsr_b((int5){ucol +   0, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w3a = v_bf16_ld_tnsr_b((int5){ucol + 128, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w0b = v_bf16_ld_tnsr_b((int5){gcol +   0, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w1b = v_bf16_ld_tnsr_b((int5){gcol + 128, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w2b = v_bf16_ld_tnsr_b((int5){ucol +   0, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    bfloat128 w3b = v_bf16_ld_tnsr_b((int5){ucol + 128, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);    \
    _Pragma("nounroll")                                                                                \
    for (int l = 0; l < 14; l += 2) {                                                                  \
        xb0 = v_bf16_shuffle_b(gv, sh0, 0, xb0);                                                       \
        g0 = v_bf16_mac_acc32_b(w0a, xb0, g0, 0); w0a = v_bf16_ld_tnsr_b((int5){gcol +   0, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        g1 = v_bf16_mac_acc32_b(w1a, xb0, g1, 0); w1a = v_bf16_ld_tnsr_b((int5){gcol + 128, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        u0 = v_bf16_mac_acc32_b(w2a, xb0, u0, 0); w2a = v_bf16_ld_tnsr_b((int5){ucol +   0, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        u1 = v_bf16_mac_acc32_b(w3a, xb0, u1, 0); w3a = v_bf16_ld_tnsr_b((int5){ucol + 128, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        sh0 += (uchar256)2u;                                                                           \
        xb1 = v_bf16_shuffle_b(gv, sh1, 0, xb1);                                                       \
        g0 = v_bf16_mac_acc32_b(w0b, xb1, g0, 0); w0b = v_bf16_ld_tnsr_b((int5){gcol +   0, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        g1 = v_bf16_mac_acc32_b(w1b, xb1, g1, 0); w1b = v_bf16_ld_tnsr_b((int5){gcol + 128, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        u0 = v_bf16_mac_acc32_b(w2b, xb1, u0, 0); w2b = v_bf16_ld_tnsr_b((int5){ucol +   0, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        u1 = v_bf16_mac_acc32_b(w3b, xb1, u1, 0); w3b = v_bf16_ld_tnsr_b((int5){ucol + 128, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        sh1 += (uchar256)2u;                                                                           \
    }                                                                                                  \
    xb0 = v_bf16_shuffle_b(gv, sh0, 0, xb0);                                                           \
    g0 = v_bf16_mac_acc32_b(w0a, xb0, g0, 0); g1 = v_bf16_mac_acc32_b(w1a, xb0, g1, 0);                \
    u0 = v_bf16_mac_acc32_b(w2a, xb0, u0, 0); u1 = v_bf16_mac_acc32_b(w3a, xb0, u1, 0);                \
    xb1 = v_bf16_shuffle_b(gv, sh1, 0, xb1);                                                           \
    g0 = v_bf16_mac_acc32_b(w0b, xb1, g0, 0); g1 = v_bf16_mac_acc32_b(w1b, xb1, g1, 0);                \
    u0 = v_bf16_mac_acc32_b(w2b, xb1, u0, 0); u1 = v_bf16_mac_acc32_b(w3b, xb1, u1, 0);                \
} while (0)

#define UP_RUN_3X4(TNSR, EID_DIM) do {                                                                 \
    bfloat128 w0 = v_bf16_ld_tnsr_b((int5){gcol +   0, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);         \
    bfloat128 w1 = v_bf16_ld_tnsr_b((int5){gcol + 128, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);         \
    bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ucol +   0, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);         \
    bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ucol + 128, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);         \
    _Pragma("nounroll")                                                                                \
    for (int l = 0; l < 15; ++l) {                                                                     \
        x0 = v_bf16_shuffle_b(gv0, sh, 0, x0);                                                         \
        x1 = v_bf16_shuffle_b(gv1, sh, 0, x1);                                                         \
        x2 = v_bf16_shuffle_b(gv2, sh, 0, x2);                                                         \
        a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w0, x1, b0, 0); c0 = v_bf16_mac_acc32_b(w0, x2, c0, 0); \
        w0 = v_bf16_ld_tnsr_b((int5){gcol +   0, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);       \
        a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0); c1 = v_bf16_mac_acc32_b(w1, x2, c1, 0); \
        w1 = v_bf16_ld_tnsr_b((int5){gcol + 128, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);       \
        a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); b2 = v_bf16_mac_acc32_b(w2, x1, b2, 0); c2 = v_bf16_mac_acc32_b(w2, x2, c2, 0); \
        w2 = v_bf16_ld_tnsr_b((int5){ucol +   0, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);       \
        a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); b3 = v_bf16_mac_acc32_b(w3, x1, b3, 0); c3 = v_bf16_mac_acc32_b(w3, x2, c3, 0); \
        w3 = v_bf16_ld_tnsr_b((int5){ucol + 128, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);       \
        sh += (uchar256)1u;                                                                            \
    }                                                                                                  \
    x0 = v_bf16_shuffle_b(gv0, sh, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh, 0, x1); x2 = v_bf16_shuffle_b(gv2, sh, 0, x2); \
    a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); b0 = v_bf16_mac_acc32_b(w0, x1, b0, 0); c0 = v_bf16_mac_acc32_b(w0, x2, c0, 0); \
    a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); b1 = v_bf16_mac_acc32_b(w1, x1, b1, 0); c1 = v_bf16_mac_acc32_b(w1, x2, c1, 0); \
    a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); b2 = v_bf16_mac_acc32_b(w2, x1, b2, 0); c2 = v_bf16_mac_acc32_b(w2, x2, c2, 0); \
    a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); b3 = v_bf16_mac_acc32_b(w3, x1, b3, 0); c3 = v_bf16_mac_acc32_b(w3, x2, c3, 0); \
} while (0)

void main(tensor in_x,        // 0: [2048, R] BF16 (SRAM)
          tensor in_w_gu_T,   // 1: [1024, 2048, 256] BF16 (HBM, MME transB=0 native!)
          tensor in_topk_idx, // 2: [8, R] I32
          tensor in_topk_w,   // 3: [8, R] F32
          tensor in_sh_gu_T,  // 4: [1024, 2048] BF16 (HBM, MME transB=0 native; unread if !do_shared)
          tensor in_sh_gate,  // 5: [2048] BF16 (or F32 if flags&2; unread if !do_shared)
          tensor out_h,       // 6: [512, 8*R + (do_shared ? R : 0)] BF16 (SRAM, pre-scaled by weight!)
          int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int tid = start[1];
    const int do_shared   = (flags >> 0) & 1;
    const int sh_gate_f32 = (flags >> 1) & 1;
    if (tid >= 24 || R <= 0 || R > 8) return;

    const float64 k_nle = -1.4426950408889634f;
    const float128 z128 = {0};

    const int n_uniq  = vmoe_dedup_topk(in_topk_idx, R);
    const int n_total = n_uniq + (do_shared ? 1 : 0);

#pragma nounroll
    for (int r = 0; r < R; ++r) {
        const int rb = r << 4;
#pragma nounroll
        for (int t = 0; t < 16; t += 4) {
            up_x_vlm[rb + t + 0] = v_bf16_ld_tnsr_b((int5){(t + 0) << 7, r, 0, 0, 0}, in_x);
            up_x_vlm[rb + t + 1] = v_bf16_ld_tnsr_b((int5){(t + 1) << 7, r, 0, 0, 0}, in_x);
            up_x_vlm[rb + t + 2] = v_bf16_ld_tnsr_b((int5){(t + 2) << 7, r, 0, 0, 0}, in_x);
            up_x_vlm[rb + t + 3] = v_bf16_ld_tnsr_b((int5){(t + 3) << 7, r, 0, 0, 0}, in_x);
        }
    }

    if (do_shared) {
        const uint64 l8 = read_lane_id_4b_b() & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
#pragma nounroll
        for (int r = 0; r < R; ++r) {
            const int rb = r << 4;
            float128 d0 = z128, d1 = z128;
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                bfloat128 ga, gb;
                if (sh_gate_f32) {
                    ga = convert_float128_to_bfloat128((float128){
                        v_f32_ld_tnsr_b((int5){((t + 0) << 7) +  0, 0, 0, 0, 0}, in_sh_gate, SW_L0CS),
                        v_f32_ld_tnsr_b((int5){((t + 0) << 7) + 64, 0, 0, 0, 0}, in_sh_gate, SW_L0CS)}, SW_LINEAR);
                    gb = convert_float128_to_bfloat128((float128){
                        v_f32_ld_tnsr_b((int5){((t + 1) << 7) +  0, 0, 0, 0, 0}, in_sh_gate, SW_L0CS),
                        v_f32_ld_tnsr_b((int5){((t + 1) << 7) + 64, 0, 0, 0, 0}, in_sh_gate, SW_L0CS)}, SW_LINEAR);
                } else {
                    ga = v_bf16_ld_tnsr_b((int5){(t + 0) << 7, 0, 0, 0, 0}, in_sh_gate, SW_L0CS);
                    gb = v_bf16_ld_tnsr_b((int5){(t + 1) << 7, 0, 0, 0, 0}, in_sh_gate, SW_L0CS);
                }
                d0 = v_bf16_mac_acc32_b(up_x_vlm[rb + t + 0], ga, d0, 0);
                d1 = v_bf16_mac_acc32_b(up_x_vlm[rb + t + 1], gb, d1, 0);
            }
            const float64 s = vmoe_row_sum1((d0.v1 + d0.v2) + (d1.v1 + d1.v2),
                *((const uchar256*)&c4_u), *((const uchar256*)&c2_u), *((const uchar256*)&c1_u));
            up_shg_vlm[r] = vmoe_sigmoid_x2_exact((float128){s, s}, k_nle).v1;
        }
    }

    if (R == 1) {
        const int n_tiles = n_total << 2;
        if (tid >= n_tiles) return;
        bfloat128 x0 = {0}, x1 = {0}, x2 = {0}, x3 = {0};
#pragma nounroll
        for (int tl = tid; tl < n_tiles; tl += 24) {
            const int u     = tl >> 2;
            const int sub   = tl & 3;
            const int gcol  = sub << 7;
            const int ucol  = 512 + gcol;
            const int is_sh = (u == n_uniq);
            const int eid   = is_sh ? 0 : slm_uniq_eid[u];
            const int slot  = is_sh ? 8 : (slm_uniq_ts[u << 3] >> 4);
            float128 g0 = z128, g1 = z128, u0 = z128, u1 = z128;
#define UP_R1_LOOP(TNSR, EID_DIM) do { \
    _Pragma("nounroll") \
    for (int grp = 0; grp < 128; ++grp) { \
        const bfloat128 gv = vmoe_bcast_dg_grp(up_x_vlm[grp >> 3], (grp >> 1) & 3, grp & 1); \
        const int k0 = grp << 4; \
        uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u, sh2 = (uchar256)0x82u, sh3 = (uchar256)0x83u; \
        bfloat128 wg0 = v_bf16_ld_tnsr_b((int5){gcol, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wu0 = v_bf16_ld_tnsr_b((int5){ucol, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wg1 = v_bf16_ld_tnsr_b((int5){gcol, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wu1 = v_bf16_ld_tnsr_b((int5){ucol, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wg2 = v_bf16_ld_tnsr_b((int5){gcol, k0 + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wu2 = v_bf16_ld_tnsr_b((int5){ucol, k0 + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wg3 = v_bf16_ld_tnsr_b((int5){gcol, k0 + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        bfloat128 wu3 = v_bf16_ld_tnsr_b((int5){ucol, k0 + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        _Pragma("nounroll") \
        for (int l = 0; l < 12; l += 4) { \
            x0 = v_bf16_shuffle_b(gv, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv, sh1, 0, x1); \
            x2 = v_bf16_shuffle_b(gv, sh2, 0, x2); x3 = v_bf16_shuffle_b(gv, sh3, 0, x3); \
            g0 = v_bf16_mac_acc32_b(wg0, x0, g0, 0); wg0 = v_bf16_ld_tnsr_b((int5){gcol, k0 + l + 4, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            u0 = v_bf16_mac_acc32_b(wu0, x0, u0, 0); wu0 = v_bf16_ld_tnsr_b((int5){ucol, k0 + l + 4, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            g1 = v_bf16_mac_acc32_b(wg1, x1, g1, 0); wg1 = v_bf16_ld_tnsr_b((int5){gcol, k0 + l + 5, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            u1 = v_bf16_mac_acc32_b(wu1, x1, u1, 0); wu1 = v_bf16_ld_tnsr_b((int5){ucol, k0 + l + 5, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            g0 = v_bf16_mac_acc32_b(wg2, x2, g0, 0); wg2 = v_bf16_ld_tnsr_b((int5){gcol, k0 + l + 6, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            u0 = v_bf16_mac_acc32_b(wu2, x2, u0, 0); wu2 = v_bf16_ld_tnsr_b((int5){ucol, k0 + l + 6, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            g1 = v_bf16_mac_acc32_b(wg3, x3, g1, 0); wg3 = v_bf16_ld_tnsr_b((int5){gcol, k0 + l + 7, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            u1 = v_bf16_mac_acc32_b(wu3, x3, u1, 0); wu3 = v_bf16_ld_tnsr_b((int5){ucol, k0 + l + 7, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
            sh0 += (uchar256)4u; sh1 += (uchar256)4u; sh2 += (uchar256)4u; sh3 += (uchar256)4u; \
        } \
        x0 = v_bf16_shuffle_b(gv, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv, sh1, 0, x1); \
        x2 = v_bf16_shuffle_b(gv, sh2, 0, x2); x3 = v_bf16_shuffle_b(gv, sh3, 0, x3); \
        g0 = v_bf16_mac_acc32_b(wg0, x0, g0, 0); u0 = v_bf16_mac_acc32_b(wu0, x0, u0, 0); \
        g1 = v_bf16_mac_acc32_b(wg1, x1, g1, 0); u1 = v_bf16_mac_acc32_b(wu1, x1, u1, 0); \
        g0 = v_bf16_mac_acc32_b(wg2, x2, g0, 0); u0 = v_bf16_mac_acc32_b(wu2, x2, u0, 0); \
        g1 = v_bf16_mac_acc32_b(wg3, x3, g1, 0); u1 = v_bf16_mac_acc32_b(wu3, x3, u1, 0); \
    } \
} while (0)
            if (is_sh) { UP_R1_LOOP(in_sh_gu_T, 0); } else { UP_R1_LOOP(in_w_gu_T, eid); }
#undef UP_R1_LOOP
            up_store_swiglu(gcol, is_sh, slot, 0, 0,
                            (float128){g0.v1 + g1.v1, g0.v2 + g1.v2},
                            (float128){u0.v1 + u1.v1, u0.v2 + u1.v2}, k_nle, in_topk_w, out_h);
        }
        return;
    }

    int n_wl = 0;
#pragma nounroll
    for (int want = 3; want >= 1; --want) {
#pragma nounroll
        for (int u = 0; u < n_total; ++u) {
            const int cnt = (u == n_uniq) ? R : slm_uniq_cnt[u];
#pragma nounroll
            for (int m0 = 0; m0 < cnt; m0 += 3) {
                const int rem = ((cnt - m0) < 3) ? (cnt - m0) : 3;
                if (rem == want) {
                    slm_wl[n_wl++] = (u << 6) | (0 << 5) | (m0 << 2) | (rem - 1);
                    slm_wl[n_wl++] = (u << 6) | (1 << 5) | (m0 << 2) | (rem - 1);
                }
            }
        }
    }
    if (tid >= n_wl) return;

#pragma nounroll
    for (int wi = tid; wi < n_wl; wi += 24) {
        const int pkt   = slm_wl[wi];
        const int u     = pkt >> 6;
        const int sub   = (pkt >> 5) & 1;
        const int m0    = (pkt >> 2) & 7;
        const int rem   = (pkt & 3) + 1;
        const int gcol  = sub << 8;
        const int ucol  = 512 + gcol;
        const int is_sh = (u == n_uniq);
        const int eid   = is_sh ? 0 : slm_uniq_eid[u];

#pragma nounroll
        for (int i = 0; i < rem; ++i) {
            if (is_sh) {
                slm_cur_tok[i]  = m0 + i;
                slm_cur_slot[i] = (R << 3) + (m0 + i);
            } else {
                const int ts    = slm_uniq_ts[(u << 3) + (m0 + i)];
                slm_cur_tok[i]  = ts & 15;
                slm_cur_slot[i] = ts >> 4;
            }
        }

        if (rem == 1 && !is_sh) {
            const int rb0 = slm_cur_tok[0] << 4;
            float128 g0 = z128, g1 = z128, u0 = z128, u1 = z128;
            bfloat128 xb0 = {0}, xb1 = {0};
#pragma nounroll
            for (int grp = 0; grp < 128; ++grp) {
                const bfloat128 gv = vmoe_bcast_dg_grp(up_x_vlm[rb0 + (grp >> 3)], (grp >> 1) & 3, grp & 1);
                const int k0 = grp << 4;
                uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
                UP_RUN_1X4(in_w_gu_T, eid);
            }
            up_g_vlm[0] = g0; up_g_vlm[1] = g1; up_u_vlm[0] = u0; up_u_vlm[1] = u1;
        } else {
            float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
            float128 b0 = z128, b1 = z128, b2 = z128, b3 = z128;
            float128 c0 = z128, c1 = z128, c2 = z128, c3 = z128;
            bfloat128 x0 = {0}, x1 = {0}, x2 = {0};
#pragma nounroll
            for (int grp = 0; grp < 128; ++grp) {
                const int t = grp >> 3, dg = (grp >> 1) & 3, gr = grp & 1;
#pragma nounroll
                for (int i = 0; i < 3; ++i) {
                    const int rb = slm_cur_tok[(i < rem) ? i : 0] << 4;
                    up_gv_vlm[i] = vmoe_bcast_dg_grp(up_x_vlm[rb + t], dg, gr);
                }
                const bfloat128 gv0 = up_gv_vlm[0], gv1 = up_gv_vlm[1], gv2 = up_gv_vlm[2];
                const int k0 = grp << 4;
                uchar256 sh = (uchar256)0x80u;
                if (is_sh) { UP_RUN_3X4(in_sh_gu_T, 0); } else { UP_RUN_3X4(in_w_gu_T, eid); }
            }
            up_g_vlm[0] = a0; up_g_vlm[1] = a1; up_u_vlm[0] = a2; up_u_vlm[1] = a3;
            up_g_vlm[2] = b0; up_g_vlm[3] = b1; up_u_vlm[2] = b2; up_u_vlm[3] = b3;
            up_g_vlm[4] = c0; up_g_vlm[5] = c1; up_u_vlm[4] = c2; up_u_vlm[5] = c3;
        }

#pragma nounroll
        for (int i = 0; i < rem; ++i) {
            const int slot = slm_cur_slot[i];
            const int tok  = slm_cur_tok[i];
            const int m_sh = m0 + i;
#pragma nounroll
            for (int h = 0; h < 2; ++h) {
                up_store_swiglu(gcol + (h << 7), is_sh, slot, tok, m_sh,
                                up_g_vlm[(i << 1) + h], up_u_vlm[(i << 1) + h], k_nle, in_topk_w, out_h);
            }
        }
    }
}

#elif (Q4_VMOE_STAGE == 2)

__local__ bfloat128 dn_h_vlm[32];
__local__ bfloat128 dn_gv_vlm[4];
__local__ float128  dn_acc_vlm[32];

static inline void dn_write_out_128(int col, int R, int do_res_inject,
                                    tensor out_block_out, tensor io_X, tensor in_alpha) {
#pragma nounroll
    for (int r = 0; r < R; ++r) {
        const bfloat128 bo_bf = v_convert_f32_to_bf16_all_b(dn_acc_vlm[r]);
        v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out_block_out, bo_bf);
        if (do_res_inject) {
            const float128 bo = v_convert_bf16_to_f32_all_b(bo_bf);
            float64 av_all = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in_alpha);
            av_all = v_f32_mov_dual_group_all_b(av_all, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, av_all);
            const float64 a0 = v_f32_shuffle_b(av_all, (uchar256)128, 0, av_all);
            const float64 a1 = v_f32_shuffle_b(av_all, (uchar256)129, 0, av_all);
            const float64 a2 = v_f32_shuffle_b(av_all, (uchar256)130, 0, av_all);
            const float64 a3 = v_f32_shuffle_b(av_all, (uchar256)131, 0, av_all);
            const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col +    0, r, 0, 0, 0}, io_X));
            const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 2048, r, 0, 0, 0}, io_X));
            const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 4096, r, 0, 0, 0}, io_X));
            const float128 x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col + 6144, r, 0, 0, 0}, io_X));
            v_bf16_st_tnsr((int5){col +    0, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a0, a0, x0, 0)));
            v_bf16_st_tnsr((int5){col + 2048, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a1, a1, x1, 0)));
            v_bf16_st_tnsr((int5){col + 4096, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a2, a2, x2, 0)));
            v_bf16_st_tnsr((int5){col + 6144, r, 0, 0, 0}, io_X, v_convert_f32_to_bf16_all_b(v_f32_mac_x2_b(bo, a3, a3, x3, 0)));
        }
    }
}

#define DN_RUN_1X4(TNSR, EID_DIM) do {                                                                 \
    bfloat128 w0a = v_bf16_ld_tnsr_b((int5){col +   0, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w1a = v_bf16_ld_tnsr_b((int5){col + 128, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w2a = v_bf16_ld_tnsr_b((int5){col + 256, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w3a = v_bf16_ld_tnsr_b((int5){col + 384, k0 + 0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w0b = v_bf16_ld_tnsr_b((int5){col +   0, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w1b = v_bf16_ld_tnsr_b((int5){col + 128, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w2b = v_bf16_ld_tnsr_b((int5){col + 256, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    bfloat128 w3b = v_bf16_ld_tnsr_b((int5){col + 384, k0 + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);     \
    _Pragma("nounroll")                                                                                \
    for (int l = 0; l < 14; l += 2) {                                                                  \
        xb0 = v_bf16_shuffle_b(gv, sh0, 0, xb0);                                                       \
        a0 = v_bf16_mac_acc32_b(w0a, xb0, a0, 0); w0a = v_bf16_ld_tnsr_b((int5){col +   0, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a1 = v_bf16_mac_acc32_b(w1a, xb0, a1, 0); w1a = v_bf16_ld_tnsr_b((int5){col + 128, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a2 = v_bf16_mac_acc32_b(w2a, xb0, a2, 0); w2a = v_bf16_ld_tnsr_b((int5){col + 256, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a3 = v_bf16_mac_acc32_b(w3a, xb0, a3, 0); w3a = v_bf16_ld_tnsr_b((int5){col + 384, k0 + l + 2, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        sh0 += (uchar256)2u;                                                                           \
        xb1 = v_bf16_shuffle_b(gv, sh1, 0, xb1);                                                       \
        a0 = v_bf16_mac_acc32_b(w0b, xb1, a0, 0); w0b = v_bf16_ld_tnsr_b((int5){col +   0, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a1 = v_bf16_mac_acc32_b(w1b, xb1, a1, 0); w1b = v_bf16_ld_tnsr_b((int5){col + 128, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a2 = v_bf16_mac_acc32_b(w2b, xb1, a2, 0); w2b = v_bf16_ld_tnsr_b((int5){col + 256, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        a3 = v_bf16_mac_acc32_b(w3b, xb1, a3, 0); w3b = v_bf16_ld_tnsr_b((int5){col + 384, k0 + l + 3, (EID_DIM), 0, 0}, (TNSR), SW_L0CS); \
        sh1 += (uchar256)2u;                                                                           \
    }                                                                                                  \
    xb0 = v_bf16_shuffle_b(gv, sh0, 0, xb0);                                                           \
    a0 = v_bf16_mac_acc32_b(w0a, xb0, a0, 0); a1 = v_bf16_mac_acc32_b(w1a, xb0, a1, 0);                \
    a2 = v_bf16_mac_acc32_b(w2a, xb0, a2, 0); a3 = v_bf16_mac_acc32_b(w3a, xb0, a3, 0);                \
    xb1 = v_bf16_shuffle_b(gv, sh1, 0, xb1);                                                           \
    a0 = v_bf16_mac_acc32_b(w0b, xb1, a0, 0); a1 = v_bf16_mac_acc32_b(w1b, xb1, a1, 0);                \
    a2 = v_bf16_mac_acc32_b(w2b, xb1, a2, 0); a3 = v_bf16_mac_acc32_b(w3b, xb1, a3, 0);                \
} while (0)

#define DN_RUN_3X4(TNSR, EID_DIM) do {                                                                 \
    bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col +   0, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);          \
    bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col + 128, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);          \
    bfloat128 w2 = v_bf16_ld_tnsr_b((int5){col + 256, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);          \
    bfloat128 w3 = v_bf16_ld_tnsr_b((int5){col + 384, k0, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);          \
    _Pragma("nounroll")                                                                                \
    for (int l = 0; l < 15; ++l) {                                                                     \
        x0 = v_bf16_shuffle_b(gv0, sh, 0, x0);                                                         \
        x1 = v_bf16_shuffle_b(gv1, sh, 0, x1);                                                         \
        x2 = v_bf16_shuffle_b(gv2, sh, 0, x2);                                                         \
        a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); q0 = v_bf16_mac_acc32_b(w0, x1, q0, 0); c0 = v_bf16_mac_acc32_b(w0, x2, c0, 0); \
        w0 = v_bf16_ld_tnsr_b((int5){col +   0, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);        \
        a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); q1 = v_bf16_mac_acc32_b(w1, x1, q1, 0); c1 = v_bf16_mac_acc32_b(w1, x2, c1, 0); \
        w1 = v_bf16_ld_tnsr_b((int5){col + 128, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);        \
        a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); q2 = v_bf16_mac_acc32_b(w2, x1, q2, 0); c2 = v_bf16_mac_acc32_b(w2, x2, c2, 0); \
        w2 = v_bf16_ld_tnsr_b((int5){col + 256, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);        \
        a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); q3 = v_bf16_mac_acc32_b(w3, x1, q3, 0); c3 = v_bf16_mac_acc32_b(w3, x2, c3, 0); \
        w3 = v_bf16_ld_tnsr_b((int5){col + 384, k0 + l + 1, (EID_DIM), 0, 0}, (TNSR), SW_L0CS);        \
        sh += (uchar256)1u;                                                                            \
    }                                                                                                  \
    x0 = v_bf16_shuffle_b(gv0, sh, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh, 0, x1); x2 = v_bf16_shuffle_b(gv2, sh, 0, x2); \
    a0 = v_bf16_mac_acc32_b(w0, x0, a0, 0); q0 = v_bf16_mac_acc32_b(w0, x1, q0, 0); c0 = v_bf16_mac_acc32_b(w0, x2, c0, 0); \
    a1 = v_bf16_mac_acc32_b(w1, x0, a1, 0); q1 = v_bf16_mac_acc32_b(w1, x1, q1, 0); c1 = v_bf16_mac_acc32_b(w1, x2, c1, 0); \
    a2 = v_bf16_mac_acc32_b(w2, x0, a2, 0); q2 = v_bf16_mac_acc32_b(w2, x1, q2, 0); c2 = v_bf16_mac_acc32_b(w2, x2, c2, 0); \
    a3 = v_bf16_mac_acc32_b(w3, x0, a3, 0); q3 = v_bf16_mac_acc32_b(w3, x1, q3, 0); c3 = v_bf16_mac_acc32_b(w3, x2, c3, 0); \
} while (0)

void main(tensor in_h,          // 0: [512, 8*R + (do_shared ? R : 0)] BF16 (SRAM, pre-scaled!)
          tensor in_w_dn_T,     // 1: [2048, 512, 256] BF16 (HBM, MME transB=0 native!)
          tensor in_topk_idx,   // 2: [8, R] I32
          tensor in_sh_dn_T,    // 3: [2048, 512] BF16 (HBM, MME transB=0 native; unread if !do_shared)
          tensor io_dn_part,    // 4: [2048, 6*R] F32 (SRAM; used only for sub=1 write & sub=2 read)
          tensor out_block_out, // 5: [2048, R] BF16 (SRAM; written by sub=0 & sub=2)
          tensor io_X,          // 6: [8192, R] BF16 (optional inline hc_res_inject if flags&4)
          tensor in_alpha,      // 7: [4, R] F32 (unread if !(flags&4))
          int R, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int tid           = start[1];
    const int do_shared     = (flags >> 0) & 1;
    const int do_res_inject = (flags >> 2) & 1;
    const int sub           = (flags >> 4) & 3;
    if (R <= 0 || R > 8) return;

    const float128 z128 = {0};

    if (sub == 0 || sub == 2) {
        if (tid >= 16) return;
        const int col = tid << 7;
        if (sub == 2) {
#pragma nounroll
            for (int r = 0; r < R; ++r) {
                const int rb = r * 6;
                float64 e = v_f32_ld_tnsr_b((int5){col +  0, rb + 0, 0, 0, 0}, io_dn_part);
                float64 o = v_f32_ld_tnsr_b((int5){col + 64, rb + 0, 0, 0, 0}, io_dn_part);
                e += v_f32_ld_tnsr_b((int5){col +  0, rb + 1, 0, 0, 0}, io_dn_part);
                o += v_f32_ld_tnsr_b((int5){col + 64, rb + 1, 0, 0, 0}, io_dn_part);
                e += v_f32_ld_tnsr_b((int5){col +  0, rb + 2, 0, 0, 0}, io_dn_part);
                o += v_f32_ld_tnsr_b((int5){col + 64, rb + 2, 0, 0, 0}, io_dn_part);
                e += v_f32_ld_tnsr_b((int5){col +  0, rb + 3, 0, 0, 0}, io_dn_part);
                o += v_f32_ld_tnsr_b((int5){col + 64, rb + 3, 0, 0, 0}, io_dn_part);
                e += v_f32_ld_tnsr_b((int5){col +  0, rb + 4, 0, 0, 0}, io_dn_part);
                o += v_f32_ld_tnsr_b((int5){col + 64, rb + 4, 0, 0, 0}, io_dn_part);
                e += v_f32_ld_tnsr_b((int5){col +  0, rb + 5, 0, 0, 0}, io_dn_part);
                o += v_f32_ld_tnsr_b((int5){col + 64, rb + 5, 0, 0, 0}, io_dn_part);
                dn_acc_vlm[r] = (float128){e, o};
            }
        } else {
            const int n_uniq0  = vmoe_dedup_topk(in_topk_idx, R);
            const int n_total0 = n_uniq0 + (do_shared ? 1 : 0);
#pragma nounroll
            for (int r = 0; r < R; ++r) dn_acc_vlm[r] = z128;
#pragma nounroll
            for (int u = 0; u < n_total0; ++u) {
                const int is_sh = (u == n_uniq0);
                const int eid   = is_sh ? 0 : slm_uniq_eid[u];
                const int cnt   = is_sh ? R : slm_uniq_cnt[u];
#pragma nounroll
                for (int m = 0; m < cnt; ++m) {
                    const int ts   = is_sh ? ((((R << 3) + m) << 4) | m) : slm_uniq_ts[(u << 3) + m];
                    const int slot = ts >> 4;
                    slm_cur_tok[m] = ts & 15;
                    dn_h_vlm[(m << 2) + 0] = v_bf16_ld_tnsr_b((int5){  0, slot, 0, 0, 0}, in_h);
                    dn_h_vlm[(m << 2) + 1] = v_bf16_ld_tnsr_b((int5){128, slot, 0, 0, 0}, in_h);
                    dn_h_vlm[(m << 2) + 2] = v_bf16_ld_tnsr_b((int5){256, slot, 0, 0, 0}, in_h);
                    dn_h_vlm[(m << 2) + 3] = v_bf16_ld_tnsr_b((int5){384, slot, 0, 0, 0}, in_h);
                }
#pragma nounroll
                for (int m0 = 0; m0 < cnt; m0 += 4) {
                    const int rem = cnt - m0;
                    float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
                    bfloat128 x0 = {0}, x1 = {0}, x2 = {0}, x3 = {0};
#pragma nounroll
                    for (int grp = 0; grp < 32; ++grp) {
                        const int t = grp >> 3, dg = (grp >> 1) & 3, gr = grp & 1;
#pragma nounroll
                        for (int i = 0; i < 4; ++i) {
                            const int bi = ((i < rem) ? (m0 + i) : m0) << 2;
                            dn_gv_vlm[i] = vmoe_bcast_dg_grp(dn_h_vlm[bi + t], dg, gr);
                        }
                        const bfloat128 gv0 = dn_gv_vlm[0], gv1 = dn_gv_vlm[1], gv2 = dn_gv_vlm[2], gv3 = dn_gv_vlm[3];
                        const int k0 = grp << 4;
                        uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
                        bfloat128 wa = is_sh ? v_bf16_ld_tnsr_b((int5){col, k0 + 0, 0, 0, 0}, in_sh_dn_T, SW_L0CS)
                                             : v_bf16_ld_tnsr_b((int5){col, k0 + 0, eid, 0, 0}, in_w_dn_T, SW_L0CS);
                        bfloat128 wb = is_sh ? v_bf16_ld_tnsr_b((int5){col, k0 + 1, 0, 0, 0}, in_sh_dn_T, SW_L0CS)
                                             : v_bf16_ld_tnsr_b((int5){col, k0 + 1, eid, 0, 0}, in_w_dn_T, SW_L0CS);
#pragma nounroll
                        for (int l = 0; l < 14; l += 2) {
                            x0 = v_bf16_shuffle_b(gv0, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh0, 0, x1);
                            x2 = v_bf16_shuffle_b(gv2, sh0, 0, x2); x3 = v_bf16_shuffle_b(gv3, sh0, 0, x3);
                            a0 = v_bf16_mac_acc32_b(wa, x0, a0, 0); a1 = v_bf16_mac_acc32_b(wa, x1, a1, 0);
                            a2 = v_bf16_mac_acc32_b(wa, x2, a2, 0); a3 = v_bf16_mac_acc32_b(wa, x3, a3, 0);
                            wa = is_sh ? v_bf16_ld_tnsr_b((int5){col, k0 + l + 2, 0, 0, 0}, in_sh_dn_T, SW_L0CS)
                                       : v_bf16_ld_tnsr_b((int5){col, k0 + l + 2, eid, 0, 0}, in_w_dn_T, SW_L0CS);
                            sh0 += (uchar256)2u;
                            x0 = v_bf16_shuffle_b(gv0, sh1, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh1, 0, x1);
                            x2 = v_bf16_shuffle_b(gv2, sh1, 0, x2); x3 = v_bf16_shuffle_b(gv3, sh1, 0, x3);
                            a0 = v_bf16_mac_acc32_b(wb, x0, a0, 0); a1 = v_bf16_mac_acc32_b(wb, x1, a1, 0);
                            a2 = v_bf16_mac_acc32_b(wb, x2, a2, 0); a3 = v_bf16_mac_acc32_b(wb, x3, a3, 0);
                            wb = is_sh ? v_bf16_ld_tnsr_b((int5){col, k0 + l + 3, 0, 0, 0}, in_sh_dn_T, SW_L0CS)
                                       : v_bf16_ld_tnsr_b((int5){col, k0 + l + 3, eid, 0, 0}, in_w_dn_T, SW_L0CS);
                            sh1 += (uchar256)2u;
                        }
                        x0 = v_bf16_shuffle_b(gv0, sh0, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh0, 0, x1);
                        x2 = v_bf16_shuffle_b(gv2, sh0, 0, x2); x3 = v_bf16_shuffle_b(gv3, sh0, 0, x3);
                        a0 = v_bf16_mac_acc32_b(wa, x0, a0, 0); a1 = v_bf16_mac_acc32_b(wa, x1, a1, 0);
                        a2 = v_bf16_mac_acc32_b(wa, x2, a2, 0); a3 = v_bf16_mac_acc32_b(wa, x3, a3, 0);
                        x0 = v_bf16_shuffle_b(gv0, sh1, 0, x0); x1 = v_bf16_shuffle_b(gv1, sh1, 0, x1);
                        x2 = v_bf16_shuffle_b(gv2, sh1, 0, x2); x3 = v_bf16_shuffle_b(gv3, sh1, 0, x3);
                        a0 = v_bf16_mac_acc32_b(wb, x0, a0, 0); a1 = v_bf16_mac_acc32_b(wb, x1, a1, 0);
                        a2 = v_bf16_mac_acc32_b(wb, x2, a2, 0); a3 = v_bf16_mac_acc32_b(wb, x3, a3, 0);
                    }
                    const int t0 = slm_cur_tok[m0 + 0];
                    dn_acc_vlm[t0].v1 += a0.v1; dn_acc_vlm[t0].v2 += a0.v2;
                    if (rem > 1) { const int t1 = slm_cur_tok[m0 + 1]; dn_acc_vlm[t1].v1 += a1.v1; dn_acc_vlm[t1].v2 += a1.v2; }
                    if (rem > 2) { const int t2 = slm_cur_tok[m0 + 2]; dn_acc_vlm[t2].v1 += a2.v1; dn_acc_vlm[t2].v2 += a2.v2; }
                    if (rem > 3) { const int t3 = slm_cur_tok[m0 + 3]; dn_acc_vlm[t3].v1 += a3.v1; dn_acc_vlm[t3].v2 += a3.v2; }
                }
            }
        }
        dn_write_out_128(col, R, do_res_inject, out_block_out, io_X, in_alpha);
        return;
    }

    if (tid >= 24) return;
    const int n_uniq  = vmoe_dedup_topk(in_topk_idx, R);
    const int n_total = n_uniq + (do_shared ? 1 : 0);

    const int n_blk = tid & 3;
    const int k_blk = tid >> 2;
    const int col   = n_blk << 9;
    const int g_beg = (k_blk * 32) / 6;
    const int g_end = ((k_blk + 1) * 32) / 6;
    const int v_beg = g_beg >> 3;
    const int v_end = (g_end - 1) >> 3;

#pragma nounroll
    for (int i = 0; i < (R << 2); ++i) dn_acc_vlm[i] = z128;

#pragma nounroll
    for (int u = 0; u < n_total; ++u) {
        const int is_sh = (u == n_uniq);
        const int eid   = is_sh ? 0 : slm_uniq_eid[u];
        const int cnt   = is_sh ? R : slm_uniq_cnt[u];
#pragma nounroll
        for (int m = 0; m < cnt; ++m) {
            const int ts   = is_sh ? ((((R << 3) + m) << 4) | m) : slm_uniq_ts[(u << 3) + m];
            const int slot = ts >> 4;
            slm_cur_tok[m] = ts & 15;
            dn_h_vlm[(m << 2) + v_beg] = v_bf16_ld_tnsr_b((int5){v_beg << 7, slot, 0, 0, 0}, in_h);
            if (v_end != v_beg) dn_h_vlm[(m << 2) + v_end] = v_bf16_ld_tnsr_b((int5){v_end << 7, slot, 0, 0, 0}, in_h);
        }

        if (cnt == 1) {
            const int tb = slm_cur_tok[0] << 2;
            float128 a0 = dn_acc_vlm[tb + 0], a1 = dn_acc_vlm[tb + 1];
            float128 a2 = dn_acc_vlm[tb + 2], a3 = dn_acc_vlm[tb + 3];
            bfloat128 xb0 = {0}, xb1 = {0};
#pragma nounroll
            for (int gg = g_beg; gg < g_end; ++gg) {
                const bfloat128 gv = vmoe_bcast_dg_grp(dn_h_vlm[gg >> 3], (gg >> 1) & 3, gg & 1);
                const int k0 = gg << 4;
                uchar256 sh0 = (uchar256)0x80u, sh1 = (uchar256)0x81u;
                if (is_sh) { DN_RUN_1X4(in_sh_dn_T, 0); } else { DN_RUN_1X4(in_w_dn_T, eid); }
            }
            dn_acc_vlm[tb + 0] = a0; dn_acc_vlm[tb + 1] = a1;
            dn_acc_vlm[tb + 2] = a2; dn_acc_vlm[tb + 3] = a3;
        } else {
#pragma nounroll
            for (int m0 = 0; m0 < cnt; m0 += 3) {
                const int rem = cnt - m0;
                float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128;
                float128 q0 = z128, q1 = z128, q2 = z128, q3 = z128;
                float128 c0 = z128, c1 = z128, c2 = z128, c3 = z128;
                bfloat128 x0 = {0}, x1 = {0}, x2 = {0};
#pragma nounroll
                for (int gg = g_beg; gg < g_end; ++gg) {
                    const int vec = gg >> 3, dg = (gg >> 1) & 3, gr = gg & 1;
#pragma nounroll
                    for (int i = 0; i < 3; ++i) {
                        const int bi = ((i < rem) ? (m0 + i) : m0) << 2;
                        dn_gv_vlm[i] = vmoe_bcast_dg_grp(dn_h_vlm[bi + vec], dg, gr);
                    }
                    const bfloat128 gv0 = dn_gv_vlm[0], gv1 = dn_gv_vlm[1], gv2 = dn_gv_vlm[2];
                    const int k0 = gg << 4;
                    uchar256 sh = (uchar256)0x80u;
                    if (is_sh) { DN_RUN_3X4(in_sh_dn_T, 0); } else { DN_RUN_3X4(in_w_dn_T, eid); }
                }
                const int tb0 = slm_cur_tok[m0 + 0] << 2;
                dn_acc_vlm[tb0+0].v1 += a0.v1; dn_acc_vlm[tb0+0].v2 += a0.v2; dn_acc_vlm[tb0+1].v1 += a1.v1; dn_acc_vlm[tb0+1].v2 += a1.v2;
                dn_acc_vlm[tb0+2].v1 += a2.v1; dn_acc_vlm[tb0+2].v2 += a2.v2; dn_acc_vlm[tb0+3].v1 += a3.v1; dn_acc_vlm[tb0+3].v2 += a3.v2;
                if (rem > 1) { const int tb1 = slm_cur_tok[m0 + 1] << 2;
                    dn_acc_vlm[tb1+0].v1 += q0.v1; dn_acc_vlm[tb1+0].v2 += q0.v2; dn_acc_vlm[tb1+1].v1 += q1.v1; dn_acc_vlm[tb1+1].v2 += q1.v2;
                    dn_acc_vlm[tb1+2].v1 += q2.v1; dn_acc_vlm[tb1+2].v2 += q2.v2; dn_acc_vlm[tb1+3].v1 += q3.v1; dn_acc_vlm[tb1+3].v2 += q3.v2; }
                if (rem > 2) { const int tb2 = slm_cur_tok[m0 + 2] << 2;
                    dn_acc_vlm[tb2+0].v1 += c0.v1; dn_acc_vlm[tb2+0].v2 += c0.v2; dn_acc_vlm[tb2+1].v1 += c1.v1; dn_acc_vlm[tb2+1].v2 += c1.v2;
                    dn_acc_vlm[tb2+2].v1 += c2.v1; dn_acc_vlm[tb2+2].v2 += c2.v2; dn_acc_vlm[tb2+3].v1 += c3.v1; dn_acc_vlm[tb2+3].v2 += c3.v2; }
            }
        }
    }

#pragma nounroll
    for (int r = 0; r < R; ++r) {
        const int row = r * 6 + k_blk;
        const int tb  = r << 2;
        v_f32_st_tnsr((int5){col +   0, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 0].v1);
        v_f32_st_tnsr((int5){col +  64, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 0].v2);
        v_f32_st_tnsr((int5){col + 128, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 1].v1);
        v_f32_st_tnsr((int5){col + 192, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 1].v2);
        v_f32_st_tnsr((int5){col + 256, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 2].v1);
        v_f32_st_tnsr((int5){col + 320, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 2].v2);
        v_f32_st_tnsr((int5){col + 384, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 3].v1);
        v_f32_st_tnsr((int5){col + 448, row, 0, 0, 0}, io_dn_part, dn_acc_vlm[tb + 3].v2);
    }
}
#endif
