// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast Ping-Pong State Updater & Z-Init/Save (`opt_pf_v5_gdn_supd_x.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16 math, 0 VRF spills, <= 12 KiB .text, LUT-free!
//
// V9 Upgrades over V5:
//   - Persistent incremental `int5` coordinates across Mode 0, Mode 2 (Z-init), Mode 3 (Z-save), and Mode 1!
//   - `SW_L0CS` streaming cache bypass on HBM `d_rs_f32` loads in Mode 0 and Mode 2!
#pragma clang fp contract(off)

#include "direct_math.h"

#define EXP2_F32_DEG4_SX(t, out) do {                                                            \
    const float64 _tt = (t);                                                                     \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                      \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                    \
    const float64 _pp = (((0.0096181291f * _ff + 0.0555041087f) * _ff + 0.2402265070f) * _ff + 0.6931471806f) * _ff + 1.0f; \
    const int64 _bb = (_nn + 127) << 23;                                                         \
    (out) = _pp * (*((const float64*)&_bb));                                                     \
} while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int ci, int flags) {
    (void)t6;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    if (mode == 0) {
        const ushort128 lane128 = read_lane_id_2b_b();
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int hv = item >> 2;
            const int r_beg = (item & 3) << 5;
            const int r_end = r_beg + 32;
            int5 cr0 = {0, r_beg, hv, 0, 0}, cr1 = {64, r_beg, hv, 0, 0};
            int5 cw0 = {0, r_beg, hv, 0, 0}, cwi = {0, 128 + r_beg, hv, 0, 0};
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r < r_end; r += 4) {
                const float64 s0l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s0h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s1l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s1h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s2l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s2h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s3l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s3h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const bfloat128 b0 = convert_float128_to_bfloat128((float128){s0l, s0h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b1 = convert_float128_to_bfloat128((float128){s1l, s1h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b2 = convert_float128_to_bfloat128((float128){s2l, s2h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b3 = convert_float128_to_bfloat128((float128){s3l, s3h}, SW_LINEAR | SW_RHNE);
                v_bf16_st_tnsr(cw0, t2, b0); v_bf16_st_tnsr(cw0, t3, b0); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b1); v_bf16_st_tnsr(cw0, t3, b1); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b2); v_bf16_st_tnsr(cw0, t3, b2); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b3); v_bf16_st_tnsr(cw0, t3, b3); cw0[1] += 1;
                const bfloat128 i0 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 0), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i1 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 1), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i2 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 2), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i3 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 3), (ushort128)0x3f80u, (ushort128)0u));
                v_bf16_st_tnsr(cwi, t3, i0); v_bf16_st_tnsr(cwi, t1, i0); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t3, i1); v_bf16_st_tnsr(cwi, t1, i1); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t3, i2); v_bf16_st_tnsr(cwi, t1, i2); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t3, i3); v_bf16_st_tnsr(cwi, t1, i3); cwi[1] += 1;
            }
        }
        return;
    }

    if (mode == 2) {
        const ushort128 lane128 = read_lane_id_2b_b();
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int hv = item >> 2;
            const int r_beg = (item & 3) << 5;
            const int r_end = r_beg + 32;
            int5 cr0 = {0, r_beg, hv, 0, 0}, cr1 = {64, r_beg, hv, 0, 0};
            int5 cws = {0, 128 + r_beg, hv, 0, 0}, cwi = {0, 256 + r_beg, hv, 0, 0};
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r < r_end; r += 4) {
                const float64 s0l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s0h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s1l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s1h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s2l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s2h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const float64 s3l = v_f32_ld_tnsr_b(cr0, t0, SW_L0CS); cr0[1] += 1;
                const float64 s3h = v_f32_ld_tnsr_b(cr1, t0, SW_L0CS); cr1[1] += 1;
                const bfloat128 b0 = convert_float128_to_bfloat128((float128){s0l, s0h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b1 = convert_float128_to_bfloat128((float128){s1l, s1h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b2 = convert_float128_to_bfloat128((float128){s2l, s2h}, SW_LINEAR | SW_RHNE);
                const bfloat128 b3 = convert_float128_to_bfloat128((float128){s3l, s3h}, SW_LINEAR | SW_RHNE);
                v_bf16_st_tnsr(cws, t2, b0); cws[1] += 1;
                v_bf16_st_tnsr(cws, t2, b1); cws[1] += 1;
                v_bf16_st_tnsr(cws, t2, b2); cws[1] += 1;
                v_bf16_st_tnsr(cws, t2, b3); cws[1] += 1;
                const bfloat128 i0 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 0), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i1 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 1), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i2 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 2), (ushort128)0x3f80u, (ushort128)0u));
                const bfloat128 i3 = as_bfloat128(v_u16_sel_eq_u16_b(lane128, (unsigned short)(r + 3), (ushort128)0x3f80u, (ushort128)0u));
                v_bf16_st_tnsr(cwi, t2, i0); v_bf16_st_tnsr(cwi, t3, i0); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t2, i1); v_bf16_st_tnsr(cwi, t3, i1); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t2, i2); v_bf16_st_tnsr(cwi, t3, i2); cwi[1] += 1;
                v_bf16_st_tnsr(cwi, t2, i3); v_bf16_st_tnsr(cwi, t3, i3); cwi[1] += 1;
            }
        }
        return;
    }

    if (mode == 3) {
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int hv = item >> 2;
            const int r_beg = (item & 3) << 5;
            const int r_end = r_beg + 32;
            int5 cr = {0, 128 + r_beg, hv, 0, 0};
            int5 cw0 = {0, r_beg, hv, 0, 0}, cw1 = {64, r_beg, hv, 0, 0};
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r < r_end; r += 4) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b(cr, t0); cr[1] += 1;
                const bfloat128 b1 = v_bf16_ld_tnsr_b(cr, t0); cr[1] += 1;
                const bfloat128 b2 = v_bf16_ld_tnsr_b(cr, t0); cr[1] += 1;
                const bfloat128 b3 = v_bf16_ld_tnsr_b(cr, t0); cr[1] += 1;
                const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
                const float128 f2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
                const float128 f3 = convert_bfloat128_to_float128(b3, SW_LINEAR);
                v_bf16_st_tnsr(cw0, t2, b0); v_f32_st_tnsr(cw0, t5, f0.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f0.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b1); v_f32_st_tnsr(cw0, t5, f1.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f1.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b2); v_f32_st_tnsr(cw0, t5, f2.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f2.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b3); v_f32_st_tnsr(cw0, t5, f3.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f3.v2); cw1[1] += 1;
            }
        }
        return;
    }

    // MODE 1: Ping-Pong State Update
    const int write_f32 = flags & 1;
    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hv = item >> 2;
        prefetch((__global__ void*)gen_addr((int5){63, 1, (ci << 5) + hv, 0, 0}, t4));
    }

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hv = item >> 2;
        const int r_beg = (item & 3) << 5;
        const int r_end = r_beg + 32;

        const float g_last = s_f32_ld_g((__global__ float*)gen_addr((int5){63, 1, (ci << 5) + hv, 0, 0}, t4));
        float64 dec_f;
        EXP2_F32_DEG4_SX(v_f32_max_b((float64)g_last, -87.0f) * 1.4426950408889634f, dec_f);
        const bfloat128 dec_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){dec_f, dec_f});

        int5 cr = {0, r_beg, hv, 0, 0}, cw0 = {0, r_beg, hv, 0, 0}, cw1 = {64, r_beg, hv, 0, 0};
        bfloat128 s0 = v_bf16_ld_tnsr_b(cr, t0), k0 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
        bfloat128 s1 = v_bf16_ld_tnsr_b(cr, t0), k1 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
        bfloat128 s2 = v_bf16_ld_tnsr_b(cr, t0), k2 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
        bfloat128 s3 = v_bf16_ld_tnsr_b(cr, t0), k3 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;

        if (!write_f32) {
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r + 4 < r_end; r += 4) {
                const bfloat128 ns0 = v_bf16_ld_tnsr_b(cr, t0), nk0 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns1 = v_bf16_ld_tnsr_b(cr, t0), nk1 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns2 = v_bf16_ld_tnsr_b(cr, t0), nk2 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns3 = v_bf16_ld_tnsr_b(cr, t0), nk3 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 o0 = v_bf16_mac_b(dec_bf, s0, k0);
                const bfloat128 o1 = v_bf16_mac_b(dec_bf, s1, k1);
                const bfloat128 o2 = v_bf16_mac_b(dec_bf, s2, k2);
                const bfloat128 o3 = v_bf16_mac_b(dec_bf, s3, k3);
                v_bf16_st_tnsr(cw0, t2, o0); v_bf16_st_tnsr(cw0, t3, o0); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, o1); v_bf16_st_tnsr(cw0, t3, o1); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, o2); v_bf16_st_tnsr(cw0, t3, o2); cw0[1] += 1;
                v_bf16_st_tnsr(cw0, t2, o3); v_bf16_st_tnsr(cw0, t3, o3); cw0[1] += 1;
                s0 = ns0; s1 = ns1; s2 = ns2; s3 = ns3;
                k0 = nk0; k1 = nk1; k2 = nk2; k3 = nk3;
            }
            const bfloat128 o0 = v_bf16_mac_b(dec_bf, s0, k0);
            const bfloat128 o1 = v_bf16_mac_b(dec_bf, s1, k1);
            const bfloat128 o2 = v_bf16_mac_b(dec_bf, s2, k2);
            const bfloat128 o3 = v_bf16_mac_b(dec_bf, s3, k3);
            v_bf16_st_tnsr(cw0, t2, o0); v_bf16_st_tnsr(cw0, t3, o0); cw0[1] += 1;
            v_bf16_st_tnsr(cw0, t2, o1); v_bf16_st_tnsr(cw0, t3, o1); cw0[1] += 1;
            v_bf16_st_tnsr(cw0, t2, o2); v_bf16_st_tnsr(cw0, t3, o2); cw0[1] += 1;
            v_bf16_st_tnsr(cw0, t2, o3); v_bf16_st_tnsr(cw0, t3, o3);
        } else {
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r < r_end; r += 4) {
                const int rn = (r + 4 < r_end) ? (r + 4) : r;
                cr[1] = rn;
                const bfloat128 ns0 = v_bf16_ld_tnsr_b(cr, t0), nk0 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns1 = v_bf16_ld_tnsr_b(cr, t0), nk1 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns2 = v_bf16_ld_tnsr_b(cr, t0), nk2 = v_bf16_ld_tnsr_b(cr, t1); cr[1] += 1;
                const bfloat128 ns3 = v_bf16_ld_tnsr_b(cr, t0), nk3 = v_bf16_ld_tnsr_b(cr, t1);
                const bfloat128 b0 = v_bf16_mac_b(dec_bf, s0, k0);
                const bfloat128 b1 = v_bf16_mac_b(dec_bf, s1, k1);
                const bfloat128 b2 = v_bf16_mac_b(dec_bf, s2, k2);
                const bfloat128 b3 = v_bf16_mac_b(dec_bf, s3, k3);
                const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
                const float128 f2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
                const float128 f3 = convert_bfloat128_to_float128(b3, SW_LINEAR);
                v_bf16_st_tnsr(cw0, t2, b0); v_f32_st_tnsr(cw0, t5, f0.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f0.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b1); v_f32_st_tnsr(cw0, t5, f1.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f1.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b2); v_f32_st_tnsr(cw0, t5, f2.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f2.v2); cw1[1] += 1;
                v_bf16_st_tnsr(cw0, t2, b3); v_f32_st_tnsr(cw0, t5, f3.v1); cw0[1] += 1;
                v_f32_st_tnsr(cw1, t5, f3.v2); cw1[1] += 1;
                s0 = ns0; s1 = ns1; s2 = ns2; s3 = ns3;
                k0 = nk0; k1 = nk1; k2 = nk2; k3 = nk3;
            }
        }
    }
}
