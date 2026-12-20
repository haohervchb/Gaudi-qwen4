// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: Ultra-Fast Zero-Recurrence GDN Conv-State-Only Commit for Lazy Rank-a GDN!
//
// Advances ONLY `conv_state` [8192, 90, max_slots] by `a = acc_counts[bi]` tokens (1 <= a <= T)
// with ZERO `rec_state` (480 MiB) HBM traffic! The rank-a state update is fused in-flight
// inside the next `opt_dec_v8_gdn_batch_wy_lazy` verify step using ping-pong `gdn_log_pool[2]`!
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0  qkvz         BF16 [12288, B*T]         (spec_buf.ver_qkvz[gi])
//   1  conv_state   BF16 [8192, 90, max_slots](all_gdn_conv, in-place!)
//   2  x_s          F32  [64, B*T]            (spec_buf.ver_attn_s[gi])
//   3  w_s_int      F32  [12288]              (gw.qkvz.s_int)
//   4  slot_ids     I32  [16]                 (A.mtp_pos_slots)
//   5  acc_counts   I32  [16]                 (A.mtp_pos_slots + 256)
// SRFs (4):
//   S0 int T_slot, S1 int flags (bit0 = apply_scale), S2 int gdn_layer_i, S3 int B_lanes
// Grid: dim 1 = item in [0 .. B_lanes * 16) on 24 TPCs (each item handles 4 blocks: Q[hk], K[hk], V[2*hk], V[2*hk+1]).
#pragma clang fp contract(off)

static inline bfloat128 gcc8_load_x(tensor qkvz, tensor x_s, int ch, int rt,
                                    int apply_scale, float64 ws_ev, float64 ws_od) {
    bfloat128 x_bf = v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz);
    if (apply_scale) {
        const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
        const float64_pair_t p = v_convert_bf16_to_f32_all_b(x_bf);
        x_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
    }
    return x_bf;
}

void main(tensor qkvz, tensor conv_state, tensor x_s, tensor w_s_int,
          tensor slot_ids, tensor acc_counts,
          int T_slot, int flags, int gdn_layer_i, int B_lanes) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_scale = flags & 1;
    const int gi_conv_off = gdn_layer_i * 3;

    int hk = 0, bi = start[1];
#pragma clang loop unroll(disable)
    while (bi >= B_lanes) { bi -= B_lanes; ++hk; }

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int sid = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        const int a   = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, acc_counts));
        if (a > 0) {
            const int row_off = bi * T_slot;
            const int hv0     = hk << 1;
#pragma clang loop unroll(disable)
            for (int ci = 0; ci < 4; ++ci) {
                const int ch = (ci < 2) ? (((ci << 4) + hk) << 7) : ((32 + (hv0 | (ci & 1))) << 7);
                const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
                const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
                bfloat128 n0, n1, n2;
                if (a >= 3) {
                    n0 = gcc8_load_x(qkvz, x_s, ch, row_off + a - 3, apply_scale, ws_ev, ws_od);
                    n1 = gcc8_load_x(qkvz, x_s, ch, row_off + a - 2, apply_scale, ws_ev, ws_od);
                    n2 = gcc8_load_x(qkvz, x_s, ch, row_off + a - 1, apply_scale, ws_ev, ws_od);
                } else if (a == 2) {
                    n0 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state);
                    n1 = gcc8_load_x(qkvz, x_s, ch, row_off + 0, apply_scale, ws_ev, ws_od);
                    n2 = gcc8_load_x(qkvz, x_s, ch, row_off + 1, apply_scale, ws_ev, ws_od);
                } else {
                    n0 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state);
                    n1 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state);
                    n2 = gcc8_load_x(qkvz, x_s, ch, row_off + 0, apply_scale, ws_ev, ws_od);
                }
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state, n0);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state, n1);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state, n2);
            }
        }
        if (++bi == B_lanes) { bi = 0; ++hk; }
    }
}
