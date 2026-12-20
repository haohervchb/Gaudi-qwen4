// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Scaled LM-Head Argmax + Full Logit Extraction.
//
// Zero-branch hot scan loops (all flag checks hoisted OUTSIDE inner scan loops -> full VLIW pipelining,
// 2-op sel_grt+max per 64 elems after peeling first tile, matching torch.argmax tie-breaking bit-for-bit!).
//
// Tensors (dim 0 fastest):
//   0 logits_or_vals  BF16 or F32 [V, T]  (or F32 [K, T] when flags & 2)
//   1 in_indices      I32         [K, T]  (only read when flags & 2)
//   2 row_s           F32         [1, T]  (only read when flags & 4)
//   3 col_s           F32         [V]     (pre-interleaved for BF16, linear for F32; only read when flags & 4)
//   4 max_val_out     F32         [M, T]  (M >= out_part_offset + n_parts, or 1 in Stage 2)
//   5 argmax_out      I32         [M, T]  (M >= out_part_offset + n_parts, or 1 in Stage 2)
//   6 out_logits      F32 or BF16 [V, T]  (only written when flags & 24)
// Scalar SRFs:
//   S0 int vocab_offset     (added to local argmax index in Stage 1; ignored in Stage 2)
//   S1 int flags            (bit 0: is_f32; bit 1: reduce_partials; bit 2: do_descale;
//                            bit 3: write_f32_logits; bit 4: write_bf16_logits)
//   S2 int n_parts          (>= 1; forced to 1 when flags & 2)
//   S3 int out_part_offset  (>= 0; output column offset in max_val_out/argmax_out; 0 for Stage 2)
// Index space: dim 1 = item in [0 .. T * n_parts) -> DirectPlan::add_tpc(..., T * n_parts, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64_pair_t q4_reinterleave_f32_128(
    float64 ev, float64 od, uchar256 shuf_re, int64 pick_od) {
    const float64 sw_e = v_f32_mov_group_b(ev, DM_ALL_MASK, DM_SWAP_GRP, ev);
    const float64 sw_o = v_f32_mov_group_b(od, DM_ALL_MASK, DM_SWAP_GRP, od);

    float64 lo_e = ev;
    lo_e = v_f32_mov_dual_group_b(sw_e, DM_ALL_MASK, 0, 1, MkWr(1, 0), lo_e);
    lo_e = v_f32_mov_dual_group_b(ev,   DM_ALL_MASK, 1, 2, MkWr(1, 0), lo_e);
    lo_e = v_f32_mov_dual_group_b(sw_e, DM_ALL_MASK, 1, 3, MkWr(1, 0), lo_e);

    float64 lo_o = od;
    lo_o = v_f32_mov_dual_group_b(sw_o, DM_ALL_MASK, 0, 1, MkWr(1, 0), lo_o);
    lo_o = v_f32_mov_dual_group_b(od,   DM_ALL_MASK, 1, 2, MkWr(1, 0), lo_o);
    lo_o = v_f32_mov_dual_group_b(sw_o, DM_ALL_MASK, 1, 3, MkWr(1, 0), lo_o);

    float64 hi_e = v_f32_mov_dual_group_b(ev, DM_ALL_MASK, 2, 0, MkWr(1, 0), ev);
    hi_e = v_f32_mov_dual_group_b(sw_e, DM_ALL_MASK, 2, 1, MkWr(1, 0), hi_e);
    hi_e = v_f32_mov_dual_group_b(ev,   DM_ALL_MASK, 3, 2, MkWr(1, 0), hi_e);
    hi_e = v_f32_mov_dual_group_b(sw_e, DM_ALL_MASK, 3, 3, MkWr(1, 0), hi_e);

    float64 hi_o = v_f32_mov_dual_group_b(od, DM_ALL_MASK, 2, 0, MkWr(1, 0), od);
    hi_o = v_f32_mov_dual_group_b(sw_o, DM_ALL_MASK, 2, 1, MkWr(1, 0), hi_o);
    hi_o = v_f32_mov_dual_group_b(od,   DM_ALL_MASK, 3, 2, MkWr(1, 0), hi_o);
    hi_o = v_f32_mov_dual_group_b(sw_o, DM_ALL_MASK, 3, 3, MkWr(1, 0), hi_o);

    const float64 sh_lo_e = v_f32_shuffle_b(lo_e, shuf_re, 0, lo_e);
    const float64 sh_lo_o = v_f32_shuffle_b(lo_o, shuf_re, 0, lo_o);
    const float64 sh_hi_e = v_f32_shuffle_b(hi_e, shuf_re, 0, hi_e);
    const float64 sh_hi_o = v_f32_shuffle_b(hi_o, shuf_re, 0, hi_o);

    float64_pair_t res;
    res.v1 = as_float64(v_i32_sel_eq_i32_b(pick_od, (int64)1, as_int64(sh_lo_o), as_int64(sh_lo_e)));
    res.v2 = as_float64(v_i32_sel_eq_i32_b(pick_od, (int64)1, as_int64(sh_hi_o), as_int64(sh_hi_e)));
    return res;
}

void main(tensor logits_or_vals, tensor in_indices, tensor row_s, tensor col_s,
          tensor max_val_out, tensor argmax_out, tensor out_logits,
          int vocab_offset, int flags, int n_parts, int out_part_offset) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int V = get_dim_size(logits_or_vals, 0);
    const int is_f32          = flags & 1;
    const int reduce_partials = (flags >> 1) & 1;
    const int do_descale      = (!reduce_partials) && ((flags >> 2) & 1);
    const int write_f32       = (!reduce_partials) && ((flags >> 3) & 1);
    const int write_bf16      = (!reduce_partials) && (!write_f32) && ((flags >> 4) & 1);
    const int write_any       = write_f32 || write_bf16;
    const int parts           = (reduce_partials || n_parts <= 1) ? 1 : n_parts;
    const int out_off         = reduce_partials ? 0 : out_part_offset;

    const float64 v_ninf = as_float64((int64)0xff800000);
    const int64 v_imax   = (int64)0x7fffffff;
    const uint64 lid_u   = read_lane_id_4b_b();
    const int64 lane64   = as_int64(lid_u);
    const int64 lane2x   = lane64 << 1;

    const uint64 shuf_re_u = (((((lid_u >> 3) & 1u) << 2) | ((lid_u & 7u) >> 1)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_re = *((const uchar256*)&shuf_re_u);
    const int64 pick_od    = (int64)(lid_u & 1u);

    int prev_r = -1;
    float64 sa = 1.0f;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r    = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0    : (item - r * parts);

        if (do_descale && r != prev_r) {
            sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
            prev_r = r;
        }

        float64 bv = v_ninf;
        int64 bi   = v_imax;

        if (reduce_partials) {
#pragma nounroll
            for (int c = 0; c < V; c += 64) {
                const int rem = V - c;
                const int5 coord = {c, r, 0, 0, 0};
                float64 lv;
                int64 li;
                if (rem >= 64) {
                    lv = v_f32_ld_tnsr_b(coord, logits_or_vals);
                    li = v_i32_ld_tnsr_b(coord, in_indices);
                } else {
                    lv = v_f32_ld_tnsr_partial_b(coord, logits_or_vals, rem - 1, 0, 0, v_ninf);
                    li = v_i32_ld_tnsr_partial_b(coord, in_indices, rem - 1, 0, 0, v_imax);
                    const bool64 oob = v_i32_cmp_geq_b(lane64, rem);
                    lv = v_f32_mov_vb(v_ninf, 0, lv, oob, 0);
                    li = v_i32_mov_vb(v_imax, 0, li, oob, 0);
                }
                const float64 nbv = v_f32_max_b(bv, lv);
                const int64 c_old = v_i32_sel_eq_f32_b(bv, nbv, bi, v_imax);
                const int64 c_new = v_i32_sel_eq_f32_b(lv, nbv, li, v_imax);
                bv = nbv;
                bi = v_i32_min_b(c_old, c_new);
            }
        } else {
            const int blk = is_f32 ? 64 : 128;
            const int n_blks = (V + blk - 1) / blk;
            const int b_beg = (n_blks * part) / parts;
            const int b_end = (n_blks * (part + 1)) / parts;
            const int c_beg = b_beg * blk;
            const int c_end_raw = b_end * blk;
            const int c_end = (c_end_raw < V) ? c_end_raw : V;

            if (c_beg < c_end) {
                if (!is_f32 && !write_any) {
                    // ULTRA-FAST ZERO-BRANCH BF16 ARGMAX (peel first tile -> 2-op sel_grt + max!)
                    float64 bv_e0 = v_ninf, bv_o0 = v_ninf;
                    int64   bi_e0 = v_imax, bi_o0 = v_imax;
                    float64 bv_e1 = v_ninf, bv_o1 = v_ninf;
                    int64   bi_e1 = v_imax, bi_o1 = v_imax;

                    int c = c_beg;
                    const int c_full256 = c_beg + (((c_end - c_beg) & ~255));

                    if (do_descale) {
                        if (c < c_full256) {
                            // Peel first 256 elems to initialize accumulators (handles all -inf cleanly!)
                            float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, logits_or_vals));
                            float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, logits_or_vals));
                            bv_e0 = p0.v1 * v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, col_s);
                            bv_o0 = p0.v2 * v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, col_s);
                            bv_e1 = p1.v1 * v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, col_s);
                            bv_o1 = p1.v2 * v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, col_s);
                            bi_e0 = (int64)c + lane2x;       bi_o0 = bi_e0 + 1;
                            bi_e1 = (int64)(c + 128) + lane2x; bi_o1 = bi_e1 + 1;
                            c += 256;
                        }
                        // ZERO-BRANCH HOT LOOP!
#pragma nounroll
                        for (; c < c_full256; c += 256) {
                            const int c1 = c + 128;
                            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, logits_or_vals));
                            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, logits_or_vals));
                            const float64 v0e = p0.v1 * v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, col_s);
                            const float64 v0o = p0.v2 * v_f32_ld_tnsr_b((int5){c  + 64, 0, 0, 0, 0}, col_s);
                            const float64 v1e = p1.v1 * v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, col_s);
                            const float64 v1o = p1.v2 * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, col_s);
                            const int64 ce0 = (int64)c  + lane2x;
                            const int64 co0 = ce0 + 1;
                            const int64 ce1 = (int64)c1 + lane2x;
                            const int64 co1 = ce1 + 1;
                            bi_e0 = v_i32_sel_grt_f32_b(v0e, bv_e0, ce0, bi_e0);
                            bv_e0 = v_f32_max_b(bv_e0, v0e);
                            bi_o0 = v_i32_sel_grt_f32_b(v0o, bv_o0, co0, bi_o0);
                            bv_o0 = v_f32_max_b(bv_o0, v0o);
                            bi_e1 = v_i32_sel_grt_f32_b(v1e, bv_e1, ce1, bi_e1);
                            bv_e1 = v_f32_max_b(bv_e1, v1e);
                            bi_o1 = v_i32_sel_grt_f32_b(v1o, bv_o1, co1, bi_o1);
                            bv_o1 = v_f32_max_b(bv_o1, v1o);
                        }
                    } else {
                        if (c < c_full256) {
                            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, logits_or_vals));
                            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, logits_or_vals));
                            bv_e0 = p0.v1; bv_o0 = p0.v2;
                            bv_e1 = p1.v1; bv_o1 = p1.v2;
                            bi_e0 = (int64)c + lane2x;         bi_o0 = bi_e0 + 1;
                            bi_e1 = (int64)(c + 128) + lane2x; bi_o1 = bi_e1 + 1;
                            c += 256;
                        }
                        // ZERO-BRANCH HOT LOOP (unscaled BF16)!
#pragma nounroll
                        for (; c < c_full256; c += 256) {
                            const int c1 = c + 128;
                            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,  r, 0, 0, 0}, logits_or_vals));
                            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, logits_or_vals));
                            const int64 ce0 = (int64)c  + lane2x;
                            const int64 co0 = ce0 + 1;
                            const int64 ce1 = (int64)c1 + lane2x;
                            const int64 co1 = ce1 + 1;
                            bi_e0 = v_i32_sel_grt_f32_b(p0.v1, bv_e0, ce0, bi_e0);
                            bv_e0 = v_f32_max_b(bv_e0, p0.v1);
                            bi_o0 = v_i32_sel_grt_f32_b(p0.v2, bv_o0, co0, bi_o0);
                            bv_o0 = v_f32_max_b(bv_o0, p0.v2);
                            bi_e1 = v_i32_sel_grt_f32_b(p1.v1, bv_e1, ce1, bi_e1);
                            bv_e1 = v_f32_max_b(bv_e1, p1.v1);
                            bi_o1 = v_i32_sel_grt_f32_b(p1.v2, bv_o1, co1, bi_o1);
                            bv_o1 = v_f32_max_b(bv_o1, p1.v2);
                        }
                    }

                    // Tail (< 256 remaining elements)
#pragma nounroll
                    for (; c < c_end; c += 128) {
                        const int rem = c_end - c;
                        const bfloat128 lb = (rem >= 128)
                            ? v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, logits_or_vals)
                            : v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, logits_or_vals, rem - 1, 0, 0, (bfloat128)0);
                        float64_pair_t p0 = v_convert_bf16_to_f32_all_b(lb);
                        if (do_descale) {
                            p0.v1 = p0.v1 * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, col_s);
                            p0.v2 = p0.v2 * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, col_s);
                        }
                        const int64 ce0 = (int64)c + lane2x;
                        const int64 co0 = ce0 + 1;
                        float64 ev = p0.v1, od = p0.v2;
                        if (rem < 128) {
                            const bool64 ve = v_i32_cmp_less_b(ce0, c_end);
                            const bool64 vo = v_i32_cmp_less_b(co0, c_end);
                            ev = v_f32_mov_vb(ev, 0, v_ninf, ve, 0);
                            od = v_f32_mov_vb(od, 0, v_ninf, vo, 0);
                        }
                        const bool64 ge = v_f32_cmp_grt_b(ev, bv_e0) | (v_f32_cmp_eq_b(ev, bv_e0) & v_i32_cmp_less_b(ce0, bi_e0));
                        bv_e0 = v_f32_mov_vb(ev,  0, bv_e0, ge, 0);
                        bi_e0 = v_i32_mov_vb(ce0, 0, bi_e0, ge, 0);
                        const bool64 go = v_f32_cmp_grt_b(od, bv_o0) | (v_f32_cmp_eq_b(od, bv_o0) & v_i32_cmp_less_b(co0, bi_o0));
                        bv_o0 = v_f32_mov_vb(od,  0, bv_o0, go, 0);
                        bi_o0 = v_i32_mov_vb(co0, 0, bi_o0, go, 0);
                    }

                    const float64 bv_0 = v_f32_max_b(bv_e0, bv_o0);
                    const int64   bi_0 = v_i32_min_b(
                        v_i32_sel_eq_f32_b(bv_e0, bv_0, bi_e0, v_imax),
                        v_i32_sel_eq_f32_b(bv_o0, bv_0, bi_o0, v_imax));
                    const float64 bv_1 = v_f32_max_b(bv_e1, bv_o1);
                    const int64   bi_1 = v_i32_min_b(
                        v_i32_sel_eq_f32_b(bv_e1, bv_1, bi_e1, v_imax),
                        v_i32_sel_eq_f32_b(bv_o1, bv_1, bi_o1, v_imax));
                    bv = v_f32_max_b(bv_0, bv_1);
                    bi = v_i32_min_b(
                        v_i32_sel_eq_f32_b(bv_0, bv, bi_0, v_imax),
                        v_i32_sel_eq_f32_b(bv_1, bv, bi_1, v_imax));
                    if (do_descale) bv = bv * sa;
                } else if (!is_f32) {
                    // BF16 scan + full F32 or BF16 logit extraction for stochastic sampling!
                    float64 bv_e0 = v_ninf, bv_o0 = v_ninf;
                    int64   bi_e0 = v_imax, bi_o0 = v_imax;
#pragma nounroll
                    for (int c = c_beg; c < c_end; c += 128) {
                        const int rem = c_end - c;
                        const bfloat128 lb = (rem >= 128)
                            ? v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, logits_or_vals)
                            : v_bf16_ld_tnsr_partial_b((int5){c, r, 0, 0, 0}, logits_or_vals, rem - 1, 0, 0, (bfloat128)0);
                        float64_pair_t p0 = v_convert_bf16_to_f32_all_b(lb);
                        if (do_descale) {
                            p0.v1 = p0.v1 * (v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, col_s) * sa);
                            p0.v2 = p0.v2 * (v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, col_s) * sa);
                        }
                        if (write_f32) {
                            const float64_pair_t lin0 = q4_reinterleave_f32_128(p0.v1, p0.v2, shuf_re, pick_od);
                            if (rem >= 128) {
                                v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out_logits, lin0.v1);
                                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out_logits, lin0.v2);
                            } else if (rem > 64) {
                                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, out_logits, lin0.v1);
                                v_f32_st_tnsr_partial((int5){c + 64, r, 0, 0, 0}, out_logits, lin0.v2, rem - 65, 0);
                            } else {
                                v_f32_st_tnsr_partial((int5){c, r, 0, 0, 0}, out_logits, lin0.v1, rem - 1, 0);
                            }
                        } else {
                            const bfloat128 ob = v_convert_f32_to_bf16_all_b(p0);
                            if (rem >= 128) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out_logits, ob);
                            else            v_bf16_st_tnsr_partial((int5){c, r, 0, 0, 0}, out_logits, ob, rem - 1, 0);
                        }
                        const int64 ce0 = (int64)c + lane2x;
                        const int64 co0 = ce0 + 1;
                        float64 ev = p0.v1, od = p0.v2;
                        if (rem < 128) {
                            const bool64 ve = v_i32_cmp_less_b(ce0, c_end);
                            const bool64 vo = v_i32_cmp_less_b(co0, c_end);
                            ev = v_f32_mov_vb(ev, 0, v_ninf, ve, 0);
                            od = v_f32_mov_vb(od, 0, v_ninf, vo, 0);
                        }
                        const bool64 ge = v_f32_cmp_grt_b(ev, bv_e0) | (v_f32_cmp_eq_b(ev, bv_e0) & v_i32_cmp_less_b(ce0, bi_e0));
                        bv_e0 = v_f32_mov_vb(ev,  0, bv_e0, ge, 0);
                        bi_e0 = v_i32_mov_vb(ce0, 0, bi_e0, ge, 0);
                        const bool64 go = v_f32_cmp_grt_b(od, bv_o0) | (v_f32_cmp_eq_b(od, bv_o0) & v_i32_cmp_less_b(co0, bi_o0));
                        bv_o0 = v_f32_mov_vb(od,  0, bv_o0, go, 0);
                        bi_o0 = v_i32_mov_vb(co0, 0, bi_o0, go, 0);
                    }
                    bv = v_f32_max_b(bv_e0, bv_o0);
                    bi = v_i32_min_b(
                        v_i32_sel_eq_f32_b(bv_e0, bv, bi_e0, v_imax),
                        v_i32_sel_eq_f32_b(bv_o0, bv, bi_o0, v_imax));
                } else {
                    // FP32 logits scan
                    const int apply_sa_in_loop = do_descale && write_any;
#pragma nounroll
                    for (int c = c_beg; c < c_end; c += 64) {
                        const int rem = c_end - c;
                        const int5 coord = {c, r, 0, 0, 0};
                        float64 lv = (rem >= 64)
                            ? v_f32_ld_tnsr_b(coord, logits_or_vals)
                            : v_f32_ld_tnsr_partial_b(coord, logits_or_vals, rem - 1, 0, 0, v_ninf);
                        if (do_descale) {
                            float64 cs = (rem >= 64)
                                ? v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, col_s)
                                : v_f32_ld_tnsr_partial_b((int5){c, 0, 0, 0, 0}, col_s, rem - 1, 0, 0, (float64)0.0f);
                            if (apply_sa_in_loop) cs = cs * sa;
                            lv = lv * cs;
                        }
                        if (write_f32) {
                            if (rem >= 64) v_f32_st_tnsr(coord, out_logits, lv);
                            else           v_f32_st_tnsr_partial(coord, out_logits, lv, rem - 1, 0);
                        } else if (write_bf16) {
                            const bfloat128 ob = dm_f32_to_bf16_lo64(lv);
                            if (rem >= 64) v_bf16_st_tnsr_partial(coord, out_logits, ob, 63, 0);
                            else           v_bf16_st_tnsr_partial(coord, out_logits, ob, rem - 1, 0);
                        }
                        const int64 col = (int64)c + lane64;
                        if (rem < 64) {
                            const bool64 vm = v_i32_cmp_less_b(col, c_end);
                            lv = v_f32_mov_vb(lv, 0, v_ninf, vm, 0);
                        }
                        const bool64 gt = v_f32_cmp_grt_b(lv, bv) | (v_f32_cmp_eq_b(lv, bv) & v_i32_cmp_less_b(col, bi));
                        bv = v_f32_mov_vb(lv,  0, bv, gt, 0);
                        bi = v_i32_mov_vb(col, 0, bi, gt, 0);
                    }
                    if (do_descale && !apply_sa_in_loop) bv = bv * sa;
                }
            }
        }

        const float64 gmax = dm_row_max(bv);
        const int64 win_cand = v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax);
        int64 gmin_idx = dm_row_min_i32(win_cand);
        if (!reduce_partials) {
            gmin_idx = v_i32_sel_eq_i32_b(gmin_idx, v_imax, v_imax, gmin_idx + vocab_offset);
        }

        const int5 out_c = {out_off + part, r, 0, 0, 0};
        v_f32_st_tnsr_partial(out_c, max_val_out, gmax, 0, 0);
        v_i32_st_tnsr_partial(out_c, argmax_out, gmin_idx, 0, 0);
    }
}
