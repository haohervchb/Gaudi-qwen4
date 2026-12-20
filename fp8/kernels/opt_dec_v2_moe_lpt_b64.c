// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode/Verify V2 Kernel (Batch-64 LPT Chunk Builder + Parallel Shared-Expert SwiGLU):
//   Ultra-Compact O(S + 256) Linked-List LPT Chunk Builder for T = 1..64 (S = T * 8 <= 512)
//   + Parallel Shared-Expert Pre-Gated SwiGLU (`sh_act`) on items 1..T!
//
// Tensors (10, exact ABI match to `opt_dec_v2_moe_route_lpt.c`, dim 0 fastest):
//   0  topk_ids     I32   [S]         (flattened [8, T] produced by `opt_dec_moe_route_p1`)
//   1  x            BF16  [2048, T]
//   2  sh_gate_w    F32   [2048]
//   3  sh_gu        BF16  [1024, T]
//   4  u_s          F32   [64, T]
//   5  sh_w13_sint  F32   [1024]
//   6  slot_rank    I32   [S]
//   7  src_rows     I32   [S]
//   8  chunks       I32   [S + 1]     (chunks[0] = n_chunks; chunks[1+c] = (count << 24) | (begin << 8) | expert_id)
//   9  sh_act       BF16  [512, T]
//
// SRFs (3):
//   S0  int T             (1..64 -> S = T * 8 <= 512)
//   S1  int flags         (bit 0 = do_shared, bit 1 = descale_sh_gu, bit 2 = skip_lpt)
//   S2  int max_chunk_srf (clamped to [1, 3], default 3 if <= 0 or > 3)
//
// Grid: 1 + T work items (or T items when skip_lpt == 1):
//   - item == 0 (when skip_lpt == 0): O(S + 256) LPT chunk builder emitting descending chunk sizes (max_chunk..1)
//   - item == 1..T (or 0..T-1 when skip_lpt == 1): token `tok` computes `sh_act[:, tok]` when do_shared != 0
#pragma clang fp contract(off)

#include "direct_math.h"

// 7.0 KiB SLM (well within Gaudi2 16 KiB TPC SLM)
__local__ int b64_cnt[256];
__local__ int b64_act[256];
__local__ int b64_head[256];
__local__ int b64_next[512];
__local__ int b64_slot_rank[512];

static inline float64 b64_row_sum(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline void b64_shared_tok(tensor x, tensor sh_gate_w, tensor sh_gu,
                                  tensor u_s, tensor sh_w13_sint, tensor sh_act,
                                  int tok, int descale_sh,
                                  uchar256 c4, uchar256 c2, uchar256 c1) {
    float64 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma nounroll
    for (int c = 0; c < 2048; c += 256) {
        const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, x), SW_LINEAR);
        const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, x), SW_LINEAR);
        acc0 = v_f32_mac_b(x0.v1, v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, sh_gate_w), acc0);
        acc1 = v_f32_mac_b(x0.v2, v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, sh_gate_w), acc1);
        acc2 = v_f32_mac_b(x1.v1, v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sh_gate_w), acc2);
        acc3 = v_f32_mac_b(x1.v2, v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sh_gate_w), acc3);
    }
    const float64 gate_sc = dm_sigmoid_f32(b64_row_sum((acc0 + acc1) + (acc2 + acc3), c4, c2, c1));
    const float64 sa = descale_sh ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, u_s), 0) : (float64)1.0f;

#pragma nounroll
    for (int c = 0; c < 512; c += 256) {
        float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,             tok, 0, 0, 0}, sh_gu));
        float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128,       tok, 0, 0, 0}, sh_gu));
        float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c,       tok, 0, 0, 0}, sh_gu));
        float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c + 128, tok, 0, 0, 0}, sh_gu));
        if (descale_sh) {
            g0.v1 *= sa * v_f32_ld_tnsr_b((int5){c,             0, 0, 0, 0}, sh_w13_sint);
            g0.v2 *= sa * v_f32_ld_tnsr_b((int5){c + 64,        0, 0, 0, 0}, sh_w13_sint);
            g1.v1 *= sa * v_f32_ld_tnsr_b((int5){c + 128,       0, 0, 0, 0}, sh_w13_sint);
            g1.v2 *= sa * v_f32_ld_tnsr_b((int5){c + 192,       0, 0, 0, 0}, sh_w13_sint);
            u0.v1 *= sa * v_f32_ld_tnsr_b((int5){512 + c,       0, 0, 0, 0}, sh_w13_sint);
            u0.v2 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 64,  0, 0, 0, 0}, sh_w13_sint);
            u1.v1 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 128, 0, 0, 0, 0}, sh_w13_sint);
            u1.v2 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 192, 0, 0, 0, 0}, sh_w13_sint);
        }
        float64 s0, s1, s2, s3;
        DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
        const float64_pair_t y0 = {(s0 * u0.v1) * gate_sc, (s1 * u0.v2) * gate_sc};
        const float64_pair_t y1 = {(s2 * u1.v1) * gate_sc, (s3 * u1.v2) * gate_sc};
        v_bf16_st_tnsr((int5){c,       tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y0));
        v_bf16_st_tnsr((int5){c + 128, tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y1));
    }
}

static inline void b64_build_lpt(tensor topk_ids, tensor slot_rank, tensor src_rows, tensor chunks,
                                 int T, int max_chunk, int64 lid) {
    if (T <= 0) {
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, chunks, (int64)0, 0, 0);
        return;
    }
    const int T_c = (T > 64) ? 64 : T;
    const int S = T_c << 3;

    // 1. Invalidate L1D, fast-zero cnt[256], and prefetch topk_ids[0..S-1] into L1D
    cache_invalidate(SW_D);
#pragma clang loop unroll(disable)
    for (int e = 0; e < 256; e += 4) {
        b64_cnt[e + 0] = 0;
        b64_cnt[e + 1] = 0;
        b64_cnt[e + 2] = 0;
        b64_cnt[e + 3] = 0;
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < S; i += 16) {
        prefetch((__global__ void*)gen_addr((int5){i, 0, 0, 0, 0}, topk_ids));
    }

    // 2. O(S) backward scan builds strictly ascending orig_slot linked lists per active expert
    int n_act = 0;
#pragma clang loop unroll(disable)
    for (int s = S - 1; s >= 0; --s) {
        const int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){s, 0, 0, 0, 0}, topk_ids)) & 255;
        const int prev = b64_cnt[eid];
        if (prev == 0) {
            b64_act[n_act++] = eid;
            b64_next[s] = -1;
        } else {
            b64_next[s] = b64_head[eid];
        }
        b64_head[eid] = s;
        b64_cnt[eid] = prev + 1;
    }

    // 3. Precompute exact n_chunks in O(n_act) (no hardware division needed; exact for all c <= 512)
    int total_chunks = 0;
#pragma clang loop unroll(disable)
    for (int i = 0; i < n_act; ++i) {
        const int c = b64_cnt[b64_act[i]];
        if (max_chunk == 4) {
            total_chunks += (c + 3) >> 2;
        } else if (max_chunk == 3) {
            total_chunks += ((c + 2) * 21846) >> 16;
        } else if (max_chunk == 2) {
            total_chunks += (c + 1) >> 1;
        } else {
            total_chunks += c;
        }
    }

    // 4. Emit chunks in strict LPT descending chunk-size order (sz = max_chunk down to 1)
    //    Streaming 64-lane vector burst stores for chunks[0..total_chunks] and src_rows[0..S-1]
    int64 ch_vec = v_i32_sel_eq_i32_b(lid, 0, total_chunks, (int64)0);
    int ch_base = 0;
    int ch_lane = 1;

    int64 sr_vec = (int64)0;
    int sr_base = 0;
    int sr_lane = 0;

    int packed_pos = 0;

#pragma clang loop unroll(disable)
    for (int sz = max_chunk; sz >= 1; --sz) {
#pragma clang loop unroll(disable)
        for (int i = 0; i < n_act; ++i) {
            const int eid = b64_act[i];
            int rem = b64_cnt[eid];
            if (rem < sz) continue;
            int cur = b64_head[eid];
#pragma clang loop unroll(disable)
            while (rem >= sz) {
                const int begin = packed_pos;
#pragma clang loop unroll(disable)
                for (int r = 0; r < sz; ++r) {
                    b64_slot_rank[cur] = packed_pos;
                    sr_vec = v_i32_sel_eq_i32_b(lid, sr_lane, cur >> 3, sr_vec);
                    ++sr_lane;
                    if (sr_lane == 64) {
                        v_i32_st_tnsr((int5){sr_base, 0, 0, 0, 0}, src_rows, sr_vec);
                        sr_base += 64;
                        sr_lane = 0;
                        sr_vec = (int64)0;
                    }
                    ++packed_pos;
                    cur = b64_next[cur];
                }
                const int desc = (sz << 24) | (begin << 8) | eid;
                ch_vec = v_i32_sel_eq_i32_b(lid, ch_lane, desc, ch_vec);
                ++ch_lane;
                if (ch_lane == 64) {
                    v_i32_st_tnsr((int5){ch_base, 0, 0, 0, 0}, chunks, ch_vec);
                    ch_base += 64;
                    ch_lane = 0;
                    ch_vec = (int64)0;
                }
                rem -= sz;
            }
            b64_head[eid] = cur;
            b64_cnt[eid] = rem;
        }
    }

    if (ch_lane > 0) {
        v_i32_st_tnsr_partial((int5){ch_base, 0, 0, 0, 0}, chunks, ch_vec, ch_lane - 1, 0);
    }
    if (sr_lane > 0) {
        v_i32_st_tnsr_partial((int5){sr_base, 0, 0, 0, 0}, src_rows, sr_vec, sr_lane - 1, 0);
    }

    // 5. Burst-store slot_rank[0..S-1] in 64-lane vector chunks (<= 8 stores for S <= 512)
#pragma clang loop unroll(disable)
    for (int base = 0; base < S; base += 64) {
        const int left = S - base;
        const int cnt = (left < 64) ? left : 64;
        int64 rk_vec = (int64)0;
#pragma clang loop unroll(disable)
        for (int k = 0; k < cnt; ++k) {
            rk_vec = v_i32_sel_eq_i32_b(lid, k, b64_slot_rank[base + k], rk_vec);
        }
        if (cnt == 64) {
            v_i32_st_tnsr((int5){base, 0, 0, 0, 0}, slot_rank, rk_vec);
        } else {
            v_i32_st_tnsr_partial((int5){base, 0, 0, 0, 0}, slot_rank, rk_vec, cnt - 1, 0);
        }
    }
}

void main(tensor topk_ids, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor u_s, tensor sh_w13_sint,
          tensor slot_rank, tensor src_rows, tensor chunks, tensor sh_act,
          int T, int flags, int max_chunk_srf) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 lid_u = read_lane_id_4b_b();
    const int64  lid   = (int64)lid_u;
    const uint64 l8    = lid_u & 7u;
    const uint64 gbit  = (lid_u & 8u) << 2;  // bit 5 (0x20) selects Group 1 in Gaudi2 v_f32_shuffle_b!
    const uint64 c4u   = ((l8 ^ 4u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c2u   = ((l8 ^ 2u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c1u   = ((l8 ^ 1u) | gbit | 0x80u) * 0x01010101u;
    const uchar256 c4  = *((const uchar256*)&c4u);
    const uchar256 c2  = *((const uchar256*)&c2u);
    const uchar256 c1  = *((const uchar256*)&c1u);

    const int do_shared  = flags & 1;
    const int descale_sh = (flags >> 1) & 1;
    const int skip_lpt   = (flags >> 2) & 1;
    const int max_chunk  = (max_chunk_srf >= 1 && max_chunk_srf <= 4) ? max_chunk_srf : 4;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        if (!skip_lpt && item == 0) {
            b64_build_lpt(topk_ids, slot_rank, src_rows, chunks, T, max_chunk, lid);
        } else {
            const int tok = skip_lpt ? item : (item - 1);
            if (do_shared && tok >= 0 && tok < T) {
                b64_shared_tok(x, sh_gate_w, sh_gu, u_s, sh_w13_sint, sh_act, tok, descale_sh, c4, c2, c1);
            }
        }
    }
}
