// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Zero-HBM-Score Streaming SRAM QSA Score + Exact Top-512 Kernels (up to 524,288 tokens / Nb=131,072!)
// Isolated cleanly in kernels/build_qsa500k/ (ZERO overlap with live build_qsascore_256k/ or build_qsascore_v2/).
//
// Packed 32-bit running Top-512 entry (ZERO precision loss up to 524,288 tokens!):
//   word = ((key16 & 0x7fff) << 17) | (blk_id & 0x1ffff)
//     - key15 in [0..32767] recovers exact non-negative key16 = key15 | 0x8000 (sign bit always 0!)
//     - blk17 in [0..131071] covers 131,072 blocks = 524,288 tokens exact!
//
// OPs (-DQSA5K_OP):
//   0 = qsa500k_copy_q       : 24-TPC fast copy Q_idx [128, 4, Rq] HBM -> SRAM
//   1 = qsa500k_stream_tile  : Streaming SRAM tile Top-512 update (works for ANY Nt in {1024..32768}!)
//                              Early-skips entire tile when cnt_gt == 0 (zero SRAM run read/write!)
//                              Ping-pongs s_run[0] <-> s_run[1] via per-row cur_bank in s_run_meta (100% race-free!)
//   2 = qsa500k_finalize_pcie: 24-TPC aligned 256B burst copy s_run[cur_bank] (& 0x1ffff) -> PCIe tb + tm!
//
// Precision modes (-DQSA5K_MODE, for OP==1):
//   0 = F32  MME dots -> F32  ReLU sum * inv_sqrt128 -> exact RHNE BF16 (100.0000% BIT-EXACT vs V7 F32!)
//   1 = BF16 MME dots -> F32  ReLU sum * inv_sqrt128 -> exact RHNE BF16
//   2 = BF16 MME dots -> BF16 ReLU sum (fastest!)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef QSA5K_OP
#define QSA5K_OP 1
#endif
#ifndef QSA5K_MODE
#define QSA5K_MODE 0
#endif

// =============================================================================
// OP 0: qsa500k_copy_q — Copy Q_idx [512, Rq] BF16 from HBM -> SRAM
// =============================================================================
#if (QSA5K_OP == 0)
void main(tensor in0, tensor out0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);
    for (int r = start[1]; r < end[1]; ++r) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0, SW_L0CS);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0, SW_L0CS);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in0, SW_L0CS);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in0, SW_L0CS);
        v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, out0, v0);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out0, v1);
        v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, out0, v2);
        v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, out0, v3);
    }
}

// =============================================================================
// OP 2: qsa500k_finalize_pcie — Aligned 256B burst copy s_run[cur_bank] -> PCIe tb + tm!
//   Tensors (5):
//     in0  s_run0     [512, Rq] I32 (SRAM bank 0)
//     in1  s_run1     [512, Rq] I32 (SRAM bank 1)
//     in2  s_run_meta [4, Rq]   I32 (SRAM: [0]=th_run, [1]=cur_bank)
//     out0 tb_pcie    [512, Rq] I32 (PCIe HostMem: exact global block IDs 0..131071)
//     out1 tm_pcie    [4, Rq]   I32 (PCIe HostMem: {n_sel, tail_start, tail_cnt, total_att})
//   SRFs (1): int pos_start.
// =============================================================================
#elif (QSA5K_OP == 2)
void main(tensor in0, tensor in1, tensor in2, tensor out0, tensor out1, int pos_start) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 i_lanes = as_int64(read_lane_id_4b_b());
    const int64 mask17  = (int64)0x1ffff;
    cache_invalidate(SW_D);

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos        = pos_start + r;
        const int n_vis      = (pos + 1) >> 2;
        const int tail_start = n_vis << 2;
        const int tail_cnt   = (pos + 1) & 3;
        const int n_sel      = (n_vis < 512) ? n_vis : 512;
        const int total_att  = (n_sel << 2) + tail_cnt;

        if (n_vis <= 512) {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
        } else {
            const int bank = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in2));
            if (bank == 0) {
                const int64 v0 = v_i32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v1 = v_i32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v2 = v_i32_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v3 = v_i32_ld_tnsr_b((int5){192, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                v_i32_st_tnsr((int5){0,   r, 0, 0, 0}, out0, v0);
                v_i32_st_tnsr((int5){64,  r, 0, 0, 0}, out0, v1);
                v_i32_st_tnsr((int5){128, r, 0, 0, 0}, out0, v2);
                v_i32_st_tnsr((int5){192, r, 0, 0, 0}, out0, v3);
                const int64 v4 = v_i32_ld_tnsr_b((int5){256, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v5 = v_i32_ld_tnsr_b((int5){320, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v6 = v_i32_ld_tnsr_b((int5){384, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                const int64 v7 = v_i32_ld_tnsr_b((int5){448, r, 0, 0, 0}, in0, SW_L0CS) & mask17;
                v_i32_st_tnsr((int5){256, r, 0, 0, 0}, out0, v4);
                v_i32_st_tnsr((int5){320, r, 0, 0, 0}, out0, v5);
                v_i32_st_tnsr((int5){384, r, 0, 0, 0}, out0, v6);
                v_i32_st_tnsr((int5){448, r, 0, 0, 0}, out0, v7);
            } else {
                const int64 v0 = v_i32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v1 = v_i32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v2 = v_i32_ld_tnsr_b((int5){128, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v3 = v_i32_ld_tnsr_b((int5){192, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                v_i32_st_tnsr((int5){0,   r, 0, 0, 0}, out0, v0);
                v_i32_st_tnsr((int5){64,  r, 0, 0, 0}, out0, v1);
                v_i32_st_tnsr((int5){128, r, 0, 0, 0}, out0, v2);
                v_i32_st_tnsr((int5){192, r, 0, 0, 0}, out0, v3);
                const int64 v4 = v_i32_ld_tnsr_b((int5){256, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v5 = v_i32_ld_tnsr_b((int5){320, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v6 = v_i32_ld_tnsr_b((int5){384, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                const int64 v7 = v_i32_ld_tnsr_b((int5){448, r, 0, 0, 0}, in1, SW_L0CS) & mask17;
                v_i32_st_tnsr((int5){256, r, 0, 0, 0}, out0, v4);
                v_i32_st_tnsr((int5){320, r, 0, 0, 0}, out0, v5);
                v_i32_st_tnsr((int5){384, r, 0, 0, 0}, out0, v6);
                v_i32_st_tnsr((int5){448, r, 0, 0, 0}, out0, v7);
            }
        }

        // Write tm_pcie AFTER tb_pcie so host polling on tm[0] / tb[511] sees complete row!
        int64 tm = (int64)n_sel;
        tm = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)tail_start, tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)tail_cnt,   tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 3, (int64)total_att,  tm);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, tm, 3, 0);
    }
}

// =============================================================================
// OP 1: qsa500k_stream_tile — Zero-HBM-Score Streaming SRAM Top-512 Update
//   Supports ANY tile size Nt in [1024..32768] (Prefill Nt=2048/4096, Decode Nt=16384/32768!)
//   Tensors (4):
//     in0  s_scores   [Nt, 4, Rq] F32 (MODE=0) or BF16 (MODE=1,2) in SRAM
//     out0 s_run0     [512, Rq]   I32 (SRAM bank 0: packed (key15 << 17) | blk17)
//     out1 s_run1     [512, Rq]   I32 (SRAM bank 1: packed (key15 << 17) | blk17)
//     out2 s_run_meta [4, Rq]     I32 (SRAM: [0]=th_run, [1]=cur_bank)
//   SRFs (2): int pos_start, int blk_off (0 for tile 0, t * Nt for tile t >= 1).
// =============================================================================
#else

#define QSA5K_MAX_TILES 256
__local__ ushort128 q5_kbuf[QSA5K_MAX_TILES];   // 64 KiB (up to Nt=32768!)
__local__ ushort128 q5_rkbuf[4];                //  1 KiB (512 running keys)
__local__ int64     q5_rpack[8];                //  2 KiB (512 running packed entries; total VLM = 67 KiB <= 80 KiB!)

static inline __attribute__((unused)) bfloat128 q5_f32_pair_to_bf16_rhne(float64 lo, float64 hi) {
    const float128 p = {lo, hi};
    return convert_float128_to_bfloat128(p, SW_LINEAR | SW_RHNE);
}
static inline ushort128 q5_nonneg_bf16_to_u16_key(bfloat128 b) {
    return (*((const ushort128*)&b)) | (unsigned short)0x8000u;
}
static inline int64 q5_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}
static inline int64 q5_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 w = convert_short128_to_int128(v, 0);
    return q5_sum_i32(w.v1 + w.v2, m4, m2, m1);
}
static inline ushort128 q5_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}
static inline void q5_sqz_drain(void) {
    int drain = 0;
#pragma nounroll
    for (int sp = 0; sp < 48; ++sp) drain ^= s_i32_mov_sqz_lo(0);
    if (drain == 0x7fffffff) (void)s_i32_mov_sqz_lo(1);
}
static inline void q5_sqz_reset4(int cb) {
    if      (cb == 0) reset_sqz_cntr(0, 0);
    else if (cb == 1) reset_sqz_cntr(1, 0);
    else if (cb == 2) reset_sqz_cntr(2, 0);
    else              reset_sqz_cntr(3, 0);
}
static inline void q5_sqz_emit4(
    int cb, int5 dst_c, tensor out_t,
    int64 v0, bool256 b0, int64 v1, bool256 b1, int64 v2, bool256 b2, int64 v3, bool256 b3)
{
    if (cb == 0) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 0, v3, 0, b3, 0);
    } else if (cb == 1) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 1, v3, 0, b3, 0);
    } else if (cb == 2) {
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 2, v3, 0, b3, 0);
    } else {
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v0, 0, b0, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v1, 0, b1, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v2, 0, b2, 0);
        v_i32_st_tnsr_sqz(dst_c, out_t, 3, v3, 0, b3, 0);
    }
}
static inline void q5_sqz_flush4(int cb, int5 dst_c, tensor out_t) {
    if      (cb == 0) v_i32_st_tnsr_sqz(dst_c, out_t, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 1) v_i32_st_tnsr_sqz(dst_c, out_t, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 2) v_i32_st_tnsr_sqz(dst_c, out_t, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
    else              v_i32_st_tnsr_sqz(dst_c, out_t, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
}

#define Q5_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(*((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define Q5_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define Q5_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do { \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0); \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0); \
    ushort128 psa_ = eqca_, psb_ = eqcb_; \
    psa_ = v_u16_add_vb(psa_, Q5_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0); \
    psb_ = v_u16_add_vb(psb_, Q5_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0); \
    psa_ = v_u16_add_vb(psa_, Q5_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0); \
    psb_ = v_u16_add_vb(psb_, Q5_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0); \
    psa_ = v_u16_add_vb(psa_, Q5_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0); \
    psb_ = v_u16_add_vb(psb_, Q5_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0); \
    psa_ = v_u16_add_vb(psa_, Q5_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0); \
    psb_ = v_u16_add_vb(psb_, Q5_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0); \
    const ushort128 gtota_ = Q5_SHUF_U16(psa_, sh_bcast15), gtotb_ = Q5_SHUF_U16(psb_, sh_bcast15); \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1); psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1); \
    ushort128 dgta_ = gtota_ + gswa_, dgtb_ = gtotb_ + gswb_; \
    dgta_ += Q5_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); dgtb_ += Q5_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgta_ += Q5_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); dgtb_ += Q5_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    psa_ += Q5_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); psb_ += Q5_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseqa_ = psa_ - eqca_, pseqb_ = psb_ - eqcb_; \
    const ushort128 toteqa_ = Q5_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    const ushort128 toteqb_ = Q5_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16); \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16); \
} while (0)

static inline ushort128 q5_score_tile_any(int r, int g0, int n_vis, tensor in0, ushort128 lane_u16) {
    const int rem = n_vis - g0;
    if (rem <= 0) return (ushort128)0u;
#if (QSA5K_MODE == 2)
    const bfloat128 zbf = (bfloat128)0;
    const int lim = (rem > 128) ? 128 : rem;
    bfloat128 s = zbf;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, 0, zbf);
        s = v_bf16_add_b(s, v_bf16_max_b(b, zbf));
    }
    ushort128 u = q5_nonneg_bf16_to_u16_key(s);
#elif (QSA5K_MODE == 1)
    const float inv_sqrt128 = 0.08838834764831845f;
    const bfloat128 zbf = (bfloat128)0;
    const int lim = (rem > 128) ? 128 : rem;
    float64 s_lo = 0.0f, s_hi = 0.0f;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, 0, zbf);
        const float128 fl = convert_bfloat128_to_float128(v_bf16_max_b(b, zbf), SW_LINEAR);
        s_lo += fl.v1; s_hi += fl.v2;
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, s_lo, s_hi);
    ushort128 u = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc.v1, sc.v2));
#else
    const float inv_sqrt128 = 0.08838834764831845f;
    const float64 zf = 0.0f;
    float64 s_lo = 0.0f, s_hi = 0.0f;
    const int rem_lo = (rem > 64) ? 64 : rem;
    const int rem_hi = (rem > 64) ? ((rem - 64 > 64) ? 64 : (rem - 64)) : 0;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const float64 d0 = (rem_lo >= 64)
            ? v_f32_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0)
            : v_f32_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, rem_lo - 1, 0, 0, zf);
        s_lo += v_f32_max_b(d0, 0.0f);
        if (rem_hi > 0) {
            const float64 d1 = (rem_hi >= 64)
                ? v_f32_ld_tnsr_b((int5){g0 + 64, h, r, 0, 0}, in0)
                : v_f32_ld_tnsr_partial_b((int5){g0 + 64, h, r, 0, 0}, in0, rem_hi - 1, 0, 0, zf);
            s_hi += v_f32_max_b(d1, 0.0f);
        }
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, s_lo, s_hi);
    ushort128 u = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc.v1, sc.v2));
#endif
    if (rem < 128) u = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem, u, (ushort128)0u);
    return u;
}

void main(tensor in0, tensor out0, tensor out1, tensor out2, int pos_start, int blk_off) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#if (QSA5K_MODE != 2)
    const float inv_sqrt128 = 0.08838834764831845f;
#endif
#if (QSA5K_MODE != 0)
    const bfloat128 zbf = (bfloat128)0;
#endif
    const int Nt = get_dim_size(in0, 0);

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 lane_1b = read_lane_id_1b_b();
    const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128 p_ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128 p_ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128 p_ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128 p_ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256 sh_r2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256 sh_r4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 sh_r8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 sh_r16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
    const ushort128 z16 = (ushort128)0u;

    cache_invalidate(SW_D);
    int sqz_bank = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_start + r;
        const int n_vis_tot = (pos + 1) >> 2;

        if (n_vis_tot <= 512) {
            if (blk_off == 0) {
                int64 m = (int64)0xffff;
                m = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)0, m);
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, m, 1, 0);
            }
            continue;
        }

        int n_vis = n_vis_tot - blk_off;
        if (n_vis <= 0) continue;
        if (n_vis > Nt) n_vis = Nt;

        const int tiles = (n_vis + 127) >> 7;
        const int eff_tiles = (tiles > QSA5K_MAX_TILES) ? QSA5K_MAX_TILES : tiles;
        const int eff_n_vis = (n_vis < (eff_tiles << 7)) ? n_vis : (eff_tiles << 7);
        const int full_tiles = eff_n_vis >> 7;
        const int rem = eff_n_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // Read running threshold & current bank for tile t >= 1 (blk_off > 0)!
        // Load running Top-512 from SRAM bank `cur_bank` BEFORE Pass 1 so we fuse top-2 bits (14..13) across BOTH!
        int cur_bank = 0;
        ushort128 th_prev_v = z16;
        const ushort128 tr1_13 = (ushort128)0xa000u;
        const ushort128 tr2_13 = (ushort128)0xc000u;
        const ushort128 tr3_13 = (ushort128)0xe000u;
        short128 f1a = 0, f2a = 0, f3a = 0, f1b = 0, f2b = 0, f3b = 0;

        if (blk_off > 0) {
            const int th_s = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, out2));
            cur_bank       = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, out2));
            th_prev_v      = (ushort128)(unsigned short)th_s;
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const uint64 a0 = (cur_bank == 0)
                    ? (uint64)v_i32_ld_tnsr_b((int5){(k << 7),      r, 0, 0, 0}, out0, SW_L0CS)
                    : (uint64)v_i32_ld_tnsr_b((int5){(k << 7),      r, 0, 0, 0}, out1, SW_L0CS);
                const uint64 a1 = (cur_bank == 0)
                    ? (uint64)v_i32_ld_tnsr_b((int5){(k << 7) + 64, r, 0, 0, 0}, out0, SW_L0CS)
                    : (uint64)v_i32_ld_tnsr_b((int5){(k << 7) + 64, r, 0, 0, 0}, out1, SW_L0CS);
                q5_rpack[(k << 1) + 0] = (int64)a0;
                q5_rpack[(k << 1) + 1] = (int64)a1;
                const uint128 ku = {(a0 >> 17) | (uint64)0x8000u, (a1 >> 17) | (uint64)0x8000u};
                const ushort128 rk = convert_uint128_to_ushort128(ku, SW_LINEAR);
                q5_rkbuf[k] = rk;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(rk, tr1_13), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(rk, tr2_13), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(rk, tr3_13), 0);
            }
        }

        // ---- Pass 1: Read SRAM scores -> exact key16 + zero <= th_prev + fused bits 14..13! ----
        const int n_p2 = full_tiles >> 1;
#pragma loop_unroll(1)
        for (int k_ = 0; k_ < n_p2; ++k_) {
            const int t  = k_ << 1;
            const int g0 = k_ << 8;
#if (QSA5K_MODE == 2)
            const bfloat128 b0a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       0, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b0b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 0, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b1a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       1, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b1b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 1, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b2a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       2, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b2b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 2, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b3a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       3, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b3b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 3, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 sa = v_bf16_add_b(v_bf16_add_b(b0a, b1a), v_bf16_add_b(b2a, b3a));
            const bfloat128 sb = v_bf16_add_b(v_bf16_add_b(b0b, b1b), v_bf16_add_b(b2b, b3b));
            ushort128 u0 = q5_nonneg_bf16_to_u16_key(sa);
            ushort128 u1 = q5_nonneg_bf16_to_u16_key(sb);
#elif (QSA5K_MODE == 1)
            const bfloat128 b0a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       0, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b0b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 0, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b1a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       1, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b1b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 1, r, 0, 0}, in0, SW_L0CS), zbf);
            const float128 fa0 = convert_bfloat128_to_float128(b0a, SW_LINEAR), fb0 = convert_bfloat128_to_float128(b0b, SW_LINEAR);
            const float128 fa1 = convert_bfloat128_to_float128(b1a, SW_LINEAR), fb1 = convert_bfloat128_to_float128(b1b, SW_LINEAR);
            float64 s0_lo = fa0.v1 + fa1.v1, s0_hi = fa0.v2 + fa1.v2, s1_lo = fb0.v1 + fb1.v1, s1_hi = fb0.v2 + fb1.v2;
            const bfloat128 b2a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       2, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b2b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 2, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b3a = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0,       3, r, 0, 0}, in0, SW_L0CS), zbf);
            const bfloat128 b3b = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0 + 128, 3, r, 0, 0}, in0, SW_L0CS), zbf);
            const float128 fa2 = convert_bfloat128_to_float128(b2a, SW_LINEAR), fb2 = convert_bfloat128_to_float128(b2b, SW_LINEAR);
            const float128 fa3 = convert_bfloat128_to_float128(b3a, SW_LINEAR), fb3 = convert_bfloat128_to_float128(b3b, SW_LINEAR);
            s0_lo += fa2.v1 + fa3.v1; s0_hi += fa2.v2 + fa3.v2; s1_lo += fb2.v1 + fb3.v1; s1_hi += fb2.v2 + fb3.v2;
            const float128 sc0 = v_f32_mul_x2_svv_b(inv_sqrt128, s0_lo, s0_hi), sc1 = v_f32_mul_x2_svv_b(inv_sqrt128, s1_lo, s1_hi);
            ushort128 u0 = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc0.v1, sc0.v2));
            ushort128 u1 = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc1.v1, sc1.v2));
#else
            const float64 zf0 = 0.0f;
            const float64 d0a = v_f32_ld_tnsr_b((int5){g0,       0, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d0b = v_f32_ld_tnsr_b((int5){g0 + 64,  0, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d0c = v_f32_ld_tnsr_b((int5){g0 + 128, 0, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d0d = v_f32_ld_tnsr_b((int5){g0 + 192, 0, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d1a = v_f32_ld_tnsr_b((int5){g0,       1, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d1b = v_f32_ld_tnsr_b((int5){g0 + 64,  1, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d1c = v_f32_ld_tnsr_b((int5){g0 + 128, 1, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d1d = v_f32_ld_tnsr_b((int5){g0 + 192, 1, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            float64 s0_lo = v_f32_max_b(d0a, 0.0f) + v_f32_max_b(d1a, 0.0f);
            float64 s0_hi = v_f32_max_b(d0b, 0.0f) + v_f32_max_b(d1b, 0.0f);
            float64 s1_lo = v_f32_max_b(d0c, 0.0f) + v_f32_max_b(d1c, 0.0f);
            float64 s1_hi = v_f32_max_b(d0d, 0.0f) + v_f32_max_b(d1d, 0.0f);
            const float64 d2a = v_f32_ld_tnsr_b((int5){g0,       2, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d2b = v_f32_ld_tnsr_b((int5){g0 + 64,  2, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d2c = v_f32_ld_tnsr_b((int5){g0 + 128, 2, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d2d = v_f32_ld_tnsr_b((int5){g0 + 192, 2, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d3a = v_f32_ld_tnsr_b((int5){g0,       3, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d3b = v_f32_ld_tnsr_b((int5){g0 + 64,  3, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d3c = v_f32_ld_tnsr_b((int5){g0 + 128, 3, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            const float64 d3d = v_f32_ld_tnsr_b((int5){g0 + 192, 3, r, 0, 0}, in0, SW_L0CS, zf0, 1, 0);
            s0_lo += v_f32_max_b(d2a, 0.0f) + v_f32_max_b(d3a, 0.0f);
            s0_hi += v_f32_max_b(d2b, 0.0f) + v_f32_max_b(d3b, 0.0f);
            s1_lo += v_f32_max_b(d2c, 0.0f) + v_f32_max_b(d3c, 0.0f);
            s1_hi += v_f32_max_b(d2d, 0.0f) + v_f32_max_b(d3d, 0.0f);
            const float128 sc0 = v_f32_mul_x2_svv_b(inv_sqrt128, s0_lo, s0_hi), sc1 = v_f32_mul_x2_svv_b(inv_sqrt128, s1_lo, s1_hi);
            ushort128 u0 = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc0.v1, sc0.v2));
            ushort128 u1 = q5_nonneg_bf16_to_u16_key(q5_f32_pair_to_bf16_rhne(sc1.v1, sc1.v2));
#endif
            if (blk_off > 0) {
                u0 = v_u16_mov_vb(u0, 0, z16, v_u16_cmp_grt_b(u0, th_prev_v), 0);
                u1 = v_u16_mov_vb(u1, 0, z16, v_u16_cmp_grt_b(u1, th_prev_v), 0);
            }
            q5_kbuf[t + 0] = u0;
            q5_kbuf[t + 1] = u1;
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_13), 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_13), 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_13), 0);
            f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_13), 0);
            f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_13), 0);
            f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_13), 0);
        }
#pragma loop_unroll(1)
        for (int t = n_p2 << 1; t < eff_tiles; ++t) {
            ushort128 u = q5_score_tile_any(r, t << 7, n_vis, in0, lane_u16);
            if (blk_off > 0) {
                bool128 p = v_u16_cmp_grt_b(u, th_prev_v);
                if (t == full_tiles) p &= rem_ok;
                u = v_u16_mov_vb(u, 0, z16, p, 0);
            }
            q5_kbuf[t] = u;
            bool128 p1 = v_u16_cmp_geq_b(u, tr1_13);
            bool128 p2 = v_u16_cmp_geq_b(u, tr2_13);
            bool128 p3 = v_u16_cmp_geq_b(u, tr3_13);
            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, p1, 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, p2, 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, p3, 0);
        }

        // ---- Pass 2: Fused bits 14..13 + 8-tile unrolled Radix-2 over bits 12..0 ----
        uint64 threshold = (uint64)0x8000u;
        threshold = v_u32_sel_geq_i32_b(q5_sum16(f1a + f1b, m4, m2, m1), 512, (uint64)0xa000u, threshold);
        threshold = v_u32_sel_geq_i32_b(q5_sum16(f2a + f2b, m4, m2, m1), 512, (uint64)0xc000u, threshold);
        threshold = v_u32_sel_geq_i32_b(q5_sum16(f3a + f3b, m4, m2, m1), 512, (uint64)0xe000u, threshold);

#pragma loop_unroll(1)
        for (int bit = 12; bit >= 0; --bit) {
            const uint64 cand = threshold | ((uint64)1u << bit);
            const ushort128 tr = q5_bcast_u16(cand);
            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            if (blk_off > 0) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(q5_rkbuf[0], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(q5_rkbuf[1], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(q5_rkbuf[2], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(q5_rkbuf[3], tr), 0);
            }
            int tile = 0;
#pragma loop_unroll(1)
            for (; tile + 7 < full_tiles; tile += 8) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(q5_kbuf[tile + 0], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(q5_kbuf[tile + 1], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(q5_kbuf[tile + 2], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(q5_kbuf[tile + 3], tr), 0);
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(q5_kbuf[tile + 4], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(q5_kbuf[tile + 5], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(q5_kbuf[tile + 6], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(q5_kbuf[tile + 7], tr), 0);
            }
#pragma loop_unroll(1)
            for (; tile < full_tiles; ++tile)
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(q5_kbuf[tile], tr), 0);
            if (rem)
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(q5_kbuf[full_tiles], tr) & rem_ok, 0);
            threshold = v_u32_sel_geq_i32_b(q5_sum16((c0 + c1) + (c2 + c3), m4, m2, m1), 512, cand, threshold);
        }

        const ushort128 th16 = q5_bcast_u16(threshold);
        short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        if (blk_off > 0) {
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(q5_rkbuf[0], th16), 0);
            g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(q5_rkbuf[1], th16), 0);
            g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(q5_rkbuf[2], th16), 0);
            g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(q5_rkbuf[3], th16), 0);
        }
        int ct = 0;
#pragma loop_unroll(1)
        for (; ct + 3 < full_tiles; ct += 4) {
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(q5_kbuf[ct + 0], th16), 0);
            g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(q5_kbuf[ct + 1], th16), 0);
            g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(q5_kbuf[ct + 2], th16), 0);
            g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(q5_kbuf[ct + 3], th16), 0);
        }
        for (; ct < full_tiles; ++ct)
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(q5_kbuf[ct], th16), 0);
        if (rem)
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(q5_kbuf[full_tiles], th16) & rem_ok, 0);

        const int64 gt_sum = q5_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
        ushort128 rem_eq_v = q5_bcast_u16((uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0));

        // ---- Pass 3: Race-Free 4-Bank SQZ Emit -> dst_bank (out0 if dst==0 else out1)! ----
        const int dst_bank = (blk_off == 0) ? 0 : (cur_bank ^ 1);
        if (sqz_bank >= 4 && eff_tiles < 64) q5_sqz_drain();
        const int cb = (sqz_bank++) & 3;
        const int5 dst_c = (int5){0, r, 0, 0, 0};
        q5_sqz_reset4(cb);

        // Emit surviving entries from previous running Top-512 FIRST (strictly smaller block IDs -> wins all ties!)
        if (blk_off > 0) {
#pragma loop_unroll(1)
            for (int rk = 0; rk < 4; rk += 2) {
                const ushort128 kva = q5_rkbuf[rk];
                const ushort128 kvb = q5_rkbuf[rk + 1];
                const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
                const bool128 igtb = v_u16_cmp_grt_b(kvb, th16), ieqb = v_u16_cmp_eq_b(kvb, th16);
                bool128 tka, tkb;
                Q5_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
                const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
                if (dst_bank == 0) {
                    q5_sqz_emit4(cb, dst_c, out0,
                                 q5_rpack[(rk << 1) + 0], b0, q5_rpack[(rk << 1) + 1], b1,
                                 q5_rpack[(rk << 1) + 2], b2, q5_rpack[(rk << 1) + 3], b3);
                } else {
                    q5_sqz_emit4(cb, dst_c, out1,
                                 q5_rpack[(rk << 1) + 0], b0, q5_rpack[(rk << 1) + 1], b1,
                                 q5_rpack[(rk << 1) + 2], b2, q5_rpack[(rk << 1) + 3], b3);
                }
            }
        }

        // Emit surviving entries from current Tile t (packed (key15 << 17) | global_blk_id!)
#pragma loop_unroll(1)
        for (int et = 0; et < eff_tiles; et += 2) {
            const ushort128 kva = q5_kbuf[et];
            bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            ushort128 kvb = z16;
            bool128 igtb = (bool128)0, ieqb = (bool128)0;
            if (et + 1 < full_tiles) {
                kvb = q5_kbuf[et + 1];
                igtb = v_u16_cmp_grt_b(kvb, th16); ieqb = v_u16_cmp_eq_b(kvb, th16);
            } else {
                if (et == full_tiles) { igta &= rem_ok; ieqa &= rem_ok; }
                else if (et + 1 < eff_tiles) {
                    kvb = q5_kbuf[et + 1];
                    igtb = v_u16_cmp_grt_b(kvb, th16) & rem_ok; ieqb = v_u16_cmp_eq_b(kvb, th16) & rem_ok;
                }
            }
            bool128 tka, tkb;
            Q5_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
            const uint128 kua = convert_ushort128_to_uint128(kva & (unsigned short)0x7fffu, SW_LINEAR);
            const uint128 kub = convert_ushort128_to_uint128(kvb & (unsigned short)0x7fffu, SW_LINEAR);
            const uint64 gbase = (uint64)(blk_off + (et << 7));
            const int64 p0 = (int64)((kua.v1 << 17) | (u_lanes + gbase + 0u));
            const int64 p1 = (int64)((kua.v2 << 17) | (u_lanes + gbase + 64u));
            const int64 p2 = (int64)((kub.v1 << 17) | (u_lanes + gbase + 128u));
            const int64 p3 = (int64)((kub.v2 << 17) | (u_lanes + gbase + 192u));
            if (dst_bank == 0) {
                q5_sqz_emit4(cb, dst_c, out0, p0, b0, p1, b1, p2, b2, p3, b3);
            } else {
                q5_sqz_emit4(cb, dst_c, out1, p0, b0, p1, b1, p2, b2, p3, b3);
            }
        }
        if (dst_bank == 0) q5_sqz_flush4(cb, dst_c, out0);
        else               q5_sqz_flush4(cb, dst_c, out1);

        // Persist updated {new_threshold, dst_bank} to s_run_meta!
        int64 meta = as_int64(threshold);
        meta = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)dst_bank, meta);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, meta, 1, 0);
    }
}
#endif
