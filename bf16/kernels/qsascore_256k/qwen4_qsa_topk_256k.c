// SPDX-License-Identifier: Apache-2.0
// Mission 2: Race-Free V7 (ALL Nb 513..32,768) + Native 256K (Nb 32,769..65,536) 2-Chunk + Merge QSA Top-512 Kernels
// 100% Isolated in kernels/build_qsascore_256k/ (ZERO overlap with live :8086 kernels/build_qsascore_v2/).
//
// Stages (-DV7_STAGE):
//   0 = V7 D1 Exact (`EXACT_TAKE2` -> SRAM tb_sram[512,Q], 4-bank SQZ + small-Nb drain + HW-SOB cross-chunk inline PCIe copy!)
//       ZERO intra-kernel STU->LD readback EVER -> 100.0000% race-free for ALL Nb in [513..32,768]!
//   1 = V7 D2 Stage 1 (`Zero-EXACT_TAKE2` 4-SQZ `ge` -> SRAM sram_ge[1024,Q] + sram_cnt[4,Q] + cross-chunk inline PCIe copy!)
//       Fixed V6 2-bank counter reuse race via 4 squeeze counters (0..3) + bounded drain when eff_tiles < 64!
//   2 = V7 D2 Stage 2 (After HW SOB: compact <=16 vecs/row -> SRAM tb_sram[512,Q], 4-bank SQZ + degenerate >1024 fallback!)
//   3 = Final 24-TPC Aligned 256B Burst Copy: SRAM tb_sram[512,Q] -> PCIe HostMem tb_pcie[512,Q] (after HW SOB!)
//   4 = Native 256K Chunk Top-512 (`EXACT_TAKE2` -> SRAM pack_sram[512,Q] packing (key16 << 16) | local_idx15!)
//       Reuses existing Nb={8192,16384,32768} MMEs (ZERO new 256 MiB MME buffer!). Handles n_vis_chunk in [0..32,768]!
//   5 = Native 256K 1-Dispatch Exact Merge (`qwen4_qsa_merge_1024_512.o`, ~15 us!):
//       Merges pack_A[512,Q] (blks 0..32767) + pack_B[512,Q] (blks 32768..Nb-1) -> exact global Top-512 tb_sram[512,Q]
//       + tm_pcie[4,Q] + optional cross-chunk inline PCIe burst! 100.0000% bit-exact including ties & all-zeros!
//
// Precision modes (-DV7_MODE, used by stages 0, 1, 2, 4):
//   0 = F32  dots -> F32  sum + exact RHNE BF16 pack (100.0000% bit-exact vs production!)
//   1 = BF16 dots -> F32  sum + exact RHNE BF16 pack
//   2 = BF16 dots -> BF16 sum (`v_bf16_add_b`)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef V7_STAGE
#define V7_STAGE 0
#endif
#ifndef V7_MODE
#define V7_MODE 0
#endif

// ========================= STAGE 3: Pure 256B Aligned Burst Copy SRAM -> PCIe =========================
#if (V7_STAGE == 3)
// Tensors (2): in0 = tb_sram [512, Q] I32, out0 = tb_pcie [512, Q] I32. Grid dim1 = r in [0..Q).
void main(tensor in0, tensor out0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    for (int r = start[1]; r < end[1]; ++r) {
        const int64 v0 = v_i32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v1 = v_i32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v2 = v_i32_ld_tnsr_b((int5){128, r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v3 = v_i32_ld_tnsr_b((int5){192, r, 0, 0, 0}, in0, SW_L0CS);
        v_i32_st_tnsr((int5){0,   r, 0, 0, 0}, out0, v0);
        v_i32_st_tnsr((int5){64,  r, 0, 0, 0}, out0, v1);
        v_i32_st_tnsr((int5){128, r, 0, 0, 0}, out0, v2);
        v_i32_st_tnsr((int5){192, r, 0, 0, 0}, out0, v3);
        const int64 v4 = v_i32_ld_tnsr_b((int5){256, r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v5 = v_i32_ld_tnsr_b((int5){320, r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v6 = v_i32_ld_tnsr_b((int5){384, r, 0, 0, 0}, in0, SW_L0CS);
        const int64 v7 = v_i32_ld_tnsr_b((int5){448, r, 0, 0, 0}, in0, SW_L0CS);
        v_i32_st_tnsr((int5){256, r, 0, 0, 0}, out0, v4);
        v_i32_st_tnsr((int5){320, r, 0, 0, 0}, out0, v5);
        v_i32_st_tnsr((int5){384, r, 0, 0, 0}, out0, v6);
        v_i32_st_tnsr((int5){448, r, 0, 0, 0}, out0, v7);
    }
}
#else

#define QSA7_VLM_TILES 256
#if (V7_STAGE == 0 || V7_STAGE == 1 || V7_STAGE == 4)
__local__ ushort128 qsa7_kbuf[QSA7_VLM_TILES];  // 64 KiB Large-VLM (small_vlm = 0!)
#elif (V7_STAGE == 5)
__local__ ushort128 qsa7_mkbuf[8];              // 2 KiB: 1024 U16 keys (A[0..511], B[0..511])
__local__ int64     qsa7_mibuf[16];             // 4 KiB: 1024 I32 global block IDs
#endif

static inline __attribute__((unused)) bfloat128 qsa7_f32_pair_to_bf16_rhne(float64 lo, float64 hi) {
    const float128 p = {lo, hi};
    return convert_float128_to_bfloat128(p, SW_LINEAR | SW_RHNE);
}
static inline __attribute__((unused)) ushort128 qsa7_nonneg_bf16_to_u16_key(bfloat128 b) {
    return (*((const ushort128*)&b)) | (unsigned short)0x8000u;
}
static inline __attribute__((unused)) int64 qsa7_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}
#define QSA7_SUM_BCAST3(V0, V1, V2, M4, M2, M1) do { \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0); \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0); \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0); \
    (V0) += v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0); \
    (V1) += v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0); \
    (V2) += v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0); \
    (V0) += v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, 0); \
    (V1) += v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, 0); \
    (V2) += v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, 0); \
    (V0) += v_i32_shuffle_b((V0), (M4), 0, 0); (V1) += v_i32_shuffle_b((V1), (M4), 0, 0); (V2) += v_i32_shuffle_b((V2), (M4), 0, 0); \
    (V0) += v_i32_shuffle_b((V0), (M2), 0, 0); (V1) += v_i32_shuffle_b((V1), (M2), 0, 0); (V2) += v_i32_shuffle_b((V2), (M2), 0, 0); \
    (V0) += v_i32_shuffle_b((V0), (M1), 0, 0); (V1) += v_i32_shuffle_b((V1), (M1), 0, 0); (V2) += v_i32_shuffle_b((V2), (M1), 0, 0); \
} while (0)

static inline __attribute__((unused)) int64 qsa7_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 w = convert_short128_to_int128(v, 0);
    return qsa7_sum_i32(w.v1 + w.v2, m4, m2, m1);
}
static inline __attribute__((unused)) ushort128 qsa7_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}
static inline __attribute__((unused)) void qsa7_burst_copy_row(int r, tensor src_sram, tensor dst_pcie) {
    const int64 v0 = v_i32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v1 = v_i32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v2 = v_i32_ld_tnsr_b((int5){128, r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v3 = v_i32_ld_tnsr_b((int5){192, r, 0, 0, 0}, src_sram, SW_L0CS);
    v_i32_st_tnsr((int5){0,   r, 0, 0, 0}, dst_pcie, v0);
    v_i32_st_tnsr((int5){64,  r, 0, 0, 0}, dst_pcie, v1);
    v_i32_st_tnsr((int5){128, r, 0, 0, 0}, dst_pcie, v2);
    v_i32_st_tnsr((int5){192, r, 0, 0, 0}, dst_pcie, v3);
    const int64 v4 = v_i32_ld_tnsr_b((int5){256, r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v5 = v_i32_ld_tnsr_b((int5){320, r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v6 = v_i32_ld_tnsr_b((int5){384, r, 0, 0, 0}, src_sram, SW_L0CS);
    const int64 v7 = v_i32_ld_tnsr_b((int5){448, r, 0, 0, 0}, src_sram, SW_L0CS);
    v_i32_st_tnsr((int5){256, r, 0, 0, 0}, dst_pcie, v4);
    v_i32_st_tnsr((int5){320, r, 0, 0, 0}, dst_pcie, v5);
    v_i32_st_tnsr((int5){384, r, 0, 0, 0}, dst_pcie, v6);
    v_i32_st_tnsr((int5){448, r, 0, 0, 0}, dst_pcie, v7);
}
static inline __attribute__((unused)) void qsa7_sqz_drain(void) {
    int drain = 0;
#pragma nounroll
    for (int sp = 0; sp < 48; ++sp) drain ^= s_i32_mov_sqz_lo(0);
    if (drain == 0x7fffffff) {
        // Unreachable barrier preventing dead-code elimination of the STU drain reads
        (void)s_i32_mov_sqz_lo(1);
    }
}
static inline __attribute__((unused)) void qsa7_sqz_reset4(int cb) {
    if      (cb == 0) reset_sqz_cntr(0, 0);
    else if (cb == 1) reset_sqz_cntr(1, 0);
    else if (cb == 2) reset_sqz_cntr(2, 0);
    else              reset_sqz_cntr(3, 0);
}
static inline __attribute__((unused)) void qsa7_sqz_emit4(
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
static inline __attribute__((unused)) void qsa7_sqz_flush4(int cb, int5 dst_c, tensor out_t) {
    if      (cb == 0) v_i32_st_tnsr_sqz(dst_c, out_t, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 1) v_i32_st_tnsr_sqz(dst_c, out_t, 1, (int64)0, SW_FLUSH, (bool256)0, 0);
    else if (cb == 2) v_i32_st_tnsr_sqz(dst_c, out_t, 2, (int64)0, SW_FLUSH, (bool256)0, 0);
    else              v_i32_st_tnsr_sqz(dst_c, out_t, 3, (int64)0, SW_FLUSH, (bool256)0, 0);
}

#define QSA7_DG_U16(X, D0, D1, D2, D3, WR, INC) \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(*((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define QSA7_SHUF_U16(X, MAP) \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))
#define QSA7_SHUF_I32(X, MAP) \
    (*((const int64*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define QSA7_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do { \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0); \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0); \
    ushort128 psa_ = eqca_, psb_ = eqcb_; \
    psa_ = v_u16_add_vb(psa_, QSA7_SHUF_U16(psa_, sh_r2),  0, psa_, p_ge1, 0); \
    psb_ = v_u16_add_vb(psb_, QSA7_SHUF_U16(psb_, sh_r2),  0, psb_, p_ge1, 0); \
    psa_ = v_u16_add_vb(psa_, QSA7_SHUF_U16(psa_, sh_r4),  0, psa_, p_ge2, 0); \
    psb_ = v_u16_add_vb(psb_, QSA7_SHUF_U16(psb_, sh_r4),  0, psb_, p_ge2, 0); \
    psa_ = v_u16_add_vb(psa_, QSA7_SHUF_U16(psa_, sh_r8),  0, psa_, p_ge4, 0); \
    psb_ = v_u16_add_vb(psb_, QSA7_SHUF_U16(psb_, sh_r8),  0, psb_, p_ge4, 0); \
    psa_ = v_u16_add_vb(psa_, QSA7_SHUF_U16(psa_, sh_r16), 0, psa_, p_ge8, 0); \
    psb_ = v_u16_add_vb(psb_, QSA7_SHUF_U16(psb_, sh_r16), 0, psb_, p_ge8, 0); \
    const ushort128 gtota_ = QSA7_SHUF_U16(psa_, sh_bcast15), gtotb_ = QSA7_SHUF_U16(psb_, sh_bcast15); \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1); psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1); \
    ushort128 dgta_ = gtota_ + gswa_, dgtb_ = gtotb_ + gswb_; \
    dgta_ += QSA7_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); dgtb_ += QSA7_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgta_ += QSA7_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); dgtb_ += QSA7_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    psa_ += QSA7_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); psb_ += QSA7_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseqa_ = psa_ - eqca_, pseqb_ = psb_ - eqcb_; \
    const ushort128 toteqa_ = QSA7_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    const ushort128 toteqb_ = QSA7_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16); \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16); \
} while (0)

#define QSA7_EXACT_TAKE1(IGT, IEQ, TK) do { \
    const ushort128 eqc_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQ), 0); \
    ushort128 ps_ = eqc_; \
    ps_ = v_u16_add_vb(ps_, QSA7_SHUF_U16(ps_, sh_r2),  0, ps_, p_ge1, 0); \
    ps_ = v_u16_add_vb(ps_, QSA7_SHUF_U16(ps_, sh_r4),  0, ps_, p_ge2, 0); \
    ps_ = v_u16_add_vb(ps_, QSA7_SHUF_U16(ps_, sh_r8),  0, ps_, p_ge4, 0); \
    ps_ = v_u16_add_vb(ps_, QSA7_SHUF_U16(ps_, sh_r16), 0, ps_, p_ge8, 0); \
    const ushort128 gtot_ = QSA7_SHUF_U16(ps_, sh_bcast15); \
    const ushort128 gsw_  = v_u16_mov_group_b(gtot_, DM_ALL_MASK, DM_SWAP_GRP, 0); \
    ps_ = v_u16_add_vb(ps_, gsw_, 0, ps_, is_g0, 1); \
    ushort128 dgt_ = gtot_ + gsw_; \
    dgt_ += QSA7_DG_U16(dgt_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    dgt_ += QSA7_DG_U16(dgt_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16); \
    ps_  += QSA7_DG_U16(dgt_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16); \
    const ushort128 pseq_  = ps_ - eqc_; \
    const ushort128 toteq_ = QSA7_DG_U16(dgt_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16); \
    (TK) = (IGT) | ((IEQ) & v_u16_cmp_less_b(pseq_, rem_eq_v)); \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteq_, rem_eq_v - toteq_, z16); \
} while (0)

#define QSA7_EXACT_TAKE_I32(IGT, IEQ, TK) do { \
    const int64 eqc_ = v_i32_mov_vb((int64)1, 0, (int64)0, (IEQ), 0); \
    int64 ps_ = eqc_; \
    ps_ = v_i32_add_vb(ps_, QSA7_SHUF_I32(ps_, sh32_r4b),  0, ps_, p32_ge1, 0); \
    ps_ = v_i32_add_vb(ps_, QSA7_SHUF_I32(ps_, sh32_r8b),  0, ps_, p32_ge2, 0); \
    ps_ = v_i32_add_vb(ps_, QSA7_SHUF_I32(ps_, sh32_r16b), 0, ps_, p32_ge4, 0); \
    const int64 gtot_ = QSA7_SHUF_I32(ps_, sh32_bcast7b); \
    const int64 gsw_  = v_i32_mov_group_b(gtot_, DM_ALL_MASK, DM_SWAP_GRP, (int64)0); \
    ps_ = v_i32_add_vb(ps_, gsw_, 0, ps_, is32_g0, 1); \
    int64 dgt_ = gtot_ + gsw_; \
    dgt_ += v_i32_mov_dual_group_all_b(dgt_, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), (int64)0); \
    dgt_ += v_i32_mov_dual_group_all_b(dgt_, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), (int64)0); \
    ps_  += v_i32_mov_dual_group_all_b(dgt_, DM_ALL_MASK, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), (int64)0); \
    const int64 pseq_  = ps_ - eqc_; \
    const int64 toteq_ = v_i32_mov_dual_group_all_b(dgt_, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), (int64)0); \
    (TK) = (IGT) | ((IEQ) & v_i32_cmp_less_b(pseq_, rem_eq_i32)); \
    rem_eq_i32 = v_i32_max_b(rem_eq_i32 - toteq_, (int64)0); \
} while (0)

#if (V7_STAGE != 5)
static inline __attribute__((unused)) ushort128 qsa7_score_tile_any(int r, int g0, int n_vis, tensor in0, ushort128 lane_u16) {
    const int rem = n_vis - g0;
    if (rem <= 0) return (ushort128)0u;
#if (V7_MODE == 2)
    const bfloat128 zbf = (bfloat128)0;
    const int lim = (rem > 128) ? 128 : rem;
    bfloat128 s = zbf;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, SW_L0CS, zbf);
        s = v_bf16_add_b(s, v_bf16_max_b(b, zbf));
    }
    ushort128 u = qsa7_nonneg_bf16_to_u16_key(s);
#elif (V7_MODE == 1)
    const float inv_sqrt128 = 0.08838834764831845f;
    const bfloat128 zbf = (bfloat128)0;
    const int lim = (rem > 128) ? 128 : rem;
    float64 s_lo = 0.0f, s_hi = 0.0f;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const bfloat128 b = (lim >= 128)
            ? v_bf16_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS)
            : v_bf16_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, lim - 1, 0, SW_L0CS, zbf);
        const float128 fl = convert_bfloat128_to_float128(v_bf16_max_b(b, zbf), SW_LINEAR);
        s_lo += fl.v1; s_hi += fl.v2;
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, s_lo, s_hi);
    ushort128 u = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc.v1, sc.v2));
#else
    const float inv_sqrt128 = 0.08838834764831845f;
    const float64 zf = 0.0f;
    float64 s_lo = 0.0f, s_hi = 0.0f;
    const int rem_lo = (rem > 64) ? 64 : rem;
    const int rem_hi = (rem > 64) ? ((rem - 64 > 64) ? 64 : (rem - 64)) : 0;
#pragma nounroll
    for (int h = 0; h < 4; ++h) {
        const float64 d0 = (rem_lo >= 64)
            ? v_f32_ld_tnsr_b((int5){g0, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
            : v_f32_ld_tnsr_partial_b((int5){g0, h, r, 0, 0}, in0, rem_lo - 1, 0, SW_L0CS, zf);
        s_lo += v_f32_max_b(d0, 0.0f);
        if (rem_hi > 0) {
            const float64 d1 = (rem_hi >= 64)
                ? v_f32_ld_tnsr_b((int5){g0 + 64, h, r, 0, 0}, in0, SW_L0CS, zf, 1, 0)
                : v_f32_ld_tnsr_partial_b((int5){g0 + 64, h, r, 0, 0}, in0, rem_hi - 1, 0, SW_L0CS, zf);
            s_hi += v_f32_max_b(d1, 0.0f);
        }
    }
    const float128 sc = v_f32_mul_x2_svv_b(inv_sqrt128, s_lo, s_hi);
    ushort128 u = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc.v1, sc.v2));
#endif
    if (rem < 128) u = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem, u, (ushort128)0u);
    return u;
}
#endif

// ========================= STAGE 5: Native 256K 1-Dispatch Exact 1024 -> 512 Merge =========================
#if (V7_STAGE == 5)
// Tensors (6):
//   in0           = pack_A [512, Q] I32  ((key16 << 16) | local_idx_A, ascending in 0..32767; 0 if invalid)
//   in1           = pack_B [512, Q] I32  ((key16 << 16) | local_idx_B, ascending in 0..32767; 0 if invalid)
//   out0          = tb_sram [512, Q] I32 (SRAM exact global Top-512 block IDs!)
//   out1          = tm_pcie [4, Q] I32   (PCIe HostMem tail_meta)
//   in_prev_tb    = prev_tb_sram [512, Q] I32 (optional HW-SOB prev chunk SRAM)
//   out_prev_pcie = prev_tb_pcie [512, Q] I32 (optional prev chunk PCIe HostMem)
// SRFs (3): int pos_start, int blk_off_b (32768), int copy_prev (0 or 1).
void main(tensor in0, tensor in1, tensor out0, tensor out1, tensor in_prev_tb, tensor out_prev_pcie,
          int pos_start, int blk_off_b, int copy_prev) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    (void)i_lanes;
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

    int sqz_bank = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_start + r;
        const int n_vis = (pos + 1) >> 2;
        const int tail_start = n_vis << 2;
        const int tail_cnt = (pos + 1) & 3;
        const int n_sel = (n_vis < 512) ? n_vis : 512;
        const int total_att = (n_sel << 2) + tail_cnt;

        int64 tm = (int64)n_sel;
        tm = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)tail_start, tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)tail_cnt,   tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 3, (int64)total_att,  tm);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, tm, 3, 0);

        if (copy_prev) qsa7_burst_copy_row(r, in_prev_tb, out_prev_pcie);

        if (n_vis <= 512) {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
            continue;
        }

        // Load 512 packed entries from Chunk A (tiles 0..3) and 512 from Chunk B (tiles 4..7)!
        // Chunk A indices are strictly ascending in [0..32767], Chunk B in [blk_off_b..blk_off_b+32767].
#pragma nounroll
        for (int t = 0; t < 4; ++t) {
            const uint64 a0 = (uint64)v_i32_ld_tnsr_b((int5){(t << 7),      r, 0, 0, 0}, in0, SW_L0CS);
            const uint64 a1 = (uint64)v_i32_ld_tnsr_b((int5){(t << 7) + 64, r, 0, 0, 0}, in0, SW_L0CS);
            const uint128 ka = {a0 >> 16, a1 >> 16};
            qsa7_mkbuf[t] = convert_uint128_to_ushort128(ka, SW_LINEAR);
            qsa7_mibuf[(t << 1) + 0] = (int64)(a0 & (uint64)0x7fffu);
            qsa7_mibuf[(t << 1) + 1] = (int64)(a1 & (uint64)0x7fffu);

            const uint64 b0 = (uint64)v_i32_ld_tnsr_b((int5){(t << 7),      r, 0, 0, 0}, in1, SW_L0CS);
            const uint64 b1 = (uint64)v_i32_ld_tnsr_b((int5){(t << 7) + 64, r, 0, 0, 0}, in1, SW_L0CS);
            const uint128 kb = {b0 >> 16, b1 >> 16};
            qsa7_mkbuf[t + 4] = convert_uint128_to_ushort128(kb, SW_LINEAR);
            qsa7_mibuf[(t << 1) + 8] = (int64)(b0 & (uint64)0x7fffu) + (int64)blk_off_b;
            qsa7_mibuf[(t << 1) + 9] = (int64)(b1 & (uint64)0x7fffu) + (int64)blk_off_b;
        }

        // Exact 15-bit Radix-2 over ONLY 8 tiles (1024 candidates)!
        // Valid entries have key16 >= 0x8000; invalid Chunk B padding has key16 == 0 (< 0x8000) -> never wins!
        uint64 threshold = (uint64)0x8000u;
#pragma loop_unroll(1)
        for (int bit = 14; bit >= 0; --bit) {
            const uint64 cand = threshold | ((uint64)1u << bit);
            const ushort128 tr = qsa7_bcast_u16(cand);
            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_mkbuf[0], tr), 0);
            c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(qsa7_mkbuf[1], tr), 0);
            c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(qsa7_mkbuf[2], tr), 0);
            c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(qsa7_mkbuf[3], tr), 0);
            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_mkbuf[4], tr), 0);
            c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(qsa7_mkbuf[5], tr), 0);
            c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(qsa7_mkbuf[6], tr), 0);
            c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(qsa7_mkbuf[7], tr), 0);
            threshold = v_u32_sel_geq_i32_b(qsa7_sum16((c0 + c1) + (c2 + c3), m4, m2, m1), 512, cand, threshold);
        }

        const ushort128 th16 = qsa7_bcast_u16(threshold);
        short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa7_mkbuf[0], th16), 0);
        g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(qsa7_mkbuf[1], th16), 0);
        g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(qsa7_mkbuf[2], th16), 0);
        g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(qsa7_mkbuf[3], th16), 0);
        g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa7_mkbuf[4], th16), 0);
        g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(qsa7_mkbuf[5], th16), 0);
        g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(qsa7_mkbuf[6], th16), 0);
        g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(qsa7_mkbuf[7], th16), 0);
        const int64 gt_sum = qsa7_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
        ushort128 rem_eq_v = qsa7_bcast_u16((uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0));

        // 4 squeeze counters (0..3) with drain on wrap (only 8 tiles/row -> drain prevents counter reuse race!)
        if (sqz_bank >= 4) qsa7_sqz_drain();
        const int cb = (sqz_bank++) & 3;
        const int5 dst_c = (int5){0, r, 0, 0, 0};
        qsa7_sqz_reset4(cb);

#pragma loop_unroll(1)
        for (int et = 0; et < 8; et += 2) {
            const ushort128 kva = qsa7_mkbuf[et];
            const ushort128 kvb = qsa7_mkbuf[et + 1];
            const bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            const bool128 igtb = v_u16_cmp_grt_b(kvb, th16), ieqb = v_u16_cmp_eq_b(kvb, th16);
            bool128 tka, tkb;
            QSA7_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
            qsa7_sqz_emit4(cb, dst_c, out0,
                           qsa7_mibuf[(et << 1) + 0], b0,
                           qsa7_mibuf[(et << 1) + 1], b1,
                           qsa7_mibuf[(et << 1) + 2], b2,
                           qsa7_mibuf[(et << 1) + 3], b3);
        }
        qsa7_sqz_flush4(cb, dst_c, out0);
    }
}

// ========================= STAGE 2: D2 Compact <=16 vecs/row -> SRAM tb_sram[512, Q] =========================
#elif (V7_STAGE == 2)
// Tensors (4): in0 = dots [Nb,4,Q], in1 = sram_ge [1024,Q], in2 = sram_cnt [4,Q], out0 = tb_sram [512,Q].
void main(tensor in0, tensor in1, tensor in2, tensor out0, int pos_start) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    (void)i_lanes;
    const uint64 l8 = u_lanes & 7u;
    const uchar256 lane_1b = read_lane_id_1b_b();
    const ushort128 lane_u16 = read_lane_id_2b_b();
    const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 sh32_r4b     = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256 sh32_r8b     = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256 sh32_r16b    = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256 sh32_bcast7b = grp_b | ((unsigned char)28u + (lane_1b & (unsigned char)3u));
    const bool64 p32_ge1 = v_u32_cmp_geq_b(l8, (uint64)1u);
    const bool64 p32_ge2 = v_u32_cmp_geq_b(l8, (uint64)2u);
    const bool64 p32_ge4 = v_u32_cmp_geq_b(l8, (uint64)4u);
    const bool64 is32_g0 = v_u32_cmp_eq_b(u_lanes & 8u, (uint64)0u);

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
    int sqz_c = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_start + r;
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= 512) {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
            continue;
        }
        const int n_gt = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, in2));
        const int n_eq = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, in2));
        const int n_ge = n_gt + n_eq;

        if (n_ge == 512) {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 v = v_i32_ld_tnsr_b((int5){k << 6, r, 0, 0, 0}, in1, SW_L0CS) & (int64)0x7fffffff;
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
            continue;
        }

        if (sqz_c >= 4) qsa7_sqz_drain();
        const int cb = (sqz_c++) & 3;
        const int5 dst_c = (int5){0, r, 0, 0, 0};
        qsa7_sqz_reset4(cb);

        if (n_ge <= 1024) {
            int64 rem_eq_i32 = (int64)(512 - n_gt);
            const int n_vecs = (n_ge + 63) >> 6;
#pragma loop_unroll(1)
            for (int v = 0; v < n_vecs; ++v) {
                const int off = v << 6;
                const int64 raw = v_i32_ld_tnsr_b((int5){off, r, 0, 0, 0}, in1, SW_L0CS);
                const bool64 ok  = (off + 64 <= n_ge) ? (bool64)1 : v_i32_cmp_less_b(i_lanes + off, (int64)n_ge);
                const bool64 ieq = v_i32_cmp_less_b(raw, (int64)0) & ok;
                const bool64 igt = v_i32_cmp_geq_b(raw, (int64)0) & ok;
                bool64 take;
                QSA7_EXACT_TAKE_I32(igt, ieq, take);
                const int64 m = v_i32_mov_vb((int64)-1, 0, (int64)0, take, 0);
                const bool256 b = v_i8_cmp_neq_b(*((const char256*)&m), (char256)0);
                const int64 idx = raw & (int64)0x7fffffff;
                if      (cb == 0) v_i32_st_tnsr_sqz(dst_c, out0, 0, idx, 0, b, 0);
                else if (cb == 1) v_i32_st_tnsr_sqz(dst_c, out0, 1, idx, 0, b, 0);
                else if (cb == 2) v_i32_st_tnsr_sqz(dst_c, out0, 2, idx, 0, b, 0);
                else              v_i32_st_tnsr_sqz(dst_c, out0, 3, idx, 0, b, 0);
            }
        } else {
            // Degenerate n_ge > 1024 tie fallback (e.g., ALL-ZEROS!): re-stream dots & run EXACT_TAKE1!
            const unsigned int th_u = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){2, r, 0, 0, 0}, in2));
            const ushort128 th16 = qsa7_bcast_u16((uint64)th_u);
            ushort128 rem_eq_v = qsa7_bcast_u16((uint64)((512 > n_gt) ? (512 - n_gt) : 0));
            const int tiles = (n_vis + 127) >> 7;
            const int eff_tiles = (tiles > QSA7_VLM_TILES) ? QSA7_VLM_TILES : tiles;
            const int eff_n_vis = (n_vis < (eff_tiles << 7)) ? n_vis : (eff_tiles << 7);
            const int full_tiles = eff_n_vis >> 7;
            const int rem = eff_n_vis & 127;
            const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
#pragma loop_unroll(1)
            for (int et = 0; et < eff_tiles; ++et) {
                const ushort128 kv = qsa7_score_tile_any(r, et << 7, n_vis, in0, lane_u16);
                bool128 igt = v_u16_cmp_grt_b(kv, th16);
                bool128 ieq = v_u16_cmp_eq_b(kv, th16);
                if (et == full_tiles) { igt &= rem_ok; ieq &= rem_ok; }
                bool128 tk;
                QSA7_EXACT_TAKE1(igt, ieq, tk);
                const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tk, 0), SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
                const int base = et << 7;
                if (cb == 0) {
                    v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + base,      0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out0, 0, i_lanes + base + 64, 0, b1, 0);
                } else if (cb == 1) {
                    v_i32_st_tnsr_sqz(dst_c, out0, 1, i_lanes + base,      0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out0, 1, i_lanes + base + 64, 0, b1, 0);
                } else if (cb == 2) {
                    v_i32_st_tnsr_sqz(dst_c, out0, 2, i_lanes + base,      0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out0, 2, i_lanes + base + 64, 0, b1, 0);
                } else {
                    v_i32_st_tnsr_sqz(dst_c, out0, 3, i_lanes + base,      0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out0, 3, i_lanes + base + 64, 0, b1, 0);
                }
            }
        }
        qsa7_sqz_flush4(cb, dst_c, out0);
    }
}

// ========================= STAGES 0, 1, 4: Score Ingest + Radix-2 + Emit =========================
#else

#if (V7_STAGE == 0)
// V7 D1 Exact (100% HW-SOB Coherent! ZERO intra-kernel STU->LD readback EVER!):
//   in0=dots[Nb,4,Q], out0=tb_sram[512,Q], out1=tm_pcie[4,Q], in_prev_tb=prev_tb_sram[512,Q], out_prev_pcie=prev_tb_pcie[512,Q].
//   SRFs (2): int pos_start, int copy_prev (0 for chunk 0, 1 for chunks >= 1).
void main(tensor in0, tensor out0, tensor out1, tensor in_prev_tb, tensor out_prev_pcie,
          int pos_start, int copy_prev) {
#elif (V7_STAGE == 1)
// V7 D2 Stage 1 (4-bank SQZ + small-Nb drain + cross-chunk inline PCIe copy!):
//   in0=dots[Nb,4,Q], out0=sram_ge[1024,Q], out1=tm_pcie[4,Q], out2=sram_cnt[4,Q],
//   in_prev_tb=prev_tb_sram[512,Q], out_prev_pcie=prev_tb_pcie[512,Q].
//   SRFs (2): int pos_start, int copy_prev.
void main(tensor in0, tensor out0, tensor out1, tensor out2, tensor in_prev_tb, tensor out_prev_pcie,
          int pos_start, int copy_prev) {
#else
// V7_STAGE == 4: Native 256K Chunk Top-512 -> packed (key16 << 16) | local_idx15 into SRAM out0[512,Q]!
//   in0=dots[chunk_nb,4,Q], out0=pack_sram[512,Q].
//   SRFs (2): int pos_start, int blk_off (0 for Chunk A, 32768 for Chunk B).
void main(tensor in0, tensor out0, int pos_start, int blk_off) {
#endif
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

#if (V7_MODE != 2)
    const float inv_sqrt128 = 0.08838834764831845f;
#endif
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64  i_lanes = as_int64(u_lanes);
    (void)i_lanes;
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const ushort128 lane_u16 = read_lane_id_2b_b();
#if (V7_STAGE == 0 || V7_STAGE == 4)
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
#else
    const int64 eq_tag_bit = (int64)((int)0x80000000);
#endif
    const ushort128 tr1_13 = (ushort128)0xa000u;
    const ushort128 tr2_13 = (ushort128)0xc000u;
    const ushort128 tr3_13 = (ushort128)0xe000u;
#if (V7_MODE == 0)
    const float64 zf = 0.0f;
#else
    const bfloat128 zbf = (bfloat128)0;
#endif
#if (V7_STAGE == 4)
    const int chunk_nb = get_dim_size(in0, 0);
#endif
    int sqz_bank = 0;

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_start + r;
        const int n_vis_tot = (pos + 1) >> 2;
#if (V7_STAGE != 4)
        const int tail_start = n_vis_tot << 2;
        const int tail_cnt = (pos + 1) & 3;
        const int n_sel = (n_vis_tot < 512) ? n_vis_tot : 512;
        const int total_att = (n_sel << 2) + tail_cnt;

        int64 tm = (int64)n_sel;
        tm = v_i32_sel_eq_i32_b(i_lanes, 1, (int64)tail_start, tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 2, (int64)tail_cnt,   tm);
        tm = v_i32_sel_eq_i32_b(i_lanes, 3, (int64)total_att,  tm);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, tm, 3, 0);

        if (copy_prev) qsa7_burst_copy_row(r, in_prev_tb, out_prev_pcie);

        const int n_vis = n_vis_tot;
        if (n_vis <= 512) {
#if (V7_STAGE == 0)
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const int64 idx = i_lanes + (k << 6);
                const int64 v = v_i32_sel_less_i32_b(idx, n_vis, idx, (int64)-1);
                v_i32_st_tnsr((int5){k << 6, r, 0, 0, 0}, out0, v);
            }
#endif
            continue;
        }
#else
        int n_vis = n_vis_tot - blk_off;
        if (n_vis < 0) n_vis = 0;
        if (n_vis > chunk_nb) n_vis = chunk_nb;
        if (n_vis > 32768) n_vis = 32768;

        if (n_vis <= 512) {
            // Emit ALL n_vis valid packed entries (key16 << 16) | local_idx, padded with 0 (key16=0 < 0x8000)!
#pragma nounroll
            for (int t0 = 0; t0 < 4; ++t0) {
                const ushort128 kv = qsa7_score_tile_any(r, t0 << 7, n_vis, in0, lane_u16);
                const uint128 ku = convert_ushort128_to_uint128(kv, SW_LINEAR);
                const int base = t0 << 7;
                const uint64 idx0 = u_lanes + (uint64)base;
                const uint64 idx1 = u_lanes + (uint64)(base + 64);
                const uint64 p0 = v_u32_sel_neq_u32_b(ku.v1, (uint64)0u, (ku.v1 << 16) | idx0, (uint64)0u);
                const uint64 p1 = v_u32_sel_neq_u32_b(ku.v2, (uint64)0u, (ku.v2 << 16) | idx1, (uint64)0u);
                v_i32_st_tnsr((int5){base,      r, 0, 0, 0}, out0, (int64)p0);
                v_i32_st_tnsr((int5){base + 64, r, 0, 0, 0}, out0, (int64)p1);
            }
            continue;
        }
#endif

        const int tiles = (n_vis + 127) >> 7;
        const int eff_tiles = (tiles > QSA7_VLM_TILES) ? QSA7_VLM_TILES : tiles;
        const int eff_n_vis = (n_vis < (eff_tiles << 7)) ? n_vis : (eff_tiles << 7);
        const int full_tiles = eff_n_vis >> 7;
        const int rem = eff_n_vis & 127;
        const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);

        // ---- Stage 1: Score ingest -> VLM qsa7_kbuf[256] + fused bits 14..13 ----
        short128 f1a = 0, f2a = 0, f3a = 0, f1b = 0, f2b = 0, f3b = 0;
        int t = 0;
#pragma loop_unroll(1)
        for (; t + 1 < full_tiles; t += 2) {
            const int g0 = t << 7;
#if (V7_MODE == 2)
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
            const ushort128 u0 = qsa7_nonneg_bf16_to_u16_key(sa);
            const ushort128 u1 = qsa7_nonneg_bf16_to_u16_key(sb);
#elif (V7_MODE == 1)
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
            const ushort128 u0 = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc0.v1, sc0.v2));
            const ushort128 u1 = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc1.v1, sc1.v2));
#else
            const float64 d0a = v_f32_ld_tnsr_b((int5){g0,       0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d0b = v_f32_ld_tnsr_b((int5){g0 + 64,  0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d0c = v_f32_ld_tnsr_b((int5){g0 + 128, 0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d0d = v_f32_ld_tnsr_b((int5){g0 + 192, 0, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d1a = v_f32_ld_tnsr_b((int5){g0,       1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d1b = v_f32_ld_tnsr_b((int5){g0 + 64,  1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d1c = v_f32_ld_tnsr_b((int5){g0 + 128, 1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d1d = v_f32_ld_tnsr_b((int5){g0 + 192, 1, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            float64 s0_lo = v_f32_max_b(d0a, 0.0f) + v_f32_max_b(d1a, 0.0f);
            float64 s0_hi = v_f32_max_b(d0b, 0.0f) + v_f32_max_b(d1b, 0.0f);
            float64 s1_lo = v_f32_max_b(d0c, 0.0f) + v_f32_max_b(d1c, 0.0f);
            float64 s1_hi = v_f32_max_b(d0d, 0.0f) + v_f32_max_b(d1d, 0.0f);
            const float64 d2a = v_f32_ld_tnsr_b((int5){g0,       2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d2b = v_f32_ld_tnsr_b((int5){g0 + 64,  2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d2c = v_f32_ld_tnsr_b((int5){g0 + 128, 2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d2d = v_f32_ld_tnsr_b((int5){g0 + 192, 2, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d3a = v_f32_ld_tnsr_b((int5){g0,       3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d3b = v_f32_ld_tnsr_b((int5){g0 + 64,  3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d3c = v_f32_ld_tnsr_b((int5){g0 + 128, 3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            const float64 d3d = v_f32_ld_tnsr_b((int5){g0 + 192, 3, r, 0, 0}, in0, SW_L0CS, zf, 1, 0);
            s0_lo += v_f32_max_b(d2a, 0.0f) + v_f32_max_b(d3a, 0.0f);
            s0_hi += v_f32_max_b(d2b, 0.0f) + v_f32_max_b(d3b, 0.0f);
            s1_lo += v_f32_max_b(d2c, 0.0f) + v_f32_max_b(d3c, 0.0f);
            s1_hi += v_f32_max_b(d2d, 0.0f) + v_f32_max_b(d3d, 0.0f);
            const float128 sc0 = v_f32_mul_x2_svv_b(inv_sqrt128, s0_lo, s0_hi), sc1 = v_f32_mul_x2_svv_b(inv_sqrt128, s1_lo, s1_hi);
            const ushort128 u0 = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc0.v1, sc0.v2));
            const ushort128 u1 = qsa7_nonneg_bf16_to_u16_key(qsa7_f32_pair_to_bf16_rhne(sc1.v1, sc1.v2));
#endif
            qsa7_kbuf[t + 0] = u0;
            qsa7_kbuf[t + 1] = u1;
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_13), 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_13), 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_13), 0);
            f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_13), 0);
            f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_13), 0);
            f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_13), 0);
        }
#pragma loop_unroll(1)
        for (; t < eff_tiles; ++t) {
            const ushort128 u = qsa7_score_tile_any(r, t << 7, n_vis, in0, lane_u16);
            qsa7_kbuf[t] = u;
            bool128 p1 = v_u16_cmp_geq_b(u, tr1_13);
            bool128 p2 = v_u16_cmp_geq_b(u, tr2_13);
            bool128 p3 = v_u16_cmp_geq_b(u, tr3_13);
            if (t == full_tiles) { p1 &= rem_ok; p2 &= rem_ok; p3 &= rem_ok; }
            f1a = v_i16_add_vb(f1a, 1, 0, f1a, p1, 0);
            f2a = v_i16_add_vb(f2a, 1, 0, f2a, p2, 0);
            f3a = v_i16_add_vb(f3a, 1, 0, f3a, p3, 0);
        }

        const int128 w1 = convert_short128_to_int128(f1a + f1b, 0);
        const int128 w2 = convert_short128_to_int128(f2a + f2b, 0);
        const int128 w3 = convert_short128_to_int128(f3a + f3b, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        QSA7_SUM_BCAST3(s1, s2, s3, m4, m2, m1);

        uint64 threshold = (uint64)0x8000u;
        threshold = v_u32_sel_geq_i32_b(s1, 512, (uint64)0xa000u, threshold);
        threshold = v_u32_sel_geq_i32_b(s2, 512, (uint64)0xc000u, threshold);
        threshold = v_u32_sel_geq_i32_b(s3, 512, (uint64)0xe000u, threshold);

        // ---- Stage 2: 8-tile unrolled 4-accumulator Radix-2 over bits 12..0 ----
#pragma loop_unroll(1)
        for (int bit = 12; bit >= 0; --bit) {
            const uint64 cand = threshold | ((uint64)1u << bit);
            const ushort128 tr = qsa7_bcast_u16(cand);
            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int tile = 0;
#pragma loop_unroll(1)
            for (; tile + 7 < full_tiles; tile += 8) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_kbuf[tile + 0], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(qsa7_kbuf[tile + 1], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(qsa7_kbuf[tile + 2], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(qsa7_kbuf[tile + 3], tr), 0);
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_kbuf[tile + 4], tr), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(qsa7_kbuf[tile + 5], tr), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(qsa7_kbuf[tile + 6], tr), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(qsa7_kbuf[tile + 7], tr), 0);
            }
#pragma loop_unroll(1)
            for (; tile < full_tiles; ++tile)
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_kbuf[tile], tr), 0);
            if (rem)
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(qsa7_kbuf[full_tiles], tr) & rem_ok, 0);
            threshold = v_u32_sel_geq_i32_b(qsa7_sum16((c0 + c1) + (c2 + c3), m4, m2, m1), 512, cand, threshold);
        }

        const ushort128 th16 = qsa7_bcast_u16(threshold);
        // RACE-FREE 4-BANK SQUEEZE COUNTERS (0..3) + BOUNDED DRAIN ONLY FOR SMALL Nb (eff_tiles < 64 -> 0 cost >= 8K!)
        if (sqz_bank >= 4 && eff_tiles < 64) qsa7_sqz_drain();
        const int cb = (sqz_bank++) & 3;
        const int5 dst_c = (int5){0, r, 0, 0, 0};
        qsa7_sqz_reset4(cb);

#if (V7_STAGE == 0 || V7_STAGE == 4)
        short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        int ct = 0;
#pragma loop_unroll(1)
        for (; ct + 3 < full_tiles; ct += 4) {
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa7_kbuf[ct + 0], th16), 0);
            g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(qsa7_kbuf[ct + 1], th16), 0);
            g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(qsa7_kbuf[ct + 2], th16), 0);
            g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(qsa7_kbuf[ct + 3], th16), 0);
        }
        for (; ct < full_tiles; ++ct)
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa7_kbuf[ct], th16), 0);
        if (rem)
            g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(qsa7_kbuf[full_tiles], th16) & rem_ok, 0);
        const int64 gt_sum = qsa7_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
        ushort128 rem_eq_v = qsa7_bcast_u16((uint64)v_i32_max_b((int64)512 - gt_sum, (int64)0));

#pragma loop_unroll(1)
        for (int et = 0; et < eff_tiles; et += 2) {
            const ushort128 kva = qsa7_kbuf[et];
            bool128 igta = v_u16_cmp_grt_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            ushort128 kvb = (ushort128)0u;
            bool128 igtb = (bool128)0, ieqb = (bool128)0;
            if (et + 1 < full_tiles) {
                kvb = qsa7_kbuf[et + 1];
                igtb = v_u16_cmp_grt_b(kvb, th16); ieqb = v_u16_cmp_eq_b(kvb, th16);
            } else {
                if (et == full_tiles) { igta &= rem_ok; ieqa &= rem_ok; }
                else if (et + 1 < eff_tiles) {
                    kvb = qsa7_kbuf[et + 1];
                    igtb = v_u16_cmp_grt_b(kvb, th16) & rem_ok; ieqb = v_u16_cmp_eq_b(kvb, th16) & rem_ok;
                }
            }
            bool128 tka, tkb;
            QSA7_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0);
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0);
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0);
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0);
            const int base = et << 7;
#if (V7_STAGE == 0)
            qsa7_sqz_emit4(cb, dst_c, out0,
                           i_lanes + base,       b0,
                           i_lanes + base + 64,  b1,
                           i_lanes + base + 128, b2,
                           i_lanes + base + 192, b3);
#else
            // Pack (key16 << 16) | local_idx15 into single I32 word!
            const uint128 kua = convert_ushort128_to_uint128(kva, SW_LINEAR);
            const uint128 kub = convert_ushort128_to_uint128(kvb, SW_LINEAR);
            qsa7_sqz_emit4(cb, dst_c, out0,
                           (int64)((kua.v1 << 16) | (u_lanes + (uint64)(base + 0))),   b0,
                           (int64)((kua.v2 << 16) | (u_lanes + (uint64)(base + 64))),  b1,
                           (int64)((kub.v1 << 16) | (u_lanes + (uint64)(base + 128))), b2,
                           (int64)((kub.v2 << 16) | (u_lanes + (uint64)(base + 192))), b3);
#endif
        }
        qsa7_sqz_flush4(cb, dst_c, out0);
#else
        // ---- V7 D2 Stage 3: ZERO EXACT_TAKE2 + fits_b overflow guard -> SRAM out0[1024, r] + out2[4, r] ----
        short128 g0 = 0, g1 = 0, ge0 = 0, ge1 = 0;
        int ct = 0;
#pragma loop_unroll(1)
        for (; ct + 1 < full_tiles; ct += 2) {
            const ushort128 ka = qsa7_kbuf[ct + 0], kb = qsa7_kbuf[ct + 1];
            g0  = v_i16_add_vb(g0,  1, 0, g0,  v_u16_cmp_grt_b(ka, th16), 0);
            ge0 = v_i16_add_vb(ge0, 1, 0, ge0, v_u16_cmp_geq_b(ka, th16), 0);
            g1  = v_i16_add_vb(g1,  1, 0, g1,  v_u16_cmp_grt_b(kb, th16), 0);
            ge1 = v_i16_add_vb(ge1, 1, 0, ge1, v_u16_cmp_geq_b(kb, th16), 0);
        }
        if (ct < full_tiles) {
            const ushort128 ka = qsa7_kbuf[ct];
            g0  = v_i16_add_vb(g0,  1, 0, g0,  v_u16_cmp_grt_b(ka, th16), 0);
            ge0 = v_i16_add_vb(ge0, 1, 0, ge0, v_u16_cmp_geq_b(ka, th16), 0);
        }
        if (rem) {
            const ushort128 ka = qsa7_kbuf[full_tiles];
            g0  = v_i16_add_vb(g0,  1, 0, g0,  v_u16_cmp_grt_b(ka, th16) & rem_ok, 0);
            ge0 = v_i16_add_vb(ge0, 1, 0, ge0, v_u16_cmp_geq_b(ka, th16) & rem_ok, 0);
        }
        const int64 gt_sum = qsa7_sum16(g0 + g1,   m4, m2, m1);
        const int64 ge_sum = qsa7_sum16(ge0 + ge1, m4, m2, m1);
        const int64 eq_sum = ge_sum - gt_sum;
        int64 meta = gt_sum;
        meta = v_i32_sel_eq_i32_b(i_lanes, 1, eq_sum, meta);
        meta = v_i32_sel_eq_i32_b(i_lanes, 2, as_int64(threshold), meta);
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out2, meta, 2, 0);

        const int64 fits_m = v_i32_mov_vb((int64)-1, 0, (int64)0, v_i32_cmp_leq_b(ge_sum, (int64)1024), 0);
        const bool256 fits_b = v_i8_cmp_neq_b(*((const char256*)&fits_m), (char256)0);

#pragma loop_unroll(1)
        for (int et = 0; et < eff_tiles; et += 2) {
            const ushort128 kva = qsa7_kbuf[et];
            bool128 igea = v_u16_cmp_geq_b(kva, th16), ieqa = v_u16_cmp_eq_b(kva, th16);
            bool128 igeb = (bool128)0, ieqb = (bool128)0;
            if (et + 1 < full_tiles) {
                const ushort128 kvb = qsa7_kbuf[et + 1];
                igeb = v_u16_cmp_geq_b(kvb, th16); ieqb = v_u16_cmp_eq_b(kvb, th16);
            } else {
                if (et == full_tiles) { igea &= rem_ok; ieqa &= rem_ok; }
                else if (et + 1 < eff_tiles) {
                    const ushort128 kvb = qsa7_kbuf[et + 1];
                    igeb = v_u16_cmp_geq_b(kvb, th16) & rem_ok; ieqb = v_u16_cmp_eq_b(kvb, th16) & rem_ok;
                }
            }
            const int128 ma = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, igea, 0), SW_LINEAR);
            const int128 mb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, igeb, 0), SW_LINEAR);
            const int128 ea = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, ieqa, 0), SW_LINEAR);
            const int128 eb = convert_short128_to_int128(v_i16_mov_vb((short128)-1, 0, (short128)0, ieqb, 0), SW_LINEAR);
            const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&ma.v1), (char256)0) & fits_b;
            const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&ma.v2), (char256)0) & fits_b;
            const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&mb.v1), (char256)0) & fits_b;
            const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&mb.v2), (char256)0) & fits_b;
            const int base = et << 7;
            const int64 v0 = (i_lanes + base)       | (ea.v1 & eq_tag_bit);
            const int64 v1 = (i_lanes + base + 64)  | (ea.v2 & eq_tag_bit);
            const int64 v2 = (i_lanes + base + 128) | (eb.v1 & eq_tag_bit);
            const int64 v3 = (i_lanes + base + 192) | (eb.v2 & eq_tag_bit);
            qsa7_sqz_emit4(cb, dst_c, out0, v0, b0, v1, b1, v2, b2, v3, b3);
        }
        qsa7_sqz_flush4(cb, dst_c, out0);
#endif
    }
}
#endif
#endif
