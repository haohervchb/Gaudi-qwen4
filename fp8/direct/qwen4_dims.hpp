// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Exact Architecture Constants, Layer Indexing Helpers & Gaudi2 Hardware Constants.
#pragma once

#include "qwen4_card_guard.hpp"

#include <cstdint>

namespace qwen4_direct {

struct Qwen4Dims {
    // ---- Core Model Dimensions ----
    static constexpr uint32_t NUM_LAYERS       = 40;
    static constexpr uint32_t H                = 2048;
    static constexpr uint32_t V                = 248320;
    static constexpr uint32_t HC_COUNT         = 4;
    static constexpr uint32_t HC_DIM           = 8192;    // HC_COUNT * H
    static constexpr uint32_t HC_LOWRANK       = 256;

    // ---- PLE (Per-Layer Embeddings / N-gram Convolutional Branch at Layer 1, 0-based) ----
    static constexpr uint32_t PLE_LAYER        = 1;       // 0-based layer index
    static constexpr uint32_t PLE_NGRAM        = 3;
    static constexpr uint32_t PLE_HEADS        = 16;
    static constexpr uint32_t PLE_CONV_K       = 4;
    static constexpr uint32_t PLE_CONV_DIL     = 3;
    static constexpr uint32_t PLE_CONV_STATE   = 9;       // (PLE_CONV_K - 1) * PLE_CONV_DIL
    static constexpr uint32_t PLE_EMBED_DIM    = 2048;
    static constexpr uint32_t PLE_K_DIM        = 8192;
    static constexpr uint32_t PLE_V_DIM        = 2048;

    // ---- GDN (Gated DeltaNet Linear Attention — 30 layers: l % 4 != 3) ----
    static constexpr uint32_t NUM_GDN_LAYERS   = 30;
    static constexpr uint32_t GDN_HK           = 16;
    static constexpr uint32_t GDN_HV           = 32;
    static constexpr uint32_t GDN_GRP          = 2;       // GDN_HV / GDN_HK
    static constexpr uint32_t GDN_D            = 128;
    static constexpr uint32_t GDN_QKV_DIM      = 8192;    // (16 + 16 + 32) * 128
    static constexpr uint32_t GDN_Z_DIM        = 4096;    // 32 * 128
    static constexpr uint32_t GDN_QKVZ_DIM     = 12288;   // GDN_QKV_DIM + GDN_Z_DIM
    static constexpr uint32_t GDN_AB_DIM       = 64;      // 2 * GDN_HV (alpha + beta)
    static constexpr uint32_t GDN_OUT_IN_DIM   = 4096;    // GDN_HV * GDN_D
    static constexpr uint32_t GDN_CONV_K       = 4;
    static constexpr uint32_t GDN_CONV_STATE   = 3;       // GDN_CONV_K - 1

    // ---- QSA (Query-Sparse Full Attention — 10 layers: l % 4 == 3) ----
    static constexpr uint32_t NUM_FULL_LAYERS  = 10;
    static constexpr uint32_t FULL_ATTN_PERIOD = 4;
    static constexpr uint32_t QSA_HQ           = 16;
    static constexpr uint32_t QSA_HKV          = 2;
    static constexpr uint32_t QSA_GRP          = 8;       // QSA_HQ / QSA_HKV
    static constexpr uint32_t QSA_D            = 256;
    static constexpr uint32_t QSA_ROPE_DIM     = 64;
    static constexpr uint32_t QSA_Q_DIM        = 4096;    // QSA_HQ * QSA_D
    static constexpr uint32_t QSA_KV_DIM       = 512;     // QSA_HKV * QSA_D
    static constexpr uint32_t QSA_G_DIM        = 4096;    // QSA_HQ * QSA_D (output gate)
    static constexpr uint32_t QSA_QKV_G_DIM    = 9216;    // Q=4096 + K=512 + V=512 + G=4096
    static constexpr uint32_t QSA_IDX_HQ       = 4;
    static constexpr uint32_t QSA_IDX_HKV      = 1;
    static constexpr uint32_t QSA_IDX_D        = 128;
    static constexpr uint32_t QSA_IDX_QK_DIM   = 640;     // (QSA_IDX_HQ + QSA_IDX_HKV) * QSA_IDX_D
    static constexpr uint32_t QSA_IDX_RATIO    = 4;
    static constexpr uint32_t QSA_IDX_BUDGET   = 2048;
    static constexpr uint32_t QSA_IDX_BLOCKS   = 512;     // QSA_IDX_BUDGET / QSA_IDX_RATIO
    static constexpr uint32_t QSA_MAX_SEL      = 2051;

    // ---- MoE (256 Routed Experts Top-8 + 1 Shared Expert, N-contiguous [E, K, N] FP8) ----
    static constexpr uint32_t MOE_E            = 256;
    static constexpr uint32_t MOE_TOPK         = 8;
    static constexpr uint32_t MOE_I            = 512;
    static constexpr uint32_t MOE_2I           = 1024;
    static constexpr uint32_t MOE_SH_I         = 512;
    static constexpr uint32_t MOE_SH_2I        = 1024;

    // ---- MTP & Special Tokens ----
    static constexpr uint32_t MTP_LAYERS       = 1;
    static constexpr int32_t  EOS_TOKEN_ID     = 248044;
    static constexpr int32_t  IM_END_TOKEN_ID  = 248046;

    // ---- LM Head Exact 128-Aligned Tile Splits (V = 248320 = 1940 * 128) ----
    static constexpr uint32_t LM_HEAD_TILE_10  = 24832;   // V / 10 = 194 * 128
    static constexpr uint32_t LM_HEAD_TILE_4   = 62080;   // V / 4  = 485 * 128

    // ---- Gaudi2 48 MiB SRAM Hardware Constants ----
    static constexpr uint64_t GAUDI2_SRAM_BYTES    = 0x03000000ull;  // 48 MiB (50,331,648 B)
    static constexpr uint64_t SRAM_RESERVED_BOTTOM = 0x00010000ull;  // 64 KiB reserved for SCAL
    static constexpr uint64_t SRAM_ALIGN           = 256ull;         // 256B TPC/MME cache-line alignment

    static constexpr bool is_full_attn_layer(int l) noexcept { return (l % 4) == 3; }
    static constexpr int  full_attn_idx(int l) noexcept { return l / 4; }            // 0..9
    static constexpr int  gdn_layer_idx(int l) noexcept { return l - (l / 4); }      // 0..29
    static constexpr bool is_ple_layer(int l) noexcept { return l == int(PLE_LAYER); }
};

// Convenience namespace-level constants & helpers matching Qwen4Dims
inline constexpr uint32_t NUM_LAYERS      = Qwen4Dims::NUM_LAYERS;
inline constexpr uint32_t H               = Qwen4Dims::H;
inline constexpr uint32_t V               = Qwen4Dims::V;
inline constexpr uint32_t HC_COUNT        = Qwen4Dims::HC_COUNT;
inline constexpr uint32_t HC_DIM          = Qwen4Dims::HC_DIM;
inline constexpr uint32_t HC_LOWRANK      = Qwen4Dims::HC_LOWRANK;

inline constexpr uint32_t PLE_LAYER       = Qwen4Dims::PLE_LAYER;
inline constexpr uint32_t PLE_NGRAM       = Qwen4Dims::PLE_NGRAM;
inline constexpr uint32_t PLE_HEADS       = Qwen4Dims::PLE_HEADS;
inline constexpr uint32_t PLE_CONV_K      = Qwen4Dims::PLE_CONV_K;
inline constexpr uint32_t PLE_CONV_DIL    = Qwen4Dims::PLE_CONV_DIL;
inline constexpr uint32_t PLE_CONV_STATE  = Qwen4Dims::PLE_CONV_STATE;
inline constexpr uint32_t PLE_EMBED_DIM   = Qwen4Dims::PLE_EMBED_DIM;

inline constexpr uint32_t GDN_HK          = Qwen4Dims::GDN_HK;
inline constexpr uint32_t GDN_HV          = Qwen4Dims::GDN_HV;
inline constexpr uint32_t GDN_GRP         = Qwen4Dims::GDN_GRP;
inline constexpr uint32_t GDN_D           = Qwen4Dims::GDN_D;
inline constexpr uint32_t GDN_QKV_DIM     = Qwen4Dims::GDN_QKV_DIM;
inline constexpr uint32_t GDN_Z_DIM       = Qwen4Dims::GDN_Z_DIM;
inline constexpr uint32_t GDN_QKVZ_DIM    = Qwen4Dims::GDN_QKVZ_DIM;
inline constexpr uint32_t GDN_CONV_K      = Qwen4Dims::GDN_CONV_K;
inline constexpr uint32_t GDN_CONV_STATE  = Qwen4Dims::GDN_CONV_STATE;

inline constexpr uint32_t QSA_HQ          = Qwen4Dims::QSA_HQ;
inline constexpr uint32_t QSA_HKV         = Qwen4Dims::QSA_HKV;
inline constexpr uint32_t QSA_GRP         = Qwen4Dims::QSA_GRP;
inline constexpr uint32_t QSA_D           = Qwen4Dims::QSA_D;
inline constexpr uint32_t QSA_ROPE_DIM    = Qwen4Dims::QSA_ROPE_DIM;
inline constexpr uint32_t QSA_QKV_G_DIM   = Qwen4Dims::QSA_QKV_G_DIM;
inline constexpr uint32_t QSA_IDX_HQ      = Qwen4Dims::QSA_IDX_HQ;
inline constexpr uint32_t QSA_IDX_HKV     = Qwen4Dims::QSA_IDX_HKV;
inline constexpr uint32_t QSA_IDX_D       = Qwen4Dims::QSA_IDX_D;
inline constexpr uint32_t QSA_IDX_RATIO   = Qwen4Dims::QSA_IDX_RATIO;
inline constexpr uint32_t QSA_IDX_BUDGET  = Qwen4Dims::QSA_IDX_BUDGET;
inline constexpr uint32_t QSA_IDX_BLOCKS  = Qwen4Dims::QSA_IDX_BLOCKS;
inline constexpr uint32_t QSA_MAX_SEL     = Qwen4Dims::QSA_MAX_SEL;

inline constexpr uint32_t MOE_E           = Qwen4Dims::MOE_E;
inline constexpr uint32_t MOE_TOPK        = Qwen4Dims::MOE_TOPK;
inline constexpr uint32_t MOE_I           = Qwen4Dims::MOE_I;
inline constexpr uint32_t MOE_SH_I        = Qwen4Dims::MOE_SH_I;

inline constexpr uint32_t MTP_LAYERS      = Qwen4Dims::MTP_LAYERS;
inline constexpr int32_t  EOS_TOKEN_ID    = Qwen4Dims::EOS_TOKEN_ID;
inline constexpr int32_t  IM_END_TOKEN_ID = Qwen4Dims::IM_END_TOKEN_ID;

inline constexpr bool is_full_attn_layer(int l) noexcept { return Qwen4Dims::is_full_attn_layer(l); }
inline constexpr int  full_attn_idx(int l) noexcept { return Qwen4Dims::full_attn_idx(l); }
inline constexpr int  gdn_layer_idx(int l) noexcept { return Qwen4Dims::gdn_layer_idx(l); }
inline constexpr bool is_ple_layer(int l) noexcept { return Qwen4Dims::is_ple_layer(l); }

// Compile-time geometry sanity checks
static_assert(HC_DIM == HC_COUNT * H);
static_assert(PLE_CONV_STATE == (PLE_CONV_K - 1) * PLE_CONV_DIL);
static_assert(GDN_HV == GDN_HK * GDN_GRP);
static_assert(GDN_QKV_DIM == (GDN_HK + GDN_HK + GDN_HV) * GDN_D);
static_assert(GDN_Z_DIM == GDN_HV * GDN_D);
static_assert(GDN_QKVZ_DIM == GDN_QKV_DIM + GDN_Z_DIM);
static_assert(QSA_HQ == QSA_HKV * QSA_GRP);
static_assert(QSA_QKV_G_DIM == (QSA_HQ + QSA_HKV + QSA_HKV + QSA_HQ) * QSA_D);
static_assert(QSA_IDX_BLOCKS * QSA_IDX_RATIO == QSA_IDX_BUDGET);
static_assert(Qwen4Dims::LM_HEAD_TILE_10 * 10u == V && (Qwen4Dims::LM_HEAD_TILE_10 % 128u) == 0u);
static_assert(Qwen4Dims::LM_HEAD_TILE_4 * 4u == V && (Qwen4Dims::LM_HEAD_TILE_4 % 128u) == 0u);

}  // namespace qwen4_direct
