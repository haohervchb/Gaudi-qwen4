// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) MME Hardware Descriptor Dumper (100% CPU-only, ZERO GPU/HPU touched!).
//
// Compiles minimal 1-node BF16 / BF16->F32 / F32->F32 2D "gemm" & 3D "batch_gemm" graphs for
// Gaudi2 (synDeviceGaudi2) via Synapse offline compiler (`synGraphCreate` / `synGraphCreateEager`
// with `PRINT_MME_DESCRIPTORS=1`, no `synDeviceAcquire`), captures `act_*_mme_descriptor_dump_*.txt`
// into `<out-dir>/<shape_name>/`, and validates EVERY descriptor in EVERY template via
// `ep4_direct::MmeTemplate::load_dir()` + strict unsliced geometry assertion.
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

struct ShapeSpec {
    std::string name;
    std::string group;
    bool is_bgemm = false;
    uint64_t B = 1;
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::BF16;
    DType out_dt = DType::BF16;
    bool is_probe = false;  // Probe shapes report pass/fail without aborting the manifest
};

std::vector<ShapeSpec> build_manifest(const std::string& mode) {
    std::vector<ShapeSpec> specs;
    const bool want_dense   = (mode == "dense"   || mode == "all");
    const bool want_gdn     = (mode == "gdn"     || mode == "all");
    const bool want_attn    = (mode == "attn"    || mode == "all");
    const bool want_lmhead  = (mode == "lm_head" || mode == "all");
    const bool want_probes  = (mode == "probes"  || mode == "all");
    const bool want_fused   = (mode == "fused"   || mode == "all");
    const bool want_gdn1k   = (mode == "gdn1k"   || mode == "all");
    const bool want_moebkts = (mode == "moebkts" || mode == "all");
    const bool want_batch8  = (mode == "batch8");
    const bool want_batch64 = (mode == "batch64");
    const bool want_wave2   = (mode == "wave2");

    const std::vector<uint64_t> kRDecode  = {1, 2, 4, 6, 8, 16, 32};
    const std::vector<uint64_t> kRPrefill = {64, 128, 256, 512};
    std::vector<uint64_t> kRAll = kRDecode;
    kRAll.insert(kRAll.end(), kRPrefill.begin(), kRPrefill.end());

    if (want_dense) {
        // ---- Hyper-Connections (HC) ----
        //   hc_down: [R, 8192] x [256, 8192]^T -> [R, 256] BF16 (and F32 variant for accuracy check)
        //   hc_up:   [R, 256]  x [8192, 256]^T -> [R, 8192] BF16
        for (uint64_t R : kRAll) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"hc_down_bf16" + rs, "hc", false, 1, R, kHcH, kHcLowrank, false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"hc_down_f32"  + rs, "hc", false, 1, R, kHcH, kHcLowrank, false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"hc_up_bf16"   + rs, "hc", false, 1, R, kHcLowrank, kHcH, false, true, DType::BF16, DType::BF16, false});
        }

        // ---- Shared 2D BF16 Linear Projections (Decode R=1..32 & Prefill R=64..512) ----
        // Deduplicated by exact (K, N, out_dt) geometry:
        //   gemm_2048x8192_bf16 : ple_k, gdn_qkv, attn_q
        //   gemm_2048x4096_bf16 : gdn_z
        //   gemm_2048x2048_bf16 : ple_v, mtp_fc (plus extra R={24,1024,2048} for 4*R batched fc_hidden!)
        //   gemm_4096x2048_bf16 : gdn_o, attn_o
        //   gemm_2048x1024_bf16 : attn_kv, shared_gu, exp_gu (covers all cap in {1,2,4,8,16,32,64,128,256})
        //   gemm_512x2048_bf16  : shared_dn, exp_dn (covers all cap in {1,2,4,8,16,32,64,128,256})
        //   gemm_2048x640_bf16  : qsa_qk
        //   moe_router_f32      : [R, 2048] x [256, 2048]^T -> [R, 256] F32
        //   gdn_ab_f32          : [R, 2048] x [64, 2048]^T  -> [R, 64]  F32
        for (uint64_t R : kRAll) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x8192_bf16" + rs, "dense", false, 1, R, kH,         8192,       false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x4096_bf16" + rs, "dense", false, 1, R, kH,         kGdnZDim,   false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x2048_bf16" + rs, "dense", false, 1, R, kH,         kH,         false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_4096x2048_bf16" + rs, "dense", false, 1, R, 4096,       kH,         false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x1024_bf16" + rs, "dense", false, 1, R, kH,         kMoeGateUp, false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_512x2048_bf16"  + rs, "dense", false, 1, R, kMoeI,      kH,         false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x640_bf16"  + rs, "dense", false, 1, R, kH,         Qwen4Dims::kQsaQkProjDim, false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"moe_router_f32"      + rs, "moe",   false, 1, R, kH,         kNumExperts,              false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"gdn_ab_f32"          + rs, "gdn",   false, 1, R, kH,         Qwen4Dims::kGdnAbDim,     false, true, DType::BF16, DType::F32,  false});
        }
        // Extra 4*R sizes for batched 4-stream MTP fc_hidden (R=6 -> 24, R=256 -> 1024, R=512 -> 2048)
        for (uint64_t R4 : {24ull, 1024ull, 2048ull}) {
            specs.push_back({"gemm_2048x2048_bf16_R" + std::to_string(R4), "mtp", false, 1, R4, kH, kH, false, true, DType::BF16, DType::BF16, false});
        }
        // R=1024 mega-batch MLP-prep shapes (halves dense weight reads & plan barriers on 2K..131K!)
        specs.push_back({"hc_down_bf16_R1024",      "mega1k", false, 1, 1024, kHcH,       kHcLowrank,  false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"hc_up_bf16_R1024",        "mega1k", false, 1, 1024, kHcLowrank, kHcH,        false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"moe_router_f32_R1024",    "mega1k", false, 1, 1024, kH,         kNumExperts, false, true, DType::BF16, DType::F32,  true});
        specs.push_back({"gemm_2048x1024_bf16_R1024","mega1k",false, 1, 1024, kH,         kMoeGateUp,  false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"gemm_512x2048_bf16_R1024","mega1k", false, 1, 1024, kMoeI,      kH,          false, true, DType::BF16, DType::BF16, true});
    }

    if (want_gdn) {
        // ---- GDN Chunkwise-64 Prefill BGEMMs ----
        // Chunk counts C in {1, 2, 4, 8} (L in {64, 128, 256, 512}):
        //   16*C -> B in {16, 32, 64, 128}  (unique 16 K/Q heads before repeat_interleave -> 2x fewer FLOPs!)
        //   32*C -> B in {32, 64, 128, 256} (32 V/beta heads)
        //
        // 1. gdn_kkt: [B, 64, 128] x [B, 64, 128]^T -> [B, 64, 64] (trans_a=false, trans_b=true)
        // 2. gdn_lu:  [B, 64, 64]  x [B, 64, 128]   -> [B, 64, 128] (trans_a=false, trans_b=false)
        for (uint64_t B : {16ull, 32ull, 64ull, 128ull, 256ull}) {
            const std::string bs = "_B" + std::to_string(B);
            specs.push_back({"gdn_kkt_bf16_f32" + bs, "gdn_bgemm", true, B, kGdnChunk, kGdnDk,    kGdnChunk, false, true,  DType::BF16, DType::F32, false});
            specs.push_back({"gdn_lu_bf16_f32"  + bs, "gdn_bgemm", true, B, kGdnChunk, kGdnChunk, kGdnDv,    false, false, DType::BF16, DType::F32, false});
        }
        // 3. gdn_ws:  [B, 64, 128] x [B, 128, 128]  -> [B, 64, 128]  (W @ S and q_exp @ S; trans_a=false, trans_b=false)
        // 4. gdn_kvn: [B, 128, 64] x [B, 64, 128]   -> [B, 128, 128] (k_dec^T @ v_new; trans_a=true, trans_b=false)
        for (uint64_t B : {32ull, 64ull}) {
            const std::string bs = "_B" + std::to_string(B);
            specs.push_back({"gdn_ws_bf16_f32"  + bs, "gdn_bgemm", true, B, kGdnChunk, kGdnDk,    kGdnDv, false, false, DType::BF16, DType::F32, false});
            specs.push_back({"gdn_kvn_bf16_f32" + bs, "gdn_bgemm", true, B, kGdnDk,    kGdnChunk, kGdnDv, true,  false, DType::BF16, DType::F32, false});
        }

        // Probe pure F32 x F32 -> F32 BGEMMs on Gaudi2 MME (verifies FP32/TF32 unsliced support!)
        if (want_probes) {
            for (uint64_t B : {16ull, 32ull, 64ull, 128ull, 256ull}) {
                const std::string bs = "_B" + std::to_string(B);
                specs.push_back({"gdn_kkt_f32" + bs, "gdn_f32_probe", true, B, kGdnChunk, kGdnDk,    kGdnChunk, false, true,  DType::F32, DType::F32, true});
                specs.push_back({"gdn_lu_f32"  + bs, "gdn_f32_probe", true, B, kGdnChunk, kGdnChunk, kGdnDv,    false, false, DType::F32, DType::F32, true});
            }
            for (uint64_t B : {32ull, 64ull}) {
                const std::string bs = "_B" + std::to_string(B);
                specs.push_back({"gdn_ws_f32"  + bs, "gdn_f32_probe", true, B, kGdnChunk, kGdnDk,    kGdnDv, false, false, DType::F32, DType::F32, true});
                specs.push_back({"gdn_kvn_f32" + bs, "gdn_f32_probe", true, B, kGdnDk,    kGdnChunk, kGdnDv, true,  false, DType::F32, DType::F32, true});
            }
        }
    }

    if (want_attn) {
        // ---- Full Attention Prefill & Decode GQA FlashAttention BGEMMs (B_kv=2, 8 Q heads/KV, D=256) ----
        //   gqa_qk: [2, 8*Rq, 256] x [2, Ck, 256]^T -> [2, 8*Rq, Ck]  BF16 -> F32
        //   gqa_pv: [2, 8*Rq, Ck]  x [2, Ck, 256]   -> [2, 8*Rq, 256] BF16 -> F32 (trans_b=false)
        for (uint64_t Rq : {64ull, 128ull, 256ull, 512ull}) {
            for (uint64_t Ck : {128ull, 256ull}) {
                const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
                specs.push_back({"gqa_qk_f32" + tag, "attn_gqa", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, kAttnD, Ck,     false, true,  DType::BF16, DType::F32, false});
                specs.push_back({"gqa_pv_f32" + tag, "attn_gqa", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, Ck,     kAttnD, false, false, DType::BF16, DType::F32, false});
            }
        }
        // Large-Ck Dense FlashGQA BGEMMs (Q512_K512, Q256_K512, Q256_K1024, Q128_K1024, Q128_K2048!)
        for (auto [Rq, Ck] : std::vector<std::pair<uint64_t, uint64_t>>{
                 {512ull, 512ull}, {256ull, 512ull}, {256ull, 1024ull}, {128ull, 1024ull}, {128ull, 2048ull}}) {
            const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
            specs.push_back({"gqa_qk_f32" + tag, "attn_gqa_lg", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, kAttnD, Ck,     false, true,  DType::BF16, DType::F32, true});
            specs.push_back({"gqa_pv_f32" + tag, "attn_gqa_lg", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, Ck,     kAttnD, false, false, DType::BF16, DType::F32, true});
        }
        // Decode GQA FlashAttention BGEMMs (Rq in {1, 2, 4, 6, 8, 16, 32}, Ck=256)
        for (uint64_t Rq : kRDecode) {
            const uint64_t Ck = 256ull;
            const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
            specs.push_back({"gqa_qk_f32" + tag, "attn_gqa_dec", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, kAttnD, Ck,     false, true,  DType::BF16, DType::F32, false});
            specs.push_back({"gqa_pv_f32" + tag, "attn_gqa_dec", true, kAttnHkv, Qwen4Dims::kAttnGqaGroup * Rq, Ck,     kAttnD, false, false, DType::BF16, DType::F32, false});
        }

        // ---- QSA Indexer Scoring GEMM (H_q=4, H_kv=1, D=128 -> 2D GEMM [4*Rq, 128] x [Nb_tile, 128]^T -> F32) ----
        for (uint64_t Rq : {1ull, 2ull, 4ull, 6ull, 8ull, 16ull, 32ull, 64ull, 128ull, 256ull}) {
            for (uint64_t Nb : {256ull, 512ull, 1024ull}) {
                const std::string tag = "_Q" + std::to_string(Rq) + "_Nb" + std::to_string(Nb);
                specs.push_back({"qsa_score_f32" + tag, "qsa", false, 1, kQsaHq * Rq, kQsaD, Nb, false, true, DType::BF16, DType::F32, false});
            }
        }
        // Long-context full-Nb QSA scoring GEMMs (including larger Q128/Q256 for fewer K_comp reads & ping-pong overlap!)
        for (auto [Rq, Nb] : std::vector<std::pair<uint64_t, uint64_t>>{
                 {256ull, 2048ull}, {256ull, 4096ull}, {128ull, 8192ull}, {256ull, 8192ull},
                 {64ull, 16384ull}, {256ull, 16384ull}, {32ull, 32768ull}, {128ull, 32768ull}, {256ull, 32768ull}}) {
            const std::string tag = "_Q" + std::to_string(Rq) + "_Nb" + std::to_string(Nb);
            specs.push_back({"qsa_score_f32" + tag, "qsa_long", false, 1, kQsaHq * Rq, kQsaD, Nb, false, true, DType::BF16, DType::F32, true});
        }
        // Long-context Decode QSA scoring GEMMs (R in {1,2,4,6,8}, Nb in {2048..32768}, output <= 4 MiB in SRAM!)
        for (uint64_t Rq : {1ull, 2ull, 4ull, 6ull, 8ull}) {
            for (uint64_t Nb : {2048ull, 4096ull, 8192ull, 16384ull, 32768ull}) {
                const std::string tag = "_Q" + std::to_string(Rq) + "_Nb" + std::to_string(Nb);
                specs.push_back({"qsa_score_f32" + tag, "qsa_dec_long", false, 1, kQsaHq * Rq, kQsaD, Nb, false, true, DType::BF16, DType::F32, true});
            }
        }
    }

    if (want_lmhead) {
        // ---- Sliced lm_head (4 slices of 62080 == 248320, 62080 % 128 == 0) ----
        for (uint64_t R : kRDecode) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"lm_head_s4_bf16" + rs, "lm_head", false, 1, R, kH, kVocabSlice, false, true, DType::BF16, DType::BF16, false});
        }
        // Probe R=64 sliced lm_head as well as unsliced full N=248320 lm_head for R in {1, 2, 4, 6, 8}
        if (want_probes) {
            specs.push_back({"lm_head_s4_bf16_R64", "lm_head_probe", false, 1, 64, kH, kVocabSlice, false, true, DType::BF16, DType::BF16, true});
            for (uint64_t R : {1ull, 2ull, 4ull, 6ull, 8ull}) {
                const std::string rs = "_R" + std::to_string(R);
                specs.push_back({"lm_head_full_bf16" + rs, "lm_head_probe", false, 1, R, kH, kVocab, false, true, DType::BF16, DType::BF16, true});
            }
        }
    }

    if (want_probes) {
        // ---- Probe hc_inj: [R, 8192] x [4, 8192]^T -> [R, 4] BF16 -> F32 (tiny N=4; fallback is 1-pass TPC) ----
        for (uint64_t R : kRAll) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"hc_inj_f32" + rs, "hc_inj_probe", false, 1, R, kHcH, kHcCount, false, true, DType::BF16, DType::F32, true});
        }
    }

    if (want_fused) {
        // ---- In-Memory Fused Projection GEMMs (Zero-copy contiguous in .ep4w! TPC hardware strides[] reads slices!) ----
        //   gemm_2048x12352_bf16 : GDN in_proj_qkv(8192) + in_proj_z(4096) + in_proj_ab(64)
        //   gemm_2048x12288_bf16 : GDN in_proj_qkv(8192) + in_proj_z(4096)
        //   gemm_2048x9856_bf16  : FullAttn q_proj(8192) + kv_proj(1024) + idx_qk_proj(640)
        //   gemm_2048x9216_bf16  : FullAttn q_proj(8192) + kv_proj(1024)
        //   gemm_2048x1280_bf16  : MoE router(256) + shared_gate_up(1024)
        //   gemm_2048x10240_bf16 : PLE key_proj(8192) + value_proj(2048)
        for (uint64_t R : {1ull, 2ull, 4ull, 6ull, 8ull, 64ull, 128ull, 256ull, 512ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x12352_bf16" + rs, "fused", false, 1, R, kH, 12352, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x12288_bf16" + rs, "fused", false, 1, R, kH, 12288, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9856_bf16"  + rs, "fused", false, 1, R, kH,  9856, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9216_bf16"  + rs, "fused", false, 1, R, kH,  9216, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x1280_bf16"  + rs, "fused", false, 1, R, kH,  1280, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x10240_bf16" + rs, "fused", false, 1, R, kH, 10240, false, true, DType::BF16, DType::BF16, true});
        }
        specs.push_back({"gemm_2048x1280_bf16_R1024", "fused", false, 1, 1024, kH,   1280,     false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"hc_inj_f32_R1024",          "fused", false, 1, 1024, kHcH, kHcCount, false, true, DType::BF16, DType::F32,  true});
    }

    if (want_gdn1k) {
        specs.push_back({"gdn_ab_f32_R1024",          "gdn1k", false, 1, 1024, kH,   Qwen4Dims::kGdnAbDim, false, true, DType::BF16, DType::F32,  false});
        specs.push_back({"gemm_2048x8192_bf16_R1024", "gdn1k", false, 1, 1024, kH,   8192,                 false, true, DType::BF16, DType::BF16, false});
        specs.push_back({"gemm_2048x4096_bf16_R1024", "gdn1k", false, 1, 1024, kH,   kGdnZDim,             false, true, DType::BF16, DType::BF16, false});
        specs.push_back({"gemm_4096x2048_bf16_R1024", "gdn1k", false, 1, 1024, 4096, kH,                   false, true, DType::BF16, DType::BF16, false});
    }

    if (want_moebkts) {
        for (uint64_t R : {48ull, 96ull, 192ull, 384ull, 768ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x1024_bf16" + rs, "moebkts", false, 1, R, kH,    kMoeGateUp, false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_512x2048_bf16"  + rs, "moebkts", false, 1, R, kMoeI, kH,         false, true, DType::BF16, DType::BF16, false});
        }
    }

    if (want_batch8) {
        // Complete C=8 batched decode & K=4 speculative verify MME descriptors (R in {12, 16, 20, 24, 28, 32})
        // Dumped isolated in direct/mme_descs_batch8/ (never touches live mme_descs/).
        for (uint64_t R : {12ull, 20ull, 24ull, 28ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"hc_down_bf16"        + rs, "b8_hc",    false, 1, R, kHcH,       kHcLowrank,                false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"hc_up_bf16"          + rs, "b8_hc",    false, 1, R, kHcLowrank, kHcH,                      false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"hc_inj_f32"          + rs, "b8_hc",    false, 1, R, kHcH,       kHcCount,                  false, true, DType::BF16, DType::F32,  true});
            specs.push_back({"gemm_2048x8192_bf16" + rs, "b8_dense", false, 1, R, kH,         8192,                      false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x4096_bf16" + rs, "b8_dense", false, 1, R, kH,         kGdnZDim,                  false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x2048_bf16" + rs, "b8_dense", false, 1, R, kH,         kH,                        false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_4096x2048_bf16" + rs, "b8_dense", false, 1, R, 4096,       kH,                        false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x1024_bf16" + rs, "b8_dense", false, 1, R, kH,         kMoeGateUp,                false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_512x2048_bf16"  + rs, "b8_dense", false, 1, R, kMoeI,      kH,                        false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x640_bf16"  + rs, "b8_dense", false, 1, R, kH,         Qwen4Dims::kQsaQkProjDim,  false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"moe_router_f32"      + rs, "b8_moe",   false, 1, R, kH,         kNumExperts,               false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"gdn_ab_f32"          + rs, "b8_gdn",   false, 1, R, kH,         Qwen4Dims::kGdnAbDim,      false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"lm_head_s4_bf16"     + rs, "b8_lm",    false, 1, R, kH,         kVocabSlice,               false, true, DType::BF16, DType::BF16, false});
        }
        for (uint64_t R : {12ull, 16ull, 20ull, 24ull, 28ull, 32ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x12352_bf16" + rs, "b8_fused", false, 1, R, kH, 12352,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x12288_bf16" + rs, "b8_fused", false, 1, R, kH, 12288,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9856_bf16"  + rs, "b8_fused", false, 1, R, kH,  9856,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9216_bf16"  + rs, "b8_fused", false, 1, R, kH,  9216,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x1280_bf16"  + rs, "b8_fused", false, 1, R, kH,  1280,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x10240_bf16" + rs, "b8_fused", false, 1, R, kH, 10240,  false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"lm_head_full_bf16"    + rs, "b8_lm",    false, 1, R, kH, kVocab, false, true, DType::BF16, DType::BF16, true});
        }
    }

    if (want_batch64) {
        // Complete B=1..64 decode & B=1..32 K=1..8 (R <= 128) verify MME descriptors in direct/mme_descs_batch64/
        // (isolated from live direct/mme_descs/ and direct/mme_descs_batch8/).
        for (uint64_t R : {40ull, 48ull, 56ull, 80ull, 96ull, 112ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"hc_down_bf16"         + rs, "b64_hc",    false, 1, R, kHcH,       kHcLowrank,               false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"hc_up_bf16"           + rs, "b64_hc",    false, 1, R, kHcLowrank, kHcH,                     false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"hc_inj_f32"           + rs, "b64_hc",    false, 1, R, kHcH,       kHcCount,                 false, true, DType::BF16, DType::F32,  true});
            specs.push_back({"gemm_2048x8192_bf16"  + rs, "b64_dense", false, 1, R, kH,         8192,                     false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x4096_bf16"  + rs, "b64_dense", false, 1, R, kH,         kGdnZDim,                 false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x2048_bf16"  + rs, "b64_dense", false, 1, R, kH,         kH,                       false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_4096x2048_bf16"  + rs, "b64_dense", false, 1, R, 4096,       kH,                       false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x1024_bf16"  + rs, "b64_dense", false, 1, R, kH,         kMoeGateUp,               false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_512x2048_bf16"   + rs, "b64_dense", false, 1, R, kMoeI,      kH,                       false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x640_bf16"   + rs, "b64_dense", false, 1, R, kH,         Qwen4Dims::kQsaQkProjDim, false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"moe_router_f32"       + rs, "b64_moe",   false, 1, R, kH,         kNumExperts,              false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"gdn_ab_f32"           + rs, "b64_gdn",   false, 1, R, kH,         Qwen4Dims::kGdnAbDim,     false, true, DType::BF16, DType::F32,  false});
            specs.push_back({"lm_head_s4_bf16"      + rs, "b64_lm",    false, 1, R, kH,         kVocabSlice,              false, true, DType::BF16, DType::BF16, false});
            specs.push_back({"gemm_2048x12352_bf16" + rs, "b64_fused", false, 1, R, kH,         12352,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x12288_bf16" + rs, "b64_fused", false, 1, R, kH,         12288,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9856_bf16"  + rs, "b64_fused", false, 1, R, kH,          9856,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9216_bf16"  + rs, "b64_fused", false, 1, R, kH,          9216,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x1280_bf16"  + rs, "b64_fused", false, 1, R, kH,          1280,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x10240_bf16" + rs, "b64_fused", false, 1, R, kH,         10240,                    false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"lm_head_full_bf16"    + rs, "b64_lm",    false, 1, R, kH,         kVocab,                   false, true, DType::BF16, DType::BF16, true});
        }
        // Missing R=64 / R=128 LM-head templates (all other R=64/128 dense/HC/GDN/fused already live in mme_descs/)
        specs.push_back({"lm_head_s4_bf16_R128",   "b64_lm", false, 1, 128, kH, kVocabSlice, false, true, DType::BF16, DType::BF16, false});
        specs.push_back({"lm_head_full_bf16_R64",  "b64_lm", false, 1,  64, kH, kVocab,      false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"lm_head_full_bf16_R128", "b64_lm", false, 1, 128, kH, kVocab,      false, true, DType::BF16, DType::BF16, true});
        // Q=3 QSA scoring templates for K=3 speculative verify (B=32, K=3 -> R=96)
        for (uint64_t Nb : {512ull, 1024ull, 2048ull, 4096ull, 8192ull, 16384ull, 32768ull}) {
            specs.push_back({"qsa_score_f32_Q3_Nb" + std::to_string(Nb), "b64_qsa", false, 1, kQsaHq * 3ull, kQsaD, Nb, false, true, DType::BF16, DType::F32, true});
        }
    }

    if (want_wave2) {
        // Warroom Wave 2 MME descriptors -> isolated direct/mme_descs_w2/ (zero touch to live direct/mme_descs/!):
        // 1. R=2048 / R=4096 / R=8192 macro-tiles for HC, MLP Route/Shared, Attn Pre/Out, GDN in_proj!
        specs.push_back({"hc_down_bf16_R2048",        "w2_hc",   false, 1, 2048, kHcH,       kHcLowrank,               false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"hc_up_bf16_R2048",          "w2_hc",   false, 1, 2048, kHcLowrank, kHcH,                     false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"hc_inj_f32_R2048",          "w2_hc",   false, 1, 2048, kHcH,       kHcCount,                 false, true, DType::BF16, DType::F32,  true});
        specs.push_back({"moe_router_f32_R2048",      "w2_mlp",  false, 1, 2048, kH,         kNumExperts,              false, true, DType::BF16, DType::F32,  true});
        specs.push_back({"gemm_2048x1280_bf16_R2048", "w2_mlp",  false, 1, 2048, kH,         1280,                     false, true, DType::BF16, DType::BF16, true});
        for (uint64_t R : {2048ull, 4096ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x1024_bf16" + rs, "w2_mlp", false, 1, R, kH,    kMoeGateUp, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_512x2048_bf16"  + rs, "w2_mlp", false, 1, R, kMoeI, kH,         false, true, DType::BF16, DType::BF16, true});
        }
        for (uint64_t R : {2048ull, 4096ull, 8192ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_4096x2048_bf16" + rs, "w2_out", false, 1, R, 4096, kH, false, true, DType::BF16, DType::BF16, true});
        }
        for (uint64_t R : {1024ull, 2048ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x9216_bf16"  + rs, "w2_attn", false, 1, R, kH, 9216,                     false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x640_bf16"   + rs, "w2_attn", false, 1, R, kH, Qwen4Dims::kQsaQkProjDim, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x9856_bf16"  + rs, "w2_attn", false, 1, R, kH, 9856,                     false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_2048x12352_bf16" + rs, "w2_gdn",  false, 1, R, kH, 12352,                    false, true, DType::BF16, DType::BF16, true});
        }
        // 2. Candidate MoE intermediate / large bucket geometries (64/128/256-aligned)
        for (uint64_t R : {160ull, 224ull, 320ull, 448ull, 640ull, 896ull, 1280ull, 1536ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"gemm_2048x1024_bf16" + rs, "w2_moe", false, 1, R, kH,    kMoeGateUp, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"gemm_512x2048_bf16"  + rs, "w2_moe", false, 1, R, kMoeI, kH,         false, true, DType::BF16, DType::BF16, true});
        }
    }

    return specs;
}

synTensor make_persistent_tensor(synGraphHandle graph,
                                 std::vector<synSectionHandle>& sections,
                                 const std::string& name,
                                 const std::vector<uint64_t>& logical_shape,
                                 DType dt) {
    synTensor t = nullptr;
    syn_check(synTensorHandleCreate(&t, graph, DATA_TENSOR, name.c_str()), ("create " + name).c_str());
    synTensorGeometry geo{};
    geo.dims = static_cast<uint32_t>(logical_shape.size());
    for (size_t d = 0; d < logical_shape.size(); ++d) {
        geo.sizes[d] = logical_shape[logical_shape.size() - 1 - d];
    }
    syn_check(synTensorSetGeometry(t, &geo, synGeometrySizes), ("geo " + name).c_str());
    syn_check(synTensorSetDeviceDataType(t, sdk_type(dt)), ("dt " + name).c_str());
    synSectionHandle sec = nullptr;
    syn_check(synSectionCreate(&sec, 0, graph), "synSectionCreate");
    syn_check(synSectionSetPersistent(sec, true), "synSectionSetPersistent");
    syn_check(synTensorAssignToSection(t, sec, 0), ("assign " + name).c_str());
    sections.push_back(sec);
    return t;
}

void clear_dump_files(const std::vector<fs::path>& search_dirs) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.(txt|bin)$)");
    for (const auto& d : search_dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) {
                fs::remove(e.path());
            }
        }
    }
}

size_t collect_dump_files(const std::vector<fs::path>& search_dirs, const fs::path& dst_dir) {
    const std::regex txt_re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    fs::create_directories(dst_dir);
    for (const auto& e : fs::directory_iterator(dst_dir)) {
        if (e.is_regular_file() && std::regex_search(e.path().filename().string(), txt_re)) {
            fs::remove(e.path());
        }
    }
    size_t moved = 0;
    for (const auto& d : search_dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (!e.is_regular_file()) continue;
            const std::string fn = e.path().filename().string();
            if (!std::regex_search(fn, txt_re)) continue;
            fs::copy_file(e.path(), dst_dir / fn, fs::copy_options::overwrite_existing);
            fs::remove(e.path());
            ++moved;
        }
        if (moved > 0) break;
    }
    return moved;
}

bool check_unsliced_geometry(const ShapeSpec& s, const MmeTemplate& tmpl, std::string& reason) {
    if (tmpl.descs.empty()) {
        reason = "empty descriptor list";
        return false;
    }
    const uint64_t exp_fcdA = s.trans_a ? s.M : s.K;
    const uint64_t exp_totA = s.B * s.M * s.K;
    const uint64_t exp_fcdB = s.trans_b ? s.K : s.N;
    const uint64_t exp_totB = s.B * s.K * s.N;
    const uint64_t exp_fcdC = s.N;
    const uint64_t exp_totC = s.B * s.M * s.N;

    auto get32 = [](const MmeDesc& d, uint32_t off) -> uint32_t { return d.words[(off - 8) / 4]; };
    auto get64 = [&](const MmeDesc& d, uint32_t off) -> uint64_t {
        return uint64_t(get32(d, off)) | (uint64_t(get32(d, off + 4)) << 32);
    };

    const uint64_t baseA0 = get64(tmpl.descs[0], 0x18);
    const uint64_t baseB0 = get64(tmpl.descs[0], 0x20);
    const uint64_t baseC0 = get64(tmpl.descs[0], 0x10);

    for (size_t i = 0; i < tmpl.descs.size(); ++i) {
        const auto& d = tmpl.descs[i];
        const uint64_t fcdA = get32(d, 0x40), totA = get32(d, 0x50);
        const uint64_t fcdB = get32(d, 0x98), totB = get32(d, 0xA8);
        const uint64_t fcdC = get32(d, 0xF0), totC = get32(d, 0x100);
        const uint64_t baseA = get64(d, 0x18);
        const uint64_t baseB = get64(d, 0x20);
        const uint64_t baseC = get64(d, 0x10);

        if (fcdA != exp_fcdA || totA != exp_totA || fcdB != exp_fcdB || totB != exp_totB ||
            fcdC != exp_fcdC || totC != exp_totC) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "sliced MME descriptor[%zu] for %s: A=[%llu,%llu]!=[%llu,%llu] "
                          "B=[%llu,%llu]!=[%llu,%llu] C=[%llu,%llu]!=[%llu,%llu]",
                          i, s.name.c_str(),
                          (unsigned long long)fcdA, (unsigned long long)totA,
                          (unsigned long long)exp_fcdA, (unsigned long long)exp_totA,
                          (unsigned long long)fcdB, (unsigned long long)totB,
                          (unsigned long long)exp_fcdB, (unsigned long long)exp_totB,
                          (unsigned long long)fcdC, (unsigned long long)totC,
                          (unsigned long long)exp_fcdC, (unsigned long long)exp_totC);
            reason = buf;
            return false;
        }
        if (baseA != baseA0 || baseB != baseB0 || baseC != baseC0) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                          "varying baseAddr in descriptor[%zu] for %s: A=0x%llx/0x%llx B=0x%llx/0x%llx C=0x%llx/0x%llx",
                          i, s.name.c_str(),
                          (unsigned long long)baseA, (unsigned long long)baseA0,
                          (unsigned long long)baseB, (unsigned long long)baseB0,
                          (unsigned long long)baseC, (unsigned long long)baseC0);
            reason = buf;
            return false;
        }
    }
    return true;
}

struct DumpOutcome {
    bool ok = false;
    bool used_eager = false;
    size_t n_descs = 0;
    uint32_t sig_cnt = 0;
    uint32_t engine_mask = 0;
    std::string error;
};

DumpOutcome dump_one_shape(const ShapeSpec& s, const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
    const fs::path shape_dir = out_dir / s.name;
    std::vector<uint64_t> a_shape, b_shape, o_shape;
    if (s.is_bgemm) {
        a_shape = s.trans_a ? std::vector<uint64_t>{s.B, s.K, s.M} : std::vector<uint64_t>{s.B, s.M, s.K};
        b_shape = s.trans_b ? std::vector<uint64_t>{s.B, s.N, s.K} : std::vector<uint64_t>{s.B, s.K, s.N};
        o_shape = std::vector<uint64_t>{s.B, s.M, s.N};
    } else {
        a_shape = s.trans_a ? std::vector<uint64_t>{s.K, s.M} : std::vector<uint64_t>{s.M, s.K};
        b_shape = s.trans_b ? std::vector<uint64_t>{s.N, s.K} : std::vector<uint64_t>{s.K, s.N};
        o_shape = std::vector<uint64_t>{s.M, s.N};
    }

    auto compile_and_dump = [&](bool use_eager, MmeTemplate& out_tmpl, std::string& err) -> bool {
        clear_dump_files(search_dirs);
        synGraphHandle graph = nullptr;
        synRecipeHandle recipe = nullptr;
        std::vector<synSectionHandle> sections;
        auto cleanup = [&]() {
            if (recipe) { (void)synRecipeDestroy(recipe); recipe = nullptr; }
            if (graph)  { (void)synGraphDestroy(graph);   graph = nullptr;  }
            for (auto sec : sections) (void)synSectionDestroy(sec);
            sections.clear();
        };
        try {
            if (use_eager) syn_check(synGraphCreateEager(&graph, synDeviceGaudi2), "synGraphCreateEager");
            else syn_check(synGraphCreate(&graph, synDeviceGaudi2), "synGraphCreate");

            synTensor ta = make_persistent_tensor(graph, sections, "A", a_shape, s.in_dt);
            synTensor tb = make_persistent_tensor(graph, sections, "B", b_shape, s.in_dt);
            synTensor to = make_persistent_tensor(graph, sections, "C", o_shape, s.out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.trans_a, s.trans_b);
            const char* guid = s.is_bgemm ? "batch_gemm" : "gemm";
            syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), guid, s.name.c_str(), nullptr, nullptr),
                      ("synNodeCreate " + s.name).c_str());
            syn_check(synGraphCompile(&recipe, graph, s.name.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());
            const size_t n_files = collect_dump_files(search_dirs, shape_dir);
            cleanup();
            if (n_files == 0) {
                err = "no mme dump files emitted";
                return false;
            }
            out_tmpl = MmeTemplate::load_dir(shape_dir.string());
            return true;
        } catch (const std::exception& e) {
            cleanup();
            err = e.what();
            return false;
        }
    };

    DumpOutcome res;
    MmeTemplate tmpl;
    std::string err_graph, err_eager;

    bool compiled_ok = compile_and_dump(false, tmpl, err_graph);
    bool geom_ok = compiled_ok && check_unsliced_geometry(s, tmpl, err_graph);

    if (!geom_ok) {
        res.used_eager = true;
        compiled_ok = compile_and_dump(true, tmpl, err_eager);
        geom_ok = compiled_ok && check_unsliced_geometry(s, tmpl, err_eager);
    }

    if (!geom_ok) {
        std::error_code ec;
        fs::remove_all(shape_dir, ec);
        res.ok = false;
        res.error = "graph=(" + err_graph + ") eager=(" + err_eager + ")";
        std::printf("[%s] %-28s (%s->%s) B=%-3llu [%llu,%llu]%sx[%llu,%llu]%s -> FAILED: %s\n",
                    s.is_probe ? "PROBE-FAIL" : "FAIL      ",
                    s.name.c_str(),
                    dtype_name(s.in_dt), dtype_name(s.out_dt),
                    (unsigned long long)s.B,
                    (unsigned long long)(s.trans_a ? s.K : s.M), (unsigned long long)(s.trans_a ? s.M : s.K),
                    s.trans_a ? "^T" : "  ",
                    (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                    s.trans_b ? "^T" : "  ",
                    res.error.c_str());
        std::fflush(stdout);
        return res;
    }

    res.ok = true;
    res.n_descs = tmpl.descs.size();
    res.sig_cnt = tmpl.signal_count;
    res.engine_mask = tmpl.engine_mask;
    std::printf("[%s] %-28s (%s->%s) B=%-3llu [%llu,%llu]%sx[%llu,%llu]%s -> descs=%3zu sig=%3u mask=0x%x\n",
                res.used_eager ? (s.is_probe ? "probe-eag" : "eager    ") : (s.is_probe ? "probe-ok " : "ok       "),
                s.name.c_str(),
                dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.B,
                (unsigned long long)(s.trans_a ? s.K : s.M), (unsigned long long)(s.trans_a ? s.M : s.K),
                s.trans_a ? "^T" : "  ",
                (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ",
                res.n_descs, res.sig_cnt, res.engine_mask);
    std::fflush(stdout);
    return res;
}

int run_dims_selftest() {
    // 1. Verify reserved allowlist {1, 4, 6, 7} and forbidden {0, 2, 3, 5, 8, -1}
    for (int m : {1, 4, 6, 7}) {
        if (!is_allowed_module_id(m)) throw std::runtime_error("allowed module rejected");
        assert_allowed_module_id(m);
    }
    for (int m : {-1, 0, 2, 3, 5, 8, 99}) {
        if (is_allowed_module_id(m)) throw std::runtime_error("forbidden module accepted");
    }
    if (module_to_numa(1) != 0 || module_to_numa(4) != 1 || module_to_numa(6) != 1 || module_to_numa(7) != 1) {
        throw std::runtime_error("module_to_numa mismatch");
    }

    // 2. Verify layer schedule (10 full-attn at 3,7,...,39; 30 GDN; PLE at 1)
    uint32_t n_full = 0, n_gdn = 0, n_ple = 0;
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const bool is_full = Qwen4Dims::is_full_attn_layer(l);
        if (is_full) ++n_full;
        else ++n_gdn;
        if (Qwen4Dims::is_ple_layer(l)) ++n_ple;
    }
    if (n_full != 10 || n_gdn != 30 || n_ple != 1 || !Qwen4Dims::is_full_attn_layer(3) ||
        !Qwen4Dims::is_full_attn_layer(39) || Qwen4Dims::is_full_attn_layer(0)) {
        throw std::runtime_error("layer topology check failed");
    }

    // 3. Verify SramBump reserves first 64 KiB and checks 48 MiB limit
    SramBump bump(0x10000000ull);
    const uint64_t a0 = bump.alloc("buf0", 1024);
    if (a0 != 0x10000000ull + kScalReserveBytes) throw std::runtime_error("SramBump did not reserve 64 KiB");
    bump.assert_fits();

    // 4. Verify ModuleFileLock non-blocking exclusive flock and contention detection
    {
        ModuleFileLock lk1(7);
        if (!lk1.locked()) throw std::runtime_error("ModuleFileLock did not lock");
        bool threw = false;
        try {
            ModuleFileLock lk2(7);
            (void)lk2;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error("ModuleFileLock did not block second non-blocking lock");
    }
    {
        // Re-acquiring after release must succeed
        ModuleFileLock lk3(7);
        if (!lk3.locked()) throw std::runtime_error("ModuleFileLock re-acquire failed");
    }

    std::printf("qwen4_dims.hpp CPU selftest: PASS (allowlist={1,4,6,7}, NUMA, layers=30GDN+10Attn+L1PLE, SramBump, ModuleFileLock)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string out_dir_str = qwen4_direct::bf16_path("direct/mme_descs");
    std::string filter;
    bool list_only = false;
    bool selftest_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir_str = argv[++i];
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--list") list_only = true;
        else if (a == "--selftest") selftest_only = true;
    }

    if (selftest_only) {
        try {
            return run_dims_selftest();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "SELFTEST ERROR: %s\n", e.what());
            return 1;
        }
    }

    auto all_specs = build_manifest(mode);
    std::vector<ShapeSpec> specs;
    for (const auto& s : all_specs) {
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        specs.push_back(s);
    }

    if (list_only) {
        std::printf("Qwen4-35B-A3B BF16 MME Manifest (mode=%s, count=%zu):\n", mode.c_str(), specs.size());
        for (const auto& s : specs) {
            std::printf("  %-28s %-14s %s B=%-3llu M=%-4llu K=%-5llu N=%-6llu ta=%d tb=%d %s->%s%s\n",
                        s.name.c_str(), s.group.c_str(), s.is_bgemm ? "bgemm" : "gemm ",
                        (unsigned long long)s.B, (unsigned long long)s.M,
                        (unsigned long long)s.K, (unsigned long long)s.N,
                        int(s.trans_a), int(s.trans_b),
                        dtype_name(s.in_dt), dtype_name(s.out_dt),
                        s.is_probe ? " [probe]" : "");
        }
        return 0;
    }

    try {
        const fs::path out_dir = fs::absolute(fs::path(out_dir_str));
        const fs::path stage_dir = out_dir / "_mme_dump_stage";
        fs::create_directories(stage_dir / "mme_debug");

        auto apply_dump_env = [&]() {
            setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
            setenv("PRINT_MME_DESCRIPTORS", "1", 1);
            setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
            setenv("LOG_LEVEL_MME_STACK", "0", 1);
            setenv("HABANA_LOGS", stage_dir.c_str(), 1);
            setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
            setenv("ENABLE_PIPELINE_MANAGEMENT", "false", 1);
            setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
            setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
            setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
            if (!std::getenv("GC_KERNEL_PATH") && fs::is_regular_file("/usr/lib/habanalabs/libtpc_kernels.so")) {
                setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
            }
        };
        if (std::getenv("_QWEN4_MME_DUMP_REEXEC") == nullptr) {
            apply_dump_env();
            setenv("_QWEN4_MME_DUMP_REEXEC", "1", 1);
            execv("/proc/self/exe", argv);
        } else {
            apply_dump_env();
        }

        const std::vector<fs::path> search_dirs = {
            stage_dir / "mme_debug",
            stage_dir,
            fs::current_path() / "mme_debug",
        };

        const auto t0 = std::chrono::steady_clock::now();
        syn_check(synInitialize(), "synInitialize");
        (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
        (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
        (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
        (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
        (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
        (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
        (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

        std::printf("=== Dumping %zu Qwen4-35B-A3B BF16 MME descriptors (mode=%s, 100%% CPU-only) -> %s ===\n",
                    specs.size(), mode.c_str(), out_dir.c_str());
        std::fflush(stdout);

        size_t req_ok = 0, req_fail = 0, probe_ok = 0, probe_fail = 0;
        std::vector<std::string> failed_req, failed_probe;
        for (const auto& s : specs) {
            const DumpOutcome out = dump_one_shape(s, out_dir, search_dirs);
            if (s.is_probe) {
                if (out.ok) ++probe_ok;
                else { ++probe_fail; failed_probe.push_back(s.name + ": " + out.error); }
            } else {
                if (out.ok) ++req_ok;
                else { ++req_fail; failed_req.push_back(s.name + ": " + out.error); }
            }
        }

        (void)synDestroy();
        std::error_code ec;
        fs::remove_all(stage_dir, ec);

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("\n=== SUMMARY (%.2f s) ===\n", sec);
        std::printf("  Required templates : %zu PASS, %zu FAIL (total %zu)\n", req_ok, req_fail, req_ok + req_fail);
        std::printf("  Probe templates    : %zu PASS, %zu FAIL (total %zu)\n", probe_ok, probe_fail, probe_ok + probe_fail);
        std::printf("  Total unsliced dirs: %zu in %s\n", req_ok + probe_ok, out_dir.c_str());
        if (!failed_req.empty()) {
            std::printf("  FAILED REQUIRED:\n");
            for (const auto& f : failed_req) std::printf("    - %s\n", f.c_str());
        }
        if (!failed_probe.empty()) {
            std::printf("  FAILED PROBES:\n");
            for (const auto& f : failed_probe) std::printf("    - %s\n", f.c_str());
        }
        std::fflush(stdout);
        return (req_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
