// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 MME Hardware Descriptor Dumper (100% CPU-only, zero GPU touched!).
//
// Compiles minimal 1-node FP8/BF16 GEMM & BGEMM graphs for Gaudi2 (synDeviceGaudi2) via Synapse offline compiler,
// captures `act_*_mme_descriptor_dump_*.txt` into `<out-dir>/<shape_name>/`, and validates every template via
// `ep4_direct::MmeTemplate::load_dir()` + unsliced geometry assertion.
//
// IMPORTANT LAYOUT CONVENTION:
//   - Dense projections (HC, GDN, PLE, QSA, Router, Shared Expert, MTP, LM Head): [N, K] row-major (`trans_b = true`).
//   - Routed MoE expert weights: N-contiguous [E, K, N] (`w13 [256, 2048, 1024]`, `w2 [256, 512, 2048]`, `trans_b = false`)
//     so BOTH 24-TPC FP8 GEMV decode and MME 1-plan FP8 prefill read the exact same HBM tensor!
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;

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
    DType in_dt = DType::F8;
    DType out_dt = DType::BF16;
    bool optional_unsliced = false;  // if true, skip cleanly (remove dir) when Synapse forces slicing
};

struct DumpResult {
    bool dumped = false;
    bool used_eager = false;
    size_t num_descs = 0;
    uint32_t signal_count = 0;
    uint32_t engine_mask = 0;
    std::string skip_reason;
};

std::vector<ShapeSpec> build_manifest(const std::string& mode) {
    std::vector<ShapeSpec> specs;
    const bool want_decode  = (mode == "decode"  || mode == "all");
    const bool want_prefill = (mode == "prefill" || mode == "all");
    const bool want_moe     = (mode == "moe"     || mode == "all");
    const bool want_gdn     = (mode == "gdn"     || mode == "all");
    const bool want_qsa     = (mode == "qsa"     || mode == "all");

    auto add_dense_for_R = [&](uint64_t R, const std::string& grp) {
        const std::string rs = "_R" + std::to_string(R);
        // Hyper-Connections (HC): down [R, 8192] x [256, 8192]^T, up [R, 256] x [8192, 256]^T
        specs.push_back({"hc_down_bf16" + rs, grp, false, 1, R, 8192,   256, false, true, DType::BF16, DType::BF16});
        specs.push_back({"hc_down_f8"   + rs, grp, false, 1, R, 8192,   256, false, true, DType::F8,   DType::BF16});
        specs.push_back({"hc_up_bf16"   + rs, grp, false, 1, R,  256,  8192, false, true, DType::BF16, DType::BF16});
        specs.push_back({"hc_up_f8"     + rs, grp, false, 1, R,  256,  8192, false, true, DType::F8,   DType::BF16});

        // GDN (Gated DeltaNet): qkvz [R, 2048] x [12288, 2048]^T, ab [R, 2048] x [64, 2048]^T, out [R, 4096] x [2048, 4096]^T
        specs.push_back({"gdn_qkvz_bf16" + rs, grp, false, 1, R, 2048, 12288, false, true, DType::BF16, DType::BF16});
        specs.push_back({"gdn_qkvz_f8"   + rs, grp, false, 1, R, 2048, 12288, false, true, DType::F8,   DType::BF16});
        specs.push_back({"gdn_ab_bf16"   + rs, grp, false, 1, R, 2048,    64, false, true, DType::BF16, DType::BF16});
        specs.push_back({"gdn_out_bf16"  + rs, grp, false, 1, R, 4096,  2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"gdn_out_f8"    + rs, grp, false, 1, R, 4096,  2048, false, true, DType::F8,   DType::BF16});

        // PLE (Layer 1): ple_k [R, 2048] x [8192, 2048]^T, ple_v [R, 2048] x [2048, 2048]^T
        specs.push_back({"ple_k_bf16" + rs, grp, false, 1, R, 2048, 8192, false, true, DType::BF16, DType::BF16});
        specs.push_back({"ple_v_bf16" + rs, grp, false, 1, R, 2048, 2048, false, true, DType::BF16, DType::BF16});

        // QSA (Full Attention): qkvg [R, 2048] x [9216, 2048]^T, o [R, 4096] x [2048, 4096]^T, idx_qk [R, 2048] x [640, 2048]^T
        specs.push_back({"qsa_qkvg_bf16"   + rs, grp, false, 1, R, 2048, 9216, false, true, DType::BF16, DType::BF16});
        specs.push_back({"qsa_qkvg_f8"     + rs, grp, false, 1, R, 2048, 9216, false, true, DType::F8,   DType::BF16});
        specs.push_back({"qsa_o_bf16"      + rs, grp, false, 1, R, 4096, 2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"qsa_o_f8"        + rs, grp, false, 1, R, 4096, 2048, false, true, DType::F8,   DType::BF16});
        specs.push_back({"qsa_idx_qk_bf16" + rs, grp, false, 1, R, 2048,  640, false, true, DType::BF16, DType::BF16});

        // MoE Router (BF16 -> F32) & Shared Expert (BF16 & F8)
        specs.push_back({"router_bf16" + rs, grp, false, 1, R, 2048,  256, false, true, DType::BF16, DType::F32});
        specs.push_back({"sh_w13_bf16" + rs, grp, false, 1, R, 2048, 1024, false, true, DType::BF16, DType::BF16});
        specs.push_back({"sh_w13_f8"   + rs, grp, false, 1, R, 2048, 1024, false, true, DType::F8,   DType::BF16});
        specs.push_back({"sh_w2_bf16"  + rs, grp, false, 1, R,  512, 2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"sh_w2_f8"    + rs, grp, false, 1, R,  512, 2048, false, true, DType::F8,   DType::BF16});

        // MTP: mtp_fc [R, 2048] x [2048, 2048]^T and 4-stream fc_hidden [R*4, 2048] x [2048, 2048]^T
        specs.push_back({"mtp_fc_bf16"    + rs, grp, false, 1, R,       2048, 2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"mtp_fc_4x_bf16" + rs, grp, false, 1, R * 4ul, 2048, 2048, false, true, DType::BF16, DType::BF16});
    };

    // ---- 1. Decode & Verify (R in {1, 4, 5, 6, 8, 16, 32, 64}) ----
    if (want_decode) {
        for (uint64_t R : {1ull, 4ull, 5ull, 6ull, 8ull, 16ull, 32ull, 64ull}) {
            add_dense_for_R(R, "decode");
            const std::string rs = "_R" + std::to_string(R);
            // LM Head tiles: N_tile=24832 (V/10 = 194*128) & N_tile=62080 (V/4 = 485*128), plus optional full V=248320
            specs.push_back({"lm_head_t24832_bf16" + rs, "decode", false, 1, R, 2048, 24832, false, true, DType::BF16, DType::BF16});
            specs.push_back({"lm_head_t24832_f32"  + rs, "decode", false, 1, R, 2048, 24832, false, true, DType::BF16, DType::F32});
            specs.push_back({"lm_head_t24832_f8"   + rs, "decode", false, 1, R, 2048, 24832, false, true, DType::F8,   DType::BF16});

            specs.push_back({"lm_head_t62080_bf16" + rs, "decode", false, 1, R, 2048, 62080, false, true, DType::BF16, DType::BF16});
            specs.push_back({"lm_head_t62080_f32"  + rs, "decode", false, 1, R, 2048, 62080, false, true, DType::BF16, DType::F32});
            specs.push_back({"lm_head_t62080_f8"   + rs, "decode", false, 1, R, 2048, 62080, false, true, DType::F8,   DType::BF16});

            // Full V=248320 LM head (probe unsliced; skip cleanly if Synapse slices)
            specs.push_back({"lm_head_full_bf16" + rs, "decode", false, 1, R, 2048, 248320, false, true, DType::BF16, DType::BF16, true});
            specs.push_back({"lm_head_full_f8"   + rs, "decode", false, 1, R, 2048, 248320, false, true, DType::F8,   DType::BF16, true});
        }
    }

    // ---- 2. Prefill Dense Projections (T in {128, 256, 512, 1024, 2048}) ----
    if (want_prefill) {
        for (uint64_t T : {128ull, 256ull, 512ull, 1024ull, 2048ull}) {
            add_dense_for_R(T, "prefill");
        }
        for (uint64_t T : {128ull, 256ull}) {
            const std::string rs = "_R" + std::to_string(T);
            specs.push_back({"lm_head_t24832_bf16" + rs, "prefill", false, 1, T, 2048, 24832, false, true, DType::BF16, DType::BF16});
            specs.push_back({"lm_head_t24832_f8"   + rs, "prefill", false, 1, T, 2048, 24832, false, true, DType::F8,   DType::BF16});
            specs.push_back({"lm_head_t62080_bf16" + rs, "prefill", false, 1, T, 2048, 62080, false, true, DType::BF16, DType::BF16});
            specs.push_back({"lm_head_t62080_f8"   + rs, "prefill", false, 1, T, 2048, 62080, false, true, DType::F8,   DType::BF16});
        }
    }

    // ---- 3. MoE Expert MME Shapes (N-contiguous [E, K, N] -> trans_b = false, F8 -> BF16!) ----
    if (want_moe) {
        for (uint64_t M : {1ull, 4ull, 8ull, 16ull, 32ull, 48ull, 64ull, 96ull, 128ull, 192ull, 256ull}) {
            const std::string ms = "_m" + std::to_string(M);
            // w13: A [M, 2048] x B [2048, 1024] (trans_a=false, trans_b=false)
            specs.push_back({"moe_w13_f8" + ms, "moe", false, 1, M, 2048, 1024, false, false, DType::F8, DType::BF16});
            // w2:  A [M, 512]  x B [512, 2048]  (trans_a=false, trans_b=false)
            specs.push_back({"moe_w2_f8"  + ms, "moe", false, 1, M,  512, 2048, false, false, DType::F8, DType::BF16});
        }
        // Optional batched MoE BGEMM (N-contiguous [B, K, N], trans_b = false)
        for (uint64_t B : {8ull, 16ull}) {
            for (uint64_t M : {1ull, 4ull, 8ull, 16ull}) {
                const std::string tag = "_b" + std::to_string(B) + "_m" + std::to_string(M);
                specs.push_back({"moe_w13_bgemm_f8" + tag, "moe", true, B, M, 2048, 1024, false, false, DType::F8, DType::BF16, true});
                specs.push_back({"moe_w2_bgemm_f8"  + tag, "moe", true, B, M,  512, 2048, false, false, DType::F8, DType::BF16, true});
            }
        }
    }

    // ---- 4. GDN Chunk-64 & Chunk-128 WY Batched GEMM Shapes (BF16->BF16 & BF16->F32) ----
    if (want_gdn) {
        // Chunk-64 K@K^T and Q@K^T: BGEMM [B, 64, 128] x [B, 64, 128]^T
        for (uint64_t B : {16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
            const std::string bs = "_b" + std::to_string(B);
            specs.push_back({"gdn_kkt_c64" + bs + "_f32",  "gdn", true, B, 64, 128, 64, false, true, DType::BF16, DType::F32});
            specs.push_back({"gdn_kkt_c64" + bs + "_bf16", "gdn", true, B, 64, 128, 64, false, true, DType::BF16, DType::BF16});
        }
        // Chunk-64 block-inverse merges: [16, 16] x [16, 16] and [32, 32] x [32, 32]
        for (uint64_t B : {16ull, 32ull, 128ull, 512ull}) {
            const std::string bs = "_b" + std::to_string(B);
            specs.push_back({"gdn_merge16_c64" + bs + "_f32",  "gdn", true, B, 16, 16, 16, false, false, DType::BF16, DType::F32});
            specs.push_back({"gdn_merge16_c64" + bs + "_bf16", "gdn", true, B, 16, 16, 16, false, false, DType::BF16, DType::BF16});
            specs.push_back({"gdn_merge32_c64" + bs + "_f32",  "gdn", true, B, 32, 32, 32, false, false, DType::BF16, DType::F32});
            specs.push_back({"gdn_merge32_c64" + bs + "_bf16", "gdn", true, B, 32, 32, 32, false, false, DType::BF16, DType::BF16});
        }
        // Chunk-64 intra-chunk u = A @ v_beta, w = A @ k_beta, and qv = qk @ v_new: [B, 64, 64] x [B, 64, 128]
        for (uint64_t B : {16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
            const std::string bs = "_b" + std::to_string(B);
            specs.push_back({"gdn_av_c64" + bs + "_bf16", "gdn", true, B, 64, 64, 128, false, false, DType::BF16, DType::BF16});
            specs.push_back({"gdn_av_c64" + bs + "_f32",  "gdn", true, B, 64, 64, 128, false, false, DType::BF16, DType::F32});
        }
        // Chunk-64 inter-chunk ws = w @ S, qs = q @ S: [B, 64, 128] x [B, 128, 128] (and transposed-S variant)
        for (uint64_t B : {16ull, 32ull}) {
            const std::string bs = "_b" + std::to_string(B);
            specs.push_back({"gdn_ws_c64" + bs + "_bf16", "gdn", true, B, 64, 128, 128, false, false, DType::BF16, DType::BF16});
            specs.push_back({"gdn_ws_c64" + bs + "_f32",  "gdn", true, B, 64, 128, 128, false, false, DType::BF16, DType::F32});
        }
        specs.push_back({"gdn_ws_tb_c64_b32_bf16", "gdn", true, 32, 64, 128, 128, false, true, DType::BF16, DType::BF16});
        specs.push_back({"gdn_ws_tb_c64_b32_f32",  "gdn", true, 32, 64, 128, 128, false, true, DType::BF16, DType::F32});

        // Chunk-64 inter-chunk state update kv = k^T @ v_new: [32, 128, 64] x [32, 64, 128] (both trans_a=true & pre-transposed)
        specs.push_back({"gdn_kv_ta_c64_b32_bf16", "gdn", true, 32, 128, 64, 128, true,  false, DType::BF16, DType::BF16});
        specs.push_back({"gdn_kv_ta_c64_b32_f32",  "gdn", true, 32, 128, 64, 128, true,  false, DType::BF16, DType::F32});
        specs.push_back({"gdn_kv_nt_c64_b32_bf16", "gdn", true, 32, 128, 64, 128, false, false, DType::BF16, DType::BF16});
        specs.push_back({"gdn_kv_nt_c64_b32_f32",  "gdn", true, 32, 128, 64, 128, false, false, DType::BF16, DType::F32});

        // Chunk-128 WY: [B, 128, 128] x [B, 128, 128]^T, [B, 128, 128] x [B, 128, 128], and trans_a=true kv update
        for (uint64_t B : {16ull, 32ull, 64ull, 128ull, 256ull}) {
            const std::string bs = "_b" + std::to_string(B);
            specs.push_back({"gdn_kkt_c128" + bs + "_bf16", "gdn", true, B, 128, 128, 128, false, true,  DType::BF16, DType::BF16});
            specs.push_back({"gdn_kkt_c128" + bs + "_f32",  "gdn", true, B, 128, 128, 128, false, true,  DType::BF16, DType::F32});
            specs.push_back({"gdn_sq_c128"  + bs + "_bf16", "gdn", true, B, 128, 128, 128, false, false, DType::BF16, DType::BF16});
            specs.push_back({"gdn_sq_c128"  + bs + "_f32",  "gdn", true, B, 128, 128, 128, false, false, DType::BF16, DType::F32});
        }
        specs.push_back({"gdn_kv_ta_c128_b32_bf16", "gdn", true, 32, 128, 128, 128, true, false, DType::BF16, DType::BF16});
        specs.push_back({"gdn_kv_ta_c128_b32_f32",  "gdn", true, 32, 128, 128, 128, true, false, DType::BF16, DType::F32});
    }

    // ---- 5. QSA Attention & Indexer MME Shapes (BF16 -> F32) ----
    if (want_qsa) {
        // Indexer score MME: [R*4, 128] x [W_blk, 128]^T (BF16 -> F32)
        for (uint64_t R : {1ull, 4ull, 5ull, 6ull, 8ull, 16ull, 32ull, 64ull, 128ull, 256ull}) {
            for (uint64_t W : {512ull, 1024ull, 2048ull, 4096ull}) {
                const std::string tag = "_R" + std::to_string(R) + "_W" + std::to_string(W);
                specs.push_back({"qsa_idx_score" + tag, "qsa", false, 1, R * 4ull, 128, W, false, true, DType::BF16, DType::F32});
            }
        }

        // Decode/Verify FlashGQA (16Q/2KV -> 8Q per KV head, D=256): per KV head (B=1) and batched (B=2)
        for (uint64_t R : {1ull, 4ull, 5ull, 6ull, 8ull, 16ull, 32ull, 64ull}) {
            const uint64_t q_rows = R * 8ull;
            for (uint64_t W : {128ull, 256ull, 512ull, 1024ull, 2048ull}) {
                const std::string tag = "_R" + std::to_string(R) + "_W" + std::to_string(W);
                specs.push_back({"qsa_qk_f32"    + tag, "qsa", false, 1, q_rows, 256,   W, false, true,  DType::BF16, DType::F32});
                specs.push_back({"qsa_pv_f32"    + tag, "qsa", false, 1, q_rows,   W, 256, false, false, DType::BF16, DType::F32});
                specs.push_back({"qsa_qk_b2_f32" + tag, "qsa", true,  2, q_rows, 256,   W, false, true,  DType::BF16, DType::F32});
                specs.push_back({"qsa_pv_b2_f32" + tag, "qsa", true,  2, q_rows,   W, 256, false, false, DType::BF16, DType::F32});
            }
            if (R <= 16ull) {
                // W=2176 (17*128 >= QSA_MAX_SEL=2051) for 1-shot sparse verify/decode!
                const std::string tag = "_R" + std::to_string(R) + "_W2176";
                specs.push_back({"qsa_qk_f32"    + tag, "qsa", false, 1, q_rows,  256, 2176, false, true,  DType::BF16, DType::F32});
                specs.push_back({"qsa_pv_f32"    + tag, "qsa", false, 1, q_rows, 2176,  256, false, false, DType::BF16, DType::F32});
                specs.push_back({"qsa_qk_b2_f32" + tag, "qsa", true,  2, q_rows,  256, 2176, false, true,  DType::BF16, DType::F32});
                specs.push_back({"qsa_pv_b2_f32" + tag, "qsa", true,  2, q_rows, 2176,  256, false, false, DType::BF16, DType::F32});
            }
        }

        // Prefill FlashGQA tiles (D=256, BF16->F32): B=1, B=2 (Q in {128,256,512,1024}) and B=16 (Q in {128,256,512})
        for (uint64_t B : {1ull, 2ull}) {
            const bool bg = (B > 1ull);
            for (uint64_t Q : {128ull, 256ull, 512ull, 1024ull}) {
                for (uint64_t K : {256ull, 512ull, 1024ull}) {
                    const std::string tag = "_b" + std::to_string(B) + "_Q" + std::to_string(Q) + "_K" + std::to_string(K);
                    specs.push_back({"qsa_pf_qk" + tag, "qsa", bg, B, Q, 256,   K, false, true,  DType::BF16, DType::F32});
                    specs.push_back({"qsa_pf_pv" + tag, "qsa", bg, B, Q,   K, 256, false, false, DType::BF16, DType::F32});
                }
            }
        }
        for (uint64_t Q : {128ull, 256ull, 512ull}) {
            for (uint64_t K : {256ull, 512ull, 1024ull}) {
                const std::string tag = "_b16_Q" + std::to_string(Q) + "_K" + std::to_string(K);
                specs.push_back({"qsa_pf_qk" + tag, "qsa", true, 16, Q, 256,   K, false, true,  DType::BF16, DType::F32});
                specs.push_back({"qsa_pf_pv" + tag, "qsa", true, 16, Q,   K, 256, false, false, DType::BF16, DType::F32});
            }
        }
    }

    // Sanity check against accidental duplicate names in manifest
    std::unordered_set<std::string> seen;
    for (const auto& s : specs) {
        if (!seen.insert(s.name).second) {
            throw std::runtime_error("duplicate MME shape name in manifest: " + s.name);
        }
    }
    return specs;
}

synTensor make_persistent_tensor(synGraphHandle graph,
                                 std::vector<synSectionHandle>& sections,
                                 std::vector<synFpQuantParam>& fp8_params,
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
    if (dt == DType::F8) {
        fp8_params.push_back(synFpQuantParam{1.0, 7});
        synFpQuantMetadata meta{syn_type_fp8_143, &fp8_params.back(), 1};
        syn_check(synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &meta, sizeof(meta)), "fp8 meta");
    }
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
    const auto& w = tmpl.descs[0].words;
    auto get = [&](uint32_t off) -> uint32_t { return w[(off - 8) / 4]; };
    const uint64_t fcdA = get(0x40), totA = get(0x50);
    const uint64_t fcdB = get(0x98), totB = get(0xA8);
    const uint64_t fcdC = get(0xF0), totC = get(0x100);

    const uint64_t exp_fcdA = s.trans_a ? s.M : s.K;
    const uint64_t exp_totA = s.B * s.M * s.K;
    const uint64_t exp_fcdB = s.trans_b ? s.K : s.N;
    const uint64_t exp_totB = s.B * s.K * s.N;
    const uint64_t exp_fcdC = s.N;
    const uint64_t exp_totC = s.B * s.M * s.N;

    if (fcdA != exp_fcdA || totA != exp_totA || fcdB != exp_fcdB || totB != exp_totB ||
        fcdC != exp_fcdC || totC != exp_totC) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "sliced MME descriptor for %s: A=[%llu,%llu]!=[%llu,%llu] B=[%llu,%llu]!=[%llu,%llu] C=[%llu,%llu]!=[%llu,%llu]",
                      s.name.c_str(),
                      (unsigned long long)fcdA, (unsigned long long)totA,
                      (unsigned long long)exp_fcdA, (unsigned long long)exp_totA,
                      (unsigned long long)fcdB, (unsigned long long)totB,
                      (unsigned long long)exp_fcdB, (unsigned long long)exp_totB,
                      (unsigned long long)fcdC, (unsigned long long)totC,
                      (unsigned long long)exp_fcdC, (unsigned long long)exp_totC);
        reason = buf;
        return false;
    }
    return true;
}

DumpResult dump_one_shape(const ShapeSpec& s, const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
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

    auto compile_and_dump = [&](bool use_eager) -> MmeTemplate {
        clear_dump_files(search_dirs);
        synGraphHandle graph = nullptr;
        synRecipeHandle recipe = nullptr;
        std::vector<synSectionHandle> sections;
        std::vector<synFpQuantParam> fp8_params;
        fp8_params.reserve(4);
        if (use_eager) syn_check(synGraphCreateEager(&graph, synDeviceGaudi2), "synGraphCreateEager");
        else syn_check(synGraphCreate(&graph, synDeviceGaudi2), "synGraphCreate");

        synTensor ta = make_persistent_tensor(graph, sections, fp8_params, "A", a_shape, s.in_dt);
        synTensor tb = make_persistent_tensor(graph, sections, fp8_params, "B", b_shape, s.in_dt);
        synTensor to = make_persistent_tensor(graph, sections, fp8_params, "C", o_shape, s.out_dt);
        synTensor ins[2] = {ta, tb};
        synGEMMParams gp(s.trans_a, s.trans_b);
        const char* guid = s.is_bgemm ? "batch_gemm" : "gemm";
        syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), guid, s.name.c_str(), nullptr, nullptr),
                  ("synNodeCreate " + s.name).c_str());
        syn_check(synGraphCompile(&recipe, graph, s.name.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());
        const size_t n_files = collect_dump_files(search_dirs, shape_dir);
        (void)synRecipeDestroy(recipe);
        (void)synGraphDestroy(graph);
        for (auto sec : sections) (void)synSectionDestroy(sec);
        if (n_files == 0) throw std::runtime_error("no mme dump files emitted for " + s.name);
        return MmeTemplate::load_dir(shape_dir.string());
    };

    bool used_eager = false;
    MmeTemplate tmpl = compile_and_dump(false);
    std::string slice_err;
    if (!check_unsliced_geometry(s, tmpl, slice_err)) {
        used_eager = true;
        tmpl = compile_and_dump(true);
        if (!check_unsliced_geometry(s, tmpl, slice_err)) {
            if (s.optional_unsliced) {
                std::error_code ec;
                fs::remove_all(shape_dir, ec);
                std::printf("[skip ] %-32s (%s->%s) B=%-3llu [%llu,%llu]%s x [%llu,%llu]%s -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                            (unsigned long long)s.B,
                            (unsigned long long)(s.trans_a ? s.K : s.M), (unsigned long long)(s.trans_a ? s.M : s.K),
                            s.trans_a ? "^T" : "  ",
                            (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                            s.trans_b ? "^T" : "  ",
                            slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_qwen4_mme_descs: " + slice_err);
        }
    }

    std::printf("[%s] %-32s (%s->%s) B=%-3llu [%llu,%llu]%s x [%llu,%llu]%s -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(),
                dtype_name(s.in_dt),
                dtype_name(s.out_dt),
                (unsigned long long)s.B,
                (unsigned long long)(s.trans_a ? s.K : s.M), (unsigned long long)(s.trans_a ? s.M : s.K),
                s.trans_a ? "^T" : "  ",
                (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ",
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string out_dir_str = qwen4_direct::fp8_path("direct/mme_descs");
    std::string filter;
    bool list_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if ((a == "--out" || a == "--out-dir") && i + 1 < argc) out_dir_str = argv[++i];
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--list") list_only = true;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [--mode all|decode|prefill|moe|gdn|qsa] [--out DIR] [--filter SUBSTR] [--list]\n",
                        argv[0]);
            return 0;
        }
    }

    auto all_specs = build_manifest(mode);
    std::vector<ShapeSpec> specs;
    for (const auto& s : all_specs) {
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        specs.push_back(s);
    }

    if (list_only) {
        std::printf("Qwen4 MME Manifest (mode=%s, count=%zu):\n", mode.c_str(), specs.size());
        for (const auto& s : specs) {
            std::printf("  %-32s %-7s bg=%d B=%-3llu M=%-4llu K=%-5llu N=%-6llu ta=%d tb=%d %s->%s%s\n",
                        s.name.c_str(), s.group.c_str(), int(s.is_bgemm),
                        (unsigned long long)s.B, (unsigned long long)s.M,
                        (unsigned long long)s.K, (unsigned long long)s.N,
                        int(s.trans_a), int(s.trans_b),
                        dtype_name(s.in_dt), dtype_name(s.out_dt),
                        s.optional_unsliced ? " [opt]" : "");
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

        std::printf("=== Dumping %zu Qwen4-35B-A3B-FP8 MME descriptors (mode=%s, CPU-only) -> %s ===\n",
                    specs.size(), mode.c_str(), out_dir.c_str());
        std::fflush(stdout);

        size_t ok_cnt = 0;
        size_t eager_cnt = 0;
        size_t skip_cnt = 0;
        std::vector<std::pair<ShapeSpec, DumpResult>> results;
        results.reserve(specs.size());

        for (const auto& s : specs) {
            DumpResult r = dump_one_shape(s, out_dir, search_dirs);
            if (r.dumped) {
                ++ok_cnt;
                if (r.used_eager) ++eager_cnt;
            } else {
                ++skip_cnt;
            }
            results.push_back({s, r});
        }

        (void)synDestroy();
        std::error_code ec;
        fs::remove_all(stage_dir, ec);

        // Write manifest.json when not filtered (or write mode-specific manifest)
        if (filter.empty()) {
            const fs::path mf_path = out_dir / "manifest.json";
            std::ofstream mf(mf_path);
            mf << "{\n"
               << "  \"mode\": \"" << mode << "\",\n"
               << "  \"requested\": " << specs.size() << ",\n"
               << "  \"dumped\": " << ok_cnt << ",\n"
               << "  \"eager_fallback\": " << eager_cnt << ",\n"
               << "  \"skipped_optional\": " << skip_cnt << ",\n"
               << "  \"shapes\": {\n";
            bool first = true;
            for (const auto& [s, r] : results) {
                if (!r.dumped) continue;
                if (!first) mf << ",\n";
                first = false;
                mf << "    \"" << s.name << "\": {"
                   << "\"group\": \"" << s.group << "\", "
                   << "\"bgemm\": " << (s.is_bgemm ? "true" : "false") << ", "
                   << "\"B\": " << s.B << ", \"M\": " << s.M << ", \"K\": " << s.K << ", \"N\": " << s.N << ", "
                   << "\"trans_a\": " << (s.trans_a ? "true" : "false") << ", "
                   << "\"trans_b\": " << (s.trans_b ? "true" : "false") << ", "
                   << "\"in\": \"" << dtype_name(s.in_dt) << "\", "
                   << "\"out\": \"" << dtype_name(s.out_dt) << "\", "
                   << "\"descs\": " << r.num_descs << ", "
                   << "\"signals\": " << r.signal_count << ", "
                   << "\"engine_mask\": " << r.engine_mask << ", "
                   << "\"eager\": " << (r.used_eager ? "true" : "false") << "}";
            }
            mf << "\n  }\n}\n";
        }

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("=== DONE: %zu dumped & verified (%zu eager fallback), %zu optional skipped / %zu requested in %.2f s ===\n",
                    ok_cnt, eager_cnt, skip_cnt, specs.size(), sec);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
