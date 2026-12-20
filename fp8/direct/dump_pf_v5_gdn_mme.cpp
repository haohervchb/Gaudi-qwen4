// SPDX-License-Identifier: Apache-2.0
// Prefill-V5 GPU2 GDN + HC MME Hardware Descriptor Dumper (100% CPU-only, zero GPU touched!).
// Outputs isolated descriptors into `<fp8_root>/direct/mme_descs_pf_v5_gdn/`.
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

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
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;

namespace {

struct ShapeSpec {
    std::string name;
    bool is_bgemm = false;
    uint64_t B = 1;
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::F8;
    DType out_dt = DType::BF16;
    bool optional_unsliced = true;
    // Optional strided batch dims (0 => contiguous; >0 => outer rows/row_stride for A / B / C!)
    uint64_t b_batch_rows = 0;  // e.g., 384 for Z[32, 384, 128]
    uint64_t c_batch_rows = 0;  // e.g., 384 for Z[32, 384, 128]
    uint64_t c_row_stride = 0;  // 0 => N; e.g., 128 when writing 64x64 into [B,128,128]!
    uint64_t a_batch_rows = 0;
    uint64_t a_row_stride = 0;
    uint64_t b_row_stride = 0;
    bool use_full_layout = false;  // When true, apply synTensorSetDeviceFullLayout directly (gdnv3 strided descs)
    uint64_t a_bat_elems = 0;
    uint64_t b_bat_elems = 0;
    uint64_t c_bat_elems = 0;
};

struct DumpResult {
    bool dumped = false;
    bool used_eager = false;
    size_t num_descs = 0;
    uint32_t signal_count = 0;
    uint32_t engine_mask = 0;
    std::string skip_reason;
};

std::vector<ShapeSpec> build_manifest() {
    std::vector<ShapeSpec> specs;

    // 1. Chunk-128 WY FP8 BGEMMs (for T_tile=512 [nc=4: b64/b128/b256] & T_tile=1024 [nc=8: b128/b256/b512])
    for (uint64_t B : {32ull, 64ull, 128ull, 256ull}) {
        const std::string bs = "_b" + std::to_string(B);
        // kkt/qk: [B, 128, 128] x [B, 128, 128]^T
        specs.push_back({"gdn_kkt_c128" + bs + "_f8_bf16", true, B, 128, 128, 128, false, true,  DType::F8,   DType::BF16, true});
        specs.push_back({"gdn_kkt_c128" + bs + "_f8_f32",  true, B, 128, 128, 128, false, true,  DType::F8,   DType::F32,  true});
        // Fused [k_c; q_c] @ k_c^T: [B, 256, 128] x [B, 128, 128]^T (M=256!)
        specs.push_back({"gdn_kq_c128"  + bs + "_bf16",    true, B, 256, 128, 128, false, true,  DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_kq_c128"  + bs + "_f32",     true, B, 256, 128, 128, false, true,  DType::BF16, DType::F32,  true});
        specs.push_back({"gdn_kq_c128"  + bs + "_f8_bf16", true, B, 256, 128, 128, false, true,  DType::F8,   DType::BF16, true});
        specs.push_back({"gdn_kq_c128"  + bs + "_f8_f32",  true, B, 256, 128, 128, false, true,  DType::F8,   DType::F32,  true});
        // sq: [B, 128, 128] x [B, 128, 128]
        specs.push_back({"gdn_sq_c128"  + bs + "_f8_bf16", true, B, 128, 128, 128, false, false, DType::F8,   DType::BF16, true});
        // Fused inv_A @ [v_beta, k_beta_g]: [B, 128, 128] x [B, 128, 256] (N=256!)
        specs.push_back({"gdn_uw_c128"  + bs + "_bf16",    true, B, 128, 128, 256, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_uw_c128"  + bs + "_f8_bf16", true, B, 128, 128, 256, false, false, DType::F8,   DType::BF16, true});
    }

    // 2. 32x32 & 64x64 Schur-complement block-merge BGEMMs (replacing 128x128 T_128/inv_A128 with 8x smaller 64x64!)
    for (uint64_t B : {128ull, 256ull, 512ull}) {
        const std::string bs = "_b" + std::to_string(B);
        specs.push_back({"gdn_merge32" + bs + "_bf16",    true, B, 32, 32, 32, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_merge32" + bs + "_f8_bf16", true, B, 32, 32, 32, false, false, DType::F8,   DType::BF16, true});
        specs.push_back({"gdn_merge64" + bs + "_bf16",    true, B, 64, 64, 64, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_merge64" + bs + "_f8_bf16", true, B, 64, 64, 64, false, false, DType::F8,   DType::BF16, true});
    }

    // 3. Inter-chunk S-update BGEMMs (b32): fused [w; q] @ S (M=256), FP8 kv (trans_a & non-trans), FP8 ws/qs/qv
    specs.push_back({"gdn_wq_s_c128_b32_bf16",    true, 32, 256, 128, 128, false, false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_wq_s_c128_b32_f8_bf16", true, 32, 256, 128, 128, false, false, DType::F8,   DType::BF16, true});
    specs.push_back({"gdn_kv_ta_c128_b32_f8_bf16",true, 32, 128, 128, 128, true,  false, DType::F8,   DType::BF16, true});
    specs.push_back({"gdn_kv_nt_c128_b32_f8_bf16",true, 32, 128, 128, 128, false, false, DType::F8,   DType::BF16, true});
    // Also b32 S-update with trans_b=true (in case S^T is faster on MME)
    specs.push_back({"gdn_sq_tb_c128_b32_f8_bf16",true, 32, 128, 128, 128, false, true,  DType::F8,   DType::BF16, true});

    // 4. Chunk-256 WY BGEMMs (ONLY 16 sequential S-steps per 4K instead of 32!)
    for (uint64_t B : {32ull, 64ull, 128ull}) {
        const std::string bs = "_b" + std::to_string(B);
        specs.push_back({"gdn_kkt_c256" + bs + "_bf16",    true, B, 256, 128, 256, false, true,  DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_kkt_c256" + bs + "_f8_bf16", true, B, 256, 128, 256, false, true,  DType::F8,   DType::BF16, true});
        specs.push_back({"gdn_av_c256"  + bs + "_bf16",    true, B, 256, 256, 128, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_av_c256"  + bs + "_f8_bf16", true, B, 256, 256, 128, false, false, DType::F8,   DType::BF16, true});
        specs.push_back({"gdn_uw_c256"  + bs + "_f8_bf16", true, B, 256, 256, 256, false, false, DType::F8,   DType::BF16, true});
    }
    specs.push_back({"gdn_ws_c256_b32_bf16",     true, 32, 256, 128, 128, false, false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_ws_c256_b32_f8_bf16",  true, 32, 256, 128, 128, false, false, DType::F8,   DType::BF16, true});
    specs.push_back({"gdn_wq_s_c256_b32_bf16",   true, 32, 512, 128, 128, false, false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_wq_s_c256_b32_f8_bf16",true, 32, 512, 128, 128, false, false, DType::F8,   DType::BF16, true});
    specs.push_back({"gdn_kv_ta_c256_b32_bf16",  true, 32, 128, 256, 128, true,  false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_kv_ta_c256_b32_f8_bf16",true,32, 128, 256, 128, true,  false, DType::F8,   DType::BF16, true});

    // 5. Dense projections for R=4096 & HC injection MME offload ([R, 8192] x [4, 8192]^T -> [R, 4] F32/BF16!)
    specs.push_back({"gdn_qkvz_f8_R4096",   false, 1, 4096, 2048, 12288, false, true, DType::F8,   DType::BF16, true});
    specs.push_back({"gdn_ab_bf16_R4096",   false, 1, 4096, 2048,    64, false, true, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_out_bf16_R4096",  false, 1, 4096, 4096,  2048, false, true, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_out_f8_R4096",    false, 1, 4096, 4096,  2048, false, true, DType::F8,   DType::BF16, true});
    specs.push_back({"hc_up_f8_R4096",      false, 1, 4096,  256,  8192, false, true, DType::F8,   DType::BF16, true});
    for (uint64_t R : {512ull, 1024ull, 2048ull, 4096ull}) {
        const std::string rs = "_R" + std::to_string(R);
        specs.push_back({"hc_inj_bf16_f32"  + rs, false, 1, R, 8192, 4, false, true, DType::BF16, DType::F32,  true});
        specs.push_back({"hc_inj_bf16_bf16" + rs, false, 1, R, 8192, 4, false, true, DType::BF16, DType::BF16, true});
    }
    // 6. 64x64 Schur half-solve & Augmented-State Zero-TPC-In-Loop S-recurrence BGEMMs
    for (uint64_t B : {128ull, 256ull}) {
        const std::string bs = "_b" + std::to_string(B);
        specs.push_back({"gdn_m64_128" + bs + "_bf16", true, B, 64, 64, 128, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_m64_256" + bs + "_bf16", true, B, 64, 64, 256, false, false, DType::BF16, DType::BF16, true});
        // MN_all = k_tail^T @ [-w, u]: [B, 128, 128]^T x [B, 128, 256] -> [B, 128, 256]
        specs.push_back({"gdn_k_uw_c128" + bs + "_bf16",    true, B, 128, 128, 256, true,  false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_k_uw_c128" + bs + "_f8_bf16", true, B, 128, 128, 256, true,  false, DType::F8,   DType::BF16, true});
        // O_all = Q_aug @ X_all: [B, 128, 256] x [B, 256, 128] -> [B, 128, 128]
        specs.push_back({"gdn_qx_c128" + bs + "_bf16",      true, B, 128, 256, 128, false, false, DType::BF16, DType::BF16, true});
        specs.push_back({"gdn_qx_c128" + bs + "_f8_bf16",   true, B, 128, 256, 128, false, false, DType::F8,   DType::BF16, true});
    }
    specs.push_back({"gdn_qx_c128_b32_bf16", true, 32, 128, 256, 128, false, false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_tx_c128_b32_bf16", true, 32, 256, 256, 128, false, false, DType::BF16, DType::BF16, true});
    specs.push_back({"gdn_tx_c128_b32_f8_bf16", true, 32, 256, 256, 128, false, false, DType::F8, DType::BF16, true});

    // 7. Zero-TPC Strided MME S-Loop BGEMMs over Z[32, 384, 128] = [u'(0..127); S(128..255); I(256..383)]!
    //   gdn_z_u: [-w|u] [32,128,256] x Z[128..383] [32,256,128](stride 384) -> Z[0..127]   [32,128,128](stride 384)
    //   gdn_z_s: [kt;dI]^T [32,256,128]^T x Z[0..255] [32,256,128](stride 384) -> Z_nxt[128..255] [32,128,128](stride 384)
    //   gdn_z_o: [qk|qd] [32,128,256] x Z[0..255] [32,256,128](stride 384) -> O [32,128,128](contiguous)
    specs.push_back({"gdn_z_u_b32_bf16",    true, 32, 128, 256, 128, false, false, DType::BF16, DType::BF16, true, 384, 384});
    specs.push_back({"gdn_z_s_b32_bf16",    true, 32, 128, 256, 128, true,  false, DType::BF16, DType::BF16, true, 384, 384});
    specs.push_back({"gdn_z_o_b32_bf16",    true, 32, 128, 256, 128, false, false, DType::BF16, DType::BF16, true, 384,   0});
    for (uint64_t B : {16ull, 8ull}) {
        const std::string bs = "_b" + std::to_string(B);
        specs.push_back({"gdn_z_u" + bs + "_bf16", true, B, 128, 256, 128, false, false, DType::BF16, DType::BF16, true, 384, 384});
        specs.push_back({"gdn_z_s" + bs + "_bf16", true, B, 128, 256, 128, true,  false, DType::BF16, DType::BF16, true, 384, 384});
        specs.push_back({"gdn_z_o" + bs + "_bf16", true, B, 128, 256, 128, false, false, DType::BF16, DType::BF16, true, 384,   0});
    }
    specs.push_back({"gdn_z_u_b32_f8_bf16", true, 32, 128, 256, 128, false, false, DType::F8,   DType::BF16, true, 384, 384});
    specs.push_back({"gdn_z_s_b32_f8_bf16", true, 32, 128, 256, 128, true,  false, DType::F8,   DType::BF16, true, 384, 384});
    specs.push_back({"gdn_z_o_b32_f8_bf16", true, 32, 128, 256, 128, false, false, DType::F8,   DType::BF16, true, 384,   0});
    // 8. 64x64 Strided Schur Insert directly into inv_A128[B, 128, 128] (rows 64..127, cols 0..63)!
    specs.push_back({"gdn_b64_into_128_b128_bf16", true, 128, 64, 64, 64, false, false, DType::BF16, DType::BF16, true, 0, 128, 128});
    specs.push_back({"gdn_b64_into_128_b256_bf16", true, 256, 64, 64, 64, false, false, DType::BF16, DType::BF16, true, 0, 128, 128});

    // 9. Zero-p128 L_PAIR[B, 64, 128] In-Place 32->64->128 Schur & Split-UW Strided MMEs (T_tile=512 [B=128] & T_tile=1024 [B=256])!
    for (uint64_t B : {128ull, 256ull}) {
        const std::string bs = "_b" + std::to_string(B);
        // m32_a: A_bot32[B,32,32] x L_PAIR[B,64,128](view 32x32) -> T32[B,32,32]
        specs.push_back({"gdn_lp_m32a" + bs + "_bf16", true, B, 32, 32, 32, false, false, DType::BF16, DType::BF16, true, 64, 0, 0, 0, 0, 128});
        // m32_b: L_PAIR[B,64,128](view 32x32) x T32[B,32,32] -> L_PAIR[B,64,128](insert 32x32)
        specs.push_back({"gdn_lp_m32b" + bs + "_bf16", true, B, 32, 32, 32, false, false, DType::BF16, DType::BF16, true, 0, 64, 128, 64, 128, 0});
        // t64: A10_64[B,64,64] x L_PAIR[:,0..63](view 64x64) -> T64[B,64,64]
        specs.push_back({"gdn_lp_t64"  + bs + "_bf16", true, B, 64, 64, 64, false, false, DType::BF16, DType::BF16, true, 64, 0, 0, 0, 0, 128});
        // b64: L_PAIR[:,64..127](view 64x64) x T64[B,64,64] -> L_PAIR[:,0..63](insert 64x64)
        specs.push_back({"gdn_lp_b64"  + bs + "_bf16", true, B, 64, 64, 64, false, false, DType::BF16, DType::BF16, true, 0, 64, 128, 64, 128, 0});
        // uw_top: L_PAIR[:,0..63](view 64x64) x vk_cat[0..63](view 64x256 in 128x256) -> uw_all[0..63](insert 64x256 in 128x256)
        specs.push_back({"gdn_lp_uwt"  + bs + "_bf16", true, B, 64, 64, 256, false, false, DType::BF16, DType::BF16, true, 128, 128, 256, 64, 128, 256});
        // uw_bot: L_PAIR[B,64,128](contig) x vk_cat[B,128,256](contig) -> uw_all[64..127](insert 64x256 in 128x256)
        specs.push_back({"gdn_lp_uwb"  + bs + "_bf16", true, B, 64, 128, 256, false, false, DType::BF16, DType::BF16, true, 0, 128, 256, 0, 0, 0});
    }

    // 10. Prefill-V11 GDN C=256 100%-SRAM Zero-Copy In-Place Strided Doubling + Fused LUW BGEMMs!
    auto add_v11 = [&](const char* nm, uint64_t B, uint64_t M, uint64_t K, uint64_t N,
                       bool ta, bool tb, DType out_dt,
                       uint64_t ars = 0, uint64_t abs = 0,
                       uint64_t brs = 0, uint64_t bbs = 0,
                       uint64_t crs = 0, uint64_t cbs = 0) {
        ShapeSpec s{};
        s.name = nm; s.is_bgemm = true; s.B = B; s.M = M; s.K = K; s.N = N;
        s.trans_a = ta; s.trans_b = tb; s.in_dt = DType::BF16; s.out_dt = out_dt;
        s.optional_unsliced = false;
        s.a_row_stride = ars; s.a_bat_elems = abs;
        s.b_row_stride = brs; s.b_bat_elems = bbs;
        s.c_row_stride = crs; s.c_bat_elems = cbs;
        s.use_full_layout = (ars || abs || brs || bbs || crs || cbs);
        specs.push_back(s);
    };
    add_v11("gdnv3_c256_kkt_bf16_bf16_B32",               32, 256, 128, 256, false, true,  DType::BF16);
    add_v11("gdnv3_c256_dbl32_bf16_bf16_B256",           256,  32,  32,  32, false, false, DType::BF16);
    add_v11("gdnv3_c256_dbl32_out64_bf16_bf16_B256",     256,  32,  32,  32, false, false, DType::BF16,   0,     0,   0,     0,  64,  4096);
    add_v11("gdnv3_c256_dbl64_bstr2_bf16_bf16_B128",     128,  64,  64,  64, false, false, DType::BF16,   0,     0,  64,  8192,   0,     0);
    add_v11("gdnv3_c256_dbl64_astr2_out128_bf16_bf16_B128", 128, 64, 64, 64, false, false, DType::BF16,  64,  8192,   0,     0, 128, 16384);
    add_v11("gdnv3_c256_dbl128_bstr2_bf16_bf16_B64",      64, 128, 128, 128, false, false, DType::BF16,   0,     0, 128, 32768,   0,     0);
    add_v11("gdnv3_c256_dbl128_astr2_out256_bf16_bf16_B64", 64, 128, 128, 128, false, false, DType::BF16, 128, 32768,  0,     0, 256, 65536);
    add_v11("gdnv3_c256_luw_bf16_bf16_B32",               32, 256, 256, 256, false, false, DType::BF16);
    add_v11("gdnv3_c256_ws_bf16_bf16_B32",                32, 256, 128, 128, false, false, DType::BF16);
    add_v11("gdnv3_c256_ws_strided256_bf16_bf16_B32",     32, 256, 128, 128, false, false, DType::BF16, 256,     0,   0,     0,   0,     0);
    add_v11("gdnv3_c256_kvn_bf16_f32_B32",                32, 128, 256, 128, true,  false, DType::F32);
    add_v11("gdnv3_c256_qkv_bf16_bf16_B32",               32, 256, 256, 128, false, false, DType::BF16);

    std::unordered_set<std::string> seen;
    for (const auto& s : specs) {
        if (!seen.insert(s.name).second) throw std::runtime_error("duplicate MME shape name: " + s.name);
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
            if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) fs::remove(e.path());
        }
    }
}

size_t collect_dump_files(const std::vector<fs::path>& search_dirs, const fs::path& dst_dir) {
    const std::regex txt_re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    fs::create_directories(dst_dir);
    for (const auto& e : fs::directory_iterator(dst_dir)) {
        if (e.is_regular_file() && std::regex_search(e.path().filename().string(), txt_re)) fs::remove(e.path());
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
    if (tmpl.descs.empty()) { reason = "empty descriptor list"; return false; }
    if (s.a_batch_rows > 0 || s.b_batch_rows > 0 || s.c_batch_rows > 0 || s.use_full_layout) return true;  // strided descriptors validated separately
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
                      "sliced: A=[%llu,%llu]!=[%llu,%llu] B=[%llu,%llu]!=[%llu,%llu] C=[%llu,%llu]!=[%llu,%llu]",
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

        synTensor ta = nullptr;
        synTensor tb = nullptr;
        synTensor to = nullptr;
        auto make_internal_tensor = [&](const std::string& name, const std::vector<uint64_t>& shape, DType dt) {
            synTensor t = nullptr;
            syn_check(synTensorHandleCreate(&t, graph, DATA_TENSOR, name.c_str()), ("create " + name).c_str());
            synTensorGeometry geo{};
            geo.dims = static_cast<uint32_t>(shape.size());
            for (size_t d = 0; d < shape.size(); ++d) geo.sizes[d] = shape[shape.size() - 1 - d];
            syn_check(synTensorSetGeometry(t, &geo, synGeometrySizes), ("geo " + name).c_str());
            syn_check(synTensorSetDeviceDataType(t, sdk_type(dt)), ("dt " + name).c_str());
            if (dt == DType::F8) {
                fp8_params.push_back(synFpQuantParam{1.0, 7});
                synFpQuantMetadata meta{syn_type_fp8_143, &fp8_params.back(), 1};
                syn_check(synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &meta, sizeof(meta)), "fp8 meta");
            }
            return t;
        };
        if (s.use_full_layout) {
            auto set_strided = [](synTensor t, DType dt, uint64_t B, uint64_t R, uint64_t C, uint64_t rs, uint64_t bs) {
                if (!rs && !bs) return;
                synTensorDeviceFullLayout lay{};
                lay.deviceDataType = sdk_type(dt);
                const uint32_t eb = (dt == DType::BF16) ? 2u : (dt == DType::F32 ? 4u : 1u);
                const uint64_t r_st = rs ? rs : C;
                const uint64_t b_st = bs ? bs : (R * r_st);
                lay.strides[0] = eb;
                lay.strides[1] = r_st * eb;
                lay.strides[2] = b_st * eb;
                lay.strides[3] = B * lay.strides[2];
                lay.strides[4] = lay.strides[3];
                syn_check(synTensorSetDeviceFullLayout(t, &lay), "synTensorSetDeviceFullLayout");
            };
            ta = make_persistent_tensor(graph, sections, fp8_params, "A", a_shape, s.in_dt);
            set_strided(ta, s.in_dt, s.B, s.trans_a ? s.K : s.M, s.trans_a ? s.M : s.K, s.a_row_stride, s.a_bat_elems);
            tb = make_persistent_tensor(graph, sections, fp8_params, "B", b_shape, s.in_dt);
            set_strided(tb, s.in_dt, s.B, s.trans_b ? s.N : s.K, s.trans_b ? s.K : s.N, s.b_row_stride, s.b_bat_elems);
            to = make_persistent_tensor(graph, sections, fp8_params, "C", o_shape, s.out_dt);
            set_strided(to, s.out_dt, s.B, s.M, s.N, s.c_row_stride, s.c_bat_elems);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.trans_a, s.trans_b);
            syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), "batch_gemm", s.name.c_str(), nullptr, nullptr),
                      ("bgemm " + s.name).c_str());
        } else {
        if (s.a_batch_rows > 0) {
            const uint64_t ars = s.a_row_stride ? s.a_row_stride : (s.trans_a ? s.M : s.K);
            synTensor ta_full = make_persistent_tensor(graph, sections, fp8_params, "A_full", {s.B, s.a_batch_rows, ars}, s.in_dt);
            ta = make_internal_tensor("A_view", a_shape, s.in_dt);
            synStridedOpParams sp{};
            sp.baseOffset = 0;
            sp.strides[0] = 1;
            sp.strides[1] = ars;
            sp.strides[2] = s.a_batch_rows * ars;
            syn_check(synNodeCreate(graph, &ta_full, &ta, 1, 1, &sp, sizeof(sp), "strided_view", (s.name + "_svA").c_str(), nullptr, nullptr), "svA");
        } else {
            ta = make_persistent_tensor(graph, sections, fp8_params, "A", a_shape, s.in_dt);
        }
        if (s.b_batch_rows > 0) {
            const uint64_t brs = s.b_row_stride ? s.b_row_stride : (s.trans_b ? s.K : s.N);
            synTensor tb_full = make_persistent_tensor(graph, sections, fp8_params, "B_full", {s.B, s.b_batch_rows, brs}, s.in_dt);
            tb = make_internal_tensor("B_view", b_shape, s.in_dt);
            synStridedOpParams sp{};
            sp.baseOffset = 0;
            sp.strides[0] = 1;
            sp.strides[1] = brs;
            sp.strides[2] = s.b_batch_rows * brs;
            syn_check(synNodeCreate(graph, &tb_full, &tb, 1, 1, &sp, sizeof(sp), "strided_view", (s.name + "_svB").c_str(), nullptr, nullptr), "svB");
        } else {
            tb = make_persistent_tensor(graph, sections, fp8_params, "B", b_shape, s.in_dt);
        }
        if (s.c_batch_rows > 0) {
            const uint64_t crs = s.c_row_stride ? s.c_row_stride : s.N;
            // Persistent original C_in + C_out: [B, c_batch_rows, crs], strided_insert(C_in, C_gemm) -> C_out
            synTensor tc_in  = make_persistent_tensor(graph, sections, fp8_params, "C_in",  {s.B, s.c_batch_rows, crs}, s.out_dt);
            synTensor tc_out = make_persistent_tensor(graph, sections, fp8_params, "C_out", {s.B, s.c_batch_rows, crs}, s.out_dt);
            to = make_internal_tensor("C_gemm", o_shape, s.out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.trans_a, s.trans_b);
            syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), "batch_gemm", s.name.c_str(), nullptr, nullptr), ("bgemm " + s.name).c_str());
            synStridedOpParams sp{};
            sp.baseOffset = 0;
            sp.strides[0] = 1;
            sp.strides[1] = crs;
            sp.strides[2] = s.c_batch_rows * crs;
            synTensor si_ins[2] = {tc_in, to};
            syn_check(synNodeCreate(graph, si_ins, &tc_out, 2, 1, &sp, sizeof(sp), "strided_insert", (s.name + "_siC").c_str(), nullptr, nullptr), "siC");
        } else {
            to = make_persistent_tensor(graph, sections, fp8_params, "C", o_shape, s.out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.trans_a, s.trans_b);
            const char* guid = s.is_bgemm ? "batch_gemm" : "gemm";
            syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), guid, s.name.c_str(), nullptr, nullptr),
                      ("synNodeCreate " + s.name).c_str());
        }
        }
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
                std::printf("[skip ] %-32s (%s->%s) -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt), slice_err.c_str());
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_pf_v5_gdn_mme: " + slice_err);
        }
    }

    std::printf("[%s] %-32s (%s->%s) B=%-3llu [%llu,%llu]x[%llu,%llu]%s -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ", s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.B, (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ", tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = fs::absolute(qwen4_direct::fp8_path("direct/mme_descs_pf_v5_gdn"));
    const fs::path stage_dir = out_dir / "_mme_dump_stage";
    fs::create_directories(stage_dir / "mme_debug");

    auto apply_dump_env = [&]() {
        setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
        setenv("PRINT_MME_DESCRIPTORS", "1", 1);
        setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
        setenv("LOG_LEVEL_MME_STACK", "0", 1);
        setenv("HABANA_LOGS", stage_dir.c_str(), 1);
        setenv("HABANA_VISIBLE_MODULES", "", 1);
        setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
        setenv("ENABLE_PIPELINE_MANAGEMENT", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
        setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
        if (!std::getenv("GC_KERNEL_PATH") && fs::is_regular_file("/usr/lib/habanalabs/libtpc_kernels.so")) {
            setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
        }
    };
    if (std::getenv("_QWEN4_PFV5_GDN_MME_DUMP_REEXEC") == nullptr) {
        apply_dump_env();
        setenv("_QWEN4_PFV5_GDN_MME_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    } else {
        apply_dump_env();
    }

    const auto specs = build_manifest();
    const std::vector<fs::path> search_dirs = {stage_dir / "mme_debug", stage_dir, fs::current_path() / "mme_debug"};

    const auto t0 = std::chrono::steady_clock::now();
    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    bool only_strided = false, only_missing = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only-strided") only_strided = true;
        if (std::string(argv[i]) == "--only-missing") only_missing = true;
    }
    size_t dumped = 0, skipped = 0;
    for (const auto& s : specs) {
        if (only_strided && s.a_batch_rows == 0 && s.b_batch_rows == 0 && s.c_batch_rows == 0) continue;
        if (only_missing && fs::is_directory(out_dir / s.name)) continue;
        const auto res = dump_one_shape(s, out_dir, search_dirs);
        if (res.dumped) ++dumped;
        else ++skipped;
    }

    (void)synDestroy();
    std::error_code ec;
    fs::remove_all(stage_dir, ec);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nDONE: dumped=%zu skipped=%zu total=%zu in %.2fs -> %s\n",
                dumped, skipped, specs.size(), sec, out_dir.c_str());
    return 0;
}
