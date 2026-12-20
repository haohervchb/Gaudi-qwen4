// SPDX-License-Identifier: Apache-2.0
// Prefill-V5 500K Zero-Decay QSA & FP8 Streaming Indexer MME Hardware Descriptor Dumper (100% CPU-only!).
//
// Dumps unsliced Gaudi2 MME descriptor templates into:
//   <fp8_root>/direct/mme_descs_pf_v5_qsa/<shape_name>/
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
#include <sstream>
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
    bool fuse_relu = false;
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

    // 1. 500K FP8 Streaming Indexer shapes: Q [R*4, 128] F8 x K^T [128, W] F8 -> BF16 [R*4, W]
    auto add_idx = [&](uint64_t R, uint64_t W) {
        const std::string nm = "idx_score_f8_R" + std::to_string(R) + "_W" + std::to_string(W);
        specs.push_back({nm, false, 1ull, R * 4ull, 128ull, W, false, true, DType::F8, DType::BF16, true});
    };
    add_idx(256,  1024);
    add_idx(256,  2048);
    add_idx(256,  4096);
    add_idx(256,  8192);
    add_idx(256,  16384);
    add_idx(512,  1024);
    add_idx(512,  2048);
    add_idx(512,  4096);
    add_idx(512,  8192);
    add_idx(512,  16384);
    add_idx(1024, 1024);
    add_idx(1024, 2048);
    add_idx(1024, 4096);
    add_idx(2048, 1024);

    // 1B. 2x-Faster FP8->FP8 Indexer shapes: Q [R*4, 128] F8 x K^T [128, W] F8 -> F8 [R*4, W] (HALVES SRAM write BW!)
    auto add_idx_f8out = [&](uint64_t R, uint64_t W) {
        const std::string nm = "idx_score_f8_outf8_R" + std::to_string(R) + "_W" + std::to_string(W);
        specs.push_back({nm, false, 1ull, R * 4ull, 128ull, W, false, true, DType::F8, DType::F8, true});
    };
    add_idx_f8out(256,  4096);
    add_idx_f8out(256,  8192);
    add_idx_f8out(256,  16384);
    add_idx_f8out(512,  4096);
    add_idx_f8out(512,  8192);
    add_idx_f8out(512,  16384);
    add_idx_f8out(1024, 4096);
    add_idx_f8out(1024, 8192);
    add_idx_f8out(2048, 1024);
    add_idx_f8out(2048, 4096);
    // 1C. Coarse-to-Fine Super-Block Indexer (K=256 interval [q+,q-] x [k_hi,k_lo], W=16384/8192!)
    specs.push_back({"idx_coarse_k256_f8_R512_W8192",  false, 1ull, 2048ull, 256ull, 8192ull,  false, true, DType::F8, DType::BF16, true});
    specs.push_back({"idx_coarse_k256_f8_R512_W16384", false, 1ull, 2048ull, 256ull, 16384ull, false, true, DType::F8, DType::BF16, true});
    specs.push_back({"idx_coarse_k256_outf8_R256_W16384", false, 1ull, 1024ull, 256ull, 16384ull, false, true, DType::F8, DType::F8, true});
    specs.push_back({"idx_coarse_k256_outf8_R512_W8192",  false, 1ull, 2048ull, 256ull, 8192ull,  false, true, DType::F8, DType::F8, true});
    specs.push_back({"idx_coarse_k256_outf8_R512_W16384", false, 1ull, 2048ull, 256ull, 16384ull, false, true, DType::F8, DType::F8, true});
    specs.push_back({"idx_coarse_k256_outf8_R1024_W16384",false, 1ull, 4096ull, 256ull, 16384ull, false, true, DType::F8, DType::F8, true});
    // 1D. Per-Query Batched Fine-Stage Indexer BGEMMs: [B, 4, 128] x [B, N, 128]^T -> [B, 4, N] F8
    for (uint64_t B : {16ull, 32ull, 64ull}) {
        for (uint64_t N : {2048ull, 4096ull}) {
            specs.push_back({"idx_fine_f8_outf8_b" + std::to_string(B) + "_N" + std::to_string(N),
                             true, B, 4ull, 128ull, N, false, true, DType::F8, DType::F8, true});
        }
    }

    // 2. Pure-FP8 QSA Sparse BGEMMs across G in {1, 2, 4, 8, 16, 32} (M = 8*G in {8, 16, 32, 64, 128, 256})
    //    QK: [B, M, 256] F8 x [B, K, 256]^T F8 -> [B, M, K] BF16
    //    PV: [B, M, K]   F8 x [B, K, 256]   F8 -> [B, M, 256] F32
    auto add_ug_pair = [&](uint64_t B, uint64_t M, uint64_t K) {
        const bool bg = (B > 1ull);
        const std::string tag = "_b" + std::to_string(B) + "_M" + std::to_string(M) + "_K" + std::to_string(K);
        specs.push_back({"qsa_ug_qk_f8" + tag, bg, B, M, 256ull, K, false, true,  DType::F8, DType::BF16, true});
        specs.push_back({"qsa_ug_pv_f8" + tag, bg, B, M, K, 256ull, false, false, DType::F8, DType::F32,  true});
    };

    // G=1 (M=8): Exact O(1) per-token direct gather-in (B_tok = 4, 8, 9, 10, 11, 16!)
    add_ug_pair(8,  8, 2048);
    add_ug_pair(16, 8, 2048);
    add_ug_pair(18, 8, 2048);
    add_ug_pair(20, 8, 2048);
    add_ug_pair(22, 8, 2048);
    add_ug_pair(16, 8, 2176);
    add_ug_pair(32, 8, 1024);
    add_ug_pair(32, 8, 2048);

    // G=2 (M=16)
    add_ug_pair(16, 16, 2048);
    add_ug_pair(32, 16, 1024);
    add_ug_pair(32, 16, 2048);

    // G=4 (M=32)
    add_ug_pair(8,  32, 2048);
    add_ug_pair(16, 32, 1024);
    add_ug_pair(16, 32, 2048);
    add_ug_pair(32, 32, 1024);

    // G=8 (M=64)
    add_ug_pair(4,  64, 2048);
    add_ug_pair(4,  64, 4096);
    add_ug_pair(8,  64, 1024);
    add_ug_pair(8,  64, 2048);
    add_ug_pair(8,  64, 4096);
    add_ug_pair(16, 64, 1024);
    add_ug_pair(16, 64, 2048);
    add_ug_pair(32, 64, 1024);

    // G=16 (M=128)
    add_ug_pair(4,  128, 2048);
    add_ug_pair(4,  128, 4096);
    add_ug_pair(8,  128, 1024);
    add_ug_pair(8,  128, 2048);
    add_ug_pair(16, 128, 1024);

    // G=32 (M=256)
    add_ug_pair(4,  256, 2048);
    add_ug_pair(4,  256, 4096);

    // 3. QSA-V9 Q2 (`G=32/64/128`, `M_sel in {768, 1024}`, BF16-PV & FP8-PV) + Q3 Rolling-SRAM Fine/ReLU Indexer MMEs
    auto add_ug_v9 = [&](uint64_t B, uint64_t M, uint64_t K) {
        const bool bg = (B > 1ull);
        const std::string tag = "_b" + std::to_string(B) + "_M" + std::to_string(M) + "_K" + std::to_string(K);
        specs.push_back({"qsa_ug_qk_f8"   + tag, bg, B, M, 256ull, K, false, true,  DType::F8,   DType::BF16, true});
        specs.push_back({"qsa_ug_pv_f8"   + tag, bg, B, M, K, 256ull, false, false, DType::F8,   DType::F32,  true});
        specs.push_back({"qsa_ug_pv_bf16" + tag, bg, B, M, K, 256ull, false, false, DType::BF16, DType::F32,  true});
    };
    add_ug_v9(4,  256, 3072);
    add_ug_v9(4,  256, 3328);
    add_ug_v9(2,  512, 2048);
    add_ug_v9(2,  512, 2560);
    add_ug_v9(2,  512, 3072);
    add_ug_v9(2,  512, 3328);
    add_ug_v9(2,  512, 4096);
    add_ug_v9(1, 1024, 2048);
    add_ug_v9(1, 1024, 2560);
    add_ug_v9(1, 1024, 3072);
    add_ug_v9(1, 1024, 3328);
    add_ug_v9(1, 1024, 4096);

    // 3B. QSA-V9 Q3 Stage-2A Fine Indexer BGEMMs: [B_f, G*4, 128] F8 x [B_f, M_sel, 128]^T F8 -> [B_f, G*4, M_sel] F8
    auto add_v9_fine = [&](uint64_t B, uint64_t M, uint64_t N) {
        const bool bg = (B > 1ull);
        const std::string nm = "idx_v9_fine_f8_b" + std::to_string(B) + "_M" + std::to_string(M) + "_N" + std::to_string(N);
        specs.push_back({nm, bg, B, M, 128ull, N, false, true, DType::F8, DType::F8, true});
    };
    for (uint64_t N : {768ull, 1024ull}) {
        for (uint64_t B : {1ull, 2ull, 4ull, 8ull, 16ull}) add_v9_fine(B, 256ull, N);  // G=64
        for (uint64_t B : {1ull, 2ull, 4ull, 8ull})        add_v9_fine(B, 512ull, N);  // G=128
        for (uint64_t B : {1ull, 2ull, 4ull, 8ull, 16ull}) add_v9_fine(B, 128ull, N);  // G=32
    }

    // 4. QSA-V10 Hardware MME-ReLU (`reluEn=1`) Stage-1A & Stage-2A Indexer Descriptors (NON-DESTRUCTIVE!)
    auto add_idx_relu = [&](uint64_t R, uint64_t W) {
        const std::string nm = "idx_score_f8_relu_R" + std::to_string(R) + "_W" + std::to_string(W);
        specs.push_back({nm, false, 1ull, R * 4ull, 128ull, W, false, true, DType::F8, DType::F8, true, /*fuse_relu=*/true});
    };
    add_idx_relu(256,  8192);
    add_idx_relu(256,  16384);
    add_idx_relu(512,  4096);
    add_idx_relu(512,  6144);
    add_idx_relu(512,  8192);
    add_idx_relu(1024, 2048);
    add_idx_relu(1024, 2560);
    add_idx_relu(1024, 3072);
    add_idx_relu(1024, 4096);
    add_idx_relu(1024, 5120);
    add_idx_relu(1024, 5632);
    add_idx_relu(1024, 8192);

    auto add_v10_fine_relu = [&](uint64_t B, uint64_t M, uint64_t N) {
        const bool bg = (B > 1ull);
        const std::string nm = "idx_v9_fine_f8_relu_b" + std::to_string(B) + "_M" + std::to_string(M) + "_N" + std::to_string(N);
        specs.push_back({nm, bg, B, M, 128ull, N, false, true, DType::F8, DType::F8, true, /*fuse_relu=*/true});
    };
    for (uint64_t N : {768ull, 1024ull}) {
        add_v10_fine_relu(16ull, 256ull, N);  // G=64
        add_v10_fine_relu(8ull,  512ull, N);  // G=128
        add_v10_fine_relu(16ull, 128ull, N);  // G=32
    }

    std::unordered_set<std::string> seen;
    for (const auto& s : specs) {
        if (!seen.insert(s.name).second) {
            throw std::runtime_error("duplicate MME shape name: " + s.name);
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

void enable_mme_brains_relu_in_dir(const fs::path& dst_dir) {
    // Gaudi2 MME Brains dw[1] bit 27 (0x08000000u) = reluEn (verified from libSynapseMme::dumpBrain).
    const std::regex txt_re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    const std::regex dw_re(R"((\s*dw\[0\]\s*:\s*0x[0-9a-fA-F]+\s+dw\[1\]\s*:\s*)(0x[0-9a-fA-F]+))");
    for (const auto& e : fs::directory_iterator(dst_dir)) {
        if (!e.is_regular_file() || !std::regex_search(e.path().filename().string(), txt_re)) continue;
        std::ifstream ifs(e.path());
        std::vector<std::string> lines;
        std::string ln;
        bool in_brains = false;
        bool patched_dw = false;
        while (std::getline(ifs, ln)) {
            if (ln.find("Brains:") != std::string::npos) {
                in_brains = true;
            } else if (ln.find("Header:") != std::string::npos) {
                in_brains = false;
            }
            if (in_brains) {
                const size_t rp = ln.find("reluEn 0");
                if (rp != std::string::npos) ln.replace(rp, 8, "reluEn 1");
                std::smatch m;
                if (std::regex_search(ln, m, dw_re)) {
                    uint32_t v = static_cast<uint32_t>(std::strtoul(m[2].str().c_str(), nullptr, 16));
                    v |= 0x08000000u;
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "0x%x", v);
                    ln = m.prefix().str() + m[1].str() + std::string(buf) + m.suffix().str();
                    patched_dw = true;
                }
            }
            lines.push_back(std::move(ln));
        }
        ifs.close();
        if (!patched_dw) throw std::runtime_error("failed to patch Brains dw[1] reluEn in " + e.path().string());
        std::ofstream ofs(e.path(), std::ios::trunc);
        for (const auto& l : lines) ofs << l << "\n";
    }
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
        if (s.fuse_relu) enable_mme_brains_relu_in_dir(shape_dir);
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
                std::printf("[skip ] %-30s (%s->%s) B=%-2llu [%llu,%llu]x[%llu,%llu]%s -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                            (unsigned long long)s.B,
                            (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)(s.trans_b ? s.N : s.K),
                            (unsigned long long)(s.trans_b ? s.K : s.N),
                            s.trans_b ? "^T" : "  ", slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_pf_v5_qsa_mme: " + slice_err);
        }
    }

    std::printf("[%s] %-30s (%s->%s) B=%-2llu [%llu,%llu]x[%llu,%llu]%s -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.B,
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)(s.trans_b ? s.N : s.K),
                (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ",
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = fs::absolute(qwen4_direct::fp8_path("direct/mme_descs_pf_v5_qsa"));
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
    if (std::getenv("_QWEN4_PF_V5_QSA_MME_DUMP_REEXEC") == nullptr) {
        apply_dump_env();
        setenv("_QWEN4_PF_V5_QSA_MME_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    } else {
        apply_dump_env();
    }

    const auto specs = build_manifest();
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

    bool only_missing = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--missing") only_missing = true;
    }
    size_t dumped = 0, skipped = 0;
    for (const auto& s : specs) {
        if (only_missing && fs::is_directory(out_dir / s.name)) { ++dumped; continue; }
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
