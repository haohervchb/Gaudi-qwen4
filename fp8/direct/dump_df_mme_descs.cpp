// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-Dflash2 MME Hardware Descriptor Dumper (100% CPU-only, zero GPU touched!).
//
// Compiles minimal 1-node BF16 & FP8 GEMM graphs for Gaudi2 (synDeviceGaudi2) via Synapse offline compiler,
// captures `act_*_mme_descriptor_dump_*.txt` into `<fp8_root>/direct/mme_descs_df/<shape_name>/`,
// and validates every template via `ep4_direct::MmeTemplate::load_dir()` + unsliced geometry assertion.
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
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::F8;
    DType out_dt = DType::BF16;
    bool optional_unsliced = false;
    bool is_bgemm = false;
    uint64_t B = 1;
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

    // 1. Context KV update shapes: R in {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512}
    for (uint64_t R : {1ull, 2ull, 3ull, 4ull, 5ull, 6ull, 7ull, 8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
        const std::string rs = "_R" + std::to_string(R);
        // df.fc: [R, 10240] x [2048, 10240]^T -> [R, 2048]
        specs.push_back({"df_fc_bf16"  + rs, "ctx", R, 10240, 2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_fc_f8"    + rs, "ctx", R, 10240, 2048, false, true, DType::F8,   DType::BF16});
        // Single-layer df.L{l}.kv_proj: [R, 2048] x [512, 2048]^T -> [R, 512]
        specs.push_back({"df_kv_bf16"  + rs, "ctx", R,  2048,  512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_kv_f8"    + rs, "ctx", R,  2048,  512, false, true, DType::F8,   DType::BF16});
        // Stacked 5-layer df.L{0..4}.kv_proj: [R, 2048] x [2560, 2048]^T -> [R, 2560]
        specs.push_back({"df_kv5_bf16" + rs, "ctx", R,  2048, 2560, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_kv5_f8"   + rs, "ctx", R,  2048, 2560, false, true, DType::F8,   DType::BF16});
    }

    // 2. Draft block forward shapes (single-slot R=8 + batched multi-slot R in {12, 16, 24, 32, 48, 64, 96, 128})
    for (uint64_t R : {8ull, 12ull, 16ull, 24ull, 32ull, 48ull, 64ull, 96ull, 128ull}) {
        const std::string rs = "_R" + std::to_string(R);
        specs.push_back({"df_conv_proj_bf16" + rs, "draft", R, 2048,   512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_qkv_bf16"       + rs, "draft", R, 2048,  2560, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_qkv_f8"         + rs, "draft", R, 2048,  2560, false, true, DType::F8,   DType::BF16});
        specs.push_back({"df_o_bf16"         + rs, "draft", R, 2048,  2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_o_f8"           + rs, "draft", R, 2048,  2048, false, true, DType::F8,   DType::BF16});
        specs.push_back({"df_w13_bf16"       + rs, "draft", R, 2048, 12288, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_w13_f8"         + rs, "draft", R, 2048, 12288, false, true, DType::F8,   DType::BF16});
        specs.push_back({"df_w2_bf16"        + rs, "draft", R, 6144,  2048, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_w2_f8"          + rs, "draft", R, 6144,  2048, false, true, DType::F8,   DType::BF16});
    }

    // 3. Draft head & selector shapes (single-slot R=7 + batched compacted/padded R in {6, 12, 16, 24, 32, 48, 56, 64, 112, 128})
    specs.push_back({"df_sel_proj_bf16_R7",  "head", 7, 2048,    256, false, true, DType::BF16, DType::BF16});
    specs.push_back({"df_sel_proj_f32_R7",   "head", 7, 2048,    256, false, true, DType::BF16, DType::F32});
    specs.push_back({"df_lm_t62080_bf16_R7", "head", 7, 2048,  62080, false, true, DType::BF16, DType::BF16});
    specs.push_back({"df_lm_t62080_f8_R7",   "head", 7, 2048,  62080, false, true, DType::F8,   DType::BF16});
    specs.push_back({"df_lm_t24832_bf16_R7", "head", 7, 2048,  24832, false, true, DType::BF16, DType::BF16});
    specs.push_back({"df_lm_t24832_f8_R7",   "head", 7, 2048,  24832, false, true, DType::F8,   DType::BF16});
    specs.push_back({"df_lm_full_bf16_R7",   "head", 7, 2048, 248320, false, true, DType::BF16, DType::BF16, true});
    specs.push_back({"df_lm_full_f8_R7",     "head", 7, 2048, 248320, false, true, DType::F8,   DType::BF16, true});
    for (uint64_t R : {6ull, 12ull, 16ull, 24ull, 32ull, 48ull, 56ull, 64ull, 112ull, 128ull}) {
        const std::string rs = "_R" + std::to_string(R);
        specs.push_back({"df_sel_proj_bf16"  + rs, "head", R, 2048,    256, false, true, DType::BF16, DType::BF16});
        specs.push_back({"df_lm_t62080_bf16" + rs, "head", R, 2048,  62080, false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"df_lm_t62080_f8"   + rs, "head", R, 2048,  62080, false, true, DType::F8,   DType::BF16, true});
        specs.push_back({"df_lm_full_bf16"   + rs, "head", R, 2048, 248320, false, true, DType::BF16, DType::BF16, true});
        specs.push_back({"df_lm_full_f8"     + rs, "head", R, 2048, 248320, false, true, DType::F8,   DType::BF16, true});
    }

    // 4. V8 3D Batched BGEMM SWA Attention (G = 2*B KV-head groups, Q in {32 [BLK=4], 64 [BLK=8]}, W in {256,512,1024,2048})
    for (uint64_t Q : {32ull, 64ull}) {
        const std::vector<uint64_t> gs = (Q == 32ull)
            ? std::vector<uint64_t>{2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32}
            : std::vector<uint64_t>{4, 6, 8, 10, 12, 14, 16, 24, 32};
        for (uint64_t G : gs) {
            for (uint64_t W : {256ull, 512ull, 1024ull, 2048ull}) {
                const std::string tag = "_G" + std::to_string(G) + "_Q" + std::to_string(Q) + "_W" + std::to_string(W);
                specs.push_back({"df_bgemm_qk" + tag, "swa_bgemm", Q, 128, W,   false, true,  DType::BF16, DType::F32, true, true, G});
                specs.push_back({"df_bgemm_pv" + tag, "swa_bgemm", Q, W,   128, false, false, DType::BF16, DType::F32, true, true, G});
            }
        }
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
                std::printf("[skip ] %-24s (%s->%s) [%llu,%llu] x [%llu,%llu]^T -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                            (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)s.N, (unsigned long long)s.K,
                            slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_df_mme_descs: " + slice_err);
        }
    }

    std::printf("[%s] %-24s (%s->%s) [%llu,%llu] x [%llu,%llu]^T -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)s.N, (unsigned long long)s.K,
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir_str = qwen4_direct::fp8_path("direct/mme_descs_df");
    std::string filter;
    bool only_missing = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if ((a == "--out" || a == "--out-dir") && i + 1 < argc) out_dir_str = argv[++i];
        else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a == "--only-missing") only_missing = true;
    }

    auto all_specs = build_manifest();
    std::vector<ShapeSpec> specs;
    for (const auto& s : all_specs) {
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        if (only_missing && fs::is_directory(fs::path(out_dir_str) / s.name)) continue;
        specs.push_back(s);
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
        if (std::getenv("_QWEN4_DF_MME_DUMP_REEXEC") == nullptr) {
            apply_dump_env();
            setenv("_QWEN4_DF_MME_DUMP_REEXEC", "1", 1);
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

        std::printf("=== Dumping %zu Qwen4-DFlash2 MME descriptors (CPU-only) -> %s ===\n",
                    specs.size(), out_dir.c_str());
        std::fflush(stdout);

        size_t ok_cnt = 0, eager_cnt = 0, skip_cnt = 0;
        std::vector<std::pair<ShapeSpec, DumpResult>> results;
        results.reserve(specs.size());
        for (const auto& s : specs) {
            DumpResult r = dump_one_shape(s, out_dir, search_dirs);
            if (r.dumped) { ++ok_cnt; if (r.used_eager) ++eager_cnt; }
            else { ++skip_cnt; }
            results.push_back({s, r});
        }

        (void)synDestroy();
        std::error_code ec;
        fs::remove_all(stage_dir, ec);

        if (filter.empty()) {
            std::ofstream mf(out_dir / "manifest.json");
            mf << "{\n  \"requested\": " << specs.size()
               << ",\n  \"dumped\": " << ok_cnt
               << ",\n  \"eager_fallback\": " << eager_cnt
               << ",\n  \"skipped_optional\": " << skip_cnt
               << ",\n  \"shapes\": {\n";
            bool first = true;
            for (const auto& [s, r] : results) {
                if (!r.dumped) continue;
                if (!first) mf << ",\n";
                first = false;
                mf << "    \"" << s.name << "\": {"
                   << "\"group\": \"" << s.group << "\", "
                   << "\"M\": " << s.M << ", \"K\": " << s.K << ", \"N\": " << s.N << ", "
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
        std::printf("=== DONE: %zu dumped & verified (%zu eager), %zu skipped / %zu in %.2f s ===\n",
                    ok_cnt, eager_cnt, skip_cnt, specs.size(), sec);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
