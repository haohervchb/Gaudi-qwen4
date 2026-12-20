// SPDX-License-Identifier: Apache-2.0
// Prefill-V4b QSA / MoE / Shared-FFN MME Hardware Descriptor Dumper (100% CPU-only!).
//
// Dumps all 60 unsliced Gaudi2 MME descriptor templates into:
//   <fp8_root>/direct/mme_descs_pf_v4_b/<shape_name>/ (override via --out-dir)
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    bool trans_b = false;
    DType in_dt = DType::F8;
    DType out_dt = DType::BF16;
    bool optional_unsliced = true;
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

    // 1. 16K-window FP8 indexer scoring
    specs.push_back({"idx_score_f8_R256_W16384", false, 1, 1024, 128, 16384, false, true, DType::F8, DType::BF16, true});
    specs.push_back({"idx_score_f8_R512_W16384", false, 1, 2048, 128, 16384, false, true, DType::F8, DType::BF16, true});

    // 2. Mid-cap FP8 MoE (trans_b=false, EKN layout)
    for (uint64_t m : {320ull, 384ull, 512ull}) {
        const std::string tag = "_m" + std::to_string(m);
        specs.push_back({"moe_w13_f8" + tag, false, 1, m, 2048, 1024, false, false, DType::F8, DType::BF16, true});
        specs.push_back({"moe_w2_f8"  + tag, false, 1, m,  512, 2048, false, false, DType::F8, DType::BF16, true});
    }

    // 3. Dense QSA prefill PV (BF16 -> F32)
    for (auto [q, k] : std::vector<std::pair<uint64_t, uint64_t>>{
             {512, 512}, {1024, 1024}, {2048, 2048}, {4096, 1024}, {4096, 2048}}) {
        const std::string tag = "_b1_Q" + std::to_string(q) + "_K" + std::to_string(k);
        specs.push_back({"qsa_pf_pv_bf16" + tag, false, 1, q, k, 256, false, false, DType::BF16, DType::F32, true});
    }

    // 4. Dense QSA prefill QK (F8 -> BF16) and PV (F8 -> F32)
    for (auto [q, k] : std::vector<std::pair<uint64_t, uint64_t>>{
             {512, 512},
             {1024, 512}, {1024, 1024}, {1024, 2048},
             {2048, 512}, {2048, 1024}, {2048, 2048}, {2048, 4096},
             {4096, 512}, {4096, 1024}, {4096, 2048}}) {
        const std::string tag = "_b1_Q" + std::to_string(q) + "_K" + std::to_string(k);
        specs.push_back({"qsa_pf_qk_f8" + tag, false, 1, q, 256, k, false, true,  DType::F8, DType::BF16, true});
        specs.push_back({"qsa_pf_pv_f8" + tag, false, 1, q, k, 256, false, false, DType::F8, DType::F32,  true});
    }

    // 5. QSA Union-Gather BGEMM (BF16 PV K=4096 + F8 QK/PV)
    for (uint64_t m : {128ull, 256ull}) {
        const std::string tag = "_b4_M" + std::to_string(m) + "_K4096";
        specs.push_back({"qsa_ug_pv_bf16" + tag, true, 4, m, 4096, 256, false, false, DType::BF16, DType::F32, true});
    }
    for (auto [b, m, k] : std::vector<std::tuple<uint64_t, uint64_t, uint64_t>>{
             {4, 128, 1024}, {4, 128, 2048}, {4, 128, 4096},
             {4, 256, 1024}, {4, 256, 2048}, {4, 256, 4096},
             {8, 128, 1024}, {8, 128, 2048},
             {8, 256, 1024}}) {
        const std::string tag = "_b" + std::to_string(b) + "_M" + std::to_string(m) + "_K" + std::to_string(k);
        specs.push_back({"qsa_ug_qk_f8" + tag, true, b, m, 256, k, false, true,  DType::F8, DType::BF16, true});
        specs.push_back({"qsa_ug_pv_f8" + tag, true, b, m, k, 256, false, false, DType::F8, DType::F32,  true});
    }

    // 6. R=4096/8192 router & shared-expert FFN projections
    specs.push_back({"router_bf16_R8192", false, 1, 8192, 2048,  256, false, true, DType::BF16, DType::F32,  true});
    specs.push_back({"sh_w13_f8_R8192",   false, 1, 8192, 2048, 1024, false, true, DType::F8,   DType::BF16, true});
    specs.push_back({"sh_w2_bf16_R8192",  false, 1, 8192,  512, 2048, false, true, DType::BF16, DType::BF16, true});
    specs.push_back({"sh_w2_f8_R4096",    false, 1, 4096,  512, 2048, false, true, DType::F8,   DType::BF16, true});
    specs.push_back({"sh_w2_f8_R8192",    false, 1, 8192,  512, 2048, false, true, DType::F8,   DType::BF16, true});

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

        synGEMMParams gp(s.trans_a, s.trans_b);
        synTensor ins[2] = {ta, tb};
        synTensor outs[1] = {to};
        const char* guid = s.is_bgemm ? "batch_gemm" : "gemm";
        syn_check(synNodeCreate(graph, ins, outs, 2, 1, &gp, sizeof(gp), guid, s.name.c_str(), nullptr, nullptr),
                  ("synNodeCreate " + s.name).c_str());

        const std::string rname = s.name + (use_eager ? "_eager" : "");
        syn_check(synGraphCompile(&recipe, graph, rname.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());
        (void)synRecipeDestroy(recipe);
        (void)synTensorDestroy(ta);
        (void)synTensorDestroy(tb);
        (void)synTensorDestroy(to);
        for (auto sec : sections) (void)synSectionDestroy(sec);
        (void)synGraphDestroy(graph);

        const size_t n = collect_dump_files(search_dirs, shape_dir);
        if (n == 0) throw std::runtime_error("no MME descriptor files dumped for " + s.name);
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
                std::printf("[skip ] %-32s %s\n", s.name.c_str(), slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_pf_v4_b_mme: " + slice_err);
        }
    }

    std::printf("[%s] %-32s (%s->%s) B=%llu [%4llu,%4llu]x[%4llu,%4llu] -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.B,
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)s.K, (unsigned long long)s.N,
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir_str = qwen4_direct::fp8_path("direct/mme_descs_pf_v4_b");
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if ((a == "--out" || a == "--out-dir") && i + 1 < argc) out_dir_str = argv[++i];
    }
    const fs::path out_dir = fs::absolute(out_dir_str);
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
    if (std::getenv("_QWEN4_PF_V4_B_MME_DUMP_REEXEC") == nullptr) {
        apply_dump_env();
        setenv("_QWEN4_PF_V4_B_MME_DUMP_REEXEC", "1", 1);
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

    size_t dumped = 0, skipped = 0;
    for (const auto& s : specs) {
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
