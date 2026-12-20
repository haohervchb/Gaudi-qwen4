// SPDX-License-Identifier: Apache-2.0
// Prefill-V5 MoE Fine-Bucket & Large-M (m80..m1536) MME Hardware Descriptor Dumper (100% CPU-only!).
//
// Dumps unsliced Gaudi2 MME descriptor templates (trans_a=false, trans_b=false, F8->BF16) into:
//   <fp8_root>/direct/mme_descs_pf_v5_moe/<shape_name>/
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
    bool fold_1eng = false;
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
    const std::vector<uint64_t> ms = {
        80, 112, 144, 160, 176, 224, 288, 352, 416, 448, 480,
        576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280, 1408, 1536, 1792, 2048
    };
    for (uint64_t m : ms) {
        const std::string tag = "_m" + std::to_string(m);
        // w13: [M, 2048] F8 x [2048, 1024] F8 -> [M, 1024] BF16 (trans_b=false!)
        specs.push_back({"moe_w13_f8" + tag, false, 1ull, m, 2048ull, 1024ull, false, false, DType::F8, DType::BF16, true, false});
        // w2:  [M, 512]  F8 x [512, 2048]  F8 -> [M, 2048] BF16 (trans_b=false!)
        specs.push_back({"moe_w2_f8"  + tag, false, 1ull, m, 512ull,  2048ull, false, false, DType::F8, DType::BF16, true, false});
    }
    // Prefill-V11 1-Engine Folded FP8 MoE Descriptors for `add_mme_pair` (cap <= 128)!
    for (uint64_t m : {16ull, 32ull, 48ull, 64ull, 80ull, 96ull, 112ull, 128ull}) {
        const std::string tag = "_m" + std::to_string(m) + "_1eng";
        specs.push_back({"moe_w13_f8" + tag, false, 1ull, m, 2048ull, 1024ull, false, false, DType::F8, DType::BF16, true, true});
        specs.push_back({"moe_w2_f8"  + tag, false, 1ull, m, 512ull,  2048ull, false, false, DType::F8, DType::BF16, true, true});
    }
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

std::string hex32_str(uint32_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%x", v);
    return buf;
}

bool fold_desc0_to_1eng(const fs::path& file) {
    std::ifstream ifs(file);
    std::string text((std::istreambuf_iterator<char>(ifs)), {});
    ifs.close();

    const bool dimb0 = (text.find("associatedDims[0]: dimA: 5 dimB: 0 dimOut: 0") != std::string::npos);
    const bool dimb1 = (text.find("associatedDims[0]: dimA: 5 dimB: 1 dimOut: 0") != std::string::npos);
    if (!dimb0 && !dimb1) return false;

    auto replace_in_section = [&](const char* s_tag, const char* e_tag, const std::string& pat,
                                  auto transform) -> bool {
        const auto p0 = text.find(s_tag);
        if (p0 == std::string::npos) return false;
        const auto p1 = text.find(e_tag, p0 + std::strlen(s_tag));
        if (p1 == std::string::npos) return false;
        std::string blk = text.substr(p0, p1 - p0);
        std::smatch m;
        std::regex re(pat);
        if (!std::regex_search(blk, m, re)) return false;
        const uint32_t old_v = uint32_t(std::stoull(m[2].str(), nullptr, 16));
        const uint32_t new_v = transform(old_v);
        blk.replace(size_t(m.position(2)), size_t(m.length(2)), hex32_str(new_v));
        text.replace(p0, p1 - p0, blk);
        return true;
    };

    if (!replace_in_section("Brains:", "Header:", R"((dw\[0\]\s*:\s*)(0x[0-9a-fA-F]+))",
                            [](uint32_t v) { return v | 0x1u; }))
        return false;

    const std::string tb_pat = dimb0 ? R"((dw\[5\]\s*:\s*)(0x[0-9a-fA-F]+))" : R"((dw\[6\]\s*:\s*)(0x[0-9a-fA-F]+))";
    if (!replace_in_section("Tensor: tensorB", "Tensor: tensorCout", tb_pat,
                            [](uint32_t v) { return v >> 1; }))
        return false;

    if (!replace_in_section("Tensor: tensorCout", "SyncObject:", R"((dw\[5\]\s*:\s*)(0x[0-9a-fA-F]+))",
                            [](uint32_t v) { return v >> 1; }))
        return false;

    if (!replace_in_section("Conv:", "OuterLoop:", R"((dw\[0\]\s*:\s*)(0x[0-9a-fA-F]+))", [](uint32_t v) {
            const uint32_t k0 = ((v & 0xffu) + 1u) * 2u - 1u;
            return (v & ~0xffu) | (k0 & 0xffu);
        }))
        return false;

    if (!replace_in_section("SBRepeat:", "Fp8Bias:", R"((dw\s*:\s*)(0x[0-9a-fA-F]+))", [](uint32_t v) {
            const uint32_t rA = ((v & 0xffu) + 1u) * 2u - 1u;
            return (v & ~0xffu) | (rA & 0xffu);
        }))
        return false;

    std::ofstream ofs(file, std::ios::trunc);
    ofs << text;
    return true;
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
    if (fs::is_directory(shape_dir) && !fs::is_empty(shape_dir) && std::getenv("PF_V5_MOE_FORCE_REDUMP") == nullptr) {
        MmeTemplate tmpl = MmeTemplate::load_dir(shape_dir.string());
        std::printf("[keep ] %-24s (%s->%s) [%4llu,%4llu]x[%4llu,%4llu] -> descs=%2zu sig=%u mask=0x%x\n",
                    s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                    (unsigned long long)s.M, (unsigned long long)s.K,
                    (unsigned long long)s.K, (unsigned long long)s.N,
                    tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
        return {true, false, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
    }
    const std::vector<uint64_t> a_shape = {s.M, s.K};
    const std::vector<uint64_t> b_shape = {s.K, s.N};
    const std::vector<uint64_t> o_shape = {s.M, s.N};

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
        syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), "gemm", s.name.c_str(), nullptr, nullptr),
                  ("synNodeCreate " + s.name).c_str());
        syn_check(synGraphCompile(&recipe, graph, s.name.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());
        const size_t n_files = collect_dump_files(search_dirs, shape_dir);
        (void)synRecipeDestroy(recipe);
        (void)synGraphDestroy(graph);
        for (auto sec : sections) (void)synSectionDestroy(sec);
        if (n_files == 0) throw std::runtime_error("no mme dump files emitted for " + s.name);
        if (s.fold_1eng) {
            if (n_files != 2u) {
                throw std::runtime_error("fold_1eng expected 2 descriptors for " + s.name +
                                         ", got " + std::to_string(n_files));
            }
            const fs::path f0 = shape_dir / "act_0_mme_descriptor_dump_0.txt";
            const fs::path f1 = shape_dir / "act_0_mme_descriptor_dump_1.txt";
            if (!fs::is_regular_file(f0) || !fold_desc0_to_1eng(f0)) {
                throw std::runtime_error("fold_desc0_to_1eng failed for " + s.name);
            }
            std::error_code ec;
            fs::remove(f1, ec);
        }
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
                std::printf("[skip ] %-24s (%s->%s) [%4llu,%4llu]x[%4llu,%4llu] -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                            (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)s.K, (unsigned long long)s.N, slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_pf_v5_moe_mme: " + slice_err);
        }
    }

    std::printf("[%s] %-24s (%s->%s) [%4llu,%4llu]x[%4llu,%4llu] -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)s.K, (unsigned long long)s.N,
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = fs::absolute(qwen4_direct::fp8_path("direct/mme_descs_pf_v5_moe"));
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
    if (std::getenv("_QWEN4_PF_V5_MOE_MME_DUMP_REEXEC") == nullptr) {
        apply_dump_env();
        setenv("_QWEN4_PF_V5_MOE_MME_DUMP_REEXEC", "1", 1);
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
