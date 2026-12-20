// SPDX-License-Identifier: Apache-2.0
// Phase 6B Opt MME Hardware Descriptor Dumper (100% CPU-only, zero GPU touched!).
//
// Compiles minimal 1-node BF16->F32 GEMM/BGEMM graphs for Gaudi2 (synDeviceGaudi2) via Synapse offline compiler,
// captures `act_*_mme_descriptor_dump_*.txt` into `<fp8_root>/direct/mme_descs_opt/<shape_name>/`,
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
    bool is_bgemm = false;
    uint64_t B = 1;
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::BF16;
    DType out_dt = DType::F32;
    bool optional_unsliced = false;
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

    // 1. QSA Large-Tile Prefill FlashGQA (D=256, BF16 -> F32)
    //    B=1: Q in {2048, 4096}, K in {256, 512, 1024}
    for (uint64_t Q : {2048ull, 4096ull}) {
        for (uint64_t K : {256ull, 512ull, 1024ull}) {
            const std::string tag = "_b1_Q" + std::to_string(Q) + "_K" + std::to_string(K);
            specs.push_back({"qsa_pf_qk" + tag, "qsa_pf", false, 1, Q, 256,   K, false, true,  DType::BF16, DType::F32, true});
            specs.push_back({"qsa_pf_pv" + tag, "qsa_pf", false, 1, Q,   K, 256, false, false, DType::BF16, DType::F32, true});
        }
    }
    //    B=2 batched across both KV heads: Q in {1024, 2048}, K in {256, 512, 1024}
    for (uint64_t Q : {1024ull, 2048ull}) {
        for (uint64_t K : {256ull, 512ull, 1024ull}) {
            const std::string tag = "_b2_Q" + std::to_string(Q) + "_K" + std::to_string(K);
            specs.push_back({"qsa_pf_qk" + tag, "qsa_pf", true, 2, Q, 256,   K, false, true,  DType::BF16, DType::F32, true});
            specs.push_back({"qsa_pf_pv" + tag, "qsa_pf", true, 2, Q,   K, 256, false, false, DType::BF16, DType::F32, true});
        }
    }

    // 2. DFlash2 MME SWA-2048 FlashGQA (D=128, 16Q/2KV -> 8Q/KV * 8 draft tok = 64 rows/KV, BF16 -> F32)
    for (uint64_t W : {256ull, 512ull, 1024ull, 2048ull}) {
        const std::string ws = "_W" + std::to_string(W);
        // B=2 batched across both KV heads in 1 MME launch!
        specs.push_back({"df_gqa_qk_b2" + ws, "df_swa", true,  2, 64, 128,   W, false, true,  DType::BF16, DType::F32, false});
        specs.push_back({"df_gqa_pv_b2" + ws, "df_swa", true,  2, 64,   W, 128, false, false, DType::BF16, DType::F32, false});
        // B=1 per KV head (for add_mme_pair / comparison)
        specs.push_back({"df_gqa_qk_b1" + ws, "df_swa", false, 1, 64, 128,   W, false, true,  DType::BF16, DType::F32, false});
        specs.push_back({"df_gqa_pv_b1" + ws, "df_swa", false, 1, 64,   W, 128, false, false, DType::BF16, DType::F32, false});
    }

    // 3. Decode V8 Paired 1-Engine Folded FP8 MoE Descriptors (`add_mme_pair` -> 2 experts in parallel!)
    //    W13: [M, 2048] x [2048, 1024] (transB=false, FP8->BF16)
    //    W2 : [M,  512] x [ 512, 2048] (transB=false, FP8->BF16)
    for (uint64_t M : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull, 64ull}) {
        const std::string ms = std::to_string(M);
        specs.push_back({"moe_w13_f8_m" + ms + "_1eng", "dec8_moe", false, 1, M, 2048, 1024, false, false, DType::F8, DType::BF16, false, true});
        specs.push_back({"moe_w2_f8_m"  + ms + "_1eng", "dec8_moe", false, 1, M,  512, 2048, false, false, DType::F8, DType::BF16, false, true});
    }
    // 2-engine M=2 (for odd-count single-expert tail)
    specs.push_back({"moe_w13_f8_m2", "dec8_moe", false, 1, 2, 2048, 1024, false, false, DType::F8, DType::BF16, false, false});
    specs.push_back({"moe_w2_f8_m2",  "dec8_moe", false, 1, 2,  512, 2048, false, false, DType::F8, DType::BF16, false, false});

    // 4. Decode V8 Batched Dense MME QSA Attention (D=256, P=256 tile, BF16 -> F32, 1 launch for ALL 2*B KV groups!)
    //    G = 2*B_chunk in {2, 4, 8, 16}, M = 8*T_slot in {16, 32, 48, 64}
    for (uint64_t G : {2ull, 4ull, 8ull, 16ull}) {
        for (uint64_t M : {16ull, 32ull, 48ull, 64ull}) {
            const std::string tag = "_b" + std::to_string(G) + "_M" + std::to_string(M) + "_P256";
            specs.push_back({"qsa_dense_qk" + tag, "dec8_qsa", true, G, M, 256, 256, false, true,  DType::BF16, DType::F32, false, false});
            specs.push_back({"qsa_dense_pv" + tag, "dec8_qsa", true, G, M, 256, 256, false, false, DType::BF16, DType::F32, false, false});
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

std::string hex32_str(uint32_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%x", v);
    return buf;
}

// Fold a 2-engine N-split MME descriptor 0 into a 1-engine self-contained descriptor!
// Handles both `dimB: 0` (transB=false, FP8 MoE -> tensorB.dw[5] >>= 1) and `dimB: 1` (transB=true -> dw[6] >>= 1).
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

    // 1. Brains: dw[0] |= 0x1 (AguA.loopMask = 0x1 -> pin A in SB across N-loop!)
    if (!replace_in_section("Brains:", "Header:", R"((dw\[0\]\s*:\s*)(0x[0-9a-fA-F]+))",
                            [](uint32_t v) { return v | 0x1u; }))
        return false;

    // 2. Tensor: tensorB -> halve loopStride along N-split dim (dw[5] for dimB=0, dw[6] for dimB=1)
    const std::string tb_pat = dimb0 ? R"((dw\[5\]\s*:\s*)(0x[0-9a-fA-F]+))" : R"((dw\[6\]\s*:\s*)(0x[0-9a-fA-F]+))";
    if (!replace_in_section("Tensor: tensorB", "Tensor: tensorCout", tb_pat,
                            [](uint32_t v) { return v >> 1; }))
        return false;

    // 3. Tensor: tensorCout -> dw[5] (loopStride[0] /= 2)
    if (!replace_in_section("Tensor: tensorCout", "SyncObject:", R"((dw\[5\]\s*:\s*)(0x[0-9a-fA-F]+))",
                            [](uint32_t v) { return v >> 1; }))
        return false;

    // 4. Conv: dw[0] -> dim[0] iterations doubled: ((v & 0xff)+1)*2 - 1
    if (!replace_in_section("Conv:", "OuterLoop:", R"((dw\[0\]\s*:\s*)(0x[0-9a-fA-F]+))", [](uint32_t v) {
            const uint32_t k0 = ((v & 0xffu) + 1u) * 2u - 1u;
            return (v & ~0xffu) | (k0 & 0xffu);
        }))
        return false;

    // 5. SBRepeat: dw -> repeatAMinus1 (bits [7:0]) doubled: ((v & 0xff)+1)*2 - 1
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
        if (s.fold_1eng) {
            if (n_files != 2) {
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
                std::printf("[skip ] %-28s (%s->%s) B=%-2llu [%llu,%llu] x [%llu,%llu]%s -> %s\n",
                            s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                            (unsigned long long)s.B,
                            (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                            s.trans_b ? "^T" : "  ", slice_err.c_str());
                std::fflush(stdout);
                return {false, used_eager, 0, 0, 0, slice_err};
            }
            throw std::runtime_error("dump_opt_mme_descs: " + slice_err);
        }
    }

    std::printf("[%s] %-28s (%s->%s) B=%-2llu [%llu,%llu] x [%llu,%llu]%s -> descs=%2zu sig=%u mask=0x%x\n",
                used_eager ? "eager" : "ok   ",
                s.name.c_str(), dtype_name(s.in_dt), dtype_name(s.out_dt),
                (unsigned long long)s.B,
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)(s.trans_b ? s.N : s.K), (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ",
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return {true, used_eager, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, ""};
}

}  // namespace

int main(int argc, char** argv) {
    std::string only_group;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--group") only_group = argv[i + 1];
    }
    const fs::path out_dir = fs::absolute(qwen4_direct::fp8_path("direct/mme_descs_opt"));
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
    if (std::getenv("_QWEN4_OPT_MME_DUMP_REEXEC") == nullptr) {
        apply_dump_env();
        setenv("_QWEN4_OPT_MME_DUMP_REEXEC", "1", 1);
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
        if (!only_group.empty() && s.group != only_group) continue;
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
