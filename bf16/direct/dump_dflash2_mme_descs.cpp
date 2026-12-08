// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B DFlash2 (`DFlash2DraftModel`) MME Hardware Descriptor Dumper (100% CPU-only!).
//
// Compiles minimal 1-node BF16 2D "gemm" graphs for Gaudi2 (synDeviceGaudi2) via Synapse offline
// compiler (`PRINT_MME_DESCRIPTORS=1`, zero HPU acquired), captures descriptors into
// `bf16/direct/mme_descs_df2/<shape_name>/`, and asserts unsliced
// geometry on every descriptor via `ep4_direct::MmeTemplate::load_dir()`.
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

namespace {

struct ShapeSpec {
    std::string name;
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::BF16;
    DType out_dt = DType::BF16;
    bool is_probe = false;
};

std::vector<ShapeSpec> build_manifest() {
    std::vector<ShapeSpec> specs;
    const std::vector<uint64_t> kCtxR = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512};

    // Context ingestion GEMMs:
    //   fc      : [R, 10240] x [2048, 10240]^T -> [R, 2048] BF16
    //   kv_proj : [R, 2048]  x [512, 2048]^T   -> [R, 512]  BF16
    for (uint64_t R : kCtxR) {
        const std::string rs = "_R" + std::to_string(R);
        specs.push_back({"fc" + rs,      R, 10240, 2048, false, true, DType::BF16, DType::BF16, false});
        specs.push_back({"kv_proj" + rs, R, 2048,  512,  false, true, DType::BF16, DType::BF16, false});
    }

    // Draft block (block_size = 8) GEMMs:
    specs.push_back({"kp_R8",      8, 2048, 512,   false, true, DType::BF16, DType::BF16, false});
    specs.push_back({"qo_R8",      8, 2048, 2048,  false, true, DType::BF16, DType::BF16, false});
    specs.push_back({"gate_up_R8", 8, 2048, 12288, false, true, DType::BF16, DType::BF16, false});
    specs.push_back({"down_R8",    8, 6144, 2048,  false, true, DType::BF16, DType::BF16, false});

    // Post-norm (7 mask slots) candidate selector + shared lm_head GEMMs:
    specs.push_back({"sel_hp_R7",       7, 2048, 256,    false, true, DType::BF16, DType::BF16, false});
    specs.push_back({"lm_head_s4_R7",   7, 2048, 62080,  false, true, DType::BF16, DType::BF16, false});
    specs.push_back({"lm_head_full_R7", 7, 2048, 248320, false, true, DType::BF16, DType::BF16, false});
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
    const uint64_t exp_totA = s.M * s.K;
    const uint64_t exp_fcdB = s.trans_b ? s.K : s.N;
    const uint64_t exp_totB = s.K * s.N;
    const uint64_t exp_fcdC = s.N;
    const uint64_t exp_totC = s.M * s.N;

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
        if (fcdA != exp_fcdA || totA != exp_totA || fcdB != exp_fcdB || totB != exp_totB ||
            fcdC != exp_fcdC || totC != exp_totC) {
            reason = "sliced MME descriptor";
            return false;
        }
        if (get64(d, 0x18) != baseA0 || get64(d, 0x20) != baseB0 || get64(d, 0x10) != baseC0) {
            reason = "varying baseAddr across descriptors";
            return false;
        }
    }
    return true;
}

bool dump_one_shape(const ShapeSpec& s, const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
    const fs::path shape_dir = out_dir / s.name;
    const std::vector<uint64_t> a_shape = s.trans_a ? std::vector<uint64_t>{s.K, s.M} : std::vector<uint64_t>{s.M, s.K};
    const std::vector<uint64_t> b_shape = s.trans_b ? std::vector<uint64_t>{s.N, s.K} : std::vector<uint64_t>{s.K, s.N};
    const std::vector<uint64_t> o_shape = {s.M, s.N};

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
            syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), "gemm", s.name.c_str(), nullptr, nullptr),
                      ("synNodeCreate " + s.name).c_str());
            syn_check(synGraphCompile(&recipe, graph, s.name.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());
            const size_t n_files = collect_dump_files(search_dirs, shape_dir);
            cleanup();
            if (n_files == 0) { err = "no dump files"; return false; }
            out_tmpl = MmeTemplate::load_dir(shape_dir.string());
            return true;
        } catch (const std::exception& e) {
            cleanup();
            err = e.what();
            return false;
        }
    };

    MmeTemplate tmpl;
    std::string err_g, err_e;
    bool used_eager = false;
    bool ok = compile_and_dump(false, tmpl, err_g) && check_unsliced_geometry(s, tmpl, err_g);
    if (!ok) {
        used_eager = true;
        ok = compile_and_dump(true, tmpl, err_e) && check_unsliced_geometry(s, tmpl, err_e);
    }
    if (!ok) {
        std::error_code ec;
        fs::remove_all(shape_dir, ec);
        std::printf("[FAIL ] %-18s [%llu,%llu]x[%llu,%llu]^T -> graph=(%s) eager=(%s)\n",
                    s.name.c_str(), (unsigned long long)s.M, (unsigned long long)s.K,
                    (unsigned long long)s.N, (unsigned long long)s.K, err_g.c_str(), err_e.c_str());
        return false;
    }
    std::printf("[%s] %-18s [%4llu,%5llu]x[%6llu,%5llu]^T -> descs=%2zu sig=%2u mask=0x%x\n",
                used_eager ? "eager" : "ok   ", s.name.c_str(),
                (unsigned long long)s.M, (unsigned long long)s.K,
                (unsigned long long)s.N, (unsigned long long)s.K,
                tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir_str = qwen4_direct::bf16_path("direct/mme_descs_df2");
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) out_dir_str = argv[++i];
    }

    const fs::path out_dir = fs::absolute(fs::path(out_dir_str));
    const fs::path stage_dir = out_dir / "_stage";
    fs::create_directories(stage_dir / "mme_debug");

    auto apply_env = [&]() {
        setenv("HABANA_VISIBLE_MODULES", "", 1);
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
    if (std::getenv("_DF2_MME_DUMP_REEXEC") == nullptr) {
        apply_env();
        setenv("_DF2_MME_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    }
    apply_env();

    const std::vector<fs::path> search_dirs = {
        stage_dir / "mme_debug",
        stage_dir,
        fs::current_path() / "mme_debug",
    };

    const auto specs = build_manifest();
    const auto t0 = std::chrono::steady_clock::now();
    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    std::printf("=== Dumping %zu DFlash2 Gaudi2 MME descriptors (100%% CPU-only) -> %s ===\n",
                specs.size(), out_dir.c_str());
    size_t n_ok = 0, n_fail = 0;
    for (const auto& s : specs) {
        if (dump_one_shape(s, out_dir, search_dirs)) ++n_ok;
        else ++n_fail;
    }
    (void)synDestroy();
    std::error_code ec;
    fs::remove_all(stage_dir, ec);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n[DONE] DFlash2 MME dump: %zu PASS, %zu FAIL (%.2f s) -> %s\n",
                n_ok, n_fail, sec, out_dir.c_str());
    return n_fail == 0 ? 0 : 1;
}
