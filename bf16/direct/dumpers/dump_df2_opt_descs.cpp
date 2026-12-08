// SPDX-License-Identifier: Apache-2.0
// CPU-only MME descriptor dumper for DFlash2 Mission E.1 optimized shapes:
//   - qkv_proj_R8 [8, 2048] x [2560, 2048]^T -> [8, 2560] BF16
//   - kv_proj_5L_R{1..8,16..512} [R, 2048] x [2560, 2048]^T -> [R, 2560] BF16
//   - lm_head_s2_R7 [7, 2048] x [124160, 2048]^T -> [7, 124160] BF16
//   - lm_head_s8_R7 [7, 2048] x [31040, 2048]^T  -> [7, 31040]  BF16
//   - df2_qk_bf16_Q8_K{512,1024,2048} batched [2, 64, 128] x [2, Ck, 128]^T -> [2, 64, Ck] BF16
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;

namespace {

synTensor mk_t(synGraphHandle g, std::vector<synSectionHandle>& secs,
               const std::string& name, const std::vector<uint64_t>& shape, DType dt) {
    synTensor t = nullptr;
    syn_check(synTensorHandleCreate(&t, g, DATA_TENSOR, name.c_str()), "create");
    synTensorGeometry geo{};
    geo.dims = uint32_t(shape.size());
    for (size_t d = 0; d < shape.size(); ++d) geo.sizes[d] = shape[shape.size() - 1 - d];
    syn_check(synTensorSetGeometry(t, &geo, synGeometrySizes), "geo");
    syn_check(synTensorSetDeviceDataType(t, sdk_type(dt)), "dt");
    synSectionHandle sec = nullptr;
    syn_check(synSectionCreate(&sec, 0, g), "sec");
    syn_check(synSectionSetPersistent(sec, true), "pers");
    syn_check(synTensorAssignToSection(t, sec, 0), "assign");
    secs.push_back(sec);
    return t;
}

void clear_dumps(const std::vector<fs::path>& dirs) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.(txt|bin)$)");
    for (const auto& d : dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) fs::remove(e.path());
        }
    }
}

size_t collect_dumps(const std::vector<fs::path>& dirs, const fs::path& dst) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    fs::create_directories(dst);
    for (const auto& e : fs::directory_iterator(dst)) {
        if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) fs::remove(e.path());
    }
    size_t moved = 0;
    for (const auto& d : dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) {
                fs::copy_file(e.path(), dst / e.path().filename(), fs::copy_options::overwrite_existing);
                fs::remove(e.path());
                ++moved;
            }
        }
        if (moved > 0) break;
    }
    return moved;
}

void dump_gemm(const std::string& name, uint64_t M, uint64_t K, uint64_t N,
               bool batched, uint64_t B, DType out_dt,
               const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
    const fs::path shape_dir = out_dir / name;
    auto try_one = [&](bool eager) -> bool {
        clear_dumps(search_dirs);
        synGraphHandle g = nullptr;
        synRecipeHandle r = nullptr;
        std::vector<synSectionHandle> secs;
        auto cl = [&]() {
            if (r) { (void)synRecipeDestroy(r); r = nullptr; }
            if (g) { (void)synGraphDestroy(g); g = nullptr; }
            for (auto s : secs) (void)synSectionDestroy(s);
            secs.clear();
        };
        try {
            if (eager) syn_check(synGraphCreateEager(&g, synDeviceGaudi2), "eager");
            else syn_check(synGraphCreate(&g, synDeviceGaudi2), "graph");
            std::vector<uint64_t> sa = batched ? std::vector<uint64_t>{B, M, K} : std::vector<uint64_t>{M, K};
            std::vector<uint64_t> sb = batched ? std::vector<uint64_t>{B, N, K} : std::vector<uint64_t>{N, K};
            std::vector<uint64_t> sc = batched ? std::vector<uint64_t>{B, M, N} : std::vector<uint64_t>{M, N};
            synTensor ta = mk_t(g, secs, "A", sa, DType::BF16);
            synTensor tb = mk_t(g, secs, "B", sb, DType::BF16);
            synTensor tc = mk_t(g, secs, "C", sc, out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(false, true);
            syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), batched ? "batch_gemm" : "gemm", name.c_str(), nullptr, nullptr), "node");
            syn_check(synGraphCompile(&r, g, name.c_str(), nullptr), "compile");
            const size_t nf = collect_dumps(search_dirs, shape_dir);
            cl();
            if (nf == 0) return false;
            auto tmpl = MmeTemplate::load_dir(shape_dir.string());
            std::printf("[%s] %-24s descs=%2zu sig=%2u mask=0x%x\n",
                        eager ? "eager" : "graph", name.c_str(), tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
            std::fflush(stdout);
            return !tmpl.descs.empty();
        } catch (...) {
            cl();
            return false;
        }
    };
    if (!try_one(false) && !try_one(true)) {
        throw std::runtime_error("Failed to dump " + name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_df2");
    const fs::path stage_dir = out_dir / "_stage_opt";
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
    if (std::getenv("_DF2_OPT_DUMP_REEXEC") == nullptr) {
        apply_env();
        setenv("_DF2_OPT_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    }
    apply_env();
    if (chdir(stage_dir.c_str()) != 0) throw std::runtime_error("chdir failed");

    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");
    const std::vector<fs::path> search_dirs = {stage_dir / "mme_debug", stage_dir};

    dump_gemm("qkv_proj_R8",   8, 2048, 2560,   false, 1, DType::BF16, out_dir, search_dirs);
    dump_gemm("lm_head_s2_R7", 7, 2048, 124160, false, 1, DType::BF16, out_dir, search_dirs);
    dump_gemm("lm_head_s8_R7", 7, 2048, 31040,  false, 1, DType::BF16, out_dir, search_dirs);
    for (uint64_t Ck : {512ull, 1024ull, 2048ull, 2112ull}) {
        dump_gemm("df2_qk_bf16_Q8_K" + std::to_string(Ck), 64, 128, Ck, true, 2, DType::BF16, out_dir, search_dirs);
    }
    dump_gemm("df2_qk_f32_Q8_K2176", 64, 128, 2176, true, 2, DType::F32, out_dir, search_dirs);
    // PV: [2, 64, 2176] x [2, 2176, 128] (trans_b = false!)
    {
        const fs::path shape_dir = out_dir / "df2_pv_f32_Q8_K2176";
        auto try_pv = [&](bool eager) -> bool {
            clear_dumps(search_dirs);
            synGraphHandle g = nullptr; synRecipeHandle r = nullptr; std::vector<synSectionHandle> secs;
            auto cl = [&]() { if (r) (void)synRecipeDestroy(r); if (g) (void)synGraphDestroy(g); for (auto s : secs) (void)synSectionDestroy(s); };
            try {
                if (eager) syn_check(synGraphCreateEager(&g, synDeviceGaudi2), "e"); else syn_check(synGraphCreate(&g, synDeviceGaudi2), "g");
                synTensor ta = mk_t(g, secs, "A", {2, 64, 2176}, DType::BF16);
                synTensor tb = mk_t(g, secs, "B", {2, 2176, 128}, DType::BF16);
                synTensor tc = mk_t(g, secs, "C", {2, 64, 128}, DType::F32);
                synTensor ins[2] = {ta, tb};
                synGEMMParams gp(false, false);
                syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "batch_gemm", "df2_pv_f32_Q8_K2176", nullptr, nullptr), "n");
                syn_check(synGraphCompile(&r, g, "df2_pv_f32_Q8_K2176", nullptr), "c");
                const size_t nf = collect_dumps(search_dirs, shape_dir);
                cl();
                if (nf == 0) return false;
                auto tmpl = MmeTemplate::load_dir(shape_dir.string());
                std::printf("[%s] %-24s descs=%2zu sig=%2u mask=0x%x\n",
                            eager ? "eager" : "graph", "df2_pv_f32_Q8_K2176", tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
                return !tmpl.descs.empty();
            } catch (...) { cl(); return false; }
        };
        if (!try_pv(false) && !try_pv(true)) throw std::runtime_error("Failed df2_pv_f32_Q8_K2176");
    }
    for (uint64_t R : {1ull,2ull,3ull,4ull,5ull,6ull,7ull,8ull,16ull,32ull,64ull,128ull,256ull,512ull}) {
        dump_gemm("kv_proj_5L_R" + std::to_string(R), R, 2048, 2560, false, 1, DType::BF16, out_dir, search_dirs);
    }

    (void)synDestroy();
    fs::remove_all(stage_dir);
    return 0;
}
