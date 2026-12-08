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
#include <unistd.h>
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

bool check_unsliced(uint64_t M, uint64_t K, uint64_t N, const MmeTemplate& tmpl) {
    if (tmpl.descs.empty()) return false;
    auto get32 = [](const MmeDesc& d, uint32_t off) -> uint32_t { return d.words[(off - 8) / 4]; };
    auto get64 = [&](const MmeDesc& d, uint32_t off) -> uint64_t {
        return uint64_t(get32(d, off)) | (uint64_t(get32(d, off + 4)) << 32);
    };
    const uint64_t bA0 = get64(tmpl.descs[0], 0x18), bB0 = get64(tmpl.descs[0], 0x20), bC0 = get64(tmpl.descs[0], 0x10);
    for (const auto& d : tmpl.descs) {
        if (get32(d, 0x40) != K || get32(d, 0x50) != M * K ||
            get32(d, 0x98) != K || get32(d, 0xA8) != K * N ||
            get32(d, 0xF0) != N || get32(d, 0x100) != M * N) return false;
        if (get64(d, 0x18) != bA0 || get64(d, 0x20) != bB0 || get64(d, 0x10) != bC0) return false;
    }
    return true;
}

void dump_one(const std::string& name, uint64_t M, uint64_t K, uint64_t N,
              const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
    const fs::path dst = out_dir / name;
    auto try_one = [&](bool eager) -> bool {
        clear_dumps(search_dirs);
        synGraphHandle g = nullptr; synRecipeHandle r = nullptr;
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
            synTensor ta = mk_t(g, secs, "A", {M, K}, DType::BF16);
            synTensor tb = mk_t(g, secs, "B", {N, K}, DType::BF16);
            synTensor tc = mk_t(g, secs, "C", {M, N}, DType::BF16);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(false, true);
            syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "gemm", name.c_str(), nullptr, nullptr), "node");
            syn_check(synGraphCompile(&r, g, name.c_str(), nullptr), "compile");
            const size_t nf = collect_dumps(search_dirs, dst);
            cl();
            if (nf == 0) return false;
            auto tmpl = MmeTemplate::load_dir(dst.string());
            if (!check_unsliced(M, K, N, tmpl)) return false;
            std::printf("[%s] %-18s [%4llu,%5llu]x[%4llu,%5llu]^T -> descs=%2zu sig=%2u mask=0x%x\n",
                        eager ? "eager" : "graph", name.c_str(),
                        (unsigned long long)M, (unsigned long long)K, (unsigned long long)N, (unsigned long long)K,
                        tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
            return true;
        } catch (...) { cl(); return false; }
    };
    if (!try_one(false) && !try_one(true)) throw std::runtime_error("Failed " + name);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_df2");
    const fs::path stage = out_dir / "_stage_2048";
    fs::create_directories(stage / "mme_debug");
    auto apply_env = [&]() {
        setenv("HABANA_VISIBLE_MODULES", "", 1);
        setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
        setenv("PRINT_MME_DESCRIPTORS", "1", 1);
        setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
        setenv("LOG_LEVEL_MME_STACK", "0", 1);
        setenv("HABANA_LOGS", stage.c_str(), 1);
        setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
        setenv("ENABLE_PIPELINE_MANAGEMENT", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
        setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
        if (!std::getenv("GC_KERNEL_PATH") && fs::is_regular_file("/usr/lib/habanalabs/libtpc_kernels.so"))
            setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
    };
    if (std::getenv("_DF2_2048_REEXEC") == nullptr) {
        apply_env(); setenv("_DF2_2048_REEXEC", "1", 1); execv("/proc/self/exe", argv);
    }
    apply_env();
    const std::vector<fs::path> search = {stage / "mme_debug", stage, fs::current_path() / "mme_debug"};
    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    dump_one("fc_R1024",         1024, 10240, 2048, out_dir, search);
    dump_one("fc_R2048",         2048, 10240, 2048, out_dir, search);
    dump_one("kv_proj_5L_R1024", 1024,  2048, 2560, out_dir, search);
    dump_one("kv_proj_5L_R2048", 2048,  2048, 2560, out_dir, search);

    (void)synDestroy();
    std::error_code ec;
    fs::remove_all(stage, ec);
    return 0;
}
