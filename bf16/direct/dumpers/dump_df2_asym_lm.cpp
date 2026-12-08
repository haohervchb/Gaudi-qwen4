#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include <synapse_api.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ep4_direct;
namespace fs = std::filesystem;

static synTensor mk_t(synGraphHandle g, std::vector<synSectionHandle>& secs, const char* nm,
                      const std::vector<uint64_t>& sh, DType dt) {
    synSectionHandle sec = nullptr;
    syn_check(synSectionCreate(&sec, 0, g), "sec");
    syn_check(synSectionSetPersistent(sec, true), "pers");
    secs.push_back(sec);
    synTensorDescriptor desc{};
    desc.m_dataType = (dt == DType::F32) ? syn_type_float : syn_type_bf16;
    desc.m_dims = unsigned(sh.size());
    desc.m_name = nm;
    for (size_t i = 0; i < sh.size(); ++i) desc.m_sizes[i] = sh[sh.size() - 1 - i];
    synTensor t = nullptr;
    syn_check(synTensorCreate(&t, &desc, sec, 0), "t");
    return t;
}
static void dump_lm(const std::string& name, uint64_t N, const fs::path& out_dir, const std::vector<fs::path>& sdirs) {
    const fs::path shape_dir = out_dir / name;
    for (auto& d : sdirs) if (fs::exists(d)) for (auto& e : fs::directory_iterator(d))
        if (e.is_regular_file() && e.path().filename().string().find("mme_descriptor_dump_") != std::string::npos) fs::remove(e.path());
    synGraphHandle g = nullptr; synRecipeHandle r = nullptr; std::vector<synSectionHandle> secs;
    syn_check(synGraphCreate(&g, synDeviceGaudi2), "g");
    synTensor ta = mk_t(g, secs, "A", {7, 2048}, DType::BF16);
    synTensor tb = mk_t(g, secs, "B", {N, 2048}, DType::BF16);
    synTensor tc = mk_t(g, secs, "C", {7, N},    DType::BF16);
    synTensor ins[2] = {ta, tb};
    synGEMMParams gp(false, true);
    syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "gemm", name.c_str(), nullptr, nullptr), "n");
    syn_check(synGraphCompile(&r, g, name.c_str(), nullptr), "c");
    if (fs::exists(shape_dir)) fs::remove_all(shape_dir);
    fs::create_directories(shape_dir);
    size_t nf = 0;
    for (auto& d : sdirs) if (fs::exists(d)) for (auto& e : fs::directory_iterator(d))
        if (e.is_regular_file() && e.path().filename().string().find("mme_descriptor_dump_") != std::string::npos) {
            fs::copy_file(e.path(), shape_dir / e.path().filename(), fs::copy_options::overwrite_existing);
            ++nf;
        }
    (void)synRecipeDestroy(r); (void)synGraphDestroy(g);
    for (auto s : secs) (void)synSectionDestroy(s);
    auto tmpl = MmeTemplate::load_dir(shape_dir.string());
    std::printf("[graph] %-20s N=%6llu descs=%2zu sig=%2u mask=0x%x (files=%zu)\n",
                name.c_str(), (unsigned long long)N, tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask, nf);
}
int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_df2");
    const fs::path stage_dir = out_dir / "_stage_asym";
    fs::create_directories(stage_dir / "mme_debug");
    auto env = [&]() {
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
        setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
    };
    if (!std::getenv("_ASYM_REEXEC")) { env(); setenv("_ASYM_REEXEC", "1", 1); execv("/proc/self/exe", argv); }
    env();
    if (chdir(stage_dir.c_str()) != 0) throw std::runtime_error("chdir");
    syn_check(synInitialize(), "init");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");
    const std::vector<fs::path> sdirs = {stage_dir / "mme_debug", stage_dir};
    dump_lm("lm_head_a0_R7", 215040, out_dir, sdirs);
    dump_lm("lm_head_a1_R7",  33280, out_dir, sdirs);
    (void)synDestroy();
    fs::remove_all(stage_dir);
    return 0;
}
