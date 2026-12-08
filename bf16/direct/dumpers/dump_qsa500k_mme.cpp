// SPDX-License-Identifier: Apache-2.0
// CPU-only offline MME descriptor dumper for Zero-HBM-Score Streaming SRAM QSA 500K (Prefill + Decode).
// Outputs cleanly into bf16/direct/mme_descs_qsa500k/.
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

static void dump_one(const std::string& name, uint64_t Q, uint64_t Nb, DType out_dt,
                     const fs::path& out_dir, const std::vector<fs::path>& sdirs) {
    const fs::path shape_dir = out_dir / name;
    if (fs::exists(shape_dir) && !fs::is_empty(shape_dir)) {
        auto tmpl = MmeTemplate::load_dir(shape_dir.string());
        std::printf("[skip ] %-34s descs=%2zu sig=%2u mask=0x%x\n",
                    name.c_str(), tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
        return;
    }
    for (auto& d : sdirs) if (fs::exists(d)) for (auto& e : fs::directory_iterator(d))
        if (e.is_regular_file() && e.path().filename().string().find("mme_descriptor_dump_") != std::string::npos) fs::remove(e.path());
    synGraphHandle g = nullptr; synRecipeHandle r = nullptr; std::vector<synSectionHandle> secs;
    syn_check(synGraphCreate(&g, synDeviceGaudi2), "g");
    synTensor ta = mk_t(g, secs, "A", {4 * Q, 128}, DType::BF16);
    synTensor tb = mk_t(g, secs, "B", {Nb,    128}, DType::BF16);
    synTensor tc = mk_t(g, secs, "C", {4 * Q, Nb},  out_dt);
    synTensor ins[2] = {ta, tb};
    synGEMMParams gp(false, true);
    syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "gemm", name.c_str(), nullptr, nullptr), "n");
    syn_check(synGraphCompile(&r, g, name.c_str(), nullptr), "c");
    if (fs::exists(shape_dir)) fs::remove_all(shape_dir);
    fs::create_directories(shape_dir);
    for (auto& d : sdirs) if (fs::exists(d)) for (auto& e : fs::directory_iterator(d))
        if (e.is_regular_file() && e.path().filename().string().find("mme_descriptor_dump_") != std::string::npos)
            fs::copy_file(e.path(), shape_dir / e.path().filename(), fs::copy_options::overwrite_existing);
    (void)synRecipeDestroy(r); (void)synGraphDestroy(g);
    for (auto s : secs) (void)synSectionDestroy(s);
    auto tmpl = MmeTemplate::load_dir(shape_dir.string());
    std::printf("[graph] %-34s descs=%2zu sig=%2u mask=0x%x\n",
                name.c_str(), tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_qsa500k");
    const fs::path stage_dir = out_dir / "_stage";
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
    if (!std::getenv("_QSA500K_REEXEC")) { env(); setenv("_QSA500K_REEXEC", "1", 1); execv("/proc/self/exe", argv); }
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

    // 1. Streaming SRAM Prefill tiles (F32 & BF16 outputs up to 32 MiB/tile -> double-buf <= 32 MiB!)
    struct Shape { uint64_t Q; uint64_t Nb; bool f32; bool bf16; };
    const std::vector<Shape> shapes = {
        // Prefill SRAM tiles (double-buffered <= 32 MiB, plus 32 MiB single-buf / larger A/B!)
        { 128,  2048, true,  true },
        { 128,  4096, true,  true },
        { 128,  8192, true,  true },
        { 256,  1024, true,  true },
        { 256,  2048, true,  true },
        { 256,  4096, true,  true },
        { 256,  8192, false, true },
        { 512,  1024, true,  true },
        { 512,  2048, true,  true },
        { 512,  4096, true,  true },
        { 512,  8192, false, true },
        {1024,  1024, true,  true },
        {1024,  2048, false, true },
        {1024,  4096, false, true },
        {2048,  1024, false, true },
        {2048,  2048, false, true },
        // Decode & Batched Decode streaming SRAM tiles (R=1..8 and B=1..64 up to Nb=131072!)
        {   1,  4096, true,  true },
        {   1,  8192, true,  true },
        {   1, 16384, true,  true },
        {   1, 32768, true,  true },
        {   4,  4096, true,  true },
        {   4,  8192, true,  true },
        {   4, 16384, true,  true },
        {   4, 32768, true,  true },
        {   8,  4096, true,  true },
        {   8,  8192, true,  true },
        {   8, 16384, true,  true },
        {   8, 32768, true,  true },
        {  16,  4096, true,  true },
        {  16,  8192, true,  true },
        {  16, 16384, true,  true },
        {  16, 32768, true,  true },
        {  32,  4096, true,  true },
        {  32,  8192, true,  true },
        {  32, 16384, true,  true },
        {  32, 32768, true,  true },
        {  48,  4096, true,  true },
        {  48,  8192, true,  true },
        {  48, 16384, true,  true },
        {  64,  4096, true,  true },
        {  64,  8192, true,  true },
        {  64, 16384, true,  true },
    };

    int count = 0;
    for (const auto& s : shapes) {
        if (s.f32) {
            dump_one("qsa_score_f32_Q" + std::to_string(s.Q) + "_Nb" + std::to_string(s.Nb), s.Q, s.Nb, DType::F32, out_dir, sdirs);
            ++count;
        }
        if (s.bf16) {
            dump_one("qsa_score_bf16_Q" + std::to_string(s.Q) + "_Nb" + std::to_string(s.Nb), s.Q, s.Nb, DType::BF16, out_dir, sdirs);
            ++count;
        }
    }
    std::printf("[DONE] %d QSA 500K MME templates ready in %s\n", count, out_dir.c_str());
    (void)synDestroy();
    fs::remove_all(stage_dir);
    return 0;
}
