// SPDX-License-Identifier: Apache-2.0
// 100% CPU-only Synapse MME descriptor dumper for Qwen4 QSA Prefill v2:
//   - BF16-output QK (`gqa_qk_bf16_Q{8,16,32,64,128,256,512}_K{256,512,1024,2048}`)
//   - F32-output PV (`gqa_pv_f32_Q{8,16,32,64,128,256,512}_K{256,512,1024,2048}`)
// Saves into bf16/direct/mme_descs_qsapf_v2/ (zero GPU touched!).
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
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
using namespace qwen4_direct;

namespace {
struct Spec { std::string name; uint64_t B, M, K, N; bool ta, tb; DType out_dt; };

synTensor mk_tensor(synGraphHandle g, std::vector<synSectionHandle>& secs, const std::string& nm,
                    const std::vector<uint64_t>& sh, DType dt) {
    synTensor t = nullptr;
    syn_check(synTensorHandleCreate(&t, g, DATA_TENSOR, nm.c_str()), "create");
    synTensorGeometry geo{}; geo.dims = uint32_t(sh.size());
    for (size_t d = 0; d < sh.size(); ++d) geo.sizes[d] = sh[sh.size() - 1 - d];
    syn_check(synTensorSetGeometry(t, &geo, synGeometrySizes), "geo");
    syn_check(synTensorSetDeviceDataType(t, sdk_type(dt)), "dt");
    synSectionHandle s = nullptr;
    syn_check(synSectionCreate(&s, 0, g), "sec");
    syn_check(synSectionSetPersistent(s, true), "pers");
    syn_check(synTensorAssignToSection(t, s, 0), "assign");
    secs.push_back(s);
    return t;
}

void clear_dumps(const std::vector<fs::path>& dirs) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.(txt|bin)$)");
    for (const auto& d : dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d))
            if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) fs::remove(e.path());
    }
}

size_t collect_dumps(const std::vector<fs::path>& dirs, const fs::path& dst) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    fs::create_directories(dst);
    for (const auto& e : fs::directory_iterator(dst))
        if (e.is_regular_file() && std::regex_search(e.path().filename().string(), re)) fs::remove(e.path());
    size_t moved = 0;
    for (const auto& d : dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (!e.is_regular_file()) continue;
            const std::string fn = e.path().filename().string();
            if (!std::regex_search(fn, re)) continue;
            fs::copy_file(e.path(), dst / fn, fs::copy_options::overwrite_existing);
            fs::remove(e.path());
            ++moved;
        }
        if (moved > 0) break;
    }
    return moved;
}

bool check_unsliced(const Spec& s, const MmeTemplate& tmpl, std::string& err) {
    if (tmpl.descs.empty()) { err = "empty"; return false; }
    auto get32 = [](const MmeDesc& d, uint32_t off) { return d.words[(off - 8) / 4]; };
    auto get64 = [&](const MmeDesc& d, uint32_t off) { return uint64_t(get32(d, off)) | (uint64_t(get32(d, off+4)) << 32); };
    const uint64_t bA0 = get64(tmpl.descs[0], 0x18), bB0 = get64(tmpl.descs[0], 0x20), bC0 = get64(tmpl.descs[0], 0x10);
    for (const auto& d : tmpl.descs) {
        if (get32(d, 0x40) != (s.ta ? s.M : s.K) || get32(d, 0x50) != s.B*s.M*s.K ||
            get32(d, 0x98) != (s.tb ? s.K : s.N) || get32(d, 0xA8) != s.B*s.K*s.N ||
            get32(d, 0xF0) != s.N                || get32(d, 0x100) != s.B*s.M*s.N ||
            get64(d, 0x18) != bA0 || get64(d, 0x20) != bB0 || get64(d, 0x10) != bC0) {
            err = "sliced or varying base"; return false;
        }
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_qsapf_v2");
    const fs::path stage_dir = out_dir / "_stage";
    fs::create_directories(stage_dir / "mme_debug");

    auto set_env = [&]() {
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
    };
    if (std::getenv("_QSAPFV2_DUMP_REEXEC") == nullptr) {
        set_env(); setenv("_QSAPFV2_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    }
    set_env();

    std::vector<Spec> specs;
    for (auto [Rq, Ck] : std::vector<std::pair<uint64_t, uint64_t>>{
            {8,   2048},
            {16,  2048},
            {32,  2048},
            {64,  1024}, {64,  2048},
            {128,  512}, {128, 1024}, {128, 2048},
            {256,  256}, {256,  512}, {256, 1024},
            {512,  256}, {512,  512}}) {
        const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
        specs.push_back({"gqa_qk_bf16" + tag, 2, 8*Rq, 256, Ck, false, true,  DType::BF16});
        specs.push_back({"gqa_pv_f32"  + tag, 2, 8*Rq, Ck, 256, false, false, DType::F32});
    }

    const std::vector<fs::path> search_dirs = {stage_dir / "mme_debug", stage_dir, fs::current_path() / "mme_debug"};
    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    for (const auto& s : specs) {
        bool ok = false;
        for (bool eager : {false, true}) {
            clear_dumps(search_dirs);
            synGraphHandle g = nullptr; synRecipeHandle r = nullptr;
            std::vector<synSectionHandle> secs;
            if (eager) syn_check(synGraphCreateEager(&g, synDeviceGaudi2), "create");
            else syn_check(synGraphCreate(&g, synDeviceGaudi2), "create");
            auto ta = mk_tensor(g, secs, "A", {s.B, s.M, s.K}, DType::BF16);
            auto tb = mk_tensor(g, secs, "B", s.tb ? std::vector<uint64_t>{s.B, s.N, s.K} : std::vector<uint64_t>{s.B, s.K, s.N}, DType::BF16);
            auto tc = mk_tensor(g, secs, "C", {s.B, s.M, s.N}, s.out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.ta, s.tb);
            syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "batch_gemm", s.name.c_str(), nullptr, nullptr), "node");
            syn_check(synGraphCompile(&r, g, s.name.c_str(), nullptr), "compile");
            size_t nf = collect_dumps(search_dirs, out_dir / s.name);
            synRecipeDestroy(r); synGraphDestroy(g);
            for (auto sec : secs) synSectionDestroy(sec);
            if (nf > 0) {
                auto tmpl = MmeTemplate::load_dir((out_dir / s.name).string());
                std::string err;
                if (check_unsliced(s, tmpl, err)) {
                    std::printf("[OK %-5s] %-24s descs=%2zu sig=%2u mask=0x%x\n",
                                eager ? "eager" : "graph", s.name.c_str(), tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            std::printf("[FAIL] %s\n", s.name.c_str());
            return 1;
        }
    }
    synDestroy();
    std::error_code ec;
    fs::remove_all(stage_dir, ec);
    return 0;
}
