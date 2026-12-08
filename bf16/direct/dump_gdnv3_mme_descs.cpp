// SPDX-License-Identifier: Apache-2.0
// 100% CPU-only MME descriptor dumper for Warroom GDN Prefill v3 (Fused C=128 & C=256 BF16/FP32 + R=1024/2048/4096 Projs)
// Outputs cleanly into `bf16/direct/mme_descs_gdnv3/` (zero pre-existing dirs touched!).
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;

namespace {
struct Spec {
    std::string name;
    bool is_bgemm;
    uint64_t B, M, K, N;
    bool ta, tb;
    DType in_dt, out_dt;
    uint32_t a_row_stride_elems = 0;
};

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

bool check_unsliced(const Spec& s, const MmeTemplate& tmpl) {
    if (tmpl.descs.empty()) return false;
    auto get32 = [](const MmeDesc& d, uint32_t off) { return d.words[(off - 8) / 4]; };
    auto get64 = [&](const MmeDesc& d, uint32_t off) { return uint64_t(get32(d, off)) | (uint64_t(get32(d, off+4)) << 32); };
    const uint64_t bA0 = get64(tmpl.descs[0], 0x18), bB0 = get64(tmpl.descs[0], 0x20), bC0 = get64(tmpl.descs[0], 0x10);
    for (const auto& d : tmpl.descs) {
        if (s.is_bgemm) {
            const uint32_t a_d0   = s.ta ? s.M : s.K;
            const uint32_t a_rows = s.ta ? s.K : s.M;
            const uint32_t a_s0   = s.a_row_stride_elems ? s.a_row_stride_elems : a_d0;
            if (get32(d, 0x40) != a_d0 || get32(d, 0x50) != s.B * a_rows * a_s0 ||
                get32(d, 0x98) != (s.tb ? s.K : s.N) || get32(d, 0xA8) != s.B*s.K*s.N ||
                get32(d, 0xF0) != s.N                || get32(d, 0x100) != s.B*s.M*s.N ||
                get64(d, 0x18) != bA0 || get64(d, 0x20) != bB0 || get64(d, 0x10) != bC0)
                return false;
        } else {
            if (get32(d, 0x40) != (s.ta ? s.M : s.K) || get32(d, 0x44) != s.M*s.K ||
                get32(d, 0x98) != (s.tb ? s.K : s.N) || get32(d, 0x9C) != s.K*s.N ||
                get32(d, 0xF0) != s.N                || get32(d, 0xF4) != s.M*s.N ||
                get64(d, 0x18) != bA0 || get64(d, 0x20) != bB0 || get64(d, 0x10) != bC0)
                return false;
        }
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_gdnv3");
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
    if (std::getenv("_GDNV3_DUMP_REEXEC") == nullptr) {
        set_env(); setenv("_GDNV3_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    }
    set_env();

    std::vector<Spec> specs = {
        // ---- GDN v3 Fused C=128 (N=4 @ R=512, N=8 @ R=1024, N=16 @ R=2048) ----
        {"gdnv3_c128_kqkt_bf16_f32_B64",    true,  64, 256, 128, 128, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c128_kqkt_bf16_f32_B128",   true, 128, 256, 128, 128, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c128_kqkt_bf16_f32_B256",   true, 256, 256, 128, 128, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c128_dbl64_f32_B128",       true, 128,  64,  64,  64, false, false, DType::F32,  DType::F32},
        {"gdnv3_c128_dbl64_f32_B256",       true, 256,  64,  64,  64, false, false, DType::F32,  DType::F32},
        {"gdnv3_c128_dbl64_f32_B512",       true, 512,  64,  64,  64, false, false, DType::F32,  DType::F32},
        {"gdnv3_c128_dbl64_bf16_f32_B128",  true, 128,  64,  64,  64, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_dbl64_bf16_f32_B256",  true, 256,  64,  64,  64, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_luw_bf16_bf16_B128",   true, 128, 128, 128, 256, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c128_luw_bf16_bf16_B256",   true, 256, 128, 128, 256, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c128_luw_bf16_f32_B128",    true, 128, 128, 128, 256, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_luw_bf16_f32_B256",    true, 256, 128, 128, 256, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_wqs_bf16_f32_B32",     true,  32, 256, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_wqs_bf16_bf16_B32",    true,  32, 256, 128, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c128_kqvn_bf16_f32_B32",    true,  32, 256, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c128_ws_bf16_bf16_B32",     true,  32, 128, 128, 128, false, false, DType::BF16, DType::BF16},

        // ---- GDN v3 Fused C=256 (N=4 @ R=1024, N=8 @ R=2048) ----
        {"gdnv3_c256_kqkt_bf16_f32_B64",    true,  64, 512, 128, 256, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c256_kqkt_bf16_f32_B128",   true, 128, 512, 128, 256, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c256_dbl128_f32_B128",      true, 128, 128, 128, 128, false, false, DType::F32,  DType::F32},
        {"gdnv3_c256_dbl128_f32_B256",      true, 256, 128, 128, 128, false, false, DType::F32,  DType::F32},
        {"gdnv3_c256_dbl128_bf16_f32_B128", true, 128, 128, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_dbl128_bf16_f32_B256", true, 256, 128, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_luw_bf16_bf16_B128",   true, 128, 256, 256, 256, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_luw_bf16_f32_B128",    true, 128, 256, 256, 256, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_lu_bf16_f32_B128",     true, 128, 256, 256, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_lu_bf16_bf16_B128",    true, 128, 256, 256, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_wqs_bf16_f32_B32",     true,  32, 512, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_wqs_bf16_bf16_B32",    true,  32, 512, 128, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_kqvn_bf16_f32_B32",    true,  32, 384, 256, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_ws_bf16_f32_B32",      true,  32, 256, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_kvn_bf16_f32_B32",     true,  32, 128, 256, 128, true,  false, DType::BF16, DType::F32},
        {"gdnv3_c256_qkv_bf16_f32_B32",     true,  32, 256, 256, 128, false, false, DType::BF16, DType::F32},

        // ---- GDN v3 C=256 N=2 (R=512 100% SRAM!) BF16->BF16 + F32 comparison descs ----
        {"gdnv3_c256_kkt_bf16_bf16_B32",    true,  32, 256, 128, 256, false, true,  DType::BF16, DType::BF16},
        {"gdnv3_c256_kkt_bf16_f32_B32",     true,  32, 256, 128, 256, false, true,  DType::BF16, DType::F32},
        {"gdnv3_c256_dbl32_bf16_bf16_B256", true, 256,  32,  32,  32, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_dbl64_bf16_bf16_B128", true, 128,  64,  64,  64, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_dbl128_bf16_bf16_B64", true,  64, 128, 128, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_dbl128_bf16_f32_B64",  true,  64, 128, 128, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_dbl128_f32_B64",       true,  64, 128, 128, 128, false, false, DType::F32,  DType::F32},
        {"gdnv3_c256_lu_bf16_bf16_B64",     true,  64, 256, 256, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_luw_bf16_bf16_B32",    true,  32, 256, 256, 256, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_luw_bf16_bf16_B64",    true,  64, 256, 256, 256, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_lu_bf16_f32_B64",      true,  64, 256, 256, 128, false, false, DType::BF16, DType::F32},
        {"gdnv3_c256_ws_bf16_bf16_B32",     true,  32, 256, 128, 128, false, false, DType::BF16, DType::BF16},
        {"gdnv3_c256_ws_strided256_bf16_bf16_B32", true, 32, 256, 128, 128, false, false, DType::BF16, DType::BF16, 256},
        {"gdnv3_c256_qkv_bf16_bf16_B32",    true,  32, 256, 256, 128, false, false, DType::BF16, DType::BF16},
        {"gemm_2048x12352_bf16_R512",       false,  1, 512, 2048, 12352, false, true, DType::BF16, DType::BF16},

        // ---- Large-Tile Fused GDN Projections & HC (R = 1024, 2048, 4096) ----
        {"gemm_2048x12352_bf16_R1024", false, 1, 1024, 2048, 12352, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x12352_bf16_R2048", false, 1, 2048, 2048, 12352, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x12352_bf16_R4096", false, 1, 4096, 2048, 12352, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x8192_bf16_R2048",  false, 1, 2048, 2048,  8192, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x8192_bf16_R4096",  false, 1, 4096, 2048,  8192, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x4096_bf16_R2048",  false, 1, 2048, 2048,  4096, false, true,  DType::BF16, DType::BF16},
        {"gemm_2048x4096_bf16_R4096",  false, 1, 4096, 2048,  4096, false, true,  DType::BF16, DType::BF16},
        {"gemm_4096x2048_bf16_R2048",  false, 1, 2048, 4096,  2048, false, true,  DType::BF16, DType::BF16},
        {"gemm_4096x2048_bf16_R4096",  false, 1, 4096, 4096,  2048, false, true,  DType::BF16, DType::BF16},
        {"gdn_ab_f32_R2048",           false, 1, 2048, 2048,    64, false, true,  DType::BF16, DType::F32},
        {"hc_down_bf16_R2048",         false, 1, 2048, 8192,   512, false, true,  DType::BF16, DType::BF16},
        {"hc_up_bf16_R2048",           false, 1, 2048,  512,  8192, false, true,  DType::BF16, DType::BF16},
        {"hc_inj_f32_R2048",           false, 1, 2048, 8192,     4, false, true,  DType::BF16, DType::F32},
    };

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
            synTensor ta, tb, tc;
            if (s.is_bgemm) {
                ta = mk_tensor(g, secs, "A", s.ta ? std::vector<uint64_t>{s.B, s.K, s.M} : std::vector<uint64_t>{s.B, s.M, s.K}, s.in_dt);
                if (s.a_row_stride_elems > 0) {
                    synTensorDeviceFullLayout lay{};
                    lay.deviceDataType = (s.in_dt == DType::BF16) ? syn_type_bf16 : syn_type_float;
                    const uint32_t eb = (s.in_dt == DType::BF16) ? 2u : 4u;
                    lay.strides[0] = eb;
                    lay.strides[1] = uint64_t(s.a_row_stride_elems) * eb;
                    lay.strides[2] = uint64_t(s.M) * lay.strides[1];
                    lay.strides[3] = uint64_t(s.B) * lay.strides[2];
                    lay.strides[4] = lay.strides[3];
                    syn_check(synTensorSetDeviceFullLayout(ta, &lay), "set_layout(A)");
                }
                tb = mk_tensor(g, secs, "B", s.tb ? std::vector<uint64_t>{s.B, s.N, s.K} : std::vector<uint64_t>{s.B, s.K, s.N}, s.in_dt);
                tc = mk_tensor(g, secs, "C", {s.B, s.M, s.N}, s.out_dt);
            } else {
                ta = mk_tensor(g, secs, "A", s.ta ? std::vector<uint64_t>{s.K, s.M} : std::vector<uint64_t>{s.M, s.K}, s.in_dt);
                tb = mk_tensor(g, secs, "B", s.tb ? std::vector<uint64_t>{s.N, s.K} : std::vector<uint64_t>{s.K, s.N}, s.in_dt);
                tc = mk_tensor(g, secs, "C", {s.M, s.N}, s.out_dt);
            }
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(s.ta, s.tb);
            syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), s.is_bgemm ? "batch_gemm" : "gemm", s.name.c_str(), nullptr, nullptr), "node");
            syn_check(synGraphCompile(&r, g, s.name.c_str(), nullptr), "compile");
            size_t nf = collect_dumps(search_dirs, out_dir / s.name);
            synRecipeDestroy(r); synGraphDestroy(g);
            for (auto sec : secs) synSectionDestroy(sec);
            if (nf > 0) {
                auto tmpl = MmeTemplate::load_dir((out_dir / s.name).string());
                if (check_unsliced(s, tmpl)) {
                    std::printf("[OK %-5s] %-34s descs=%2zu sig=%2u mask=0x%x\n",
                                eager ? "eager" : "graph", s.name.c_str(), tmpl.descs.size(), tmpl.signal_count, tmpl.engine_mask);
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) std::printf("[FAIL] %s\n", s.name.c_str());
    }
    synDestroy();
    std::error_code ec;
    fs::remove_all(stage_dir, ec);
    return 0;
}
