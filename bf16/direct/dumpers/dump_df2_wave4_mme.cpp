// SPDX-License-Identifier: Apache-2.0
// CPU-only MME Descriptor Dumper for Wave 4 Native C=64 DFlash2Drafter:
//   - 2D Layer GEMMs (kp, qo, kv_proj, gate_up, down) for all R needed by:
//       K=2 B=1..64 (R=2..128), K=3 B=1..32 (R=3..96), K=4 B=1..32 (R=4..128), K=6 B=1..16 (R=6..96)
//   - 2D Head GEMMs (sel_hp, lm_head_s8) for all Rd needed by above (up to Rd=96)
//   - 3D BGEMM Attention (bgemm_qk, bgemm_pv) for:
//       K=2 B=1..64, K=3 B=1..32, K=4 B=1..32, K=6 B=1..16, Ck in {512, 2176}
// Writes exclusively to `bf16/direct/mme_descs_df2_batch/` (skips already-valid dirs).
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <set>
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

bool check_const_bases(const MmeTemplate& tmpl, std::string& reason) {
    if (tmpl.descs.empty()) { reason = "empty"; return false; }
    auto get32 = [](const MmeDesc& d, uint32_t off) -> uint32_t { return d.words[(off - 8) / 4]; };
    auto get64 = [&](const MmeDesc& d, uint32_t off) -> uint64_t {
        return uint64_t(get32(d, off)) | (uint64_t(get32(d, off + 4)) << 32);
    };
    const uint64_t baseA0 = get64(tmpl.descs[0], 0x18);
    const uint64_t baseB0 = get64(tmpl.descs[0], 0x20);
    const uint64_t baseC0 = get64(tmpl.descs[0], 0x10);
    for (size_t i = 1; i < tmpl.descs.size(); ++i) {
        if (get64(tmpl.descs[i], 0x18) != baseA0 ||
            get64(tmpl.descs[i], 0x20) != baseB0 ||
            get64(tmpl.descs[i], 0x10) != baseC0) {
            reason = "varying baseAddr across descs (sliced)";
            return false;
        }
    }
    return true;
}

bool already_valid(const fs::path& shape_dir) {
    if (!fs::is_directory(shape_dir)) return false;
    try {
        auto tmpl = MmeTemplate::load_dir(shape_dir.string());
        std::string r;
        return check_const_bases(tmpl, r);
    } catch (...) {
        return false;
    }
}

bool dump_shape(const std::string& name, bool batched, uint64_t G, uint64_t M, uint64_t K, uint64_t N,
                bool trans_b, DType out_dt,
                const fs::path& out_dir, const std::vector<fs::path>& search_dirs,
                size_t& skipped_cnt) {
    const fs::path shape_dir = out_dir / name;
    if (already_valid(shape_dir)) {
        ++skipped_cnt;
        return true;
    }
    auto try_one = [&](bool eager, std::string& err) -> bool {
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
            const std::vector<uint64_t> sa = batched ? std::vector<uint64_t>{G, M, K} : std::vector<uint64_t>{M, K};
            const std::vector<uint64_t> sb = batched
                ? (trans_b ? std::vector<uint64_t>{G, N, K} : std::vector<uint64_t>{G, K, N})
                : (trans_b ? std::vector<uint64_t>{N, K} : std::vector<uint64_t>{K, N});
            const std::vector<uint64_t> sc = batched ? std::vector<uint64_t>{G, M, N} : std::vector<uint64_t>{M, N};
            synTensor ta = mk_t(g, secs, "A", sa, DType::BF16);
            synTensor tb = mk_t(g, secs, "B", sb, DType::BF16);
            synTensor tc = mk_t(g, secs, "C", sc, out_dt);
            synTensor ins[2] = {ta, tb};
            synGEMMParams gp(false, trans_b);
            syn_check(synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp),
                                    batched ? "batch_gemm" : "gemm", name.c_str(), nullptr, nullptr), "node");
            syn_check(synGraphCompile(&r, g, name.c_str(), nullptr), "compile");
            const size_t nf = collect_dumps(search_dirs, shape_dir);
            cl();
            if (nf == 0) { err = "no dumps"; return false; }
            auto tmpl = MmeTemplate::load_dir(shape_dir.string());
            if (!check_const_bases(tmpl, err)) return false;
            return true;
        } catch (const std::exception& e) {
            cl();
            err = e.what();
            return false;
        }
    };
    std::string e0, e1;
    if (try_one(false, e0) || try_one(true, e1)) return true;
    std::error_code ec;
    fs::remove_all(shape_dir, ec);
    std::printf("[FAIL ] %-28s graph=(%s) eager=(%s)\n", name.c_str(), e0.c_str(), e1.c_str());
    std::fflush(stdout);
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    const fs::path out_dir = qwen4_direct::bf16_path("direct/mme_descs_df2_batch");
    const fs::path stage_dir = out_dir / "_stage_wave4";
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
    if (std::getenv("_DF2_W4_DUMP_REEXEC") == nullptr) {
        apply_env();
        setenv("_DF2_W4_DUMP_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
    }
    apply_env();
    if (chdir(stage_dir.c_str()) != 0) throw std::runtime_error("chdir failed");

    const auto t0 = std::chrono::steady_clock::now();
    syn_check(synInitialize(), "synInitialize");
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    const std::vector<fs::path> search_dirs = {stage_dir / "mme_debug", stage_dir};
    size_t ok = 0, tot = 0, skipped = 0;

    // 1. 2D Layer GEMMs for all R needed by K=2(B=1..64), K=3(B=1..32), K=4(B=1..32), K=6(B=1..16)
    std::set<uint64_t> rs_set;
    for (uint64_t B = 1; B <= 64; ++B) rs_set.insert(B * 2);
    for (uint64_t B = 1; B <= 32; ++B) rs_set.insert(B * 3);
    for (uint64_t B = 1; B <= 32; ++B) rs_set.insert(B * 4);
    for (uint64_t B = 1; B <= 16; ++B) rs_set.insert(B * 6);
    for (uint64_t R : rs_set) {
        const std::string rs = "_R" + std::to_string(R);
        ++tot; if (dump_shape("kp" + rs,      false, 1, R, 2048, 512,   true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
        ++tot; if (dump_shape("qo" + rs,      false, 1, R, 2048, 2048,  true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
        ++tot; if (dump_shape("kv_proj" + rs, false, 1, R, 2048, 512,   true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
        ++tot; if (dump_shape("gate_up" + rs, false, 1, R, 2048, 12288, true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
        ++tot; if (dump_shape("down" + rs,    false, 1, R, 6144, 2048,  true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
    }

    // 2. 2D Head GEMMs for all Rd needed by above (up to Rd=96)
    std::set<uint64_t> rds;
    for (uint64_t B = 1; B <= 64; ++B) rds.insert(B * 1);
    for (uint64_t B = 1; B <= 32; ++B) rds.insert(B * 2);
    for (uint64_t B = 1; B <= 32; ++B) rds.insert(B * 3);
    for (uint64_t B = 1; B <= 16; ++B) rds.insert(B * 5);
    for (uint64_t Rd : rds) {
        const std::string rs = "_R" + std::to_string(Rd);
        ++tot; if (dump_shape("sel_hp" + rs,     false, 1, Rd, 2048, 256,   true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
        ++tot; if (dump_shape("lm_head_s8" + rs, false, 1, Rd, 2048, 31040, true, DType::BF16, out_dir, search_dirs, skipped)) ++ok;
    }

    // 3. 3D BGEMM Attention for K=2(1..64), K=3(1..32), K=4(1..32), K=6(1..16), Ck in {512, 2176}
    auto dump_bgemm_group = [&](uint64_t K_blk, uint64_t B_max) {
        const uint64_t Q = 8 * K_blk;
        for (uint64_t B = 1; B <= B_max; ++B) {
            const uint64_t G = 2 * B;
            for (uint64_t Ck : {512ull, 2176ull}) {
                const std::string suf = "_B" + std::to_string(B) + "_K" + std::to_string(K_blk) + "_C" + std::to_string(Ck);
                ++tot; if (dump_shape("bgemm_qk" + suf, true, G, Q, 128, Ck,  true,  DType::F32, out_dir, search_dirs, skipped)) ++ok;
                ++tot; if (dump_shape("bgemm_pv" + suf, true, G, Q, Ck,  128, false, DType::F32, out_dir, search_dirs, skipped)) ++ok;
            }
        }
    };
    dump_bgemm_group(2, 64);
    dump_bgemm_group(3, 32);
    dump_bgemm_group(4, 32);
    dump_bgemm_group(6, 16);

    (void)synDestroy();
    std::error_code ec;
    fs::remove_all(stage_dir, ec);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\nDone: %zu/%zu unsliced templates verified (%zu existing skipped, %zu newly dumped) in %.2f s\n",
                ok, tot, skipped, ok - skipped, secs);
    return (ok == tot) ? 0 : 1;
}
