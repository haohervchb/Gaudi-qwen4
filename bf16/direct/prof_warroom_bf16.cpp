// SPDX-License-Identifier: Apache-2.0
// Warroom Phase 1 Ground-Truth Prefill Stage-by-Stage Autopsy Profiler (Card 4, module_id=4, NUMA 1).
#include "qwen4_model.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace qwen4_direct;

namespace {

std::vector<int32_t> load_real_corpus(const std::string& path, uint32_t target_len) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open real corpus: " + path);
    ifs.seekg(0, std::ios::end);
    const size_t n = size_t(ifs.tellg()) / sizeof(int32_t);
    ifs.seekg(0, std::ios::beg);
    std::vector<int32_t> base(n);
    ifs.read(reinterpret_cast<char*>(base.data()), std::streamsize(n * sizeof(int32_t)));
    std::vector<int32_t> out;
    out.reserve(target_len);
    while (out.size() < target_len) {
        const size_t take = std::min<size_t>(base.size(), target_len - out.size());
        out.insert(out.end(), base.begin(), base.begin() + std::ptrdiff_t(take));
    }
    return out;
}

struct SmiSample {
    double avg_aip_pct = 0.0;
    double max_aip_pct = 0.0;
    double avg_watts   = 0.0;
    double max_watts   = 0.0;
    int    n_samples   = 0;
};

SmiSample sample_smi_while(const std::function<void()>& fn) {
    std::atomic<bool> stop{false};
    SmiSample res{};
    std::thread th([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            std::FILE* fp = ::popen("hl-smi --query-aip=bus_id,utilization.aip,power.draw --format=csv,noheader 2>/dev/null | grep cc:00", "r");
            if (fp) {
                char buf[256];
                if (std::fgets(buf, sizeof(buf), fp)) {
                    // format: 0000:cc:00.0, 88 %, 395 W
                    double aip = 0.0, w = 0.0;
                    const char* c1 = std::strchr(buf, ',');
                    if (c1) {
                        aip = std::atof(c1 + 1);
                        const char* c2 = std::strchr(c1 + 1, ',');
                        if (c2) w = std::atof(c2 + 1);
                        res.avg_aip_pct += aip;
                        res.avg_watts   += w;
                        if (aip > res.max_aip_pct) res.max_aip_pct = aip;
                        if (w   > res.max_watts)   res.max_watts   = w;
                        ++res.n_samples;
                    }
                }
                ::pclose(fp);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    });
    fn();
    stop.store(true, std::memory_order_relaxed);
    th.join();
    if (res.n_samples > 0) {
        res.avg_aip_pct /= double(res.n_samples);
        res.avg_watts   /= double(res.n_samples);
    }
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 4;
    uint32_t num_pages = 3072u;
    std::string corpus_path = qwen4_direct::bf16_path("direct/real_corpus_131k.i32.bin");
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
    std::vector<uint32_t> lengths = {8192u, 32768u, 131072u, 250000u};
    bool unprof_check = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--num-pages" && i + 1 < argc) num_pages = uint32_t(std::atoi(argv[++i]));
        else if (a == "--lens" && i + 1 < argc) {
            lengths.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) lengths.push_back(uint32_t(std::atoi(tok.c_str())));
        } else if (a == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (a == "--no-unprof") unprof_check = false;
    }

    assert_allowed_module_id(module_id);
    ModuleFileLock lk(module_id);

    ep4_direct::DeviceSession sess(scal_cfg, module_id, /*verbose=*/false);
    ep4_direct::DirectRuntime rt(sess.id());

    Qwen4ModelConfig cfg;
    cfg.module_id    = module_id;
    cfg.kv_cap       = 262144u;
    cfg.max_rope_pos = 524288u;
    cfg.max_verify_r = 8u;
    cfg.verbose      = true;

    Qwen4Model model(rt, cfg);
    auto pool = model.alloc_paged_kv_pool(/*max_slots=*/64u, num_pages, /*max_verify_k=*/4u);

    std::printf("\n=== WARROOM PHASE 1 AUTOPSY: LIVE prefill_slot(Qwen4PagedKvPool, QSA_V2 ON, RealCorpus) ===\n");
    std::printf("  QWEN4_MEGA_MAX=%s | num_pages=%u\n\n",
                std::getenv("QWEN4_MEGA_MAX") ? std::getenv("QWEN4_MEGA_MAX") : "default(16384)", num_pages);
    std::fflush(stdout);

    // Warmup all plans once (8192 + 32768 so QSA score & V2 plans are compiled/cached before profiling)
    {
        auto w = load_real_corpus(corpus_path, 32768u);
        int32_t nt = -1;
        model.prefill_slot(pool, 0u, w, nt);
        model.reset_slot(pool, 0u);
    }

    for (uint32_t T : lengths) {
        auto prompt = load_real_corpus(corpus_path, T);
        const double dT = double(T);

        // First measure TRUE unprofiled wall-clock + AIP% + Watts (zero split-chain overhead!)
        double unprof_ms = 0.0;
        int32_t nt_unprof = -1;
        SmiSample smi{};
        if (unprof_check) {
            model.set_profile(nullptr);
            model.reset_slot(pool, 0u);
            smi = sample_smi_while([&]() {
                auto tm = model.prefill_slot(pool, 0u, prompt, nt_unprof);
                unprof_ms = tm.total_ms;
            });
            model.reset_slot(pool, 0u);
        }

        // Second measure fine-grained per-stage breakdown
        Qwen4ProfileStats p{};
        model.set_profile(&p);
        int32_t nt_prof = -1;
        auto tm = model.prefill_slot(pool, 0u, prompt, nt_prof);
        model.set_profile(nullptr);
        model.reset_slot(pool, 0u);

        auto us = [&](double ms) { return ms * 1000.0 / dT; };
        const double moe_total = p.moe_poll_hist_ms + p.moe_cpu_bin_patch_ms + p.moe_wait_sh_ms + p.moe_exec_ms;
        const double pad_eff   = (p.total_moe_pad_rows > 0)
            ? (100.0 * double(p.total_moe_active_routes) / double(p.total_moe_pad_rows)) : 0.0;

        std::printf("------------------------------------------------------------------------------------------\n");
        std::printf("  T = %7u | TRUE unprof: %8.2f ms (%6.2f us/tok | %7.0f tok/s) | AIP=%.0f%%(max %.0f%%) %.0fW(max %.0fW) | next=%d\n",
                    T, unprof_ms, us(unprof_ms), dT * 1000.0 / std::max(unprof_ms, 1e-6),
                    smi.avg_aip_pct, smi.max_aip_pct, smi.avg_watts, smi.max_watts, nt_unprof);
        std::printf("              | PROF total : %8.2f ms (%6.2f us/tok | %7.0f tok/s) | next=%d\n",
                    tm.total_ms, us(tm.total_ms), dT * 1000.0 / std::max(tm.total_ms, 1e-6), nt_prof);
        std::printf("  %-34s %9s %9s %7s\n", "Stage", "ms", "us/tok", "%prof");
        auto row = [&](const char* name, double ms) {
            std::printf("  %-34s %9.2f %9.3f %6.1f%%\n", name, ms, us(ms), 100.0 * ms / std::max(p.total_ms, 1e-6));
        };
        row("host_prep (TOTAL)",             p.host_prep_ms);
        row("  |- embed + PLE lookup (CPU)", p.host_embed_ple_ms);
        row("  |- H2D upload + embed_proj",  p.host_h2d_embed_ms);
        row("PLE (L1)",                      p.ple_ms);
        row("GDN (30L TOTAL)",               p.partA_gdn_ms);
        row("  |- HC + in_proj0",            p.gdn_proj_conv_ms);
        row("  |- GDN v2 piped 1K tiles",    p.gdn_core_ms);
        row("  |- out_proj + inject epi",    p.gdn_out_ms);
        row("Attn (10L TOTAL)",              p.partA_attn_ms);
        row("  |- HC + QKV/Idx scatter",     p.attn_pre_ms);
        row("  |- kblk_paged_gather",        p.attn_kblk_gather_ms);
        row("  |- QSA_score MME + TopK V7",  p.attn_qsa_score_ms);
        row("  |- QSA_V2 CPU exposed",       p.attn_qsa_v2_cpu_exp_ms);
        row("  |- QSA_V2 GPU gather+MME",    p.attn_qsa_v2_gpu_ms);
        row("  |- o_proj + inject",          p.attn_out_ms);
        row("MoE (40L TOTAL)",               moe_total);
        row("  |- route + PCIe poll + hist", p.moe_poll_hist_ms);
        row("  |- CPU bin+patch+hts+upload", p.moe_cpu_bin_patch_ms);
        row("  |- wait remaining shared",    p.moe_wait_sh_ms);
        row("  |- GPU expert waves",         p.moe_waves_ms);
        row("  |- GPU fin_lo/hi + inject",   p.moe_fin_ms);
        row("x39_copy + final_hc",           p.x39_copy_ms);
        row("head (LM + argmax)",            p.head_ms);
        std::printf("  [MoE meta] bins=%llu (%.1f/L) | pad_rows=%llu active=%llu (fill=%.1f%%)\n",
                    (unsigned long long)p.total_moe_bins, double(p.total_moe_bins) / 40.0,
                    (unsigned long long)p.total_moe_pad_rows, (unsigned long long)p.total_moe_active_routes, pad_eff);
        std::printf("  [QSA meta] cpu_union_raw=%.2f ms | u_blks=%llu mme_tiles=%llu clust=%llu dense_fast=%llu\n",
                    p.attn_qsa_v2_cpu_union_ms, (unsigned long long)p.total_qsa_u_blocks,
                    (unsigned long long)p.total_qsa_mme_tiles, (unsigned long long)p.total_qsa_clustered,
                    (unsigned long long)p.total_qsa_dense_fast);
        std::fflush(stdout);
    }
    return 0;
}
