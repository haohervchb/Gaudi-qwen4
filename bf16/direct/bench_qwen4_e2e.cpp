// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) Live End-to-End Speculative Decode + Quality + Long-Context Needle Recall Benchmark.
//
// Strictly runs on Gaudi2 module_id = 7 (NUMA 1 ONLY!) with assert_allowed_module_id + ModuleFileLock.
// Compares:
//   - NONE    (R=1 greedy)
//   - MTP     (K=2 & K=3 greedy, bit-exact check vs NONE)
//   - DFLASH2 (block_size=8 greedy, 100% token-for-token match check vs NONE!)
//   - DFLASH2 (T=1.0, top_p=0.95, top_k=20 lossless sampling with exact SparseDraftDist top-16!)
// Plus:
//   - Long-Context Needle-in-a-Haystack Recall at 16K, 32K, 64K, and 131K context lengths!
//   - Host-RAM Prefix Checkpoint Cache hit/miss speedup + exact parity check!
#include "qwen4_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace qwen4_direct;

namespace {

std::vector<int32_t> read_i32_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open prompt bin: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % static_cast<std::streamsize>(sizeof(int32_t))) != 0) {
        throw std::runtime_error("Invalid i32 bin size: " + path);
    }
    std::vector<int32_t> out(static_cast<size_t>(sz) / sizeof(int32_t));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed to read prompt bin: " + path);
    }
    return out;
}

struct WorkloadCase {
    std::string id;
    std::string label;
    std::string prompt_bin;
    uint32_t    max_new_tokens = 128u;
};

struct NeedleCase {
    std::string label;
    uint32_t    target_len = 0u;
    std::string prompt_bin;
    uint32_t    max_new_tokens = 48u;
};

struct RunRecord {
    std::string workload_id;
    std::string mode_label;
    uint32_t    prompt_tokens = 0u;
    uint32_t    gen_tokens = 0u;
    double      ttft_ms = 0.0;
    double      decode_ms = 0.0;
    double      tok_s = 0.0;
    double      ms_per_tok = 0.0;
    double      ms_per_round = 0.0;
    double      draft_ms_round = 0.0;
    double      df2_dev_ms_round = 0.0;
    double      verify_ms_round = 0.0;
    double      ver_prep_ms_round = 0.0;
    double      ver_bb_ms_round = 0.0;
    double      ver_hd_ms_round = 0.0;
    double      commit_ms_round = 0.0;
    double      sample_ms_round = 0.0;
    double      emit_ms_round = 0.0;
    double      overhead_ms_round = 0.0;
    double      avg_bins_per_layer = 0.0;
    double      mean_al = 1.0;
    double      acc_pct = 0.0;
    double      mean_aip = 0.0;
    double      peak_aip = 0.0;
    double      mean_w = 0.0;
    double      peak_w = 0.0;
    int         exact_vs_none = -1;  // -1 = N/A, 1 = YES, 0 = NO
    int         first_mismatch_idx = -1;
    std::vector<int32_t> tokens;
};

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o.push_back(static_cast<char>(c));
    }
    return o;
}

void write_results_json(const std::string& out_path,
                        const std::vector<RunRecord>& workloads,
                        const std::vector<RunRecord>& needles) {
    std::ofstream ofs(out_path);
    if (!ofs) throw std::runtime_error("Failed to open output JSON: " + out_path);

    auto dump_list = [&](const char* key, const std::vector<RunRecord>& list, bool comma) {
        ofs << "  \"" << key << "\": [\n";
        for (size_t i = 0; i < list.size(); ++i) {
            const auto& r = list[i];
            ofs << "    {\n"
                << "      \"workload_id\": \"" << json_escape(r.workload_id) << "\",\n"
                << "      \"mode_label\": \"" << json_escape(r.mode_label) << "\",\n"
                << "      \"prompt_tokens\": " << r.prompt_tokens << ",\n"
                << "      \"gen_tokens\": " << r.gen_tokens << ",\n"
                << "      \"ttft_ms\": " << std::fixed << std::setprecision(2) << r.ttft_ms << ",\n"
                << "      \"decode_ms\": " << std::fixed << std::setprecision(2) << r.decode_ms << ",\n"
                << "      \"tok_s\": " << std::fixed << std::setprecision(2) << r.tok_s << ",\n"
                << "      \"ms_per_tok\": " << std::fixed << std::setprecision(3) << r.ms_per_tok << ",\n"
                << "      \"ms_per_round\": " << std::fixed << std::setprecision(3) << r.ms_per_round << ",\n"
                << "      \"draft_ms_round\": " << std::fixed << std::setprecision(3) << r.draft_ms_round << ",\n"
                << "      \"df2_dev_ms_round\": " << std::fixed << std::setprecision(3) << r.df2_dev_ms_round << ",\n"
                << "      \"verify_ms_round\": " << std::fixed << std::setprecision(3) << r.verify_ms_round << ",\n"
                << "      \"commit_ms_round\": " << std::fixed << std::setprecision(3) << r.commit_ms_round << ",\n"
                << "      \"sample_ms_round\": " << std::fixed << std::setprecision(3) << r.sample_ms_round << ",\n"
                << "      \"overhead_ms_round\": " << std::fixed << std::setprecision(3) << (r.emit_ms_round + r.overhead_ms_round) << ",\n"
                << "      \"avg_bins_per_layer\": " << std::fixed << std::setprecision(2) << r.avg_bins_per_layer << ",\n"
                << "      \"mean_al\": " << std::fixed << std::setprecision(3) << r.mean_al << ",\n"
                << "      \"acc_pct\": " << std::fixed << std::setprecision(2) << r.acc_pct << ",\n"
                << "      \"mean_aip\": " << std::fixed << std::setprecision(1) << r.mean_aip << ",\n"
                << "      \"mean_w\": " << std::fixed << std::setprecision(1) << r.mean_w << ",\n"
                << "      \"exact_vs_none\": " << r.exact_vs_none << ",\n"
                << "      \"first_mismatch_idx\": " << r.first_mismatch_idx << ",\n"
                << "      \"tokens\": [";
            for (size_t j = 0; j < r.tokens.size(); ++j) {
                if (j > 0) ofs << ",";
                ofs << r.tokens[j];
            }
            ofs << "]\n    }" << (i + 1 < list.size() ? "," : "") << "\n";
        }
        ofs << "  ]" << (comma ? "," : "") << "\n";
    };

    ofs << "{\n";
    dump_list("workloads", workloads, true);
    dump_list("needles", needles, false);
    ofs << "}\n";
}

RunRecord make_record(const std::string& wid,
                      const std::string& mlabel,
                      const GenerateStats& st,
                      const std::vector<int32_t>& toks,
                      const std::vector<int32_t>* ref_toks) {
    RunRecord r{};
    r.workload_id   = wid;
    r.mode_label    = mlabel;
    r.prompt_tokens = st.prompt_tokens;
    r.gen_tokens    = st.completion_tokens;
    r.ttft_ms       = st.ttft_ms;
    r.decode_ms     = st.decode_ms;
    const uint32_t dec_toks = (st.completion_tokens > 1u) ? (st.completion_tokens - 1u) : 0u;
    r.tok_s         = (dec_toks > 0u && st.decode_ms > 0.1) ? (1000.0 * double(dec_toks) / st.decode_ms) : 0.0;
    r.ms_per_tok    = (dec_toks > 0u) ? (st.decode_ms / double(dec_toks)) : 0.0;
    const double nr = double(std::max<uint32_t>(1u, st.spec_steps));
    r.ms_per_round       = st.decode_ms / nr;
    r.draft_ms_round     = st.draft_ms  / nr;
    r.df2_dev_ms_round   = st.df2_device_ms / nr;
    r.verify_ms_round    = st.verify_ms / nr;
    r.ver_prep_ms_round  = st.verify_host_prep_ms / nr;
    r.ver_bb_ms_round    = st.verify_backbone_ms / nr;
    r.ver_hd_ms_round    = st.verify_head_ms / nr;
    r.commit_ms_round    = st.commit_ms / nr;
    r.sample_ms_round    = st.sample_ms / nr;
    r.emit_ms_round      = st.emit_ms / nr;
    r.overhead_ms_round  = st.overhead_ms / nr;
    r.avg_bins_per_layer = double(st.total_moe_bins) / (nr * double(Qwen4Dims::kNumLayers));
    r.mean_al            = st.mean_accept_len;
    r.acc_pct       = (st.spec_proposed > 0u) ? (100.0 * double(st.spec_accepted) / double(st.spec_proposed)) : 0.0;
    r.tokens        = toks;

    if (ref_toks != nullptr) {
        if (toks == *ref_toks) {
            r.exact_vs_none = 1;
            r.first_mismatch_idx = -1;
        } else {
            r.exact_vs_none = 0;
            const size_t n = std::min(toks.size(), ref_toks->size());
            int mm = static_cast<int>(n);
            for (size_t i = 0; i < n; ++i) {
                if (toks[i] != (*ref_toks)[i]) { mm = static_cast<int>(i); break; }
            }
            r.first_mismatch_idx = mm;
        }
    }
    return r;
}

// Lightweight background hl-smi 50ms telemetry sampler strictly pinned to Card 7 (0000:b4:00.0).
struct HwWindowStats {
    uint32_t samples  = 0u;
    double   mean_aip = 0.0;
    double   peak_aip = 0.0;
    double   mean_w   = 0.0;
    double   peak_w   = 0.0;
};

class HwTelemetrySampler {
public:
    explicit HwTelemetrySampler(int module_id, bool enabled) : mod_id_(module_id), enabled_(enabled) {
        if (!enabled_) return;
        const char* pci = (module_id == 7) ? "0000:b4:00.0" : "";
        if (*pci == '\0') { enabled_ = false; return; }

        int pipefd[2];
        if (::pipe(pipefd) != 0) { enabled_ = false; return; }

        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            enabled_ = false;
            return;
        }
        if (pid == 0) {
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
            ::execlp("hl-smi", "hl-smi",
                     "-i", pci,
                     "-Q", "module_id,utilization.aip,power.draw",
                     "-f", "csv,noheader,nounits",
                     "-l", "50ms",
                     static_cast<char*>(nullptr));
            ::_exit(127);
        }
        ::close(pipefd[1]);
        child_pid_ = pid;
        read_fd_   = pipefd[0];
        stop_.store(false, std::memory_order_relaxed);
        thr_ = std::thread([this]() { reader_loop(); });
    }

    ~HwTelemetrySampler() { stop(); }

    void stop() {
        if (!enabled_) return;
        stop_.store(true, std::memory_order_relaxed);
        if (child_pid_ > 0) {
            ::kill(child_pid_, SIGTERM);
            int st = 0;
            ::waitpid(child_pid_, &st, 0);
            child_pid_ = -1;
        }
        if (thr_.joinable()) thr_.join();
        if (read_fd_ >= 0) {
            ::close(read_fd_);
            read_fd_ = -1;
        }
        enabled_ = false;
    }

    bool enabled() const noexcept { return enabled_; }

    void reset_window() {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(mu_);
        cur_ = HwWindowStats{};
        sum_aip_ = 0.0;
        sum_w_   = 0.0;
    }

    HwWindowStats snapshot_and_reset() {
        HwWindowStats out{};
        if (!enabled_) return out;
        std::lock_guard<std::mutex> lk(mu_);
        out = cur_;
        if (out.samples > 0u) {
            out.mean_aip = sum_aip_ / double(out.samples);
            out.mean_w   = sum_w_   / double(out.samples);
        } else if (have_last_) {
            out.samples  = 1u;
            out.mean_aip = out.peak_aip = last_aip_;
            out.mean_w   = out.peak_w   = last_w_;
        }
        cur_ = HwWindowStats{};
        sum_aip_ = 0.0;
        sum_w_   = 0.0;
        return out;
    }

private:
    void reader_loop() {
        FILE* fp = ::fdopen(read_fd_, "r");
        if (!fp) return;
        char buf[256];
        while (!stop_.load(std::memory_order_relaxed) && std::fgets(buf, sizeof(buf), fp)) {
            int mid = -1;
            double aip = 0.0, pw = 0.0;
            if (std::sscanf(buf, "%d , %lf , %lf", &mid, &aip, &pw) == 3 && mid == mod_id_) {
                std::lock_guard<std::mutex> lk(mu_);
                cur_.samples++;
                sum_aip_ += aip;
                sum_w_   += pw;
                if (aip > cur_.peak_aip) cur_.peak_aip = aip;
                if (pw  > cur_.peak_w)   cur_.peak_w   = pw;
                last_aip_ = aip;
                last_w_   = pw;
                have_last_ = true;
            }
        }
        std::fclose(fp);
        read_fd_ = -1;
    }

    int mod_id_ = 7;
    bool enabled_ = false;
    pid_t child_pid_ = -1;
    int read_fd_ = -1;
    std::atomic<bool> stop_{false};
    std::thread thr_;
    std::mutex mu_;
    HwWindowStats cur_{};
    double sum_aip_ = 0.0;
    double sum_w_   = 0.0;
    double last_aip_ = 0.0;
    double last_w_   = 0.0;
    bool have_last_  = false;
};

struct TapCompareResult {
    uint32_t rows = 0u;
    uint32_t zero_rows_a = 0u;
    uint32_t zero_rows_b = 0u;
    uint32_t nan_count = 0u;
    double   max_abs_diff = 0.0;
    double   min_row_cos  = 1.0;
    double   mean_row_cos = 1.0;
    int      worst_row    = -1;
};

TapCompareResult compare_tap_bf16(const std::vector<uint16_t>& a,
                                  const std::vector<uint16_t>& b,
                                  uint32_t row_beg,
                                  uint32_t row_end) {
    TapCompareResult res{};
    constexpr size_t kCols = DFlash2Dims::kTapCatH;  // 10240
    if (row_end <= row_beg) return res;
    res.rows = row_end - row_beg;
    double cos_sum = 0.0;
    for (uint32_t r = row_beg; r < row_end; ++r) {
        const uint16_t* pa = a.data() + size_t(r) * kCols;
        const uint16_t* pb = b.data() + size_t(r) * kCols;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t c = 0; c < kCols; ++c) {
            const float fa = sampling_detail::bf16_to_f32(pa[c]);
            const float fb = sampling_detail::bf16_to_f32(pb[c]);
            if (!std::isfinite(fa) || !std::isfinite(fb)) { res.nan_count++; continue; }
            const double d = std::abs(double(fa) - double(fb));
            if (d > res.max_abs_diff) res.max_abs_diff = d;
            dot += double(fa) * double(fb);
            na  += double(fa) * double(fa);
            nb  += double(fb) * double(fb);
        }
        if (na == 0.0) res.zero_rows_a++;
        if (nb == 0.0) res.zero_rows_b++;
        const double cs = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        cos_sum += cs;
        if (cs < res.min_row_cos) {
            res.min_row_cos = cs;
            res.worst_row = int(r);
        }
    }
    res.mean_row_cos = cos_sum / double(res.rows);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 7;
    std::string prompts_dir = "/tmp/qwen4_e2e_prompts";
    std::string out_json    = "/tmp/qwen4_e2e_results.json";
    uint32_t max_new_tokens = 128u;
    bool run_workloads = true;
    bool run_needles   = true;
    bool run_pcache    = true;
    bool run_diag_df2  = false;
    bool run_stress    = false;
    bool run_audit_e2e = false;
    bool run_long_dec  = false;
    bool hw_stats      = false;
    uint32_t max_needle_ctx = 131072u;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--prompts-dir" && i + 1 < argc) prompts_dir = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--max-new-tokens" && i + 1 < argc) max_new_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--workloads-only") { run_workloads = true; run_needles = false; run_pcache = false; }
        else if (a == "--pcache-only") { run_workloads = false; run_needles = false; run_pcache = true; }
        else if (a == "--needle-only") { run_workloads = false; run_needles = true; run_pcache = false; }
        else if (a == "--diag-df2") { run_diag_df2 = true; run_workloads = false; run_needles = false; run_pcache = false; }
        else if (a == "--stress-test") { run_stress = true; run_diag_df2 = true; run_workloads = false; run_needles = false; run_pcache = false; }
        else if (a == "--audit-e2e") { run_audit_e2e = true; run_workloads = false; run_needles = false; run_pcache = false; }
        else if (a == "--interim-audit") {
            run_audit_e2e = true;
            run_workloads = true;
            run_pcache    = true;
            run_long_dec  = true;
            run_needles   = true;
            hw_stats      = true;
        }
        else if (a == "--hw-stats") { hw_stats = true; }
        else if (a == "--max-needle" && i + 1 < argc) max_needle_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-pcache") run_pcache = false;
    }

    // Strict Card 7 isolation guard!
    if (module_id != 7) {
        std::fprintf(stderr, "FATAL: bench_qwen4_e2e MUST run strictly on module_id=7 (got %d)\n", module_id);
        return 2;
    }
    assert_allowed_module_id(module_id);

    try {
        std::printf("==================================================================================\n");
        std::printf("  Qwen4-35B-A3B (BF16) 1-Card Live E2E Speculative & Long-Context Benchmark\n");
        std::printf("  Card: module_id=%d (NUMA %d) | max_new_tokens=%u\n", module_id, module_to_numa(module_id), max_new_tokens);
        std::printf("==================================================================================\n");
        std::fflush(stdout);

        Qwen4EngineConfig ecfg;
        ecfg.module_id = module_id;
        ecfg.model_cfg.kv_cap = 131072u;
        ecfg.model_cfg.max_rope_pos = 131072u;
        ecfg.model_cfg.max_verify_r = 8u;
        ecfg.default_spec_mode = SpecMode::DFLASH2;
        ecfg.load_dflash2 = true;
        ecfg.enable_prefix_cache = true;
        ecfg.warm_buckets = true;
        ecfg.verbose = true;

        Qwen4Engine engine(ecfg);
        HwTelemetrySampler hw_sampler(module_id, hw_stats);
        const std::vector<int32_t> kStopIds = {248046, 248044};  // <|im_end|>, <|endoftext|>

        std::vector<RunRecord> workload_records;
        std::vector<RunRecord> needle_records;

        // =========================================================================
        // 0A. DFlash2 Tap-A Alignment & ForceDirect vs ForceSplit Diagnostic (--diag-df2)
        // =========================================================================
        if (run_diag_df2) {
            std::printf("\n--- [DIAG DFLASH2] Tap-A Mega-Batch vs Chunk-64 Parity & ForceDirect vs ForceSplit ---\n");
            for (const char* tag : {"stress_1k", "stress_6k"}) {
                const std::string ppath = prompts_dir + "/" + tag + ".i32.bin";
                if (!std::filesystem::exists(ppath)) {
                    std::printf("  [%s] SKIPPED (missing %s)\n", tag, ppath.c_str());
                    continue;
                }
                const auto pids = read_i32_bin(ppath);
                const uint32_t T = static_cast<uint32_t>(pids.size());
                uint32_t mega_len = 0u;
                if (T > Qwen4Engine::kDf2PrefillTapCap) {
                    mega_len = ((T - DFlash2Dims::kSlidingWin) / Qwen4Engine::kDf2PrefillTapCap) * Qwen4Engine::kDf2PrefillTapCap;
                    if (T - mega_len > Qwen4Engine::kDf2PrefillTapCap) {
                        mega_len = ((T - DFlash2Dims::kSlidingWin) / 512u) * 512u;
                    }
                }
                const uint32_t tap_len = T - mega_len;
                const uint32_t mega_in_tap = (tap_len >= 64u) ? tap_len : 0u;

                auto capture_tap = [&](bool disable_mega) -> std::vector<uint16_t> {
                    if (disable_mega) ::setenv("QWEN4_NO_MEGA_PREFILL", "1", 1);
                    else ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    // Poison tap buffer first so any unwritten rows show up immediately!
                    std::vector<uint16_t> poison(size_t(tap_len) * DFlash2Dims::kTapCatH, 0x0000u);
                    engine.runtime().upload_sync(poison.data(), engine.df2_prefill_tap_addr(),
                                                 poison.size() * sizeof(uint16_t));
                    GenerateOptions gopt{};
                    gopt.max_tokens = 1u;  // Prefill only — stops before decode touches anything!
                    gopt.spec_mode  = SpecMode::DFLASH2;
                    gopt.use_prefix_cache = false;
                    gopt.sampling.temperature = 0.0f;
                    std::vector<int32_t> out1;
                    engine.generate(pids, gopt, out1);
                    std::vector<uint16_t> host_tap(size_t(tap_len) * DFlash2Dims::kTapCatH);
                    engine.runtime().download_sync(engine.df2_prefill_tap_addr(), host_tap.data(),
                                                   host_tap.size() * sizeof(uint16_t));
                    ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    return host_tap;
                };

                const auto tap_mega  = capture_tap(false);
                const auto tap_chunk = capture_tap(true);
                const auto cmp_mega_part  = compare_tap_bf16(tap_mega, tap_chunk, 0u, mega_in_tap);
                const auto cmp_chunk_part = compare_tap_bf16(tap_mega, tap_chunk, mega_in_tap, tap_len);

                std::printf("  [%s T=%u | mega_prefix=%u, tap_len=%u (mega_rows=0..%u, chunk_rows=%u..%u)]\n",
                            tag, T, mega_len, tap_len,
                            mega_in_tap ? (mega_in_tap - 1u) : 0u, mega_in_tap, tap_len - 1u);
                std::printf("    Tap-A Mega-part  [0..%u): min_cos=%.6f mean_cos=%.6f max_diff=%.4f zero=(%u,%u) nan=%u worst_row=%d\n",
                            mega_in_tap, cmp_mega_part.min_row_cos, cmp_mega_part.mean_row_cos,
                            cmp_mega_part.max_abs_diff, cmp_mega_part.zero_rows_a, cmp_mega_part.zero_rows_b,
                            cmp_mega_part.nan_count, cmp_mega_part.worst_row);
                std::printf("    Tap-A Chunk-part [%u..%u): min_cos=%.6f mean_cos=%.6f max_diff=%.4f zero=(%u,%u) nan=%u worst_row=%d\n",
                            mega_in_tap, tap_len, cmp_chunk_part.min_row_cos, cmp_chunk_part.mean_row_cos,
                            cmp_chunk_part.max_abs_diff, cmp_chunk_part.zero_rows_a, cmp_chunk_part.zero_rows_b,
                            cmp_chunk_part.nan_count, cmp_chunk_part.worst_row);

                // Ground-truth R=1 token-by-token Tap-A check on first 200 tokens of stress_1k!
                if (std::string(tag) == "stress_1k") {
                    constexpr uint32_t kN = 200u;
                    std::vector<uint16_t> tap_r1(size_t(kN) * DFlash2Dims::kTapCatH, 0u);
                    engine.model().reset_seq(engine.seq_state());
                    Qwen4DFlashHook h1{};
                    h1.enabled = true;
                    h1.row_major_10240 = true;
                    h1.tap_dev_addr = engine.df2_verify_tap_addr();
                    h1.tap_max_tokens = 1u;
                    engine.model().set_dflash_hook(h1);
                    for (uint32_t i = 0; i < kN; ++i) {
                        int32_t nxt = -1;
                        engine.model().decode_step(engine.seq_state(), pids[i], nxt, nullptr);
                        engine.runtime().download_sync(
                            engine.df2_verify_tap_addr(),
                            tap_r1.data() + size_t(i) * DFlash2Dims::kTapCatH,
                            size_t(DFlash2Dims::kTapCatH) * sizeof(uint16_t));
                    }
                    Qwen4DFlashHook hoff{};
                    engine.model().set_dflash_hook(hoff);

                    const auto c_mega_r1  = compare_tap_bf16(tap_mega,  tap_r1, 0u, kN);
                    const auto c_chunk_r1 = compare_tap_bf16(tap_chunk, tap_r1, 0u, kN);
                    std::printf("    [GROUND TRUTH R=1 rows 0..%u]\n", kN - 1u);
                    std::printf("      Mega  vs R=1 : min_cos=%.6f mean_cos=%.6f max_diff=%.4f worst_row=%d\n",
                                c_mega_r1.min_row_cos, c_mega_r1.mean_row_cos, c_mega_r1.max_abs_diff, c_mega_r1.worst_row);
                    std::printf("      Chunk vs R=1 : min_cos=%.6f mean_cos=%.6f max_diff=%.4f worst_row=%d\n",
                                c_chunk_r1.min_row_cos, c_chunk_r1.mean_row_cos, c_chunk_r1.max_abs_diff, c_chunk_r1.worst_row);
                    // Per-tap-layer check on worst_row!
                    const uint32_t wr = (c_mega_r1.min_row_cos < c_chunk_r1.min_row_cos)
                        ? uint32_t(std::max(0, c_mega_r1.worst_row))
                        : uint32_t(std::max(0, c_chunk_r1.worst_row));
                    for (uint32_t ti = 0; ti < 5u; ++ti) {
                        auto sub_cos = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y) {
                            double d = 0, nx = 0, ny = 0, md = 0;
                            const size_t base = size_t(wr) * DFlash2Dims::kTapCatH + size_t(ti) * 2048u;
                            for (size_t c = 0; c < 2048u; ++c) {
                                float fx = sampling_detail::bf16_to_f32(x[base + c]);
                                float fy = sampling_detail::bf16_to_f32(y[base + c]);
                                d += double(fx) * fy; nx += double(fx) * fx; ny += double(fy) * fy;
                                md = std::max(md, std::abs(double(fx) - double(fy)));
                            }
                            return std::pair<double, double>{(nx > 0 && ny > 0) ? d / (std::sqrt(nx) * std::sqrt(ny)) : 0.0, md};
                        };
                        auto [cm, dm] = sub_cos(tap_mega, tap_r1);
                        auto [cc, dc] = sub_cos(tap_chunk, tap_r1);
                        std::printf("      row=%u tap_L%u: Mega_vs_R1(cos=%.5f max=%.3f) | Chunk_vs_R1(cos=%.5f max=%.3f)\n",
                                    wr, 20u + 4u * ti, cm, dm, cc, dc);
                    }
                    // Bisect exact first diverging GDN layer in [0..19] for BOTH Mega and Chunk vs R=1!
                    for (const auto& grp : std::vector<std::array<uint32_t, 5>>{{0, 1, 2, 4, 5}, {6, 8, 9, 10, 12}, {13, 14, 16, 17, 18}}) {
                        auto cap_grp = [&](bool no_mega) {
                            if (no_mega) ::setenv("QWEN4_NO_MEGA_PREFILL", "1", 1);
                            else ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                            engine.model().reset_seq(engine.seq_state());
                            Qwen4DFlashHook hg{};
                            hg.enabled = true;
                            hg.row_major_10240 = true;
                            hg.tap_layers = grp;
                            hg.tap_dev_addr = engine.df2_prefill_tap_addr();
                            hg.tap_max_tokens = 512u;
                            engine.model().set_dflash_hook(hg);
                            std::vector<int32_t> p512(pids.begin(), pids.begin() + 512);
                            int32_t nt = -1;
                            engine.model().prefill(engine.seq_state(), p512, nt, nullptr, false);
                            Qwen4DFlashHook off{};
                            engine.model().set_dflash_hook(off);
                            std::vector<uint16_t> out_t(size_t(kN) * DFlash2Dims::kTapCatH);
                            engine.runtime().download_sync(engine.df2_prefill_tap_addr(), out_t.data(), out_t.size() * 2);
                            ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                            return out_t;
                        };
                        auto gm = cap_grp(false);
                        auto gc = cap_grp(true);
                        // Also capture R=1 for this group on rows 0..kN-1
                        std::vector<uint16_t> gr1(size_t(kN) * DFlash2Dims::kTapCatH);
                        engine.model().reset_seq(engine.seq_state());
                        Qwen4DFlashHook h1g{};
                        h1g.enabled = true; h1g.row_major_10240 = true; h1g.tap_layers = grp;
                        h1g.tap_dev_addr = engine.df2_verify_tap_addr(); h1g.tap_max_tokens = 1u;
                        engine.model().set_dflash_hook(h1g);
                        for (uint32_t i = 0; i < kN; ++i) {
                            int32_t nt = -1;
                            engine.model().decode_step(engine.seq_state(), pids[i], nt, nullptr);
                            engine.runtime().download_sync(engine.df2_verify_tap_addr(),
                                                           gr1.data() + size_t(i) * DFlash2Dims::kTapCatH,
                                                           size_t(DFlash2Dims::kTapCatH) * 2);
                        }
                        Qwen4DFlashHook off{};
                        engine.model().set_dflash_hook(off);
                        for (uint32_t ti = 0; ti < 5u; ++ti) {
                            auto layer_min_cos = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y) {
                                double minc = 1.0, maxd = 0.0; int wrow = -1;
                                for (uint32_t r = 0; r < kN; ++r) {
                                    double d = 0, nx = 0, ny = 0;
                                    const size_t base = size_t(r) * DFlash2Dims::kTapCatH + size_t(ti) * 2048u;
                                    for (size_t c = 0; c < 2048u; ++c) {
                                        float fx = sampling_detail::bf16_to_f32(x[base + c]);
                                        float fy = sampling_detail::bf16_to_f32(y[base + c]);
                                        d += double(fx) * fy; nx += double(fx) * fx; ny += double(fy) * fy;
                                        maxd = std::max(maxd, std::abs(double(fx) - double(fy)));
                                    }
                                    double cs = (nx > 0 && ny > 0) ? d / (std::sqrt(nx) * std::sqrt(ny)) : 0.0;
                                    if (cs < minc) { minc = cs; wrow = int(r); }
                                }
                                return std::tuple<double, double, int>{minc, maxd, wrow};
                            };
                            auto [cm, dm, wm] = layer_min_cos(gm, gr1);
                            auto [cc, dc, wc] = layer_min_cos(gc, gr1);
                            std::printf("      [BISECT L%02u] Mega_vs_R1(min_cos=%.5f max=%.3f wrow=%d) | Chunk_vs_R1(min_cos=%.5f max=%.3f wrow=%d)\n",
                                        grp[ti], cm, dm, wm, cc, dc, wc);
                        }
                    }
                    std::fflush(stdout);
                }

                // Compare AL & exactness across: (1) Mega+Split, (2) NoMega+Split, (3) Mega+ForceDirect!
                auto run_cfg = [&](const char* lbl, bool no_mega, DFlash2AttnMode am) {
                    if (no_mega) ::setenv("QWEN4_NO_MEGA_PREFILL", "1", 1);
                    else ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    engine.drafter()->set_attn_mode(am);
                    GenerateOptions gopt{};
                    gopt.max_tokens = max_new_tokens;
                    gopt.spec_mode  = SpecMode::DFLASH2;
                    gopt.stop_ids   = kStopIds;
                    gopt.use_prefix_cache = false;
                    gopt.sampling.temperature = 0.0f;
                    std::vector<int32_t> out;
                    const auto st = engine.generate(pids, gopt, out);
                    const double dec_tps = (st.completion_tokens > 1u && st.decode_ms > 0.1)
                        ? (1000.0 * double(st.completion_tokens - 1u) / st.decode_ms) : 0.0;
                    const double nr = double(std::max<uint32_t>(1u, st.spec_steps));
                    std::printf("    %-20s | TTFT=%7.1f ms | dec=%6.1f tok/s | AL=%4.2f | drf=%4.2f ver=%5.2f cmt=%4.2f\n",
                                lbl, st.ttft_ms, dec_tps, st.mean_accept_len,
                                st.draft_ms / nr, st.verify_ms / nr, st.commit_ms / nr);
                    ::unsetenv("QWEN4_NO_MEGA_PREFILL");
                    return out;
                };
                const auto o_ms = run_cfg("Mega + ForceSplit",  false, DFlash2AttnMode::ForceSplit);
                const auto o_ns = run_cfg("NoMega + ForceSplit", true,  DFlash2AttnMode::ForceSplit);
                const auto o_md = run_cfg("Mega + ForceDirect", false, DFlash2AttnMode::ForceDirect);
                engine.drafter()->set_attn_mode(DFlash2AttnMode::Auto);
                std::printf("    Exact token match: MegaSplit==NoMegaSplit:%s  MegaSplit==MegaDirect:%s\n",
                            (o_ms == o_ns) ? "YES" : "NO", (o_ms == o_md) ? "YES" : "NO");
                std::fflush(stdout);
            }
        }

        // =========================================================================
        // 0B. Multi-Length Stress Sweep (33..41K) with Live HW AIP Util (%) & Power (W)
        // =========================================================================
        if (run_stress) {
            const std::vector<std::pair<std::string, std::string>> scases = {
                {"stress_33",  prompts_dir + "/stress_33.i32.bin"},
                {"stress_127", prompts_dir + "/stress_127.i32.bin"},
                {"stress_1k",  prompts_dir + "/stress_1k.i32.bin"},
                {"stress_4k",  prompts_dir + "/stress_4k.i32.bin"},
                {"stress_6k",  prompts_dir + "/stress_6k.i32.bin"},
                {"stress_16k", prompts_dir + "/stress_16k.i32.bin"},
                {"stress_41k", prompts_dir + "/stress_41k.i32.bin"},
            };

            std::printf("\n--- [STRESS SWEEP + LIVE CARD 7 TELEMETRY] DFlash2 Greedy (max_new=%u, cold) ---\n", max_new_tokens);
            std::printf("  %-11s | %6s | %8s | %8s | %11s | %11s | %7s | %5s | %6s | %5s | %6s | %11s | %11s\n",
                        "Prompt", "Toks", "TTFT ms", "PF tok/s", "PF AIP(m/p)", "PF W(m/p)",
                        "Dec t/s", "AL", "ms/rnd", "drf", "ver", "Dec AIP(m/p)", "Dec W(m/p)");
            std::printf("  %s\n", std::string(134, '-').c_str());
            std::fflush(stdout);

            for (const auto& [label, path] : scases) {
                if (!std::filesystem::exists(path)) {
                    std::printf("  %-11s | SKIPPED (missing %s)\n", label.c_str(), path.c_str());
                    continue;
                }
                const auto pids = read_i32_bin(path);
                GenerateOptions gopt{};
                gopt.max_tokens = max_new_tokens;
                gopt.spec_mode  = SpecMode::DFLASH2;
                gopt.stop_ids   = kStopIds;
                gopt.use_prefix_cache = false;
                gopt.sampling.temperature = 0.0f;

                HwWindowStats pf_hw{}, dec_hw{};
                bool first_cb = true;
                hw_sampler.reset_window();
                std::vector<int32_t> out;
                const auto st = engine.generate(pids, gopt, out, [&](std::span<const int32_t>, uint32_t, float) {
                    if (first_cb) {
                        pf_hw = hw_sampler.snapshot_and_reset();
                        first_cb = false;
                    }
                });
                dec_hw = hw_sampler.snapshot_and_reset();

                auto rec = make_record(label, "DFlash2 greedy", st, out, nullptr);
                workload_records.push_back(rec);
                const double pf_tps = (st.ttft_ms > 0.1) ? (1000.0 * double(st.prompt_tokens) / st.ttft_ms) : 0.0;
                char pf_aip_s[24], pf_w_s[24], dec_aip_s[24], dec_w_s[24];
                std::snprintf(pf_aip_s,  sizeof(pf_aip_s),  "%4.0f/%3.0f%%", pf_hw.mean_aip,  pf_hw.peak_aip);
                std::snprintf(pf_w_s,    sizeof(pf_w_s),    "%4.0f/%3.0fW", pf_hw.mean_w,    pf_hw.peak_w);
                std::snprintf(dec_aip_s, sizeof(dec_aip_s), "%4.0f/%3.0f%%", dec_hw.mean_aip, dec_hw.peak_aip);
                std::snprintf(dec_w_s,   sizeof(dec_w_s),   "%4.0f/%3.0fW", dec_hw.mean_w,   dec_hw.peak_w);

                std::printf("  %-11s | %6u | %8.1f | %8.1f | %11s | %11s | %7.1f | %5.2f | %6.2f | %5.2f | %6.2f | %11s | %11s\n",
                            label.c_str(), st.prompt_tokens, st.ttft_ms, pf_tps,
                            pf_aip_s, pf_w_s,
                            rec.tok_s, rec.mean_al, rec.ms_per_round, rec.draft_ms_round, rec.verify_ms_round,
                            dec_aip_s, dec_w_s);
                std::fflush(stdout);
            }
        }

        // =========================================================================
        // 0C. E2E Glue, Hook/Transpose & Lazy-Commit GDN v2 Audit (--audit-e2e)
        // =========================================================================
        if (run_audit_e2e) {
            std::printf("\n==================================================================================\n");
            std::printf("  [AUDIT A] verify_step(R=8) Hook/Transpose/MoE-Bins & DFlash2 Micro-Attribution\n");
            std::printf("==================================================================================\n");

            auto run_verify_micro = [&](const char* ctx_tag,
                                        const std::vector<int32_t>& seed_prompt,
                                        const std::vector<int32_t>& real_cand8) {
                auto& model = engine.model();
                auto& seq   = engine.seq_state();
                const std::vector<int32_t> syn_cand8 = {100, 200, 300, 400, 500, 600, 700, 800};

                auto bench_cfg = [&](const char* name, bool save_rb, bool df_en, bool row_maj,
                                     const std::vector<int32_t>& c8, bool run_prof) {
                    model.reset_seq(seq);
                    Qwen4DFlashHook off{};
                    model.set_dflash_hook(off);
                    int32_t dummy = -1;
                    model.prefill(seq, seed_prompt, dummy, nullptr, false);

                    Qwen4DFlashHook hk{};
                    hk.enabled = df_en;
                    hk.row_major_10240 = row_maj;
                    hk.tap_dev_addr = engine.df2_verify_tap_addr();
                    hk.tap_max_tokens = 8u;
                    model.set_dflash_hook(hk);

                    std::vector<int32_t> outs;
                    // 2 warmup rounds
                    for (int w = 0; w < 2; ++w) {
                        model.verify_step(seq, c8, outs, save_rb, nullptr);
                        if (save_rb) model.commit_verify(seq, 5u);
                    }

                    constexpr int kN = 10;
                    double sum_ver = 0.0, sum_prep = 0.0, sum_bb = 0.0, sum_hd = 0.0, sum_cmt = 0.0;
                    uint64_t sum_bins = 0ull;
                    for (int it = 0; it < kN; ++it) {
                        const auto t0 = std::chrono::steady_clock::now();
                        const auto tm = model.verify_step(seq, c8, outs, save_rb, nullptr);
                        sum_ver  += engine_detail::elapsed_ms(t0);
                        sum_prep += tm.host_prep_ms;
                        sum_bb   += tm.backbone_ms;
                        sum_hd   += tm.head_ms;
                        sum_bins += tm.total_moe_bins;
                        if (save_rb) {
                            const auto tc0 = std::chrono::steady_clock::now();
                            // Vary accepted len across {3,5,7,4,6,8,2,5,3,6} to exercise all commit_verify paths!
                            static constexpr uint32_t kAccSeq[10] = {3, 5, 7, 4, 6, 8, 2, 5, 3, 6};
                            model.commit_verify(seq, kAccSeq[it]);
                            sum_cmt += engine_detail::elapsed_ms(tc0);
                        }
                    }

                    std::printf("  [%-5s] %-36s | ver=%6.3f ms (prep=%5.3f bb=%6.3f hd=%5.3f) | cmt=%5.3f | bins/L=%5.2f\n",
                                ctx_tag, name,
                                sum_ver / kN, sum_prep / kN, sum_bb / kN, sum_hd / kN,
                                sum_cmt / kN, double(sum_bins) / (double(kN) * 40.0));

                    if (run_prof) {
                        Qwen4ProfileStats ps{};
                        model.set_profile(&ps);
                        constexpr int kP = 4;
                        for (int it = 0; it < kP; ++it) {
                            model.verify_step(seq, c8, outs, save_rb, nullptr);
                            if (save_rb) model.commit_verify(seq, 5u);
                        }
                        model.set_profile(nullptr);
                        const double d = double(std::max<uint64_t>(1ull, ps.n_calls));
                        std::printf("          [PROF unchained] tot=%.3f | prep=%.3f ple=%.3f gdn=%.3f attn=%.3f moe_rd=%.3f moe_ex=%.3f x39_cp=%.3f hd=%.3f | bins/L=%.2f\n",
                                    ps.total_ms / d, ps.host_prep_ms / d, ps.ple_ms / d,
                                    ps.partA_gdn_ms / d, ps.partA_attn_ms / d,
                                    ps.moe_read_patch_ms / d, ps.moe_exec_ms / d,
                                    ps.x39_copy_ms / d, ps.head_ms / d,
                                    double(ps.total_moe_bins) / (d * 40.0));
                    }
                    model.set_dflash_hook(off);
                    std::fflush(stdout);
                };

                bench_cfg("1. raw R=8 (rb=0, df=OFF, syn)",       false, false, false, syn_cand8,  true);
                bench_cfg("2. R=8 + lazy-v2 (rb=1, df=OFF, syn)", true,  false, false, syn_cand8,  false);
                bench_cfg("3. R=8 + df planar (rb=1, rm=0, syn)", true,  true,  false, syn_cand8,  false);
                bench_cfg("4. R=8 + df rowmaj (rb=1, rm=1, syn)", true,  true,  true,  syn_cand8,  true);
                bench_cfg("5. R=8 + df rowmaj (rb=1, rm=1, real)",true,  true,  true,  real_cand8, false);
            };

            const auto p_short = read_i32_bin(prompts_dir + "/prose_off.i32.bin");
            const auto p_math  = read_i32_bin(prompts_dir + "/math_gsm8k.i32.bin");
            std::vector<int32_t> real_c8(p_math.begin() + 16, p_math.begin() + 24);
            run_verify_micro("short", p_short, real_c8);

            if (std::filesystem::exists(prompts_dir + "/stress_16k.i32.bin")) {
                const auto p_16k = read_i32_bin(prompts_dir + "/stress_16k.i32.bin");
                run_verify_micro("16K", p_16k, real_c8);
            }

            // Raw DFlash2Drafter timing at ctx = 64, 512, 2048
            std::printf("\n  [DFlash2Drafter Raw Micro-Timing] draft_block & fused ingest_and_draft(5):\n");
            for (int ctx_n : {64, 512, 2048}) {
                auto* df2 = engine.drafter();
                df2->reset();
                df2->ingest_context(engine.df2_prefill_tap_addr(), 0, ctx_n);
                int32_t d7[7]{};
                DFlash2DraftStats ds{};
                // warmup
                df2->draft_block(100, ctx_n, d7, 0.0f, 1.0f, nullptr, nullptr);
                df2->ingest_and_draft(engine.df2_verify_tap_addr(), ctx_n, 5, 100, d7, 0.0f, 1.0f, nullptr, nullptr);
                double db_tot = 0.0, db_dev = 0.0, db_dl = 0.0, db_sel = 0.0;
                double id_tot = 0.0, id_dev = 0.0, id_dl = 0.0, id_sel = 0.0;
                constexpr int kN = 10;
                for (int i = 0; i < kN; ++i) {
                    ds = DFlash2DraftStats{};
                    df2->draft_block(100 + i, ctx_n, d7, 0.0f, 1.0f, nullptr, &ds);
                    db_tot += ds.total_ms; db_dev += ds.device_ms; db_dl += ds.download_us; db_sel += ds.selector_us;
                }
                for (int i = 0; i < kN; ++i) {
                    ds = DFlash2DraftStats{};
                    df2->ingest_and_draft(engine.df2_verify_tap_addr(), ctx_n, 5, 100 + i, d7, 0.0f, 1.0f, nullptr, &ds);
                    id_tot += ds.total_ms; id_dev += ds.device_ms; id_dl += ds.download_us; id_sel += ds.selector_us;
                }
                std::printf("    ctx=%4d | draft_block=%6.3f ms (dev=%6.3f dl=%4.1fus sel=%4.1fus) | ingest_and_draft(5)=%6.3f ms (dev=%6.3f dl=%4.1fus sel=%4.1fus)\n",
                            ctx_n,
                            db_tot / kN, db_dev / kN, db_dl / kN, db_sel / kN,
                            id_tot / kN, id_dev / kN, id_dl / kN, id_sel / kN);
            }
            std::fflush(stdout);

            // =========================================================================
            // [AUDIT B] Lazy-Commit gdn_decode_v2 Multi-Turn & Transition Parity Tests!
            // =========================================================================
            std::printf("\n==================================================================================\n");
            std::printf("  [AUDIT B] Lazy-Commit gdn_decode_v2 Multi-Turn & R=8->R=1 Transition Parity\n");
            std::printf("==================================================================================\n");
            {
                auto& model = engine.model();
                auto& seq   = engine.seq_state();
                const auto p1 = read_i32_bin(prompts_dir + "/prose_off.i32.bin");
                // Turn 2 suffix: 20 tokens taken from math_gsm8k
                const std::vector<int32_t> t2_suffix(p_math.begin() + 14, p_math.begin() + 34);

                // 1) Run Turn 1 with DFlash2 (32 tokens) -> leaves pending_a > 0 in g_seq_gdn_v2!
                GenerateOptions g1{};
                g1.max_tokens = 32u;
                g1.spec_mode  = SpecMode::DFLASH2;
                g1.use_prefix_cache = false;
                g1.sampling.temperature = 0.0f;
                std::vector<int32_t> t1_out;
                const auto st1 = engine.generate(p1, g1, t1_out);

                // NOTE: seq.seq_len has committed (p1.size() + t1_out.size() - 1) tokens because
                // the final bonus token `t1_out.back()` was NOT yet fed back into seq_!
                // So exact token history committed in seq_ right now is: p1 + t1_out[0 .. t1_out.size()-2]
                // followed by feeding [t1_out.back(), t2_suffix...] via model.prefill(seq_, ...)!
                const uint32_t committed_t1_gen = seq.seq_len - uint32_t(p1.size());
                std::vector<int32_t> t2_feed;
                t2_feed.reserve(1u + t2_suffix.size());
                for (uint32_t i = committed_t1_gen; i < t1_out.size(); ++i) t2_feed.push_back(t1_out[i]);
                t2_feed.insert(t2_feed.end(), t2_suffix.begin(), t2_suffix.end());

                // Continue Turn 2 directly on SAME seq_ (NO reset_seq -> triggers lazy-commit flush in prefill()!)
                int32_t t2_first_cont = -1;
                model.prefill(seq, t2_feed, t2_first_cont, nullptr, false);
                std::vector<int32_t> t2_cont_toks;
                t2_cont_toks.push_back(t2_first_cont);
                int32_t cur_tok = t2_first_cont;
                for (int s = 1; s < 24; ++s) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur_tok, nxt, nullptr);
                    t2_cont_toks.push_back(nxt);
                    cur_tok = nxt;
                }

                // Now run fresh COLD baseline: reset_seq + prefill(p1 + t1_out + t2_suffix) + 24 R=1 steps!
                std::vector<int32_t> full_prompt = p1;
                full_prompt.insert(full_prompt.end(), t1_out.begin(), t1_out.end());
                full_prompt.insert(full_prompt.end(), t2_suffix.begin(), t2_suffix.end());
                model.reset_seq(seq);
                int32_t t2_first_cold = -1;
                model.prefill(seq, full_prompt, t2_first_cold, nullptr, false);
                std::vector<int32_t> t2_cold_toks;
                t2_cold_toks.push_back(t2_first_cold);
                cur_tok = t2_first_cold;
                for (int s = 1; s < 24; ++s) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur_tok, nxt, nullptr);
                    t2_cold_toks.push_back(nxt);
                    cur_tok = nxt;
                }

                int mm_mt = -1;
                for (size_t i = 0; i < t2_cont_toks.size(); ++i) {
                    if (t2_cont_toks[i] != t2_cold_toks[i]) { mm_mt = int(i); break; }
                }
                std::printf("  [Multi-Turn Lazy-Commit Flush] Turn1(DF2, gen=%u, steps=%u, seq=%u) -> prefill(Turn2) -> 24 toks vs Cold: %s (first_mm=%d)\n",
                            st1.completion_tokens, st1.spec_steps, uint32_t(p1.size()) + committed_t1_gen,
                            (mm_mt < 0) ? "PASS (24/24 BIT-EXACT)" : "DIFF", mm_mt);

                // 2) Test Direct DFlash2 (pending_a > 0) -> R=1 decode_step transition (NO prefill, NO reset_seq!)
                std::vector<int32_t> t1b_out;
                engine.generate(p1, g1, t1b_out);
                const uint32_t comm_b = seq.seq_len - uint32_t(p1.size());
                // Feed remaining bonus token(s) via decode_step(R=1) to trigger flush_pending_gdn_v2 inside verify_step(R=1)!
                std::vector<int32_t> trans_toks;
                cur_tok = t1b_out[comm_b];  // bonus token not yet committed
                for (int s = 0; s < 16; ++s) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur_tok, nxt, nullptr);
                    trans_toks.push_back(nxt);
                    cur_tok = nxt;
                }
                // Cold reference: reset_seq + prefill(p1 + t1b_out[0..comm_b]) + 15 decode_steps
                std::vector<int32_t> cold_p = p1;
                cold_p.insert(cold_p.end(), t1b_out.begin(), t1b_out.begin() + comm_b + 1u);
                model.reset_seq(seq);
                int32_t c_nxt = -1;
                model.prefill(seq, cold_p, c_nxt, nullptr, false);
                std::vector<int32_t> cold_trans;
                cold_trans.push_back(c_nxt);
                cur_tok = c_nxt;
                for (int s = 1; s < 16; ++s) {
                    int32_t nxt = -1;
                    model.decode_step(seq, cur_tok, nxt, nullptr);
                    cold_trans.push_back(nxt);
                    cur_tok = nxt;
                }
                int mm_tr = -1;
                for (size_t i = 0; i < trans_toks.size(); ++i) {
                    if (trans_toks[i] != cold_trans[i]) { mm_tr = int(i); break; }
                }
                std::printf("  [DF2 -> R=1 Lazy Flush]        Turn1(DF2) -> immediate 16x decode_step(R=1) vs Cold: %s (first_mm=%d)\n",
                            (mm_tr < 0) ? "PASS (16/16 BIT-EXACT)" : "DIFF", mm_tr);
                std::fflush(stdout);
            }
        }

        // =========================================================================
        // 1. Live Speculative Workloads: NONE vs MTP (K=2,3) vs DFlash2 (Greedy & T=1.0)
        // =========================================================================
        if (run_workloads) {
            const std::vector<WorkloadCase> cases = {
                {"prose_think", "Prose/Peano (Thinking=high)", prompts_dir + "/prose_think.i32.bin", max_new_tokens},
                {"prose_off",   "Prose/Peano (Thinking=off)",  prompts_dir + "/prose_off.i32.bin",   max_new_tokens},
                {"math_gsm8k",  "Math/GSM8K (Thinking=high)",  prompts_dir + "/math_gsm8k.i32.bin",  max_new_tokens},
                {"python_code", "Python/Dijkstra (Code)",      prompts_dir + "/python_code.i32.bin", max_new_tokens},
                {"json_edit",   "JSON Edit/Structured Copy",   prompts_dir + "/json_edit.i32.bin",   max_new_tokens},
            };

            // Short warm-up pass (eliminates first-run JIT/cache cold effects on timing)
            {
                const auto wp = read_i32_bin(cases[0].prompt_bin);
                std::vector<int32_t> dummy_out;
                GenerateOptions wopt{};
                wopt.max_tokens = 16u;
                wopt.spec_mode = SpecMode::DFLASH2;
                wopt.use_prefix_cache = false;
                wopt.sampling.temperature = 0.0f;
                engine.generate(wp, wopt, dummy_out);
                wopt.spec_mode = SpecMode::MTP;
                wopt.mtp_k = 3u;
                engine.generate(wp, wopt, dummy_out);
            }

            std::printf("\n--- [E2E WORKLOADS] NONE vs MTP (K=2, K=3) vs DFlash2 (Greedy & T=1.0) ---\n");
            std::printf("  %-26s | %-15s | %4s | %7s | %5s | %6s | %5s | %6s | %5s | %5s | %5s | %5s | %9s | %5s\n",
                        "Workload", "Mode", "Gen", "Tok/s", "AL", "ms/rnd", "drf", "ver", "cmt", "ovh", "bins", "Exact", "AIP / W", "M=D");
            std::printf("  %s\n", std::string(143, '-').c_str());
            std::fflush(stdout);

            bool all_greedy_exact = true;
            bool all_spec_self_exact = true;

            for (const auto& wc : cases) {
                const auto prompt_ids = read_i32_bin(wc.prompt_bin);
                std::vector<int32_t> ref_tokens;
                std::vector<int32_t> mtp2_tokens;

                auto run_one = [&](const char* mlabel, SpecMode sm, uint32_t mtp_k,
                                   float temp, float top_p, int top_k, bool check_exact) {
                    GenerateOptions gopt{};
                    gopt.max_tokens = wc.max_new_tokens;
                    gopt.spec_mode  = sm;
                    gopt.mtp_k      = mtp_k;
                    gopt.stop_ids   = kStopIds;
                    gopt.use_prefix_cache = false;
                    gopt.sampling.temperature = temp;
                    gopt.sampling.top_p       = top_p;
                    gopt.sampling.top_k       = top_k;
                    gopt.sampling.seed        = 20261204ull;

                    HwWindowStats dec_hw{};
                    bool first_cb = true;
                    hw_sampler.reset_window();
                    std::vector<int32_t> out;
                    auto st = engine.generate(prompt_ids, gopt, out, [&](std::span<const int32_t>, uint32_t, float) {
                        if (first_cb) {
                            (void)hw_sampler.snapshot_and_reset();
                            first_cb = false;
                        }
                    });
                    dec_hw = hw_sampler.snapshot_and_reset();

                    if (sm == SpecMode::NONE && temp <= 0.0f) ref_tokens = out;
                    if (sm == SpecMode::MTP && mtp_k == 2u && temp <= 0.0f) mtp2_tokens = out;

                    auto rec = make_record(wc.id, mlabel, st, out, check_exact ? &ref_tokens : nullptr);
                    rec.mean_aip = dec_hw.mean_aip;
                    rec.peak_aip = dec_hw.peak_aip;
                    rec.mean_w   = dec_hw.mean_w;
                    rec.peak_w   = dec_hw.peak_w;
                    workload_records.push_back(rec);

                    const char* ex_str = (rec.exact_vs_none < 0) ? "  -  "
                                       : (rec.exact_vs_none == 1 ? " YES " : " NO! ");
                    if (rec.exact_vs_none == 0) all_greedy_exact = false;

                    const char* md_str = "  -  ";
                    if (check_exact && !mtp2_tokens.empty()) {
                        const bool eq = (out == mtp2_tokens);
                        md_str = eq ? " YES " : " NO! ";
                        if (!eq) all_spec_self_exact = false;
                    }

                    char hw_s[16] = "   -     ";
                    if (hw_stats) {
                        std::snprintf(hw_s, sizeof(hw_s), "%3.0f%%/%3.0fW", dec_hw.mean_aip, dec_hw.mean_w);
                    }

                    std::printf("  %-26s | %-15s | %4u | %7.1f | %5.2f | %6.2f | %5.2f | %6.2f | %5.2f | %5.2f | %5.1f | %s | %9s | %s\n",
                                wc.label.c_str(),
                                mlabel,
                                rec.gen_tokens,
                                rec.tok_s,
                                rec.mean_al,
                                rec.ms_per_round,
                                rec.draft_ms_round,
                                rec.verify_ms_round,
                                rec.commit_ms_round + rec.sample_ms_round,
                                rec.emit_ms_round + rec.overhead_ms_round,
                                rec.avg_bins_per_layer,
                                ex_str,
                                hw_s,
                                md_str);
                    if (rec.exact_vs_none == 0) {
                        std::printf("    [MISMATCH vs R=1] %s (%s): first mismatch at idx=%d (got=%d vs ref=%d, len=%zu vs %zu)\n",
                                    wc.id.c_str(), mlabel, rec.first_mismatch_idx,
                                    (rec.first_mismatch_idx < int(out.size()) ? out[size_t(rec.first_mismatch_idx)] : -1),
                                    (rec.first_mismatch_idx < int(ref_tokens.size()) ? ref_tokens[size_t(rec.first_mismatch_idx)] : -1),
                                    out.size(), ref_tokens.size());
                    }
                    std::fflush(stdout);
                };

                run_one("NONE (R=1)",       SpecMode::NONE,    1u, 0.0f, 1.0f,  0,  false);
                run_one("MTP K=2 greedy",   SpecMode::MTP,     2u, 0.0f, 1.0f,  0,  true);
                run_one("MTP K=3 greedy",   SpecMode::MTP,     3u, 0.0f, 1.0f,  0,  true);
                run_one("DFlash2 greedy",   SpecMode::DFLASH2, 3u, 0.0f, 1.0f,  0,  true);
                run_one("DFlash2 T=1.0",    SpecMode::DFLASH2, 3u, 1.0f, 0.95f, 20, false);
                std::printf("  %s\n", std::string(143, '-').c_str());
                std::fflush(stdout);
            }

            std::printf("  [GREEDY EXACTNESS SUMMARY] vs NONE(R=1): %s | MTP2==MTP3==DFlash2: %s\n",
                        all_greedy_exact ? "PASS (100% EXACT)" : "DIFF (see above)",
                        all_spec_self_exact ? "PASS (100% EXACT)" : "FAIL!");
            std::fflush(stdout);
        }

        // =========================================================================
        // 2. Host-RAM Prefix Checkpoint Cache Speedup & Exact Parity Check (4K System Prompt)
        // =========================================================================
        if (run_pcache && std::filesystem::exists(prompts_dir + "/pcache_q1.i32.bin") &&
            std::filesystem::exists(prompts_dir + "/pcache_q2.i32.bin")) {
            std::printf("\n--- [PREFIX CACHE BENCHMARK] Repeated 4K System Prompt + Different User Query ---\n");
            const auto q1 = read_i32_bin(prompts_dir + "/pcache_q1.i32.bin");
            const auto q2 = read_i32_bin(prompts_dir + "/pcache_q2.i32.bin");

            // Cold baseline for Q2 (prefix cache disabled)
            engine.clear_prefix_cache();
            GenerateOptions gopt{};
            gopt.max_tokens = 64u;
            gopt.spec_mode  = SpecMode::DFLASH2;
            gopt.stop_ids   = kStopIds;
            gopt.sampling.temperature = 0.0f;

            std::vector<int32_t> q2_cold_out, q1_out, q2_warm_out;
            gopt.use_prefix_cache = false;
            const auto st_q2_cold = engine.generate(q2, gopt, q2_cold_out);

            // Populate cache with Q1 (4K system prompt + query 1; runs 64 tokens DFlash2 leaving pending_a > 0!)
            engine.clear_prefix_cache();
            gopt.use_prefix_cache = true;
            const auto st_q1 = engine.generate(q1, gopt, q1_out);
            const size_t q1_entries = engine.prefix_cache_entries();
            const uint64_t q1_bytes = engine.prefix_cache_bytes();

            // Now run Q2 (same 4K system prompt + query 2) -> instant cache HIT (verifies lazy-commit isolation too!)
            const auto st_q2_warm = engine.generate(q2, gopt, q2_warm_out);
            const bool pcache_exact = (q2_cold_out == q2_warm_out);
            int pcache_mm = -1;
            if (!pcache_exact) {
                const size_t n = std::min(q2_cold_out.size(), q2_warm_out.size());
                pcache_mm = int(n);
                for (size_t i = 0; i < n; ++i) {
                    if (q2_cold_out[i] != q2_warm_out[i]) { pcache_mm = int(i); break; }
                }
            }
            const double ttft_speedup = st_q2_cold.ttft_ms / std::max(0.1, st_q2_warm.ttft_ms);

            std::printf("  Q1 (miss, populate): prompt=%u, cached=%u, TTFT=%.1f ms (save=%.1f ms) | cache_entries=%zu (%.1f MiB)\n",
                        st_q1.prompt_tokens, st_q1.cached_tokens, st_q1.ttft_ms, st_q1.cache_save_ms,
                        q1_entries, double(q1_bytes) / double(1ull << 20));
            std::printf("  Q2 (cold, no cache): prompt=%u, cached=%u, TTFT=%.1f ms\n",
                        st_q2_cold.prompt_tokens, st_q2_cold.cached_tokens, st_q2_cold.ttft_ms);
            std::printf("  Q2 (HIT, restored) : prompt=%u, cached=%u, TTFT=%.1f ms (restore=%.1f ms, save=%.1f ms) -> %.1fx TTFT speedup | exact=%s (first_mm=%d)\n",
                        st_q2_warm.prompt_tokens, st_q2_warm.cached_tokens, st_q2_warm.ttft_ms,
                        st_q2_warm.cache_restore_ms, st_q2_warm.cache_save_ms, ttft_speedup,
                        pcache_exact ? "YES" : "NO", pcache_mm);
            if (!pcache_exact) {
                workload_records.push_back(make_record("pcache_q2_cold", "DFlash2 cold", st_q2_cold, q2_cold_out, nullptr));
                workload_records.push_back(make_record("pcache_q2_warm", "DFlash2 HIT",  st_q2_warm, q2_warm_out, &q2_cold_out));
            }
            std::fflush(stdout);
            engine.clear_prefix_cache();
        }

        // =========================================================================
        // 2B. Long-Context Steady DFlash2 Decode @ 16K & 41K (128 new tokens)
        // =========================================================================
        if (run_long_dec) {
            std::printf("\n--- [LONG-CONTEXT STEADY DECODE] DFlash2 Greedy @ 16K & 41K (max_new=%u) ---\n", max_new_tokens);
            std::printf("  %-12s | %7s | %8s | %8s | %9s | %7s | %5s | %6s | %5s | %6s | %5s | %5s | %5s | %9s\n",
                        "Context", "Prompt", "TTFT ms", "PF t/s", "PF AIP/W", "Dec t/s", "AL", "ms/rnd", "drf", "ver", "cmt", "ovh", "bins", "Dec AIP/W");
            std::printf("  %s\n", std::string(136, '-').c_str());
            std::fflush(stdout);

            for (const auto& [label, fname] : std::vector<std::pair<std::string, std::string>>{
                     {"long_16k", prompts_dir + "/stress_16k.i32.bin"},
                     {"long_41k", prompts_dir + "/stress_41k.i32.bin"}}) {
                if (!std::filesystem::exists(fname)) continue;
                const auto pids = read_i32_bin(fname);
                GenerateOptions gopt{};
                gopt.max_tokens = max_new_tokens;
                gopt.spec_mode  = SpecMode::DFLASH2;
                gopt.stop_ids   = kStopIds;
                gopt.use_prefix_cache = false;
                gopt.sampling.temperature = 0.0f;

                HwWindowStats pf_hw{}, dec_hw{};
                bool first_cb = true;
                hw_sampler.reset_window();
                std::vector<int32_t> out;
                const auto st = engine.generate(pids, gopt, out, [&](std::span<const int32_t>, uint32_t, float) {
                    if (first_cb) {
                        pf_hw = hw_sampler.snapshot_and_reset();
                        first_cb = false;
                    }
                });
                dec_hw = hw_sampler.snapshot_and_reset();
                auto rec = make_record(label, "DFlash2 greedy", st, out, nullptr);
                rec.mean_aip = dec_hw.mean_aip; rec.peak_aip = dec_hw.peak_aip;
                rec.mean_w   = dec_hw.mean_w;   rec.peak_w   = dec_hw.peak_w;
                workload_records.push_back(rec);

                const double pf_tps = (st.ttft_ms > 0.1) ? (1000.0 * double(st.prompt_tokens) / st.ttft_ms) : 0.0;
                char pf_s[16] = "   -     ", hw_s[16] = "   -     ";
                if (hw_stats) {
                    std::snprintf(pf_s, sizeof(pf_s), "%3.0f%%/%3.0fW", pf_hw.mean_aip, pf_hw.mean_w);
                    std::snprintf(hw_s, sizeof(hw_s), "%3.0f%%/%3.0fW", dec_hw.mean_aip, dec_hw.mean_w);
                }
                std::printf("  %-12s | %7u | %8.1f | %8.1f | %9s | %7.1f | %5.2f | %6.2f | %5.2f | %6.2f | %5.2f | %5.2f | %5.1f | %9s\n",
                            label.c_str(), st.prompt_tokens, st.ttft_ms, pf_tps, pf_s,
                            rec.tok_s, rec.mean_al, rec.ms_per_round, rec.draft_ms_round,
                            rec.verify_ms_round, rec.commit_ms_round,
                            rec.emit_ms_round + rec.overhead_ms_round, rec.avg_bins_per_layer, hw_s);
                std::fflush(stdout);
            }
        }

        // =========================================================================
        // 3. Long-Context Needle-in-a-Haystack Recall (16K, 32K, 64K, 131K) + 131K Steady Decode
        // =========================================================================
        if (run_needles) {
            const std::vector<NeedleCase> ncases = {
                {"needle_16k",  16384u,  prompts_dir + "/needle_16k.i32.bin",  64u},
                {"needle_32k",  32768u,  prompts_dir + "/needle_32k.i32.bin",  64u},
                {"needle_64k",  65536u,  prompts_dir + "/needle_64k.i32.bin",  64u},
                {"needle_131k", 131072u, prompts_dir + "/needle_131k.i32.bin", 64u},
            };

            std::printf("\n--- [LONG-CONTEXT NEEDLE RECALL] DFlash2 Greedy @ 16K / 32K / 64K / 131K (50%% depth) ---\n");
            std::printf("  %-14s | %7s | %9s | %9s | %9s | %7s | %5s | %6s | %5s | %6s | %5s | %5s | %4s | %9s\n",
                        "Context", "Prompt", "TTFT ms", "PF tok/s", "PF AIP/W", "Dec t/s", "AL", "ms/rnd", "drf", "ver", "cmt", "ovh", "Gen", "Dec AIP/W");
            std::printf("  %s\n", std::string(138, '-').c_str());
            std::fflush(stdout);

            for (const auto& nc : ncases) {
                if (nc.target_len > max_needle_ctx) continue;
                if (!std::filesystem::exists(nc.prompt_bin)) {
                    std::printf("  %-14s | SKIPPED (missing %s)\n", nc.label.c_str(), nc.prompt_bin.c_str());
                    continue;
                }
                const auto prompt_ids = read_i32_bin(nc.prompt_bin);
                GenerateOptions gopt{};
                gopt.max_tokens = nc.max_new_tokens;
                gopt.spec_mode  = SpecMode::DFLASH2;
                gopt.stop_ids   = kStopIds;
                gopt.use_prefix_cache = false;
                gopt.sampling.temperature = 0.0f;

                HwWindowStats pf_hw{}, dec_hw{};
                bool first_cb = true;
                hw_sampler.reset_window();
                std::vector<int32_t> out;
                const auto st = engine.generate(prompt_ids, gopt, out, [&](std::span<const int32_t>, uint32_t, float) {
                    if (first_cb) {
                        pf_hw = hw_sampler.snapshot_and_reset();
                        first_cb = false;
                    }
                });
                dec_hw = hw_sampler.snapshot_and_reset();
                auto rec = make_record(nc.label, "DFlash2 greedy", st, out, nullptr);
                rec.mean_aip = dec_hw.mean_aip; rec.peak_aip = dec_hw.peak_aip;
                rec.mean_w   = dec_hw.mean_w;   rec.peak_w   = dec_hw.peak_w;
                needle_records.push_back(rec);

                const double pf_tps = (st.ttft_ms > 0.1) ? (1000.0 * double(st.prompt_tokens) / st.ttft_ms) : 0.0;
                char pf_s[16] = "   -     ", hw_s[16] = "   -     ";
                if (hw_stats) {
                    std::snprintf(pf_s, sizeof(pf_s), "%3.0f%%/%3.0fW", pf_hw.mean_aip, pf_hw.mean_w);
                    std::snprintf(hw_s, sizeof(hw_s), "%3.0f%%/%3.0fW", dec_hw.mean_aip, dec_hw.mean_w);
                }
                std::printf("  %-14s | %7u | %9.1f | %9.1f | %9s | %7.1f | %5.2f | %6.2f | %5.2f | %6.2f | %5.2f | %5.2f | %4u | %9s\n",
                            nc.label.c_str(), st.prompt_tokens, st.ttft_ms, pf_tps, pf_s, rec.tok_s, rec.mean_al,
                            rec.ms_per_round, rec.draft_ms_round, rec.verify_ms_round, rec.commit_ms_round,
                            rec.emit_ms_round + rec.overhead_ms_round, rec.gen_tokens, hw_s);
                std::fflush(stdout);

                // Right after needle_131k finishes (131K KV cache is ALREADY warm in HBM!):
                // run a full 128-token steady DFlash2 decode continuation AND 131K verify_step hook audit!
                if (nc.label == "needle_131k" && (run_long_dec || run_audit_e2e)) {
                    auto& model = engine.model();
                    auto& seq   = engine.seq_state();
                    auto* df2   = engine.drafter();
                    if (seq.seq_len + 150u <= seq.kv_cap) {
                        // Append a short 10-token follow-up prompt (taken from prose_off user turn) on warm 131K KV!
                        const auto p_follow = read_i32_bin(prompts_dir + "/prose_off.i32.bin");
                        // Tail of prose_off starts with user question -> assistant header
                        std::vector<int32_t> follow_ids = {248046, 198};  // <|im_end|>\n
                        if (p_follow.size() > 13u) {
                            follow_ids.insert(follow_ids.end(), p_follow.begin() + 13, p_follow.end());
                        }
                        if (seq.seq_len + follow_ids.size() + 140u <= seq.kv_cap) {
                            // Prefill follow-up with Tap-A capture into df2 KV ring (flushes lazy pending_a too!)
                            const uint32_t tap_start = seq.seq_len;
                            Qwen4DFlashHook pfh{};
                            pfh.enabled = true;
                            pfh.row_major_10240 = true;
                            pfh.tap_dev_addr = engine.df2_prefill_tap_addr();
                            pfh.tap_max_tokens = uint32_t(follow_ids.size());
                            model.set_dflash_hook(pfh);
                            int32_t anchor = -1;
                            model.prefill(seq, follow_ids, anchor, nullptr, false);
                            Qwen4DFlashHook off{};
                            model.set_dflash_hook(off);
                            df2->ingest_context(engine.df2_prefill_tap_addr(), int(tap_start), int(follow_ids.size()));

                            // Run up to 112 steady DFlash2 tokens at seq ~ 130,920..131,032!
                            const uint32_t steady_target = std::min<uint32_t>(112u, seq.kv_cap - seq.seq_len - 32u);
                            Qwen4DFlashHook vh{};
                            vh.enabled = true; vh.row_major_10240 = true;
                            vh.tap_dev_addr = engine.df2_verify_tap_addr(); vh.tap_max_tokens = 8u;
                            model.set_dflash_hook(vh);

                            std::vector<int32_t> cand(8, 0), vout;
                            int32_t d7[7]{};
                            bool has_ing = false;
                            int ing_pos = 0, ing_n = 0;
                            uint32_t gen = 1u, steps = 0u, acc_tot = 0u;
                            double drf_ms = 0.0, ver_ms = 0.0, cmt_ms = 0.0;
                            uint64_t bins_tot = 0ull;

                            hw_sampler.reset_window();
                            const auto td_start = std::chrono::steady_clock::now();
                            while (gen < steady_target && seq.seq_len + 8u <= seq.kv_cap) {
                                const uint32_t cur_L = seq.seq_len;
                                const auto t0 = std::chrono::steady_clock::now();
                                if (!has_ing) df2->draft_block(anchor, int(cur_L), d7, 0.0f, 1.0f, nullptr, nullptr);
                                else df2->ingest_and_draft(engine.df2_verify_tap_addr(), ing_pos, ing_n, anchor, d7, 0.0f, 1.0f, nullptr, nullptr);
                                drf_ms += engine_detail::elapsed_ms(t0);

                                cand[0] = anchor;
                                for (int j = 0; j < 7; ++j) cand[size_t(j + 1)] = d7[j];
                                const auto t1 = std::chrono::steady_clock::now();
                                const auto vtm = model.verify_step(seq, cand, vout, true, nullptr);
                                ver_ms += engine_detail::elapsed_ms(t1);
                                bins_tot += vtm.total_moe_bins;

                                uint32_t acc = 0u;
                                for (uint32_t j = 0u; j < 7u; ++j) {
                                    if (vout[j] == d7[j]) ++acc;
                                    else break;
                                }
                                const int32_t bonus = vout[acc];
                                const uint32_t clen = 1u + acc;
                                const auto t2 = std::chrono::steady_clock::now();
                                model.commit_verify(seq, clen);
                                cmt_ms += engine_detail::elapsed_ms(t2);

                                ing_pos = int(cur_L); ing_n = int(clen); has_ing = true;
                                steps++; acc_tot += acc; gen += clen;
                                anchor = bonus;
                            }
                            const double dec_ms = engine_detail::elapsed_ms(td_start);
                            const auto d131_hw = hw_sampler.snapshot_and_reset();
                            model.set_dflash_hook(off);

                            const double nr = double(std::max<uint32_t>(1u, steps));
                            const double tps = (gen > 1u && dec_ms > 0.1) ? (1000.0 * double(gen - 1u) / dec_ms) : 0.0;
                            const double al  = 1.0 + double(acc_tot) / nr;
                            const double ovh = std::max(0.0, dec_ms - drf_ms - ver_ms - cmt_ms) / nr;
                            char hw131[16] = "   -     ";
                            if (hw_stats) std::snprintf(hw131, sizeof(hw131), "%3.0f%%/%3.0fW", d131_hw.mean_aip, d131_hw.mean_w);
                            std::printf("  %-14s | %7u | %9s | %9s | %9s | %7.1f | %5.2f | %6.2f | %5.2f | %6.2f | %5.2f | %5.2f | %4u | %9s  (bins/L=%.1f)\n",
                                        "steady_131k", tap_start, "(warm)", "-", "-", tps, al,
                                        dec_ms / nr, drf_ms / nr, ver_ms / nr, cmt_ms / nr, ovh, gen, hw131,
                                        double(bins_tot) / (nr * 40.0));

                            // Quick 131K verify_step hook ON vs OFF micro-audit (uses commit_verify(2) x 6 = 12 toks!)
                            if (run_audit_e2e && seq.seq_len + 24u <= seq.kv_cap) {
                                const std::vector<int32_t> syn8 = {100, 200, 300, 400, 500, 600, 700, 800};
                                auto m131 = [&](const char* lbl, bool df_en, bool rm) {
                                    Qwen4DFlashHook h{};
                                    h.enabled = df_en; h.row_major_10240 = rm;
                                    h.tap_dev_addr = engine.df2_verify_tap_addr(); h.tap_max_tokens = 8u;
                                    model.set_dflash_hook(h);
                                    double sv = 0.0, sc = 0.0; uint64_t sb = 0ull;
                                    constexpr int kM = 5;
                                    for (int i = 0; i < kM; ++i) {
                                        const auto t0 = std::chrono::steady_clock::now();
                                        const auto tm = model.verify_step(seq, syn8, vout, true, nullptr);
                                        sv += engine_detail::elapsed_ms(t0); sb += tm.total_moe_bins;
                                        const auto t1 = std::chrono::steady_clock::now();
                                        model.commit_verify(seq, 1u);
                                        sc += engine_detail::elapsed_ms(t1);
                                    }
                                    model.set_dflash_hook(off);
                                    std::printf("    [131K micro seq=%u] %-30s | ver=%6.3f ms | cmt=%5.3f ms | bins/L=%5.2f\n",
                                                seq.seq_len, lbl, sv / kM, sc / kM, double(sb) / (double(kM) * 40.0));
                                };
                                m131("R=8 lazy-v2 (df=OFF)",      false, false);
                                m131("R=8 lazy-v2 (df=ON, rm=0)", true,  false);
                                m131("R=8 lazy-v2 (df=ON, rm=1)", true,  true);
                            }
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }

        write_results_json(out_json, workload_records, needle_records);
        std::printf("\n[bench_qwen4_e2e] Saved complete token & timing dump to %s\n", out_json.c_str());
        std::fflush(stdout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL [bench_qwen4_e2e]: %s\n", e.what());
        return 1;
    }

    std::printf("[bench_qwen4_e2e] Clean exit (module %d released).\n", module_id);
    return 0;
}
