// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) 1-Card Direct-SCAL Roofline Benchmark & Stage Profiler (Gaudi2 module_id = 4 ONLY!).
#include "qwen4_model.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

template <class T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open: " + path);
    const std::streamsize sz = ifs.tellg();
    std::vector<T> out(size_t(sz) / sizeof(T));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed to read: " + path);
    }
    return out;
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void print_decode_profile(const char* label, const Qwen4ProfileStats& p, double unprof_ms, uint32_t R) {
    const double n = double(std::max<uint64_t>(1, p.n_calls));
    const double hp = p.host_prep_ms / n;
    const double pl = p.ple_ms / n;
    const double gd = p.partA_gdn_ms / n;
    const double at = p.partA_attn_ms / n;
    const double mr = p.moe_read_patch_ms / n;
    const double me = p.moe_exec_ms / n;
    const double xc = p.x39_copy_ms / n;
    const double hd = p.head_ms / n;
    const double tot = p.total_ms / n;
    const double avg_bins = double(p.total_moe_bins) / (n * 40.0);
    std::printf("  [PROFILE %s] chained=%.2f ms (%.1f tok/s) | unchained_sum=%.2f ms | avg_bins/layer=%.1f\n",
                label, unprof_ms, 1000.0 * R / unprof_ms, tot, avg_bins);
    std::printf("    host_prep=%.2f  PLE=%.2f  PartA_GDN(30)=%.2f (%.0fus/L)  PartA_Attn(10)=%.2f (%.0fus/L)\n",
                hp, pl, gd, gd * 1000.0 / 30.0, at, at * 1000.0 / 10.0);
    std::printf("    MoE_read=%.2f  MoE_exec(40)=%.2f (%.0fus/L)  x39_copy=%.2f  head=%.2f  chain_saved=%.2f ms\n",
                mr, me, me * 1000.0 / 40.0, xc, hd, tot - unprof_ms);
    std::fflush(stdout);
}

void print_prefill_profile(const char* label, const Qwen4ProfileStats& p, uint32_t T, double unprof_ms) {
    const double n = double(std::max<uint64_t>(1, p.n_calls));
    const double tot = p.total_ms / n;
    std::printf("  [PROFILE %s T=%u] unprof=%.2f ms (%.1f tok/s) | prof=%.2f ms | avg_bins/layer=%.1f\n",
                label, T, unprof_ms, 1000.0 * T / unprof_ms, tot, double(p.total_moe_bins) / (n * 40.0));
    std::printf("    host_prep=%.2f  PLE=%.2f  HC_prep(80)=%.2f\n",
                p.host_prep_ms / n, p.ple_ms / n, p.hc_prep_ms / n);
    std::printf("    GDN: proj_conv=%.2f  core=%.2f  out=%.2f  (sum=%.2f ms)\n",
                p.gdn_proj_conv_ms / n, p.gdn_core_ms / n, p.gdn_out_ms / n,
                (p.gdn_proj_conv_ms + p.gdn_core_ms + p.gdn_out_ms) / n);
    std::printf("    Attn: pre=%.2f  core=%.2f  out=%.2f  (sum=%.2f ms)\n",
                p.attn_pre_ms / n, p.attn_core_ms / n, p.attn_out_ms / n,
                (p.attn_pre_ms + p.attn_core_ms + p.attn_out_ms) / n);
    std::printf("    MoE: route_sh=%.2f  read_patch=%.2f  exec=%.2f  (sum=%.2f ms)  head=%.2f\n",
                p.moe_route_sh_ms / n, p.moe_read_patch_ms / n, p.moe_exec_ms / n,
                (p.moe_route_sh_ms + p.moe_read_patch_ms + p.moe_exec_ms) / n, p.head_ms / n);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 4;
    bool do_profile = false;
    bool do_profile_long = false;
    bool do_prefill = true;
    bool do_decode  = true;
    bool do_mtp_live = true;
    bool do_realistic_pf = false;
    bool do_user_sweep = false;
    uint32_t max_pf_len = 131072;
    uint32_t kv_cap_arg = 131072;
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");
    std::string gold_dir = qwen4_direct::bf16_path("reference/goldens");
    std::string corpus_path = qwen4_direct::bf16_path("direct/real_corpus_131k.i32.bin");

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--profile") do_profile = true;
        else if (a == "--profile-only") { do_profile = true; do_prefill = false; do_decode = false; do_mtp_live = false; }
        else if (a == "--profile-long") { do_profile_long = true; do_realistic_pf = true; do_prefill = false; do_decode = false; do_mtp_live = false; }
        else if (a == "--user-sweep") { do_user_sweep = true; do_realistic_pf = true; do_prefill = false; do_decode = false; do_mtp_live = false; }
        else if (a == "--decode-only") { do_prefill = false; do_decode = true; do_mtp_live = true; }
        else if (a == "--prefill-only") { do_prefill = true; do_decode = false; do_mtp_live = false; }
        else if (a == "--realistic-pf") { do_realistic_pf = true; }
        else if (a == "--corpus" && i + 1 < argc) { corpus_path = argv[++i]; do_realistic_pf = true; }
        else if (a == "--max-pf" && i + 1 < argc) max_pf_len = uint32_t(std::atoi(argv[++i]));
        else if (a == "--kv-cap" && i + 1 < argc) kv_cap_arg = uint32_t(std::atoi(argv[++i]));
    }
    if (max_pf_len > kv_cap_arg) kv_cap_arg = (max_pf_len + 3u) & ~3u;

    if (module_id != 4) {
        std::fprintf(stderr, "FATAL: bench_qwen4_1card must run ONLY on module_id=4 (got %d)\n", module_id);
        return 2;
    }
    assert_allowed_module_id(module_id);
    ModuleFileLock mod_lock(module_id);

    try {
        std::printf("=== Qwen4-35B-A3B BF16 1-Card Direct-SCAL Benchmark (module_id=%d, NUMA %d) ===\n",
                    module_id, module_to_numa(module_id));
        std::fflush(stdout);

        ep4_direct::DeviceSession sess(scal_cfg, module_id);
        ep4_direct::DirectRuntime rt(sess.id());

        Qwen4ModelConfig cfg;
        cfg.module_id = module_id;
        cfg.kv_cap = kv_cap_arg;
        cfg.max_rope_pos = kv_cap_arg;
        cfg.max_verify_r = 8;
        cfg.verbose = true;

        Qwen4Model model(rt, cfg);
        auto seq = model.alloc_seq_state();
        const auto prompt_ids = read_bin<int32_t>(gold_dir + "/prompt_ids.i32.bin");

        auto make_prompt = [&](uint32_t T) {
            std::vector<int32_t> p(T);
            for (uint32_t i = 0; i < T; ++i) p[i] = prompt_ids[i % prompt_ids.size()];
            return p;
        };
        // Real tokenized English+Code corpus (if present) with fallback to synthetic topic-window document!
        std::vector<int32_t> real_corpus;
        {
            std::ifstream ctest(corpus_path, std::ios::binary);
            if (ctest.good()) {
                ctest.close();
                real_corpus = read_bin<int32_t>(corpus_path);
            }
        }
        auto make_realistic_prompt = [&](uint32_t T) {
            if (!real_corpus.empty()) {
                if (real_corpus.size() >= T) {
                    return std::vector<int32_t>(real_corpus.begin(), real_corpus.begin() + T);
                }
                std::vector<int32_t> p(T);
                for (uint32_t i = 0; i < T; ++i) p[i] = real_corpus[i % real_corpus.size()];
                return p;
            }
            std::vector<int32_t> p(T);
            uint64_t rng = 0x9e3779b97f4a7c15ull;
            for (uint32_t i = 0; i < T; ++i) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                const uint64_t v = rng * 2685821657736338717ull;
                const uint32_t sec = i / 2048u;
                if ((v & 3u) == 0u) {
                    p[i] = prompt_ids[size_t((v >> 8) % prompt_ids.size())];
                } else {
                    const uint32_t topic_base = 1000u + (sec * 317u) % 60000u;
                    p[i] = int32_t(topic_base + uint32_t((v >> 16) & 127u));
                }
            }
            return p;
        };

        // Warm up decode buckets
        model.prepare_decode_bucket(1);
        model.prepare_decode_bucket(2);
        model.prepare_decode_bucket(4);
        model.prepare_decode_bucket(8);

        // =====================================================================
        // Optional Stage-by-Stage Profiler (`--profile` / `--profile-only`)
        // =====================================================================
        if (do_profile) {
            std::printf("\n--- [STAGE PROFILE] Card 4 Exact Breakdown ---\n");
            Qwen4ProfileStats prof;

            // 1. Decode R=1 @ seq~45
            model.reset_seq(seq);
            int32_t cur = -1;
            model.prefill(seq, prompt_ids, cur, nullptr, true);
            std::vector<double> r1_ms;
            for (int it = 0; it < 12; ++it) {
                int32_t nxt = -1;
                auto tm = model.decode_step(seq, cur, nxt, nullptr);
                if (it >= 2) r1_ms.push_back(tm.total_ms);
                cur = nxt;
            }
            const double med_r1 = median_vec(r1_ms);
            prof.reset();
            model.set_profile(&prof);
            for (int it = 0; it < 5; ++it) {
                int32_t nxt = -1;
                model.decode_step(seq, cur, nxt, nullptr);
                cur = nxt;
            }
            model.set_profile(nullptr);
            print_decode_profile("R=1 @ seq~50", prof, med_r1, 1);

            // 2. Verify R=4 & R=8 @ seq~55
            for (uint32_t R : {4u, 8u}) {
                std::vector<int32_t> cand(R);
                for (uint32_t i = 0; i < R; ++i) cand[i] = prompt_ids[i % prompt_ids.size()];
                std::vector<int32_t> out;
                std::vector<double> v_ms;
                for (int it = 0; it < 8; ++it) {
                    auto tm = model.verify_step(seq, cand, out, true, nullptr);
                    model.commit_verify(seq, 0);
                    if (it >= 2) v_ms.push_back(tm.total_ms);
                }
                const double med_v = median_vec(v_ms);
                prof.reset();
                model.set_profile(&prof);
                for (int it = 0; it < 4; ++it) {
                    model.verify_step(seq, cand, out, true, nullptr);
                    model.commit_verify(seq, 0);
                }
                model.set_profile(nullptr);
                std::string lbl = "R=" + std::to_string(R) + " @ seq~55";
                print_decode_profile(lbl.c_str(), prof, med_v, R);
            }

            // 3. Prefill T=1000 (non-512-aligned!) & T=2048 profiles
            for (uint32_t Tp : {1000u, 2048u}) {
                const auto p = make_prompt(Tp);
                std::vector<double> pf_ms;
                int32_t tk = -1;
                for (int it = 0; it < 3; ++it) {
                    model.reset_seq(seq);
                    auto tm = model.prefill(seq, p, tk, nullptr, false);
                    if (it >= 1) pf_ms.push_back(tm.total_ms);
                }
                const double med_pf = median_vec(pf_ms);
                prof.reset();
                model.set_profile(&prof);
                model.reset_seq(seq);
                model.prefill(seq, p, tk, nullptr, false);
                model.set_profile(nullptr);
                print_prefill_profile("Prefill", prof, Tp, med_pf);
            }
            int32_t tk2 = -1;
            model.reset_seq(seq);
            model.prefill(seq, make_prompt(2048), tk2, nullptr, false);

            // 4. Decode R=1 @ seq=2060 (QSA sparse active!)
            for (int i = 0; i < 12; ++i) {
                int32_t nxt = -1;
                model.decode_step(seq, tk2, nxt, nullptr);
                tk2 = nxt;
            }
            std::vector<double> r1_2k_ms;
            for (int it = 0; it < 10; ++it) {
                int32_t nxt = -1;
                auto tm = model.decode_step(seq, tk2, nxt, nullptr);
                if (it >= 2) r1_2k_ms.push_back(tm.total_ms);
                tk2 = nxt;
            }
            const double med_r1_2k = median_vec(r1_2k_ms);
            prof.reset();
            model.set_profile(&prof);
            for (int it = 0; it < 4; ++it) {
                int32_t nxt = -1;
                model.decode_step(seq, tk2, nxt, nullptr);
                tk2 = nxt;
            }
            model.set_profile(nullptr);
            print_decode_profile("R=1 @ seq~2070 (QSA)", prof, med_r1_2k, 1);

            // 5. Prefill T=4096, T=8192 (and T=16384 real corpus if max_pf_len >= 16384) exact stage breakdown
            for (uint32_t Tp : {4096u, 8192u}) {
                if (max_pf_len < Tp) continue;
                const auto p = make_prompt(Tp);
                model.reset_seq(seq);
                int32_t tk = -1;
                model.prefill(seq, p, tk, nullptr, false);  // warm lazy waves!
                model.reset_seq(seq);
                const auto tm = model.prefill(seq, p, tk, nullptr, false);
                prof.reset();
                model.set_profile(&prof);
                model.reset_seq(seq);
                model.prefill(seq, p, tk, nullptr, false);
                model.set_profile(nullptr);
                print_prefill_profile("Prefill", prof, Tp, tm.total_ms);
            }
            if (do_realistic_pf && max_pf_len >= 16384u) {
                const auto p16k = make_realistic_prompt(16384);
                model.reset_seq(seq);
                int32_t tk16 = -1;
                const auto tm16 = model.prefill(seq, p16k, tk16, nullptr, false);
                prof.reset();
                model.set_profile(&prof);
                model.reset_seq(seq);
                model.prefill(seq, p16k, tk16, nullptr, false);
                model.set_profile(nullptr);
                print_prefill_profile(real_corpus.size() >= 16384u ? "RealCorpus" : "Synthetic", prof, 16384, tm16.total_ms);
            }
        }

        if (do_user_sweep) {
            std::printf("\n--- [USER NON-512 + 256K SWEEP] RealCorpus (Card 4, kv_cap=%u) ---\n", cfg.kv_cap);
            std::printf("  %-10s  %10s  %12s\n", "SeqLen", "Median ms", "Throughput");
            const std::vector<uint32_t> ulens = {
                1000, 2000, 2048, 4000, 4096, 6000, 8000, 8192,
                16000, 16384, 42000, 62000, 122000, 131072, 160000, 256000
            };
            for (uint32_t T : ulens) {
                if (T > max_pf_len) continue;
                const auto p = make_realistic_prompt(T);
                const int n_iters = (T <= 16384u) ? 2 : 1;
                std::vector<double> ms;
                int32_t last_tok = -1;
                for (int it = 0; it < n_iters; ++it) {
                    model.reset_seq(seq);
                    auto tm = model.prefill(seq, p, last_tok, nullptr, false);
                    if (it >= 1 || n_iters == 1) ms.push_back(tm.total_ms);
                }
                const double med = median_vec(ms);
                std::printf("  T=%-8u  %8.2f ms  %9.1f tok/s  (tok=%d)\n", T, med, 1000.0 * T / med, last_tok);
                std::fflush(stdout);
                if (T == 160000u || T == 256000u || T == 131072u) {
                    if (seq.seq_len + 16u > seq.kv_cap) seq.seq_len = seq.kv_cap - 64u;
                    const uint32_t dec_seq = seq.seq_len;
                    int32_t dt = last_tok;
                    std::vector<double> r1_l, r8_l;
                    for (int it = 0; it < 5; ++it) {
                        int32_t nxt = -1;
                        auto t1 = model.decode_step(seq, dt, nxt, nullptr);
                        if (it >= 1) r1_l.push_back(t1.total_ms);
                        dt = nxt;
                    }
                    std::vector<int32_t> c8(8, dt), o8;
                    for (int it = 0; it < 5; ++it) {
                        auto t8 = model.verify_step(seq, c8, o8, true, nullptr);
                        model.commit_verify(seq, 4);
                        if (it >= 1) r8_l.push_back(t8.total_ms);
                    }
                    std::printf("    -> Decode @ seq=%u: R=1 %.2f ms (%.1f tok/s) | R=8 %.2f ms (%.2f ms/cand)\n",
                                dec_seq, median_vec(r1_l), 1000.0 / median_vec(r1_l),
                                median_vec(r8_l), median_vec(r8_l) / 8.0);
                    std::fflush(stdout);
                }
            }
        }

        if (do_profile_long) {
            std::printf("\n--- [LONG-CONTEXT STAGE PROFILE] RealCorpus 4K / 8K / 16K / 32K / 131K (Card 4) ---\n");
            std::fflush(stdout);
            Qwen4ProfileStats prof;
            for (uint32_t Tp : {2048u, 4096u, 8192u, 16384u, 32768u, 131072u}) {
                if (max_pf_len < Tp) continue;
                const auto p = make_realistic_prompt(Tp);
                int32_t tk = -1;
                if (Tp <= 8192u) {
                    model.reset_seq(seq);
                    model.prefill(seq, p, tk, nullptr, false);  // warm lazy plans
                }
                prof.reset();
                model.set_profile(&prof);
                model.reset_seq(seq);
                const auto tm = model.prefill(seq, p, tk, nullptr, false);
                model.set_profile(nullptr);
                print_prefill_profile(real_corpus.size() >= Tp ? "RealCorpus" : "Synthetic", prof, Tp, tm.total_ms);
            }
        }

        // =====================================================================
        // Prefill Roofline Benchmark (2K .. 131K)
        // =====================================================================
        if (do_prefill) {
            std::printf("\n--- [PREFILL BENCHMARK] BF16 Mega-Batch Prefill (Card 4) ---\n");
            std::printf("  %-10s  %10s  %12s\n", "SeqLen", "Median ms", "Throughput");
            const std::vector<uint32_t> lengths = {1000, 2048, 4096, 6000, 8192, 16384, 32768, 65536, 131072};
            for (uint32_t T : lengths) {
                if (T > max_pf_len) continue;
                const auto p = make_prompt(T);
                const int n_iters = (T <= 4096) ? 4 : (T <= 32768 ? 3 : 2);
                std::vector<double> ms;
                int32_t last_tok = -1;
                for (int it = 0; it < n_iters; ++it) {
                    model.reset_seq(seq);
                    auto tm = model.prefill(seq, p, last_tok, nullptr, false);
                    if (it >= 1 || n_iters == 1) ms.push_back(tm.total_ms);
                }
                const double med = median_vec(ms);
                std::printf("  T=%-8u  %8.2f ms  %9.1f tok/s  (tok=%d)\n", T, med, 1000.0 * T / med, last_tok);
                std::fflush(stdout);
            }
            if (do_realistic_pf) {
                std::printf("\n--- [PREFILL REAL CORPUS] %s (Card 4) ---\n",
                            real_corpus.size() >= 131072u ? "Real Tokenized English+Code 131K" : "Synthetic Topic-Window");
                std::printf("  %-10s  %10s  %12s\n", "SeqLen", "Median ms", "Throughput");
                const std::vector<uint32_t> rlens = {1000, 2048, 4096, 6000, 8192, 11000, 16000, 16384, 32768, 41000, 65536, 131072};
                for (uint32_t T : rlens) {
                    if (T > max_pf_len) continue;
                    const auto p = make_realistic_prompt(T);
                    const int n_iters = (T <= 16384) ? 2 : 1;
                    std::vector<double> ms;
                    int32_t last_tok = -1;
                    for (int it = 0; it < n_iters; ++it) {
                        model.reset_seq(seq);
                        auto tm = model.prefill(seq, p, last_tok, nullptr, false);
                        if (it >= 1 || n_iters == 1) ms.push_back(tm.total_ms);
                    }
                    const double med = median_vec(ms);
                    std::printf("  T=%-8u  %8.2f ms  %9.1f tok/s  (tok=%d)\n", T, med, 1000.0 * T / med, last_tok);
                    std::fflush(stdout);
                    // Right after long-context prefill (16K / 65K / 131K), time R=1 & R=8 decode at that exact KV length!
                    if (T == 16384u || T == 65536u || T == 131072u) {
                        if (seq.seq_len + 16u > seq.kv_cap) seq.seq_len = seq.kv_cap - 64u;
                        const uint32_t dec_seq = seq.seq_len;
                        int32_t dt = last_tok;
                        std::vector<double> r1_l, r8_l, cv4_l;
                        for (int it = 0; it < 6; ++it) {
                            int32_t nxt = -1;
                            auto t1 = model.decode_step(seq, dt, nxt, nullptr);
                            if (it >= 1) r1_l.push_back(t1.total_ms);
                            dt = nxt;
                        }
                        std::vector<int32_t> c8(8, dt), o8;
                        for (int it = 0; it < 6; ++it) {
                            auto t8 = model.verify_step(seq, c8, o8, true, nullptr);
                            const auto tc0 = std::chrono::steady_clock::now();
                            model.commit_verify(seq, 4);
                            const double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                            if (it >= 1) { r8_l.push_back(t8.total_ms); cv4_l.push_back(c_ms); }
                        }
                        std::printf("    -> Decode @ seq=%u (MME QSA): R=1 %.2f ms (%.1f tok/s) | R=8 %.2f ms (%.2f ms/cand) | commit_verify(acc=4) %.3f ms\n",
                                    dec_seq, median_vec(r1_l), 1000.0 / median_vec(r1_l),
                                    median_vec(r8_l), median_vec(r8_l) / 8.0, median_vec(cv4_l));
                        if (T == 131072u) {
                            ::setenv("QWEN4_NO_DEC_QSA_MME", "1", 1);
                            int32_t nxt_tpc = -1;
                            auto t1_tpc = model.decode_step(seq, dt, nxt_tpc, nullptr);
                            auto t8_tpc = model.verify_step(seq, c8, o8, true, nullptr);
                            model.commit_verify(seq, 0);
                            ::unsetenv("QWEN4_NO_DEC_QSA_MME");
                            std::printf("    -> Decode @ seq=%u (old TPC QSA): R=1 %.2f ms (%.1f tok/s) | R=8 %.2f ms (%.2f ms/cand) [MME QSA speedup: R1=%.2fx, R8=%.2fx]\n",
                                        dec_seq, t1_tpc.total_ms, 1000.0 / t1_tpc.total_ms,
                                        t8_tpc.total_ms, t8_tpc.total_ms / 8.0,
                                        t1_tpc.total_ms / median_vec(r1_l), t8_tpc.total_ms / median_vec(r8_l));
                        }
                        std::fflush(stdout);
                    }
                }
            }
        }

        // =====================================================================
        // Decode & Speculative Verify Roofline Benchmark
        // =====================================================================
        if (do_decode) {
            std::printf("\n--- [DECODE BENCHMARK] R=1 / R=2 / R=4 / R=8 & MTP 1-Step (Card 4) ---\n");
            model.reset_seq(seq);
            int32_t cur = -1;
            model.prefill(seq, prompt_ids, cur, nullptr, true);

            // R=1
            std::vector<double> d1_ms;
            for (int it = 0; it < 30; ++it) {
                int32_t nxt = -1;
                auto tm = model.decode_step(seq, cur, nxt, nullptr);
                if (it >= 5) d1_ms.push_back(tm.total_ms);
                cur = nxt;
            }
            const double med_r1 = median_vec(d1_ms);
            std::printf("  Decode R=1 (seq~60)    : %6.2f ms/tok  (%6.1f tok/s)\n", med_r1, 1000.0 / med_r1);

            for (uint32_t R : {2u, 4u, 8u}) {
                std::vector<int32_t> cand(R);
                for (uint32_t i = 0; i < R; ++i) cand[i] = prompt_ids[i % prompt_ids.size()];
                std::vector<int32_t> out;
                std::vector<double> vm;
                for (int it = 0; it < 12; ++it) {
                    auto tm = model.verify_step(seq, cand, out, true, nullptr);
                    model.commit_verify(seq, 0);
                    if (it >= 2) vm.push_back(tm.total_ms);
                }
                const double med_v = median_vec(vm);
                std::printf("  Verify R=%-2u (seq~67)   : %6.2f ms      (%6.2f ms/cand)\n", R, med_v, med_v / double(R));
            }

            // Benchmark steady-state R=8 verify with pending_a=4/8 + commit_verify(acc=4/8) latency!
            {
                std::vector<int32_t> c8(8, cur), o8;
                std::vector<double> cv4, cv8, v8_pa4, v8_pa8;
                for (int it = 0; it < 10; ++it) {
                    auto t_a = model.verify_step(seq, c8, o8, true, nullptr);
                    const auto tc0 = std::chrono::steady_clock::now();
                    model.commit_verify(seq, 4);
                    const double dt4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    if (it >= 2) { v8_pa8.push_back(t_a.total_ms); cv4.push_back(dt4); }
                    auto t_b = model.verify_step(seq, c8, o8, true, nullptr);
                    const auto tc1 = std::chrono::steady_clock::now();
                    model.commit_verify(seq, 8);
                    const double dt8 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc1).count();
                    if (it >= 2) { v8_pa4.push_back(t_b.total_ms); cv8.push_back(dt8); }
                }
                std::printf("  Verify R=8 steady-state: pa=4 %.2f ms (%.2f ms/cand) | pa=8 %.2f ms (%.2f ms/cand)\n",
                            median_vec(v8_pa4), median_vec(v8_pa4) / 8.0, median_vec(v8_pa8), median_vec(v8_pa8) / 8.0);
                std::printf("  commit_verify R=8      : acc=4 %.3f ms | acc=8 %.3f ms (0-DMA GDN/PLE swap!)\n",
                            median_vec(cv4), median_vec(cv8));
            }

            // Verify & time Mega-Batch Prefill with DFlash2 Tap-A hook (T=2048, row_major_10240=true!)
            {
                const auto p2k = make_prompt(2048);
                ep4_direct::DeviceMem tap_mega(rt.device_id(), 2048ull * 10240ull * 2ull);
                Qwen4DFlashHook hk{};
                hk.enabled = true;
                hk.row_major_10240 = true;
                hk.tap_dev_addr = tap_mega.addr();
                hk.tap_max_tokens = 2048;
                model.set_dflash_hook(hk);
                std::vector<double> dft;
                int32_t dtok = -1;
                for (int it = 0; it < 3; ++it) {
                    model.reset_seq(seq);
                    auto tm = model.prefill(seq, p2k, dtok, nullptr, false);
                    if (it >= 1) dft.push_back(tm.total_ms);
                }
                Qwen4DFlashHook off{};
                model.set_dflash_hook(off);
                std::printf("  DFlash2 Tap-A PF 2048  : %6.2f ms (%7.1f tok/s, tok=%d)\n",
                            median_vec(dft), 2048000.0 / median_vec(dft), dtok);
            }

            // MTP 1-step
            model.reset_seq(seq);
            int32_t d_m = -1;
            model.prefill(seq, prompt_ids, d_m, nullptr, true);
            std::vector<int32_t> mids(prompt_ids.begin() + 1, prompt_ids.end());
            mids.push_back(d_m);
            int32_t dr = -1;
            model.mtp_prefill(seq, mids, dr, nullptr);
            model.mtp_save_rollback(seq);
            std::vector<double> m1_ms;
            for (int it = 0; it < 16; ++it) {
                model.mtp_restore_rollback(seq);
                int32_t nd = -1;
                auto tm = model.mtp_step(seq, dr, nd, false, nullptr);
                if (it >= 4) m1_ms.push_back(tm.total_ms);
            }
            const double med_m1 = median_vec(m1_ms);
            std::printf("  MTP 1-step             : %6.2f ms/step\n", med_m1);
            std::fflush(stdout);
        }

        // =====================================================================
        // Live End-to-End Chained MTP Speculative Decode (K = 1, 2, 3)
        // =====================================================================
        if (do_mtp_live) {
            std::printf("\n--- [LIVE SPECULATIVE DECODE] Chained MTP K=1, 2, 3 (Real Prompt, 64 Toks) ---\n");
            // Reference greedy 64 tokens from R=1
            model.reset_seq(seq);
            int32_t cur = -1;
            model.prefill(seq, prompt_ids, cur, nullptr, false);
            std::vector<int32_t> ref_gen = {cur};
            const auto t_r1_0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 63; ++i) {
                int32_t nxt = -1;
                model.decode_step(seq, cur, nxt, nullptr);
                ref_gen.push_back(nxt);
                cur = nxt;
            }
            const double r1_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r1_0).count();
            std::printf("  Baseline R=1 (63 toks) : %.1f ms -> %.1f tok/s\n", r1_wall_ms, 63000.0 / r1_wall_ms);

            for (int K : {1, 2, 3}) {
                const uint32_t R_ver = (K == 1) ? 2u : 4u;
                model.reset_seq(seq);
                int32_t d0 = -1;
                model.prefill(seq, prompt_ids, d0, nullptr, true);
                std::vector<int32_t> mids(prompt_ids.begin() + 1, prompt_ids.end());
                mids.push_back(d0);
                int32_t draft0 = -1;
                model.mtp_prefill(seq, mids, draft0, nullptr);

                std::vector<int32_t> spec_gen = {d0};
                int32_t anchor = d0;
                int32_t first_draft = draft0;
                uint32_t n_rounds = 0;
                uint32_t total_accepted = 0;

                const auto t_sp0 = std::chrono::steady_clock::now();
                while (spec_gen.size() < 64u) {
                    ++n_rounds;
                    // Build K drafts: draft[0] already predicted from committed backbone X_39,
                    // remaining K-1 self-drafted via MTP rollback snapshot!
                    std::vector<int32_t> cand(R_ver, 0);
                    cand[0] = anchor;
                    cand[1] = first_draft;
                    if (K > 1) {
                        model.mtp_save_rollback(seq);
                        int32_t prev_d = first_draft;
                        for (int k = 1; k < K; ++k) {
                            int32_t nd = -1;
                            model.mtp_step(seq, prev_d, nd, /*use_backbone_x39=*/false, nullptr);
                            cand[size_t(k + 1)] = nd;
                            prev_d = nd;
                        }
                        model.mtp_restore_rollback(seq);
                    }

                    // Verify R_ver tokens on backbone
                    std::vector<int32_t> ver_out;
                    model.verify_step(seq, cand, ver_out, /*save_rollback=*/true, nullptr);

                    // Greedy exact acceptance check against cand[1..K]
                    int acc = 0;
                    for (int k = 0; k < K; ++k) {
                        if (ver_out[size_t(k)] == cand[size_t(k + 1)]) ++acc;
                        else break;
                    }
                    // Synchronize MTP KV across ALL newly committed tokens [cand[1..acc], bonus] using
                    // contiguous backbone X_39[0..acc] in seq.last_x39 BEFORE commit_verify overwrites slot 0!
                    const int32_t bonus = ver_out[size_t(acc)];
                    std::vector<int32_t> mtp_sync;
                    mtp_sync.reserve(size_t(acc + 1));
                    for (int k = 0; k < acc; ++k) mtp_sync.push_back(cand[size_t(k + 1)]);
                    mtp_sync.push_back(bonus);
                    model.mtp_step_batch(seq, mtp_sync, first_draft);

                    // Commit (acc + 1) tokens on backbone: anchor + acc accepted drafts!
                    model.commit_verify(seq, uint32_t(acc + 1));
                    total_accepted += uint32_t(acc);

                    // Append accepted drafts + bonus token ver_out[acc]!
                    for (int k = 0; k < acc && spec_gen.size() < 64u; ++k) {
                        spec_gen.push_back(cand[size_t(k + 1)]);
                    }
                    if (spec_gen.size() < 64u) spec_gen.push_back(bonus);
                    anchor = bonus;
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sp0).count();
                const uint32_t n_toks = uint32_t(spec_gen.size() - 1u);
                const bool exact = (spec_gen == ref_gen);
                const double avg_tok_round = double(n_toks) / double(std::max(1u, n_rounds));
                const double acc_rate = 100.0 * double(total_accepted) / double(std::max(1u, n_rounds * uint32_t(K)));
                std::printf("  MTP K=%d (R=%u): %5.1f ms -> %5.1f tok/s | %.2f tok/round (acc=%.1f%%) | exact_vs_R1=%s\n",
                            K, R_ver, wall_ms, 1000.0 * n_toks / wall_ms, avg_tok_round, acc_rate, exact ? "YES" : "NO");
                std::fflush(stdout);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
        return 1;
    }
    return 0;
}
