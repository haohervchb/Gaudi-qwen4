// SPDX-License-Identifier: Apache-2.0
// 100% CPU-only unit test & latency benchmark for `qwen4_ple_host.{hpp,cpp}`.
#include "qwen4_ple_host.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open golden file: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(T))) != 0) {
        throw std::runtime_error("Unexpected file size for " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Short read on " + path);
    }
    return out;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string meta_path = (argc > 1)
        ? argv[1]
        : qwen4_direct::pack_path("ple_ngram_meta.json");
    const std::string golden_dir = (argc > 2)
        ? argv[2]
        : qwen4_direct::fp8_path("reference/golden");

    std::printf("[PLE TEST] Loading Qwen4PleHost from %s ...\n", meta_path.c_str());
    const auto t_load0 = std::chrono::steady_clock::now();
    Qwen4PleHost ple(meta_path, "", /*pool_threads=*/16);
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_load0).count();
    std::printf("[PLE TEST] Loaded in %.2f ms | total_rows=%lld (%.2f GiB) | avx512vbmi=%s | eos=%d\n",
                load_ms,
                static_cast<long long>(ple.total_rows()),
                static_cast<double>(ple.total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                ple.using_avx512vbmi() ? "YES" : "NO",
                ple.eos_token_id());

    // -------------------------------------------------------------------------
    // 1. Exact bit-parity vs golden prefill (T=16)
    // -------------------------------------------------------------------------
    const auto prompt_tokens     = read_bin<int32_t>(golden_dir + "/prompt_tokens.bin");
    const auto ref_prefill_ids   = read_bin<int64_t>(golden_dir + "/raw/prefill_L1_ple_ngram_ids.bin");
    const auto ref_prefill_eple  = read_bin<uint16_t>(golden_dir + "/raw/prefill_L1_e_ple.bin");
    const auto ref_prefill_ctx   = read_bin<int64_t>(golden_dir + "/raw/prefill_L1_ple_ngram_context.bin");
    require(prompt_tokens.size() == 16, "prompt_tokens.size() == 16");
    require(ref_prefill_ids.size() == 16 * kPleNumHeads, "ref_prefill_ids.size() == 256");
    require(ref_prefill_eple.size() == 16 * kPleEmbedDim, "ref_prefill_eple.size() == 32768");
    require(ref_prefill_ctx.size() == 2, "ref_prefill_ctx.size() == 2");

    std::vector<int64_t> got_prefill_ids(16 * kPleNumHeads, -1);
    std::vector<uint16_t> got_prefill_eple(16 * kPleEmbedDim, 0);
    int32_t prefill_next_ctx[2] = {0, 0};

    ple.compute_ngram_ids(prompt_tokens.data(), 16, nullptr, got_prefill_ids.data(), prefill_next_ctx);
    size_t id_diffs = 0;
    for (size_t i = 0; i < ref_prefill_ids.size(); ++i) {
        if (got_prefill_ids[i] != ref_prefill_ids[i]) {
            if (id_diffs < 5) {
                std::fprintf(stderr, "  id diff at %zu: got=%lld ref=%lld\n",
                             i, static_cast<long long>(got_prefill_ids[i]), static_cast<long long>(ref_prefill_ids[i]));
            }
            ++id_diffs;
        }
    }
    require(id_diffs == 0, "prefill_L1_ple_ngram_ids 0 diffs");
    require(prefill_next_ctx[0] == static_cast<int32_t>(ref_prefill_ctx[0]) &&
            prefill_next_ctx[1] == static_cast<int32_t>(ref_prefill_ctx[1]),
            "prefill_L1_ple_ngram_context exact match");

    int32_t gather_next_ctx[2] = {0, 0};
    ple.gather_bf16(prompt_tokens.data(), 16, nullptr, got_prefill_eple.data(), gather_next_ctx);
    size_t prefill_bit_diffs = 0;
    for (size_t i = 0; i < ref_prefill_eple.size(); ++i) {
        if (got_prefill_eple[i] != ref_prefill_eple[i]) ++prefill_bit_diffs;
    }
    require(prefill_bit_diffs == 0, "prefill_L1_e_ple 0 bit diffs");
    require(gather_next_ctx[0] == prefill_next_ctx[0] && gather_next_ctx[1] == prefill_next_ctx[1],
            "gather_bf16 next_ctx exact match");
    std::printf("[PASS] Golden prefill (T=16): ngram_ids=0/256 diffs, e_ple=0/32768 bit diffs, ctx=[%d, %d] exact!\n",
                gather_next_ctx[0], gather_next_ctx[1]);

    // -------------------------------------------------------------------------
    // 2. Exact bit-parity vs golden decode1 (T=1)
    // -------------------------------------------------------------------------
    const auto pre_dec1_ctx     = read_bin<int64_t>(golden_dir + "/raw/pre_decode1_L1_ple_ngram_context.bin");
    const auto dec1_tok         = read_bin<int32_t>(golden_dir + "/raw/decode1_input_token.bin");
    const auto ref_dec1_ids     = read_bin<int64_t>(golden_dir + "/raw/decode1_L1_ple_ngram_ids.bin");
    const auto ref_dec1_eple    = read_bin<uint16_t>(golden_dir + "/raw/decode1_L1_e_ple.bin");
    const auto ref_dec1_ctx     = read_bin<int64_t>(golden_dir + "/raw/decode1_L1_ple_ngram_context.bin");
    require(pre_dec1_ctx.size() == 2 && dec1_tok.size() == 1, "decode1 inputs");

    int32_t init_dec1_ctx[2] = {static_cast<int32_t>(pre_dec1_ctx[0]), static_cast<int32_t>(pre_dec1_ctx[1])};
    std::vector<int64_t> got_dec1_ids(kPleNumHeads, -1);
    std::vector<uint16_t> got_dec1_eple(kPleEmbedDim, 0);
    int32_t got_dec1_ctx[2] = {0, 0};

    ple.compute_ngram_ids(dec1_tok.data(), 1, init_dec1_ctx, got_dec1_ids.data(), got_dec1_ctx);
    require(std::memcmp(got_dec1_ids.data(), ref_dec1_ids.data(), kPleNumHeads * sizeof(int64_t)) == 0,
            "decode1_L1_ple_ngram_ids 0 diffs");
    require(got_dec1_ctx[0] == static_cast<int32_t>(ref_dec1_ctx[0]) &&
            got_dec1_ctx[1] == static_cast<int32_t>(ref_dec1_ctx[1]),
            "decode1_L1_ple_ngram_context exact match");

    ple.gather_bf16(dec1_tok.data(), 1, init_dec1_ctx, got_dec1_eple.data(), got_dec1_ctx);
    size_t dec1_bit_diffs = 0;
    for (size_t i = 0; i < ref_dec1_eple.size(); ++i) {
        if (got_dec1_eple[i] != ref_dec1_eple[i]) ++dec1_bit_diffs;
    }
    require(dec1_bit_diffs == 0, "decode1_L1_e_ple 0 bit diffs");
    std::printf("[PASS] Golden decode1 (T=1, tok=%d): ngram_ids=0/16 diffs, e_ple=0/2048 bit diffs, ctx=[%d, %d] exact!\n",
                dec1_tok[0], got_dec1_ctx[0], got_dec1_ctx[1]);

    // -------------------------------------------------------------------------
    // 3. prefill(12) + decode(4) context handoff + speculative snapshot/rollback
    // -------------------------------------------------------------------------
    {
        PleSlotContext slot;
        std::vector<uint16_t> split_batched(16 * kPleEmbedDim, 0);
        ple.gather_slot_bf16(slot, prompt_tokens.data(), 12, split_batched.data());
        // Test speculative snapshot + bad draft + rollback before real decode(4)
        slot.snapshot();
        const int32_t bogus_draft[3] = {12345, 67890, kPleEosTokenId};
        std::vector<uint16_t> bogus_out(3 * kPleEmbedDim, 0);
        ple.gather_slot_bf16(slot, bogus_draft, 3, bogus_out.data());
        slot.rollback();
        require(slot.ctx[0] == prompt_tokens[10] && slot.ctx[1] == prompt_tokens[11], "rollback restores exact ctx");
        ple.gather_slot_bf16(slot, prompt_tokens.data() + 12, 4, split_batched.data() + 12 * kPleEmbedDim);
        require(split_batched == ref_prefill_eple, "prefill(12) + decode(4) matches prefill(16) bit-for-bit");
        require(slot.ctx[0] == gather_next_ctx[0] && slot.ctx[1] == gather_next_ctx[1], "split final ctx matches");

        // Also test prefill(12) + 4 x decode(1)
        slot.reset();
        std::vector<uint16_t> split_step1(16 * kPleEmbedDim, 0);
        ple.gather_slot_bf16(slot, prompt_tokens.data(), 12, split_step1.data());
        for (int s = 12; s < 16; ++s) {
            ple.gather_slot_bf16(slot, prompt_tokens.data() + s, 1, split_step1.data() + s * kPleEmbedDim);
        }
        require(split_step1 == ref_prefill_eple, "prefill(12) + 4x decode(1) matches prefill(16) bit-for-bit");
        std::printf("[PASS] Context handoff: prefill(12)+decode(4), prefill(12)+4x decode(1), and snapshot/rollback 0 bit diffs!\n");
    }

    // -------------------------------------------------------------------------
    // 4. EOS clamping at segment boundaries & single-vs-multi-thread equivalence
    // -------------------------------------------------------------------------
    {
        const int32_t E = kPleEosTokenId;
        const std::vector<int32_t> seg_seq = {760, 6511, E, 9338, 369, 11751, E, E, 25358, 13};
        const int N = static_cast<int>(seg_seq.size());
        std::vector<uint16_t> full_out(N * kPleEmbedDim);
        ple.gather_bf16(seg_seq.data(), N, nullptr, full_out.data());

        // Segment 2 starts at index 3: [9338, 369, 11751] -> MUST equal fresh lookup from {EOS, EOS}!
        std::vector<uint16_t> fresh_seg2(3 * kPleEmbedDim);
        ple.gather_bf16(seg_seq.data() + 3, 3, nullptr, fresh_seg2.data());
        require(std::memcmp(full_out.data() + 3 * kPleEmbedDim, fresh_seg2.data(), 3 * kPleEmbedDim * sizeof(uint16_t)) == 0,
                "EOS clamping after single EOS matches fresh sequence");

        // Segment 3 starts at index 8: [25358, 13] after double EOS -> MUST equal fresh lookup!
        std::vector<uint16_t> fresh_seg3(2 * kPleEmbedDim);
        ple.gather_bf16(seg_seq.data() + 8, 2, nullptr, fresh_seg3.data());
        require(std::memcmp(full_out.data() + 8 * kPleEmbedDim, fresh_seg3.data(), 2 * kPleEmbedDim * sizeof(uint16_t)) == 0,
                "EOS clamping after double EOS matches fresh sequence");

        // Chunked handoff right across EOS boundary (split at 2, 3, 4)
        for (int split : {1, 2, 3, 4, 7, 8}) {
            std::vector<uint16_t> chunked(N * kPleEmbedDim);
            int32_t c[2] = {E, E};
            ple.gather_bf16(seg_seq.data(), split, c, chunked.data(), c);
            ple.gather_bf16(seg_seq.data() + split, N - split, c, chunked.data() + split * kPleEmbedDim, c);
            require(chunked == full_out, "chunked handoff across EOS boundary bit-exact");
        }

        // Single-thread vs 16-thread bit-exactness on T=512 with embedded EOS tokens
        std::vector<int32_t> big_toks(512);
        for (int i = 0; i < 512; ++i) {
            big_toks[i] = (i % 73 == 0) ? E : ((i * 7919 + 17) % 248000);
        }
        std::vector<uint16_t> out_1t(512 * kPleEmbedDim), out_16t(512 * kPleEmbedDim);
        int32_t ctx_1t[2], ctx_16t[2];
        ple.gather_bf16(big_toks.data(), 512, nullptr, out_1t.data(), ctx_1t, /*num_threads=*/1);
        ple.gather_bf16(big_toks.data(), 512, nullptr, out_16t.data(), ctx_16t, /*num_threads=*/16);
        require(out_1t == out_16t, "T=512 16-thread matches 1-thread bit-for-bit");
        require(ctx_1t[0] == ctx_16t[0] && ctx_1t[1] == ctx_16t[1], "T=512 next_ctx exact");
        std::printf("[PASS] EOS clamping across single/double EOS + chunked boundaries + T=512 MT parity 0 bit diffs!\n");
    }

    // -------------------------------------------------------------------------
    // 5. Latency benchmarks: T = 1, 5, 8, 512, 2048
    // -------------------------------------------------------------------------
    std::printf("\n[BENCH] Qwen4PleHost::gather_bf16 latency (AVX-512VBMI=%s, pool=16T):\n",
                ple.using_avx512vbmi() ? "ON" : "OFF");
    const int bench_Ts[] = {1, 5, 8, 512, 2048};
    for (int T : bench_Ts) {
        std::vector<int32_t> toks(static_cast<size_t>(T));
        for (int i = 0; i < T; ++i) {
            toks[i] = static_cast<int32_t>((static_cast<uint64_t>(i) * 2654435761ull + 101ull) % 248000ull);
        }
        std::vector<uint16_t> out(static_cast<size_t>(T) * kPleEmbedDim);
        int32_t ctx[2] = {760, 6511};

        // Warmup (loads these working-set pages into RAM & warms thread pool)
        const int warmup = (T <= 16) ? 200 : 20;
        const int iters  = (T <= 16) ? 2000 : 200;
        for (int w = 0; w < warmup; ++w) {
            ple.gather_bf16(toks.data(), T, ctx, out.data(), nullptr);
        }
        std::vector<double> us(static_cast<size_t>(iters));
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            ple.gather_bf16(toks.data(), T, ctx, out.data(), nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        std::sort(us.begin(), us.end());
        const double p50 = us[us.size() / 2];
        const double p95 = us[(us.size() * 95) / 100];
        const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
        std::printf("  T=%4d (warm) | median=%7.2f us | mean=%7.2f us | p95=%7.2f us | %.2f us/tok\n",
                    T, p50, mean, p95, p50 / static_cast<double>(T));
    }

    // Also measure distinct-token DRAM-random lookup latency (pre-faulted into RAM, zero L1/L2 reuse across iters)
    std::printf("\n[BENCH] Qwen4PleHost::gather_bf16 DRAM-random (distinct tokens each call, pre-faulted in RAM):\n");
    for (int T : {1, 5, 8}) {
        constexpr int kRandIters = 1000;
        std::vector<int32_t> stream(static_cast<size_t>(kRandIters * T));
        for (size_t i = 0; i < stream.size(); ++i) {
            stream[i] = static_cast<int32_t>((i * 1103515245ull + 12345ull) % 248000ull);
        }
        std::vector<uint16_t> out(static_cast<size_t>(T) * kPleEmbedDim);
        // Pre-fault pages into host page cache once (not L1/L2 — 1000*8*16 = 128K distinct 128B rows >> LLC!)
        int32_t ctx[2] = {760, 6511};
        for (int it = 0; it < kRandIters; ++it) {
            ple.gather_bf16(stream.data() + it * T, T, ctx, out.data(), ctx);
        }
        std::vector<double> us(kRandIters);
        ctx[0] = 760; ctx[1] = 6511;
        for (int it = 0; it < kRandIters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            ple.gather_bf16(stream.data() + it * T, T, ctx, out.data(), ctx);
            const auto t1 = std::chrono::steady_clock::now();
            us[it] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        std::sort(us.begin(), us.end());
        const double p50 = us[us.size() / 2];
        const double p95 = us[(us.size() * 95) / 100];
        const double mean = std::accumulate(us.begin(), us.end(), 0.0) / static_cast<double>(us.size());
        std::printf("  T=%4d (DRAM) | median=%7.2f us | mean=%7.2f us | p95=%7.2f us | %.2f us/tok\n",
                    T, p50, mean, p95, p50 / static_cast<double>(T));
    }

    std::printf("\n[ALL PLE HOST TESTS PASSED]\n");
    return 0;
}
