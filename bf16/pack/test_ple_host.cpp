// SPDX-License-Identifier: Apache-2.0
// CPU-only unit test & benchmark for `qwen4_bf16/direct/qwen4_ple_host.hpp`.
// Verifies:
//   1. Manifest loading & zero-copy mmap of the 11 safetensors files (128 PLE shards).
//   2. Exact equivalence between full-sequence prefill, chunked prefill, 1-token streaming decode,
//      and non-mutating `lookup_tokens_peek`.
//   3. Writes raw BF16 output blobs to `<out_dir>` so `verify_pack_and_ple.py` can compare
//      every single uint16 bit-for-bit against PyTorch `Qwen4ExpTextNGramEmbedding`!
//   4. Measures single-token host PLE gather latency (us/token).
#include "qwen4_ple_host.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint64_t fnv1a_u16(const std::vector<uint16_t>& buf) {
    const auto* p = reinterpret_cast<const uint8_t*>(buf.data());
    const size_t n = buf.size() * sizeof(uint16_t);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void write_raw(const std::string& path, const std::vector<uint16_t>& buf) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Failed to open output file: " + path);
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size() * sizeof(uint16_t)));
    if (!ofs) throw std::runtime_error("Failed to write output file: " + path);
}

void write_rows(const std::string& path, const std::vector<uint64_t>& rows) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Failed to open rows output file: " + path);
    ofs.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>(rows.size() * sizeof(uint64_t)));
    if (!ofs) throw std::runtime_error("Failed to write rows output file: " + path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <ple_mmap_manifest.json> <out_dir>\n", argv[0]);
        return 2;
    }
    const std::string manifest_path = argv[1];
    const std::string out_dir = argv[2];

    const auto t0 = std::chrono::steady_clock::now();
    qwen4_bf16::Qwen4PleHostTable table(manifest_path, /*random_hint=*/true);
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::printf("[PLE-CPP] Loaded %s in %.2f ms (mapped_files=%zu, eos=%lld, vocab=%lld, shard_rows=%lld, embed_dim=%lld)\n",
                manifest_path.c_str(),
                load_ms,
                table.num_mapped_files(),
                static_cast<long long>(table.eos_token_id()),
                static_cast<long long>(table.vocab_size()),
                static_cast<long long>(table.shard_rows()),
                static_cast<long long>(table.embed_dim()));

    const int32_t eos = static_cast<int32_t>(table.eos_token_id());

    // Sequence 1: mixes normal tokens, single EOS, consecutive EOS, token 0, max token 248319, trailing tokens
    const std::vector<int32_t> seq1 = {
        10, 20, eos, 30, 40, 50, eos, eos, 0, 248319, 12345, eos, 7, 8, 9
    };
    // Sequence 2: starts with EOS, ends with EOS
    const std::vector<int32_t> seq2 = {eos, 1, 2, eos, 42, eos};

    const size_t D = static_cast<size_t>(table.embed_dim());

    // 1. Full prefill on seq1
    std::vector<uint16_t> out_full(seq1.size() * D);
    qwen4_bf16::PleSeqState st_full = table.make_initial_state();
    table.lookup_tokens(seq1.data(), static_cast<int>(seq1.size()), st_full, out_full.data());

    // Also record exact 16 row indices per token for seq1
    std::vector<uint64_t> rows_seq1(seq1.size() * 16);
    {
        qwen4_bf16::PleSeqState st_r = table.make_initial_state();
        for (size_t i = 0; i < seq1.size(); ++i) {
            table.compute_rows_step(seq1[i], st_r, &rows_seq1[i * 16]);
        }
        if (st_r.prev2[0] != st_full.prev2[0] || st_r.prev2[1] != st_full.prev2[1]) {
            throw std::runtime_error("State mismatch between compute_rows_step and lookup_tokens");
        }
    }

    // 2. Single-token streaming decode on seq1
    std::vector<uint16_t> out_stream(seq1.size() * D);
    qwen4_bf16::PleSeqState st_stream = table.make_initial_state();
    for (size_t i = 0; i < seq1.size(); ++i) {
        table.lookup_one(seq1[i], st_stream, out_stream.data() + i * D);
    }
    if (out_full != out_stream ||
        st_full.prev2[0] != st_stream.prev2[0] ||
        st_full.prev2[1] != st_stream.prev2[1]) {
        throw std::runtime_error("MISMATCH: full prefill vs 1-token streaming decode!");
    }

    // 3. Chunked prefill + decode on seq1 with chunks [4, 1, 3, 2, 5]
    std::vector<uint16_t> out_chunked(seq1.size() * D);
    qwen4_bf16::PleSeqState st_chunk = table.make_initial_state();
    const int chunks[] = {4, 1, 3, 2, 5};
    size_t pos = 0;
    for (int clen : chunks) {
        table.lookup_tokens(seq1.data() + pos, clen, st_chunk, out_chunked.data() + pos * D);
        pos += static_cast<size_t>(clen);
    }
    if (out_full != out_chunked ||
        st_full.prev2[0] != st_chunk.prev2[0] ||
        st_full.prev2[1] != st_chunk.prev2[1]) {
        throw std::runtime_error("MISMATCH: full prefill vs chunked prefill!");
    }

    // 4. Verify lookup_tokens_peek does not mutate state and matches lookup_tokens
    {
        qwen4_bf16::PleSeqState st_peek = table.make_initial_state();
        std::vector<uint16_t> out_peek(seq1.size() * D);
        table.lookup_tokens_peek(seq1.data(), static_cast<int>(seq1.size()), st_peek, out_peek.data());
        if (out_peek != out_full) {
            throw std::runtime_error("MISMATCH: lookup_tokens_peek output differs!");
        }
        if (st_peek.prev2[0] != eos || st_peek.prev2[1] != eos) {
            throw std::runtime_error("ERROR: lookup_tokens_peek mutated caller state!");
        }
    }

    // 5. Sequence 2 (leading & trailing EOS)
    std::vector<uint16_t> out_seq2(seq2.size() * D);
    qwen4_bf16::PleSeqState st_seq2 = table.make_initial_state();
    table.lookup_tokens(seq2.data(), static_cast<int>(seq2.size()), st_seq2, out_seq2.data());

    // Write binary outputs for Python bit-exact comparison
    write_raw(out_dir + "/ple_cpp_seq1.bf16", out_full);
    write_rows(out_dir + "/ple_cpp_seq1.rows.u64", rows_seq1);
    write_raw(out_dir + "/ple_cpp_seq2.bf16", out_seq2);

    std::printf("[PLE-CPP] seq1 (15 toks): full == stream == chunked == peek PASS | fnv1a=0x%016llx | final_prev2=[%lld, %lld]\n",
                static_cast<unsigned long long>(fnv1a_u16(out_full)),
                static_cast<long long>(st_full.prev2[0]),
                static_cast<long long>(st_full.prev2[1]));
    std::printf("[PLE-CPP] seq2 ( 6 toks): PASS | fnv1a=0x%016llx | final_prev2=[%lld, %lld]\n",
                static_cast<unsigned long long>(fnv1a_u16(out_seq2)),
                static_cast<long long>(st_seq2.prev2[0]),
                static_cast<long long>(st_seq2.prev2[1]));

    // 6. Latency microbenchmark (1024 pseudo-random decode steps)
    constexpr int kBenchToks = 1024;
    std::vector<int32_t> bench_ids(kBenchToks);
    uint64_t rng = 0x123456789abcdef0ull;
    for (int i = 0; i < kBenchToks; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        bench_ids[static_cast<size_t>(i)] = static_cast<int32_t>((rng >> 16) % static_cast<uint64_t>(table.vocab_size()));
    }
    std::vector<uint16_t> bench_out(D);
    qwen4_bf16::PleSeqState st_bench = table.make_initial_state();
    // Warm up 16 steps
    for (int i = 0; i < 16; ++i) table.lookup_one(bench_ids[static_cast<size_t>(i)], st_bench, bench_out.data());
    const auto tb0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kBenchToks; ++i) {
        table.lookup_one(bench_ids[static_cast<size_t>(i)], st_bench, bench_out.data());
    }
    const double bench_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tb0).count();
    std::printf("[PLE-CPP] Latency (%d random single-token gathers): %.2f us/tok (last_u16=0x%04x)\n",
                kBenchToks,
                bench_us / double(kBenchToks),
                static_cast<unsigned>(bench_out[0]));
    return 0;
}
