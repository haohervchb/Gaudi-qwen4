// SPDX-License-Identifier: Apache-2.0
// Production Host-RAM PLE (Position-Learning Enhancement) N-gram Table Lookup Module
// for Qwen4-35B-A3B-FP8 (100% CPU-only C++20, AVX-512VBMI LUT + Reusable Worker Pool).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace qwen4_direct {

inline constexpr int kPleNgramSize      = 3;
inline constexpr int kPleHeadsPerNgram  = 8;
inline constexpr int kPleNumHeads       = 16;   // (ngram_size - 1) * heads_per_ngram
inline constexpr int kPleHeadDim        = 128;
inline constexpr int kPleEmbedDim       = 2048; // kPleNumHeads * kPleHeadDim
inline constexpr int kPleContextLen     = 2;    // ngram_size - 1
inline constexpr int32_t kPleEosTokenId = 248044;

// Per-sequence 2-token rolling PLE n-gram context with speculative snapshot/rollback.
struct PleSlotContext {
    std::array<int32_t, kPleContextLen> ctx{kPleEosTokenId, kPleEosTokenId};
    std::array<int32_t, kPleContextLen> snapshot_ctx{kPleEosTokenId, kPleEosTokenId};
    bool has_snapshot = false;

    void reset(int32_t eos_id = kPleEosTokenId) noexcept {
        ctx = {eos_id, eos_id};
        snapshot_ctx = {eos_id, eos_id};
        has_snapshot = false;
    }

    void snapshot() noexcept {
        snapshot_ctx = ctx;
        has_snapshot = true;
    }

    void rollback() noexcept {
        if (has_snapshot) {
            ctx = snapshot_ctx;
            has_snapshot = false;
        }
    }

    void commit() noexcept {
        has_snapshot = false;
    }
};

// Memory-mapped Host-RAM PLE n-gram FP8 table (`ple_ngram_fp8.bin` + `ple_ngram_meta.json`).
// Thread-safe for concurrent read-only calls to `compute_ngram_ids` and `gather_bf16`.
class Qwen4PleHost {
public:
    // Load metadata JSON (`ple_ngram_meta.json`) and mmap the flat raw OCP FP8 table (`ple_ngram_fp8.bin`).
    // If `bin_path` is empty, uses `binary_path` from metadata (or `binary_file` relative to meta JSON dir).
    // `pool_threads`: number of reusable worker threads for `T > 16` prefill batches (default 16).
    explicit Qwen4PleHost(const std::string& meta_json_path,
                          const std::string& bin_path = "",
                          int pool_threads = 16,
                          bool madvise_willneed = false);

    ~Qwen4PleHost();

    Qwen4PleHost(const Qwen4PleHost&) = delete;
    Qwen4PleHost& operator=(const Qwen4PleHost&) = delete;
    Qwen4PleHost(Qwen4PleHost&&) = delete;
    Qwen4PleHost& operator=(Qwen4PleHost&&) = delete;

    // Exact EOS-clamped bigram + trigram SplitMix64 hash -> `[T, 16]` int64 global row indices.
    // Matches `qwen4/reference/qwen4_ref.py:PLELayer.compute_ngram_ids` bit-for-bit.
    // If `prev_ctx == nullptr`, uses `{eos_token_id_, eos_token_id_}`.
    // If `next_ctx != nullptr`, writes the trailing 2-token context after processing `token_ids[0..T-1]`.
    void compute_ngram_ids(const int32_t* token_ids,
                           int T,
                           const int32_t prev_ctx[2],
                           int64_t* out_ids_t16,
                           int32_t next_ctx[2] = nullptr) const;

    // Compute EOS-clamped n-gram IDs, prefetch all row cache lines, and LUT-gather BF16 embeddings
    // into `out_e_ple_bf16` (`[T, 2048]` row-major uint16 BF16).
    // - `T <= 16` or `num_threads == 1`: zero-overhead single-threaded path with upfront prefetch + AVX-512VBMI LUT.
    // - `T > 16`: dispatches across the reusable thread pool (`num_threads <= 0` uses all pool threads).
    void gather_bf16(const int32_t* token_ids,
                     int T,
                     const int32_t prev_ctx[2],
                     uint16_t* out_e_ple_bf16,
                     int32_t next_ctx[2] = nullptr,
                     int num_threads = 0) const;

    // Convenience overload updating a `PleSlotContext` in-place.
    void gather_slot_bf16(PleSlotContext& slot,
                          const int32_t* token_ids,
                          int T,
                          uint16_t* out_e_ple_bf16,
                          int num_threads = 0) const {
        gather_bf16(token_ids, T, slot.ctx.data(), out_e_ple_bf16, slot.ctx.data(), num_threads);
    }

    // Gather BF16 embeddings from precomputed `[T, 16]` row indices.
    void gather_from_ids_bf16(const int64_t* ids_t16,
                              int T,
                              uint16_t* out_e_ple_bf16,
                              int num_threads = 0) const;

    // Metadata accessors
    int32_t eos_token_id() const noexcept { return eos_token_id_; }
    int64_t total_rows() const noexcept { return total_rows_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    float weight_scale() const noexcept { return weight_scale_; }
    bool using_avx512vbmi() const noexcept { return use_avx512vbmi_; }
    const std::array<int64_t, kPleNgramSize>& multipliers() const noexcept { return multipliers_; }
    const std::array<int64_t, kPleNumHeads>& vocab_sizes() const noexcept { return vocab_sizes_; }
    const std::array<int64_t, kPleNumHeads>& offsets() const noexcept { return offsets_; }
    const std::array<uint16_t, 256>& lut_bf16() const noexcept { return lut_bf16_; }
    const uint8_t* table_data() const noexcept { return mapped_; }

private:
    struct WorkerPool;

    void hash_token_16(int32_t c0, int32_t c1, int32_t c2, int64_t out_ids[kPleNumHeads]) const noexcept;
    void convert_row_128(const uint8_t* src128, uint16_t* dst128) const noexcept;
    void gather_range_single(const int32_t* token_ids,
                             int T,
                             const int32_t prev_ctx[2],
                             int t_begin,
                             int t_end,
                             uint16_t* out_e_ple_bf16) const noexcept;
    void gather_ids_range_single(const int64_t* ids_t16,
                                 int t_begin,
                                 int t_end,
                                 uint16_t* out_e_ple_bf16) const noexcept;

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    uint64_t total_bytes_ = 0;
    int64_t total_rows_ = 0;
    int32_t eos_token_id_ = kPleEosTokenId;
    float weight_scale_ = 0.0f;

    std::array<int64_t, kPleNgramSize> multipliers_{};
    std::array<int64_t, kPleNumHeads> vocab_sizes_{};
    std::array<int64_t, kPleNumHeads> offsets_{};
    alignas(64) std::array<uint16_t, 256> lut_bf16_{};
    alignas(64) std::array<uint8_t, 128> lut_lo_128_{};
    alignas(64) std::array<uint8_t, 128> lut_hi_128_{};
    bool use_avx512vbmi_ = false;

    mutable std::unique_ptr<WorkerPool> pool_;
};

}  // namespace qwen4_direct
