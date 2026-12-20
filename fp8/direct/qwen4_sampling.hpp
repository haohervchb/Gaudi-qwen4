// SPDX-License-Identifier: Apache-2.0
// Fast AVX-512 Sampling, Exact Lossless Speculative Verification & O(1) Suffix Lookup
// for Qwen4-35B-A3B-FP8 (V = 248320, 100% CPU-only C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwen4_direct {

struct SamplingParams {
    float temperature = 0.0f;         // <= 0 -> greedy lowest-index argmax
    float top_p = 1.0f;               // (0, 1]; 1.0 disables nucleus filtering
    int32_t top_k = 0;                // <= 0 disables top-k filtering
    float min_p = 0.0f;               // [0, 1); keeps tokens with prob >= min_p * max_prob
    float presence_penalty = 0.0f;    // subtracted from logit of unique history tokens
    float repetition_penalty = 1.0f;  // != 1.0: logit > 0 ? logit / rep : logit * rep (unique history tokens)
    uint64_t seed = 0;                // deterministic SplitMix64 seed
};

// Compact normalized sparse probability distribution (e.g. post-filtered target or draft distribution).
struct SparseProbDist {
    struct Entry {
        int32_t id = 0;
        double prob = 0.0;
    };

    std::vector<Entry> entries;  // probabilities sum to 1.0
    int32_t argmax_id = 0;
    bool sorted_by_id = false;

    double prob_of(int32_t token_id) const noexcept;
    int32_t sample(double u01) const noexcept;
    void sort_by_id();
};

// Result of verifying a linear draft chain `draft_ids[0..K-1]` against `K + 1` target positions.
struct SpecVerifyOutput {
    int32_t accepted_count = 0;    // 0 .. K
    int32_t bonus_token = 0;       // target correction token (if rejected) or bonus token (if all K accepted)
    std::vector<int32_t> emitted;  // [draft_0, ..., draft_{accepted_count-1}, bonus_token] (len = accepted_count + 1)
};

// Deterministic 53-bit uniform double in [0, 1) keyed by (seed, step_pos, salt).
double deterministic_uniform01(uint64_t seed, uint64_t step_pos, uint64_t salt = 0) noexcept;

// Exact lowest-index argmax over F32 or BF16 logits (AVX-512 accelerated when supported).
int32_t argmax_f32(const float* logits, int V, float* out_max = nullptr) noexcept;
int32_t argmax_bf16(const uint16_t* logits_bf16, int V, float* out_max = nullptr) noexcept;

// Build normalized sparse filtered distribution (penalties -> temperature -> top_k -> softmax -> min_p -> top_p).
// When `params.temperature <= 0.0f`, returns a single point-mass entry at exact argmax.
SparseProbDist build_filtered_dist_f32(const float* logits,
                                       int V,
                                       const SamplingParams& params,
                                       std::span<const int32_t> history_tokens = {});

SparseProbDist build_filtered_dist_bf16(const uint16_t* logits_bf16,
                                        int V,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history_tokens = {});

// Build normalized sparse filtered distribution directly from pre-extracted Top-K candidates
// (e.g. GPU-side Top-64 or DFlash2 Top-16). If `penalties_already_applied` is true, skips re-applying
// presence/repetition penalties (used when GPU kernel already penalized full vocab before Top-K).
SparseProbDist build_filtered_dist_topk(const int32_t* topk_ids,
                                        const float* topk_logits,
                                        int K_top,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history_tokens = {},
                                        bool penalties_already_applied = false);

// Fast AVX-512 logit processing & token sampling over V = 248320 (< 50 us per token).
int32_t sample_token_f32(const float* logits,
                         int V,
                         const SamplingParams& params,
                         uint64_t step_pos = 0,
                         std::span<const int32_t> history_tokens = {});

int32_t sample_token_bf16(const uint16_t* logits_bf16,
                          int V,
                          const SamplingParams& params,
                          uint64_t step_pos = 0,
                          std::span<const int32_t> history_tokens = {});

// Greedy speculative chain verification:
// `draft_ids` has length K, `target_argmax` has length K + 1.
SpecVerifyOutput verify_speculative_greedy(const int32_t* draft_ids,
                                           int K,
                                           const int32_t* target_argmax);

// Exact lossless speculative rejection on pre-built target distributions `target_dists[0..K]` (len K + 1)
// and optional draft distributions `draft_dists[0..K-1]` (nullptr => deterministic draft q_i(d_i) = 1).
SpecVerifyOutput verify_speculative_chain_dists(const int32_t* draft_ids,
                                                int K,
                                                const SparseProbDist* target_dists,
                                                const SparseProbDist* draft_dists,
                                                uint64_t seed,
                                                uint64_t base_pos = 0);

// Exact lossless speculative chain verification directly over `(K + 1) x V` target logits:
// - Greedy fast-path when `params.temperature <= 0.0f` (lazy row evaluation, stops on first mismatch).
// - Lossless stochastic rejection when `params.temperature > 0.0f` (supports both stochastic
//   `draft_dists` and deterministic `draft_dists == nullptr`, plus rolling history penalties).
SpecVerifyOutput verify_speculative_chain(const int32_t* draft_ids,
                                          int K,
                                          const float* target_logits_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos = 0,
                                          const SparseProbDist* draft_dists = nullptr,
                                          std::span<const int32_t> history_tokens = {});

SpecVerifyOutput verify_speculative_chain_bf16(const int32_t* draft_ids,
                                               int K,
                                               const uint16_t* target_logits_bf16_rows,
                                               int V,
                                               const SamplingParams& params,
                                               uint64_t base_pos = 0,
                                               const SparseProbDist* draft_dists = nullptr,
                                               std::span<const int32_t> history_tokens = {});

// Exact Lossless Block Verification (Sun et al., 2024, arXiv:2403.10444 Algorithm 2;
// equivalent to SGLang `--speculative-use-block-verification`):
// Maximizes expected accepted length over joint draft blocks while preserving 100% exact
// target sequence distribution. Strictly >= token-by-token verification when `draft_dists != nullptr`.
SpecVerifyOutput verify_speculative_block_dists(const int32_t* draft_ids,
                                                int K,
                                                const SparseProbDist* target_dists,
                                                const SparseProbDist* draft_dists,
                                                uint64_t seed,
                                                uint64_t base_pos = 0);

SpecVerifyOutput verify_speculative_block(const int32_t* draft_ids,
                                          int K,
                                          const float* target_logits_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos = 0,
                                          const SparseProbDist* draft_dists = nullptr,
                                          std::span<const int32_t> history_tokens = {});

SpecVerifyOutput verify_speculative_block_bf16(const int32_t* draft_ids,
                                               int K,
                                               const uint16_t* target_logits_bf16_rows,
                                               int V,
                                               const SamplingParams& params,
                                               uint64_t base_pos = 0,
                                               const SparseProbDist* draft_dists = nullptr,
                                               std::span<const int32_t> history_tokens = {});

// Exact Lossless Block Verification directly on GPU-extracted Top-K rows (`[K + 1, K_top]`, e.g. K_top = 64).
// 100% mathematically identical to full-vocab verification whenever `params.top_k in [1..K_top]`
// (and `penalties_already_applied == true` or no penalties active), executing in < 5 us on CPU!
SpecVerifyOutput verify_speculative_block_topk(const int32_t* draft_ids,
                                               int K,
                                               const int32_t* topk_ids_rows,
                                               const float* topk_logits_rows,
                                               int K_top,
                                               const SamplingParams& params,
                                               uint64_t base_pos = 0,
                                               const SparseProbDist* draft_dists = nullptr,
                                               std::span<const int32_t> history_tokens = {},
                                               bool penalties_already_applied = false);

// Lightweight O(1) rolling-hash n-gram/suffix drafter for prompt-copying & code-editing workloads.
class CppSuffixLookup {
public:
    explicit CppSuffixLookup(int min_ngram = 2, int max_ngram = 6, size_t table_bits = 16);

    void reset() noexcept;
    void append(int32_t token);
    void append(const int32_t* tokens, size_t count);
    void truncate(size_t new_len);

    size_t size() const noexcept { return tokens_.size(); }
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    // Propose up to `max_draft_tokens` continuation tokens matching the longest prior suffix
    // in `[min_ngram .. max_ngram]`. Returns count written (`0 .. max_draft_tokens`).
    int draft(int max_draft_tokens,
              int32_t* out_draft_ids,
              int* out_matched_ngram = nullptr) const noexcept;

    // Propose up to `max_draft_tokens` continuation tokens for virtual sequence
    // `tokens_ ++ extra_prefix[0..extra_len)` without mutating the suffix index.
    int draft_with_prefix(const int32_t* extra_prefix,
                          size_t extra_len,
                          int max_draft_tokens,
                          int32_t* out_draft_ids,
                          int* out_matched_ngram = nullptr) const noexcept;

private:
    struct Slot {
        uint64_t key = 0;
        uint32_t epoch = 0;
        uint32_t pos = 0;       // latest 1-based end index (`tokens_[pos - n .. pos - 1]`)
        uint32_t prev_pos = 0;  // prior 1-based end index
    };

    void index_ending_at(size_t end_pos) noexcept;
    static uint64_t hash_ngram_ptr(const int32_t* ptr, int n) noexcept;
    uint64_t hash_ngram(size_t end_pos, int n) const noexcept;
    void insert_key(uint64_t key, uint32_t end_pos) noexcept;
    uint32_t lookup_prior_ptr(uint64_t key, const int32_t* suf, int n, size_t max_end_excl) const noexcept;
    uint32_t lookup_prior(uint64_t key, int n, size_t cur_len) const noexcept;

    int min_ngram_ = 2;
    int max_ngram_ = 6;
    size_t mask_ = 0;
    uint32_t epoch_ = 1;
    std::vector<Slot> table_;
    std::vector<int32_t> tokens_;
};

}  // namespace qwen4_direct
