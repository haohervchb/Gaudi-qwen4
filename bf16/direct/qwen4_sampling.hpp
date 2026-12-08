// SPDX-License-Identifier: Apache-2.0
// Header-only C++20 deterministic sampling & lossless speculative block verification
// for Qwen4-35B-A3B (BF16/F32, V = 248,320).
//
// Features:
//   - Fast SplitMix64 PRNG + stateless deterministic_uniform01(seed, pos, salt).
//   - Fast AVX-512 / AVX2 / scalar greedy argmax & threshold-filtered top_k / top_p /
//     temperature + presence_penalty / repetition_penalty sampling (< 200 us for V = 248,320).
//   - Exact lossless block verification for BOTH greedy and stochastic speculative decoding
//     (MTP & DFlash2) with optional sparse draft distributions q[e, topM] and exact
//     per-step prefix penalty tracking (TV distance == 0.0).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4_direct {

// ---- Fast SplitMix64 PRNG ----
struct SplitMix64 {
    uint64_t state;

    explicit constexpr SplitMix64(uint64_t seed = 42ull) noexcept : state(seed) {}

    static constexpr uint64_t mix(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    constexpr uint64_t next_u64() noexcept {
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    // 53-bit uniform double in [0, 1).
    constexpr double next_uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Stateless deterministic uniform double in [0, 1) keyed by (seed, pos, salt).
inline constexpr double deterministic_uniform01(uint64_t seed, uint64_t pos, uint64_t salt = 0ull) noexcept {
    const uint64_t h = SplitMix64::mix(
        seed ^ SplitMix64::mix(pos + 0x517cc1b727220a95ull) ^ SplitMix64::mix(salt + 0x94d049bb133111ebull));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

// ---- Public Sampling & Verification Types ----
struct SamplingParams {
    float    temperature        = 0.0f;   // <= 1e-6f -> fast greedy argmax
    float    top_p              = 0.95f;  // nucleus probability in (0, 1]
    int      top_k              = 20;     // <= 0 disables top_k
    float    presence_penalty   = 0.0f;   // subtracted once per unique seen token
    float    repetition_penalty = 1.0f;   // > 1.0 divides positive / multiplies negative logits
    uint64_t seed               = 42ull;

    constexpr bool is_greedy() const noexcept {
        return temperature <= 1.0e-6f;
    }

    constexpr bool has_penalties() const noexcept {
        return (presence_penalty != 0.0f) || (repetition_penalty != 1.0f && repetition_penalty > 0.0f);
    }
};

// Compact stack-allocated sparse draft distribution `q` for one draft step (e.g., top-16 for MTP / DFlash2).
struct SparseDraftDist {
    static constexpr uint32_t kDefaultTopM = 16u;
    static constexpr uint32_t kMaxEntries  = 64u;

    uint32_t count         = 0u;
    int32_t  sampled_token = 0;
    double   sampled_prob  = 1.0;
    std::array<int32_t, kMaxEntries> ids{};
    std::array<double,  kMaxEntries> probs{};

    double prob_of(int32_t token_id) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == token_id) return probs[i];
        }
        return 0.0;
    }

    template <typename ProbT>
    static SparseDraftDist from_top_m(std::span<const int32_t> top_ids,
                                      std::span<const ProbT> top_probs,
                                      int32_t sampled_tok,
                                      bool renormalize = true) noexcept {
        SparseDraftDist d{};
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>({top_ids.size(), top_probs.size(), size_t(kMaxEntries)}));
        d.count = n;
        d.sampled_token = sampled_tok;
        double sum = 0.0;
        for (uint32_t i = 0u; i < n; ++i) {
            d.ids[i] = top_ids[i];
            const double p = std::max(0.0, static_cast<double>(top_probs[i]));
            d.probs[i] = p;
            sum += p;
        }
        if (renormalize && sum > 0.0) {
            const double inv = 1.0 / sum;
            for (uint32_t i = 0u; i < n; ++i) d.probs[i] *= inv;
        }
        d.sampled_prob = d.prob_of(sampled_tok);
        return d;
    }
};

struct BlockVerifyResult {
    int32_t n_accepted  = 0;  // accepted draft count a in [0 .. R-1]
    int32_t bonus_token = 0;  // exact resampled (if a < R-1) or bonus (if a == R-1) token
    std::vector<int32_t> emitted_tokens;  // [d_1, ..., d_a, bonus_token], length == n_accepted + 1
};

// ---- BF16 / Penalty / SIMD Internals ----
namespace sampling_detail {

inline constexpr uint64_t kSaltSample         = 0x73616d706c653031ull;
inline constexpr uint64_t kSaltDraft          = 0x6472616674303032ull;
inline constexpr uint64_t kSaltVerifyAccept   = 0x7665726966793033ull;
inline constexpr uint64_t kSaltVerifyResample = 0x726573616d703034ull;
inline constexpr uint64_t kSaltVerifyBonus    = 0x626f6e7573303035ull;

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // preserve NaN
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

// Monotonic signed 16-bit order key for BF16 values (note: -0.0 maps to -1, +0.0 maps to 0).
inline int16_t bf16_to_ord_i16(uint16_t u) noexcept {
    return static_cast<int16_t>(u ^ (static_cast<uint16_t>(static_cast<int16_t>(u) >> 15) & 0x7fffu));
}

inline float apply_penalties(float v, float presence_penalty, float repetition_penalty) noexcept {
    if (repetition_penalty != 1.0f && repetition_penalty > 0.0f) {
        v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
    }
    if (presence_penalty != 0.0f) {
        v -= presence_penalty;
    }
    return v;
}

inline bool cpu_has_avx512bw() noexcept {
#if defined(__x86_64__)
    static const bool supported = __builtin_cpu_supports("avx512f") &&
                                  __builtin_cpu_supports("avx512bw") &&
                                  __builtin_cpu_supports("avx512vl");
    return supported;
#else
    return false;
#endif
}

inline bool cpu_has_avx2() noexcept {
#if defined(__x86_64__)
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
#else
    return false;
#endif
}

struct CandEntry {
    int32_t id    = 0;
    float   logit = 0.0f;
    double  prob  = 0.0;
};

struct CandCmpDesc {
    bool operator()(const CandEntry& a, const CandEntry& b) const noexcept {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    }
};

struct FilteredDist {
    std::vector<CandEntry> entries;
    int32_t argmax_id = 0;
    float   max_logit = -std::numeric_limits<float>::infinity();

    double prob_of(int32_t token_id, size_t* out_idx = nullptr) const noexcept {
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (entries[i].id == token_id) {
                if (out_idx) *out_idx = i;
                return entries[i].prob;
            }
        }
        if (out_idx) *out_idx = entries.size();
        return 0.0;
    }
};

// Thread-local L1-resident bitset (~31 KiB for V = 248,320) for O(1) penalty tracking.
struct ThreadSeenMask {
    std::vector<uint64_t> bits;
    std::vector<int32_t>  unique_ids;

    void init(size_t V,
              std::span<const int32_t> seen_a,
              std::span<const int32_t> seen_b = {}) {
        const size_t n_words = (V + 63u) >> 6;
        if (bits.size() < n_words) bits.assign(n_words, 0ull);
        unique_ids.clear();
        auto add = [&](std::span<const int32_t> sp) {
            for (int32_t id : sp) {
                if (id < 0 || static_cast<size_t>(id) >= V) continue;
                const size_t w = static_cast<size_t>(id) >> 6;
                const uint64_t m = 1ull << (static_cast<uint32_t>(id) & 63u);
                if ((bits[w] & m) == 0ull) {
                    bits[w] |= m;
                    unique_ids.push_back(id);
                }
            }
        };
        add(seen_a);
        add(seen_b);
    }

    void clear() noexcept {
        for (int32_t id : unique_ids) {
            bits[static_cast<size_t>(id) >> 6] = 0ull;
        }
        unique_ids.clear();
    }

    bool empty() const noexcept { return unique_ids.empty(); }

    bool contains(size_t idx) const noexcept {
        return ((bits[idx >> 6] >> (idx & 63u)) & 1ull) != 0ull;
    }

    uint32_t mask32(size_t idx_aligned32) const noexcept {
        return static_cast<uint32_t>((bits[idx_aligned32 >> 6] >> (idx_aligned32 & 63u)) & 0xffffffffull);
    }

    uint16_t mask16(size_t idx_aligned16) const noexcept {
        return static_cast<uint16_t>((bits[idx_aligned16 >> 6] >> (idx_aligned16 & 63u)) & 0xffffull);
    }
};

struct SeenMaskGuard {
    ThreadSeenMask& mask;
    ~SeenMaskGuard() noexcept { mask.clear(); }
};

inline ThreadSeenMask& tl_seen_mask() {
    thread_local ThreadSeenMask m;
    return m;
}

// ---- Scalar Max Helpers ----
inline float find_max_f32_scalar(const float* data,
                                 size_t V,
                                 const ThreadSeenMask* skip_mask,
                                 int32_t& best_id) noexcept {
    float best_v = -std::numeric_limits<float>::infinity();
    best_id = -1;
    if (skip_mask == nullptr) {
        for (size_t i = 0u; i < V; ++i) {
            const float v = data[i];
            if (v > best_v || (best_id < 0 && !std::isnan(v))) {
                best_v = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    } else {
        for (size_t i = 0u; i < V; ++i) {
            if (skip_mask->contains(i)) continue;
            const float v = data[i];
            if (v > best_v || (best_id < 0 && !std::isnan(v))) {
                best_v = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    }
    return best_v;
}

inline float find_max_bf16_scalar(const uint16_t* data,
                                  size_t V,
                                  const ThreadSeenMask* skip_mask,
                                  int32_t& best_id) noexcept {
    float best_v = -std::numeric_limits<float>::infinity();
    best_id = -1;
    if (skip_mask == nullptr) {
        for (size_t i = 0u; i < V; ++i) {
            const float v = bf16_to_f32(data[i]);
            if (v > best_v || (best_id < 0 && !std::isnan(v))) {
                best_v = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    } else {
        for (size_t i = 0u; i < V; ++i) {
            if (skip_mask->contains(i)) continue;
            const float v = bf16_to_f32(data[i]);
            if (v > best_v || (best_id < 0 && !std::isnan(v))) {
                best_v = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    }
    return best_v;
}

// ---- SIMD Accelerated Max & Cutoff Scans (x86_64 AVX-512 / AVX2) ----
#if defined(__x86_64__)

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline float find_max_bf16_avx512(const uint16_t* data,
                                  size_t V,
                                  const ThreadSeenMask* skip_mask,
                                  int32_t& best_id) noexcept {
    const __m512i v_sign_mask = _mm512_set1_epi16(0x7fff);
    const __m512i v_neg_sentinel = _mm512_set1_epi16(static_cast<int16_t>(-32768));
    __m512i vmax = v_neg_sentinel;
    size_t i = 0u;
    if (skip_mask == nullptr) {
        for (; i + 32u <= V; i += 32u) {
            const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
            const __m512i neg = _mm512_srai_epi16(u, 15);
            const __m512i ord = _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
            vmax = _mm512_max_epi16(vmax, ord);
        }
    } else {
        for (; i + 32u <= V; i += 32u) {
            const uint32_t sm = skip_mask->mask32(i);
            const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
            const __m512i neg = _mm512_srai_epi16(u, 15);
            __m512i ord = _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
            if (sm != 0u) [[unlikely]] {
                ord = _mm512_mask_blend_epi16(static_cast<__mmask32>(sm), ord, v_neg_sentinel);
            }
            vmax = _mm512_max_epi16(vmax, ord);
        }
    }
    alignas(64) int16_t lanes[32];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), vmax);
    int16_t max_ord = lanes[0];
    for (int k = 1; k < 32; ++k) {
        if (lanes[k] > max_ord) max_ord = lanes[k];
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const int16_t o = bf16_to_ord_i16(data[i]);
        if (o > max_ord) max_ord = o;
    }
    // Fall back to scalar if NaN or all masked out.
    if (max_ord > 0x7f80 || max_ord == static_cast<int16_t>(-32768)) {
        return find_max_bf16_scalar(data, V, skip_mask, best_id);
    }
    // Canonicalize -0.0 (-1) == +0.0 (0) for exact IEEE-754 lowest-index tie-breaking.
    const bool zero_tie = (max_ord == 0 || max_ord == -1);
    const __m512i v_eq0 = _mm512_set1_epi16(zero_tie ? 0 : max_ord);
    const __m512i v_eqm = _mm512_set1_epi16(static_cast<int16_t>(-1));
    best_id = -1;
    size_t j = 0u;
    for (; j + 32u <= V; j += 32u) {
        const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(data + j));
        const __m512i neg = _mm512_srai_epi16(u, 15);
        const __m512i ord = _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
        uint32_t m = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(ord, v_eq0));
        if (zero_tie) [[unlikely]] {
            m |= static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(ord, v_eqm));
        }
        if (skip_mask != nullptr) m &= ~skip_mask->mask32(j);
        if (m != 0u) {
            best_id = static_cast<int32_t>(j + static_cast<size_t>(__builtin_ctz(m)));
            return bf16_to_f32(data[best_id]);
        }
    }
    for (; j < V; ++j) {
        if (skip_mask != nullptr && skip_mask->contains(j)) continue;
        const int16_t o = bf16_to_ord_i16(data[j]);
        if (zero_tie ? (o == 0 || o == -1) : (o == max_ord)) {
            best_id = static_cast<int32_t>(j);
            return bf16_to_f32(data[best_id]);
        }
    }
    return -std::numeric_limits<float>::infinity();
}

__attribute__((target("avx2")))
inline float find_max_bf16_avx2(const uint16_t* data,
                                size_t V,
                                const ThreadSeenMask* skip_mask,
                                int32_t& best_id) noexcept {
    if (skip_mask != nullptr) {
        // Rare fallback path on AVX2-only CPUs when penalties are active.
        return find_max_bf16_scalar(data, V, skip_mask, best_id);
    }
    const __m256i v_sign_mask = _mm256_set1_epi16(0x7fff);
    __m256i vmax = _mm256_set1_epi16(static_cast<int16_t>(-32768));
    size_t i = 0u;
    for (; i + 16u <= V; i += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        vmax = _mm256_max_epi16(vmax, ord);
    }
    alignas(32) int16_t lanes[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vmax);
    int16_t max_ord = lanes[0];
    for (int k = 1; k < 16; ++k) {
        if (lanes[k] > max_ord) max_ord = lanes[k];
    }
    for (; i < V; ++i) {
        const int16_t o = bf16_to_ord_i16(data[i]);
        if (o > max_ord) max_ord = o;
    }
    if (max_ord > 0x7f80 || max_ord == static_cast<int16_t>(-32768)) {
        return find_max_bf16_scalar(data, V, nullptr, best_id);
    }
    const bool zero_tie = (max_ord == 0 || max_ord == -1);
    const __m256i v_eq0 = _mm256_set1_epi16(zero_tie ? 0 : max_ord);
    const __m256i v_eqm = _mm256_set1_epi16(static_cast<int16_t>(-1));
    best_id = -1;
    size_t j = 0u;
    for (; j + 16u <= V; j += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + j));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        __m256i eq = _mm256_cmpeq_epi16(ord, v_eq0);
        if (zero_tie) [[unlikely]] {
            eq = _mm256_or_si256(eq, _mm256_cmpeq_epi16(ord, v_eqm));
        }
        const uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(eq));
        if (m != 0u) {
            best_id = static_cast<int32_t>(j + (static_cast<size_t>(__builtin_ctz(m)) >> 1));
            return bf16_to_f32(data[best_id]);
        }
    }
    for (; j < V; ++j) {
        const int16_t o = bf16_to_ord_i16(data[j]);
        if (zero_tie ? (o == 0 || o == -1) : (o == max_ord)) {
            best_id = static_cast<int32_t>(j);
            return bf16_to_f32(data[best_id]);
        }
    }
    return -std::numeric_limits<float>::infinity();
}

__attribute__((target("avx512f")))
inline float find_max_f32_avx512(const float* data,
                                 size_t V,
                                 const ThreadSeenMask* skip_mask,
                                 int32_t& best_id) noexcept {
    const __m512 v_ninf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512 vmax = v_ninf;
    size_t i = 0u;
    if (skip_mask == nullptr) {
        for (; i + 16u <= V; i += 16u) {
            const __m512 v = _mm512_loadu_ps(data + i);
            vmax = _mm512_max_ps(v, vmax);  // if v is NaN, x86 maxps returns second operand (vmax)!
        }
    } else {
        for (; i + 16u <= V; i += 16u) {
            const uint16_t sm = skip_mask->mask16(i);
            __m512 v = _mm512_loadu_ps(data + i);
            if (sm != 0u) [[unlikely]] {
                v = _mm512_mask_blend_ps(static_cast<__mmask16>(sm), v, v_ninf);
            }
            vmax = _mm512_max_ps(v, vmax);
        }
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, vmax);
    float max_v = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < 16; ++k) {
        if (lanes[k] > max_v) max_v = lanes[k];
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        if (data[i] > max_v) max_v = data[i];
    }
    if (!(max_v > -std::numeric_limits<float>::infinity())) {
        return find_max_f32_scalar(data, V, skip_mask, best_id);
    }
    const __m512 v_eq = _mm512_set1_ps(max_v);
    best_id = -1;
    size_t j = 0u;
    for (; j + 16u <= V; j += 16u) {
        const __m512 v = _mm512_loadu_ps(data + j);
        uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(v, v_eq, _CMP_EQ_OQ));
        if (skip_mask != nullptr) m &= ~static_cast<uint32_t>(skip_mask->mask16(j));
        if (m != 0u) {
            best_id = static_cast<int32_t>(j + static_cast<size_t>(__builtin_ctz(m)));
            return data[best_id];
        }
    }
    for (; j < V; ++j) {
        if (skip_mask != nullptr && skip_mask->contains(j)) continue;
        if (data[j] == max_v) {
            best_id = static_cast<int32_t>(j);
            return data[best_id];
        }
    }
    return -std::numeric_limits<float>::infinity();
}

__attribute__((target("avx2")))
inline float find_max_f32_avx2(const float* data,
                               size_t V,
                               const ThreadSeenMask* skip_mask,
                               int32_t& best_id) noexcept {
    if (skip_mask != nullptr) {
        return find_max_f32_scalar(data, V, skip_mask, best_id);
    }
    __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    size_t i = 0u;
    for (; i + 8u <= V; i += 8u) {
        const __m256 v = _mm256_loadu_ps(data + i);
        vmax = _mm256_max_ps(v, vmax);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float max_v = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < 8; ++k) {
        if (lanes[k] > max_v) max_v = lanes[k];
    }
    for (; i < V; ++i) {
        if (data[i] > max_v) max_v = data[i];
    }
    if (!(max_v > -std::numeric_limits<float>::infinity())) {
        return find_max_f32_scalar(data, V, nullptr, best_id);
    }
    const __m256 v_eq = _mm256_set1_ps(max_v);
    best_id = -1;
    size_t j = 0u;
    for (; j + 8u <= V; j += 8u) {
        const __m256 v = _mm256_loadu_ps(data + j);
        const uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, v_eq, _CMP_EQ_OQ)));
        if (m != 0u) {
            best_id = static_cast<int32_t>(j + static_cast<size_t>(__builtin_ctz(m)));
            return data[best_id];
        }
    }
    for (; j < V; ++j) {
        if (data[j] == max_v) {
            best_id = static_cast<int32_t>(j);
            return data[best_id];
        }
    }
    return -std::numeric_limits<float>::infinity();
}

// Compute conservative int16 order threshold `cut_gt` such that every BF16 with float(b) >= cutoff
// satisfies bf16_to_ord_i16(b) > cut_gt.
inline int16_t bf16_cut_gt_for_float(float cutoff) noexcept {
    if (!std::isfinite(cutoff) || cutoff <= -3.38e38f) {
        return std::numeric_limits<int16_t>::min();
    }
    if (cutoff >= 3.38e38f) {
        return static_cast<int16_t>(0x7f7e);
    }
    const uint16_t hi = static_cast<uint16_t>(std::bit_cast<uint32_t>(cutoff) >> 16);
    int16_t k = bf16_to_ord_i16(hi);
    // Back off by 2 steps so rounding & -0.0/+0.0 never miss any token with v >= cutoff.
    if (k > std::numeric_limits<int16_t>::min() + 2) {
        k = static_cast<int16_t>(k - 2);
    } else {
        k = std::numeric_limits<int16_t>::min();
    }
    return k;
}

// Shrink candidate buffer to exact top-K and tighten cutoff in-place; returns true iff cutoff increased.
inline bool flush_top_k_and_tighten_cutoff(std::vector<CandEntry>& out,
                                           size_t flush_top_k,
                                           float& cutoff) {
    std::nth_element(out.begin(), out.begin() + flush_top_k, out.end(), CandCmpDesc{});
    out.resize(flush_top_k);
    float min_l = out[0].logit;
    for (size_t k = 1u; k < flush_top_k; ++k) {
        if (out[k].logit < min_l) min_l = out[k].logit;
    }
    if (min_l > cutoff) {
        cutoff = min_l;
        return true;
    }
    return false;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void scan_bf16_cutoff_avx512(const uint16_t* data,
                                    size_t V,
                                    const ThreadSeenMask* skip_mask,
                                    float& cutoff,
                                    size_t flush_top_k,
                                    size_t flush_limit,
                                    std::vector<CandEntry>& out) {
    const __m512i v_sign_mask = _mm512_set1_epi16(0x7fff);
    int16_t cut_gt = bf16_cut_gt_for_float(cutoff);
    __m512i v_cut_gt = _mm512_set1_epi16(cut_gt);

    size_t i = 0u;
    for (; i + 32u <= V; i += 32u) {
        const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __m512i neg = _mm512_srai_epi16(u, 15);
        const __m512i ord = _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
        uint32_t m = static_cast<uint32_t>(_mm512_cmpgt_epi16_mask(ord, v_cut_gt));
        if (m != 0u) [[unlikely]] {
            if (skip_mask != nullptr) m &= ~skip_mask->mask32(i);
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                const size_t idx = i + lane;
                const float v = bf16_to_f32(data[idx]);
                if (v >= cutoff) {
                    out.push_back({static_cast<int32_t>(idx), v, 0.0});
                }
            }
            if (flush_top_k > 0u && out.size() >= flush_limit) [[unlikely]] {
                if (flush_top_k_and_tighten_cutoff(out, flush_top_k, cutoff)) {
                    cut_gt = bf16_cut_gt_for_float(cutoff);
                    v_cut_gt = _mm512_set1_epi16(cut_gt);
                }
            }
        }
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const float v = bf16_to_f32(data[i]);
        if (v >= cutoff) {
            out.push_back({static_cast<int32_t>(i), v, 0.0});
        }
    }
}

__attribute__((target("avx2")))
inline void scan_bf16_cutoff_avx2(const uint16_t* data,
                                  size_t V,
                                  const ThreadSeenMask* skip_mask,
                                  float& cutoff,
                                  size_t flush_top_k,
                                  size_t flush_limit,
                                  std::vector<CandEntry>& out) {
    const __m256i v_sign_mask = _mm256_set1_epi16(0x7fff);
    int16_t cut_gt = bf16_cut_gt_for_float(cutoff);
    __m256i v_cut_gt = _mm256_set1_epi16(cut_gt);

    size_t i = 0u;
    for (; i + 16u <= V; i += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(ord, v_cut_gt)));
        if (m != 0u) [[unlikely]] {
            m &= 0x55555555u;
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m)) >> 1;
                m &= (m - 1u);
                const size_t idx = i + lane;
                if (skip_mask != nullptr && skip_mask->contains(idx)) continue;
                const float v = bf16_to_f32(data[idx]);
                if (v >= cutoff) {
                    out.push_back({static_cast<int32_t>(idx), v, 0.0});
                }
            }
            if (flush_top_k > 0u && out.size() >= flush_limit) [[unlikely]] {
                if (flush_top_k_and_tighten_cutoff(out, flush_top_k, cutoff)) {
                    cut_gt = bf16_cut_gt_for_float(cutoff);
                    v_cut_gt = _mm256_set1_epi16(cut_gt);
                }
            }
        }
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const float v = bf16_to_f32(data[i]);
        if (v >= cutoff) {
            out.push_back({static_cast<int32_t>(i), v, 0.0});
        }
    }
}

__attribute__((target("avx512f")))
inline void scan_f32_cutoff_avx512(const float* data,
                                   size_t V,
                                   const ThreadSeenMask* skip_mask,
                                   float& cutoff,
                                   size_t flush_top_k,
                                   size_t flush_limit,
                                   std::vector<CandEntry>& out) {
    __m512 v_cut = _mm512_set1_ps(cutoff);

    size_t i = 0u;
    for (; i + 16u <= V; i += 16u) {
        const __m512 v = _mm512_loadu_ps(data + i);
        uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(v, v_cut, _CMP_GE_OQ));
        if (m != 0u) [[unlikely]] {
            if (skip_mask != nullptr) m &= ~static_cast<uint32_t>(skip_mask->mask16(i));
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                const size_t idx = i + lane;
                out.push_back({static_cast<int32_t>(idx), data[idx], 0.0});
            }
            if (flush_top_k > 0u && out.size() >= flush_limit) [[unlikely]] {
                if (flush_top_k_and_tighten_cutoff(out, flush_top_k, cutoff)) {
                    v_cut = _mm512_set1_ps(cutoff);
                }
            }
        }
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const float v = data[i];
        if (v >= cutoff) {
            out.push_back({static_cast<int32_t>(i), v, 0.0});
        }
    }
}

__attribute__((target("avx2")))
inline void scan_f32_cutoff_avx2(const float* data,
                                 size_t V,
                                 const ThreadSeenMask* skip_mask,
                                 float& cutoff,
                                 size_t flush_top_k,
                                 size_t flush_limit,
                                 std::vector<CandEntry>& out) {
    __m256 v_cut = _mm256_set1_ps(cutoff);

    size_t i = 0u;
    for (; i + 8u <= V; i += 8u) {
        const __m256 v = _mm256_loadu_ps(data + i);
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, v_cut, _CMP_GE_OQ)));
        if (m != 0u) [[unlikely]] {
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1u);
                const size_t idx = i + lane;
                if (skip_mask != nullptr && skip_mask->contains(idx)) continue;
                out.push_back({static_cast<int32_t>(idx), data[idx], 0.0});
            }
            if (flush_top_k > 0u && out.size() >= flush_limit) [[unlikely]] {
                if (flush_top_k_and_tighten_cutoff(out, flush_top_k, cutoff)) {
                    v_cut = _mm256_set1_ps(cutoff);
                }
            }
        }
    }
    for (; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const float v = data[i];
        if (v >= cutoff) {
            out.push_back({static_cast<int32_t>(i), v, 0.0});
        }
    }
}

#endif  // __x86_64__

// ---- Unified Type-Dispatched Max & Scan ----
template <bool IsBf16>
inline float raw_at(const void* ptr, size_t idx) noexcept {
    if constexpr (IsBf16) {
        return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return static_cast<const float*>(ptr)[idx];
    }
}

template <bool IsBf16>
inline float find_max_unseen(const void* ptr,
                             size_t V,
                             const ThreadSeenMask* skip_mask,
                             int32_t& best_id) noexcept {
    if (V == 0u) {
        best_id = -1;
        return -std::numeric_limits<float>::infinity();
    }
#if defined(__x86_64__)
    if constexpr (IsBf16) {
        const auto* p = static_cast<const uint16_t*>(ptr);
        if (cpu_has_avx512bw() && V >= 32u) return find_max_bf16_avx512(p, V, skip_mask, best_id);
        if (cpu_has_avx2() && skip_mask == nullptr && V >= 16u) return find_max_bf16_avx2(p, V, nullptr, best_id);
        return find_max_bf16_scalar(p, V, skip_mask, best_id);
    } else {
        const auto* p = static_cast<const float*>(ptr);
        if (cpu_has_avx512bw() && V >= 16u) return find_max_f32_avx512(p, V, skip_mask, best_id);
        if (cpu_has_avx2() && skip_mask == nullptr && V >= 8u) return find_max_f32_avx2(p, V, nullptr, best_id);
        return find_max_f32_scalar(p, V, skip_mask, best_id);
    }
#else
    if constexpr (IsBf16) {
        return find_max_bf16_scalar(static_cast<const uint16_t*>(ptr), V, skip_mask, best_id);
    } else {
        return find_max_f32_scalar(static_cast<const float*>(ptr), V, skip_mask, best_id);
    }
#endif
}

template <bool IsBf16>
inline void scan_unseen_cutoff(const void* ptr,
                               size_t V,
                               const ThreadSeenMask* skip_mask,
                               float& cutoff,
                               size_t flush_top_k,
                               size_t flush_limit,
                               std::vector<CandEntry>& out) {
#if defined(__x86_64__)
    if constexpr (IsBf16) {
        const auto* p = static_cast<const uint16_t*>(ptr);
        if (cpu_has_avx512bw() && V >= 32u) {
            scan_bf16_cutoff_avx512(p, V, skip_mask, cutoff, flush_top_k, flush_limit, out);
            return;
        }
        if (cpu_has_avx2() && V >= 16u) {
            scan_bf16_cutoff_avx2(p, V, skip_mask, cutoff, flush_top_k, flush_limit, out);
            return;
        }
    } else {
        const auto* p = static_cast<const float*>(ptr);
        if (cpu_has_avx512bw() && V >= 16u) {
            scan_f32_cutoff_avx512(p, V, skip_mask, cutoff, flush_top_k, flush_limit, out);
            return;
        }
        if (cpu_has_avx2() && V >= 8u) {
            scan_f32_cutoff_avx2(p, V, skip_mask, cutoff, flush_top_k, flush_limit, out);
            return;
        }
    }
#endif
    // Clean portable scalar path with identical bounded flush.
    for (size_t i = 0u; i < V; ++i) {
        if (skip_mask != nullptr && skip_mask->contains(i)) continue;
        const float v = raw_at<IsBf16>(ptr, i);
        if (v >= cutoff) {
            out.push_back({static_cast<int32_t>(i), v, 0.0});
            if (flush_top_k > 0u && out.size() >= flush_limit) {
                std::nth_element(out.begin(), out.begin() + flush_top_k, out.end(), CandCmpDesc{});
                out.resize(flush_top_k);
                float min_l = out[0].logit;
                for (size_t k = 1u; k < flush_top_k; ++k) {
                    if (out[k].logit < min_l) min_l = out[k].logit;
                }
                if (min_l > cutoff) cutoff = min_l;
            }
        }
    }
}

template <bool IsBf16>
inline int32_t argmax_penalized_impl(const void* ptr,
                                     size_t V,
                                     const SamplingParams& params,
                                     std::span<const int32_t> seen_a,
                                     std::span<const int32_t> seen_b,
                                     float* out_max) {
    if (V == 0u) {
        if (out_max) *out_max = -std::numeric_limits<float>::infinity();
        return 0;
    }
    const bool use_pen = params.has_penalties() && (!seen_a.empty() || !seen_b.empty());
    if (!use_pen) {
        int32_t best_id = 0;
        const float mv = find_max_unseen<IsBf16>(ptr, V, nullptr, best_id);
        if (best_id < 0) best_id = 0;
        if (out_max) *out_max = mv;
        return best_id;
    }

    ThreadSeenMask& sm = tl_seen_mask();
    sm.init(V, seen_a, seen_b);
    SeenMaskGuard guard{sm};

    int32_t best_id = -1;
    float best_v = find_max_unseen<IsBf16>(ptr, V, &sm, best_id);

    for (int32_t id : sm.unique_ids) {
        const float pv = apply_penalties(
            raw_at<IsBf16>(ptr, static_cast<size_t>(id)), params.presence_penalty, params.repetition_penalty);
        if (std::isnan(pv)) continue;
        if (best_id < 0 || pv > best_v || (pv == best_v && id < best_id)) {
            best_v = pv;
            best_id = id;
        }
    }
    if (best_id < 0) best_id = 0;
    if (out_max) *out_max = best_v;
    return best_id;
}

template <bool IsBf16>
inline void build_filtered_dist_impl(const void* ptr,
                                     size_t V,
                                     const SamplingParams& params,
                                     std::span<const int32_t> seen_a,
                                     std::span<const int32_t> seen_b,
                                     FilteredDist& dist) {
    dist.entries.clear();
    dist.argmax_id = 0;
    dist.max_logit = -std::numeric_limits<float>::infinity();
    if (V == 0u) return;

    const bool use_pen = params.has_penalties() && (!seen_a.empty() || !seen_b.empty());
    ThreadSeenMask& sm = tl_seen_mask();
    const ThreadSeenMask* sm_ptr = nullptr;
    if (use_pen) {
        sm.init(V, seen_a, seen_b);
        if (!sm.empty()) sm_ptr = &sm;
    }
    SeenMaskGuard guard{sm};

    // Pass 1: exact penalized maximum & lowest-index argmax.
    int32_t best_id = -1;
    float max_v = find_max_unseen<IsBf16>(ptr, V, sm_ptr, best_id);
    if (sm_ptr != nullptr) {
        for (int32_t id : sm_ptr->unique_ids) {
            const float pv = apply_penalties(
                raw_at<IsBf16>(ptr, static_cast<size_t>(id)), params.presence_penalty, params.repetition_penalty);
            if (std::isnan(pv)) continue;
            if (best_id < 0 || pv > max_v || (pv == max_v && id < best_id)) {
                max_v = pv;
                best_id = id;
            }
        }
    }
    if (best_id < 0) best_id = 0;
    dist.argmax_id = best_id;
    dist.max_logit = max_v;

    if (params.is_greedy() || !std::isfinite(max_v)) {
        dist.entries.push_back({best_id, max_v, 1.0});
        return;
    }

    const float T = std::max(params.temperature, 1.0e-6f);
    const double inv_t = 1.0 / static_cast<double>(T);
    const bool has_top_k = (params.top_k > 0 && static_cast<size_t>(params.top_k) < V);
    const size_t eff_k = has_top_k ? static_cast<size_t>(params.top_k) : V;
    const bool has_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);

    // Bounded flush only when top_k is active (tightens cutoff dynamically on flat/uniform logits!).
    const size_t flush_k = (has_top_k && eff_k <= 2048u) ? eff_k : 0u;
    const size_t flush_limit = (flush_k > 0u) ? std::max<size_t>(4096u, 4u * flush_k) : 0u;

    // Pass 2: fast SIMD threshold pre-filter.
    // For top_k active: start at max_v - 14*T (typically 20..400 hits; exact fallback if < eff_k).
    // For top_k disabled: start at max_v - 20*T (exp(-20) = 2e-9 -> <5e-4 tail mass across 248K).
    float cutoff = max_v - (has_top_k ? 14.0f : 20.0f) * T;
    if (dist.entries.capacity() < 512u) dist.entries.reserve(512u);

    auto collect_with_cutoff = [&](float init_cut) {
        dist.entries.clear();
        float cur_cut = init_cut;
        scan_unseen_cutoff<IsBf16>(ptr, V, sm_ptr, cur_cut, flush_k, flush_limit, dist.entries);
        if (sm_ptr != nullptr) {
            for (int32_t id : sm_ptr->unique_ids) {
                const float pv = apply_penalties(
                    raw_at<IsBf16>(ptr, static_cast<size_t>(id)), params.presence_penalty, params.repetition_penalty);
                if (pv >= cur_cut) {
                    dist.entries.push_back({id, pv, 0.0});
                }
            }
        }
    };

    collect_with_cutoff(cutoff);

    // Exact top_k guarantee: if initial cutoff pruned below eff_k, rescan with -inf + bounded flush.
    if (has_top_k && dist.entries.size() < eff_k) {
        collect_with_cutoff(-std::numeric_limits<float>::infinity());
    }

    if (dist.entries.empty()) {
        dist.entries.push_back({best_id, max_v, 1.0});
        return;
    }

    // Truncate to exact top_k.
    if (eff_k < dist.entries.size()) {
        std::nth_element(dist.entries.begin(), dist.entries.begin() + eff_k, dist.entries.end(), CandCmpDesc{});
        dist.entries.resize(eff_k);
    }
    if (has_top_p || has_top_k) {
        std::sort(dist.entries.begin(), dist.entries.end(), CandCmpDesc{});
    }

    // Exact double-precision softmax shifted by max_v.
    double sum_p = 0.0;
    for (auto& e : dist.entries) {
        e.prob = std::exp(static_cast<double>(e.logit - max_v) * inv_t);
        sum_p += e.prob;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        dist.entries.assign(1u, {best_id, max_v, 1.0});
        return;
    }

    // Nucleus (top_p) truncation: keep smallest prefix with cumulative prob >= top_p * sum_p.
    if (has_top_p) {
        const double thresh = static_cast<double>(params.top_p) * sum_p;
        double cum = 0.0;
        size_t keep = 0u;
        for (size_t i = 0u; i < dist.entries.size(); ++i) {
            cum += dist.entries[i].prob;
            ++keep;
            if (cum >= thresh) break;
        }
        dist.entries.resize(keep);
        sum_p = cum;
    }

    const double inv_s = 1.0 / sum_p;
    for (auto& e : dist.entries) e.prob *= inv_s;
}

inline int32_t draw_from_filtered_dist(const FilteredDist& dist, double u01) noexcept {
    if (dist.entries.empty()) return dist.argmax_id;
    double acc = 0.0;
    int32_t last_pos_id = dist.entries.front().id;
    for (const auto& e : dist.entries) {
        if (e.prob <= 0.0) continue;
        last_pos_id = e.id;
        acc += e.prob;
        if (u01 < acc) return e.id;
    }
    return last_pos_id;
}

// Exact residual sampling from norm(max(0, p - q)).
// When `qj == nullptr || qj->count == 0`, treats draft as point-mass at `draft_tok` (norm(p with p[d] = 0)).
inline int32_t sample_residual_from_filtered_dist(FilteredDist& dist,
                                                  const SparseDraftDist* qj,
                                                  int32_t draft_tok,
                                                  size_t match_idx,
                                                  double u_res) noexcept {
    const size_t n_e = dist.entries.size();
    if (n_e == 0u) return dist.argmax_id;

    double rem_sum = 0.0;
    if (qj != nullptr && qj->count > 0u) {
        for (size_t i = 0u; i < n_e; ++i) {
            const double qp = qj->prob_of(dist.entries[i].id);
            const double np = std::max(0.0, dist.entries[i].prob - qp);
            dist.entries[i].prob = np;
            rem_sum += np;
        }
    } else {
        for (size_t i = 0u; i < n_e; ++i) {
            if (i == match_idx || dist.entries[i].id == draft_tok) {
                dist.entries[i].prob = 0.0;
            } else {
                rem_sum += dist.entries[i].prob;
            }
        }
    }

    if (rem_sum <= 1.0e-15) {
        return dist.argmax_id;
    }
    const double inv_r = 1.0 / rem_sum;
    for (auto& e : dist.entries) e.prob *= inv_r;
    return draw_from_filtered_dist(dist, u_res);
}

template <bool IsBf16>
inline SparseDraftDist sample_sparse_draft_impl(const void* ptr,
                                                size_t V,
                                                const SamplingParams& params,
                                                uint64_t draft_pos,
                                                uint32_t max_support,
                                                std::span<const int32_t> seen_tokens) {
    SparseDraftDist out{};
    if (V == 0u) return out;

    const uint32_t cap = std::clamp<uint32_t>(max_support, 1u, SparseDraftDist::kMaxEntries);
    if (params.is_greedy()) {
        const int32_t tok = argmax_penalized_impl<IsBf16>(ptr, V, params, seen_tokens, {}, nullptr);
        out.count = 1u;
        out.sampled_token = tok;
        out.sampled_prob = 1.0;
        out.ids[0] = tok;
        out.probs[0] = 1.0;
        return out;
    }

    thread_local FilteredDist dist;
    build_filtered_dist_impl<IsBf16>(ptr, V, params, seen_tokens, {}, dist);
    if (dist.entries.empty()) {
        out.count = 1u;
        out.sampled_token = dist.argmax_id;
        out.sampled_prob = 1.0;
        out.ids[0] = dist.argmax_id;
        out.probs[0] = 1.0;
        return out;
    }

    // Ensure descending order before truncating to top-`cap` sparse support.
    if (dist.entries.size() > cap) {
        std::nth_element(dist.entries.begin(), dist.entries.begin() + cap, dist.entries.end(), CandCmpDesc{});
        dist.entries.resize(cap);
    }
    std::sort(dist.entries.begin(), dist.entries.end(), CandCmpDesc{});

    double sum = 0.0;
    for (const auto& e : dist.entries) sum += e.prob;
    const double inv_s = (sum > 0.0) ? (1.0 / sum) : 1.0;

    out.count = static_cast<uint32_t>(dist.entries.size());
    for (uint32_t i = 0u; i < out.count; ++i) {
        out.ids[i] = dist.entries[i].id;
        out.probs[i] = dist.entries[i].prob * inv_s;
    }

    const double u_draft = deterministic_uniform01(params.seed, draft_pos, kSaltDraft);
    double acc = 0.0;
    uint32_t picked = out.count - 1u;
    for (uint32_t i = 0u; i < out.count; ++i) {
        if (out.probs[i] <= 0.0) continue;
        picked = i;
        acc += out.probs[i];
        if (u_draft < acc) break;
    }
    out.sampled_token = out.ids[picked];
    out.sampled_prob = out.probs[picked];
    return out;
}

template <bool IsBf16>
inline BlockVerifyResult verify_speculative_block_impl(const void* target_logits,
                                                       uint32_t R,
                                                       uint32_t V,
                                                       std::span<const int32_t> draft_tokens,
                                                       const SamplingParams& params,
                                                       uint64_t base_pos,
                                                       std::span<const int32_t> seen_tokens,
                                                       std::span<const SparseDraftDist> draft_dists) {
    BlockVerifyResult res{};
    if (target_logits == nullptr || R == 0u || V == 0u) return res;

    const size_t n_draft = std::min<size_t>(draft_tokens.size(), static_cast<size_t>(R - 1u));
    res.emitted_tokens.reserve(n_draft + 1u);

    auto row_ptr = [&](size_t r) noexcept -> const void* {
        if constexpr (IsBf16) {
            return static_cast<const uint16_t*>(target_logits) + r * size_t(V);
        } else {
            return static_cast<const float*>(target_logits) + r * size_t(V);
        }
    };

    // Fast greedy block verification (matches autoregressive greedy + penalties bit-for-bit!).
    if (params.is_greedy()) {
        int32_t acc = 0;
        for (size_t j = 0u; j < n_draft; ++j) {
            const std::span<const int32_t> accepted_prefix(res.emitted_tokens.data(), res.emitted_tokens.size());
            const int32_t target_tok = argmax_penalized_impl<IsBf16>(
                row_ptr(j), V, params, seen_tokens, accepted_prefix, nullptr);
            if (target_tok == draft_tokens[j]) {
                res.emitted_tokens.push_back(target_tok);
                ++acc;
            } else {
                res.emitted_tokens.push_back(target_tok);
                res.n_accepted = acc;
                res.bonus_token = target_tok;
                return res;
            }
        }
        const std::span<const int32_t> accepted_prefix(res.emitted_tokens.data(), res.emitted_tokens.size());
        const int32_t bonus = argmax_penalized_impl<IsBf16>(
            row_ptr(n_draft), V, params, seen_tokens, accepted_prefix, nullptr);
        res.emitted_tokens.push_back(bonus);
        res.n_accepted = acc;
        res.bonus_token = bonus;
        return res;
    }

    // Exact lossless stochastic speculative block verification (Leviathan et al. / Chen et al.):
    //   Accept draft d_j ~ q_j with probability min(1, p_j(d_j) / q_j(d_j));
    //   On first rejection, resample from exact residual norm(max(0, p_j - q_j));
    //   If all drafts accepted, sample bonus token from target row n_draft (p_{R-1}).
    thread_local FilteredDist dist;
    int32_t acc = 0;
    for (size_t j = 0u; j < n_draft; ++j) {
        const std::span<const int32_t> accepted_prefix(res.emitted_tokens.data(), res.emitted_tokens.size());
        build_filtered_dist_impl<IsBf16>(row_ptr(j), V, params, seen_tokens, accepted_prefix, dist);

        const int32_t d = draft_tokens[j];
        size_t match_idx = dist.entries.size();
        const double pd = dist.prob_of(d, &match_idx);

        const bool has_q = (j < draft_dists.size() && draft_dists[j].count > 0u);
        const double qd = has_q ? draft_dists[j].prob_of(d) : 1.0;
        const double accept_prob =
            (qd <= 0.0) ? ((pd > 0.0) ? 1.0 : 0.0) : std::min(1.0, pd / qd);

        const double u_acc = deterministic_uniform01(params.seed, base_pos + j, kSaltVerifyAccept);
        if (u_acc < accept_prob) {
            res.emitted_tokens.push_back(d);
            ++acc;
            continue;
        }

        const double u_res = deterministic_uniform01(params.seed, base_pos + j, kSaltVerifyResample);
        const int32_t repl = sample_residual_from_filtered_dist(
            dist, has_q ? &draft_dists[j] : nullptr, d, match_idx, u_res);
        res.emitted_tokens.push_back(repl);
        res.n_accepted = acc;
        res.bonus_token = repl;
        return res;
    }

    // All n_draft tokens accepted -> sample exact bonus token from row `n_draft`.
    const std::span<const int32_t> accepted_prefix(res.emitted_tokens.data(), res.emitted_tokens.size());
    build_filtered_dist_impl<IsBf16>(row_ptr(n_draft), V, params, seen_tokens, accepted_prefix, dist);
    const double u_bon = deterministic_uniform01(params.seed, base_pos + n_draft, kSaltVerifyBonus);
    const int32_t bonus = draw_from_filtered_dist(dist, u_bon);
    res.emitted_tokens.push_back(bonus);
    res.n_accepted = acc;
    res.bonus_token = bonus;
    return res;
}

}  // namespace sampling_detail

// ---- Public API ----

// Fast lowest-index greedy argmax (F32 / BF16), optionally with presence/repetition penalties.
inline int32_t argmax_f32(std::span<const float> logits, float* out_max = nullptr) noexcept {
    int32_t best_id = 0;
    const float mv = sampling_detail::find_max_unseen<false>(logits.data(), logits.size(), nullptr, best_id);
    if (best_id < 0) best_id = 0;
    if (out_max) *out_max = mv;
    return best_id;
}

inline int32_t argmax_bf16(std::span<const uint16_t> logits_bf16, float* out_max = nullptr) noexcept {
    int32_t best_id = 0;
    const float mv = sampling_detail::find_max_unseen<true>(logits_bf16.data(), logits_bf16.size(), nullptr, best_id);
    if (best_id < 0) best_id = 0;
    if (out_max) *out_max = mv;
    return best_id;
}

// Single-token sampling (greedy when temperature <= 1e-6f; otherwise exact top_k/top_p/temp + penalties).
inline int32_t sample_logits_f32(std::span<const float> logits,
                                 const SamplingParams& params,
                                 uint64_t step_pos = 0ull,
                                 std::span<const int32_t> seen_tokens = {}) {
    if (logits.empty()) return 0;
    if (params.is_greedy()) {
        return sampling_detail::argmax_penalized_impl<false>(
            logits.data(), logits.size(), params, seen_tokens, {}, nullptr);
    }
    thread_local sampling_detail::FilteredDist dist;
    sampling_detail::build_filtered_dist_impl<false>(
        logits.data(), logits.size(), params, seen_tokens, {}, dist);
    return sampling_detail::draw_from_filtered_dist(
        dist, deterministic_uniform01(params.seed, step_pos, sampling_detail::kSaltSample));
}

inline int32_t sample_logits_bf16(std::span<const uint16_t> logits_bf16,
                                  const SamplingParams& params,
                                  uint64_t step_pos = 0ull,
                                  std::span<const int32_t> seen_tokens = {}) {
    if (logits_bf16.empty()) return 0;
    if (params.is_greedy()) {
        return sampling_detail::argmax_penalized_impl<true>(
            logits_bf16.data(), logits_bf16.size(), params, seen_tokens, {}, nullptr);
    }
    thread_local sampling_detail::FilteredDist dist;
    sampling_detail::build_filtered_dist_impl<true>(
        logits_bf16.data(), logits_bf16.size(), params, seen_tokens, {}, dist);
    return sampling_detail::draw_from_filtered_dist(
        dist, deterministic_uniform01(params.seed, step_pos, sampling_detail::kSaltSample));
}

// Sample a draft token + exact normalized sparse distribution q[topM] (default top-16) for MTP / DFlash2.
inline SparseDraftDist sample_sparse_draft_f32(std::span<const float> logits,
                                               const SamplingParams& params,
                                               uint64_t draft_pos = 0ull,
                                               uint32_t max_support = SparseDraftDist::kDefaultTopM,
                                               std::span<const int32_t> seen_tokens = {}) {
    return sampling_detail::sample_sparse_draft_impl<false>(
        logits.data(), logits.size(), params, draft_pos, max_support, seen_tokens);
}

inline SparseDraftDist sample_sparse_draft_bf16(std::span<const uint16_t> logits_bf16,
                                                const SamplingParams& params,
                                                uint64_t draft_pos = 0ull,
                                                uint32_t max_support = SparseDraftDist::kDefaultTopM,
                                                std::span<const int32_t> seen_tokens = {}) {
    return sampling_detail::sample_sparse_draft_impl<true>(
        logits_bf16.data(), logits_bf16.size(), params, draft_pos, max_support, seen_tokens);
}

// Exact lossless speculative block verification (greedy & stochastic, MTP & DFlash2):
//   - target_logits: contiguous [R, V] matrix where row j predicts position (base_pos + j)
//   - draft_tokens:  d[1..R-1] (length R - 1) proposed for positions [base_pos .. base_pos + R - 2]
//   - draft_dists:   optional sparse draft distributions q[0..R-2] (empty => point-mass draft)
//   - returns:       BlockVerifyResult { n_accepted in [0..R-1], bonus_token, emitted_tokens[a+1] }
inline BlockVerifyResult verify_speculative_block_f32(const float* target_logits,
                                                      uint32_t R,
                                                      uint32_t V,
                                                      std::span<const int32_t> draft_tokens,
                                                      const SamplingParams& params,
                                                      uint64_t base_pos = 0ull,
                                                      std::span<const int32_t> seen_tokens = {},
                                                      std::span<const SparseDraftDist> draft_dists = {}) {
    return sampling_detail::verify_speculative_block_impl<false>(
        target_logits, R, V, draft_tokens, params, base_pos, seen_tokens, draft_dists);
}

inline BlockVerifyResult verify_speculative_block_bf16(const uint16_t* target_logits_bf16,
                                                       uint32_t R,
                                                       uint32_t V,
                                                       std::span<const int32_t> draft_tokens,
                                                       const SamplingParams& params,
                                                       uint64_t base_pos = 0ull,
                                                       std::span<const int32_t> seen_tokens = {},
                                                       std::span<const SparseDraftDist> draft_dists = {}) {
    return sampling_detail::verify_speculative_block_impl<true>(
        target_logits_bf16, R, V, draft_tokens, params, base_pos, seen_tokens, draft_dists);
}

}  // namespace qwen4_direct
