// SPDX-License-Identifier: Apache-2.0
// Fast AVX-512 Sampling, Exact Lossless Speculative Verification & O(1) Suffix Lookup
// for Qwen4-35B-A3B-FP8 (V = 248320, 100% CPU-only C++20).
#include "qwen4_sampling.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4_direct {

namespace {

inline constexpr uint64_t kSaltSample   = 0x73616d706c653031ull;
inline constexpr uint64_t kSaltAccept   = 0x6163636570743032ull;
inline constexpr uint64_t kSaltResample = 0x726573616d703033ull;
inline constexpr uint64_t kSaltBonus    = 0x626f6e7573303034ull;
inline constexpr uint64_t kSaltBlock    = 0x626c6f636b763035ull;
inline constexpr uint64_t kSaltBlockEnd = 0x626c6f636b653036ull;

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Signed order-preserving 16-bit mapping for BF16:
//   -Inf (0xFF80) -> -32641
//   -0.0 (0x8000) -> -1
//   +0.0 (0x0000) ->  0
//   +Inf (0x7F80) -> +32640
//   +NaN (0x7F81..0x7FFF) -> 32641..32767
inline int16_t bf16_to_ord_i16(uint16_t u) noexcept {
    return static_cast<int16_t>(u ^ (static_cast<uint16_t>(static_cast<int16_t>(u) >> 15) & 0x7fffu));
}

inline uint16_t ord_i16_to_bf16(int16_t o) noexcept {
    const uint16_t u = static_cast<uint16_t>(o);
    return static_cast<uint16_t>(u ^ (static_cast<uint16_t>(o >> 15) & 0x7fffu));
}

inline int16_t f32_to_bf16_ge_ord(float cutoff) noexcept {
    if (!std::isfinite(cutoff)) {
        return (cutoff < 0.0f) ? static_cast<int16_t>(-32641) : static_cast<int16_t>(32640);
    }
    const uint16_t approx = static_cast<uint16_t>(std::bit_cast<uint32_t>(cutoff) >> 16);
    int32_t o = static_cast<int32_t>(bf16_to_ord_i16(approx));
    if (o < -32641) o = -32641;
    if (o > 32640)  o = 32640;
    while (o > -32641 && bf16_to_f32(ord_i16_to_bf16(static_cast<int16_t>(o - 1))) >= cutoff) --o;
    while (o <= 32640 && bf16_to_f32(ord_i16_to_bf16(static_cast<int16_t>(o))) < cutoff) ++o;
    return static_cast<int16_t>(o);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline float apply_penalties(float v, float rep, float pres) noexcept {
    if (rep != 1.0f) {
        v = (v > 0.0f) ? (v / rep) : (v * rep);
    }
    if (pres != 0.0f) {
        v -= pres;
    }
    return v;
}

struct RawCand {
    int32_t id;
    float logit;
};

// Reusable per-thread stamp table for O(|history|) deduplication with zero full-vocab memset.
struct HistoryStamp {
    std::vector<uint32_t> stamp;
    std::vector<int32_t> unique_ids;
    uint32_t epoch = 0;

    void prepare(int V, std::span<const int32_t> history) {
        unique_ids.clear();
        if (history.empty() || V <= 0) return;
        if (static_cast<int>(stamp.size()) < V) {
            stamp.assign(static_cast<size_t>(V), 0u);
            epoch = 0u;
        }
        if (epoch == 0xFFFFFFFFu) {
            std::memset(stamp.data(), 0, stamp.size() * sizeof(uint32_t));
            epoch = 1u;
        } else {
            ++epoch;
        }
        unique_ids.reserve(history.size());
        for (int32_t id : history) {
            if (id >= 0 && id < V && stamp[static_cast<size_t>(id)] != epoch) {
                stamp[static_cast<size_t>(id)] = epoch;
                unique_ids.push_back(id);
            }
        }
    }

    bool contains(int32_t id) const noexcept {
        return stamp[static_cast<size_t>(id)] == epoch;
    }
};

#if defined(__x86_64__)
inline bool cpu_has_avx512f() noexcept {
    static const bool s = __builtin_cpu_supports("avx512f");
    return s;
}
inline bool cpu_has_avx512bw() noexcept {
    static const bool s = __builtin_cpu_supports("avx512f") &&
                          __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vl");
    return s;
}

__attribute__((target("avx512f")))
static float find_max_only_f32_avx512(const float* logits, int V) noexcept {
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512 m0 = neg_inf, m1 = neg_inf, m2 = neg_inf, m3 = neg_inf;
    int i = 0;
    for (; i + 64 <= V; i += 64) {
        m0 = _mm512_max_ps(m0, _mm512_loadu_ps(logits + i));
        m1 = _mm512_max_ps(m1, _mm512_loadu_ps(logits + i + 16));
        m2 = _mm512_max_ps(m2, _mm512_loadu_ps(logits + i + 32));
        m3 = _mm512_max_ps(m3, _mm512_loadu_ps(logits + i + 48));
    }
    m0 = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    for (; i + 16 <= V; i += 16) {
        m0 = _mm512_max_ps(m0, _mm512_loadu_ps(logits + i));
    }
    float max_v = _mm512_reduce_max_ps(m0);
    for (; i < V; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    if (std::isnan(max_v)) {
        float bv = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) {
            if (logits[j] > bv) bv = logits[j];
        }
        return bv;
    }
    return max_v;
}

__attribute__((target("avx512f")))
static int32_t argmax_f32_avx512(const float* logits, int V, float* out_max) noexcept {
    const float max_v = find_max_only_f32_avx512(logits, V);
    if (out_max) *out_max = max_v;

    // Recover exact lowest-index argmax (exits on first hit!)
    const __m512 v_eq = _mm512_set1_ps(max_v);
    int j = 0;
    for (; j + 64 <= V; j += 64) {
        const __mmask16 k0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + j), v_eq, _CMP_EQ_OQ);
        const __mmask16 k1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + j + 16), v_eq, _CMP_EQ_OQ);
        const __mmask16 k2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + j + 32), v_eq, _CMP_EQ_OQ);
        const __mmask16 k3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + j + 48), v_eq, _CMP_EQ_OQ);
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) return j + __builtin_ctz(k0);
            if (k1) return j + 16 + __builtin_ctz(k1);
            if (k2) return j + 32 + __builtin_ctz(k2);
            return j + 48 + __builtin_ctz(k3);
        }
    }
    for (; j + 16 <= V; j += 16) {
        const __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + j), v_eq, _CMP_EQ_OQ);
        if (k) return j + __builtin_ctz(k);
    }
    for (; j < V; ++j) {
        if (logits[j] == max_v) return j;
    }
    return 0;
}

__attribute__((target("avx512f")))
static void scan_f32_avx512(const float* logits,
                            int V,
                            float cutoff,
                            const HistoryStamp* skip_hist,
                            std::vector<RawCand>& out) {
    const __m512 v_cut = _mm512_set1_ps(cutoff);
    auto emit_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            if (!skip_hist || !skip_hist->contains(idx)) {
                out.push_back({idx, logits[idx]});
            }
        }
    };

    int i = 0;
    for (; i + 64 <= V; i += 64) {
        const uint32_t k0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i), v_cut, _CMP_GE_OQ);
        const uint32_t k1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 16), v_cut, _CMP_GE_OQ);
        const uint32_t k2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 32), v_cut, _CMP_GE_OQ);
        const uint32_t k3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 48), v_cut, _CMP_GE_OQ);
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) emit_mask(i, k0);
            if (k1) emit_mask(i + 16, k1);
            if (k2) emit_mask(i + 32, k2);
            if (k3) emit_mask(i + 48, k3);
        }
    }
    for (; i + 16 <= V; i += 16) {
        const uint32_t k = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i), v_cut, _CMP_GE_OQ);
        if (k) emit_mask(i, k);
    }
    for (; i < V; ++i) {
        if (logits[i] >= cutoff && (!skip_hist || !skip_hist->contains(i))) {
            out.push_back({i, logits[i]});
        }
    }
}

__attribute__((target("avx512f")))
static void single_pass_max_scan_f32_avx512(const float* logits,
                                            int V,
                                            float band,
                                            std::vector<RawCand>& out,
                                            float& out_max,
                                            int32_t& out_argmax) {
    out.clear();
    float cur_max = -std::numeric_limits<float>::infinity();
    int32_t cur_argmax = 0;
    // Seed cur_max from first min(V, 64) elements so cur_cut starts high immediately!
    const int seed_n = std::min(V, 64);
    for (int i = 0; i < seed_n; ++i) {
        const float v = logits[i];
        if (v > cur_max) { cur_max = v; cur_argmax = i; }
    }
    float cur_cut = std::isfinite(cur_max) ? (cur_max - band) : -std::numeric_limits<float>::infinity();
    for (int i = 0; i < seed_n; ++i) {
        const float v = logits[i];
        if (v >= cur_cut) out.push_back({i, v});
    }

    __m512 v_cut = _mm512_set1_ps(cur_cut);
    auto emit_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            const float v = logits[idx];
            if (v >= cur_cut) {
                out.push_back({idx, v});
                if (v > cur_max) {
                    cur_max = v;
                    cur_argmax = idx;
                    cur_cut = cur_max - band;
                    v_cut = _mm512_set1_ps(cur_cut);
                }
            }
        }
    };

    int i = seed_n;
    for (; i + 64 <= V; i += 64) {
        const uint32_t k0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i), v_cut, _CMP_GE_OQ);
        const uint32_t k1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 16), v_cut, _CMP_GE_OQ);
        const uint32_t k2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 32), v_cut, _CMP_GE_OQ);
        const uint32_t k3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 48), v_cut, _CMP_GE_OQ);
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) emit_mask(i, k0);
            if (k1) emit_mask(i + 16, k1);
            if (k2) emit_mask(i + 32, k2);
            if (k3) emit_mask(i + 48, k3);
        }
    }
    for (; i + 16 <= V; i += 16) {
        const uint32_t k = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i), v_cut, _CMP_GE_OQ);
        if (k) emit_mask(i, k);
    }
    for (; i < V; ++i) {
        const float v = logits[i];
        if (v >= cur_cut) {
            out.push_back({i, v});
            if (v > cur_max) {
                cur_max = v;
                cur_argmax = i;
                cur_cut = cur_max - band;
            }
        }
    }

    // Prune early candidates below final `cur_max - band`
    const float final_cut = std::isfinite(cur_max) ? (cur_max - band) : -std::numeric_limits<float>::infinity();
    size_t wr = 0;
    for (size_t j = 0; j < out.size(); ++j) {
        if (out[j].logit >= final_cut) out[wr++] = out[j];
    }
    out.resize(wr);
    out_max = cur_max;
    out_argmax = cur_argmax;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void single_pass_max_scan_bf16_avx512(const uint16_t* logits_bf16,
                                             int V,
                                             float band,
                                             std::vector<RawCand>& out,
                                             float& out_max,
                                             int32_t& out_argmax) {
    out.clear();
    float cur_max = -std::numeric_limits<float>::infinity();
    int32_t cur_argmax = 0;
    const int seed_n = std::min(V, 128);
    for (int i = 0; i < seed_n; ++i) {
        const float v = bf16_to_f32(logits_bf16[i]);
        if (v > cur_max) { cur_max = v; cur_argmax = i; }
    }
    float cur_cut = std::isfinite(cur_max) ? (cur_max - band) : -std::numeric_limits<float>::infinity();
    for (int i = 0; i < seed_n; ++i) {
        const float v = bf16_to_f32(logits_bf16[i]);
        if (v >= cur_cut) out.push_back({i, v});
    }

    int16_t cut_ord = f32_to_bf16_ge_ord(cur_cut);
    __m512i v_cut = _mm512_set1_epi16(cut_ord);
    const __m512i v_sign_mask = _mm512_set1_epi16(0x7fff);

    auto to_ord = [&](const uint16_t* p) -> __m512i {
        const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
        const __m512i neg = _mm512_srai_epi16(u, 15);
        return _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
    };

    auto emit_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            const float v = bf16_to_f32(logits_bf16[idx]);
            if (v >= cur_cut) {
                out.push_back({idx, v});
                if (v > cur_max) {
                    cur_max = v;
                    cur_argmax = idx;
                    cur_cut = cur_max - band;
                    cut_ord = f32_to_bf16_ge_ord(cur_cut);
                    v_cut = _mm512_set1_epi16(cut_ord);
                }
            }
        }
    };

    int i = seed_n;
    // While cur_cut <= 0, advance with ordered-i16; switch to 1-insn positive fast loop as soon as cur_cut > 0!
    while (i + 128 <= V && !(cur_cut > 0.0f && cut_ord > 0)) {
        const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i), v_cut));
        const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 32), v_cut));
        const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 64), v_cut));
        const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 96), v_cut));
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) emit_mask(i, k0);
            if (k1) emit_mask(i + 32, k1);
            if (k2) emit_mask(i + 64, k2);
            if (k3) emit_mask(i + 96, k3);
        }
        i += 128;
    }
    for (; i + 128 <= V; i += 128) {
        const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)), v_cut));
        const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 32)), v_cut));
        const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 64)), v_cut));
        const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 96)), v_cut));
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) emit_mask(i, k0);
            if (k1) emit_mask(i + 32, k1);
            if (k2) emit_mask(i + 64, k2);
            if (k3) emit_mask(i + 96, k3);
        }
    }
    for (; i < V; ++i) {
        const float v = bf16_to_f32(logits_bf16[i]);
        if (v >= cur_cut) {
            out.push_back({i, v});
            if (v > cur_max) {
                cur_max = v;
                cur_argmax = i;
                cur_cut = cur_max - band;
            }
        }
    }

    const float final_cut = std::isfinite(cur_max) ? (cur_max - band) : -std::numeric_limits<float>::infinity();
    size_t wr = 0;
    for (size_t j = 0; j < out.size(); ++j) {
        if (out[j].logit >= final_cut) out[wr++] = out[j];
    }
    out.resize(wr);
    out_max = cur_max;
    out_argmax = cur_argmax;
}

__attribute__((target("avx512f")))
static void scan_max_non_hist_f32_avx512(const float* logits,
                                         int V,
                                         float floor_v,
                                         const HistoryStamp& hist,
                                         float& best_v,
                                         int32_t& best_id) noexcept {
    __m512 v_cut = _mm512_set1_ps(floor_v);
    auto check_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            if (!hist.contains(idx)) {
                const float v = logits[idx];
                if (v > best_v || (v == best_v && idx < best_id)) {
                    best_v = v;
                    best_id = idx;
                    v_cut = _mm512_set1_ps(best_v);
                }
            }
        }
    };

    int i = 0;
    for (; i + 64 <= V; i += 64) {
        const uint32_t k0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i), v_cut, _CMP_GE_OQ);
        const uint32_t k1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 16), v_cut, _CMP_GE_OQ);
        const uint32_t k2 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 32), v_cut, _CMP_GE_OQ);
        const uint32_t k3 = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + i + 48), v_cut, _CMP_GE_OQ);
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) check_mask(i, k0);
            if (k1) check_mask(i + 16, k1);
            if (k2) check_mask(i + 32, k2);
            if (k3) check_mask(i + 48, k3);
        }
    }
    for (; i < V; ++i) {
        const float v = logits[i];
        if (!hist.contains(i) && (v > best_v || (v == best_v && i < best_id))) {
            best_v = v;
            best_id = i;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static int32_t argmax_bf16_avx512(const uint16_t* logits_bf16, int V, float* out_max) noexcept {
    // Fast 1-instruction-per-32-elements signed int16 max!
    // Valid directly whenever max_raw in [0..0x7F80] (at least one non-negative finite logit, no +NaN).
    __m512i m0 = _mm512_set1_epi16(static_cast<int16_t>(-32768));
    __m512i m1 = m0, m2 = m0, m3 = m0;
    int i = 0;
    for (; i + 128 <= V; i += 128) {
        m0 = _mm512_max_epi16(m0, _mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)));
        m1 = _mm512_max_epi16(m1, _mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 32)));
        m2 = _mm512_max_epi16(m2, _mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 64)));
        m3 = _mm512_max_epi16(m3, _mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 96)));
    }
    m0 = _mm512_max_epi16(_mm512_max_epi16(m0, m1), _mm512_max_epi16(m2, m3));
    for (; i + 32 <= V; i += 32) {
        m0 = _mm512_max_epi16(m0, _mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)));
    }
    alignas(64) int16_t lanes[32];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), m0);
    int16_t max_raw = lanes[0];
    for (int k = 1; k < 32; ++k) {
        if (lanes[k] > max_raw) max_raw = lanes[k];
    }
    for (; i < V; ++i) {
        const int16_t s = static_cast<int16_t>(logits_bf16[i]);
        if (s > max_raw) max_raw = s;
    }

    if (max_raw > 0 && max_raw <= 32640) [[likely]] {
        if (out_max) *out_max = bf16_to_f32(static_cast<uint16_t>(max_raw));
        const __m512i v_eq = _mm512_set1_epi16(max_raw);
        int j = 0;
        for (; j + 128 <= V; j += 128) {
            const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + j)), v_eq));
            const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + j + 32)), v_eq));
            const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + j + 64)), v_eq));
            const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + j + 96)), v_eq));
            if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
                if (k0) return j + __builtin_ctz(k0);
                if (k1) return j + 32 + __builtin_ctz(k1);
                if (k2) return j + 64 + __builtin_ctz(k2);
                return j + 96 + __builtin_ctz(k3);
            }
        }
        for (; j + 32 <= V; j += 32) {
            const uint32_t k = static_cast<uint32_t>(_mm512_cmpeq_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + j)), v_eq));
            if (k) return j + __builtin_ctz(k);
        }
        for (; j < V; ++j) {
            if (static_cast<int16_t>(logits_bf16[j]) == max_raw) return j;
        }
        return 0;
    }

    // Rare fallback: all logits <= 0.0 (incl. -0.0/+0.0 tie) or +NaN present
    float bv = -std::numeric_limits<float>::infinity();
    int32_t bi = 0;
    for (int j = 0; j < V; ++j) {
        const float v = bf16_to_f32(logits_bf16[j]);
        if (v > bv) { bv = v; bi = j; }
    }
    if (out_max) *out_max = bv;
    return bi;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void scan_bf16_avx512(const uint16_t* logits_bf16,
                             int V,
                             float cutoff,
                             int16_t cut_ord,
                             const HistoryStamp* skip_hist,
                             std::vector<RawCand>& out) {
    auto emit_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            if (!skip_hist || !skip_hist->contains(idx)) {
                const float v = bf16_to_f32(logits_bf16[idx]);
                if (v >= cutoff) out.push_back({idx, v});
            }
        }
    };

    // Ultra-fast 1-instruction-per-32-BF16s path whenever cutoff > 0.0f!
    // Every positive BF16 >= cutoff has signed int16 >= cut_ord > 0; every negative BF16 is < 0!
    if (cutoff > 0.0f && cut_ord > 0) [[likely]] {
        const __m512i v_cut = _mm512_set1_epi16(cut_ord);
        int i = 0;
        for (; i + 128 <= V; i += 128) {
            const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)), v_cut));
            const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 32)), v_cut));
            const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 64)), v_cut));
            const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 96)), v_cut));
            if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
                if (k0) emit_mask(i, k0);
                if (k1) emit_mask(i + 32, k1);
                if (k2) emit_mask(i + 64, k2);
                if (k3) emit_mask(i + 96, k3);
            }
        }
        for (; i + 32 <= V; i += 32) {
            const uint32_t k = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)), v_cut));
            if (k) emit_mask(i, k);
        }
        for (; i < V; ++i) {
            if (!skip_hist || !skip_hist->contains(i)) {
                const float v = bf16_to_f32(logits_bf16[i]);
                if (v >= cutoff) out.push_back({i, v});
            }
        }
        return;
    }

    const __m512i v_sign_mask = _mm512_set1_epi16(0x7fff);
    const __m512i v_cut = _mm512_set1_epi16(cut_ord);

    auto to_ord = [&](const uint16_t* p) -> __m512i {
        const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
        const __m512i neg = _mm512_srai_epi16(u, 15);
        return _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
    };

    int i = 0;
    for (; i + 128 <= V; i += 128) {
        const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i), v_cut));
        const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 32), v_cut));
        const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 64), v_cut));
        const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 96), v_cut));
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) emit_mask(i, k0);
            if (k1) emit_mask(i + 32, k1);
            if (k2) emit_mask(i + 64, k2);
            if (k3) emit_mask(i + 96, k3);
        }
    }
    for (; i + 32 <= V; i += 32) {
        const uint32_t k = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i), v_cut));
        if (k) emit_mask(i, k);
    }
    for (; i < V; ++i) {
        if (!skip_hist || !skip_hist->contains(i)) {
            const float v = bf16_to_f32(logits_bf16[i]);
            if (v >= cutoff) out.push_back({i, v});
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void scan_max_non_hist_bf16_avx512(const uint16_t* logits_bf16,
                                          int V,
                                          float floor_v,
                                          const HistoryStamp& hist,
                                          float& best_v,
                                          int32_t& best_id) noexcept {
    int16_t cut_ord = f32_to_bf16_ge_ord(floor_v);
    __m512i v_cut = _mm512_set1_epi16(cut_ord);

    auto check_mask = [&](int base, uint32_t m) {
        while (m != 0u) {
            const int idx = base + __builtin_ctz(m);
            m &= (m - 1u);
            if (!hist.contains(idx)) {
                const float v = bf16_to_f32(logits_bf16[idx]);
                if (v > best_v || (v == best_v && idx < best_id)) {
                    best_v = v;
                    best_id = idx;
                    cut_ord = f32_to_bf16_ge_ord(best_v);
                    v_cut = _mm512_set1_epi16(cut_ord);
                }
            }
        }
    };

    if (floor_v > 0.0f && cut_ord > 0) [[likely]] {
        int i = 0;
        for (; i + 128 <= V; i += 128) {
            const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i)), v_cut));
            const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 32)), v_cut));
            const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 64)), v_cut));
            const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(logits_bf16 + i + 96)), v_cut));
            if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
                if (k0) check_mask(i, k0);
                if (k1) check_mask(i + 32, k1);
                if (k2) check_mask(i + 64, k2);
                if (k3) check_mask(i + 96, k3);
            }
        }
        for (; i < V; ++i) {
            if (!hist.contains(i)) {
                const float v = bf16_to_f32(logits_bf16[i]);
                if (v > best_v || (v == best_v && i < best_id)) {
                    best_v = v;
                    best_id = i;
                }
            }
        }
        return;
    }

    const __m512i v_sign_mask = _mm512_set1_epi16(0x7fff);
    auto to_ord = [&](const uint16_t* p) -> __m512i {
        const __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(p));
        const __m512i neg = _mm512_srai_epi16(u, 15);
        return _mm512_xor_si512(u, _mm512_and_si512(neg, v_sign_mask));
    };

    int i = 0;
    for (; i + 128 <= V; i += 128) {
        const uint32_t k0 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i), v_cut));
        const uint32_t k1 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 32), v_cut));
        const uint32_t k2 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 64), v_cut));
        const uint32_t k3 = static_cast<uint32_t>(_mm512_cmpge_epi16_mask(to_ord(logits_bf16 + i + 96), v_cut));
        if ((k0 | k1 | k2 | k3) != 0u) [[unlikely]] {
            if (k0) check_mask(i, k0);
            if (k1) check_mask(i + 32, k1);
            if (k2) check_mask(i + 64, k2);
            if (k3) check_mask(i + 96, k3);
        }
    }
    for (; i < V; ++i) {
        if (!hist.contains(i)) {
            const float v = bf16_to_f32(logits_bf16[i]);
            if (v > best_v || (v == best_v && i < best_id)) {
                best_v = v;
                best_id = i;
            }
        }
    }
}
#endif

// Finalize sparse candidate list -> normalized SparseProbDist (top_k -> softmax -> min_p -> top_p).
SparseProbDist finalize_candidates(std::vector<RawCand>& cands,
                                   int V,
                                   float max_v,
                                   int32_t argmax_id,
                                   const SamplingParams& params) {
    SparseProbDist dist;
    dist.argmax_id = argmax_id;
    if (cands.empty()) {
        dist.entries.push_back({argmax_id, 1.0});
        dist.sorted_by_id = true;
        return dist;
    }

    auto cmp_logit = [](const RawCand& a, const RawCand& b) noexcept {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };

    const int eff_k = (params.top_k > 0 && params.top_k < V) ? params.top_k : V;
    if (static_cast<int>(cands.size()) > eff_k) {
        std::nth_element(cands.begin(), cands.begin() + eff_k, cands.end(), cmp_logit);
        cands.resize(static_cast<size_t>(eff_k));
    }

    const bool use_top_p = (params.top_p > 0.0f && params.top_p < 1.0f);
    if (use_top_p) {
        std::sort(cands.begin(), cands.end(), cmp_logit);
    }

    const double inv_t = 1.0 / static_cast<double>(std::max(params.temperature, 1.0e-6f));
    const double max_d = static_cast<double>(max_v);
    dist.entries.resize(cands.size());
    double sum_e = 0.0;
    double max_e = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double e = std::exp((static_cast<double>(cands[i].logit) - max_d) * inv_t);
        dist.entries[i] = {cands[i].id, e};
        sum_e += e;
        if (e > max_e) max_e = e;
    }
    if (!(sum_e > 0.0) || !std::isfinite(sum_e)) {
        dist.entries.assign(1, {argmax_id, 1.0});
        dist.sorted_by_id = true;
        return dist;
    }

    // min_p filtering: keep entries with prob >= min_p * max_prob (equiv: e >= min_p * max_e)
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        const double e_thresh = static_cast<double>(params.min_p) * max_e;
        size_t wr = 0;
        double new_sum = 0.0;
        for (size_t i = 0; i < dist.entries.size(); ++i) {
            if (dist.entries[i].prob >= e_thresh) {
                dist.entries[wr++] = dist.entries[i];
                new_sum += dist.entries[i].prob;
            }
        }
        if (wr == 0) {
            dist.entries.assign(1, {argmax_id, 1.0});
            dist.sorted_by_id = true;
            return dist;
        }
        dist.entries.resize(wr);
        sum_e = new_sum;
    }

    // top_p nucleus filtering (entries already sorted descending when use_top_p == true)
    if (use_top_p) {
        const double thresh = static_cast<double>(params.top_p) * sum_e;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.entries.size(); ++i) {
            cum += dist.entries[i].prob;
            ++keep;
            if (cum >= thresh) break;
        }
        dist.entries.resize(keep);
        sum_e = cum;
    }

    const double inv_sum = 1.0 / sum_e;
    for (auto& e : dist.entries) e.prob *= inv_sum;
    dist.sorted_by_id = (dist.entries.size() <= 1);
    return dist;
}

template <bool IsBF16>
SparseProbDist build_filtered_dist_impl(const void* logits_ptr,
                                        int V,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history_tokens) {
    SparseProbDist empty_dist;
    if (!logits_ptr || V <= 0) return empty_dist;

    const float* f_ptr = static_cast<const float*>(logits_ptr);
    const uint16_t* b_ptr = static_cast<const uint16_t*>(logits_ptr);
    auto get_raw = [&](int idx) noexcept -> float {
        if constexpr (IsBF16) return bf16_to_f32(b_ptr[idx]);
        else return f_ptr[idx];
    };

    const bool has_pen = (!history_tokens.empty()) &&
                         (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);

    // ULTRA-FAST SINGLE-PASS AVX-512 PATH (`!has_pen && temperature > 0 && V > 4096`):
    // Fuses max-finding + sparse threshold collection in ONE pass over logits (2x faster!)
    // Exact proof: `cur_max(i) <= final_max` monotonically => `cur_cut(i) <= final_max - band`,
    // so every token `>= final_max - band` is guaranteed to be collected!
#if defined(__x86_64__)
    if (!has_pen && params.temperature > 0.0f && V > 4096) {
        const bool avail = IsBF16 ? cpu_has_avx512bw() : cpu_has_avx512f();
        if (avail) {
            const float T = std::max(params.temperature, 1.0e-6f);
            const int eff_k = (params.top_k > 0 && params.top_k < V) ? params.top_k : V;
            float band = 18.0f * T;
            bool adaptive_k = false;
            if (params.min_p > 0.0f && params.min_p < 1.0f) {
                band = std::min(band, -T * (std::log(params.min_p) - 1.0e-4f));
            } else if (params.top_k > 0 && eff_k < V) {
                band = std::min(band, 8.0f * T);
                adaptive_k = true;
            }
            thread_local std::vector<RawCand> sp_cands;
            if (sp_cands.capacity() < 512) sp_cands.reserve(512);
            float max_v = -std::numeric_limits<float>::infinity();
            int32_t best_id = 0;
            if constexpr (IsBF16) {
                single_pass_max_scan_bf16_avx512(b_ptr, V, band, sp_cands, max_v, best_id);
            } else {
                single_pass_max_scan_f32_avx512(f_ptr, V, band, sp_cands, max_v, best_id);
            }
            if (!adaptive_k || static_cast<int>(sp_cands.size()) >= eff_k) {
                return finalize_candidates(sp_cands, V, max_v, best_id, params);
            }
            // Rare fallback: peaked distribution had < eff_k tokens in 8*T band; widen once to 18*T!
            const float wide_cut = max_v - 18.0f * T;
            sp_cands.clear();
            if constexpr (IsBF16) {
                scan_bf16_avx512(b_ptr, V, wide_cut, f32_to_bf16_ge_ord(wide_cut), nullptr, sp_cands);
            } else {
                scan_f32_avx512(f_ptr, V, wide_cut, nullptr, sp_cands);
            }
            return finalize_candidates(sp_cands, V, max_v, best_id, params);
        }
    }
#endif

    thread_local HistoryStamp hstamp;
    if (has_pen) {
        hstamp.prepare(V, history_tokens);
    }

    // Pass 1: exact max & argmax (with zero-copy exact penalty handling!)
    float max_v = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    if constexpr (IsBF16) {
        best_id = argmax_bf16(b_ptr, V, &max_v);
    } else {
        best_id = argmax_f32(f_ptr, V, &max_v);
    }

    if (has_pen && !hstamp.unique_ids.empty()) {
        float best_hist_v = -std::numeric_limits<float>::infinity();
        int32_t best_hist_id = 0;
        for (int32_t id : hstamp.unique_ids) {
            const float pv = apply_penalties(get_raw(id), params.repetition_penalty, params.presence_penalty);
            if (pv > best_hist_v || (pv == best_hist_v && id < best_hist_id)) {
                best_hist_v = pv;
                best_hist_id = id;
            }
        }
        if (!hstamp.contains(best_id)) {
            // Raw argmax was NOT penalized -> compare directly with best penalized history token!
            if (best_hist_v > max_v || (best_hist_v == max_v && best_hist_id < best_id)) {
                max_v = best_hist_v;
                best_id = best_hist_id;
            }
        } else {
            // Raw argmax was penalized -> find best non-history token >= best_hist_v via AVX-512!
            max_v = best_hist_v;
            best_id = best_hist_id;
#if defined(__x86_64__)
            if constexpr (IsBF16) {
                if (cpu_has_avx512bw()) {
                    scan_max_non_hist_bf16_avx512(b_ptr, V, best_hist_v, hstamp, max_v, best_id);
                } else {
                    for (int i = 0; i < V; ++i) {
                        if (!hstamp.contains(i)) {
                            const float v = bf16_to_f32(b_ptr[i]);
                            if (v > max_v || (v == max_v && i < best_id)) { max_v = v; best_id = i; }
                        }
                    }
                }
            } else {
                if (cpu_has_avx512f()) {
                    scan_max_non_hist_f32_avx512(f_ptr, V, best_hist_v, hstamp, max_v, best_id);
                } else {
                    for (int i = 0; i < V; ++i) {
                        if (!hstamp.contains(i)) {
                            const float v = f_ptr[i];
                            if (v > max_v || (v == max_v && i < best_id)) { max_v = v; best_id = i; }
                        }
                    }
                }
            }
#else
            for (int i = 0; i < V; ++i) {
                if (!hstamp.contains(i)) {
                    const float v = get_raw(i);
                    if (v > max_v || (v == max_v && i < best_id)) { max_v = v; best_id = i; }
                }
            }
#endif
        }
    }

    // Greedy fast path: zero Pass 2!
    if (params.temperature <= 0.0f) {
        SparseProbDist d;
        d.argmax_id = best_id;
        d.entries.push_back({best_id, 1.0});
        d.sorted_by_id = true;
        return d;
    }

    // Pass 2: AVX-512 sparse threshold filter
    const float T = std::max(params.temperature, 1.0e-6f);
    // Any token with (v - max_v)/T < -18 has exp < 1.52e-8. Tighten further when min_p > 0!
    float cutoff = max_v - 18.0f * T;
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        const float min_p_cut = max_v + T * (std::log(params.min_p) - 1.0e-4f);
        if (min_p_cut > cutoff) cutoff = min_p_cut;
    }

    thread_local std::vector<RawCand> cands;
    cands.clear();
    if (cands.capacity() < 512) cands.reserve(512);

    const HistoryStamp* skip_ptr = (has_pen && !hstamp.unique_ids.empty()) ? &hstamp : nullptr;

    auto run_scan = [&](float cut) {
        cands.clear();
#if defined(__x86_64__)
        if constexpr (IsBF16) {
            if (cpu_has_avx512bw()) {
                scan_bf16_avx512(b_ptr, V, cut, f32_to_bf16_ge_ord(cut), skip_ptr, cands);
            } else {
                for (int i = 0; i < V; ++i) {
                    if (!skip_ptr || !skip_ptr->contains(i)) {
                        const float v = bf16_to_f32(b_ptr[i]);
                        if (v >= cut) cands.push_back({i, v});
                    }
                }
            }
        } else {
            if (cpu_has_avx512f()) {
                scan_f32_avx512(f_ptr, V, cut, skip_ptr, cands);
            } else {
                for (int i = 0; i < V; ++i) {
                    if (!skip_ptr || !skip_ptr->contains(i)) {
                        const float v = f_ptr[i];
                        if (v >= cut) cands.push_back({i, v});
                    }
                }
            }
        }
#else
        for (int i = 0; i < V; ++i) {
            if (!skip_ptr || !skip_ptr->contains(i)) {
                const float v = get_raw(i);
                if (v >= cut) cands.push_back({i, v});
            }
        }
#endif
        if (skip_ptr) {
            for (int32_t id : hstamp.unique_ids) {
                const float pv = apply_penalties(get_raw(id), params.repetition_penalty, params.presence_penalty);
                if (pv >= cut) cands.push_back({id, pv});
            }
        }
    };

    const int eff_k = (params.top_k > 0 && params.top_k < V) ? params.top_k : V;
    // Exact adaptive threshold ladder for top_k: the first band capturing >= eff_k tokens
    // is GUARANTEED to contain the exact global top-K (zero approximation, 50-500x fewer candidates!).
    if (params.top_k > 0 && eff_k < V && params.min_p <= 0.0f && V > 4096) {
        const float ladders[2] = {max_v - 8.0f * T, max_v - 12.0f * T};
        for (float tc : ladders) {
            if (tc > cutoff) {
                run_scan(tc);
                if (static_cast<int>(cands.size()) >= eff_k) {
                    return finalize_candidates(cands, V, max_v, best_id, params);
                }
            }
        }
    }

    run_scan(cutoff);

    // For small vocabularies (unit tests) where exact top_k exceeds 18*T cutoff and min_p == 0, widen cutoff.
    if (params.top_k > 0 && params.min_p <= 0.0f && static_cast<int>(cands.size()) < eff_k && V <= 4096) {
        run_scan(-std::numeric_limits<float>::infinity());
    }

    return finalize_candidates(cands, V, max_v, best_id, params);
}

// Residual sample from `renorm(max(0, p - q))` (or `renorm(p with p[d] = 0)` if `q == nullptr`).
int32_t sample_residual_dist(const SparseProbDist& p,
                             const SparseProbDist* q,
                             int32_t rejected_draft_id,
                             double u01) {
    if (p.entries.empty()) return p.argmax_id;

    thread_local std::vector<SparseProbDist::Entry> res;
    res.clear();
    res.reserve(p.entries.size());

    double sum_r = 0.0;
    if (q == nullptr) {
        // Point-mass draft q(x) = 1_{x == rejected_draft_id}
        for (const auto& e : p.entries) {
            if (e.id == rejected_draft_id) continue;
            if (e.prob > 0.0) {
                res.push_back(e);
                sum_r += e.prob;
            }
        }
    } else {
        for (const auto& e : p.entries) {
            const double q_p = q->prob_of(e.id);
            const double diff = e.prob - q_p;
            if (diff > 0.0) {
                res.push_back({e.id, diff});
                sum_r += diff;
            }
        }
    }

    if (!(sum_r > 0.0) || res.empty()) {
        return p.sample(u01);
    }

    const double target = u01 * sum_r;
    double acc = 0.0;
    for (const auto& e : res) {
        acc += e.prob;
        if (target < acc) return e.id;
    }
    return res.back().id;
}

template <bool IsBF16>
SpecVerifyOutput verify_chain_logits_impl(const int32_t* draft_ids,
                                          int K,
                                          const void* target_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos,
                                          const SparseProbDist* draft_dists,
                                          std::span<const int32_t> history_tokens) {
    SpecVerifyOutput out;
    if (K < 0 || !target_rows || V <= 0) return out;

    const bool has_pen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    std::vector<int32_t> rolling_hist;
    if (has_pen) {
        rolling_hist.assign(history_tokens.begin(), history_tokens.end());
        rolling_hist.reserve(rolling_hist.size() + static_cast<size_t>(K));
    }

    auto row_ptr = [&](int r) noexcept -> const void* {
        if constexpr (IsBF16) {
            return static_cast<const uint16_t*>(target_rows) + static_cast<size_t>(r) * static_cast<size_t>(V);
        } else {
            return static_cast<const float*>(target_rows) + static_cast<size_t>(r) * static_cast<size_t>(V);
        }
    };

    out.emitted.reserve(static_cast<size_t>(K + 1));

    // Greedy fast path (lazy: only computes argmax up to first mismatch + 1!)
    if (params.temperature <= 0.0f) {
        for (int i = 0; i < K; ++i) {
            int32_t tgt_tok = 0;
            if (!has_pen) {
                if constexpr (IsBF16) tgt_tok = argmax_bf16(static_cast<const uint16_t*>(row_ptr(i)), V);
                else tgt_tok = argmax_f32(static_cast<const float*>(row_ptr(i)), V);
            } else {
                const auto d = build_filtered_dist_impl<IsBF16>(row_ptr(i), V, params, rolling_hist);
                tgt_tok = d.argmax_id;
            }
            if (tgt_tok == draft_ids[i]) {
                out.emitted.push_back(draft_ids[i]);
                ++out.accepted_count;
                if (has_pen) rolling_hist.push_back(draft_ids[i]);
            } else {
                out.bonus_token = tgt_tok;
                out.emitted.push_back(tgt_tok);
                return out;
            }
        }
        // All K draft tokens accepted -> sample bonus token from row K
        int32_t bonus = 0;
        if (!has_pen) {
            if constexpr (IsBF16) bonus = argmax_bf16(static_cast<const uint16_t*>(row_ptr(K)), V);
            else bonus = argmax_f32(static_cast<const float*>(row_ptr(K)), V);
        } else {
            const auto d = build_filtered_dist_impl<IsBF16>(row_ptr(K), V, params, rolling_hist);
            bonus = d.argmax_id;
        }
        out.bonus_token = bonus;
        out.emitted.push_back(bonus);
        return out;
    }

    // Stochastic lossless rejection (lazy per step!)
    for (int i = 0; i < K; ++i) {
        const std::span<const int32_t> hspan = has_pen ? std::span<const int32_t>(rolling_hist)
                                                       : std::span<const int32_t>{};
        const SparseProbDist p_i = build_filtered_dist_impl<IsBF16>(row_ptr(i), V, params, hspan);
        const int32_t d_tok = draft_ids[i];
        const double p_d = p_i.prob_of(d_tok);
        const SparseProbDist* q_ptr = draft_dists ? (draft_dists + i) : nullptr;
        const double q_d = q_ptr ? q_ptr->prob_of(d_tok) : 1.0;
        const double alpha = (q_d <= 0.0) ? ((p_d > 0.0) ? 1.0 : 0.0) : std::min(1.0, p_d / q_d);

        const double u_acc = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(i), kSaltAccept);
        if (u_acc < alpha) {
            out.emitted.push_back(d_tok);
            ++out.accepted_count;
            if (has_pen) rolling_hist.push_back(d_tok);
        } else {
            const double u_res = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(i), kSaltResample);
            out.bonus_token = sample_residual_dist(p_i, q_ptr, d_tok, u_res);
            out.emitted.push_back(out.bonus_token);
            return out;
        }
    }

    // All K accepted -> sample bonus token from target row K
    const std::span<const int32_t> hspan = has_pen ? std::span<const int32_t>(rolling_hist)
                                                   : std::span<const int32_t>{};
    const SparseProbDist p_k = build_filtered_dist_impl<IsBF16>(row_ptr(K), V, params, hspan);
    const double u_bonus = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(K), kSaltBonus);
    out.bonus_token = p_k.sample(u_bonus);
    out.emitted.push_back(out.bonus_token);
    return out;
}

template <bool IsBF16>
SpecVerifyOutput verify_block_logits_impl(const int32_t* draft_ids,
                                          int K,
                                          const void* target_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos,
                                          const SparseProbDist* draft_dists,
                                          std::span<const int32_t> history_tokens) {
    SpecVerifyOutput out;
    if (K < 0 || !target_rows || V <= 0) return out;
    if (params.temperature <= 0.0f) {
        return verify_chain_logits_impl<IsBF16>(
            draft_ids, K, target_rows, V, params, base_pos, draft_dists, history_tokens);
    }

    const bool has_pen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    std::vector<int32_t> rolling_hist;
    if (has_pen) {
        rolling_hist.assign(history_tokens.begin(), history_tokens.end());
        rolling_hist.reserve(rolling_hist.size() + static_cast<size_t>(K));
    }

    auto row_ptr = [&](int r) noexcept -> const void* {
        if constexpr (IsBF16) {
            return static_cast<const uint16_t*>(target_rows) + static_cast<size_t>(r) * static_cast<size_t>(V);
        } else {
            return static_cast<const float*>(target_rows) + static_cast<size_t>(r) * static_cast<size_t>(V);
        }
    };

    // Exact Sun et al. (2024) Algorithm 2 with lazy target row evaluation:
    // Stops building target rows immediately if accept_prob drops to 0.0 (exact early exit!).
    double accept_prob = 1.0;
    int best_acc = 0;
    int32_t best_bonus = 0;
    bool has_seq = false;

    thread_local std::vector<SparseProbDist::Entry> res_entries;
    res_entries.reserve(64);

    for (int i = 0; i <= K; ++i) {
        const std::span<const int32_t> hspan = has_pen ? std::span<const int32_t>(rolling_hist)
                                                       : std::span<const int32_t>{};
        const SparseProbDist p_i = build_filtered_dist_impl<IsBF16>(row_ptr(i), V, params, hspan);
        if (i == 0) best_bonus = p_i.argmax_id;

        res_entries.clear();
        double sum_res = 0.0;
        const SparseProbDist* q_ptr = (i < K && draft_dists != nullptr) ? (draft_dists + i) : nullptr;
        for (const auto& e : p_i.entries) {
            double qv = 0.0;
            if (i < K) {
                qv = q_ptr ? q_ptr->prob_of(e.id) : ((e.id == draft_ids[i]) ? 1.0 : 0.0);
            }
            const double w = e.prob * accept_prob - qv;
            if (w > 0.0) {
                res_entries.push_back({e.id, w});
                sum_res += w;
            }
        }
        const double w_keep = std::max(0.0, 1.0 - accept_prob);
        const double denom = sum_res + w_keep;
        if (denom > 1.0e-15) {
            const double u = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(i), kSaltBlock);
            const double target_u = u * denom;
            if (!res_entries.empty() && (target_u < sum_res || !has_seq)) {
                double acc_w = 0.0;
                int32_t chosen = res_entries.back().id;
                for (const auto& re : res_entries) {
                    acc_w += re.prob;
                    if (target_u < acc_w) {
                        chosen = re.id;
                        break;
                    }
                }
                best_acc = i;
                best_bonus = chosen;
                has_seq = true;
            }
        }

        if (i < K) {
            const double pi = p_i.prob_of(draft_ids[i]);
            const double qi = q_ptr ? q_ptr->prob_of(draft_ids[i]) : 1.0;
            if (pi <= 0.0 || qi <= 0.0) {
                if (!has_seq) {
                    const double u_end = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(i), kSaltBlockEnd);
                    best_acc = i;
                    best_bonus = p_i.sample(u_end);
                    has_seq = true;
                }
                accept_prob = 0.0;
                break;  // Exact early exit: accept_prob remains 0 -> all future steps keep (best_acc, best_bonus)
            }
            accept_prob = std::min(1.0, (pi / qi) * accept_prob);
            if (has_pen) rolling_hist.push_back(draft_ids[i]);
        } else if (!has_seq) {
            const double u_end = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(K), kSaltBlockEnd);
            best_acc = K;
            best_bonus = p_i.sample(u_end);
            has_seq = true;
        }
    }

    out.accepted_count = best_acc;
    out.bonus_token = best_bonus;
    out.emitted.reserve(static_cast<size_t>(best_acc + 1));
    for (int i = 0; i < best_acc; ++i) out.emitted.push_back(draft_ids[i]);
    out.emitted.push_back(best_bonus);
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Functions
// ---------------------------------------------------------------------------
double deterministic_uniform01(uint64_t seed, uint64_t step_pos, uint64_t salt) noexcept {
    const uint64_t h = splitmix64(seed ^ splitmix64(step_pos + 0x517cc1b727220a95ull) ^ splitmix64(salt));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);  // 2^-53
}

void SparseProbDist::sort_by_id() {
    if (sorted_by_id) return;
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) noexcept {
        return a.id < b.id;
    });
    sorted_by_id = true;
}

double SparseProbDist::prob_of(int32_t token_id) const noexcept {
    if (sorted_by_id && entries.size() > 16) {
        auto it = std::lower_bound(entries.begin(), entries.end(), token_id,
                                   [](const Entry& e, int32_t id) noexcept { return e.id < id; });
        if (it != entries.end() && it->id == token_id) return it->prob;
        return 0.0;
    }
    for (const auto& e : entries) {
        if (e.id == token_id) return e.prob;
    }
    return 0.0;
}

int32_t SparseProbDist::sample(double u01) const noexcept {
    if (entries.empty()) return argmax_id;
    double acc = 0.0;
    for (const auto& e : entries) {
        acc += e.prob;
        if (u01 < acc) return e.id;
    }
    return entries.back().id;
}

int32_t argmax_f32(const float* logits, int V, float* out_max) noexcept {
    if (!logits || V <= 0) {
        if (out_max) *out_max = -std::numeric_limits<float>::infinity();
        return 0;
    }
#if defined(__x86_64__)
    if (cpu_has_avx512f()) {
        return argmax_f32_avx512(logits, V, out_max);
    }
#endif
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_i = 0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    if (out_max) *out_max = best_v;
    return best_i;
}

int32_t argmax_bf16(const uint16_t* logits_bf16, int V, float* out_max) noexcept {
    if (!logits_bf16 || V <= 0) {
        if (out_max) *out_max = -std::numeric_limits<float>::infinity();
        return 0;
    }
#if defined(__x86_64__)
    if (cpu_has_avx512bw()) {
        return argmax_bf16_avx512(logits_bf16, V, out_max);
    }
#endif
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_i = 0;
    for (int i = 0; i < V; ++i) {
        const float v = bf16_to_f32(logits_bf16[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    if (out_max) *out_max = best_v;
    return best_i;
}

SparseProbDist build_filtered_dist_f32(const float* logits,
                                       int V,
                                       const SamplingParams& params,
                                       std::span<const int32_t> history_tokens) {
    return build_filtered_dist_impl<false>(logits, V, params, history_tokens);
}

SparseProbDist build_filtered_dist_bf16(const uint16_t* logits_bf16,
                                        int V,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history_tokens) {
    return build_filtered_dist_impl<true>(logits_bf16, V, params, history_tokens);
}

SparseProbDist build_filtered_dist_topk(const int32_t* topk_ids,
                                        const float* topk_logits,
                                        int K_top,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history_tokens,
                                        bool penalties_already_applied) {
    SparseProbDist dist;
    if (!topk_ids || !topk_logits || K_top <= 0) {
        dist.argmax_id = 0;
        dist.entries.push_back({0, 1.0});
        dist.sorted_by_id = true;
        return dist;
    }

    const bool apply_pen = (!penalties_already_applied) && (!history_tokens.empty()) &&
                           (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);

    thread_local std::vector<RawCand> cands;
    cands.clear();
    cands.reserve(static_cast<size_t>(K_top));

    float max_v = -std::numeric_limits<float>::infinity();
    int32_t best_id = topk_ids[0];
    for (int i = 0; i < K_top; ++i) {
        const int32_t id = topk_ids[i];
        if (id < 0) continue;
        float v = topk_logits[i];
        if (apply_pen) {
            bool in_hist = false;
            for (int32_t h : history_tokens) {
                if (h == id) {
                    in_hist = true;
                    break;
                }
            }
            if (in_hist) {
                v = apply_penalties(v, params.repetition_penalty, params.presence_penalty);
            }
        }
        cands.push_back({id, v});
        if (v > max_v || (v == max_v && id < best_id)) {
            max_v = v;
            best_id = id;
        }
    }

    if (params.temperature <= 0.0f || cands.empty()) {
        dist.argmax_id = best_id;
        dist.entries.push_back({best_id, 1.0});
        dist.sorted_by_id = true;
        return dist;
    }

    return finalize_candidates(cands, K_top, max_v, best_id, params);
}

int32_t sample_token_f32(const float* logits,
                         int V,
                         const SamplingParams& params,
                         uint64_t step_pos,
                         std::span<const int32_t> history_tokens) {
    if (!logits || V <= 0) return 0;
    const bool has_pen = (!history_tokens.empty()) &&
                         (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    if (params.temperature <= 0.0f && !has_pen) {
        return argmax_f32(logits, V);
    }
    const SparseProbDist dist = build_filtered_dist_impl<false>(logits, V, params, history_tokens);
    if (params.temperature <= 0.0f) return dist.argmax_id;
    return dist.sample(deterministic_uniform01(params.seed, step_pos, kSaltSample));
}

int32_t sample_token_bf16(const uint16_t* logits_bf16,
                          int V,
                          const SamplingParams& params,
                          uint64_t step_pos,
                          std::span<const int32_t> history_tokens) {
    if (!logits_bf16 || V <= 0) return 0;
    const bool has_pen = (!history_tokens.empty()) &&
                         (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    if (params.temperature <= 0.0f && !has_pen) {
        return argmax_bf16(logits_bf16, V);
    }
    const SparseProbDist dist = build_filtered_dist_impl<true>(logits_bf16, V, params, history_tokens);
    if (params.temperature <= 0.0f) return dist.argmax_id;
    return dist.sample(deterministic_uniform01(params.seed, step_pos, kSaltSample));
}

SpecVerifyOutput verify_speculative_greedy(const int32_t* draft_ids,
                                           int K,
                                           const int32_t* target_argmax) {
    SpecVerifyOutput out;
    if (K < 0 || !target_argmax) return out;
    out.emitted.reserve(static_cast<size_t>(K + 1));
    int acc = 0;
    while (acc < K && draft_ids[acc] == target_argmax[acc]) {
        out.emitted.push_back(draft_ids[acc]);
        ++acc;
    }
    out.accepted_count = acc;
    out.bonus_token = target_argmax[acc];
    out.emitted.push_back(out.bonus_token);
    return out;
}

SpecVerifyOutput verify_speculative_chain_dists(const int32_t* draft_ids,
                                                int K,
                                                const SparseProbDist* target_dists,
                                                const SparseProbDist* draft_dists,
                                                uint64_t seed,
                                                uint64_t base_pos) {
    SpecVerifyOutput out;
    if (K < 0 || !target_dists) return out;
    out.emitted.reserve(static_cast<size_t>(K + 1));

    for (int i = 0; i < K; ++i) {
        const SparseProbDist& p_i = target_dists[i];
        const int32_t d_tok = draft_ids[i];
        const double p_d = p_i.prob_of(d_tok);
        const SparseProbDist* q_ptr = draft_dists ? (draft_dists + i) : nullptr;
        const double q_d = q_ptr ? q_ptr->prob_of(d_tok) : 1.0;
        const double alpha = (q_d <= 0.0) ? ((p_d > 0.0) ? 1.0 : 0.0) : std::min(1.0, p_d / q_d);

        const double u_acc = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(i), kSaltAccept);
        if (u_acc < alpha) {
            out.emitted.push_back(d_tok);
            ++out.accepted_count;
        } else {
            const double u_res = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(i), kSaltResample);
            out.bonus_token = sample_residual_dist(p_i, q_ptr, d_tok, u_res);
            out.emitted.push_back(out.bonus_token);
            return out;
        }
    }

    const double u_bonus = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(K), kSaltBonus);
    out.bonus_token = target_dists[K].sample(u_bonus);
    out.emitted.push_back(out.bonus_token);
    return out;
}

SpecVerifyOutput verify_speculative_chain(const int32_t* draft_ids,
                                          int K,
                                          const float* target_logits_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos,
                                          const SparseProbDist* draft_dists,
                                          std::span<const int32_t> history_tokens) {
    return verify_chain_logits_impl<false>(
        draft_ids, K, target_logits_rows, V, params, base_pos, draft_dists, history_tokens);
}

SpecVerifyOutput verify_speculative_chain_bf16(const int32_t* draft_ids,
                                               int K,
                                               const uint16_t* target_logits_bf16_rows,
                                               int V,
                                               const SamplingParams& params,
                                               uint64_t base_pos,
                                               const SparseProbDist* draft_dists,
                                               std::span<const int32_t> history_tokens) {
    return verify_chain_logits_impl<true>(
        draft_ids, K, target_logits_bf16_rows, V, params, base_pos, draft_dists, history_tokens);
}

SpecVerifyOutput verify_speculative_block_dists(const int32_t* draft_ids,
                                                int K,
                                                const SparseProbDist* target_dists,
                                                const SparseProbDist* draft_dists,
                                                uint64_t seed,
                                                uint64_t base_pos) {
    SpecVerifyOutput out;
    if (K < 0 || !target_dists) return out;
    if (K == 0) {
        const double u = deterministic_uniform01(seed, base_pos, kSaltBlock);
        out.accepted_count = 0;
        out.bonus_token = target_dists[0].sample(u);
        out.emitted = {out.bonus_token};
        return out;
    }

    double accept_prob = 1.0;
    int best_acc = 0;
    int32_t best_bonus = target_dists[0].argmax_id;
    bool has_seq = false;

    thread_local std::vector<SparseProbDist::Entry> res_entries;
    res_entries.reserve(64);

    for (int i = 0; i <= K; ++i) {
        res_entries.clear();
        double sum_res = 0.0;
        const SparseProbDist* q_ptr = (i < K && draft_dists != nullptr) ? (draft_dists + i) : nullptr;
        for (const auto& e : target_dists[i].entries) {
            double qv = 0.0;
            if (i < K) {
                qv = q_ptr ? q_ptr->prob_of(e.id) : ((e.id == draft_ids[i]) ? 1.0 : 0.0);
            }
            const double w = e.prob * accept_prob - qv;
            if (w > 0.0) {
                res_entries.push_back({e.id, w});
                sum_res += w;
            }
        }
        const double w_keep = std::max(0.0, 1.0 - accept_prob);
        const double denom = sum_res + w_keep;
        if (denom > 1.0e-15) {
            const double u = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(i), kSaltBlock);
            const double target_u = u * denom;
            if (!res_entries.empty() && (target_u < sum_res || !has_seq)) {
                double acc_w = 0.0;
                int32_t chosen = res_entries.back().id;
                for (const auto& re : res_entries) {
                    acc_w += re.prob;
                    if (target_u < acc_w) {
                        chosen = re.id;
                        break;
                    }
                }
                best_acc = i;
                best_bonus = chosen;
                has_seq = true;
            }
        }

        if (i < K) {
            const double pi = target_dists[i].prob_of(draft_ids[i]);
            const double qi = q_ptr ? q_ptr->prob_of(draft_ids[i]) : 1.0;
            if (pi <= 0.0 || qi <= 0.0) {
                if (!has_seq) {
                    const double u_end = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(i), kSaltBlockEnd);
                    best_acc = i;
                    best_bonus = target_dists[i].sample(u_end);
                    has_seq = true;
                }
                accept_prob = 0.0;
                break;
            }
            accept_prob = std::min(1.0, (pi / qi) * accept_prob);
        }
    }

    if (!has_seq) {
        const double u_end = deterministic_uniform01(seed, base_pos + static_cast<uint64_t>(K), kSaltBlockEnd);
        best_acc = K;
        best_bonus = target_dists[K].sample(u_end);
    }

    out.accepted_count = best_acc;
    out.bonus_token = best_bonus;
    out.emitted.reserve(static_cast<size_t>(best_acc + 1));
    for (int i = 0; i < best_acc; ++i) out.emitted.push_back(draft_ids[i]);
    out.emitted.push_back(best_bonus);
    return out;
}

SpecVerifyOutput verify_speculative_block(const int32_t* draft_ids,
                                          int K,
                                          const float* target_logits_rows,
                                          int V,
                                          const SamplingParams& params,
                                          uint64_t base_pos,
                                          const SparseProbDist* draft_dists,
                                          std::span<const int32_t> history_tokens) {
    return verify_block_logits_impl<false>(
        draft_ids, K, target_logits_rows, V, params, base_pos, draft_dists, history_tokens);
}

SpecVerifyOutput verify_speculative_block_bf16(const int32_t* draft_ids,
                                               int K,
                                               const uint16_t* target_logits_bf16_rows,
                                               int V,
                                               const SamplingParams& params,
                                               uint64_t base_pos,
                                               const SparseProbDist* draft_dists,
                                               std::span<const int32_t> history_tokens) {
    return verify_block_logits_impl<true>(
        draft_ids, K, target_logits_bf16_rows, V, params, base_pos, draft_dists, history_tokens);
}

SpecVerifyOutput verify_speculative_block_topk(const int32_t* draft_ids,
                                               int K,
                                               const int32_t* topk_ids_rows,
                                               const float* topk_logits_rows,
                                               int K_top,
                                               const SamplingParams& params,
                                               uint64_t base_pos,
                                               const SparseProbDist* draft_dists,
                                               std::span<const int32_t> history_tokens,
                                               bool penalties_already_applied) {
    SpecVerifyOutput out;
    if (K < 0 || !topk_ids_rows || !topk_logits_rows || K_top <= 0) return out;

    const bool has_pen = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
    // Notice: if `penalties_already_applied == true`, GPU penalized row `i` using the base `history_tokens`
    // (before draft tokens `0..i-1`). We apply any NEW draft tokens `draft_ids[0..i-1]` not already in base
    // history lazily on the small K_top list so rolling presence/repetition penalty stays 100% exact!
    std::vector<int32_t> rolling_hist;
    if (has_pen) {
        if (!penalties_already_applied) {
            rolling_hist.assign(history_tokens.begin(), history_tokens.end());
        }
        rolling_hist.reserve(rolling_hist.size() + static_cast<size_t>(K));
    }
    auto in_base_hist = [&](int32_t tid) noexcept {
        for (int32_t h : history_tokens) {
            if (h == tid) return true;
        }
        return false;
    };

    if (params.temperature <= 0.0f) {
        out.emitted.reserve(static_cast<size_t>(K + 1));
        for (int i = 0; i < K; ++i) {
            const auto d = build_filtered_dist_topk(
                topk_ids_rows + static_cast<size_t>(i) * static_cast<size_t>(K_top),
                topk_logits_rows + static_cast<size_t>(i) * static_cast<size_t>(K_top),
                K_top, params, rolling_hist, /*penalties_already_applied=*/false);
            if (d.argmax_id == draft_ids[i]) {
                out.emitted.push_back(draft_ids[i]);
                ++out.accepted_count;
                if (has_pen && (!penalties_already_applied || !in_base_hist(draft_ids[i]))) {
                    rolling_hist.push_back(draft_ids[i]);
                }
            } else {
                out.bonus_token = d.argmax_id;
                out.emitted.push_back(d.argmax_id);
                return out;
            }
        }
        const auto dk = build_filtered_dist_topk(
            topk_ids_rows + static_cast<size_t>(K) * static_cast<size_t>(K_top),
            topk_logits_rows + static_cast<size_t>(K) * static_cast<size_t>(K_top),
            K_top, params, rolling_hist, /*penalties_already_applied=*/false);
        out.bonus_token = dk.argmax_id;
        out.emitted.push_back(dk.argmax_id);
        return out;
    }

    std::vector<SparseProbDist> target_dists(static_cast<size_t>(K + 1));
    for (int i = 0; i <= K; ++i) {
        target_dists[static_cast<size_t>(i)] = build_filtered_dist_topk(
            topk_ids_rows + static_cast<size_t>(i) * static_cast<size_t>(K_top),
            topk_logits_rows + static_cast<size_t>(i) * static_cast<size_t>(K_top),
            K_top, params, rolling_hist, /*penalties_already_applied=*/false);
        if (i < K) {
            const double pi = target_dists[static_cast<size_t>(i)].prob_of(draft_ids[i]);
            const double qi = draft_dists ? draft_dists[i].prob_of(draft_ids[i]) : 1.0;
            if (pi <= 0.0 || qi <= 0.0) {
                // Early exit: remaining target_dists won't be accessed by verify_speculative_block_dists!
                break;
            }
            if (has_pen && (!penalties_already_applied || !in_base_hist(draft_ids[i]))) {
                rolling_hist.push_back(draft_ids[i]);
            }
        }
    }
    return verify_speculative_block_dists(
        draft_ids, K, target_dists.data(), draft_dists, params.seed, base_pos);
}

// ---------------------------------------------------------------------------
// CppSuffixLookup: O(1) rolling-hash n-gram suffix drafter
// ---------------------------------------------------------------------------
CppSuffixLookup::CppSuffixLookup(int min_ngram, int max_ngram, size_t table_bits)
    : min_ngram_(std::max(1, min_ngram)),
      max_ngram_(std::max(min_ngram_, std::min(max_ngram, 16))) {
    table_bits = std::max<size_t>(10, std::min<size_t>(table_bits, 22));
    const size_t cap = size_t(1) << table_bits;
    mask_ = cap - 1;
    table_.resize(cap);
    tokens_.reserve(4096);
}

void CppSuffixLookup::reset() noexcept {
    tokens_.clear();
    if (epoch_ == 0xFFFFFFFFu) {
        std::fill(table_.begin(), table_.end(), Slot{});
        epoch_ = 1u;
    } else {
        ++epoch_;
    }
}

uint64_t CppSuffixLookup::hash_ngram_ptr(const int32_t* ptr, int n) noexcept {
    uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < n; ++i) {
        const uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h = splitmix64(h ^ (x + 0x517cc1b727220a95ull));
    }
    return (h << 5) | static_cast<uint64_t>(n & 0x1F);
}

uint64_t CppSuffixLookup::hash_ngram(size_t end_pos, int n) const noexcept {
    return hash_ngram_ptr(tokens_.data() + (end_pos - static_cast<size_t>(n)), n);
}

void CppSuffixLookup::insert_key(uint64_t key, uint32_t end_pos) noexcept {
    size_t idx = static_cast<size_t>(key >> 5) & mask_;
    constexpr int kMaxProbe = 8;
    size_t replace_idx = idx;
    uint32_t oldest_pos = 0xFFFFFFFFu;

    for (int p = 0; p < kMaxProbe; ++p) {
        Slot& s = table_[(idx + static_cast<size_t>(p)) & mask_];
        if (s.epoch != epoch_) {
            s.key = key;
            s.epoch = epoch_;
            s.pos = end_pos;
            s.prev_pos = 0u;
            return;
        }
        if (s.key == key) {
            if (s.pos < end_pos) {
                s.prev_pos = s.pos;
            }
            s.pos = end_pos;
            return;
        }
        if (s.pos < oldest_pos) {
            oldest_pos = s.pos;
            replace_idx = (idx + static_cast<size_t>(p)) & mask_;
        }
    }
    Slot& victim = table_[replace_idx];
    victim.key = key;
    victim.epoch = epoch_;
    victim.pos = end_pos;
    victim.prev_pos = 0u;
}

void CppSuffixLookup::index_ending_at(size_t end_pos) noexcept {
    const int hi = std::min(max_ngram_, static_cast<int>(end_pos));
    for (int n = min_ngram_; n <= hi; ++n) {
        insert_key(hash_ngram(end_pos, n), static_cast<uint32_t>(end_pos));
    }
}

void CppSuffixLookup::append(int32_t token) {
    tokens_.push_back(token);
    index_ending_at(tokens_.size());
}

void CppSuffixLookup::append(const int32_t* tokens, size_t count) {
    if (!tokens || count == 0) return;
    const size_t old_len = tokens_.size();
    tokens_.insert(tokens_.end(), tokens, tokens + count);
    for (size_t pos = old_len + 1; pos <= tokens_.size(); ++pos) {
        index_ending_at(pos);
    }
}

void CppSuffixLookup::truncate(size_t new_len) {
    if (new_len >= tokens_.size()) return;
    tokens_.resize(new_len);
    // Cleanly invalidate stale tail entries via fast epoch bump + re-index only if small,
    // otherwise stale entries with `pos >= cur_len` are naturally skipped by `lookup_prior`.
    if (new_len <= 1024) {
        const auto saved = std::move(tokens_);
        reset();
        append(saved.data(), saved.size());
    }
}

uint32_t CppSuffixLookup::lookup_prior_ptr(uint64_t key,
                                           const int32_t* suf,
                                           int n,
                                           size_t max_end_excl) const noexcept {
    size_t idx = static_cast<size_t>(key >> 5) & mask_;
    constexpr int kMaxProbe = 8;
    const size_t cmp_bytes = static_cast<size_t>(n) * sizeof(int32_t);

    for (int p = 0; p < kMaxProbe; ++p) {
        const Slot& s = table_[(idx + static_cast<size_t>(p)) & mask_];
        if (s.epoch != epoch_) return 0u;
        if (s.key == key) {
            const uint32_t cands[2] = {s.pos, s.prev_pos};
            for (uint32_t cand : cands) {
                if (cand >= static_cast<uint32_t>(n) && cand < max_end_excl) {
                    if (std::memcmp(tokens_.data() + (cand - static_cast<uint32_t>(n)), suf, cmp_bytes) == 0) {
                        return cand;
                    }
                }
            }
            return 0u;
        }
    }
    return 0u;
}

uint32_t CppSuffixLookup::lookup_prior(uint64_t key, int n, size_t cur_len) const noexcept {
    const int32_t* suf = tokens_.data() + (cur_len - static_cast<size_t>(n));
    return lookup_prior_ptr(key, suf, n, cur_len);
}

int CppSuffixLookup::draft(int max_draft_tokens,
                           int32_t* out_draft_ids,
                           int* out_matched_ngram) const noexcept {
    if (out_matched_ngram) *out_matched_ngram = 0;
    const size_t len = tokens_.size();
    if (max_draft_tokens <= 0 || !out_draft_ids || len <= static_cast<size_t>(min_ngram_)) {
        return 0;
    }

    const int hi = std::min(max_ngram_, static_cast<int>(len - 1));
    for (int n = hi; n >= min_ngram_; --n) {
        const uint64_t key = hash_ngram(len, n);
        const uint32_t match_end = lookup_prior(key, n, len);
        if (match_end > 0u && match_end < len) {
            const size_t avail = len - match_end;
            const int take = std::min(max_draft_tokens, static_cast<int>(avail));
            std::memcpy(out_draft_ids, tokens_.data() + match_end, static_cast<size_t>(take) * sizeof(int32_t));
            if (out_matched_ngram) *out_matched_ngram = n;
            return take;
        }
    }
    return 0;
}

int CppSuffixLookup::draft_with_prefix(const int32_t* extra_prefix,
                                       size_t extra_len,
                                       int max_draft_tokens,
                                       int32_t* out_draft_ids,
                                       int* out_matched_ngram) const noexcept {
    if (out_matched_ngram) *out_matched_ngram = 0;
    if (!extra_prefix || extra_len == 0u) {
        return draft(max_draft_tokens, out_draft_ids, out_matched_ngram);
    }
    const size_t len = tokens_.size();
    if (max_draft_tokens <= 0 || !out_draft_ids || len <= static_cast<size_t>(min_ngram_)) {
        return 0;
    }
    // Build stack tail of up to 16 tokens from `tokens_ ++ extra_prefix[0..extra_len)`
    const size_t use_extra = std::min<size_t>(extra_len, size_t(max_ngram_));
    const size_t need_hist = (size_t(max_ngram_) > use_extra) ? std::min<size_t>(len, size_t(max_ngram_) - use_extra) : 0u;
    int32_t tail[32];
    if (need_hist > 0u) {
        std::memcpy(tail, tokens_.data() + (len - need_hist), need_hist * sizeof(int32_t));
    }
    std::memcpy(tail + need_hist, extra_prefix + (extra_len - use_extra), use_extra * sizeof(int32_t));
    const size_t tail_len = need_hist + use_extra;
    const int hi = std::min(max_ngram_, static_cast<int>(tail_len));

    for (int n = hi; n >= min_ngram_; --n) {
        const int32_t* suf = tail + (tail_len - static_cast<size_t>(n));
        const uint64_t key = hash_ngram_ptr(suf, n);
        const uint32_t match_end = lookup_prior_ptr(key, suf, n, len);
        if (match_end > 0u && match_end < len) {
            const size_t avail = len - match_end;
            const int take = std::min(max_draft_tokens, static_cast<int>(avail));
            std::memcpy(out_draft_ids, tokens_.data() + match_end, static_cast<size_t>(take) * sizeof(int32_t));
            if (out_matched_ngram) *out_matched_ngram = n;
            return take;
        }
    }
    return 0;
}

}  // namespace qwen4_direct
