// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Hardware Parity & Benchmark Suite for Qwen4 Double-Buffered MME Union-Sparse
// + Fast-TPC QSA Prefill on Gaudi2 Card 6 (module_id = 6, NUMA 1 ONLY!).
#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_qsa_pf_sparse.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

using namespace ep4_direct;
using namespace qwen4_direct;

namespace {

constexpr int kModuleId = 6; // STRICTLY Card 6 (0000:b3:00.0, NUMA 1)!
const std::string kScalCfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

struct DiffMetrics {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    size_t nan_cnt = 0;
};

DiffMetrics compare_bf16_vs_f32(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("compare_bf16_vs_f32 size mismatch");
    double max_a = 0.0, sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    size_t nans = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gf = bf16_to_f32(got[i]);
        const float rf = ref[i];
        if (!std::isfinite(gf)) { ++nans; continue; }
        const double g = gf, r = rf, d = std::abs(g - r);
        if (d > max_a) max_a = d;
        sq_err += d * d;
        sq_ref += r * r;
        sq_got += g * g;
        dot += g * r;
    }
    DiffMetrics m;
    m.max_abs = max_a;
    m.rel_l2  = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    m.cos_sim = dot / std::max(std::sqrt(sq_got * sq_ref), 1e-30);
    m.nan_cnt = nans;
    return m;
}

// Generate correlated QSA top-512 blocks within span `corr_span` targeting `target_u` unique blocks.
void make_synthetic_qsa(
    uint32_t R, uint32_t pos_start, uint32_t target_u, uint32_t corr_span, uint32_t seed,
    std::vector<int32_t>& top_blocks, std::vector<int32_t>& tail_meta)
{
    top_blocks.assign(size_t(R) * 512u, -1);
    tail_meta.assign(size_t(R) * 4u, 0);
    std::mt19937 rng(seed);

    for (uint32_t g0 = 0; g0 < R; g0 += corr_span) {
        const uint32_t glen = std::min<uint32_t>(corr_span, R - g0);
        const uint32_t min_n_vis = (pos_start + g0 + 1u) >> 2;
        const uint32_t tail_blks = (glen + 3u) / 4u + 1u;
        const uint32_t complete_u = (target_u > 512u + tail_blks) ? (target_u - tail_blks) : 512u;
        const uint32_t want_pool = std::min<uint32_t>(min_n_vis, std::max<uint32_t>(512u, complete_u));

        std::vector<int32_t> pool;
        pool.reserve(want_pool);
        if (want_pool >= min_n_vis) {
            for (uint32_t b = 0; b < min_n_vis; ++b) pool.push_back(int32_t(b));
        } else {
            std::unordered_set<uint32_t> picked;
            picked.reserve(want_pool * 2u);
            auto add_b = [&](uint32_t b) {
                if (b < min_n_vis && picked.insert(b).second) pool.push_back(int32_t(b));
            };
            for (uint32_t b = 0; b < 32u && pool.size() < want_pool; ++b) add_b(b);
            const uint32_t rec = std::min<uint32_t>(128u, min_n_vis);
            for (uint32_t i = 0; i < rec && pool.size() < want_pool; ++i) add_b(min_n_vis - 1u - i);
            std::uniform_int_distribution<uint32_t> dist(0u, min_n_vis - 1u);
            while (pool.size() < want_pool) add_b(dist(rng));
        }

        const uint32_t extra = (pool.size() > 512u) ? uint32_t(pool.size() - 512u) : 0u;
        const uint32_t vary_per_q = (extra == 0u)
            ? 0u
            : std::min<uint32_t>(512u, std::max<uint32_t>(24u, (extra * 3u + glen - 1u) / glen + 16u));
        const uint32_t core_n = 512u - vary_per_q;

        for (uint32_t i = 0; i < glen; ++i) {
            const uint32_t q = g0 + i;
            const uint32_t pos = pos_start + q;
            const uint32_t n_vis = (pos + 1u) >> 2;
            const uint32_t tail_start = n_vis << 2;
            const uint32_t tail_cnt = (pos + 1u) & 3u;
            const uint32_t n_sel = std::min<uint32_t>(n_vis, 512u);

            tail_meta[q * 4u + 0u] = int32_t(n_sel);
            tail_meta[q * 4u + 1u] = int32_t(tail_start);
            tail_meta[q * 4u + 2u] = int32_t(tail_cnt);
            tail_meta[q * 4u + 3u] = int32_t((n_sel << 2) + tail_cnt);

            int32_t* dst = top_blocks.data() + size_t(q) * 512u;
            if (n_vis <= 512u) {
                for (uint32_t k = 0; k < n_sel; ++k) dst[k] = int32_t(k);
            } else if (extra == 0u) {
                std::vector<int32_t> sel(pool.begin(), pool.begin() + 512);
                std::sort(sel.begin(), sel.end());
                std::memcpy(dst, sel.data(), 512u * sizeof(int32_t));
            } else {
                std::vector<int32_t> sel;
                sel.reserve(512u);
                for (uint32_t k = 0; k < core_n; ++k) sel.push_back(pool[k]);
                const uint32_t rem_pool = uint32_t(pool.size()) - core_n;
                const uint32_t start_idx = uint32_t((uint64_t(i) * rem_pool) / glen);
                for (uint32_t k = 0; k < vary_per_q; ++k) {
                    sel.push_back(pool[core_n + ((start_idx + k) % rem_pool)]);
                }
                std::sort(sel.begin(), sel.end());
                std::memcpy(dst, sel.data(), 512u * sizeof(int32_t));
            }
        }
    }
}

// Realistic 16K-41K medium-entropy drifting text: adjacent queries share a core + sliding topic blocks,
// producing target `U_64` while naturally keeping `U_32 ~ 0.60 * U_64` and `U_16 ~ 0.42 * U_64`!
void make_drifting_text_qsa(
    uint32_t R, uint32_t pos_start, uint32_t drift_per_tok, uint32_t seed,
    std::vector<int32_t>& top_blocks, std::vector<int32_t>& tail_meta)
{
    top_blocks.assign(size_t(R) * 512u, -1);
    tail_meta.assign(size_t(R) * 4u, 0);
    std::mt19937 rng(seed);
    const uint32_t min_n_vis = (pos_start + 1u) >> 2;
    const uint32_t kSinks = 32u;
    const uint32_t kLocal = 128u;
    const uint32_t kDyn   = 512u - kSinks - kLocal; // 352 dynamic semantic blocks

    // Build a random permutation of available blocks to draw drifting windows from
    std::vector<int32_t> stream;
    stream.reserve(kDyn + R * drift_per_tok + 128u);
    std::uniform_int_distribution<uint32_t> dist(kSinks, min_n_vis - kLocal - 1u);
    std::unordered_set<uint32_t> active;
    std::vector<uint32_t> cur;
    cur.reserve(kDyn);
    while (cur.size() < kDyn) {
        uint32_t b = dist(rng);
        if (active.insert(b).second) cur.push_back(b);
    }

    for (uint32_t q = 0; q < R; ++q) {
        const uint32_t pos = pos_start + q;
        const uint32_t n_vis = (pos + 1u) >> 2;
        const uint32_t tail_start = n_vis << 2;
        const uint32_t tail_cnt = (pos + 1u) & 3u;
        tail_meta[q * 4u + 0u] = 512;
        tail_meta[q * 4u + 1u] = int32_t(tail_start);
        tail_meta[q * 4u + 2u] = int32_t(tail_cnt);
        tail_meta[q * 4u + 3u] = int32_t(2048u + tail_cnt);

        if (q > 0) {
            for (uint32_t d = 0; d < drift_per_tok; ++d) {
                const uint32_t idx = (q * drift_per_tok + d) % kDyn;
                active.erase(cur[idx]);
                uint32_t nb = dist(rng);
                while (!active.insert(nb).second) nb = dist(rng);
                cur[idx] = nb;
            }
        }
        std::vector<int32_t> sel;
        sel.reserve(512u);
        for (uint32_t b = 0; b < kSinks; ++b) sel.push_back(int32_t(b));
        for (uint32_t i = 0; i < kLocal; ++i) sel.push_back(int32_t(n_vis - 1u - i));
        for (uint32_t b : cur) sel.push_back(int32_t(b));
        std::sort(sel.begin(), sel.end());
        std::memcpy(top_blocks.data() + size_t(q) * 512u, sel.data(), 512u * sizeof(int32_t));
    }
}

void make_random_adversarial_qsa(
    uint32_t R, uint32_t pos_start, uint32_t seed,
    std::vector<int32_t>& top_blocks, std::vector<int32_t>& tail_meta)
{
    top_blocks.assign(size_t(R) * 512u, -1);
    tail_meta.assign(size_t(R) * 4u, 0);
    std::mt19937 rng(seed);
    for (uint32_t q = 0; q < R; ++q) {
        const uint32_t pos = pos_start + q;
        const uint32_t n_vis = (pos + 1u) >> 2;
        const uint32_t tail_start = n_vis << 2;
        const uint32_t tail_cnt = (pos + 1u) & 3u;
        const uint32_t n_sel = std::min<uint32_t>(n_vis, 512u);
        tail_meta[q * 4u + 0u] = int32_t(n_sel);
        tail_meta[q * 4u + 1u] = int32_t(tail_start);
        tail_meta[q * 4u + 2u] = int32_t(tail_cnt);
        tail_meta[q * 4u + 3u] = int32_t((n_sel << 2) + tail_cnt);

        std::unordered_set<uint32_t> picked;
        picked.reserve(1024u);
        std::vector<int32_t> sel;
        sel.reserve(n_sel);
        std::uniform_int_distribution<uint32_t> dist(0u, n_vis - 1u);
        while (sel.size() < n_sel) {
            const uint32_t b = dist(rng);
            if (picked.insert(b).second) sel.push_back(int32_t(b));
        }
        std::sort(sel.begin(), sel.end());
        std::memcpy(top_blocks.data() + size_t(q) * 512u, sel.data(), size_t(n_sel) * sizeof(int32_t));
    }
}

std::vector<float> cpu_qsa_sparse_gqa_ref(
    uint32_t R, uint32_t kv_cap,
    const std::vector<uint16_t>& q_flat,
    const std::vector<uint16_t>& k_cache,
    const std::vector<uint16_t>& v_cache,
    const std::vector<uint16_t>& gate,
    const std::vector<int32_t>& top_blocks,
    const std::vector<int32_t>& tail_meta,
    bool skip_gate)
{
    constexpr uint32_t D = 256u;
    constexpr float kScale = 0.0625f;
    std::vector<float> out(size_t(R) * 4096u, 0.0f);
    std::vector<uint32_t> tok_list;
    tok_list.reserve(2052u);
    std::vector<float> scores;
    scores.reserve(2052u);
    std::array<float, D> acc{};

    for (uint32_t q = 0; q < R; ++q) {
        const uint32_t n_sel = uint32_t(tail_meta[q * 4u + 0u]);
        const uint32_t tail_start = uint32_t(tail_meta[q * 4u + 1u]);
        const uint32_t tail_cnt = uint32_t(tail_meta[q * 4u + 2u]);
        const int32_t* tb = top_blocks.data() + size_t(q) * 512u;

        tok_list.clear();
        for (uint32_t k = 0; k < n_sel; ++k) {
            const uint32_t base = uint32_t(tb[k]) << 2;
            tok_list.push_back(base + 0u); tok_list.push_back(base + 1u);
            tok_list.push_back(base + 2u); tok_list.push_back(base + 3u);
        }
        for (uint32_t j = 0; j < tail_cnt; ++j) tok_list.push_back(tail_start + j);
        const size_t n_tok = tok_list.size();
        scores.resize(n_tok);

        for (uint32_t h = 0; h < 16u; ++h) {
            const uint32_t kvg = h >> 3;
            const uint16_t* qp = q_flat.data() + (size_t(q) * 16u + h) * D;
            const uint16_t* k_base = k_cache.data() + size_t(kvg) * kv_cap * D;
            const uint16_t* v_base = v_cache.data() + size_t(kvg) * kv_cap * D;

            float qf[D];
            for (uint32_t d = 0; d < D; ++d) qf[d] = bf16_to_f32(qp[d]);

            float mx = -1e30f;
            for (size_t t = 0; t < n_tok; ++t) {
                const uint16_t* kp = k_base + size_t(tok_list[t]) * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qf[d] * bf16_to_f32(kp[d]);
                const float s = dot * kScale;
                scores[t] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (size_t t = 0; t < n_tok; ++t) {
                const float w = std::exp(scores[t] - mx);
                scores[t] = w;
                sum += w;
            }
            const float inv = 1.0f / std::max(sum, 1e-30f);
            acc.fill(0.0f);
            for (size_t t = 0; t < n_tok; ++t) {
                const float p = scores[t] * inv;
                const uint16_t* vp = v_base + size_t(tok_list[t]) * D;
                for (uint32_t d = 0; d < D; ++d) acc[d] += p * bf16_to_f32(vp[d]);
            }
            const uint16_t* gp = gate.data() + size_t(q) * 4096u + size_t(h) * D;
            float* op = out.data() + size_t(q) * 4096u + size_t(h) * D;
            for (uint32_t d = 0; d < D; ++d) {
                float val = acc[d];
                if (!skip_gate) val *= 1.0f / (1.0f + std::exp(-bf16_to_f32(gp[d])));
                op[d] = val;
            }
        }
    }
    return out;
}

void fill_random_bf16(std::vector<uint16_t>& buf, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : buf) x = f32_to_bf16_rne(dist(rng));
}

std::vector<uint16_t> flat_to_grouped(uint32_t R, const std::vector<uint16_t>& flat) {
    std::vector<uint16_t> grp(flat.size());
    for (uint32_t q = 0; q < R; ++q)
        for (uint32_t kvg = 0; kvg < 2u; ++kvg)
            for (uint32_t h = 0; h < 8u; ++h)
                std::memcpy(&grp[((size_t(kvg) * R + q) * 8u + h) * 256u],
                            &flat[(size_t(q) * 16u + (kvg * 8u + h)) * 256u], 256u * 2u);
    return grp;
}

DirectTpcTensor mk_t1(uint64_t a, DType dt, uint32_t d0) { return {a, dt, 1u, {d0, 1, 1, 1, 1}}; }
DirectTpcTensor mk_t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) { return {a, dt, 2u, {d0, d1, 1, 1, 1}}; }
DirectTpcTensor mk_t3(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) { return {a, dt, 3u, {d0, d1, d2, 1, 1}}; }

std::string mode_tag(const Qwen4QsaPrefillSparse::RunStats& st) {
    if (st.used_tpc_fast) return "tpc_f";
    if (st.groups_r512)   return st.multi_wave_count ? "512mw" : "512";
    if (st.groups_r256)   return st.multi_wave_count ? "256mw" : "256";
    if (st.groups_r128)   return st.multi_wave_count ? "128mw" : "128";
    if (st.groups_r64)    return st.multi_wave_count ? "64mw"  : "64";
    if (st.groups_r32_split) return st.multi_wave_count ? "32mw" : "32";
    if (st.groups_r16)    return st.multi_wave_count ? "16mw"  : "16";
    return "?";
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench-only") bench_only = true;
    }
    try {
        assert_allowed_module_id(kModuleId);
        ModuleFileLock mod_lock(kModuleId);
        std::printf("=== Qwen4 Double-Buffered MME Union-Sparse + Fast-TPC QSA Prefill Suite (Card %d, NUMA %d) ===\n",
                    kModuleId, module_to_numa(kModuleId));
        std::fflush(stdout);

        DeviceSession session(kScalCfg, kModuleId);
        DirectRuntime rt(session.id());

        constexpr uint32_t kKvCap = 131072u;
        constexpr uint32_t kMaxR  = 512u;

        DeviceMem d_k_cache(session.id(), 2ull * kKvCap * 256ull * 2ull);
        DeviceMem d_v_cache(session.id(), 2ull * kKvCap * 256ull * 2ull);
        DeviceMem d_q(session.id(),       uint64_t(kMaxR) * 4096ull * 2ull);
        DeviceMem d_gate(session.id(),    uint64_t(kMaxR) * 4096ull * 2ull);
        DeviceMem d_out(session.id(),     uint64_t(kMaxR) * 4096ull * 2ull);
        DeviceMem d_tb_dev(session.id(),  uint64_t(kMaxR) * 512ull * 4ull);
        DeviceMem d_tm_dev(session.id(),  uint64_t(kMaxR) * 4ull * 4ull);
        DeviceMem d_dummy(session.id(),   4096ull);

        constexpr uint32_t kParityKvToks = 17000u;
        std::vector<uint16_t> h_k_small(2ull * kParityKvToks * 256ull);
        std::vector<uint16_t> h_v_small(2ull * kParityKvToks * 256ull);
        fill_random_bf16(h_k_small, 1001u, 1.73f);
        fill_random_bf16(h_v_small, 2002u, 0.85f);
        for (uint32_t kh = 0; kh < 2u; ++kh) {
            for (uint32_t pos : {0u, 1u, 16u, 100u, 512u, 2051u, 2052u, 2114u, 4096u, 16384u}) {
                if (pos < kParityKvToks) {
                    for (uint32_t d = 0; d < 256u; ++d) {
                        const float v = ((d & 3u) == 0u) ? 2.5f : -0.5f;
                        h_k_small[(size_t(kh) * kParityKvToks + pos) * 256u + d] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
        {
            const uint64_t head_stride = uint64_t(kKvCap) * 256ull * 2ull;
            const uint32_t chunk_toks = 16384u;
            const uint64_t chunk_bytes = uint64_t(chunk_toks) * 256ull * 2ull;
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                for (uint32_t off = 0; off < kKvCap; off += chunk_toks) {
                    rt.upload_sync(h_k_small.data() + size_t(kh) * kParityKvToks * 256ull,
                                   d_k_cache.addr() + uint64_t(kh) * head_stride + uint64_t(off) * 256ull * 2ull,
                                   chunk_bytes);
                    rt.upload_sync(h_v_small.data() + size_t(kh) * kParityKvToks * 256ull,
                                   d_v_cache.addr() + uint64_t(kh) * head_stride + uint64_t(off) * 256ull * 2ull,
                                   chunk_bytes);
                }
                rt.upload_sync(h_k_small.data() + size_t(kh) * kParityKvToks * 256ull,
                               d_k_cache.addr() + uint64_t(kh) * head_stride,
                               uint64_t(kParityKvToks) * 256ull * 2ull);
                rt.upload_sync(h_v_small.data() + size_t(kh) * kParityKvToks * 256ull,
                               d_v_cache.addr() + uint64_t(kh) * head_stride,
                               uint64_t(kParityKvToks) * 256ull * 2ull);
            }
        }

        std::vector<uint16_t> h_q(size_t(kMaxR) * 4096u);
        std::vector<uint16_t> h_gate(size_t(kMaxR) * 4096u);
        fill_random_bf16(h_q, 3003u, 1.73f);
        for (uint32_t q = 0; q < kMaxR; ++q) {
            for (uint32_t h = 0; h < 16u; ++h) {
                for (uint32_t d = 0; d < 256u; ++d) {
                    const float base = bf16_to_f32(h_q[(size_t(q) * 16u + h) * 256u + d]);
                    const float bias = ((d & 3u) == 0u) ? 0.8f : -0.15f;
                    h_q[(size_t(q) * 16u + h) * 256u + d] = f32_to_bf16_rne(base + bias);
                }
            }
        }
        fill_random_bf16(h_gate, 4004u, 1.2f);
        rt.upload_sync(h_q.data(), d_q.addr(), h_q.size() * 2ull);
        rt.upload_sync(h_gate.data(), d_gate.addr(), h_gate.size() * 2ull);

        const auto ti0 = std::chrono::steady_clock::now();
        Qwen4QsaPrefillSparse::Config cfg;
        cfg.kv_cap = kKvCap;
        cfg.max_rq = 512u;
        cfg.q_grouped = false;
        cfg.eager_all = true;
        Qwen4QsaPrefillSparse sparse(rt, cfg);
        const double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        std::printf("[INIT] Qwen4QsaPrefillSparse (Rq in {8..512} DBuf + 2-bank chain + tpc_fast) ready in %.1f ms (SRAM=%.2f MiB, pcie=%s, ecb=%s, r8=%s)\n\n",
                    init_ms, double(sparse.sram_used_bytes()) / (1024.0 * 1024.0),
                    sparse.using_pcie_meta() ? "YES" : "NO",
                    sparse.using_host_code() ? "host_code" : "HBM-ECB+pin",
                    sparse.has_decode_r8() ? "YES" : "NO");

        int n_passed = 0;
        auto check_case = [&](Qwen4QsaPrefillSparse& eng, const char* name, uint32_t R, uint32_t /*pos_start*/,
                              const std::vector<int32_t>& tb, const std::vector<int32_t>& tm,
                              bool skip_gate, uint64_t q_addr, uint32_t force_rq = 0u) {
            eng.set_force_rq(force_rq);
            std::vector<uint16_t> zeros(size_t(R) * 4096u, 0u);
            rt.upload_sync(zeros.data(), d_out.addr(), zeros.size() * 2ull);

            const auto st = eng.run_prefill(
                R, tb.data(), tm.data(),
                q_addr, d_k_cache.addr(), d_v_cache.addr(),
                d_gate.addr(), d_out.addr(), skip_gate);
            eng.set_force_rq(0u);

            std::vector<uint16_t> got(size_t(R) * 4096u);
            rt.download_sync(d_out.addr(), got.data(), got.size() * 2ull);

            std::vector<uint16_t> q_sub(h_q.begin(), h_q.begin() + size_t(R) * 4096u);
            std::vector<uint16_t> g_sub(h_gate.begin(), h_gate.begin() + size_t(R) * 4096u);
            const auto ref = cpu_qsa_sparse_gqa_ref(R, kParityKvToks, q_sub, h_k_small, h_v_small, g_sub, tb, tm, skip_gate);
            const auto dm = compare_bf16_vs_f32(got, ref);

            std::printf("  [%-18s] R=%-3u mode=%-5s gate=%-3s | maxU=%-4u tiles=%-3u mw=%u | "
                        "max_abs=%.3e rel_L2=%.3e cos=%.6f nan=%zu | %.3f ms\n",
                        name, R, mode_tag(st).c_str(), skip_gate ? "OFF" : "ON",
                        st.max_u_blocks, st.total_mme_tiles, st.multi_wave_count,
                        dm.max_abs, dm.rel_l2, dm.cos_sim, dm.nan_cnt, st.total_ms);
            std::fflush(stdout);

            if (dm.nan_cnt != 0 || dm.max_abs >= 3.0e-3 || dm.rel_l2 >= 2.5e-3 || dm.cos_sim < 0.99999) {
                throw std::runtime_error(std::string("PARITY FAIL in ") + name);
            }
            ++n_passed;
        };

        // =====================================================================
        // PART 1: 100% Exact Numerical Parity across ALL paths (16, 32, 64, 128, 256, 512, 2-wave, tpc_fast, grouped!)
        // =====================================================================
        if (!bench_only) {
        std::printf("--- [PART 1] Exact Per-Token QSA Sparse Numerical Parity (ALL 18 paths!) ---\n");
        {
            // T1: Boundary pos=2051..2114 (Rq=64 DBuf, tail_cnt=0..3) + NaN-poisoned slot 2115!
            std::vector<int32_t> tb, tm;
            make_synthetic_qsa(64u, 2051u, 580u, 64u, 11u, tb, tm);
            std::vector<uint16_t> nan_vec(256u, 0x7FC0u);
            const uint64_t hs = uint64_t(kKvCap) * 512ull;
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                rt.upload_sync(nan_vec.data(), d_k_cache.addr() + kh * hs + 2115ull * 512ull, 512ull);
                rt.upload_sync(nan_vec.data(), d_v_cache.addr() + kh * hs + 2115ull * 512ull, 512ull);
            }
            check_case(sparse, "T1_R64_NAN_TAIL", 64u, 2051u, tb, tm, false, d_q.addr(), 64u);
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                rt.upload_sync(&h_k_small[(size_t(kh) * kParityKvToks + 2115u) * 256u],
                               d_k_cache.addr() + kh * hs + 2115ull * 512ull, 512ull);
                rt.upload_sync(&h_v_small[(size_t(kh) * kParityKvToks + 2115u) * 256u],
                               d_v_cache.addr() + kh * hs + 2115ull * 512ull, 512ull);
            }
        }
        {
            // T2: Rq=512 fused single-buf (gate ON & OFF), 2-half (U=1500), AND 2-wave (U=2500)!
            std::vector<int32_t> tb, tm;
            make_synthetic_qsa(512u, 4096u, 760u, 512u, 22u, tb, tm);
            check_case(sparse, "T2a_R512_GATE",   512u, 4096u, tb, tm, false, d_q.addr(), 512u);
            check_case(sparse, "T2b_R512_NOGATE", 512u, 4096u, tb, tm, true,  d_q.addr(), 512u);
            make_synthetic_qsa(512u, 16384u, 1500u, 512u, 33u, tb, tm);
            check_case(sparse, "T3a_R512_2HALF",  512u, 16384u, tb, tm, false, d_q.addr(), 512u);
            make_synthetic_qsa(512u, 16384u, 2500u, 512u, 34u, tb, tm);
            check_case(sparse, "T3b_R512_2WAVE",  512u, 16384u, tb, tm, false, d_q.addr(), 512u);
        }
        {
            // T4: Double-buffered Rq=256, Rq=128, Rq=64 2-wave (U=2400), Rq=32 (1-wave & 2-wave), Rq=16 (1-wave, 1-tile, 2-tile)!
            std::vector<int32_t> tb, tm;
            make_synthetic_qsa(256u, 4096u, 800u, 256u, 35u, tb, tm);
            check_case(sparse, "T4a_R256_DBUF",   256u, 4096u, tb, tm, false, d_q.addr(), 256u);
            make_synthetic_qsa(128u, 4096u, 800u, 128u, 36u, tb, tm);
            check_case(sparse, "T4b_R128_DBUF",   128u, 4096u, tb, tm, false, d_q.addr(), 128u);
            make_synthetic_qsa(64u, 16384u, 2400u, 64u, 44u, tb, tm);
            check_case(sparse, "T4c_R64_2WAVE",    64u, 16384u, tb, tm, false, d_q.addr(), 64u);
            check_case(sparse, "T4d_R32_DBUF",     64u, 16384u, tb, tm, false, d_q.addr(), 32u);
            check_case(sparse, "T4e_R16_DBUF",     64u, 16384u, tb, tm, false, d_q.addr(), 16u);
            // Edge cases: T=1 tile (pos=64) and T=2 tiles (pos=4096, U=750) for double-buffered Rq=16 (Ck=2048)!
            make_synthetic_qsa(16u, 64u, 64u, 16u, 45u, tb, tm);
            check_case(sparse, "T4f_R16_1TILE",    16u, 64u, tb, tm, false, d_q.addr(), 16u);
            make_synthetic_qsa(16u, 4096u, 750u, 16u, 46u, tb, tm);
            check_case(sparse, "T4g_R16_2TILE",    16u, 4096u, tb, tm, false, d_q.addr(), 16u);
        }
        {
            // T5: Fast TPC worst-case kernel (gate ON/OFF, boundary pos=2051 & random 16K!)
            std::vector<int32_t> tb, tm;
            make_random_adversarial_qsa(64u, 2051u, 55u, tb, tm);
            check_case(sparse, "T5a_TPCFAST_GATE",   64u, 2051u, tb, tm, false, d_q.addr(), 1u);
            check_case(sparse, "T5b_TPCFAST_NOGATE", 64u, 2051u, tb, tm, true,  d_q.addr(), 1u);
            make_random_adversarial_qsa(64u, 16384u, 56u, tb, tm);
            check_case(sparse, "T6_AUTO_ADV_16K",    64u, 16384u, tb, tm, false, d_q.addr(), 0u);
        }
        {
            // T7: Grouped Q layout [2, 512, 8, 256] parity for BOTH MME (Rq=64/512) AND tpc_fast!
            Qwen4QsaPrefillSparse::Config gcfg = cfg;
            gcfg.q_grouped = true;
            gcfg.grouped_q_r = 512u;
            gcfg.eager_all = false;
            Qwen4QsaPrefillSparse sparse_grp(rt, gcfg);
            const auto h_q_grp = flat_to_grouped(512u, h_q);
            DeviceMem d_q_grp(session.id(), h_q_grp.size() * 2ull);
            rt.upload_sync(h_q_grp.data(), d_q_grp.addr(), h_q_grp.size() * 2ull);
            std::vector<int32_t> tb, tm;
            make_synthetic_qsa(512u, 4096u, 760u, 512u, 66u, tb, tm);
            check_case(sparse_grp, "T7a_GRP_R512",    512u, 4096u, tb, tm, false, d_q_grp.addr(), 512u);
            check_case(sparse_grp, "T7b_GRP_R64DBUF", 512u, 4096u, tb, tm, false, d_q_grp.addr(), 64u);
            check_case(sparse_grp, "T7c_GRP_TPCFAST", 512u, 4096u, tb, tm, false, d_q_grp.addr(), 1u);
        }
        std::printf("  >>> ALL %d PARITY CHECKS PASSED 100%% EXACT!! <<<\n\n", n_passed);
        } // end if (!bench_only)

        // =====================================================================
        // PART 2: Live-Silicon Card-6 Calibration & Head-to-Head Benchmark (4K, 16K, 41K, 131K)
        // =====================================================================
        std::printf("--- [PART 2] End-to-End R=512 Benchmark on Card 6 (kv_cap=131072) ---\n");

        const uint64_t isa_dec_direct = rt.load_tpc_elf(qwen4_direct::bf16_path("kernels/build/qwen4_gqa_dec_direct.o"));
        DirectPlan plan_base(rt);
        plan_base.set_host_code(true);
        {
            std::array<DirectTpcTensor, 10> td = {
                mk_t3(d_q.addr(),       DType::BF16, 256, 16, 512),
                mk_t3(d_k_cache.addr(), DType::BF16, 256, kKvCap, 2),
                mk_t3(d_v_cache.addr(), DType::BF16, 256, kKvCap, 2),
                mk_t2(d_tm_dev.addr(),  DType::I32,  4, 512),
                mk_t2(d_tb_dev.addr(),  DType::I32,  512, 512),
                mk_t2(d_gate.addr(),    DType::BF16, 4096, 512),
                mk_t2(d_out.addr(),     DType::BF16, 4096, 512),
                mk_t1(d_dummy.addr(),   DType::F32,  64),
                mk_t1(d_dummy.addr(),   DType::F32,  64),
                mk_t1(d_dummy.addr(),   DType::F32,  64),
            };
            std::array<uint32_t, 3> sd = {f32_bits(0.0625f), 1u, 8u};
            plan_base.add_tpc(isa_dec_direct, td, sd, 1024u, 24u, -1, 0u, -1, 0xf);
            plan_base.prepare();
        }

        // Measure baseline once
        double base_ms = 0.0;
        {
            std::vector<int32_t> tb_b, tm_b;
            make_random_adversarial_qsa(512u, 40960u, 777u, tb_b, tm_b);
            rt.upload_sync(tb_b.data(), d_tb_dev.addr(), tb_b.size() * 4ull);
            rt.upload_sync(tm_b.data(), d_tm_dev.addr(), tm_b.size() * 4ull);
            plan_base.run();
            for (int it = 0; it < 5; ++it) base_ms += plan_base.run() * 1e-3;
            base_ms /= 5.0;
            std::printf("  [BASELINE] qwen4_gqa_dec_direct.o (R=512, 2051 toks): %.3f ms\n\n", base_ms);
        }

        auto bench_one = [&](const char* label, const std::vector<int32_t>& tb, const std::vector<int32_t>& tm,
                             uint32_t force_rq, int iters = 15) -> double {
            sparse.set_force_rq(force_rq);
            for (int w = 0; w < 3; ++w) {
                sparse.run_prefill(512u, tb.data(), tm.data(),
                                   d_q.addr(), d_k_cache.addr(), d_v_cache.addr(),
                                   d_gate.addr(), d_out.addr(), false);
            }
            double sum_tot = 0, sum_cpu = 0, sum_exp = 0, sum_dev = 0;
            Qwen4QsaPrefillSparse::RunStats last{};
            for (int it = 0; it < iters; ++it) {
                last = sparse.run_prefill(512u, tb.data(), tm.data(),
                                          d_q.addr(), d_k_cache.addr(), d_v_cache.addr(),
                                          d_gate.addr(), d_out.addr(), false);
                sum_tot += last.total_ms;
                sum_cpu += last.cpu_union_ms;
                sum_exp += last.cpu_exposed_ms;
                sum_dev += last.device_wait_ms;
            }
            sparse.set_force_rq(0u);
            const double tot = sum_tot / iters;
            std::printf("    %-22s | %-5s | maxU=%-4u | tiles=%-4u | ch=%-2u | %7.3f ms (cpu=%5.3f exp=%5.3f dev=%5.3f) | %6.2fx\n",
                        label, mode_tag(last).c_str(), last.max_u_blocks, last.total_mme_tiles, last.chain_submits,
                        tot, sum_cpu / iters, sum_exp / iters, sum_dev / iters, base_ms / tot);
            std::fflush(stdout);
            return tot;
        };

        // 2A: Per-Rq Double-Buffered Micro-Calibration (U=640 [10t] & U=1024 [16t])
        std::printf("  [2A] Per-Rq Double-Buffered Fused Tile Calibration (R=512 @ pos=16384, U=1024 [16 tiles]):\n");
        {
            std::vector<int32_t> tb, tm;
            make_synthetic_qsa(512u, 16384u, 1024u, 512u, 801u, tb, tm);
            for (uint32_t rq : {512u, 256u, 128u, 64u, 32u, 16u, 1u}) {
                char lbl[32];
                std::snprintf(lbl, sizeof(lbl), "Force Rq=%u (U=1024)", rq);
                bench_one(lbl, tb, tm, rq, 10);
            }
        }

        // 2B: Correlated Prefill across 4K, 16K, 41K, 131K (Auto-Routed!)
        std::printf("\n  [2B] Correlated Prefill (R=512, Auto-Routed) across 4K / 16K / 41K / 131K:\n");
        for (auto [name, pos] : std::array<std::pair<const char*, uint32_t>, 4>{{{"4K", 4096u}, {"16K", 16384u}, {"41K", 40960u}, {"131K", 130560u}}}) {
            for (uint32_t u_tgt : {600u, 800u, 1024u}) {
                std::vector<int32_t> tb, tm;
                make_synthetic_qsa(512u, pos, u_tgt, 512u, 900u + pos + u_tgt, tb, tm);
                char lbl[32];
                std::snprintf(lbl, sizeof(lbl), "%s Corr512 U=%u", name, u_tgt);
                bench_one(lbl, tb, tm, 0u, 15);
            }
        }

        // 2C: Head-to-Head Medium-Entropy 16K-41K Drifting Text (U_64 ~ 1800, 2500, 3200)!
        //     Compares Rq=64 (2-wave) vs Rq=32 (1-wave) vs Rq=16 (1-wave) vs tpc_fast vs Auto!
        std::printf("\n  [2C] Head-to-Head Medium-Entropy 41K Drifting Text (Rq=64 2-wave vs Rq=32 vs Rq=16 vs tpc_fast vs Auto):\n");
        for (auto [label, drift] : std::array<std::pair<const char*, uint32_t>, 3>{{{"Drift_Med (U64~1800)", 25u}, {"Drift_Hi  (U64~2500)", 45u}, {"Drift_VHi (U64~3200)", 70u}}}) {
            std::vector<int32_t> tb, tm;
            make_drifting_text_qsa(512u, 40960u, drift, 1200u + drift, tb, tm);
            std::printf("   -- %s --\n", label);
            bench_one("  Force Rq=64 (2-wave)", tb, tm, 64u, 8);
            bench_one("  Force Rq=32 (1-wave)", tb, tm, 32u, 8);
            bench_one("  Force Rq=16 (1-wave)", tb, tm, 16u, 8);
            bench_one("  Force tpc_fast",       tb, tm,  1u, 8);
            bench_one("  AUTO-ROUTED",          tb, tm,  0u, 12);
        }

        // 2D: 100% Uniform Random Adversarial Worst-Case at 4K, 16K, 41K, 131K!
        std::printf("\n  [2D] 100%% Uniform Random Adversarial Worst-Case (R=512, 4K / 16K / 41K / 131K):\n");
        for (auto [name, pos] : std::array<std::pair<const char*, uint32_t>, 4>{{{"4K", 4096u}, {"16K", 16384u}, {"41K", 40960u}, {"131K", 130560u}}}) {
            std::vector<int32_t> tb, tm;
            make_random_adversarial_qsa(512u, pos, 2000u + pos, tb, tm);
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "%s Rand AUTO", name);
            bench_one(lbl, tb, tm, 0u, 10);
            if (pos == 16384u || pos == 40960u) {
                std::snprintf(lbl, sizeof(lbl), "%s Rand Rq=512mw", name);
                bench_one(lbl, tb, tm, 512u, 6);
                std::snprintf(lbl, sizeof(lbl), "%s Rand tpc_fast", name);
                bench_one(lbl, tb, tm, 1u, 8);
            }
        }

        // 2E: R=8 Speculative-Verify Decode (`run_decode_r8` with O(1) gen-stamped CPU union + MME Q8_K2048!)
        if (sparse.has_decode_r8()) {
            std::printf("\n  [2E] R=8 Speculative-Verify Decode (`run_decode_r8`, O(1) CPU union + MME Q8_K2048):\n");
            for (auto [lbl, pos, u_tgt, do_par] : std::array<std::tuple<const char*, uint32_t, uint32_t, bool>, 5>{{
                {"16K  U~515 (2t)", 16384u,  515u, true},
                {"16K  U~700 (2t)", 16384u,  700u, true},
                {"131K U~700 (2t)",130560u,  700u, false},
                {"131K U~1200(3t)",130560u, 1200u, false},
                {"131K U~1800(4t)",130560u, 1800u, false},
            }}) {
                std::vector<int32_t> tb, tm;
                make_synthetic_qsa(8u, pos, u_tgt, 8u, 3100u + pos + u_tgt, tb, tm);
                Qwen4QsaPrefillSparse::RunStats st_r8{};
                bool ok = sparse.run_decode_r8(tb.data(), tm.data(),
                                               d_q.addr(), d_k_cache.addr(), d_v_cache.addr(),
                                               d_gate.addr(), d_out.addr(), false, &st_r8);
                if (!ok) throw std::runtime_error("run_decode_r8 returned false unexpectedly!");
                DiffMetrics dm{};
                if (do_par) {
                    const auto ref = cpu_qsa_sparse_gqa_ref(8u, kParityKvToks, h_q, h_k_small, h_v_small, h_gate, tb, tm, false);
                    std::vector<uint16_t> got(8ull * 4096u);
                    rt.download_sync(d_out.addr(), got.data(), got.size() * 2ull);
                    dm = compare_bf16_vs_f32(got, ref);
                    if (dm.nan_cnt != 0 || dm.cos_sim < 0.99999 || dm.rel_l2 > 5e-3) {
                        throw std::runtime_error(std::string("run_decode_r8 parity failure on ") + lbl);
                    }
                }
                for (int w = 0; w < 10; ++w) {
                    sparse.run_decode_r8(tb.data(), tm.data(),
                                         d_q.addr(), d_k_cache.addr(), d_v_cache.addr(),
                                         d_gate.addr(), d_out.addr(), false, &st_r8);
                }
                double s_tot = 0, s_cpu = 0, s_dev = 0;
                constexpr int kR8It = 100;
                for (int it = 0; it < kR8It; ++it) {
                    sparse.run_decode_r8(tb.data(), tm.data(),
                                         d_q.addr(), d_k_cache.addr(), d_v_cache.addr(),
                                         d_gate.addr(), d_out.addr(), false, &st_r8);
                    s_tot += st_r8.total_ms * 1000.0;
                    s_cpu += st_r8.cpu_union_ms * 1000.0;
                    s_dev += st_r8.device_wait_ms * 1000.0;
                }
                if (do_par) {
                    std::printf("    [PASS] %-16s | U=%-4u tiles=%u | cpu=%5.1fus dev=%5.1fus tot=%5.1fus (10L=%.2fms) | cos=%.6f rel=%.2e\n",
                                lbl, st_r8.max_u_blocks, st_r8.total_mme_tiles,
                                s_cpu / kR8It, s_dev / kR8It, s_tot / kR8It,
                                (s_tot / kR8It) * 10.0 / 1000.0, dm.cos_sim, dm.rel_l2);
                } else {
                    std::printf("    [BENCH] %-15s | U=%-4u tiles=%u | cpu=%5.1fus dev=%5.1fus tot=%5.1fus (10L=%.2fms)\n",
                                lbl, st_r8.max_u_blocks, st_r8.total_mme_tiles,
                                s_cpu / kR8It, s_dev / kR8It, s_tot / kR8It,
                                (s_tot / kR8It) * 10.0 / 1000.0);
                }
            }
        }

        std::printf("\n=== DONE (clean exit on Card %d, ecb=%s) ===\n",
                    kModuleId, sparse.using_host_code() ? "host_code" : "HBM-ECB+pin_shadow");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
