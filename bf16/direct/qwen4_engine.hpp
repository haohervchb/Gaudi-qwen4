// SPDX-License-Identifier: Apache-2.0
// Header-only 1-GPU BF16 Direct-SCAL Inference Orchestrator for Qwen4-35B-A3B (Gaudi2).
//
// Integrates:
//   - Qwen4Model (65.92 GiB BF16 backbone + Mega-Batch Prefill + MTP)
//   - DFlash2Drafter (511 MiB BF16 5-layer drafter sharing target lm_head & host embed_tokens — 0 weight duplication!)
//   - Exact lossless greedy & stochastic sampling/verification (qwen4_sampling.hpp + SparseDraftDist top-16)
//   - Host-RAM Prefix Checkpoint Cache (sub-10 ms PCIe restore for multi-turn & system-prompt cache hits)
//   - Strict reserved-module hardware guard ({1, 4, 6, 7} ONLY + ModuleFileLock)
#pragma once

#include "dflash2_drafter.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_ipc.hpp"
#include "qwen4_model.hpp"
#include "qwen4_sampling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace qwen4_direct {

enum class SpecMode : uint8_t {
    NONE    = 0,
    MTP     = 1,
    DFLASH2 = 2,
};

inline const char* spec_mode_name(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::NONE:    return "none";
        case SpecMode::MTP:     return "mtp";
        case SpecMode::DFLASH2: return "dflash2";
    }
    return "none";
}

inline SpecMode parse_spec_mode(std::string_view s) {
    if (s == "dflash2" || s == "df2") return SpecMode::DFLASH2;
    if (s == "mtp") return SpecMode::MTP;
    if (s == "none" || s == "off") return SpecMode::NONE;
    throw std::invalid_argument("Unknown spec mode: " + std::string(s) + " (expected dflash2|mtp|none)");
}

struct Qwen4EngineConfig {
    int module_id = 7;
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

    Qwen4ModelConfig model_cfg;
    DFlash2InitOpts  df2_opts;

    SpecMode default_spec_mode = SpecMode::DFLASH2;
    uint32_t mtp_k = 3;
    bool load_dflash2 = true;

    // Multi-slot continuous batching (max_slots == 1 uses legacy single-slot Qwen4SeqState;
    // max_slots in [2..64] allocates dynamic paged Qwen4PagedKvPool: PAGE_SIZE=256, ANY slot up to kv_cap!).
    uint32_t max_slots   = 1u;
    uint32_t kv_pages    = 3072u;   // 3072 * 256 = 786,432 dynamic shared KV tokens (~90.99 GiB total HBM at C=64, 512K!)
    uint32_t slot_kv_cap = 524288u; // Legacy CLI alias; paged slots can each grow up to model_cfg.kv_cap (512K)!

    bool enable_prefix_cache = true;
    bool prefix_cache_save_full_prompt = false;    // Save sys_end>=256 (system/multi-turn) by default; avoid single-shot full-prompt sv stall!
    uint64_t prefix_cache_max_bytes  = 4ull << 30;  // 4 GiB LRU cap in host RAM
    uint32_t prefix_cache_min_tokens = 256u;
    uint32_t prefix_cache_max_tokens = 16384u;

    bool warm_buckets = true;
    bool verbose = true;
};

struct GenerateOptions {
    uint32_t max_tokens = 256u;
    SpecMode spec_mode  = SpecMode::DFLASH2;
    uint32_t mtp_k      = 3u;
    SamplingParams sampling{};
    std::vector<int32_t> stop_ids;
    bool use_prefix_cache = true;
};

struct GenerateStats {
    IpcFinishReason finish_reason = FINISH_STOP;
    uint32_t prompt_tokens        = 0u;
    uint32_t cached_tokens        = 0u;
    uint32_t completion_tokens    = 0u;
    uint32_t spec_steps           = 0u;
    uint32_t spec_accepted        = 0u;
    uint32_t spec_proposed        = 0u;
    double   ttft_ms              = 0.0;
    double   cache_restore_ms     = 0.0;
    double   cache_save_ms        = 0.0;
    double   prefill_ms           = 0.0;
    double   df2_prefill_ingest_ms = 0.0;
    double   decode_ms            = 0.0;
    double   draft_ms             = 0.0;
    double   df2_device_ms        = 0.0;
    double   df2_download_ms      = 0.0;
    double   df2_selector_ms      = 0.0;
    double   verify_ms            = 0.0;
    double   verify_host_prep_ms  = 0.0;
    double   verify_backbone_ms   = 0.0;
    double   verify_head_ms       = 0.0;
    double   commit_ms            = 0.0;
    double   sample_ms            = 0.0;
    double   emit_ms              = 0.0;
    double   overhead_ms          = 0.0;
    double   total_ms             = 0.0;
    double   mean_accept_len      = 1.0;
    uint64_t total_moe_bins       = 0ull;

    IpcDonePayload to_ipc_done() const noexcept {
        IpcDonePayload d{};
        d.finish_reason     = static_cast<uint32_t>(finish_reason);
        d.prompt_tokens     = prompt_tokens;
        d.cached_tokens     = cached_tokens;
        d.completion_tokens = completion_tokens;
        d.spec_steps        = spec_steps;
        d.spec_accepted     = spec_accepted;
        d.spec_proposed     = spec_proposed;
        d.reserved          = 0u;
        d.ttft_ms           = ttft_ms;
        d.decode_ms         = decode_ms;
        d.total_ms          = total_ms;
        d.mean_accept_len   = mean_accept_len;
        return d;
    }
};

namespace engine_detail {

// Standard C++20 [temp.explicit]/13 zero-overhead read-only access to Qwen4Model::lm_head_w_
// and Qwen4Model::d_logits_ without modifying qwen4_model.{hpp,cpp} (automatically uses
// public getters if added upstream).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
#endif

template <typename Tag, auto MemberPtr>
struct Qwen4PrivateAccess {
    friend uint64_t qwen4_priv_read(Tag, const Qwen4Model& m) noexcept { return m.*MemberPtr; }
};

struct TagLmHead {};
struct TagLogits {};

uint64_t qwen4_priv_read(TagLmHead, const Qwen4Model&) noexcept;
uint64_t qwen4_priv_read(TagLogits, const Qwen4Model&) noexcept;

template struct Qwen4PrivateAccess<TagLmHead, &Qwen4Model::lm_head_w_>;
template struct Qwen4PrivateAccess<TagLogits, &Qwen4Model::d_logits_>;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

template <class M>
inline uint64_t model_lm_head_hbm(const M& m) noexcept {
    if constexpr (requires(const M& x) { x.lm_head_hbm(); }) {
        return m.lm_head_hbm();
    } else {
        return qwen4_priv_read(TagLmHead{}, m);
    }
}

template <class M>
inline uint64_t model_logits_hbm(const M& m) noexcept {
    if constexpr (requires(const M& x) { x.logits_hbm(); }) {
        return m.logits_hbm();
    } else {
        return qwen4_priv_read(TagLogits{}, m);
    }
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline uint64_t hash_token_prefix(std::span<const int32_t> toks) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int32_t t : toks) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
        h *= 0x100000001b3ull;
    }
    return h;
}

inline uint32_t mtp_verify_bucket_for_k(uint32_t K) noexcept {
    if (K <= 1u) return 2u;
    if (K <= 3u) return 4u;
    if (K <= 5u) return 6u;
    return 8u;
}

#if defined(__AVX512F__)
inline __m512 bf16x16_to_f32_512(const uint16_t* p) noexcept {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i w = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    return _mm512_castsi512_ps(w);
}

inline void mul_bf16_rne_f32_256(const uint16_t* a, const uint16_t* z, float* out_az) noexcept {
    const __m512i c_7fff = _mm512_set1_epi32(0x7fff);
    const __m512i c_1 = _mm512_set1_epi32(1);
    const __m512i c_mask = _mm512_set1_epi32(int(0xffff0000u));
    for (int d = 0; d < 256; d += 16) {
        const __m512 prod = _mm512_mul_ps(bf16x16_to_f32_512(a + d), bf16x16_to_f32_512(z + d));
        const __m512i u = _mm512_castps_si512(prod);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), c_1);
        const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(u, c_7fff), lsb), c_mask);
        _mm512_store_ps(out_az + d, _mm512_castsi512_ps(rounded));
    }
}

inline float dot_f32_bf16_256(const float* az, const uint16_t* b) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    for (int d = 0; d < 256; d += 64) {
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(az + d +  0), bf16x16_to_f32_512(b + d +  0), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 16), bf16x16_to_f32_512(b + d + 16), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 32), bf16x16_to_f32_512(b + d + 32), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 48), bf16x16_to_f32_512(b + d + 48), acc3);
    }
    const __m512 s = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    return _mm512_reduce_add_ps(s);
}
#endif

}  // namespace engine_detail

class Qwen4Engine {
public:
    static constexpr uint32_t kDf2PrefillTapCap       = DFlash2Dims::kSlidingWin;  // 2048u (C=1 single-slot)
    static constexpr uint32_t kDf2BatchPrefillTapCap  = 8192u;                     // 8192u (160 MiB HBM for packed prefill_batch R_total<=8192!)
    static constexpr uint32_t kDf2BatchVerifyTapCap   = 128u;                      // 128u  (2.5 MiB HBM for verify_batch B*K<=128!)
    static constexpr int32_t  kTokImEnd               = 248046;                    // Qwen4 <|im_end|>
    static constexpr int32_t  kTokNewline             = 198;                       // "\n"

    explicit Qwen4Engine(const Qwen4EngineConfig& cfg) : cfg_(cfg) {
        assert_allowed_module_id(cfg_.module_id);
        cfg_.model_cfg.module_id = cfg_.module_id;
        if (cfg_.model_cfg.kv_cap == 0u) cfg_.model_cfg.kv_cap = 524288u;
        if (cfg_.model_cfg.max_verify_r < 8u) cfg_.model_cfg.max_verify_r = 8u;
        if (cfg_.model_cfg.max_rope_pos < cfg_.model_cfg.kv_cap) {
            cfg_.model_cfg.max_rope_pos = cfg_.model_cfg.kv_cap;
        }
        cfg_.max_slots = std::clamp<uint32_t>(cfg_.max_slots, 1u, Qwen4PagedKvPool::kMaxSlotsLimit);
        if (cfg_.kv_pages == 0u) cfg_.kv_pages = 3072u;
        if (cfg_.slot_kv_cap == 0u || cfg_.slot_kv_cap > cfg_.model_cfg.kv_cap) {
            cfg_.slot_kv_cap = cfg_.model_cfg.kv_cap;
        }
        cfg_.df2_opts.max_slots = cfg_.max_slots;
        // Lean kv_cap=2048 (win=2040, ~1.48 GiB total HBM for 64 slots + 512K RoPE!) when multi-slot; 4096 for C=1.
        cfg_.df2_opts.kv_cap    = (cfg_.max_slots > 1u) ? 2048u : 4096u;
        cfg_.df2_opts.max_pos   = std::max<uint32_t>({cfg_.df2_opts.max_pos, cfg_.model_cfg.kv_cap + 128u, 524416u});
        cfg_.df2_opts.verbose   = cfg_.verbose;

        // Acquire exclusive non-blocking module lock BEFORE touching Synapse!
        mod_lock_ = ModuleFileLock(cfg_.module_id);
        sess_     = std::make_unique<ep4_direct::DeviceSession>(cfg_.scal_cfg, cfg_.module_id);
        rt_       = std::make_unique<ep4_direct::DirectRuntime>(sess_->id());
        model_    = std::make_unique<Qwen4Model>(*rt_, cfg_.model_cfg);
        if (cfg_.max_slots > 1u) {
            paged_pool_ = model_->alloc_paged_kv_pool(cfg_.max_slots, cfg_.kv_pages, /*max_verify_k=*/4u);
            slot_dirty_.fill(false);
        } else {
            seq_ = model_->alloc_seq_state(cfg_.model_cfg.kv_cap, cfg_.model_cfg.max_verify_r);
        }

        lm_head_hbm_ = engine_detail::model_lm_head_hbm(*model_);
        logits_hbm_  = engine_detail::model_logits_hbm(*model_);
        if (lm_head_hbm_ == 0ull || logits_hbm_ == 0ull) {
            throw std::runtime_error("Qwen4Engine: invalid lm_head_hbm or logits_hbm pointer");
        }
        verify_lm_head_abi_match();

        // Reusable pinned host logits staging for T > 0 / penalty sampling (128 rows = 63.57 MiB for C=32,K=4; 8 rows for C=1)
        const uint32_t max_logits_r = (cfg_.max_slots > 1u)
            ? std::max<uint32_t>(kDf2BatchVerifyTapCap, cfg_.model_cfg.max_verify_r)
            : cfg_.model_cfg.max_verify_r;
        host_logits_bf16_ = ep4_direct::HostMem(
            rt_->device_id(),
            uint64_t(max_logits_r) * Qwen4Dims::kVocab * sizeof(uint16_t));

        // Optional DFlash2 Drafter sharing target lm_head & host embed_tokens (0 weight duplication!)
        if (cfg_.load_dflash2 && std::filesystem::exists(cfg_.df2_opts.ep4w_path)) {
            df2_ = std::make_unique<DFlash2Drafter>();
            df2_->init(*rt_, lm_head_hbm_, model_->embed_table_host(), cfg_.df2_opts);
            if (cfg_.max_slots > 1u) {
                df2_->warmup_batch_plans(4u);
                df2_->warmup_batch_plans(2u);
            }

            // Share OS page cache mmap for candidate_selector codebooks (0 extra RAM, enables exact T>0 SparseDraftDist!)
            df2_cb_pack_ = std::make_unique<ep4_direct::Ep4wLoader>(cfg_.df2_opts.ep4w_path, /*sequential_hint=*/false);
            df2_pred_cb_ = static_cast<const uint16_t*>(df2_cb_pack_->host_ptr("sel_pred_cb"));
            df2_succ_cb_ = static_cast<const uint16_t*>(df2_cb_pack_->host_ptr("sel_succ_cb"));

            // Allocate compact HBM buffers for Tap-A [T, 10240] BF16 capture:
            //   Multi-slot: 4096 prefill rows (80 MiB for packed prefill_batch) + 128 verify rows (2.5 MiB for B*K<=128)!
            //   Single-slot: 2048 prefill rows (40 MiB) + 8 verify rows (160 KiB).
            const uint32_t pf_tap_rows  = (cfg_.max_slots > 1u) ? kDf2BatchPrefillTapCap : kDf2PrefillTapCap;
            const uint32_t ver_tap_rows = (cfg_.max_slots > 1u) ? kDf2BatchVerifyTapCap  : DFlash2Dims::kBlockSize;
            d_df2_prefill_tap_ = ep4_direct::DeviceMem(
                rt_->device_id(), uint64_t(pf_tap_rows) * DFlash2Dims::kTapCatH * sizeof(uint16_t));
            d_df2_verify_tap_ = ep4_direct::DeviceMem(
                rt_->device_id(), uint64_t(ver_tap_rows) * DFlash2Dims::kTapCatH * sizeof(uint16_t));
            df2_ready_ = true;
        } else if (cfg_.default_spec_mode == SpecMode::DFLASH2) {
            cfg_.default_spec_mode = (cfg_.max_slots > 1u) ? SpecMode::NONE : SpecMode::MTP;
        }

        if (cfg_.warm_buckets && cfg_.max_slots <= 1u) {
            model_->prepare_decode_bucket(1u);
            model_->prepare_decode_bucket(2u);
            model_->prepare_decode_bucket(4u);
            model_->prepare_decode_bucket(8u);
        } else if (cfg_.warm_buckets && cfg_.max_slots > 1u) {
            model_->prewarm_paged_serving(paged_pool_, cfg_.verbose);
        }

        if (cfg_.verbose) {
            if (cfg_.max_slots > 1u) {
                std::printf("[Qwen4Engine] Ready on module %d (NUMA %d) | default_spec=%s | df2=%s (kv_cap=%u win=%u) | paged slots=%u pages=%u (%u toks, PAGE_SIZE=%u, max_ctx=%u, pool=%.2f GiB)\n",
                            cfg_.module_id,
                            module_to_numa(cfg_.module_id),
                            spec_mode_name(cfg_.default_spec_mode),
                            df2_ready_ ? "LOADED (64-slot 0 weight dup)" : "OFF",
                            df2_ready_ ? df2_->kv_cap() : 0u,
                            df2_ready_ ? df2_->win_size() : 0u,
                            cfg_.max_slots,
                            paged_pool_.num_pages,
                            paged_pool_.total_kv_toks,
                            Qwen4PagedKvPool::kPageSize,
                            cfg_.model_cfg.kv_cap,
                            double(paged_pool_.total_bytes) / double(1ull << 30));
            } else {
                std::printf("[Qwen4Engine] Ready on module %d (NUMA %d) | default_spec=%s | df2=%s | kv_cap=%u | prefix_cache=%s (%.1f GiB cap)\n",
                            cfg_.module_id,
                            module_to_numa(cfg_.module_id),
                            spec_mode_name(cfg_.default_spec_mode),
                            df2_ready_ ? "LOADED (0 weight dup)" : "OFF",
                            cfg_.model_cfg.kv_cap,
                            cfg_.enable_prefix_cache ? "ON" : "OFF",
                            double(cfg_.prefix_cache_max_bytes) / double(1ull << 30));
            }
            std::fflush(stdout);
        }
    }

    ~Qwen4Engine() {
        // Explicit deterministic teardown order before releasing DeviceSession & ModuleFileLock!
        prefix_cache_.clear();
        d_df2_verify_tap_.reset();
        d_df2_prefill_tap_.reset();
        df2_cb_pack_.reset();
        df2_.reset();
        host_logits_bf16_.reset();
        paged_pool_.kv_arenas.clear();
        paged_pool_.arena.reset();
        seq_.arena.reset();
        model_.reset();
        rt_.reset();
        sess_.reset();
        mod_lock_.unlock();
    }

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Accessors
    const Qwen4EngineConfig& cfg() const noexcept { return cfg_; }
    ep4_direct::DirectRuntime& runtime() noexcept { return *rt_; }
    Qwen4Model& model() noexcept { return *model_; }
    DFlash2Drafter* drafter() noexcept { return df2_.get(); }
    bool has_dflash2() const noexcept { return df2_ready_; }
    uint64_t lm_head_hbm() const noexcept { return lm_head_hbm_; }
    uint64_t logits_hbm() const noexcept { return logits_hbm_; }
    ep4_direct::HostMem& host_logits_bf16() noexcept { return host_logits_bf16_; }
    const uint16_t* embed_tokens_host() const noexcept { return model_->embed_table_host(); }
    uint32_t kv_cap() const noexcept { return cfg_.model_cfg.kv_cap; }
    uint32_t max_slots() const noexcept { return cfg_.max_slots; }
    uint32_t kv_pages() const noexcept { return (cfg_.max_slots > 1u) ? paged_pool_.num_pages : 0u; }
    uint32_t kv_pool_tokens() const noexcept { return (cfg_.max_slots > 1u) ? paged_pool_.total_kv_toks : cfg_.model_cfg.kv_cap; }
    uint32_t df2_win_size() const noexcept { return df2_ready_ ? df2_->win_size() : DFlash2Dims::kSlidingWin; }
    bool is_multi_slot() const noexcept { return cfg_.max_slots > 1u; }
    SpecMode default_spec_mode() const noexcept { return cfg_.default_spec_mode; }
    uint64_t df2_prefill_tap_addr() const noexcept { return d_df2_prefill_tap_.addr(); }
    uint64_t df2_verify_tap_addr() const noexcept { return d_df2_verify_tap_.addr(); }
    Qwen4SeqState& seq_state() noexcept { return seq_; }
    Qwen4PagedKvPool& paged_pool() noexcept { return paged_pool_; }

    void release_paged_slot(uint32_t slot_id) {
        model_->free_slot_pages(paged_pool_, slot_id);
        if (df2_ready_) df2_->reset_slot(slot_id);
        slot_dirty_[slot_id] = true;
    }

    void disable_dflash_hook() noexcept {
        Qwen4DFlashHook off{};
        off.enabled = false;
        model_->set_dflash_hook(off);
    }

    void set_prefix_cache_enabled(bool enabled) noexcept { cfg_.enable_prefix_cache = enabled; }
    void clear_prefix_cache() noexcept {
        prefix_cache_.clear();
        prefix_cache_bytes_ = 0ull;
    }
    size_t prefix_cache_entries() const noexcept { return prefix_cache_.size(); }
    uint64_t prefix_cache_bytes() const noexcept { return prefix_cache_bytes_; }

    IpcPongMetadata pong_metadata() const {
        IpcPongMetadata meta{};
        meta.model_name = "Qwen4-35B-A3B";
        meta.precision  = "bf16";
        meta.spec_mode  = spec_mode_name(cfg_.default_spec_mode);
        meta.max_ctx    = cfg_.model_cfg.kv_cap;
        meta.kv_slots   = cfg_.max_slots;
        meta.ready      = true;
        return meta;
    }

    std::string pong_json() const {
        std::ostringstream oss;
        oss << "{\"ready\":true"
            << ",\"model_name\":\"Qwen4-35B-A3B\""
            << ",\"precision\":\"bf16\""
            << ",\"spec_mode\":\"" << ipc_escape_json_string(spec_mode_name(cfg_.default_spec_mode)) << "\""
            << ",\"max_ctx\":" << cfg_.model_cfg.kv_cap
            << ",\"kv_slots\":" << cfg_.max_slots
            << ",\"kv_pages\":" << kv_pages()
            << ",\"kv_page_size\":" << Qwen4PagedKvPool::kPageSize
            << ",\"kv_pool_tokens\":" << kv_pool_tokens()
            << "}";
        return oss.str();
    }

    // Zero-split single-pass paged prefill into Qwen4PagedKvPool slot `slot_id` (ANY slot up to 256K!),
    // capturing trailing min(T, df2->win_size()) Tap-A rows directly into d_df2_prefill_tap_
    // (disjoint from d_df2_verify_tap_!) and ingesting into DFlash2 slot `slot_id` when `use_dflash2 == true`.
    double prefill_paged_slot(uint32_t slot_id,
                              const std::vector<int32_t>& prompt_ids,
                              bool use_dflash2,
                              const SamplingParams& sp,
                              bool fast_gpu_greedy,
                              std::span<const int32_t> seen_tokens,
                              int32_t& out_first_tok,
                              double& out_ingest_ms,
                              double& out_sample_ms) {
        const auto t0 = std::chrono::steady_clock::now();
        out_ingest_ms = 0.0;
        out_sample_ms = 0.0;

        if (slot_dirty_[slot_id] || paged_pool_.slots[slot_id].seq_len != 0u) {
            model_->reset_slot(paged_pool_, slot_id);
        }
        slot_dirty_[slot_id] = true;
        if (df2_ready_) df2_->reset_slot(slot_id);

        const uint32_t len = static_cast<uint32_t>(prompt_ids.size());
        if (use_dflash2 && df2_ready_) {
            const uint32_t ingest_n = std::min<uint32_t>(len, df2_->win_size());
            const uint32_t tap_rel  = len - ingest_n;
            Qwen4DFlashHook pf_hook{};
            pf_hook.enabled         = true;
            pf_hook.row_major_10240 = true;
            pf_hook.tap_dev_addr    = d_df2_prefill_tap_.addr();
            pf_hook.tap_start_token = tap_rel;
            pf_hook.tap_max_tokens  = ingest_n;
            model_->set_dflash_hook(pf_hook);
            model_->prefill_slot(paged_pool_, slot_id, prompt_ids, out_first_tok, nullptr, false);
            disable_dflash_hook();
            out_ingest_ms = df2_->ingest_context_slot(
                slot_id, d_df2_prefill_tap_.addr(), static_cast<int>(tap_rel), static_cast<int>(ingest_n));
        } else {
            disable_dflash_hook();
            model_->prefill_slot(paged_pool_, slot_id, prompt_ids, out_first_tok, nullptr, false);
        }

        if (!fast_gpu_greedy) {
            const auto ts0 = std::chrono::steady_clock::now();
            out_first_tok = sample_single_from_device_logits(sp, len, seen_tokens);
            out_sample_ms = engine_detail::elapsed_ms(ts0);
        }
        return engine_detail::elapsed_ms(t0);
    }

    // Packed multi-request paged prefill (N >= 2, cumulative tokens R_total <= 4096, each DF2 prompt <= df2->win_size()):
    // Reads 65.92 GiB weights ONCE across all N prompts, captures all R_total Tap-A rows into d_df2_prefill_tap_,
    // and ingests every DF2-enabled slot in ONE batched `df2_->ingest_context_batch(...)` call!
    double prefill_paged_batch(std::span<const Qwen4PrefillBatchItem> items,
                               std::span<const uint8_t> use_df2_flags,
                               std::span<const SamplingParams> sps,
                               std::span<const uint8_t> fast_greedy_flags,
                               const std::vector<std::vector<int32_t>>& seen_lists,
                               std::vector<int32_t>& out_first_toks,
                               double& out_ingest_ms,
                               double& out_sample_ms) {
        const auto t0 = std::chrono::steady_clock::now();
        out_ingest_ms = 0.0;
        out_sample_ms = 0.0;
        const uint32_t B = static_cast<uint32_t>(items.size());
        out_first_toks.assign(B, -1);
        if (B == 0u) return 0.0;

        uint32_t r_total = 0u;
        bool any_df2 = false;
        bool any_non_greedy = false;
        std::vector<uint32_t> seq_off(B, 0u);
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t s = items[i].slot_id;
            if (slot_dirty_[s] || paged_pool_.slots[s].seq_len != 0u) {
                model_->reset_slot(paged_pool_, s);
            }
            slot_dirty_[s] = true;
            if (df2_ready_) df2_->reset_slot(s);
            seq_off[i] = r_total;
            r_total += static_cast<uint32_t>(items[i].prompt_ids.size());
            if (use_df2_flags[i] && df2_ready_) any_df2 = true;
            if (!fast_greedy_flags[i]) any_non_greedy = true;
        }

        if (any_df2 && r_total <= kDf2BatchPrefillTapCap) {
            Qwen4DFlashHook pf_hook{};
            pf_hook.enabled         = true;
            pf_hook.row_major_10240 = true;
            pf_hook.tap_dev_addr    = d_df2_prefill_tap_.addr();
            pf_hook.tap_start_token = 0u;
            pf_hook.tap_max_tokens  = r_total;
            model_->set_dflash_hook(pf_hook);
            model_->prefill_batch(paged_pool_, items, out_first_toks);
            disable_dflash_hook();

            std::vector<uint32_t> ing_slots;
            std::vector<uint64_t> ing_addrs;
            std::vector<int> ing_pos;
            std::vector<int> ing_n;
            ing_slots.reserve(B);
            ing_addrs.reserve(B);
            ing_pos.reserve(B);
            ing_n.reserve(B);
            constexpr uint64_t kRowBytes = uint64_t(DFlash2Dims::kTapCatH) * sizeof(uint16_t);
            const uint32_t df2_win = df2_->win_size();
            for (uint32_t i = 0u; i < B; ++i) {
                if (!use_df2_flags[i]) continue;
                const uint32_t len = static_cast<uint32_t>(items[i].prompt_ids.size());
                const uint32_t keep_n = std::min<uint32_t>(len, df2_win);
                const uint32_t rel    = len - keep_n;
                ing_slots.push_back(items[i].slot_id);
                ing_addrs.push_back(d_df2_prefill_tap_.addr() + uint64_t(seq_off[i] + rel) * kRowBytes);
                ing_pos.push_back(static_cast<int>(rel));
                ing_n.push_back(static_cast<int>(keep_n));
            }
            if (!ing_slots.empty()) {
                out_ingest_ms = df2_->ingest_context_batch(
                    static_cast<uint32_t>(ing_slots.size()),
                    ing_slots.data(), ing_addrs.data(), ing_pos.data(), ing_n.data());
            }
        } else {
            disable_dflash_hook();
            model_->prefill_batch(paged_pool_, items, out_first_toks);
        }

        if (any_non_greedy) {
            const auto ts0 = std::chrono::steady_clock::now();
            rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                      uint64_t(B) * Qwen4Dims::kVocab * sizeof(uint16_t));
            const uint16_t* base = host_logits_bf16_.as<uint16_t>();
            for (uint32_t i = 0u; i < B; ++i) {
                if (!fast_greedy_flags[i]) {
                    std::span<const uint16_t> lspan(base + size_t(i) * Qwen4Dims::kVocab, Qwen4Dims::kVocab);
                    out_first_toks[i] = sample_logits_bf16(
                        lspan, sps[i], static_cast<uint64_t>(items[i].prompt_ids.size()), seen_lists[i]);
                }
            }
            out_sample_ms = engine_detail::elapsed_ms(ts0);
        }
        return engine_detail::elapsed_ms(t0);
    }

    // Public generalized ~5 us AVX-512 candidate_selector walk for n_draft in {3, 5, 7} (supports both single & batched T>0!)
    void df2_sample_sparse_block_from(int32_t anchor_tok,
                                      uint32_t n_draft,
                                      const float* top16_vals,
                                      const int32_t* top16_idx,
                                      const uint16_t* z_proj,
                                      const SamplingParams& params,
                                      uint64_t base_pos,
                                      std::span<const int32_t> seen_tokens,
                                      int32_t* out_draft_n,
                                      SparseDraftDist* out_dists_n) const {
        constexpr int R = DFlash2Dims::kSelRank;  // 256
        constexpr int K = DFlash2Dims::kSelTopK;  // 16

        const bool use_pen = params.has_penalties();
        sampling_detail::ThreadSeenMask& sm = sampling_detail::tl_seen_mask();
        if (use_pen) {
            sm.init(Qwen4Dims::kVocab, seen_tokens, {});
        }
        struct LocalGuard {
            bool active;
            sampling_detail::ThreadSeenMask& mask;
            ~LocalGuard() noexcept { if (active) mask.clear(); }
        } guard{use_pen, sm};

        auto is_seen = [&](int32_t id, uint32_t cur_e) noexcept -> bool {
            if (!use_pen) return false;
            if (id >= 0 && static_cast<size_t>(id) < Qwen4Dims::kVocab && sm.contains(static_cast<size_t>(id))) {
                return true;
            }
            for (uint32_t pe = 0u; pe < cur_e; ++pe) {
                if (out_draft_n[pe] == id) return true;
            }
            return false;
        };

        int32_t prev_tok = anchor_tok;
        alignas(64) float az[R];
        struct Entry { int32_t id; float score; double prob; };
        std::array<Entry, K> cands{};

        for (uint32_t e = 0u; e < n_draft; ++e) {
            const uint16_t* a_row = df2_pred_cb_ + size_t(prev_tok) * R;
            const uint16_t* z_row = z_proj + size_t(e) * R;
#if defined(__AVX512F__)
            engine_detail::mul_bf16_rne_f32_256(a_row, z_row, az);
#else
            for (int d = 0; d < R; ++d) {
                const uint16_t p_bf = sampling_detail::f32_to_bf16_rne(
                    sampling_detail::bf16_to_f32(a_row[d]) * sampling_detail::bf16_to_f32(z_row[d]));
                az[d] = sampling_detail::bf16_to_f32(p_bf);
            }
#endif
            const float*   u_row = top16_vals + size_t(e) * K;
            const int32_t* c_row = top16_idx  + size_t(e) * K;

            for (int c = 0; c < K; ++c) {
                const int32_t cid = c_row[c];
                const uint16_t* b_row = df2_succ_cb_ + size_t(cid) * R;
#if defined(__AVX512F__)
                const float dot = engine_detail::dot_f32_bf16_256(az, b_row);
#else
                float dot = 0.0f;
                for (int d = 0; d < R; ++d) dot += az[d] * sampling_detail::bf16_to_f32(b_row[d]);
#endif
                float s = u_row[c] + dot;
                if (is_seen(cid, e)) {
                    s = sampling_detail::apply_penalties(s, params.presence_penalty, params.repetition_penalty);
                }
                cands[static_cast<size_t>(c)] = {cid, s, 0.0};
            }

            std::sort(cands.begin(), cands.end(), [](const Entry& x, const Entry& y) noexcept {
                if (x.score != y.score) return x.score > y.score;
                return x.id < y.id;
            });

            SparseDraftDist& q = out_dists_n[e];
            q = SparseDraftDist{};

            if (params.is_greedy()) {
                const int32_t chosen = cands[0].id;
                out_draft_n[e] = chosen;
                q.count = 1u; q.ids[0] = chosen; q.probs[0] = 1.0;
                q.sampled_token = chosen; q.sampled_prob = 1.0;
                prev_tok = chosen;
                continue;
            }

            const int eff_k = (params.top_k > 0 && params.top_k < K) ? params.top_k : K;
            const double inv_t = 1.0 / static_cast<double>(std::max(params.temperature, 1.0e-6f));
            const float max_s = cands[0].score;
            double sum_p = 0.0;
            for (int i = 0; i < eff_k; ++i) {
                cands[static_cast<size_t>(i)].prob = std::exp(static_cast<double>(cands[static_cast<size_t>(i)].score - max_s) * inv_t);
                sum_p += cands[static_cast<size_t>(i)].prob;
            }
            if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
                const int32_t chosen = cands[0].id;
                out_draft_n[e] = chosen;
                q.count = 1u; q.ids[0] = chosen; q.probs[0] = 1.0;
                q.sampled_token = chosen; q.sampled_prob = 1.0;
                prev_tok = chosen;
                continue;
            }

            int keep = eff_k;
            if (params.top_p > 0.0f && params.top_p < 1.0f) {
                const double thresh = static_cast<double>(params.top_p) * sum_p;
                double cum = 0.0;
                keep = 0;
                for (int i = 0; i < eff_k; ++i) {
                    cum += cands[static_cast<size_t>(i)].prob;
                    ++keep;
                    if (cum >= thresh) break;
                }
                sum_p = cum;
            }

            const double inv_s = 1.0 / sum_p;
            q.count = static_cast<uint32_t>(keep);
            for (int i = 0; i < keep; ++i) {
                q.ids[static_cast<size_t>(i)]   = cands[static_cast<size_t>(i)].id;
                q.probs[static_cast<size_t>(i)] = cands[static_cast<size_t>(i)].prob * inv_s;
            }

            const double u = deterministic_uniform01(params.seed, base_pos + static_cast<uint64_t>(e),
                                                     sampling_detail::kSaltDraft);
            double acc = 0.0;
            uint32_t picked = q.count - 1u;
            for (uint32_t i = 0u; i < q.count; ++i) {
                if (q.probs[i] <= 0.0) continue;
                picked = i;
                acc += q.probs[i];
                if (u < acc) break;
            }
            const int32_t chosen = q.ids[picked];
            out_draft_n[e] = chosen;
            q.sampled_token = chosen;
            q.sampled_prob  = q.probs[picked];
            prev_tok = chosen;
        }
    }

    int32_t sample_single_from_device_logits(const SamplingParams& sp,
                                             uint64_t step_pos,
                                             std::span<const int32_t> seen_tokens) {
        rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                  uint64_t(Qwen4Dims::kVocab) * sizeof(uint16_t));
        std::span<const uint16_t> lspan(host_logits_bf16_.as<uint16_t>(), Qwen4Dims::kVocab);
        return sample_logits_bf16(lspan, sp, step_pos, seen_tokens);
    }

    // Complete end-to-end generation supporting NONE / MTP / DFLASH2, greedy & lossless T>0,
    // host-RAM prefix checkpoint cache, streaming token callback, and live cancel checks.
    GenerateStats generate(const std::vector<int32_t>& prompt_ids,
                           const GenerateOptions& opts,
                           std::vector<int32_t>& out_tokens,
                           const std::function<void(std::span<const int32_t>, uint32_t, float)>& on_tokens = {},
                           const std::function<bool()>& should_cancel = {}) {
        const auto t_total0 = std::chrono::steady_clock::now();
        out_tokens.clear();

        GenerateStats st{};
        st.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

        if (prompt_ids.empty() || prompt_ids.size() >= cfg_.model_cfg.kv_cap) {
            st.finish_reason = FINISH_ERROR;
            st.total_ms = engine_detail::elapsed_ms(t_total0);
            return st;
        }
        const uint32_t max_tokens = std::max<uint32_t>(1u, opts.max_tokens);
        out_tokens.reserve(std::min<uint32_t>(max_tokens, 4096u));

        SpecMode mode = opts.spec_mode;
        if (mode == SpecMode::DFLASH2 && !df2_ready_) {
            mode = SpecMode::NONE;
        }
        const uint32_t mtp_k = std::clamp<uint32_t>(opts.mtp_k, 1u, 3u);
        const SamplingParams& sp = opts.sampling;
        const bool fast_gpu_greedy = sp.is_greedy() && !sp.has_penalties();
        const bool use_cache = cfg_.enable_prefix_cache && opts.use_prefix_cache;

        auto is_stop = [&](int32_t tid) noexcept -> bool {
            for (int32_t sid : opts.stop_ids) {
                if (tid == sid) return true;
            }
            return false;
        };

        // Penalty history tracking:
        //   - repetition_penalty != 1.0 applies to prompt + generated tokens (HF semantics)
        //   - presence_penalty != 0.0 alone applies strictly to generated tokens (OpenAI/vLLM semantics)
        std::vector<int32_t> seen_tokens;
        const bool track_seen = sp.has_penalties();
        if (track_seen) {
            if (sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) {
                seen_tokens = prompt_ids;
            }
            seen_tokens.reserve(seen_tokens.size() + max_tokens);
        }

        // Disable DFlash2 hook cleanly at entry
        disable_dflash_hook();

        // ---- 1. Prefix Checkpoint Lookup & Restore ----
        uint32_t cached_len = 0u;
        bool restored_df2 = false;
        bool restored_mtp = false;
        if (use_cache) {
            const PrefixCheckpoint* cp = find_best_prefix(prompt_ids, mode);
            if (cp != nullptr) {
                const auto tc0 = std::chrono::steady_clock::now();
                restore_checkpoint(*cp, mode);
                st.cache_restore_ms = engine_detail::elapsed_ms(tc0);
                cached_len = cp->seq_len;
                restored_df2 = cp->has_df2;
                restored_mtp = cp->has_mtp;
                st.cached_tokens = cached_len;
            }
        }
        if (cached_len == 0u) {
            model_->reset_seq(seq_);
            if (df2_ready_) df2_->reset();
        }

        // ---- 2. Prefill Uncached Suffix (with optional system-prompt checkpoint save!) ----
        const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
        int32_t first_tok = -1;
        int32_t mtp_first_draft = -1;
        SparseDraftDist mtp_first_draft_dist{};

        const auto t_pf0 = std::chrono::steady_clock::now();
        if (mode == SpecMode::DFLASH2) {
            prefill_for_dflash2(prompt_ids, cached_len, restored_df2, use_cache, first_tok, st);
        } else if (mode == SpecMode::MTP) {
            prefill_for_mtp(prompt_ids, cached_len, restored_mtp, use_cache, sp, fast_gpu_greedy,
                            seen_tokens, first_tok, mtp_first_draft, mtp_first_draft_dist, st);
        } else {
            prefill_for_none(prompt_ids, cached_len, use_cache, first_tok, st);
        }
        st.prefill_ms = engine_detail::elapsed_ms(t_pf0);

        // If stochastic or penalized sampling, resample first_tok from BF16 logits in d_logits_!
        if (!fast_gpu_greedy && mode != SpecMode::MTP) {
            const auto ts0 = std::chrono::steady_clock::now();
            first_tok = sample_single_from_device_logits(sp, /*step_pos=*/T, seen_tokens);
            st.sample_ms += engine_detail::elapsed_ms(ts0);
        }

        st.ttft_ms = engine_detail::elapsed_ms(t_total0);

        // Check cancel before emitting first token
        if (should_cancel && should_cancel()) {
            st.finish_reason = FINISH_CANCELLED;
            st.total_ms = engine_detail::elapsed_ms(t_total0);
            return st;
        }

        // Emit first token (from prefill)
        if (is_stop(first_tok)) {
            st.finish_reason = FINISH_STOP;
            st.total_ms = engine_detail::elapsed_ms(t_total0);
            return st;
        }

        out_tokens.push_back(first_tok);
        if (track_seen) seen_tokens.push_back(first_tok);
        st.completion_tokens = 1u;
        if (on_tokens) {
            std::array<int32_t, 1> t1 = {first_tok};
            on_tokens(t1, 1u, static_cast<float>(st.ttft_ms));
        }

        // Optional full-prompt checkpoint (opt-in via prefix_cache_save_full_prompt so single-shot sweeps
        // incur 0.0 ms save stall while system-prompt / multi-turn sys_end>=256 checkpoints stay 100% active!).
        if (use_cache && cfg_.prefix_cache_save_full_prompt &&
            (mode == SpecMode::DFLASH2 || mode == SpecMode::NONE) &&
            T >= cfg_.prefix_cache_min_tokens && T <= cfg_.prefix_cache_max_tokens) {
            save_checkpoint(std::span<const int32_t>(prompt_ids.data(), T),
                            /*save_df2=*/(mode == SpecMode::DFLASH2), /*save_mtp=*/false, &st.cache_save_ms);
        }

        if (st.completion_tokens >= max_tokens) {
            st.finish_reason = FINISH_LENGTH;
            st.total_ms = engine_detail::elapsed_ms(t_total0);
            return st;
        }

        // ---- 3. Decode / Speculative Loop ----
        const auto t_dec0 = std::chrono::steady_clock::now();
        int32_t anchor = first_tok;
        bool finished = false;
        st.finish_reason = FINISH_LENGTH;

        // Helper to emit a block of accepted + bonus tokens cleanly respecting stop_ids & max_tokens
        auto emit_tokens = [&](std::span<const int32_t> batch, uint32_t ver_r, double step_ms) -> bool {
            const auto te0 = std::chrono::steady_clock::now();
            std::array<int32_t, 8> to_send{};
            uint32_t n_send = 0u;
            bool hit_stop = false;
            for (int32_t tk : batch) {
                if (is_stop(tk)) {
                    hit_stop = true;
                    break;
                }
                to_send[n_send++] = tk;
                out_tokens.push_back(tk);
                if (track_seen) seen_tokens.push_back(tk);
                st.completion_tokens++;
                if (st.completion_tokens >= max_tokens) {
                    break;
                }
            }
            if (n_send > 0u && on_tokens) {
                on_tokens(std::span<const int32_t>(to_send.data(), n_send), ver_r, static_cast<float>(step_ms));
            }
            st.emit_ms += engine_detail::elapsed_ms(te0);
            if (hit_stop) {
                st.finish_reason = FINISH_STOP;
                finished = true;
                return false;
            }
            if (st.completion_tokens >= max_tokens) {
                st.finish_reason = FINISH_LENGTH;
                finished = true;
                return false;
            }
            return true;
        };

        if (mode == SpecMode::NONE) {
            while (!finished && seq_.seq_len < seq_.kv_cap) {
                if (should_cancel) {
                    const auto tca = std::chrono::steady_clock::now();
                    const bool c = should_cancel();
                    st.emit_ms += engine_detail::elapsed_ms(tca);
                    if (c) {
                        st.finish_reason = FINISH_CANCELLED;
                        finished = true;
                        break;
                    }
                }
                const auto tr0 = std::chrono::steady_clock::now();
                int32_t nxt = -1;
                const auto vtm = model_->decode_step(seq_, anchor, nxt, nullptr);
                st.verify_ms += engine_detail::elapsed_ms(tr0);
                st.verify_host_prep_ms += vtm.host_prep_ms;
                st.verify_backbone_ms  += vtm.backbone_ms;
                st.verify_head_ms      += vtm.head_ms;
                st.total_moe_bins      += vtm.total_moe_bins;

                if (!fast_gpu_greedy) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    nxt = sample_single_from_device_logits(sp, /*step_pos=*/seq_.seq_len, seen_tokens);
                    st.sample_ms += engine_detail::elapsed_ms(ts0);
                }

                st.spec_steps++;
                const double step_ms = engine_detail::elapsed_ms(tr0);
                std::array<int32_t, 1> t1 = {nxt};
                if (!emit_tokens(t1, 1u, step_ms)) break;
                anchor = nxt;
            }
        } else if (mode == SpecMode::MTP) {
            const uint32_t R_ver = engine_detail::mtp_verify_bucket_for_k(mtp_k);
            int32_t first_draft = mtp_first_draft;
            SparseDraftDist first_draft_dist = mtp_first_draft_dist;

            // Hoisted per-round buffers (zero heap allocations inside decode loop!)
            std::vector<int32_t> cand(R_ver, 0);
            std::vector<int32_t> drafts(mtp_k, 0);
            std::vector<SparseDraftDist> draft_dists;
            if (!fast_gpu_greedy) draft_dists.resize(mtp_k);
            std::vector<int32_t> ver_out;
            ver_out.reserve(R_ver);
            std::vector<int32_t> mtp_sync;
            mtp_sync.reserve(R_ver);
            std::vector<int32_t> tmp_seen;

            while (!finished && seq_.seq_len < seq_.kv_cap) {
                if (should_cancel) {
                    const auto tca = std::chrono::steady_clock::now();
                    const bool c = should_cancel();
                    st.emit_ms += engine_detail::elapsed_ms(tca);
                    if (c) {
                        st.finish_reason = FINISH_CANCELLED;
                        finished = true;
                        break;
                    }
                }
                // Near kv_cap boundary: gracefully drop to R=1 decode
                if (seq_.seq_len + R_ver > seq_.kv_cap) {
                    const auto tr0 = std::chrono::steady_clock::now();
                    int32_t nxt = -1;
                    const auto vtm = model_->decode_step(seq_, anchor, nxt, nullptr);
                    st.verify_ms += engine_detail::elapsed_ms(tr0);
                    st.verify_host_prep_ms += vtm.host_prep_ms;
                    st.verify_backbone_ms  += vtm.backbone_ms;
                    st.verify_head_ms      += vtm.head_ms;
                    st.total_moe_bins      += vtm.total_moe_bins;
                    if (!fast_gpu_greedy) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        nxt = sample_single_from_device_logits(sp, seq_.seq_len, seen_tokens);
                        st.sample_ms += engine_detail::elapsed_ms(ts0);
                    }
                    st.spec_steps++;
                    std::array<int32_t, 1> t1 = {nxt};
                    if (!emit_tokens(t1, 1u, engine_detail::elapsed_ms(tr0))) break;
                    anchor = nxt;
                    continue;
                }

                const auto tr0 = std::chrono::steady_clock::now();
                const uint32_t base_pos = seq_.seq_len + 1u;  // position of first draft token

                // 1. Draft K tokens: draft[0] already computed from committed backbone X_39;
                //    remaining K-1 self-drafted via MTP rollback snapshot!
                const auto td0 = std::chrono::steady_clock::now();
                std::fill(cand.begin(), cand.end(), 0);
                cand[0] = anchor;
                cand[1] = first_draft;
                drafts[0] = first_draft;
                if (!fast_gpu_greedy) {
                    draft_dists[0] = first_draft_dist;
                }

                if (mtp_k > 1u) {
                    model_->mtp_save_rollback(seq_);
                    int32_t prev_d = first_draft;
                    for (uint32_t k = 1u; k < mtp_k; ++k) {
                        int32_t nd = -1;
                        model_->mtp_step(seq_, prev_d, nd, /*use_backbone_x39=*/false, nullptr);
                        if (!fast_gpu_greedy) {
                            rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                                      uint64_t(Qwen4Dims::kVocab) * sizeof(uint16_t));
                            std::span<const uint16_t> lspan(host_logits_bf16_.as<uint16_t>(), Qwen4Dims::kVocab);
                            auto qk = sample_sparse_draft_bf16(lspan, sp, base_pos + k,
                                                               SparseDraftDist::kDefaultTopM, seen_tokens);
                            nd = qk.sampled_token;
                            draft_dists[k] = qk;
                        }
                        cand[k + 1u] = nd;
                        drafts[k] = nd;
                        prev_d = nd;
                    }
                    model_->mtp_restore_rollback(seq_);
                }
                st.draft_ms += engine_detail::elapsed_ms(td0);

                // 2. Verify R_ver tokens on backbone
                const auto tv0 = std::chrono::steady_clock::now();
                const auto vtm = model_->verify_step(seq_, cand, ver_out, /*save_rollback=*/true, nullptr);
                st.verify_ms += engine_detail::elapsed_ms(tv0);
                st.verify_host_prep_ms += vtm.host_prep_ms;
                st.verify_backbone_ms  += vtm.backbone_ms;
                st.verify_head_ms      += vtm.head_ms;
                st.total_moe_bins      += vtm.total_moe_bins;

                // 3. Exact verification (fast GPU argmax OR lossless BF16 block verification!)
                uint32_t acc = 0u;
                int32_t bonus = -1;
                std::array<int32_t, 8> emitted{};
                uint32_t n_emit = 0u;

                if (fast_gpu_greedy) {
                    for (uint32_t k = 0u; k < mtp_k; ++k) {
                        if (ver_out[k] == drafts[k]) {
                            emitted[n_emit++] = drafts[k];
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    bonus = ver_out[acc];
                    emitted[n_emit++] = bonus;
                } else {
                    const auto ts0 = std::chrono::steady_clock::now();
                    rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                              uint64_t(R_ver) * Qwen4Dims::kVocab * sizeof(uint16_t));
                    auto vres = verify_speculative_block_bf16(
                        host_logits_bf16_.as<uint16_t>(),
                        R_ver,
                        Qwen4Dims::kVocab,
                        std::span<const int32_t>(drafts.data(), mtp_k),
                        sp,
                        base_pos,
                        seen_tokens,
                        std::span<const SparseDraftDist>(draft_dists.data(), draft_dists.size()));
                    st.sample_ms += engine_detail::elapsed_ms(ts0);
                    acc = static_cast<uint32_t>(vres.n_accepted);
                    bonus = vres.bonus_token;
                    for (int32_t tk : vres.emitted_tokens) emitted[n_emit++] = tk;
                }

                // 4. Sync MTP KV across all newly committed tokens [drafts[0..acc-1], bonus] BEFORE commit_verify!
                const auto tc0 = std::chrono::steady_clock::now();
                const uint32_t commit_len = acc + 1u;
                bool will_continue = (st.completion_tokens + n_emit < max_tokens);
                if (will_continue) {
                    for (uint32_t i = 0u; i < n_emit; ++i) {
                        if (is_stop(emitted[i])) { will_continue = false; break; }
                    }
                }
                if (will_continue && seq_.mtp_seq_len + commit_len <= seq_.kv_cap) {
                    mtp_sync.clear();
                    for (uint32_t k = 0u; k < acc; ++k) mtp_sync.push_back(drafts[k]);
                    mtp_sync.push_back(bonus);
                    model_->mtp_step_batch(seq_, mtp_sync, first_draft);
                    if (!fast_gpu_greedy) {
                        rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                                  uint64_t(Qwen4Dims::kVocab) * sizeof(uint16_t));
                        std::span<const uint16_t> lspan(host_logits_bf16_.as<uint16_t>(), Qwen4Dims::kVocab);
                        // Include newly accepted tokens in seen_tokens view for next draft
                        std::span<const int32_t> seen_view = seen_tokens;
                        if (track_seen) {
                            tmp_seen = seen_tokens;
                            for (uint32_t i = 0u; i < n_emit; ++i) tmp_seen.push_back(emitted[i]);
                            seen_view = tmp_seen;
                        }
                        first_draft_dist = sample_sparse_draft_bf16(
                            lspan, sp, base_pos + commit_len, SparseDraftDist::kDefaultTopM, seen_view);
                        first_draft = first_draft_dist.sampled_token;
                    }
                }

                // 5. Commit backbone state (anchor + acc accepted drafts)
                model_->commit_verify(seq_, commit_len);
                st.commit_ms += engine_detail::elapsed_ms(tc0);

                st.spec_steps++;
                st.spec_accepted += acc;
                st.spec_proposed += mtp_k;

                const double step_ms = engine_detail::elapsed_ms(tr0);
                if (!emit_tokens(std::span<const int32_t>(emitted.data(), n_emit), R_ver, step_ms)) break;
                anchor = bonus;
            }
        } else if (mode == SpecMode::DFLASH2) {
            constexpr uint32_t kR = DFlash2Dims::kBlockSize;    // 8
            constexpr uint32_t kD = DFlash2Dims::kDraftTokens;  // 7

            // Enable Tap-A hook pointing to d_df2_verify_tap_ [8, 10240] BF16 for verify_step!
            Qwen4DFlashHook ver_hook{};
            ver_hook.enabled = true;
            ver_hook.row_major_10240 = true;
            ver_hook.tap_dev_addr = d_df2_verify_tap_.addr();
            ver_hook.tap_max_tokens = kR;
            model_->set_dflash_hook(ver_hook);

            bool has_pending_ingest = false;
            int pending_ingest_pos  = 0;
            int pending_ingest_n    = 0;

            std::vector<int32_t> cand(kR, 0);
            std::vector<int32_t> ver_out;
            ver_out.reserve(kR);
            std::array<int32_t, kD> draft_7{};
            std::array<SparseDraftDist, kD> draft_dists_7{};

            while (!finished && seq_.seq_len < seq_.kv_cap) {
                if (should_cancel) {
                    const auto tca = std::chrono::steady_clock::now();
                    const bool c = should_cancel();
                    st.emit_ms += engine_detail::elapsed_ms(tca);
                    if (c) {
                        st.finish_reason = FINISH_CANCELLED;
                        finished = true;
                        break;
                    }
                }
                // Near kv_cap boundary: gracefully drop to R=1 decode without DFlash2
                if (seq_.seq_len + kR > seq_.kv_cap) {
                    disable_dflash_hook();
                    const auto tr0 = std::chrono::steady_clock::now();
                    int32_t nxt = -1;
                    const auto vtm = model_->decode_step(seq_, anchor, nxt, nullptr);
                    st.verify_ms += engine_detail::elapsed_ms(tr0);
                    st.verify_host_prep_ms += vtm.host_prep_ms;
                    st.verify_backbone_ms  += vtm.backbone_ms;
                    st.verify_head_ms      += vtm.head_ms;
                    st.total_moe_bins      += vtm.total_moe_bins;
                    if (!fast_gpu_greedy) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        nxt = sample_single_from_device_logits(sp, seq_.seq_len, seen_tokens);
                        st.sample_ms += engine_detail::elapsed_ms(ts0);
                    }
                    st.spec_steps++;
                    std::array<int32_t, 1> t1 = {nxt};
                    if (!emit_tokens(t1, 1u, engine_detail::elapsed_ms(tr0))) break;
                    anchor = nxt;
                    continue;
                }

                const auto tr0 = std::chrono::steady_clock::now();
                const uint32_t cur_L    = seq_.seq_len;
                const uint32_t base_pos = cur_L + 1u;  // position of draft_7[0]

                // 1. Draft 7 tokens (Round 0: draft_block; Round >= 1: fused single-run_chain ingest_and_draft!)
                const auto td0 = std::chrono::steady_clock::now();
                DFlash2DraftStats df2_st{};
                if (!has_pending_ingest) {
                    df2_->draft_block(anchor, static_cast<int>(cur_L), draft_7.data(), 0.0f, 1.0f, nullptr, &df2_st);
                } else {
                    df2_->ingest_and_draft(d_df2_verify_tap_.addr(),
                                           pending_ingest_pos,
                                           pending_ingest_n,
                                           anchor,
                                           draft_7.data(),
                                           0.0f,
                                           1.0f,
                                           nullptr,
                                           &df2_st);
                }
                st.df2_device_ms   += df2_st.device_ms;
                st.df2_download_ms += df2_st.download_us * 1e-3;
                st.df2_selector_ms += df2_st.selector_us * 1e-3;
                if (!fast_gpu_greedy) {
                    // ~5 us exact CPU candidate_selector walk producing normalized SparseDraftDist[7] for lossless T>0!
                    df2_sample_sparse_block(anchor, sp, base_pos, seen_tokens, draft_7, draft_dists_7);
                }
                st.draft_ms += engine_detail::elapsed_ms(td0);

                // 2. Verify R=8 [anchor, draft_7[0..6]] on backbone (captures Tap-A H_cat[8, 10240]!)
                cand[0] = anchor;
                for (uint32_t j = 0u; j < kD; ++j) cand[j + 1u] = draft_7[j];

                const auto tv0 = std::chrono::steady_clock::now();
                const auto vtm = model_->verify_step(seq_, cand, ver_out, /*save_rollback=*/true, nullptr);
                st.verify_ms += engine_detail::elapsed_ms(tv0);
                st.verify_host_prep_ms += vtm.host_prep_ms;
                st.verify_backbone_ms  += vtm.backbone_ms;
                st.verify_head_ms      += vtm.head_ms;
                st.total_moe_bins      += vtm.total_moe_bins;

                // 3. Exact block verification (fast GPU argmax OR lossless BF16 + SparseDraftDist top-16!)
                uint32_t acc = 0u;
                int32_t bonus = -1;
                std::array<int32_t, kR> emitted{};
                uint32_t n_emit = 0u;

                if (fast_gpu_greedy) {
                    for (uint32_t j = 0u; j < kD; ++j) {
                        if (ver_out[j] == draft_7[j]) {
                            emitted[n_emit++] = draft_7[j];
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    bonus = ver_out[acc];
                    emitted[n_emit++] = bonus;
                } else {
                    const auto ts0 = std::chrono::steady_clock::now();
                    rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                              uint64_t(kR) * Qwen4Dims::kVocab * sizeof(uint16_t));
                    auto vres = verify_speculative_block_bf16(
                        host_logits_bf16_.as<uint16_t>(),
                        kR,
                        Qwen4Dims::kVocab,
                        std::span<const int32_t>(draft_7.data(), kD),
                        sp,
                        base_pos,
                        seen_tokens,
                        std::span<const SparseDraftDist>(draft_dists_7.data(), kD));
                    st.sample_ms += engine_detail::elapsed_ms(ts0);
                    acc = static_cast<uint32_t>(vres.n_accepted);
                    bonus = vres.bonus_token;
                    for (int32_t tk : vres.emitted_tokens) emitted[n_emit++] = tk;
                }

                // 4. Commit (1 + acc) tokens on backbone (d_df2_verify_tap_ remains intact for next ingest_and_draft!)
                const auto tc0 = std::chrono::steady_clock::now();
                const uint32_t commit_len = 1u + acc;
                model_->commit_verify(seq_, commit_len);
                st.commit_ms += engine_detail::elapsed_ms(tc0);

                pending_ingest_pos = static_cast<int>(cur_L);
                pending_ingest_n   = static_cast<int>(commit_len);
                has_pending_ingest = true;

                st.spec_steps++;
                st.spec_accepted += acc;
                st.spec_proposed += kD;

                const double step_ms = engine_detail::elapsed_ms(tr0);
                if (!emit_tokens(std::span<const int32_t>(emitted.data(), n_emit), kR, step_ms)) break;
                anchor = bonus;
            }

            disable_dflash_hook();
        }

        st.decode_ms = engine_detail::elapsed_ms(t_dec0);
        st.overhead_ms = std::max(0.0, st.decode_ms - st.draft_ms - st.verify_ms - st.commit_ms - st.sample_ms - st.emit_ms);
        st.total_ms  = engine_detail::elapsed_ms(t_total0);
        st.mean_accept_len = (st.spec_steps > 0u)
            ? (1.0 + double(st.spec_accepted) / double(st.spec_steps))
            : 1.0;
        return st;
    }

private:
    struct PrefixCheckpoint {
        uint64_t hash = 0ull;
        uint32_t seq_len = 0u;
        uint64_t lru_tick = 0ull;
        uint64_t total_bytes = 0ull;
        std::vector<int32_t> tokens;

        std::vector<uint8_t> blob;
        std::array<uint8_t, Qwen4SeqState::kNumFullAttnSlots> k_tail_cur{};
        qwen4_bf16::PleSeqState ple_host{};

        bool has_df2 = false;
        uint32_t df2_ctx_start = 0u;
        uint32_t df2_ctx_len = 0u;

        bool has_mtp = false;
        uint32_t mtp_seq_len = 0u;
    };

    Qwen4EngineConfig cfg_;
    ModuleFileLock mod_lock_;
    std::unique_ptr<ep4_direct::DeviceSession> sess_;
    std::unique_ptr<ep4_direct::DirectRuntime> rt_;
    std::unique_ptr<Qwen4Model> model_;
    Qwen4SeqState seq_;
    Qwen4PagedKvPool paged_pool_;
    std::array<bool, Qwen4PagedKvPool::kMaxSlotsLimit> slot_dirty_{};

    uint64_t lm_head_hbm_ = 0ull;
    uint64_t logits_hbm_  = 0ull;
    ep4_direct::HostMem host_logits_bf16_;

    bool df2_ready_ = false;
    std::unique_ptr<DFlash2Drafter> df2_;
    std::unique_ptr<ep4_direct::Ep4wLoader> df2_cb_pack_;
    const uint16_t* df2_pred_cb_ = nullptr;
    const uint16_t* df2_succ_cb_ = nullptr;
    ep4_direct::DeviceMem d_df2_prefill_tap_;
    ep4_direct::DeviceMem d_df2_verify_tap_;

    std::vector<PrefixCheckpoint> prefix_cache_;
    uint64_t prefix_cache_bytes_ = 0ull;
    uint64_t lru_counter_ = 0ull;

    // Startup sanity check: confirm lm_head_hbm_ matches exact bytes of "lm_head" in qwen4_bf16.ep4w!
    void verify_lm_head_abi_match() {
        ep4_direct::Ep4wLoader pack(cfg_.model_cfg.pack_path, /*sequential_hint=*/false);
        const void* expected = pack.host_ptr("lm_head");
        if (!expected) {
            throw std::runtime_error("Qwen4Engine: missing 'lm_head' in " + cfg_.model_cfg.pack_path);
        }
        std::array<uint8_t, 64> actual{};
        rt_->download_sync(lm_head_hbm_, actual.data(), actual.size());
        if (std::memcmp(actual.data(), expected, actual.size()) != 0) {
            throw std::runtime_error(
                "Qwen4Engine: ABI mismatch — lm_head_hbm_ device bytes do not match ep4w 'lm_head'! "
                "Rebuild build_serve against the current libqwen4_model.a / qwen4_model.hpp.");
        }
    }

    // ~5 us CPU candidate_selector walk computing exact normalized SparseDraftDist[7] over top-16
    // for mathematically lossless (TV == 0.0) DFlash2 speculative sampling at T > 0 or with penalties!
    void df2_sample_sparse_block(int32_t anchor_tok,
                                 const SamplingParams& params,
                                 uint64_t base_pos,
                                 std::span<const int32_t> seen_tokens,
                                 std::array<int32_t, DFlash2Dims::kDraftTokens>& out_draft_7,
                                 std::array<SparseDraftDist, DFlash2Dims::kDraftTokens>& out_dists_7) const {
        df2_sample_sparse_block_from(anchor_tok, DFlash2Dims::kDraftTokens,
                                     df2_->host_top16_vals(), df2_->host_top16_idx(), df2_->host_z_proj(),
                                     params, base_pos, seen_tokens,
                                     out_draft_7.data(), out_dists_7.data());
    }

    // ---- Prefix Cache Implementation ----

    // Detect system-prompt / prior-turn end boundary (`<|im_end|>\n`) before the final user turn!
    // Note: Qwen4's chat encoder prepends a short `<|im_start|>system\nReasoning effort...<|im_end|>\n`
    // block (~13 tokens) before the actual system prompt, so we take the second-to-last `<|im_end|>\n`
    // (closing the system prompt or prior multi-turn assistant message right before the final user turn).
    uint32_t find_system_prompt_boundary(const std::vector<int32_t>& prompt_ids, uint32_t cached_len) const noexcept {
        const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
        if (T <= cfg_.prefix_cache_min_tokens + 1u) return 0u;
        uint32_t prev_end = 0u;
        uint32_t last_end = 0u;
        for (uint32_t i = 0u; i < T; ++i) {
            if (prompt_ids[i] == kTokImEnd) {
                uint32_t end_pos = i + 1u;
                if (end_pos < T && prompt_ids[end_pos] == kTokNewline) {
                    ++end_pos;
                }
                prev_end = last_end;
                last_end = end_pos;
            }
        }
        // Only split & checkpoint when there is >= max(256, prefix_cache_min_tokens) NEW tokens
        // before the final user turn (never split on tiny 13-token Reasoning-effort headers!).
        const uint32_t min_delta = std::max<uint32_t>(256u, cfg_.prefix_cache_min_tokens);
        if (prev_end >= cached_len + min_delta &&
            prev_end >= min_delta &&
            prev_end < T &&
            prev_end <= cfg_.prefix_cache_max_tokens) {
            return prev_end;
        }
        return 0u;
    }

    const PrefixCheckpoint* find_best_prefix(const std::vector<int32_t>& prompt_ids, SpecMode mode) {
        const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
        PrefixCheckpoint* best = nullptr;
        for (auto& cp : prefix_cache_) {
            if (cp.seq_len == 0u || cp.seq_len >= T) continue;  // Leave >= 1 token to produce fresh logits!
            if (best != nullptr && cp.seq_len <= best->seq_len) continue;
            if (mode == SpecMode::MTP && !cp.has_mtp) continue;
            if (mode == SpecMode::DFLASH2 && (T - cp.seq_len) < DFlash2Dims::kSlidingWin && !cp.has_df2) {
                continue;
            }
            if (std::equal(cp.tokens.begin(), cp.tokens.end(), prompt_ids.begin())) {
                best = &cp;
            }
        }
        if (best != nullptr) {
            best->lru_tick = ++lru_counter_;
        }
        return best;
    }

    void save_checkpoint(std::span<const int32_t> prefix_tokens, bool save_df2, bool save_mtp, double* out_save_ms = nullptr) {
        const auto t_sv0 = std::chrono::steady_clock::now();
        const uint32_t P = static_cast<uint32_t>(prefix_tokens.size());
        if (P < cfg_.prefix_cache_min_tokens || P > cfg_.prefix_cache_max_tokens || P != seq_.seq_len) return;
        if (save_mtp && seq_.mtp_seq_len != P) save_mtp = false;
        if (save_df2 && !df2_ready_) save_df2 = false;

        const uint64_t h = engine_detail::hash_token_prefix(prefix_tokens);
        // Check if an equally capable or better checkpoint already exists for this exact prefix
        for (auto& cp : prefix_cache_) {
            if (cp.seq_len == P && cp.hash == h &&
                std::equal(cp.tokens.begin(), cp.tokens.end(), prefix_tokens.begin())) {
                if ((!save_df2 || cp.has_df2) && (!save_mtp || cp.has_mtp)) {
                    cp.lru_tick = ++lru_counter_;
                    return;
                }
                // Upgrade existing checkpoint in-place by removing old entry first
                prefix_cache_bytes_ -= cp.total_bytes;
                cp = std::move(prefix_cache_.back());
                prefix_cache_.pop_back();
                break;
            }
        }

        PrefixCheckpoint cp{};
        cp.hash       = h;
        cp.seq_len    = P;
        cp.lru_tick   = ++lru_counter_;
        cp.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
        cp.k_tail_cur = seq_.k_tail_cur;
        cp.ple_host   = seq_.ple_host;
        cp.has_df2    = save_df2;
        cp.has_mtp    = save_mtp;
        cp.mtp_seq_len = save_mtp ? seq_.mtp_seq_len : 0u;

        // Compute exact blob size
        const uint64_t kv_row_bytes   = uint64_t(P) * Qwen4Dims::kAttnD * 2ull;
        const uint64_t kcomp_bytes    = uint64_t(P / 4u) * Qwen4Dims::kQsaD * 2ull;
        constexpr uint64_t ktail_bytes = 3ull * Qwen4Dims::kQsaD * 2ull;
        constexpr uint64_t gdn_s_bytes = uint64_t(Qwen4Dims::kGdnHv) * Qwen4Dims::kGdnDk * Qwen4Dims::kGdnDv * 4ull;
        constexpr uint64_t gdn_c_bytes = 3ull * Qwen4Dims::kGdnQkvDim * 2ull;
        constexpr uint64_t ple_c_bytes = uint64_t(Qwen4Dims::kPleConvHist) * Qwen4Dims::kHcH * 2ull;
        constexpr uint64_t hc_1_bytes  = uint64_t(Qwen4Dims::kHcH) * 2ull;

        const uint32_t n_fa_slots = save_mtp ? Qwen4SeqState::kNumFullAttnSlots : Qwen4Dims::kNumFullAttnLayers;
        uint64_t total_b = uint64_t(n_fa_slots) * (4ull * kv_row_bytes + kcomp_bytes + ktail_bytes)
                         + uint64_t(Qwen4Dims::kNumGdnLayers) * (gdn_s_bytes + gdn_c_bytes)
                         + ple_c_bytes;
        if (save_mtp) {
            total_b += 2ull * hc_1_bytes;  // mtp_mh + last_x39[0]
        }

        uint32_t df2_len = 0u;
        uint32_t df2_start = 0u;
        if (save_df2) {
            df2_len = std::min<uint32_t>(P, DFlash2Dims::kSlidingWin);
            df2_start = P - df2_len;
            cp.df2_ctx_start = df2_start;
            cp.df2_ctx_len   = df2_len;
            total_b += uint64_t(DFlash2Dims::kNumLayers) * 4ull * uint64_t(df2_len) * DFlash2Dims::kHeadDim * 2ull;
        }

        if (total_b > cfg_.prefix_cache_max_bytes) return;

        // Evict LRU entries until new snapshot fits within host RAM budget
        while (!prefix_cache_.empty() && prefix_cache_bytes_ + total_b > cfg_.prefix_cache_max_bytes) {
            auto victim = std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                           [](const PrefixCheckpoint& a, const PrefixCheckpoint& b) noexcept {
                                               return a.lru_tick < b.lru_tick;
                                           });
            prefix_cache_bytes_ -= victim->total_bytes;
            prefix_cache_.erase(victim);
        }

        cp.blob.resize(total_b);
        cp.total_bytes = total_b;

        std::vector<ep4_direct::DirectRuntime::DownloadSpan> ops;
        ops.reserve(256u);
        uint8_t* dst = cp.blob.data();
        auto add_dl = [&](uint64_t dev_addr, uint64_t bytes) {
            if (bytes == 0ull) return;
            ops.push_back({dev_addr, dst, bytes});
            dst += bytes;
        };

        const uint64_t kv_head_stride = uint64_t(seq_.kv_cap) * Qwen4Dims::kAttnD * 2ull;
        for (uint32_t fa = 0u; fa < n_fa_slots; ++fa) {
            add_dl(seq_.k_cache[fa],                  kv_row_bytes);
            add_dl(seq_.k_cache[fa] + kv_head_stride, kv_row_bytes);
            add_dl(seq_.v_cache[fa],                  kv_row_bytes);
            add_dl(seq_.v_cache[fa] + kv_head_stride, kv_row_bytes);
            add_dl(seq_.k_comp[fa],                   kcomp_bytes);
            add_dl(seq_.k_tail[fa][seq_.k_tail_cur[fa]], ktail_bytes);
        }
        for (uint32_t gi = 0u; gi < Qwen4Dims::kNumGdnLayers; ++gi) {
            add_dl(seq_.gdn_state[gi], gdn_s_bytes);
            add_dl(seq_.gdn_conv[gi],  gdn_c_bytes);
        }
        add_dl(seq_.ple_conv, ple_c_bytes);
        if (save_mtp) {
            add_dl(seq_.mtp_mh,   hc_1_bytes);
            add_dl(seq_.last_x39, hc_1_bytes);
        }
        if (save_df2 && df2_len > 0u) {
            const uint32_t cap = df2_->kv_cap();
            const uint32_t s0  = df2_start & (cap - 1u);
            const uint32_t len1 = std::min<uint32_t>(df2_len, cap - s0);
            const uint32_t len2 = df2_len - len1;
            const uint64_t df2_hs = uint64_t(cap) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t b1 = uint64_t(len1) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t b2 = uint64_t(len2) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t off1 = uint64_t(s0) * DFlash2Dims::kHeadDim * 2ull;
            for (int l = 0; l < int(DFlash2Dims::kNumLayers); ++l) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint64_t kb = df2_->k_cache_addr(l) + uint64_t(h) * df2_hs;
                    const uint64_t vb = df2_->v_cache_addr(l) + uint64_t(h) * df2_hs;
                    add_dl(kb + off1, b1);
                    if (b2) add_dl(kb, b2);
                    add_dl(vb + off1, b1);
                    if (b2) add_dl(vb, b2);
                }
            }
        }

        rt_->download_batch_stream_sync(ops);
        prefix_cache_bytes_ += cp.total_bytes;
        prefix_cache_.push_back(std::move(cp));
        if (out_save_ms) *out_save_ms += engine_detail::elapsed_ms(t_sv0);
    }

    void restore_checkpoint(const PrefixCheckpoint& cp, SpecMode mode) {
        const uint32_t P = cp.seq_len;
        // Defensive lazy-commit guard: if a previous speculative decode happened to end at the exact
        // same (seq_len, ple_host, k_tail_cur) as `cp`, clear any stale lazy GDN v2 pending_a first!
        if (seq_.seq_len == P &&
            std::memcmp(&seq_.ple_host, &cp.ple_host, sizeof(cp.ple_host)) == 0 &&
            seq_.k_tail_cur == cp.k_tail_cur) {
            model_->reset_seq(seq_);
        }
        const uint64_t kv_row_bytes    = uint64_t(P) * Qwen4Dims::kAttnD * 2ull;
        const uint64_t kcomp_bytes     = uint64_t(P / 4u) * Qwen4Dims::kQsaD * 2ull;
        constexpr uint64_t ktail_bytes = 3ull * Qwen4Dims::kQsaD * 2ull;
        constexpr uint64_t gdn_s_bytes = uint64_t(Qwen4Dims::kGdnHv) * Qwen4Dims::kGdnDk * Qwen4Dims::kGdnDv * 4ull;
        constexpr uint64_t gdn_c_bytes = 3ull * Qwen4Dims::kGdnQkvDim * 2ull;
        constexpr uint64_t ple_c_bytes = uint64_t(Qwen4Dims::kPleConvHist) * Qwen4Dims::kHcH * 2ull;
        constexpr uint64_t hc_1_bytes  = uint64_t(Qwen4Dims::kHcH) * 2ull;

        const uint32_t n_fa_slots = cp.has_mtp ? Qwen4SeqState::kNumFullAttnSlots : Qwen4Dims::kNumFullAttnLayers;
        std::vector<ep4_direct::DirectRuntime::UploadSpan> ops;
        ops.reserve(256u);
        const uint8_t* src = cp.blob.data();
        auto add_ul = [&](uint64_t dev_addr, uint64_t bytes, bool upload) {
            if (bytes == 0ull) return;
            if (upload) ops.push_back({src, dev_addr, bytes});
            src += bytes;
        };

        const uint64_t kv_head_stride = uint64_t(seq_.kv_cap) * Qwen4Dims::kAttnD * 2ull;
        for (uint32_t fa = 0u; fa < n_fa_slots; ++fa) {
            const bool ul = (fa < Qwen4Dims::kNumFullAttnLayers) || (mode == SpecMode::MTP && cp.has_mtp);
            add_ul(seq_.k_cache[fa],                  kv_row_bytes, ul);
            add_ul(seq_.k_cache[fa] + kv_head_stride, kv_row_bytes, ul);
            add_ul(seq_.v_cache[fa],                  kv_row_bytes, ul);
            add_ul(seq_.v_cache[fa] + kv_head_stride, kv_row_bytes, ul);
            add_ul(seq_.k_comp[fa],                   kcomp_bytes,  ul);
            add_ul(seq_.k_tail[fa][cp.k_tail_cur[fa]], ktail_bytes, ul);
        }
        for (uint32_t gi = 0u; gi < Qwen4Dims::kNumGdnLayers; ++gi) {
            add_ul(seq_.gdn_state[gi], gdn_s_bytes, true);
            add_ul(seq_.gdn_conv[gi],  gdn_c_bytes, true);
        }
        add_ul(seq_.ple_conv, ple_c_bytes, true);
        if (cp.has_mtp) {
            const bool ul_mtp = (mode == SpecMode::MTP);
            add_ul(seq_.mtp_mh,   hc_1_bytes, ul_mtp);
            add_ul(seq_.last_x39, hc_1_bytes, ul_mtp);
        }
        if (cp.has_df2 && cp.df2_ctx_len > 0u) {
            const bool ul_df2 = (mode == SpecMode::DFLASH2 && df2_ready_);
            const uint32_t cap  = df2_ready_ ? df2_->kv_cap() : 4096u;
            const uint32_t s0   = cp.df2_ctx_start & (cap - 1u);
            const uint32_t len1 = std::min<uint32_t>(cp.df2_ctx_len, cap - s0);
            const uint32_t len2 = cp.df2_ctx_len - len1;
            const uint64_t df2_hs = uint64_t(cap) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t b1   = uint64_t(len1) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t b2   = uint64_t(len2) * DFlash2Dims::kHeadDim * 2ull;
            const uint64_t off1 = uint64_t(s0) * DFlash2Dims::kHeadDim * 2ull;
            for (int l = 0; l < int(DFlash2Dims::kNumLayers); ++l) {
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint64_t kb = ul_df2 ? (df2_->k_cache_addr(l) + uint64_t(h) * df2_hs) : 0ull;
                    const uint64_t vb = ul_df2 ? (df2_->v_cache_addr(l) + uint64_t(h) * df2_hs) : 0ull;
                    add_ul(kb + off1, b1, ul_df2);
                    if (b2) add_ul(kb, b2, ul_df2);
                    add_ul(vb + off1, b1, ul_df2);
                    if (b2) add_ul(vb, b2, ul_df2);
                }
            }
        }

        rt_->upload_batch_stream_sync(ops);

        seq_.seq_len         = P;
        seq_.mtp_seq_len     = (mode == SpecMode::MTP && cp.has_mtp) ? cp.mtp_seq_len : 0u;
        seq_.k_tail_cur      = cp.k_tail_cur;
        seq_.ple_host        = cp.ple_host;
        seq_.ple_host_bak    = cp.ple_host;
        seq_.verify_pending_r = 0u;
        seq_.verify_tok_ids.clear();
        if (df2_ready_) df2_->reset();
    }

    // ---- Mode-Specific Prefill Helpers ----

    // Zero-split single-pass prefill for slice [start .. end-1]: uses Qwen4DFlashHook::tap_start_token
    // to capture ONLY the trailing `min(len, 2048)` Tap-A hidden states directly into d_df2_prefill_tap_[0..ingest_n-1]
    // in ONE `model_->prefill(...)` call (zero extra DMA for earlier tokens, 40 MiB HBM tap buffer!).
    void prefill_slice_for_dflash2(const std::vector<int32_t>& prompt_ids,
                                   uint32_t start,
                                   uint32_t end,
                                   int32_t& out_next_tok,
                                   GenerateStats& st) {
        const uint32_t len = end - start;
        if (len == 0u) return;

        const uint32_t ingest_n = std::min<uint32_t>(len, DFlash2Dims::kSlidingWin);
        const uint32_t tap_rel  = len - ingest_n;

        Qwen4DFlashHook pf_hook{};
        pf_hook.enabled         = true;
        pf_hook.row_major_10240 = true;
        pf_hook.tap_dev_addr    = d_df2_prefill_tap_.addr();
        pf_hook.tap_start_token = tap_rel;
        pf_hook.tap_max_tokens  = ingest_n;
        model_->set_dflash_hook(pf_hook);

        if (start == 0u && end == prompt_ids.size()) {
            model_->prefill(seq_, prompt_ids, out_next_tok, nullptr, false);
        } else {
            std::vector<int32_t> slice(prompt_ids.begin() + start, prompt_ids.begin() + end);
            model_->prefill(seq_, slice, out_next_tok, nullptr, false);
        }
        disable_dflash_hook();

        st.df2_prefill_ingest_ms += df2_->ingest_context(
            d_df2_prefill_tap_.addr(),
            static_cast<int>(start + tap_rel),
            static_cast<int>(ingest_n));
    }

    void prefill_for_dflash2(const std::vector<int32_t>& prompt_ids,
                             uint32_t cached_len,
                             bool /*restored_df2*/,
                             bool use_cache,
                             int32_t& out_first_tok,
                             GenerateStats& st) {
        const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
        uint32_t cur = cached_len;

        if (use_cache) {
            const uint32_t sys_end = find_system_prompt_boundary(prompt_ids, cached_len);
            if (sys_end > cur) {
                int32_t dummy = -1;
                prefill_slice_for_dflash2(prompt_ids, cur, sys_end, dummy, st);
                save_checkpoint(std::span<const int32_t>(prompt_ids.data(), sys_end),
                                /*save_df2=*/true, /*save_mtp=*/false, &st.cache_save_ms);
                cur = sys_end;
            }
        }

        prefill_slice_for_dflash2(prompt_ids, cur, T, out_first_tok, st);
    }

    void prefill_for_none(const std::vector<int32_t>& prompt_ids,
                          uint32_t cached_len,
                          bool use_cache,
                          int32_t& out_first_tok,
                          GenerateStats& st) {
        uint32_t cur = cached_len;

        if (use_cache) {
            const uint32_t sys_end = find_system_prompt_boundary(prompt_ids, cached_len);
            if (sys_end > cur) {
                std::vector<int32_t> sys_chunk(prompt_ids.begin() + cur, prompt_ids.begin() + sys_end);
                int32_t dummy = -1;
                model_->prefill(seq_, sys_chunk, dummy, nullptr, false);
                save_checkpoint(std::span<const int32_t>(prompt_ids.data(), sys_end),
                                /*save_df2=*/false, /*save_mtp=*/false, &st.cache_save_ms);
                cur = sys_end;
            }
        }

        std::vector<int32_t> suffix(prompt_ids.begin() + cur, prompt_ids.end());
        model_->prefill(seq_, suffix, out_first_tok, nullptr, false);
    }

    // Chunked <= 512 backbone + MTP prefill (handles arbitrary T > 512 cleanly without overflowing d_pf_x39_all_!)
    void prefill_for_mtp(const std::vector<int32_t>& prompt_ids,
                         uint32_t cached_len,
                         bool /*restored_mtp*/,
                         bool use_cache,
                         const SamplingParams& sp,
                         bool fast_gpu_greedy,
                         std::span<const int32_t> seen_tokens,
                         int32_t& out_first_tok,
                         int32_t& out_first_draft,
                         SparseDraftDist& out_first_draft_dist,
                         GenerateStats& st) {
        const uint32_t T = static_cast<uint32_t>(prompt_ids.size());
        uint32_t cur = cached_len;
        const uint32_t sys_end = use_cache ? find_system_prompt_boundary(prompt_ids, cached_len) : 0u;

        auto run_mtp_range = [&](uint32_t rng_start, uint32_t rng_end, bool is_final_range) {
            uint32_t pos = rng_start;
            while (pos < rng_end) {
                const uint32_t clen = std::min<uint32_t>(512u, rng_end - pos);
                const bool is_last_chunk = is_final_range && (pos + clen == rng_end);
                std::vector<int32_t> chunk(prompt_ids.begin() + pos, prompt_ids.begin() + pos + clen);

                int32_t chunk_next = -1;
                model_->prefill(seq_, chunk, chunk_next, nullptr, /*save_all_x39_for_mtp=*/true);

                if (is_last_chunk) {
                    if (!fast_gpu_greedy) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        chunk_next = sample_single_from_device_logits(sp, T, seen_tokens);
                        st.sample_ms += engine_detail::elapsed_ms(ts0);
                    }
                    out_first_tok = chunk_next;
                }

                std::vector<int32_t> mtp_next(clen);
                for (uint32_t i = 0u; i + 1u < clen; ++i) {
                    mtp_next[i] = prompt_ids[pos + i + 1u];
                }
                if (pos + clen < T) {
                    mtp_next[clen - 1u] = prompt_ids[pos + clen];
                } else {
                    mtp_next[clen - 1u] = out_first_tok;
                }

                int32_t draft_tok = -1;
                model_->mtp_prefill(seq_, mtp_next, draft_tok, nullptr);
                if (is_last_chunk) {
                    out_first_draft = draft_tok;
                    if (!fast_gpu_greedy) {
                        const auto ts0 = std::chrono::steady_clock::now();
                        rt_->download_pinned_sync(logits_hbm_, host_logits_bf16_,
                                                  uint64_t(Qwen4Dims::kVocab) * sizeof(uint16_t));
                        std::span<const uint16_t> lspan(host_logits_bf16_.as<uint16_t>(), Qwen4Dims::kVocab);
                        std::vector<int32_t> tmp_seen;
                        std::span<const int32_t> seen_view = seen_tokens;
                        if (sp.has_penalties()) {
                            tmp_seen.assign(seen_tokens.begin(), seen_tokens.end());
                            tmp_seen.push_back(out_first_tok);
                            seen_view = tmp_seen;
                        }
                        out_first_draft_dist = sample_sparse_draft_bf16(
                            lspan, sp, uint64_t(T) + 1ull, SparseDraftDist::kDefaultTopM, seen_view);
                        out_first_draft = out_first_draft_dist.sampled_token;
                        st.sample_ms += engine_detail::elapsed_ms(ts0);
                    }
                }
                pos += clen;
            }
        };

        if (sys_end > cur) {
            run_mtp_range(cur, sys_end, /*is_final_range=*/false);
            save_checkpoint(std::span<const int32_t>(prompt_ids.data(), sys_end),
                            /*save_df2=*/false, /*save_mtp=*/true, &st.cache_save_ms);
            cur = sys_end;
        }
        run_mtp_range(cur, T, /*is_final_range=*/true);
    }
};

}  // namespace qwen4_direct
