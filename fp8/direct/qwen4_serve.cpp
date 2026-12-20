// SPDX-License-Identifier: Apache-2.0
// Production 1-GPU Direct-SCAL Continuous-Batching Streaming Server Daemon (`qwen4_serve`)
// for Qwen4-35B-A3B-FP8 (40-Layer GDN+QSA+Host-RAM PLE + MTP + DFlash2).
//
// Architecture:
//   - Binary Unix-domain socket framing protocol matching `qwen4_proto.hpp` (magic "QW41") and
//     `qwen4/gateway/qwen4_gateway.py` (PyTorch-free FastAPI OpenAI HTTP/SSE gateway).
//   - 2-thread zero-stall design:
//       * Network I/O Thread (`poll()`): accepts concurrent connections, answers `MSG_PING -> MSG_PONG`
//         instantly (< 0.1 ms even during long GPU prefills!), enqueues `MSG_GENERATE`, detects `MSG_CANCEL`
//         or client disconnect mid-stream immediately, and handles `MSG_SHUTDOWN`.
//       * Main GPU Scheduler Thread (pinned to card's NUMA node): owns `Qwen4ModelEngine` and schedules
//         up to `max_slots` concurrent active requests with round-robin streaming speculative decode rounds!
//   - Speculative Modes:
//       * `dflash2` (default): ALL concurrent slots (`1..16`) own isolated per-slot 10 MiB SWA-2048 DFlash2
//         KV caches and run true continuous-batching multi-slot target decode (`B=2..16`, `T_slot in {1,4,8}`)!
//       * `mtp`: All concurrent slots use isolated per-slot `mtp.layers.0` (K=1..5).
//       * `none`: Non-speculative batched `T_slot=1` target decode across up to 16 concurrent slots.
//   - Dynamic Binary-Buddy 2M-Token HBM QSA KV Pool:
//       * Shares a 2,097,152-token (46.25 GiB) HBM buddy arena across up to 16 slots (64K..1M per slot live!).
//   - Multi-Turn In-HBM Warm Slot Prefix Reuse:
//       * Keeps completed slots warm in HBM (LRU eviction) so multi-turn chat extensions prefill ONLY
//         the new delta tokens (< 20-50 ms repeat-prefix TTFT) with 100% exact GDN+PLE+QSA+MTP/DFlash2 state!
//   - Pure-CPU deterministic `--mock` backend (and optional `-DQWEN4_SERVE_MOCK_ONLY` build mode)
//     enables full protocol/gateway/cancel/concurrency verification without touching any Gaudi2 card.

#ifndef QWEN4_SERVE_MOCK_ONLY
#include "qwen4_model.hpp"
#else
#include "qwen4_dims.hpp"
#include "qwen4_kv_store.hpp"
#include "qwen4_sampling.hpp"
#endif

#include "qwen4_proto.hpp"
#include "qwen4_serve_sched.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace qwen4_direct;

#ifdef QWEN4_SERVE_MOCK_ONLY
// Minimal mirror of `qwen4_model.hpp` public result/mode types for GPU-free mock builds
enum class SpecMode { None = 0, Mtp = 1, DFlash2 = 2 };

struct PrefillResult {
    int32_t next_token_argmax    = -1;
    float   next_token_max_logit = 0.0f;
    std::vector<uint16_t> last_logits_bf16;
    std::vector<uint16_t> final_multi_hidden_last;
    double  elapsed_ms           = 0.0;
    double  ple_cpu_ms           = 0.0;
    double  dflash_ctx_ms        = 0.0;
    bool    qsa_sparse_used      = false;
};

struct StepResult {
    int T = 0;
    std::vector<int32_t>  argmax_ids;
    std::vector<float>    max_logits;
    std::vector<uint16_t> logits_bf16;
    double elapsed_us = 0.0;
    double ple_cpu_us = 0.0;
    bool topk64_valid = false;
};

struct BatchDecodeSlotReq {
    int            slot_id             = 0;
    const int32_t* tokens              = nullptr;
    int            T                   = 1;
    bool           commit_all          = true;
    bool           capture_dflash_taps = false;
    bool           use_topk64          = false;
    SamplingParams sp{};
};

struct DFlash2DraftSampling {
    bool     enabled            = false;
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    int32_t  top_k              = 0;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    float    temp_scale         = 0.0f;
    uint64_t seed               = 0;
    uint64_t step_salt          = 0;
};

struct BatchDFlash2LaneReq {
    int                      slot_id       = 0;
    int                      lane_row_off  = 0;
    int                      n_accepted    = 0;
    int32_t                  anchor_token  = 0;
    uint32_t                 ctx_start_pos = UINT32_MAX;
    bool                     skip_draft    = false;
    DFlash2DraftSampling     sampling{};
    std::span<const int32_t> history_tokens{};
};

struct BatchMtpLaneReq {
    int                    slot_id        = 0;
    int                    lane_row_off   = 0;
    int                    n_accepted     = 1;
    std::array<int32_t, 8> shifted_tokens{};
    bool                   skip_draft     = false;
};

struct DFlash2BatchLaneOut {
    std::array<int32_t, 7>        draft_ids{};
    std::array<SparseProbDist, 7> draft_dists{};
    bool                          has_draft_dists = false;
};

struct SlotRestoreInfo {
    uint32_t pos                   = 0u;
    bool     restored_dflash2      = false;
    uint32_t dflash_ctx_len        = 0u;
    bool     restored_mtp          = false;
    uint32_t mtp_kv_pos            = 0u;
    int32_t  mtp_expected_next_tok = -1;
    bool     gdn_was_bf16          = false;
    uint64_t bytes_transferred     = 0ull;
    double   elapsed_ms            = 0.0;
};
#endif

std::atomic<bool> g_stop_signal{false};

void handle_signal(int) noexcept {
    g_stop_signal.store(true, std::memory_order_release);
}

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline double now_us() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline const char* spec_mode_str(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::None:    return "none";
        case SpecMode::Mtp:     return "mtp";
        case SpecMode::DFlash2: return "dflash2";
    }
    return "unknown";
}

// =============================================================================
// Server CLI Configuration
// =============================================================================

struct ServeConfig {
    std::string sock_path    = "/tmp/qwen4_fp8_serve.sock";
    int         module_id    = 0;
    std::string pack_path    = qwen4_direct::pack_path("qwen4_full.ep4w");
    std::string ple_bin      = qwen4_direct::pack_path("ple_ngram_fp8.bin");
    std::string ple_meta     = qwen4_direct::pack_path("ple_ngram_meta.json");
    std::string dflash2_pack = qwen4_direct::pack_path("qwen4_dflash2.ep4w");
    std::string scal_cfg     = qwen4_direct::fp8_path("runtime/scal-gaudi2-direct.json");
    SpecMode    spec_mode    = SpecMode::DFlash2;
    int         mtp_k        = 3;
    uint32_t    kv_cap       = 1048576u;
    int         max_slots    = 16;
    bool        dense_bf16   = false;  // false = fp8_core, true = bf16
    int         ple_threads  = 16;
    bool        prefix_cache = true;
    uint64_t    kv_ram_gb    = 64ull;
    std::string kv_ssd_dir   = "";
    uint64_t    kv_ssd_gb    = 0ull;
    uint32_t    kv_ckpt_step = 0u;
    bool        warmup       = true;
    bool        mock_mode    = false;
    bool        verbose      = true;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --sock <path>          Unix socket path (default: /tmp/qwen4_fp8_serve.sock)\n"
        "  --module-id <int>      Gaudi2 module_id in [0..7] (default: 0)\n"
        "  --pack <path>          Full 40L .ep4w pack (default: <packs>/qwen4_full.ep4w)\n"
        "  --ple-bin <path>       Host-RAM PLE FP8 bin (default: <packs>/ple_ngram_fp8.bin)\n"
        "  --ple-meta <path>      Host-RAM PLE meta json (default: <packs>/ple_ngram_meta.json)\n"
        "  --dflash2-pack <path>  DFlash2 .ep4w pack (default: <packs>/qwen4_dflash2.ep4w)\n"
        "  --spec <mode>          Speculative mode: dflash2 | mtp | none (default: dflash2)\n"
        "  --mtp-k <1..5>         MTP draft horizon K (default: 3)\n"
        "  --kv-cap <int>         Per-slot KV context capacity in [1024..1048576] (default: 1048576)\n"
        "  --max-slots <1..16>    Max concurrent slots (default: 16)\n"
        "  --dense-mode <mode>    Dense projection dtype: fp8_core | bf16 (default: fp8_core)\n"
        "  --ple-threads <int>    Host-RAM PLE worker threads (default: 16)\n"
        "  --kv-ram-gb <uint>     Tier-1 Host-RAM (/dev/shm MOVNTDQ) prefix KV cache GiB, 0=off (default: 64)\n"
        "  --kv-ssd-dir <path>    Tier-2 O_DIRECT NVMe SSD spill dir (default: disabled)\n"
        "  --kv-ssd-gb <uint>     Tier-2 O_DIRECT NVMe SSD spill cap GiB, 0=off (default: 0)\n"
        "  --kv-ckpt-step <uint>  Mid-prefill checkpoint interval in tokens, 0=off (default: 0)\n"
        "  --no-prefix-cache      Disable warm in-HBM & tiered RAM/SSD multi-turn prefix reuse\n"
        "  --no-warmup            Skip startup DirectPlan pre-compilation warmup\n"
        "  --mock                 Use pure-CPU deterministic mock backend (no Gaudi2 card touched)\n"
        "  --quiet                Reduce startup/request logs\n"
        "  --help                 Show this help\n",
        prog);
}

bool parse_args(int argc, char** argv, ServeConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value for ") + flag);
            }
            return argv[++i];
        };
        if (a == "--sock") {
            cfg.sock_path = need_val("--sock");
        } else if (a == "--module-id") {
            cfg.module_id = std::stoi(need_val("--module-id"));
        } else if (a == "--pack") {
            cfg.pack_path = need_val("--pack");
        } else if (a == "--ple-bin") {
            cfg.ple_bin = need_val("--ple-bin");
        } else if (a == "--ple-meta") {
            cfg.ple_meta = need_val("--ple-meta");
        } else if (a == "--dflash2-pack") {
            cfg.dflash2_pack = need_val("--dflash2-pack");
        } else if (a == "--scal-cfg") {
            cfg.scal_cfg = need_val("--scal-cfg");
        } else if (a == "--spec") {
            const std::string v = need_val("--spec");
            if (v == "dflash2") cfg.spec_mode = SpecMode::DFlash2;
            else if (v == "mtp") cfg.spec_mode = SpecMode::Mtp;
            else if (v == "none") cfg.spec_mode = SpecMode::None;
            else throw std::invalid_argument("Invalid --spec: " + v + " (expected dflash2|mtp|none)");
        } else if (a == "--mtp-k") {
            cfg.mtp_k = std::stoi(need_val("--mtp-k"));
            if (cfg.mtp_k < 1 || cfg.mtp_k > 5) {
                throw std::invalid_argument("--mtp-k must be in [1..5]");
            }
        } else if (a == "--kv-cap") {
            const long v = std::stol(need_val("--kv-cap"));
            if (v < 1024 || v > 1048576) throw std::invalid_argument("--kv-cap out of range [1024..1048576]");
            cfg.kv_cap = static_cast<uint32_t>(v);
        } else if (a == "--max-slots") {
            cfg.max_slots = std::stoi(need_val("--max-slots"));
            if (cfg.max_slots < 1 || cfg.max_slots > 16) {
                throw std::invalid_argument("--max-slots must be in [1..16]");
            }
        } else if (a == "--dense-mode") {
            const std::string v = need_val("--dense-mode");
            if (v == "fp8_core") cfg.dense_bf16 = false;
            else if (v == "bf16") cfg.dense_bf16 = true;
            else throw std::invalid_argument("Invalid --dense-mode: " + v + " (expected fp8_core|bf16)");
        } else if (a == "--ple-threads") {
            cfg.ple_threads = std::max(1, std::stoi(need_val("--ple-threads")));
        } else if (a == "--kv-ram-gb") {
            cfg.kv_ram_gb = static_cast<uint64_t>(std::stoull(need_val("--kv-ram-gb")));
        } else if (a == "--kv-ssd-dir") {
            cfg.kv_ssd_dir = need_val("--kv-ssd-dir");
        } else if (a == "--kv-ssd-gb") {
            cfg.kv_ssd_gb = static_cast<uint64_t>(std::stoull(need_val("--kv-ssd-gb")));
        } else if (a == "--kv-ckpt-step") {
            cfg.kv_ckpt_step = static_cast<uint32_t>(std::stoul(need_val("--kv-ckpt-step")));
        } else if (a == "--no-prefix-cache") {
            cfg.prefix_cache = false;
        } else if (a == "--no-warmup") {
            cfg.warmup = false;
        } else if (a == "--mock") {
            cfg.mock_mode = true;
        } else if (a == "--quiet") {
            cfg.verbose = false;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return false;
        } else {
            throw std::invalid_argument("Unknown CLI argument: " + a);
        }
    }
    return true;
}

// =============================================================================
// Thin Engine Abstraction (`RealQwen4Backend` + Pure-CPU `MockQwen4Backend`)
// =============================================================================

class IServeBackend {
public:
    virtual ~IServeBackend() = default;

    virtual void init(const ServeConfig& cfg) = 0;
    virtual int  max_slots() const noexcept = 0;
    virtual uint32_t kv_cap() const noexcept = 0;
    virtual bool has_dflash2() const noexcept = 0;
    virtual bool has_mtp_kv() const noexcept { return true; }
    virtual double total_hbm_gib() const noexcept = 0;
    virtual size_t hbm_pool_plans() const noexcept { return 0u; }
    virtual size_t hbm_pool_used_bytes() const noexcept { return 0u; }
    virtual std::string plan_cache_summary() const { return ""; }

    virtual uint32_t slot_pos(int slot_id) const = 0;
    virtual uint32_t slot_kv_cap(int slot_id) const = 0;
    virtual uint32_t slot_saved_mh_count(int slot_id) const = 0;
    virtual uint32_t slot_dflash_ctx_len(int slot_id) const = 0;
    virtual uint32_t dflash2_ctx_len(int slot_id) const noexcept = 0;

    virtual bool     dynamic_kv_pool() const noexcept { return false; }
    virtual uint32_t kv_pool_free_units() const noexcept { return 0u; }
    virtual bool     ensure_slot_kv_cap(int slot_id, uint32_t min_tokens) { return min_tokens <= slot_kv_cap(slot_id); }
    virtual void     release_slot_kv_block(int /*slot_id*/) {}

    virtual void reset_slot(int slot_id) = 0;
    virtual void warmup_v5_long_ctx_plans(uint32_t /*max_ctx_tokens*/ = 524288u) {}

    virtual void prefill(int slot_id,
                         const int32_t* tokens,
                         int n_tokens,
                         bool capture_dflash_taps,
                         PrefillResult* out,
                         bool return_logits,
                         bool defer_dflash_ctx_update = false) = 0;

    virtual double flush_deferred_dflash_ctx(int /*slot_id*/) { return 0.0; }

    virtual void decode_verify_step(int slot_id,
                                    const int32_t* tokens,
                                    int T,
                                    bool commit_all,
                                    bool capture_dflash_taps,
                                    StepResult* out,
                                    bool return_logits) = 0;

    virtual bool supports_gpu_topk64() const noexcept { return false; }
    virtual void topk64_reset_presence(int /*slot_id*/) {}
    virtual void topk64_add_presence(int /*slot_id*/, std::span<const int32_t> /*tokens*/) {}
    virtual void decode_verify_step_topk64(int slot_id,
                                           const int32_t* tokens,
                                           int T,
                                           bool commit_all,
                                           bool capture_dflash_taps,
                                           const SamplingParams& /*sp*/,
                                           StepResult* out) {
        decode_verify_step(slot_id, tokens, T, commit_all, capture_dflash_taps, out, /*return_logits=*/true);
    }

    virtual double commit_speculative(int slot_id, int accepted_count, int T_verified) = 0;

    virtual bool supports_batched_decode() const noexcept { return false; }
    virtual void decode_batch_step(std::span<const BatchDecodeSlotReq> reqs,
                                   std::vector<StepResult>& outs) = 0;
    virtual double commit_speculative_batch(std::span<const int> slot_ids,
                                            std::span<const int> accepted_counts,
                                            int T_verified) = 0;

    virtual double mtp_prefill_and_draft(int slot_id,
                                         const int32_t* shifted_tokens,
                                         int T_new,
                                         int K_draft,
                                         int32_t* out_draft_ids,
                                         bool use_prefill_saved_mh,
                                         const SamplingParams* sp = nullptr,
                                         SparseProbDist* out_draft_dists = nullptr,
                                         std::span<const int32_t> history_tokens = {}) = 0;

    virtual double mtp_update_and_draft_batch(std::span<const BatchMtpLaneReq> reqs,
                                              int T_slot,
                                              int K_draft,
                                              std::vector<std::array<int32_t, 7>>& out_draft_ids) = 0;

    virtual double dflash2_update_and_draft_lane(int slot_id,
                                                 int lane_row_off,
                                                 int n_accepted,
                                                 int32_t anchor_token,
                                                 int32_t out_draft_ids[7],
                                                 uint32_t ctx_start_pos) = 0;

    double dflash2_update_and_draft(int slot_id,
                                    int n_accepted,
                                    int32_t anchor_token,
                                    int32_t out_draft_ids[7],
                                    uint32_t ctx_start_pos) {
        return dflash2_update_and_draft_lane(slot_id, 0, n_accepted, anchor_token, out_draft_ids, ctx_start_pos);
    }

    virtual void dflash2_configure_sampling(const SamplingParams& sp,
                                            uint64_t step_salt,
                                            std::span<const int32_t> history_tokens) = 0;
    virtual void dflash2_clear_sampling() noexcept = 0;
    virtual const SparseProbDist* dflash2_last_draft_dists() const noexcept = 0;
    virtual const float* dflash2_last_top1_probs() const noexcept { return nullptr; }
    virtual double dflash2_sync_context_only_lane(int slot_id,
                                                  int lane_row_off,
                                                  int n_accepted,
                                                  int32_t anchor_token,
                                                  uint32_t ctx_start_pos) = 0;

    double dflash2_sync_context_only(int slot_id,
                                     int n_accepted,
                                     int32_t anchor_token,
                                     uint32_t ctx_start_pos) {
        return dflash2_sync_context_only_lane(slot_id, 0, n_accepted, anchor_token, ctx_start_pos);
    }

    virtual double dflash2_update_and_draft_batch(std::span<const BatchDFlash2LaneReq> reqs,
                                                  std::vector<DFlash2BatchLaneOut>& outs) = 0;

    // Tiered Host-RAM / NVMe SSD slot snapshot export/import
    virtual uint64_t slot_snapshot_bytes(int slot_id,
                                         bool include_dflash2,
                                         bool include_mtp) const = 0;
    virtual uint64_t export_slot_snapshot(int slot_id,
                                          std::span<const int32_t> tokens,
                                          void* dst_buf,
                                          uint64_t dst_cap,
                                          bool include_dflash2,
                                          bool include_mtp,
                                          int32_t mtp_expected_next_tok,
                                          bool non_temporal,
                                          const std::atomic<bool>* abort_flag = nullptr) = 0;
    virtual void import_slot_snapshot(int slot_id,
                                      const void* src_buf,
                                      uint64_t src_bytes,
                                      bool restore_dflash2,
                                      bool restore_mtp,
                                      SlotRestoreInfo* out_info) = 0;
    virtual void sync_gdn_bf16_to_f32_if_needed(int /*slot_id*/) {}
};

#ifndef QWEN4_SERVE_MOCK_ONLY
class RealQwen4Backend final : public IServeBackend {
public:
    void init(const ServeConfig& cfg) override {
        // Silicon-verified bit-exact +5.2%..+8.2% C1 / +2.0%..+7.1% batched decode speedup on Qwen4
        // (respects explicit EP4_DIRECT_SHADOW_PRELOAD=0 caller override).
        if (!std::getenv("EP4_DIRECT_SHADOW_PRELOAD")) {
            ::setenv("EP4_DIRECT_SHADOW_PRELOAD", "1", 0);
        }
        Qwen4EngineConfig ecfg{};
        ecfg.module_id         = cfg.module_id;
        ecfg.scal_cfg_path     = cfg.scal_cfg;
        ecfg.full_ep4w_path    = cfg.pack_path;
        ecfg.dflash2_ep4w_path = cfg.dflash2_pack;
        ecfg.ple_meta_path     = cfg.ple_meta;
        ecfg.ple_bin_path      = cfg.ple_bin;
        ecfg.weight_mode       = cfg.dense_bf16
                                     ? Qwen4WeightMode::DenseBf16All(/*also_lm_head_fp8=*/true)
                                     : Qwen4WeightMode::DenseFp8Core(/*also_lm_head_fp8=*/true);
        ecfg.enable_dflash2    = (cfg.spec_mode == SpecMode::DFlash2);
        ecfg.allocate_mtp_kv   = (cfg.spec_mode == SpecMode::Mtp);
        ecfg.mtp_fp8_lm_head   = true;
        ecfg.max_slots         = cfg.max_slots;
        ecfg.kv_cap            = cfg.kv_cap;
        ecfg.kv_pool_tokens    = 2097152u;
        ecfg.ple_threads       = cfg.ple_threads;
        ecfg.verbose           = cfg.verbose;
        engine_.init(ecfg);
        if (engine_.dflash2()) {
            engine_.dflash2()->set_fuse_ctx_with_draft(true);
        }
    }

    int max_slots() const noexcept override { return engine_.config().max_slots; }
    uint32_t kv_cap() const noexcept override { return engine_.config().kv_cap; }
    bool has_dflash2() const noexcept override { return engine_.dflash2() != nullptr; }
    bool has_mtp_kv() const noexcept override { return engine_.has_mtp_kv(); }
    double total_hbm_gib() const noexcept override { return engine_.total_hbm_gib(); }
    size_t hbm_pool_plans() const noexcept override { return engine_.hbm_pool_plans(); }
    size_t hbm_pool_used_bytes() const noexcept override { return engine_.hbm_pool_used_bytes(); }
    std::string plan_cache_summary() const override { return engine_.plan_cache_summary(); }

    uint32_t slot_pos(int slot_id) const override { return engine_.slot(slot_id).pos; }
    uint32_t slot_kv_cap(int slot_id) const override { return engine_.slot(slot_id).kv_cap; }
    uint32_t slot_saved_mh_count(int slot_id) const override { return engine_.slot(slot_id).saved_mh_count; }
    uint32_t slot_dflash_ctx_len(int slot_id) const override { return engine_.slot(slot_id).dflash_ctx_len; }
    uint32_t dflash2_ctx_len(int slot_id) const noexcept override {
        return engine_.dflash2() ? engine_.dflash2()->ctx_len(static_cast<uint32_t>(slot_id)) : 0u;
    }

    bool     dynamic_kv_pool() const noexcept override { return engine_.dynamic_kv_pool_active(); }
    uint32_t kv_pool_free_units() const noexcept override { return engine_.kv_pool_free_units(); }
    bool     ensure_slot_kv_cap(int slot_id, uint32_t min_tokens) override {
        return engine_.ensure_slot_kv_cap(slot_id, min_tokens);
    }
    void     release_slot_kv_block(int slot_id) override {
        engine_.release_slot_kv_block(slot_id);
    }

    void reset_slot(int slot_id) override { engine_.reset_slot(slot_id); }
    void warmup_v5_long_ctx_plans(uint32_t max_ctx_tokens = 524288u) override {
        engine_.warmup_v5_long_ctx_plans(max_ctx_tokens);
    }

    void prefill(int slot_id,
                 const int32_t* tokens,
                 int n_tokens,
                 bool capture_dflash_taps,
                 PrefillResult* out,
                 bool return_logits,
                 bool defer_dflash_ctx_update = false) override {
        engine_.prefill(slot_id, tokens, n_tokens, capture_dflash_taps, out, return_logits, nullptr,
                        defer_dflash_ctx_update);
    }

    double flush_deferred_dflash_ctx(int slot_id) override {
        return engine_.flush_deferred_dflash_ctx(slot_id);
    }

    void decode_verify_step(int slot_id,
                            const int32_t* tokens,
                            int T,
                            bool commit_all,
                            bool capture_dflash_taps,
                            StepResult* out,
                            bool return_logits) override {
        engine_.decode_verify_step(slot_id, tokens, T, commit_all, capture_dflash_taps, out, return_logits, nullptr);
    }

    bool supports_gpu_topk64() const noexcept override { return engine_.has_gpu_topk64(); }
    void topk64_reset_presence(int slot_id) override { engine_.topk64_reset_presence(slot_id); }
    void topk64_add_presence(int slot_id, std::span<const int32_t> tokens) override {
        engine_.topk64_add_presence(slot_id, tokens);
    }
    void decode_verify_step_topk64(int slot_id,
                                   const int32_t* tokens,
                                   int T,
                                   bool commit_all,
                                   bool capture_dflash_taps,
                                   const SamplingParams& sp,
                                   StepResult* out) override {
        engine_.decode_verify_step_topk64(slot_id, tokens, T, commit_all, capture_dflash_taps, sp, out);
    }

    double commit_speculative(int slot_id, int accepted_count, int T_verified) override {
        return engine_.commit_speculative(slot_id, accepted_count, T_verified);
    }

    bool supports_batched_decode() const noexcept override { return true; }

    void decode_batch_step(std::span<const BatchDecodeSlotReq> reqs,
                           std::vector<StepResult>& outs) override {
        engine_.decode_batch_step(reqs, outs);
    }

    double commit_speculative_batch(std::span<const int> slot_ids,
                                    std::span<const int> accepted_counts,
                                    int T_verified) override {
        return engine_.commit_speculative_batch(slot_ids, accepted_counts, T_verified);
    }

    double mtp_prefill_and_draft(int slot_id,
                                 const int32_t* shifted_tokens,
                                 int T_new,
                                 int K_draft,
                                 int32_t* out_draft_ids,
                                 bool use_prefill_saved_mh,
                                 const SamplingParams* sp = nullptr,
                                 SparseProbDist* out_draft_dists = nullptr,
                                 std::span<const int32_t> history_tokens = {}) override {
        const uint64_t mh_addr = use_prefill_saved_mh ? engine_.slot(slot_id).saved_mh_buf : 0ull;
        return engine_.mtp_prefill_and_draft(slot_id, shifted_tokens, T_new, K_draft, out_draft_ids,
                                             mh_addr, sp, out_draft_dists, history_tokens);
    }

    double mtp_update_and_draft_batch(std::span<const BatchMtpLaneReq> reqs,
                                      int T_slot,
                                      int K_draft,
                                      std::vector<std::array<int32_t, 7>>& out_draft_ids) override {
        return engine_.mtp_update_and_draft_batch(reqs, T_slot, K_draft, out_draft_ids);
    }

    double dflash2_update_and_draft_lane(int slot_id,
                                         int lane_row_off,
                                         int n_accepted,
                                         int32_t anchor_token,
                                         int32_t out_draft_ids[7],
                                         uint32_t ctx_start_pos) override {
        return engine_.dflash2_update_and_draft_lane(slot_id, lane_row_off, n_accepted,
                                                     anchor_token, out_draft_ids, ctx_start_pos);
    }

    void dflash2_configure_sampling(const SamplingParams& sp,
                                    uint64_t step_salt,
                                    std::span<const int32_t> history_tokens) override {
        if (!engine_.dflash2()) return;
        DFlash2DraftSampling ds{};
        ds.enabled            = (sp.temperature > 0.0f);
        ds.temperature        = sp.temperature;
        ds.top_p              = sp.top_p;
        ds.top_k              = sp.top_k;
        ds.min_p              = sp.min_p;
        ds.presence_penalty   = sp.presence_penalty;
        ds.repetition_penalty = sp.repetition_penalty;
        ds.temp_scale         = 0.0f;  // auto: 0.70 when presence_penalty != 0 (Think-OFF), 0.90 otherwise (Think-ON)
        ds.seed               = sp.seed;
        ds.step_salt          = step_salt;
        engine_.dflash2()->set_draft_sampling(ds, history_tokens);
    }

    void dflash2_clear_sampling() noexcept override {
        if (engine_.dflash2()) engine_.dflash2()->clear_draft_sampling();
    }

    const SparseProbDist* dflash2_last_draft_dists() const noexcept override {
        return engine_.dflash2() ? engine_.dflash2()->last_draft_dists() : nullptr;
    }

    const float* dflash2_last_top1_probs() const noexcept override {
        return engine_.dflash2() ? engine_.dflash2()->last_top1_probs() : nullptr;
    }

    double dflash2_sync_context_only_lane(int slot_id,
                                          int lane_row_off,
                                          int n_accepted,
                                          int32_t anchor_token,
                                          uint32_t ctx_start_pos) override {
        if (!engine_.dflash2() || n_accepted <= 0) return 0.0;
        std::array<int32_t, 7> dummy_drafts{};
        engine_.dflash2()->set_skip_next_draft_step(true);
        return engine_.dflash2_update_and_draft_lane(slot_id, lane_row_off, n_accepted,
                                                     anchor_token, dummy_drafts.data(), ctx_start_pos);
    }

    double dflash2_update_and_draft_batch(std::span<const BatchDFlash2LaneReq> reqs,
                                          std::vector<DFlash2BatchLaneOut>& outs) override {
        return engine_.dflash2_update_and_draft_batch(reqs, outs);
    }

    uint64_t slot_snapshot_bytes(int slot_id, bool include_dflash2, bool include_mtp) const override {
        return engine_.slot_snapshot_bytes(slot_id, include_dflash2, include_mtp);
    }

    uint64_t export_slot_snapshot(int slot_id,
                                  std::span<const int32_t> tokens,
                                  void* dst_buf,
                                  uint64_t dst_cap,
                                  bool include_dflash2,
                                  bool include_mtp,
                                  int32_t mtp_expected_next_tok,
                                  bool non_temporal,
                                  const std::atomic<bool>* abort_flag = nullptr) override {
        return engine_.export_slot_snapshot(slot_id, tokens, dst_buf, dst_cap,
                                            include_dflash2, include_mtp, mtp_expected_next_tok,
                                            non_temporal, abort_flag);
    }

    void import_slot_snapshot(int slot_id,
                              const void* src_buf,
                              uint64_t src_bytes,
                              bool restore_dflash2,
                              bool restore_mtp,
                              SlotRestoreInfo* out_info) override {
        engine_.import_slot_snapshot(slot_id, src_buf, src_bytes, restore_dflash2, restore_mtp, out_info);
    }

    void sync_gdn_bf16_to_f32_if_needed(int slot_id) override {
        engine_.sync_gdn_bf16_to_f32_if_needed(slot_id);
    }

private:
    mutable Qwen4ModelEngine engine_;
};
#endif

// Deterministic pure-CPU mock backend for zero-GPU unit/gateway testing of framing, cancel,
// concurrent scheduling, warm prefix cache, thinking tags, tool-call tags, and sampling.
class MockQwen4Backend final : public IServeBackend {
public:
    static inline uint16_t f32_to_bf16(float f) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        return static_cast<uint16_t>(u >> 16);
    }

    void init(const ServeConfig& cfg) override {
        max_slots_ = cfg.max_slots;
        kv_cap_    = cfg.kv_cap;
        has_df_     = (cfg.spec_mode == SpecMode::DFlash2);
        has_mtp_kv_ = (cfg.spec_mode == SpecMode::Mtp);
        slots_.assign(size_t(max_slots_), MockSlot{});
        if (cfg.verbose) {
            std::printf("[qwen4_serve][MOCK] Pure-CPU mock backend initialized: max_slots=%d kv_cap=%u spec=%s\n",
                        max_slots_, kv_cap_, spec_mode_str(cfg.spec_mode));
            std::fflush(stdout);
        }
    }

    int max_slots() const noexcept override { return max_slots_; }
    uint32_t kv_cap() const noexcept override { return kv_cap_; }
    bool has_dflash2() const noexcept override { return has_df_; }
    bool has_mtp_kv() const noexcept override { return has_mtp_kv_; }
    double total_hbm_gib() const noexcept override { return 40.71; }

    uint32_t slot_pos(int slot_id) const override { return slots_.at(size_t(slot_id)).pos; }
    uint32_t slot_kv_cap(int /*slot_id*/) const override { return kv_cap_; }
    uint32_t slot_saved_mh_count(int slot_id) const override { return slots_.at(size_t(slot_id)).saved_mh; }
    uint32_t slot_dflash_ctx_len(int slot_id) const override { return slots_.at(size_t(slot_id)).df_pos; }
    uint32_t dflash2_ctx_len(int slot_id) const noexcept override {
        return (slot_id >= 0 && size_t(slot_id) < slots_.size()) ? slots_[size_t(slot_id)].df_pos : 0u;
    }

    void reset_slot(int slot_id) override {
        auto& s = slots_.at(size_t(slot_id));
        s = MockSlot{};
    }

    void prefill(int slot_id,
                 const int32_t* tokens,
                 int n_tokens,
                 bool capture_dflash_taps,
                 PrefillResult* out,
                 bool return_logits,
                 bool /*defer_dflash_ctx_update*/ = false) override {
        const double t0 = now_us();
        auto& s = slots_.at(size_t(slot_id));
        for (int i = 0; i < n_tokens; ++i) s.tokens.push_back(tokens[i]);
        s.pos += uint32_t(n_tokens);
        s.saved_mh = std::min<uint32_t>(uint32_t(n_tokens), 2048u);
        if (capture_dflash_taps && has_df_) {
            s.df_pos = s.pos;
        }
        // Detect if prompt contains <think> or tool prompt cues for rich gateway testing
        s.seq = build_mock_script(s.tokens);
        s.cursor = 0;
        const int32_t nxt = next_script_tok(s, 0);
        if (out) {
            *out = PrefillResult{};
            out->next_token_argmax    = nxt;
            out->next_token_max_logit = 18.0f;
            if (return_logits) {
                out->last_logits_bf16 = make_mock_logits(nxt);
            }
            out->elapsed_ms = std::max(0.25, (now_us() - t0) * 1e-3);
            out->ple_cpu_ms = 0.05;
            out->qsa_sparse_used = (s.pos > 2051u);
        }
    }

    void decode_verify_step(int slot_id,
                            const int32_t* tokens,
                            int T,
                            bool commit_all,
                            bool /*capture_dflash_taps*/,
                            StepResult* out,
                            bool return_logits) override {
        const double t0 = now_us();
        // Tiny 250 us delay so concurrent streaming / cancel timing is realistic in mock tests
        std::this_thread::sleep_for(std::chrono::microseconds(250));
        auto& s = slots_.at(size_t(slot_id));
        if (out) {
            out->T = T;
            out->argmax_ids.resize(size_t(T));
            out->max_logits.assign(size_t(T), 18.0f);
            if (return_logits) {
                out->logits_bf16.resize(size_t(T) * Qwen4Dims::V);
            }
            for (int i = 0; i < T; ++i) {
                const int32_t pred = next_script_tok(s, s.cursor + 1 + i);
                out->argmax_ids[size_t(i)] = pred;
                if (return_logits) {
                    const auto row = make_mock_logits(pred);
                    std::memcpy(out->logits_bf16.data() + size_t(i) * Qwen4Dims::V,
                                row.data(), size_t(Qwen4Dims::V) * sizeof(uint16_t));
                }
            }
            out->elapsed_us = now_us() - t0;
            out->ple_cpu_us = 5.0;
        }
        if (commit_all) {
            for (int i = 0; i < T; ++i) s.tokens.push_back(tokens[i]);
            s.pos += uint32_t(T);
            s.cursor += T;
        } else {
            s.pending.assign(tokens, tokens + T);
        }
    }

    double commit_speculative(int slot_id, int accepted_count, int /*T_verified*/) override {
        auto& s = slots_.at(size_t(slot_id));
        for (int i = 0; i < accepted_count && i < int(s.pending.size()); ++i) {
            s.tokens.push_back(s.pending[size_t(i)]);
        }
        s.pos += uint32_t(accepted_count);
        s.cursor += accepted_count;
        s.pending.clear();
        return 40.0;
    }

    bool supports_batched_decode() const noexcept override { return true; }

    void decode_batch_step(std::span<const BatchDecodeSlotReq> reqs,
                           std::vector<StepResult>& outs) override {
        outs.resize(reqs.size());
        for (size_t i = 0; i < reqs.size(); ++i) {
            const auto& r = reqs[i];
            decode_verify_step(r.slot_id, r.tokens, r.T, r.commit_all,
                               r.capture_dflash_taps, &outs[i], /*return_logits=*/false);
        }
    }

    double commit_speculative_batch(std::span<const int> slot_ids,
                                    std::span<const int> accepted_counts,
                                    int T_verified) override {
        double tot = 0.0;
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            tot += commit_speculative(slot_ids[i], accepted_counts[i], T_verified);
        }
        return tot;
    }

    double mtp_prefill_and_draft(int slot_id,
                                 const int32_t* /*shifted_tokens*/,
                                 int /*T_new*/,
                                 int K_draft,
                                 int32_t* out_draft_ids,
                                 bool /*use_prefill_saved_mh*/,
                                 const SamplingParams* /*sp*/ = nullptr,
                                 SparseProbDist* out_draft_dists = nullptr,
                                 std::span<const int32_t> /*history_tokens*/ = {}) override {
        const auto& s = slots_.at(size_t(slot_id));
        // Draft K_draft tokens with ~2 accepted on average (last token differs) to exercise partial rollback!
        for (int i = 0; i < K_draft; ++i) {
            const int32_t truth = next_script_tok(s, s.cursor + 1 + i);
            out_draft_ids[i] = (i < 2) ? truth : ((truth + 7) % 100000);
            if (out_draft_dists) {
                out_draft_dists[i] = SparseProbDist{{{out_draft_ids[i], 1.0}}, out_draft_ids[i], true};
            }
        }
        return 80.0;
    }

    double mtp_update_and_draft_batch(std::span<const BatchMtpLaneReq> reqs,
                                      int /*T_slot*/,
                                      int K_draft,
                                      std::vector<std::array<int32_t, 7>>& out_draft_ids) override {
        out_draft_ids.assign(reqs.size(), std::array<int32_t, 7>{});
        double tot = 0.0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const auto& r = reqs[i];
            if (!r.skip_draft) {
                tot += mtp_prefill_and_draft(r.slot_id, r.shifted_tokens.data(), r.n_accepted,
                                             K_draft, out_draft_ids[i].data(), false);
            }
        }
        return tot;
    }

    double dflash2_update_and_draft_lane(int slot_id,
                                         int /*lane_row_off*/,
                                         int n_accepted,
                                         int32_t /*anchor_token*/,
                                         int32_t out_draft_ids[7],
                                         uint32_t ctx_start_pos) override {
        auto& s = slots_.at(size_t(slot_id));
        if (n_accepted > 0) {
            const uint32_t base = (ctx_start_pos == UINT32_MAX) ? s.df_pos : ctx_start_pos;
            s.df_pos = base + uint32_t(n_accepted);
        }
        // Draft 7 tokens matching 3 steps cleanly (AL = 4.0) to exercise DFlash2 verify + rollback!
        for (int i = 0; i < 7; ++i) {
            const int32_t truth = next_script_tok(s, s.cursor + 1 + i);
            out_draft_ids[i] = (i < 3) ? truth : ((truth + 13) % 100000);
        }
        return 60.0;
    }

    void dflash2_configure_sampling(const SamplingParams&, uint64_t, std::span<const int32_t>) override {}
    void dflash2_clear_sampling() noexcept override {}
    const SparseProbDist* dflash2_last_draft_dists() const noexcept override { return nullptr; }
    double dflash2_sync_context_only_lane(int slot_id, int /*lane_row_off*/, int n_accepted,
                                          int32_t, uint32_t ctx_start_pos) override {
        auto& s = slots_.at(size_t(slot_id));
        if (n_accepted > 0) {
            const uint32_t base = (ctx_start_pos == UINT32_MAX) ? s.df_pos : ctx_start_pos;
            s.df_pos = base + uint32_t(n_accepted);
        }
        return 25.0;
    }

    double dflash2_update_and_draft_batch(std::span<const BatchDFlash2LaneReq> reqs,
                                          std::vector<DFlash2BatchLaneOut>& outs) override {
        outs.assign(reqs.size(), DFlash2BatchLaneOut{});
        double tot = 0.0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const auto& r = reqs[i];
            if (r.skip_draft) {
                tot += dflash2_sync_context_only_lane(r.slot_id, r.lane_row_off, r.n_accepted,
                                                      r.anchor_token, r.ctx_start_pos);
            } else {
                tot += dflash2_update_and_draft_lane(r.slot_id, r.lane_row_off, r.n_accepted,
                                                     r.anchor_token, outs[i].draft_ids.data(), r.ctx_start_pos);
            }
        }
        return tot;
    }

    uint64_t slot_snapshot_bytes(int slot_id, bool /*include_dflash2*/, bool /*include_mtp*/) const override {
        const auto& s = slots_.at(size_t(slot_id));
        return kQ4KvHeaderRegion + uint64_t(s.tokens.size()) * sizeof(int32_t) + 16ull;
    }

    uint64_t export_slot_snapshot(int slot_id,
                                  std::span<const int32_t> tokens,
                                  void* dst_buf,
                                  uint64_t dst_cap,
                                  bool include_dflash2,
                                  bool /*include_mtp*/,
                                  int32_t mtp_expected_next_tok,
                                  bool /*non_temporal*/,
                                  const std::atomic<bool>* abort_flag = nullptr) override {
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) return 0ull;
        const auto& s = slots_.at(size_t(slot_id));
        const uint64_t payload_b = uint64_t(s.tokens.size()) * sizeof(int32_t) + 16ull;
        const uint64_t total_b = kQ4KvHeaderRegion + payload_b;
        if (!dst_buf || dst_cap < total_b) throw std::runtime_error("Mock export buffer too small");
        auto* out = static_cast<uint8_t*>(dst_buf);
        std::memset(out, 0, kQ4KvHeaderRegion);
        Q4KvBlobHeader h{};
        h.magic                 = kQ4KvMagic;
        h.version               = kQ4KvVersion;
        h.flags                 = kQ4KvFlagMockBlob | ((include_dflash2 && s.df_pos == s.pos) ? kQ4KvFlagDFlash2 : 0u);
        h.pos                   = s.pos;
        h.n_comp                = s.pos / 4u;
        h.raw_tail              = s.pos & 3u;
        h.dflash_ctx_len        = (h.flags & kQ4KvFlagDFlash2) ? s.df_pos : 0u;
        h.mtp_expected_next_tok = mtp_expected_next_tok;
        h.payload_bytes         = payload_b;
        h.total_bytes           = total_b;
        q4_hash_tokens_128(tokens.data(), tokens.size(), h.token_hash_lo, h.token_hash_hi);
        if ((h.flags & kQ4KvFlagDFlash2) != 0u) {
            h.dflash_off = kQ4KvHeaderRegion;
            h.dflash_bytes = 0ull;
        }
        std::memcpy(out, &h, sizeof(h));
        const uint32_t meta[4] = {s.pos, s.df_pos, static_cast<uint32_t>(s.cursor), static_cast<uint32_t>(s.tokens.size())};
        std::memcpy(out + kQ4KvHeaderRegion, meta, sizeof(meta));
        if (!s.tokens.empty()) {
            std::memcpy(out + kQ4KvHeaderRegion + 16ull, s.tokens.data(), s.tokens.size() * sizeof(int32_t));
        }
        return total_b;
    }

    void import_slot_snapshot(int slot_id,
                              const void* src_buf,
                              uint64_t src_bytes,
                              bool restore_dflash2,
                              bool /*restore_mtp*/,
                              SlotRestoreInfo* out_info) override {
        const double t0 = now_us();
        Q4KvBlobHeader h{};
        std::string herr;
        if (!verify_q4kv_blob_header(src_buf, src_bytes, h, herr)) {
            throw std::runtime_error("Mock import bad header: " + herr);
        }
        const auto* in = static_cast<const uint8_t*>(src_buf);
        uint32_t meta[4] = {0, 0, 0, 0};
        std::memcpy(meta, in + kQ4KvHeaderRegion, sizeof(meta));
        auto& s = slots_.at(size_t(slot_id));
        s = MockSlot{};
        s.pos = h.pos;
        s.cursor = static_cast<int>(meta[2]);
        s.tokens.resize(meta[3]);
        if (meta[3] > 0) {
            std::memcpy(s.tokens.data(), in + kQ4KvHeaderRegion + 16ull, size_t(meta[3]) * sizeof(int32_t));
        }
        s.seq = build_mock_script(s.tokens);
        const bool did_df = restore_dflash2 && has_df_ && ((h.flags & kQ4KvFlagDFlash2) != 0u);
        if (did_df) {
            s.df_pos = h.dflash_ctx_len;
        }
        if (out_info) {
            *out_info = SlotRestoreInfo{};
            out_info->pos               = s.pos;
            out_info->restored_dflash2  = did_df;
            out_info->dflash_ctx_len    = s.df_pos;
            out_info->bytes_transferred = h.total_bytes;
            out_info->elapsed_ms        = (now_us() - t0) * 1e-3;
        }
    }

private:
    struct MockSlot {
        uint32_t pos      = 0;
        uint32_t saved_mh = 0;
        uint32_t df_pos   = 0;
        int      cursor   = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> pending;
        std::vector<int32_t> seq;
    };

    static std::vector<int32_t> build_mock_script(const std::vector<int32_t>& prompt) {
        // Detect thinking ON (prompt ends with `<think>` = 248068), tool schema (`<tool_call>` = 248058 in prompt),
        // and multi-turn / long-stream prompts so zero-GPU mock tests exercise every gateway path cleanly!
        const bool starts_think = (!prompt.empty() && prompt.back() == kTokThinkOpen) ||
                                  (prompt.size() >= 2 &&
                                   prompt[prompt.size() - 2] == kTokThinkOpen &&
                                   prompt.back() != kTokThinkClose);
        static constexpr int32_t kMockTokToolRespOpen = 248060;
        const bool has_tools = std::find(prompt.begin(), prompt.end(), kTokToolOpen) != prompt.end();
        const bool has_tool_resp = std::find(prompt.begin(), prompt.end(), kMockTokToolRespOpen) != prompt.end();

        // Exact Qwen4 BPE token IDs (verified via Qwen4FastTokenizer):
        //   think_txt: "Let me think step by step." = {9764, 728, 1683, 2923, 539, 2923, 13}
        //   ans_txt:   "The capital of France is Paris." = {760, 6511, 314, 9338, 369, 11751, 13}
        //   xml_call:  "<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>"
        std::vector<int32_t> out;
        if (starts_think) {
            const int32_t think_toks[] = {9764, 728, 1683, 2923, 539, 2923, 13};
            out.insert(out.end(), std::begin(think_toks), std::end(think_toks));
            out.push_back(kTokThinkClose);
        }
        if (has_tools && !has_tool_resp) {
            const int32_t xml_toks[] = {
                kTokToolOpen,
                27, 1628, 27362, 67017, 29, 198,
                27, 15704, 28, 2447, 29, 198, 57590, 198, 510, 15704, 29, 198,
                27, 15704, 28, 3715, 29, 198, 66, 38915, 198, 510, 15704, 29, 198,
                510, 1628, 29,
                kTokToolClose,
                kTokImEnd
            };
            out.insert(out.end(), std::begin(xml_toks), std::end(xml_toks));
            return out;
        }
        // Emit ~28 natural tokens ending cleanly on "." (no trailing newline) before EOS
        // so streaming/cancel tests see multiple chunks AND multi-turn Jinja templates match committed prefix!
        const int32_t first_sent[] = {760, 6511, 314, 9338, 369, 11751, 13};
        const int32_t cont_sent[]  = {561, 6511, 314, 9338, 369, 11751, 13};
        out.insert(out.end(), std::begin(first_sent), std::end(first_sent));
        for (int rep = 0; rep < 3; ++rep) {
            out.insert(out.end(), std::begin(cont_sent), std::end(cont_sent));
        }
        out.push_back(kTokImEnd);
        return out;
    }

    static int32_t next_script_tok(const MockSlot& s, int idx) {
        if (s.seq.empty()) return kTokImEnd;
        if (idx < int(s.seq.size())) return s.seq[size_t(idx)];
        // When ignore_eos=true continues past end of script, cycle valid content tokens cleanly!
        static constexpr std::array<int32_t, 8> kCycle = {6511, 314, 9564, 369, 19241, 11, 321, 279};
        return kCycle[size_t(idx) % kCycle.size()];
    }

    static std::vector<uint16_t> make_mock_logits(int32_t winner) {
        std::vector<uint16_t> lg(size_t(Qwen4Dims::V), f32_to_bf16(-8.0f));
        if (winner >= 0 && winner < int32_t(Qwen4Dims::V)) {
            lg[size_t(winner)] = f32_to_bf16(18.0f);
            lg[size_t((winner + 1) % int32_t(Qwen4Dims::V))] = f32_to_bf16(12.0f);
        }
        return lg;
    }

    int max_slots_ = 4;
    uint32_t kv_cap_ = 65536u;
    bool has_df_ = true;
    bool has_mtp_kv_ = true;
    std::vector<MockSlot> slots_;
};

// =============================================================================
// Thread-Safe Connection State & Live Server Telemetry
// =============================================================================

struct ClientConn {
    int fd = -1;
    uint64_t req_id = 0ull;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> done_sent{false};
    std::mutex write_mtx;

    explicit ClientConn(int f) noexcept : fd(f) {}
    ~ClientConn() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    ClientConn(const ClientConn&) = delete;
    ClientConn& operator=(const ClientConn&) = delete;

    bool send_tokens(uint64_t rid, std::span<const int32_t> toks, uint32_t drafted, float step_ms) {
        std::lock_guard<std::mutex> lk(write_mtx);
        if (fd < 0) return false;
        return proto_send_tokens(fd, rid, toks, drafted, step_ms);
    }

    bool send_done(const DoneMessage& msg) {
        std::lock_guard<std::mutex> lk(write_mtx);
        done_sent.store(true, std::memory_order_release);
        if (fd < 0) return false;
        return proto_send_done(fd, msg);
    }
};

struct PendingJob {
    std::shared_ptr<ClientConn> conn;
    GenerateRequest req;
    double t_arrive_ms = 0.0;
};

struct ServerMetrics {
    std::atomic<uint32_t> active_slots{0u};
    std::atomic<uint32_t> warm_slots{0u};
    std::atomic<uint32_t> pending_queue{0u};
    std::atomic<uint64_t> requests_completed{0ull};
    std::atomic<uint64_t> requests_cancelled{0ull};
    std::atomic<uint64_t> requests_errors{0ull};
    std::atomic<uint64_t> prefix_cache_hits{0ull};
    std::atomic<uint64_t> total_prompt_tokens{0ull};
    std::atomic<uint64_t> total_completion_tokens{0ull};

    std::mutex stat_mtx;
    double ema_prefill_tps = 0.0;
    double ema_decode_tps  = 0.0;
    double ema_mean_al     = 1.0;

    void record_prefill(int n_toks, double ms) {
        if (n_toks <= 0 || ms <= 0.05) return;
        const double tps = 1000.0 * double(n_toks) / ms;
        std::lock_guard<std::mutex> lk(stat_mtx);
        ema_prefill_tps = (ema_prefill_tps <= 0.0) ? tps : (0.7 * ema_prefill_tps + 0.3 * tps);
    }

    void record_decode(int dec_toks, double dec_ms, double al) {
        std::lock_guard<std::mutex> lk(stat_mtx);
        if (dec_toks > 0 && dec_ms > 0.1) {
            const double tps = 1000.0 * double(dec_toks) / dec_ms;
            ema_decode_tps = (ema_decode_tps <= 0.0) ? tps : (0.7 * ema_decode_tps + 0.3 * tps);
        }
        if (al >= 1.0) {
            ema_mean_al = (ema_mean_al <= 1.0001) ? al : (0.7 * ema_mean_al + 0.3 * al);
        }
    }

    std::atomic<uint64_t> hbm_pool_plans{0};
    std::atomic<uint64_t> hbm_pool_used_bytes{0};
    std::atomic<uint64_t> pf_slices_interleaved{0};
    std::atomic<uint64_t> pld_splices{0};
    std::atomic<uint64_t> cb_loop_trips{0};
    std::atomic<uint64_t> cb_nan_trips{0};
    std::atomic<uint64_t> ssd_restore_skips{0};

    double current_ema_prefill_tps() {
        std::lock_guard<std::mutex> lk(stat_mtx);
        return ema_prefill_tps;
    }

    std::string build_pong_json(const ServeConfig& cfg,
                                double hbm_used_gib,
                                const Qwen4TieredKvStore* kv_store = nullptr,
                                bool dynamic_kv_pool = false,
                                uint32_t kv_pool_free_units = 0u) {
        double pf_tps = 0.0, dec_tps = 0.0, al = 1.0;
        {
            std::lock_guard<std::mutex> lk(stat_mtx);
            pf_tps  = ema_prefill_tps;
            dec_tps = ema_decode_tps;
            al      = ema_mean_al;
        }
        const Qwen4KvStoreStats kvs = kv_store ? kv_store->stats() : Qwen4KvStoreStats{};
        const double inv_gib = 1.0 / double(1ull << 30);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2);
        oss << "{"
            << "\"ready\":true,"
            << "\"model\":\"Qwen/Qwen4-35B-A3B-FP8\","
            << "\"spec_mode\":\"" << spec_mode_str(cfg.spec_mode) << "\","
            << "\"dense_mode\":\"" << (cfg.dense_bf16 ? "bf16" : "fp8_core") << "\","
            << "\"module_id\":" << cfg.module_id << ","
            << "\"mock\":" << (cfg.mock_mode ? "true" : "false") << ","
            << "\"ctx_cap\":" << cfg.kv_cap << ","
            << "\"max_slots\":" << cfg.max_slots << ","
            << "\"active_slots\":" << active_slots.load(std::memory_order_relaxed) << ","
            << "\"warm_slots\":" << warm_slots.load(std::memory_order_relaxed) << ","
            << "\"pending_queue\":" << pending_queue.load(std::memory_order_relaxed) << ","
            << "\"prefill_tps\":" << pf_tps << ","
            << "\"decode_tps\":" << dec_tps << ","
            << "\"mean_al\":" << std::setprecision(3) << al << std::setprecision(2) << ","
            << "\"hbm_used_mb\":" << (hbm_used_gib * 1024.0) << ","
            << "\"requests_completed\":" << requests_completed.load(std::memory_order_relaxed) << ","
            << "\"requests_cancelled\":" << requests_cancelled.load(std::memory_order_relaxed) << ","
            << "\"requests_errors\":" << requests_errors.load(std::memory_order_relaxed) << ","
            << "\"prefix_cache_hits\":" << prefix_cache_hits.load(std::memory_order_relaxed) << ","
            << "\"kv_ram_gb\":" << (double(kvs.tier1_ram_bytes) * inv_gib) << ","
            << "\"kv_ram_entries\":" << kvs.tier1_entries << ","
            << "\"kv_ram_hits\":" << kvs.tier1_hits << ","
            << "\"kv_ssd_gb\":" << (double(kvs.tier2_ssd_bytes) * inv_gib) << ","
            << "\"kv_ssd_entries\":" << kvs.tier2_entries << ","
            << "\"kv_ssd_spills\":" << kvs.tier2_spills << ","
            << "\"kv_ssd_promotes\":" << kvs.tier2_promotes << ","
            << "\"kv_ssd_hits\":" << kvs.tier2_hits << ","
            << "\"kv_restore_ms_last\":" << kvs.last_restore_ms << ","
            << "\"dynamic_kv_pool\":" << (dynamic_kv_pool ? "true" : "false") << ","
            << "\"kv_pool_free_units\":" << kv_pool_free_units << ","
            << "\"hbm_pool_plans\":" << hbm_pool_plans.load(std::memory_order_relaxed) << ","
            << "\"hbm_pool_used_mb\":" << (double(hbm_pool_used_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0)) << ","
            << "\"pf_slices_interleaved\":" << pf_slices_interleaved.load(std::memory_order_relaxed) << ","
            << "\"pld_splices\":" << pld_splices.load(std::memory_order_relaxed) << ","
            << "\"cb_loop_trips\":" << cb_loop_trips.load(std::memory_order_relaxed) << ","
            << "\"cb_nan_trips\":" << cb_nan_trips.load(std::memory_order_relaxed) << ","
            << "\"ssd_restore_skips\":" << ssd_restore_skips.load(std::memory_order_relaxed)
            << "}";
        return oss.str();
    }
};

// =============================================================================
// Per-Slot Runtime State (Active Request + Warm In-HBM Prefix Cache Metadata)
// =============================================================================

enum class SlotLifecycle {
    IdleClean  = 0,  // Freshly zeroed, ready for immediate use without calling reset_slot()
    IdleWarm   = 1,  // Retains valid HBM state for `committed_tokens` (eligible for multi-turn prefix hit!)
    Active     = 2,  // Currently streaming decode tokens for a client request
    Prefilling = 3,  // Incrementally prefilling prompt slices interleaved with active decode slots
};

inline bool is_slot_busy(SlotLifecycle st) noexcept {
    return st == SlotLifecycle::Active || st == SlotLifecycle::Prefilling;
}

struct ActiveRequestState {
    std::shared_ptr<ClientConn> conn;
    GenerateRequest req;
    SamplingParams  sp{};
    bool            need_cpu_sampling = false;
    bool            use_full_history_penalty = false;
    bool            use_gpu_topk64 = false;
    SpecMode        eff_spec = SpecMode::None;
    int             eff_mtp_k = 3;

    std::unordered_set<int32_t> stop_set;
    std::vector<int32_t> generated_tokens;
    std::vector<int32_t> full_history_tokens;  // populated only when repetition_penalty != 1.0f

    int32_t anchor_tok = 0;
    std::array<int32_t, 7> drafts{};
    std::array<SparseProbDist, 7> draft_dists{};
    std::array<float, 7>   draft_top1_probs{};
    int     draft_k_avail           = 7;   // valid draft tokens in drafts[0..draft_k_avail-1] (3=BLK4, 7=BLK8)
    int     blk4_rounds_since_probe = 0;   // BLK=4 rounds elapsed since last upward BLK=8 probe
    int     soft_k0_rounds          = 0;   // Soft K=0 rounds elapsed since last recovery probe
    bool    has_drafts           = false;
    bool    has_draft_dists      = false;
    bool    has_draft_top1_probs = false;
    std::unique_ptr<CppSuffixLookup> suffix_lu;
    PldHysteresisTracker pld_hyst{};
    bool    use_suffix_pld = false;
    Qwen4CircuitBreaker cb{};
    bool    cb_loop_logged = false;

    // Resumable tile-interleaved prefill state (`SlotLifecycle::Prefilling`)
    size_t   pf_cur_pos        = 0u;
    size_t   pf_prefix_hit     = 0u;
    size_t   pf_turn_ckpt      = 0u;
    size_t   pf_next_ckpt      = 0u;
    double   pf_total_ms       = 0.0;
    uint32_t pf_slices_skipped = 0u;
    uint64_t arrive_seq        = 0ull;

    double  t_start_ms        = 0.0;
    double  ttft_ms           = 0.0;
    double  decode_start_ms   = 0.0;
    double  decode_end_ms     = 0.0;
    int     decode_rounds     = 0;
    int     decode_emitted    = 0;
    double  ema_spec_al       = 3.0;
    int     spec_probe_rounds = 0;
    PerPosProbCal prob_cal{};
    uint32_t max_new_clamped  = 0;
};

struct ServeSlot {
    int           slot_id   = 0;
    SlotLifecycle state     = SlotLifecycle::IdleClean;
    uint64_t      last_used = 0ull;

    // Exact tokens currently committed into this slot's HBM KV/GDN/PLE caches (`size == engine.slot_pos(slot_id)`)
    std::vector<int32_t> committed_tokens;
    bool    mtp_warm_synced       = false;  // true iff slot's MTP QSA KV cache is synced up to committed_tokens
    int32_t mtp_expected_next_tok = -1;     // shifted token fed at position committed_tokens.size()-1 (e.g. <|im_end|>)
    bool    needs_kv_offload      = false;  // true iff IdleWarm slot should be offloaded to Tier-1 RAM when idle/evicted

    std::unique_ptr<ActiveRequestState> active;
};

// =============================================================================
// Full Production Server Daemon (`Qwen4Server`)
// =============================================================================

class Qwen4Server {
public:
    Qwen4Server(const ServeConfig& cfg, std::unique_ptr<IServeBackend> backend)
        : cfg_(cfg), backend_(std::move(backend)) {}

    ~Qwen4Server() {
        stop_network();
    }

    void start() {
        backend_->init(cfg_);

        const int ns = backend_->max_slots();
        slots_.resize(size_t(ns));
        for (int i = 0; i < ns; ++i) {
            slots_[size_t(i)].slot_id = i;
            slots_[size_t(i)].state   = SlotLifecycle::IdleClean;
        }

        if (const char* bsk = std::getenv("QWEN4_BATCH_SPEC_K"); bsk && bsk[0]) {
            const int v = std::atoi(bsk);
            if (v == 0 || v == 1 || v == 3 || v == 5 || v == 7) batch_spec_k_override_ = v;
        }
        if (const char* av = std::getenv("QWEN4_SERVE_ADAPTIVE_V"); av && av[0]) {
            adaptive_v_on_ = (std::atoi(av) != 0);
        }
        if (const char* ti = std::getenv("QWEN4_SERVE_TILE_INTERLEAVE"); ti && ti[0]) {
            tile_interleave_on_ = (std::atoi(ti) != 0);
        }
        if (const char* ps = std::getenv("QWEN4_SERVE_PF_SLICE_TOKS"); ps && ps[0]) {
            const size_t v = size_t(std::max(512, std::atoi(ps)));
            pf_slice_toks_concurrent_ = v;
            pf_slice_toks_solo_       = std::max<size_t>(v, 8192u);
        }
        if (const char* cb = std::getenv("QWEN4_SERVE_CIRCUIT_BREAKER"); cb && cb[0]) {
            cb_abort_on_loop_ = (std::atoi(cb) != 0);
        }
        if (const char* rg = std::getenv("QWEN4_SERVE_RESTORE_GATE"); rg && rg[0]) {
            restore_gate_on_ = (std::atoi(rg) != 0);
        }

        if (!cfg_.mock_mode && cfg_.warmup) {
            warmup_plans(ns);
        }

        if (cfg_.prefix_cache && cfg_.kv_ram_gb > 0ull) {
            Qwen4KvStoreConfig kcfg;
            kcfg.ram_cap_bytes        = cfg_.kv_ram_gb << 30;
            kcfg.freelist_cap_bytes   = std::min<uint64_t>(12ull << 30, std::max<uint64_t>(256ull << 20, kcfg.ram_cap_bytes / 4ull));
            kcfg.ssd_dir              = (cfg_.kv_ssd_gb > 0ull) ? cfg_.kv_ssd_dir : "";
            kcfg.ssd_cap_bytes        = cfg_.kv_ssd_gb << 30;
            kcfg.spill_headroom_bytes = std::min<uint64_t>(4ull << 30, std::max<uint64_t>(256ull << 20, kcfg.ram_cap_bytes / 4ull));
            kcfg.non_blocking_spill   = true;
            kcfg.verbose              = cfg_.verbose;
            kv_store_ = std::make_unique<Qwen4TieredKvStore>(kcfg);
        }

        setup_listen_socket();
        io_thread_ = std::thread([this]() { io_loop(); });

        if (cfg_.verbose) {
            std::printf("[qwen4_serve] Listening on unix://%s | spec=%s (mtp_k=%d, batch_k=%d) | max_slots=%d | kv_cap=%u | buddy=%s | prefix_cache=%s | kv_ram=%lluGiB kv_ssd=%lluGiB ckpt=%u\n",
                        cfg_.sock_path.c_str(), spec_mode_str(cfg_.spec_mode), cfg_.mtp_k, batch_spec_k_override_,
                        ns, backend_->kv_cap(), backend_->dynamic_kv_pool() ? "on" : "off",
                        cfg_.prefix_cache ? "on" : "off",
                        static_cast<unsigned long long>(kv_store_ ? cfg_.kv_ram_gb : 0ull),
                        static_cast<unsigned long long>((kv_store_ && kv_store_->ssd_enabled()) ? cfg_.kv_ssd_gb : 0ull),
                        cfg_.kv_ckpt_step);
            std::fflush(stdout);
        }

        scheduler_loop();
        stop_network();
    }

private:
    // Pre-compile shared PrefillChunkTemplates (128, 1024, 2048, 4096) and primary slot Decode/Spec/Commit
    // DirectPlans once at startup so request #1 runs at steady-state TTFT & decode throughput.
    void warmup_plans(int ns) {
        const double t0 = now_ms();
        // Diverse deterministic token sequence so multi-expert MoE wave plans (4K & 8K) & QSA sparse/G=1 plans compile at startup!
        std::vector<int32_t> dummy(8192);
        for (size_t i = 0; i < dummy.size(); ++i) {
            dummy[i] = int32_t(260u + ((uint32_t(i) * 7919u + 13u) % 30000u));
        }
        const bool use_df = (cfg_.spec_mode == SpecMode::DFlash2 && backend_->has_dflash2());

        // 1. Shared slot-agnostic PrefillChunkTemplates (128..4096, 8K Mega-Chunk, sparse UG, V5 G=1 Direct Attn) + DFlash2
        {
            PrefillResult pf{};
            backend_->prefill(0, dummy.data(), 128, use_df, &pf, false);
            if (use_df) {
                std::array<int32_t, 7> dd{};
                (void)backend_->dflash2_update_and_draft(0, 0, dummy[0], dd.data(), UINT32_MAX);
            }
            backend_->reset_slot(0);
            backend_->prefill(0, dummy.data(), 256, false, &pf, false);
            backend_->reset_slot(0);
            backend_->prefill(0, dummy.data(), 512, false, &pf, false);
            backend_->reset_slot(0);
            backend_->prefill(0, dummy.data(), 1024, false, &pf, false);
            backend_->reset_slot(0);
            backend_->prefill(0, dummy.data(), 2048, false, &pf, false);
            backend_->reset_slot(0);
            // Warm 4K V5 path (dense + sparse bitm2b + 4K V5 MoE, including a mildly skewed repeat pass so req #1 hits warm 109ms!)
            backend_->prefill(0, dummy.data(), 4096, use_df, &pf, false);
            if (backend_->kv_cap() >= 8192u) {
                backend_->prefill(0, dummy.data(), 1, false, &pf, false);
                backend_->prefill(0, dummy.data(), 4, false, &pf, false);
                backend_->prefill(0, dummy.data(), 8, false, &pf, false);
                backend_->reset_slot(0);
                // Mildly skewed 4K natural-prose-like pattern so skewed MoE profiles & caches are hot on req #1
                std::vector<int32_t> skew4k(4096);
                for (size_t i = 0; i < skew4k.size(); ++i) skew4k[i] = dummy[i & 255u];
                backend_->prefill(0, skew4k.data(), 4096, use_df, &pf, false);
                backend_->reset_slot(0);
                // Warm 8K Hybrid Mega-Chunk (V5 MoE 8K + per-layer HBM GDN/QSA_C/pre8 + Bitm2B/UG/Q8/g1_mega);
                // then CPU-precompile all remaining layer-shared Q8-S16K-HBM & g1_mega buckets up to 512K (0 ms cold tax on req #1!).
                backend_->prefill(0, dummy.data(), 6000, use_df, &pf, false);
                backend_->reset_slot(0);
                backend_->prefill(0, dummy.data(), 8192, use_df, &pf, false);
                if (backend_->kv_cap() >= 16384u) {
                    // Warms UG sparse QSA (8K..16K)
                    backend_->prefill(0, dummy.data(), 8192, false, &pf, false);
                }
                if (backend_->kv_cap() >= 32768u) {
                    // Warms 8K Q8+g1_mega (16K..24K) + 4K & 512 g1_mega tail (24K..28.5K)
                    backend_->prefill(0, dummy.data(), 8192, false, &pf, false);
                    backend_->prefill(0, dummy.data(), 4096, false, &pf, false);
                    backend_->prefill(0, dummy.data(), 512, false, &pf, false);
                } else if (backend_->kv_cap() >= 24576u) {
                    backend_->prefill(0, dummy.data(), 4096, false, &pf, false);
                    backend_->prefill(0, dummy.data(), 512, false, &pf, false);
                }
                backend_->warmup_v5_long_ctx_plans(524288u);
            }
            backend_->reset_slot(0);
        }

        // 2. Primary single-slot decode + speculative rollback plans on slots 0..min(ns, 2)-1
        const int warm_slots = std::min(ns, 2);
        const int T_ver = use_df ? 8 : ((cfg_.spec_mode == SpecMode::Mtp) ? (cfg_.mtp_k + 1) : 1);
        for (int s = 0; s < warm_slots; ++s) {
            StepResult sr{};
            backend_->decode_verify_step(s, dummy.data(), 1, /*commit_all=*/true, false, &sr, false);
            if (T_ver > 1) {
                for (int a = 1; a <= T_ver; ++a) {
                    backend_->decode_verify_step(s, dummy.data(), T_ver, /*commit_all=*/false, false, &sr, false);
                    (void)backend_->commit_speculative(s, a, T_ver);
                }
                if (use_df && s == 0) {
                    std::array<int32_t, 7> dd{};
                    for (int t_w : {4, 6, 8}) {
                        if (t_w != T_ver) {
                            backend_->decode_verify_step(s, dummy.data(), t_w, /*commit_all=*/false, false, &sr, false);
                            (void)backend_->commit_speculative(s, 1, t_w);
                            backend_->decode_verify_step(s, dummy.data(), t_w, /*commit_all=*/false, false, &sr, false);
                            (void)backend_->commit_speculative(s, t_w, t_w);
                        }
                        // Precompile overlapped C=1 DFlash2 head+commit plan for t_w in {4, 6, 8}
                        backend_->decode_verify_step(s, dummy.data(), t_w, /*commit_all=*/false, true, &sr, false);
                        (void)backend_->commit_speculative(s, 1, t_w);
                        (void)backend_->dflash2_update_and_draft(s, 1, dummy[0], dd.data(), UINT32_MAX);
                    }
                } else if (cfg_.spec_mode == SpecMode::Mtp && backend_->has_mtp_kv() && s == 0) {
                    std::array<int32_t, 7> dd{};
                    if (T_ver != 4) {
                        for (int a = 1; a <= 4; ++a) {
                            backend_->decode_verify_step(s, dummy.data(), 4, /*commit_all=*/false, false, &sr, false);
                            (void)backend_->commit_speculative(s, a, 4);
                        }
                    }
                    // Pre-compile ALL C=1 overlapped MTP plans (`c_w = 1..T_ver`) for both greedy and stochastic Top-64!
                    SamplingParams warm_sp_mtp{};
                    warm_sp_mtp.temperature = 0.7f;
                    warm_sp_mtp.top_k       = 20;
                    std::array<SparseProbDist, 7> warm_qd{};
                    for (int c_w = 1; c_w <= T_ver; ++c_w) {
                        backend_->decode_verify_step(s, dummy.data(), T_ver, /*commit_all=*/false, false, &sr, false);
                        (void)backend_->commit_speculative(s, c_w, T_ver);
                        (void)backend_->mtp_prefill_and_draft(s, dummy.data(), c_w, cfg_.mtp_k, dd.data(), false);
                        if (backend_->supports_gpu_topk64()) {
                            backend_->decode_verify_step(s, dummy.data(), T_ver, /*commit_all=*/false, false, &sr, false);
                            (void)backend_->commit_speculative(s, c_w, T_ver);
                            (void)backend_->mtp_prefill_and_draft(s, dummy.data(), c_w, cfg_.mtp_k, dd.data(), false,
                                                                  &warm_sp_mtp, warm_qd.data());
                        }
                    }
                }
            }
            backend_->reset_slot(s);
        }

        // 3. Batched multi-slot decode + batched speculative verify/commit plans (`B=4/8`, `T=1/4/6/8`, Hybrid MoE + Top-64 V3 + DFlash2)
        if (backend_->supports_batched_decode() && ns >= 2) {
            SamplingParams warm_sp{};
            warm_sp.temperature = 0.7f;
            warm_sp.top_k       = 20;
            auto warm_batch = [&](int B, int T_slot, bool is_spec, bool use_tk64) {
                if (B > ns || B < 2) return;
                const size_t bu = static_cast<size_t>(B);
                std::vector<BatchDecodeSlotReq> reqs(bu);
                std::vector<int> sids(bu), accs(bu, 1);
                for (int bi = 0; bi < B; ++bi) {
                    sids[size_t(bi)]           = bi;
                    reqs[size_t(bi)].slot_id   = bi;
                    reqs[size_t(bi)].tokens    = dummy.data() + size_t(bi) * 16u;
                    reqs[size_t(bi)].T         = T_slot;
                    reqs[size_t(bi)].commit_all = !is_spec;
                    reqs[size_t(bi)].capture_dflash_taps = is_spec && use_df;
                    reqs[size_t(bi)].use_topk64 = use_tk64;
                    reqs[size_t(bi)].sp         = warm_sp;
                }
                std::vector<StepResult> outs;
                backend_->decode_batch_step(reqs, outs);
                if (is_spec) {
                    (void)backend_->commit_speculative_batch(sids, accs, T_slot);
                    if (use_df && !use_tk64) {
                        std::vector<BatchDFlash2LaneReq> bdf(bu);
                        for (int bi = 0; bi < B; ++bi) {
                            bdf[size_t(bi)].slot_id       = bi;
                            bdf[size_t(bi)].lane_row_off  = bi * T_slot;
                            bdf[size_t(bi)].n_accepted    = 1;
                            bdf[size_t(bi)].anchor_token  = dummy[size_t(bi) * 16u];
                            bdf[size_t(bi)].ctx_start_pos = 0u;
                        }
                        std::vector<DFlash2BatchLaneOut> bdf_outs;
                        (void)backend_->dflash2_update_and_draft_batch(bdf, bdf_outs);
                    } else if (cfg_.spec_mode == SpecMode::Mtp && !use_tk64 && (T_slot == 2 || T_slot == 4 || T_slot == 6)) {
                        std::vector<BatchMtpLaneReq> bmtp(bu);
                        for (int bi = 0; bi < B; ++bi) {
                            bmtp[size_t(bi)].slot_id           = bi;
                            bmtp[size_t(bi)].lane_row_off      = bi * T_slot;
                            bmtp[size_t(bi)].n_accepted        = 1;
                            bmtp[size_t(bi)].shifted_tokens[0] = dummy[size_t(bi) * 16u];
                            bmtp[size_t(bi)].skip_draft        = false;
                        }
                        std::vector<std::array<int32_t, 7>> bmtp_outs;
                        (void)backend_->mtp_update_and_draft_batch(bmtp, T_slot, std::min(5, T_slot - 1), bmtp_outs);
                    }
                }
                for (int bi = 0; bi < B; ++bi) backend_->reset_slot(bi);
            };
            const int b_hi = std::min(ns, 8);
            warm_batch(b_hi, 1, /*is_spec=*/false, /*use_tk64=*/false);
            if (backend_->supports_gpu_topk64()) {
                warm_batch(b_hi, 1, /*is_spec=*/false, /*use_tk64=*/true);
            }
            if (cfg_.spec_mode == SpecMode::Mtp && backend_->has_mtp_kv()) {
                const int mtp_tw = (cfg_.mtp_k >= 5) ? 6 : ((cfg_.mtp_k >= 3) ? 4 : 2);
                if (b_hi * mtp_tw <= 64) {
                    warm_batch(b_hi, mtp_tw, /*is_spec=*/true, /*use_tk64=*/false);
                    if (backend_->supports_gpu_topk64()) {
                        warm_batch(b_hi, mtp_tw, /*is_spec=*/true, /*use_tk64=*/true);
                    }
                }
                if (mtp_tw != 4 && b_hi * 4 <= 64) {
                    warm_batch(b_hi, 4, /*is_spec=*/true, /*use_tk64=*/false);
                    if (backend_->supports_gpu_topk64()) {
                        warm_batch(b_hi, 4, /*is_spec=*/true, /*use_tk64=*/true);
                    }
                }
                if (ns >= 4 && b_hi != 4) {
                    warm_batch(4, mtp_tw, /*is_spec=*/true, /*use_tk64=*/false);
                    if (backend_->supports_gpu_topk64()) {
                        warm_batch(4, mtp_tw, /*is_spec=*/true, /*use_tk64=*/true);
                    }
                }
            }
            if (use_df) {
                for (int t_warm : {4, 6, 8}) {
                    if (b_hi * t_warm > 64) continue;
                    warm_batch(b_hi, t_warm, /*is_spec=*/true, /*use_tk64=*/false);
                    if (backend_->supports_gpu_topk64()) {
                        warm_batch(b_hi, t_warm, /*is_spec=*/true, /*use_tk64=*/true);
                    }
                }
                if (ns >= 4 && b_hi != 4) {
                    for (int t_warm : {4, 8}) {
                        warm_batch(4, t_warm, /*is_spec=*/true, /*use_tk64=*/false);
                        if (backend_->supports_gpu_topk64()) {
                            warm_batch(4, t_warm, /*is_spec=*/true, /*use_tk64=*/true);
                        }
                    }
                }
                // Warm Batched DFlash2 chains (`B=b_hi` and `B=4`, BOTH ctx_stride=4 and ctx_stride=8)
                // so first wave has zero DFlash2 plan compile across K=3/5/7!
                auto warm_bdf = [&](int B_df, int n_acc) {
                    if (B_df < 2 || B_df > ns) return;
                    const size_t bu = static_cast<size_t>(B_df);
                    std::vector<BatchDFlash2LaneReq> bdf(bu);
                    for (int bi = 0; bi < B_df; ++bi) {
                        bdf[size_t(bi)].slot_id       = bi;
                        bdf[size_t(bi)].lane_row_off  = bi * n_acc;
                        bdf[size_t(bi)].n_accepted    = n_acc;
                        bdf[size_t(bi)].anchor_token  = dummy[size_t(bi) * 16u];
                        bdf[size_t(bi)].ctx_start_pos = 0u;
                    }
                    std::vector<DFlash2BatchLaneOut> bdf_outs;
                    (void)backend_->dflash2_update_and_draft_batch(bdf, bdf_outs);
                    for (int bi = 0; bi < B_df; ++bi) backend_->reset_slot(bi);
                };
                warm_bdf(b_hi, 4);
                warm_bdf(b_hi, 8);
                if (ns >= 4 && b_hi != 4) {
                    warm_bdf(4, 4);
                    warm_bdf(4, 8);
                }
            }
        }

        metrics_.hbm_pool_plans.store(backend_->hbm_pool_plans(), std::memory_order_relaxed);
        metrics_.hbm_pool_used_bytes.store(backend_->hbm_pool_used_bytes(), std::memory_order_relaxed);
        if (cfg_.verbose) {
            std::printf("[qwen4_serve] Startup plan warmup complete (pf=128..4096; single=0..%d; batch_B=%d) in %.2f s\n",
                        warm_slots - 1, std::min(ns, 8), (now_ms() - t0) * 1e-3);
            std::printf("[qwen4_serve] PlanCache[startup]: %s\n", backend_->plan_cache_summary().c_str());
            std::fflush(stdout);
        }
    }

    // -------------------------------------------------------------------------
    // Unix Domain Socket Setup & Non-Blocking Network I/O Thread
    // -------------------------------------------------------------------------
    void setup_listen_socket() {
        ::unlink(cfg_.sock_path.c_str());
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket(AF_UNIX) failed: " + std::string(std::strerror(errno)));
        }

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg_.sock_path.size() >= sizeof(addr.sun_path)) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("Unix socket path too long: " + cfg_.sock_path);
        }
        std::strncpy(addr.sun_path, cfg_.sock_path.c_str(), sizeof(addr.sun_path) - 1);

        if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            const int e = errno;
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind(" + cfg_.sock_path + ") failed: " + std::string(std::strerror(e)));
        }
        (void)::chmod(cfg_.sock_path.c_str(), 0666);

        if (::listen(listen_fd_, 64) != 0) {
            const int e = errno;
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("listen() failed: " + std::string(std::strerror(e)));
        }
        const int fl = ::fcntl(listen_fd_, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(listen_fd_, F_SETFL, fl | O_NONBLOCK);
    }

    void stop_network() {
        g_stop_signal.store(true, std::memory_order_release);
        queue_cv_.notify_all();
        if (io_thread_.joinable()) {
            io_thread_.join();
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (!cfg_.sock_path.empty()) {
            ::unlink(cfg_.sock_path.c_str());
        }
    }

    struct IoClient {
        std::shared_ptr<ClientConn> conn;
        bool has_job = false;  // true once MSG_GENERATE has been handed to GPU scheduler
    };

    void io_loop() {
        std::vector<IoClient> clients;
        std::vector<struct pollfd> pfds;
        std::vector<uint8_t> payload;

        while (!g_stop_signal.load(std::memory_order_acquire)) {
            // Reap clients whose GPU job has finished sending MSG_DONE
            clients.erase(std::remove_if(clients.begin(), clients.end(),
                [](const IoClient& c) {
                    return !c.conn || (c.has_job && c.conn->done_sent.load(std::memory_order_acquire));
                }),
                clients.end());

            pfds.clear();
            pfds.reserve(1 + clients.size());
            pfds.push_back({listen_fd_, POLLIN, 0});
            for (const auto& c : clients) {
                pfds.push_back({c.conn->fd, POLLIN | POLLERR | POLLHUP, 0});
            }

            const int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 20);
            if (rc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (rc == 0) continue;

            // 1. Accept all newly arrived connections
            if ((pfds[0].revents & POLLIN) != 0) {
                while (true) {
                    const int cfd = ::accept(listen_fd_, nullptr, nullptr);
                    if (cfd < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                        break;
                    }
                    // Keep client socket blocking with generous send/recv timeout for clean full-frame reads
                    struct timeval tv{};
                    tv.tv_sec  = 30;
                    tv.tv_usec = 0;
                    (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                    (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                    clients.push_back({std::make_shared<ClientConn>(cfd), false});
                }
            }

            // 2. Process events on existing connections
            for (size_t i = 0; i < clients.size() && (i + 1) < pfds.size(); ++i) {
                const short ev = pfds[i + 1].revents;
                if (ev == 0) continue;
                auto& cli = clients[i];
                if (!cli.conn) continue;

                if ((ev & (POLLERR | POLLHUP)) != 0 && (ev & POLLIN) == 0) {
                    cli.conn->cancelled.store(true, std::memory_order_release);
                    if (!cli.has_job) cli.conn.reset();
                    continue;
                }

                if ((ev & POLLIN) != 0) {
                    uint32_t mtype = 0u;
                    if (!proto_recv_frame(cli.conn->fd, mtype, payload)) {
                        // Clean EOF or broken connection -> cancel any running request!
                        cli.conn->cancelled.store(true, std::memory_order_release);
                        if (!cli.has_job) cli.conn.reset();
                        continue;
                    }

                    if (mtype == MSG_PING) {
                        const std::string json = metrics_.build_pong_json(
                            cfg_, backend_->total_hbm_gib(), kv_store_.get(),
                            backend_->dynamic_kv_pool(), backend_->kv_pool_free_units());
                        {
                            std::lock_guard<std::mutex> lk(cli.conn->write_mtx);
                            (void)proto_send_pong_json(cli.conn->fd, json);
                        }
                        if (!cli.has_job) {
                            // Keep connection open in case client sends another frame, or EOF will clean it up.
                        }
                    } else if (mtype == MSG_GENERATE) {
                        GenerateRequest greq{};
                        if (!decode_generate(payload, greq)) {
                            DoneMessage dm{};
                            dm.finish_reason = FINISH_ERROR;
                            dm.err_msg       = "Malformed MSG_GENERATE frame";
                            (void)cli.conn->send_done(dm);
                            cli.conn.reset();
                            continue;
                        }
                        cli.conn->req_id = greq.req_id;
                        cli.has_job      = true;
                        {
                            std::lock_guard<std::mutex> lk(queue_mtx_);
                            pending_queue_.push_back(PendingJob{cli.conn, std::move(greq), now_ms()});
                            has_pending_.store(true, std::memory_order_release);
                            metrics_.pending_queue.store(static_cast<uint32_t>(pending_queue_.size()),
                                                         std::memory_order_relaxed);
                        }
                        queue_cv_.notify_one();
                    } else if (mtype == MSG_CANCEL) {
                        uint64_t cid = 0ull;
                        if (decode_cancel(payload, cid)) {
                            // Cancel this connection's request AND scan pending queue for matching req_id
                            cli.conn->cancelled.store(true, std::memory_order_release);
                            {
                                std::lock_guard<std::mutex> lk(queue_mtx_);
                                for (auto& pj : pending_queue_) {
                                    if (pj.req.req_id == cid && pj.conn) {
                                        pj.conn->cancelled.store(true, std::memory_order_release);
                                    }
                                }
                            }
                            queue_cv_.notify_one();
                        }
                    } else if (mtype == MSG_SHUTDOWN) {
                        const std::string bye = "{\"shutting_down\":true}";
                        {
                            std::lock_guard<std::mutex> lk(cli.conn->write_mtx);
                            (void)proto_send_pong_json(cli.conn->fd, bye);
                        }
                        g_stop_signal.store(true, std::memory_order_release);
                        queue_cv_.notify_all();
                        cli.conn.reset();
                        break;
                    } else {
                        // Unknown frame type -> drop connection cleanly
                        cli.conn->cancelled.store(true, std::memory_order_release);
                        if (!cli.has_job) cli.conn.reset();
                    }
                }
            }
        }

        // Mark all in-flight connections cancelled on daemon shutdown
        for (auto& c : clients) {
            if (c.conn) c.conn->cancelled.store(true, std::memory_order_release);
        }
    }

    // -------------------------------------------------------------------------
    // Main GPU Scheduler Loop (Continuous Multi-Slot Prefill + Streaming Decode)
    // -------------------------------------------------------------------------
    void scheduler_loop() {
        size_t rr_cursor = 0;
        bool idle_grace_done = false;

        while (!g_stop_signal.load(std::memory_order_acquire)) {
            // 1. Check active & prefilling slots for mid-stream client cancellations
            drain_cancellations();

            // 2. Admit queued requests into available slots (non-blocking: transitions to Prefilling!)
            if (admit_pending_requests()) {
                idle_grace_done = false;
            }

            // 3. Collect decoding (Active) and prefilling (Prefilling) slots
            std::vector<int> decoding_ids;
            std::vector<PrefillSlotCandidate> pf_cands;
            decoding_ids.reserve(slots_.size());
            pf_cands.reserve(slots_.size());
            for (const auto& s : slots_) {
                if (s.state == SlotLifecycle::Active && s.active) {
                    decoding_ids.push_back(s.slot_id);
                } else if (s.state == SlotLifecycle::Prefilling && s.active) {
                    const size_t plen = s.active->req.prompt_ids.size();
                    const size_t rem  = (plen > s.active->pf_cur_pos) ? (plen - s.active->pf_cur_pos) : 0u;
                    pf_cands.push_back(PrefillSlotCandidate{
                        s.slot_id, rem, s.active->pf_slices_skipped, s.active->arrive_seq});
                }
            }
            metrics_.active_slots.store(static_cast<uint32_t>(decoding_ids.size() + pf_cands.size()),
                                        std::memory_order_relaxed);

            if (decoding_ids.empty() && pf_cands.empty()) {
                lane_sched_.reset_debt();
                // Inspect background housekeeping work:
                //   - LRU-first dirty IdleWarm slot needing preemptible Tier-1 RAM KV_SAVE
                //   - Proactive pre-cleaning up to 6 IdleClean slots (pre-zeroed with 64K buddy blocks ->
                //     0.0 ms reset_slot & 0.0 ms eviction KV_SAVE on incoming cold TTFT!)
                int offload_sid = -1;
                uint64_t offload_lu = UINT64_MAX;
                int n_clean = 0, n_warm = 0;
                int lru_vic = -1;
                uint64_t best_lu = UINT64_MAX;
                for (const auto& s : slots_) {
                    if (s.state == SlotLifecycle::IdleClean) {
                        ++n_clean;
                    } else if (s.state == SlotLifecycle::IdleWarm) {
                        ++n_warm;
                        if (s.needs_kv_offload && kv_store_ && cfg_.prefix_cache) {
                            if (s.last_used < offload_lu) {
                                offload_lu = s.last_used;
                                offload_sid = s.slot_id;
                            }
                        } else if (!s.needs_kv_offload && s.last_used < best_lu) {
                            best_lu = s.last_used;
                            lru_vic = s.slot_id;
                        }
                    }
                }
                const bool need_preclean = (n_clean < 8 && n_warm >= 8 && lru_vic >= 0);
                const bool has_bg_work   = need_preclean || (offload_sid >= 0);

                // Short 50 ms idle grace period ONCE after going idle (avoids interrupting tight bursts),
                // then drain pre-cleaning & chunk-preemptible (<= 2.5 ms via `has_pending_`) LRU KV_SAVE
                // back-to-back without multi-second sleeps between slots!
                bool has_pending = false;
                {
                    std::unique_lock<std::mutex> lk(queue_mtx_);
                    has_pending = !pending_queue_.empty();
                    if (!has_pending && !g_stop_signal.load(std::memory_order_acquire)) {
                        if (!idle_grace_done) {
                            queue_cv_.wait_for(lk, std::chrono::milliseconds(50));
                            has_pending = !pending_queue_.empty();
                            if (!has_pending) idle_grace_done = true;
                        } else if (!has_bg_work) {
                            queue_cv_.wait_for(lk, std::chrono::milliseconds(1000));
                            has_pending = !pending_queue_.empty();
                        }
                    }
                }
                if (has_pending || g_stop_signal.load(std::memory_order_acquire)) {
                    idle_grace_done = false;
                    continue;
                }
                // 1. Pre-clean already-offloaded LRU slot first so incoming requests always find IdleClean!
                if (need_preclean) {
                    safe_reset_slot(lru_vic, /*offload_before_reset=*/false);
                    if (backend_->dynamic_kv_pool() && backend_->slot_kv_cap(lru_vic) < 65536u) {
                        (void)backend_->ensure_slot_kv_cap(lru_vic, 65536u);
                    }
                    continue;
                }
                // 2. Opportunistically offload oldest dirty IdleWarm slot (preemptible every 32 MiB / <= 2.5 ms!)
                if (offload_sid >= 0) {
                    auto& os = slots_[size_t(offload_sid)];
                    const bool did_save = save_slot_to_kv_store(os, /*overwrite=*/false, &has_pending_);
                    if (did_save || !has_pending_.load(std::memory_order_acquire)) {
                        os.needs_kv_offload = false;
                    }
                    if (has_pending_.load(std::memory_order_acquire)) {
                        idle_grace_done = false;
                    }
                    continue;
                }
                continue;
            }

            idle_grace_done = false;
            // 4. Tile-Interleaved Prefill + Continuous-Batching Decode (`Qwen4LaneScheduler`):
            //    - Solo / fresh-burst prefill (`decoding_ids.empty()`): runs uninterrupted with 0 overhead.
            //    - Mixed prefill + decode: alternates bounded 4K/8K prefill slices (SRPT + patience=16 aging)
            //      with proportional `owed_decode_us` batched decode rounds (`B=2..16`), eliminating 10-19s ITL stalls!
            if (lane_sched_.should_run_prefill_slice(pf_cands.size(), decoding_ids.size())) {
                const int pick_sid = Qwen4LaneScheduler::pick_prefill_slot(pf_cands);
                if (pick_sid >= 0) {
                    for (const auto& c : pf_cands) {
                        auto& sl = slots_[size_t(c.slot_id)];
                        if (sl.active) {
                            if (c.slot_id == pick_sid) sl.active->pf_slices_skipped = 0u;
                            else                       sl.active->pf_slices_skipped += 1u;
                        }
                    }
                    const double t_pf0 = now_us();
                    step_prefill_slice(slots_[size_t(pick_sid)], decoding_ids.size());
                    const double slice_us = std::max(1.0, now_us() - t_pf0);
                    lane_sched_.record_prefill_slice(slice_us, pf_cands.size(), decoding_ids.size());
                    metrics_.pf_slices_interleaved.store(lane_sched_.slices_interleaved(), std::memory_order_relaxed);
                }
            } else if (!decoding_ids.empty()) {
                const double t_dec0 = now_us();
                step_active_batch(decoding_ids, rr_cursor);
                lane_sched_.record_decode_step(std::max(1.0, now_us() - t_dec0));
            }
        }

        // Clean shutdown: send FINISH_CANCEL to any remaining active or prefilling requests
        for (auto& s : slots_) {
            if (is_slot_busy(s.state) && s.active) {
                finish_slot(s, FINISH_CANCEL, "Server shutting down");
            }
        }
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            while (!pending_queue_.empty()) {
                auto pj = std::move(pending_queue_.front());
                pending_queue_.pop_front();
                if (pj.conn) {
                    DoneMessage dm{};
                    dm.req_id        = pj.req.req_id;
                    dm.finish_reason = FINISH_CANCEL;
                    dm.prompt_tokens = static_cast<uint32_t>(pj.req.prompt_ids.size());
                    dm.err_msg       = "Server shutting down";
                    (void)pj.conn->send_done(dm);
                }
            }
            metrics_.pending_queue.store(0u, std::memory_order_relaxed);
        }
    }

    void drain_cancellations() {
        for (auto& s : slots_) {
            if (is_slot_busy(s.state) && s.active &&
                s.active->conn->cancelled.load(std::memory_order_acquire)) {
                finish_slot(s, FINISH_CANCEL, "");
            }
        }
    }

    int count_active_slots() const noexcept {
        int c = 0;
        for (const auto& s : slots_) {
            if (is_slot_busy(s.state)) ++c;
        }
        return c;
    }

    // Pick best idle slot for `prompt_ids`:
    //   1) Longest strict warm prefix hit in HBM (multi-turn chat reuse!) if compatible with spec mode
    //   2) IdleClean slot (zero reset_slot() cost & never disturbs active DFlash2 owner!)
    //   3) LRU IdleWarm slot (evicted via reset_slot())
    // Returns slot_id >= 0, and sets `out_prefix_hit_len` (> 0 iff warm reuse applies).
    int acquire_slot_for_prompt(const std::vector<int32_t>& prompt_ids,
                                SpecMode desired_spec,
                                size_t& out_prefix_hit_len) {
        out_prefix_hit_len = 0;

        // 1. Check warm multi-turn prefix reuse (`warm.committed_tokens` strictly shorter prefix of `prompt_ids`)
        if (cfg_.prefix_cache && prompt_ids.size() >= 2u) {
            int best_sid = -1;
            size_t best_len = 0;
            for (const auto& s : slots_) {
                if (s.state != SlotLifecycle::IdleWarm) continue;
                const size_t wlen = s.committed_tokens.size();
                if (wlen == 0 || wlen >= prompt_ids.size()) continue;  // need >= 1 delta token to prefill!
                if (wlen <= best_len) continue;
                // Ensure backend slot pos matches exactly
                if (backend_->slot_pos(s.slot_id) != uint32_t(wlen)) continue;
                // Compatibility checks with per-slot drafter state
                if (desired_spec == SpecMode::DFlash2 && backend_->has_dflash2()) {
                    const size_t delta_after = prompt_ids.size() - wlen;
                    if (backend_->dflash2_ctx_len(s.slot_id) != uint32_t(wlen) && delta_after < 2048u) continue;
                }
                if (desired_spec == SpecMode::Mtp) {
                    if (!s.mtp_warm_synced || prompt_ids[wlen] != s.mtp_expected_next_tok) continue;
                }
                if (std::equal(s.committed_tokens.begin(), s.committed_tokens.end(), prompt_ids.begin())) {
                    best_sid = s.slot_id;
                    best_len = wlen;
                }
            }
            if (best_sid >= 0) {
                out_prefix_hit_len = best_len;
                return best_sid;
            }
        }

        // 2. High-concurrency slot-set stability: when no prefix hit matched, prefer reusing the lowest-ID
        //    short (<1024 tok, !needs_kv_offload) IdleWarm slot over grabbing a higher-ID IdleClean slot so
        //    continuous C=8 waves stay 100% pinned to {0..7} (0-patch LRU hits!) while preserving >=1K caches!
        int first_clean = -1;
        for (const auto& s : slots_) {
            if (s.state == SlotLifecycle::IdleClean) {
                first_clean = s.slot_id;
                break;
            }
        }
        for (const auto& s : slots_) {
            if (first_clean >= 0 && s.slot_id > first_clean) break;
            if (s.state == SlotLifecycle::IdleWarm && !s.needs_kv_offload &&
                s.committed_tokens.size() < 1024u) {
                return s.slot_id;
            }
        }
        if (first_clean >= 0) return first_clean;

        // 3. Evict IdleWarm slot — prefer lowest-ID short (<1024 tok, !needs_kv_offload) slot first so
        //    continuous waves never rotate FIFO across all 16 slots (preserving long-ctx caches & LRU hits!),
        //    then LRU !needs_kv_offload, then smallest dirty slot!
        int short_low_vic = -1, clean_vic = -1, dirty_vic = -1;
        uint64_t clean_lu = UINT64_MAX, dirty_lu = UINT64_MAX;
        size_t dirty_toks = SIZE_MAX;
        for (const auto& s : slots_) {
            if (s.state != SlotLifecycle::IdleWarm) continue;
            if (!s.needs_kv_offload) {
                if (short_low_vic < 0 && s.committed_tokens.size() < 1024u) {
                    short_low_vic = s.slot_id;
                }
                if (s.last_used < clean_lu) { clean_lu = s.last_used; clean_vic = s.slot_id; }
            } else {
                const size_t ntok = s.committed_tokens.size();
                if (ntok < dirty_toks || (ntok == dirty_toks && s.last_used < dirty_lu)) {
                    dirty_toks = ntok;
                    dirty_lu   = s.last_used;
                    dirty_vic  = s.slot_id;
                }
            }
        }
        if (short_low_vic >= 0) return short_low_vic;
        return (clean_vic >= 0) ? clean_vic : dirty_vic;
    }

    int acquire_idle_slot_for_restore() const noexcept {
        for (const auto& s : slots_) {
            if (s.state == SlotLifecycle::IdleClean) return s.slot_id;
        }
        int clean_vic = -1, dirty_vic = -1;
        uint64_t clean_lu = UINT64_MAX, dirty_lu = UINT64_MAX;
        size_t dirty_toks = SIZE_MAX;
        for (const auto& s : slots_) {
            if (s.state != SlotLifecycle::IdleWarm) continue;
            if (!s.needs_kv_offload) {
                if (s.last_used < clean_lu) { clean_lu = s.last_used; clean_vic = s.slot_id; }
            } else {
                const size_t ntok = s.committed_tokens.size();
                if (ntok < dirty_toks || (ntok == dirty_toks && s.last_used < dirty_lu)) {
                    dirty_toks = ntok;
                    dirty_lu   = s.last_used;
                    dirty_vic  = s.slot_id;
                }
            }
        }
        return (clean_vic >= 0) ? clean_vic : dirty_vic;
    }

    bool save_slot_to_kv_store(const ServeSlot& slot,
                               bool overwrite = false,
                               const std::atomic<bool>* abort_flag = nullptr) {
        if (!kv_store_ || !cfg_.prefix_cache || slot.committed_tokens.empty()) return false;
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) return false;
        const int sid = slot.slot_id;
        if (backend_->slot_pos(sid) != uint32_t(slot.committed_tokens.size())) return false;
        if (!overwrite && kv_store_->has_exact(slot.committed_tokens)) return false;

        // Flush any deferred DFlash2 prefill context update during idle KV_SAVE so snapshot stores df=1 at 0 ms TTFT cost!
        (void)backend_->flush_deferred_dflash_ctx(sid);
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) return false;

        const uint32_t pos = uint32_t(slot.committed_tokens.size());
        const bool inc_df = backend_->has_dflash2() &&
                            (backend_->slot_dflash_ctx_len(sid) == pos) &&
                            (backend_->dflash2_ctx_len(sid) == pos);
        const bool inc_mtp = backend_->has_mtp_kv() && slot.mtp_warm_synced;

        try {
            const uint64_t need = backend_->slot_snapshot_bytes(sid, inc_df, inc_mtp);
            bool used_nt = false;
            const double t0 = now_ms();
            const bool saved = kv_store_->save(
                slot.committed_tokens, need,
                [&](void* dst, uint64_t cap, bool nt) -> uint64_t {
                    return backend_->export_slot_snapshot(
                        sid, slot.committed_tokens, dst, cap,
                        inc_df, inc_mtp, slot.mtp_expected_next_tok, nt, abort_flag);
                },
                overwrite, &used_nt, abort_flag);
            if (saved && cfg_.verbose) {
                const double ms = std::max(0.01, now_ms() - t0);
                const double gbps = (double(need) / double(1ull << 30)) / (ms * 1e-3);
                std::printf("[qwen4_serve] KV_SAVE slot=%d pos=%u bytes=%.1fMiB df=%d mtp=%d nt=%d time=%.1fms (%.2f GiB/s)\n",
                            sid, pos, double(need) / double(1ull << 20),
                            inc_df ? 1 : 0, inc_mtp ? 1 : 0, used_nt ? 1 : 0, ms, gbps);
                std::fflush(stdout);
            }
            return saved;
        } catch (const std::exception& e) {
            if (cfg_.verbose) {
                std::fprintf(stderr, "[qwen4_serve][WARN] KV_SAVE slot=%d pos=%u failed: %s\n",
                             sid, pos, e.what());
            }
            return false;
        }
    }

    // Ensure `sid` has a Dynamic Binary-Buddy QSA KV block of at least `min_tokens`,
    // evicting/offloading IdleClean or LRU IdleWarm slots to coalesce contiguous 128K..1M blocks if needed!
    bool ensure_buddy_capacity_for_slot(int sid, uint32_t min_tokens) {
        if (min_tokens == 0u) min_tokens = 1u;
        if (backend_->slot_kv_cap(sid) >= min_tokens) return true;
        if (!backend_->dynamic_kv_pool()) return false;
        if (backend_->ensure_slot_kv_cap(sid, min_tokens)) return true;

        while (true) {
            int vic = -1;
            // First reclaim buddy blocks held by IdleClean slots (zero eviction loss!)
            for (const auto& s : slots_) {
                if (s.slot_id != sid && s.state == SlotLifecycle::IdleClean &&
                    backend_->slot_kv_cap(s.slot_id) > 0u) {
                    vic = s.slot_id;
                    break;
                }
            }
            // Next reclaim IdleWarm slot — prefer already-offloaded (!needs_kv_offload) first
            // (largest buddy block first so 1 zero-ms eviction frees large contiguous spans),
            // then smallest dirty slot (skipping synchronous KV_SAVE for tiny <16K prompts on
            // the critical TTFT path; idle-time background offload still caches >=1K prompts!).
            if (vic < 0) {
                int clean_vic = -1, dirty_vic = -1;
                uint32_t clean_cap = 0u;
                uint64_t clean_lu = UINT64_MAX, dirty_lu = UINT64_MAX;
                size_t dirty_toks = SIZE_MAX;
                for (const auto& s : slots_) {
                    if (s.slot_id != sid && s.state == SlotLifecycle::IdleWarm) {
                        const uint32_t scap = backend_->slot_kv_cap(s.slot_id);
                        if (scap == 0u) continue;
                        if (!s.needs_kv_offload) {
                            if (scap > clean_cap || (scap == clean_cap && s.last_used < clean_lu)) {
                                clean_cap = scap;
                                clean_lu  = s.last_used;
                                clean_vic = s.slot_id;
                            }
                        } else {
                            const size_t ntok = s.committed_tokens.size();
                            if (ntok < dirty_toks || (ntok == dirty_toks && s.last_used < dirty_lu)) {
                                dirty_toks = ntok;
                                dirty_lu   = s.last_used;
                                dirty_vic  = s.slot_id;
                            }
                        }
                    }
                }
                vic = (clean_vic >= 0) ? clean_vic : dirty_vic;
            }
            if (vic < 0) break;
            if (slots_[size_t(vic)].state == SlotLifecycle::IdleWarm) {
                const bool sync_save = (slots_[size_t(vic)].committed_tokens.size() >= 16384u);
                safe_reset_slot(vic, /*offload_before_reset=*/sync_save);
            }
            backend_->release_slot_kv_block(vic);
            if (backend_->ensure_slot_kv_cap(sid, min_tokens)) return true;
        }
        return false;
    }

    // Safely reset `sid` (with per-slot isolated DFlash2 KV, resetting `sid` NEVER affects any other slot!).
    // Releases oversized (>64K) Dynamic Buddy blocks so 1M capacity coalesces back cleanly for future requests!
    void safe_reset_slot(int sid, bool offload_before_reset = false) {
        auto& s_pre = slots_[size_t(sid)];
        if (offload_before_reset && s_pre.needs_kv_offload && kv_store_ && cfg_.prefix_cache) {
            save_slot_to_kv_store(s_pre, /*overwrite=*/false);
            s_pre.needs_kv_offload = false;
        }
        backend_->reset_slot(sid);
        if (backend_->dynamic_kv_pool() && backend_->slot_kv_cap(sid) > 65536u) {
            backend_->release_slot_kv_block(sid);
        }
        auto& s = slots_[size_t(sid)];
        s.committed_tokens.clear();
        s.mtp_warm_synced       = false;
        s.mtp_expected_next_tok = -1;
        s.needs_kv_offload      = false;
        s.state = SlotLifecycle::IdleClean;
        update_slot_metrics();
    }

    void update_slot_metrics() noexcept {
        uint32_t act = 0u, warm = 0u;
        for (const auto& s : slots_) {
            if (is_slot_busy(s.state)) ++act;
            else if (s.state == SlotLifecycle::IdleWarm) ++warm;
        }
        metrics_.active_slots.store(act, std::memory_order_relaxed);
        metrics_.warm_slots.store(warm, std::memory_order_relaxed);
    }

    bool admit_pending_requests() {
        // Phase 1: Pop valid pending jobs up to available slot capacity, assign slots, and perform
        // ALL needed slot resets BEFORE running prefill on any slot in this batch!
        // That way, when C concurrent requests arrive together, slot 0 keeps DFlash2 while slots
        // 1..C-1 get isolated per-slot MTP (never wiped by a later reset_slot in the same batch!).
        struct AdmittedItem {
            int      sid            = -1;
            size_t   prefix_hit     = 0;
            bool     need_reset     = false;
            bool     from_store     = false;
            uint64_t store_entry_id = 0ull;
            PendingJob job;
        };
        static const bool pf_interleave = []() {
            const char* ev = std::getenv("QWEN4_SERVE_PF_INTERLEAVE");
            return (ev && ev[0]) ? (std::atoi(ev) != 0) : false;  // default 0: coalesce concurrent arrivals for peak B=8 eff!
        }();
        static const size_t pf_long_tok = []() {
            const char* ev = std::getenv("QWEN4_SERVE_PF_LONG_TOK");
            return (ev && ev[0]) ? size_t(std::max(256, std::atoi(ev))) : 1024u;
        }();
        const size_t active_before = size_t(count_active_slots());
        size_t admitted_long = 0u;
        size_t admitted_delta_toks = 0u;
        bool admitted_any = false;
        std::vector<int> df_prime_sids;
        df_prime_sids.reserve(16u);

        // Coalesce arrivals that land while earlier prompts in the same burst are prefilling
        // (eliminates the Req-0 vs Req-1..7 single-slot prime/decode stall with 0.0 ms cost on C=1!)
        while (!g_stop_signal.load(std::memory_order_acquire)) {
        std::vector<AdmittedItem> batch;

        while (!g_stop_signal.load(std::memory_order_acquire)) {
            if (count_active_slots() >= backend_->max_slots()) break;
            if (pf_interleave) {
                if (active_before >= 1u && (admitted_long >= 1u || admitted_delta_toks >= 2048u)) break;
                if (active_before == 0u && admitted_long >= 2u) break;
            }

            PendingJob job;
            {
                std::lock_guard<std::mutex> lk(queue_mtx_);
                if (pending_queue_.empty()) {
                    has_pending_.store(false, std::memory_order_release);
                    break;
                }
                job = std::move(pending_queue_.front());
                pending_queue_.pop_front();
                has_pending_.store(!pending_queue_.empty(), std::memory_order_release);
                metrics_.pending_queue.store(static_cast<uint32_t>(pending_queue_.size()),
                                             std::memory_order_relaxed);
            }

            if (!job.conn || job.conn->cancelled.load(std::memory_order_acquire)) {
                if (job.conn) {
                    DoneMessage dm{};
                    dm.req_id        = job.req.req_id;
                    dm.finish_reason = FINISH_CANCEL;
                    dm.prompt_tokens = static_cast<uint32_t>(job.req.prompt_ids.size());
                    (void)job.conn->send_done(dm);
                }
                metrics_.requests_cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            // Validate prompt length & token IDs
            const uint32_t kv_cap = backend_->kv_cap();
            if (job.req.prompt_ids.empty()) {
                send_error_done(job.conn, job.req.req_id, 0u, "Empty prompt_ids");
                continue;
            }
            if (job.req.prompt_ids.size() >= size_t(kv_cap)) {
                send_error_done(job.conn, job.req.req_id, static_cast<uint32_t>(job.req.prompt_ids.size()),
                                "Prompt length (" + std::to_string(job.req.prompt_ids.size()) +
                                ") exceeds ctx_cap (" + std::to_string(kv_cap) + ")");
                continue;
            }
            bool bad_tok = false;
            for (int32_t tid : job.req.prompt_ids) {
                if (tid < 0 || tid >= int32_t(Qwen4Dims::V)) { bad_tok = true; break; }
            }
            if (bad_tok) {
                send_error_done(job.conn, job.req.req_id, static_cast<uint32_t>(job.req.prompt_ids.size()),
                                "Out-of-vocabulary token ID in prompt_ids");
                continue;
            }

            // 3-Tier Prefix Lookup Priority:
            //   1) Warm HBM slot (0 ms!)
            //   2) Tier-1 Host-RAM / Tier-2 NVMe SSD store (if strictly longer than any warm HBM match!)
            //   3) Cold prefill
            size_t hbm_prefix_hit = 0;
            int sid = acquire_slot_for_prompt(job.req.prompt_ids, cfg_.spec_mode, hbm_prefix_hit);
            if (sid < 0) {
                std::lock_guard<std::mutex> lk(queue_mtx_);
                pending_queue_.push_front(std::move(job));
                has_pending_.store(true, std::memory_order_release);
                metrics_.pending_queue.store(static_cast<uint32_t>(pending_queue_.size()),
                                             std::memory_order_relaxed);
                break;
            }

            size_t prefix_hit = hbm_prefix_hit;
            bool from_store = false;
            uint64_t store_entry_id = 0ull;
            if (kv_store_ && cfg_.prefix_cache && job.req.prompt_ids.size() >= 2u) {
                const Qwen4PrefixMatch sm = kv_store_->find_longest_prefix(
                    job.req.prompt_ids, job.req.prompt_ids.size() - 1);
                if (sm.found && sm.prefix_len > hbm_prefix_hit) {
                    const size_t gain_toks = sm.prefix_len - hbm_prefix_hit;
                    const bool restore_wins = !restore_gate_on_ ||
                                              restore_gate_.should_restore(gain_toks, sm.blob_bytes, sm.on_ssd,
                                                                           metrics_.current_ema_prefill_tps());
                    if (restore_wins) {
                        if (hbm_prefix_hit > 0) {
                            const int alt = acquire_idle_slot_for_restore();
                            if (alt >= 0) sid = alt;
                        }
                        prefix_hit     = sm.prefix_len;
                        from_store     = true;
                        store_entry_id = sm.entry_id;
                    } else if (sm.on_ssd) {
                        metrics_.ssd_restore_skips.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            auto& slot = slots_[size_t(sid)];
            const bool need_reset = (!from_store && prefix_hit == 0 && slot.state != SlotLifecycle::IdleClean);
            // Reserve slot immediately so subsequent iterations in this batch pick distinct slots
            slot.state     = SlotLifecycle::Prefilling;
            slot.last_used = ++use_seq_;
            const size_t delta_toks = (job.req.prompt_ids.size() > prefix_hit)
                ? (job.req.prompt_ids.size() - prefix_hit) : 0u;
            admitted_delta_toks += delta_toks;
            if (delta_toks >= pf_long_tok) ++admitted_long;
            batch.push_back(AdmittedItem{sid, prefix_hit, need_reset, from_store, store_entry_id, std::move(job)});
        }

        if (batch.empty()) break;
        admitted_any = true;

        // Perform all required slot resets upfront before restoring/prefilling
        for (auto& item : batch) {
            if (item.need_reset) {
                const bool sync_save = (slots_[size_t(item.sid)].committed_tokens.size() >= 16384u);
                safe_reset_slot(item.sid, /*offload_before_reset=*/sync_save);
                slots_[size_t(item.sid)].state = SlotLifecycle::Prefilling;
            } else if (item.from_store) {
                if (slots_[size_t(item.sid)].needs_kv_offload &&
                    slots_[size_t(item.sid)].committed_tokens.size() >= 16384u) {
                    save_slot_to_kv_store(slots_[size_t(item.sid)], /*overwrite=*/false);
                }
                slots_[size_t(item.sid)].needs_kv_offload = false;
                if (backend_->dynamic_kv_pool() && backend_->slot_kv_cap(item.sid) > 65536u) {
                    backend_->reset_slot(item.sid);
                    backend_->release_slot_kv_block(item.sid);
                }
            }
        }

        // Phase 2: Ensure Dynamic Buddy KV capacity, restore tiered RAM/SSD snapshot (if matched),
        // assign per-slot SpecMode, and arm resumable tile-interleaved prefill (`SlotLifecycle::Prefilling`)!
        const uint32_t kv_cap = backend_->kv_cap();
        for (auto& item : batch) {
            const int sid = item.sid;
            size_t prefix_hit = item.prefix_hit;
            bool from_store = item.from_store;
            auto& slot = slots_[size_t(sid)];

            // Step 2.0: Ensure Dynamic Binary-Buddy KV block fits prompt + headroom (64K..1M live!)
            if (backend_->dynamic_kv_pool()) {
                const uint32_t headroom = std::min<uint32_t>(std::max<uint32_t>(item.job.req.max_tokens, 64u), 4096u);
                const uint32_t want_cap = std::min<uint32_t>(
                    kv_cap,
                    std::max<uint32_t>(65536u, static_cast<uint32_t>(item.job.req.prompt_ids.size()) + headroom));
                if (!ensure_buddy_capacity_for_slot(sid, want_cap)) {
                    // Active slots currently occupy the buddy pool: defer cleanly back to queue until one completes!
                    slot.state = (!item.need_reset && !from_store && !slot.committed_tokens.empty())
                                     ? SlotLifecycle::IdleWarm
                                     : SlotLifecycle::IdleClean;
                    {
                        std::lock_guard<std::mutex> lk(queue_mtx_);
                        pending_queue_.push_front(std::move(item.job));
                        has_pending_.store(true, std::memory_order_release);
                        metrics_.pending_queue.store(static_cast<uint32_t>(pending_queue_.size()),
                                                     std::memory_order_relaxed);
                    }
                    update_slot_metrics();
                    continue;
                }
            }

            // Step 2a: If matched in Tier-1 Host-RAM or Tier-2 NVMe SSD, pin & import into HBM!
            SpecMode eff_spec = cfg_.spec_mode;
            bool store_restored = false;
            if (from_store && kv_store_) {
                auto view = kv_store_->acquire_for_restore(item.store_entry_id);
                if (view.valid() && view.header().pos == uint32_t(prefix_hit)) {
                    const uint64_t delta_after = item.job.req.prompt_ids.size() - prefix_hit;
                    bool want_restore_df = false;
                    if (eff_spec == SpecMode::DFlash2) {
                        if (!backend_->has_dflash2()) {
                            eff_spec = backend_->has_mtp_kv() ? SpecMode::Mtp : SpecMode::None;
                        } else {
                            const bool blob_has_df = ((view.header().flags & kQ4KvFlagDFlash2) != 0u) &&
                                                     (view.header().dflash_ctx_len == view.header().pos);
                            if (blob_has_df) {
                                want_restore_df = true;
                            } else if (delta_after >= 2048u) {
                                want_restore_df = false;
                            } else {
                                eff_spec = SpecMode::None;
                            }
                        }
                    }

                    const bool want_restore_mtp = (eff_spec == SpecMode::Mtp) && backend_->has_mtp_kv() &&
                                                  ((view.header().flags & kQ4KvFlagMtpKv) != 0u);
                    SlotRestoreInfo rinfo{};
                    try {
                        backend_->import_slot_snapshot(sid, view.data(), view.blob_bytes(),
                                                       want_restore_df, want_restore_mtp, &rinfo);
                        const double tot_ms = view.promote_ms() + rinfo.elapsed_ms;
                        kv_store_->record_restore_ms(tot_ms);
                        slot.committed_tokens.assign(item.job.req.prompt_ids.begin(),
                                                     item.job.req.prompt_ids.begin() + prefix_hit);
                        slot.mtp_warm_synced       = rinfo.restored_mtp;
                        slot.mtp_expected_next_tok = rinfo.mtp_expected_next_tok;
                        slot.needs_kv_offload      = false;
                        if (eff_spec == SpecMode::Mtp &&
                            (!slot.mtp_warm_synced ||
                             item.job.req.prompt_ids[prefix_hit] != slot.mtp_expected_next_tok)) {
                            eff_spec = SpecMode::None;
                        }
                        store_restored = true;
                        if (cfg_.verbose) {
                            const double eff_ktps = (tot_ms > 0.01) ? (double(prefix_hit) / tot_ms) : 0.0;
                            std::printf("[qwen4_serve] req=%llu slot=%d KV_RESTORE tier=%s pos=%zu bytes=%.1fMiB promote=%.1fms h2d=%.1fms total=%.1fms (eff=%.1fK tok/s) df=%d\n",
                                        static_cast<unsigned long long>(item.job.req.req_id), sid,
                                        view.promoted_from_ssd() ? "SSD" : "RAM",
                                        prefix_hit, double(rinfo.bytes_transferred) / double(1ull << 20),
                                        view.promote_ms(), rinfo.elapsed_ms, tot_ms, eff_ktps,
                                        rinfo.restored_dflash2 ? 1 : 0);
                            std::fflush(stdout);
                        }
                    } catch (const std::exception& e) {
                        if (cfg_.verbose) {
                            std::fprintf(stderr, "[qwen4_serve][WARN] KV_RESTORE slot=%d failed (%s), falling back to cold prefill\n",
                                         sid, e.what());
                        }
                        store_restored = false;
                    }
                    view.reset();
                }

                if (!store_restored) {
                    safe_reset_slot(sid);
                    slot.state = SlotLifecycle::Prefilling;
                    prefix_hit = 0;
                    from_store = false;
                    eff_spec   = cfg_.spec_mode;
                }
            }

            if (prefix_hit > 0) {
                metrics_.prefix_cache_hits.fetch_add(1, std::memory_order_relaxed);
            }

            // Step 2b: Determine effective SpecMode for non-store-restored slots (warm HBM or cold)
            if (!store_restored) {
                if (eff_spec == SpecMode::DFlash2) {
                    if (!backend_->has_dflash2()) {
                        eff_spec = backend_->has_mtp_kv() ? SpecMode::Mtp : SpecMode::None;
                    } else if (prefix_hit > 0) {
                        const size_t delta_after = item.job.req.prompt_ids.size() - prefix_hit;
                        if (backend_->dflash2_ctx_len(sid) != uint32_t(prefix_hit) && delta_after < 2048u) {
                            const bool mtp_ok = backend_->has_mtp_kv() && slot.mtp_warm_synced &&
                                                item.job.req.prompt_ids[prefix_hit] == slot.mtp_expected_next_tok;
                            eff_spec = mtp_ok ? SpecMode::Mtp : SpecMode::None;
                        }
                    } else if (backend_->dflash2_ctx_len(sid) != 0u) {
                        safe_reset_slot(sid);
                        if (backend_->dynamic_kv_pool()) {
                            const uint32_t want_cap = std::min<uint32_t>(
                                kv_cap, std::max<uint32_t>(65536u, static_cast<uint32_t>(item.job.req.prompt_ids.size()) + 4096u));
                            (void)ensure_buddy_capacity_for_slot(sid, want_cap);
                        }
                        slot.state = SlotLifecycle::Prefilling;
                    }
                }
                if (prefix_hit > 0) {
                    backend_->sync_gdn_bf16_to_f32_if_needed(sid);
                }
            }

            // Build ActiveRequestState and arm resumable Prefill cursor
            auto ar = std::make_unique<ActiveRequestState>();
            ar->conn = item.job.conn;
            ar->req  = std::move(item.job.req);
            ar->t_start_ms = item.job.t_arrive_ms;
            ar->eff_spec   = eff_spec;
            ar->eff_mtp_k  = cfg_.mtp_k;
            ar->arrive_seq = ++arrive_seq_;

            ar->sp.temperature        = ar->req.temperature;
            ar->sp.top_p              = ar->req.top_p;
            ar->sp.top_k              = ar->req.top_k;
            ar->sp.min_p              = ar->req.min_p;
            ar->sp.presence_penalty   = ar->req.presence_penalty;
            ar->sp.repetition_penalty = ar->req.repetition_penalty;
            if (ar->req.seed != 0ull) {
                ar->sp.seed = ar->req.seed;
            } else {
                const uint64_t seq = seed_seq_.fetch_add(1, std::memory_order_relaxed) + 1ull;
                ar->sp.seed = mix64(seq ^ static_cast<uint64_t>(now_us()));
            }
            ar->need_cpu_sampling = (ar->sp.temperature > 0.0f) ||
                                    (ar->sp.presence_penalty != 0.0f) ||
                                    (ar->sp.repetition_penalty != 1.0f);
            ar->use_full_history_penalty = (ar->sp.repetition_penalty != 1.0f);
            const int tk_lim = (ar->sp.presence_penalty != 0.0f || ar->sp.repetition_penalty != 1.0f) ? 56 : 64;
            ar->use_gpu_topk64 = backend_->supports_gpu_topk64() && ar->need_cpu_sampling &&
                                 ar->sp.top_k > 0 && ar->sp.top_k <= tk_lim;

            if (!ar->req.ignore_eos()) {
                if (ar->req.stop_ids.empty()) {
                    ar->stop_set.insert(kTokImEnd);
                    ar->stop_set.insert(kTokEndOfText);
                } else {
                    for (int32_t st : ar->req.stop_ids) ar->stop_set.insert(st);
                }
            }

            const uint32_t max_room = kv_cap - static_cast<uint32_t>(ar->req.prompt_ids.size());
            ar->max_new_clamped = std::max<uint32_t>(1u, std::min<uint32_t>(ar->req.max_tokens, max_room));
            // Hybrid Confidence-Cut PLD enabled for BOTH greedy AND lossless sampled DFlash2!
            ar->use_suffix_pld = (eff_spec == SpecMode::DFlash2);

            const size_t prompt_len = ar->req.prompt_ids.size();
            ar->pf_cur_pos    = prefix_hit;
            ar->pf_prefix_hit = prefix_hit;
            ar->pf_total_ms   = 0.0;
            if (kv_store_ && cfg_.prefix_cache && cfg_.kv_ckpt_step > 0u) {
                const size_t step = size_t(cfg_.kv_ckpt_step);
                const size_t nc = ((prefix_hit / step) + 1u) * step;
                ar->pf_next_ckpt = (nc < prompt_len) ? nc : 0u;
            } else if (kv_store_ && cfg_.prefix_cache && prompt_len >= 4096u + 8u) {
                const size_t min_b = std::max<size_t>(prefix_hit + 4096u, 4096u);
                const size_t lo_scan = (prompt_len > 4096u) ? std::max<size_t>(min_b, prompt_len - 4096u) : min_b;
                size_t turn_ckpt = 0u;
                for (size_t idx = prompt_len - 8u; idx >= lo_scan; --idx) {
                    if (ar->req.prompt_ids[idx] == kTokImEnd) {
                        turn_ckpt = idx + 1u;
                        break;
                    }
                    if (idx == 0u) break;
                }
                if (turn_ckpt > prefix_hit && turn_ckpt < prompt_len) {
                    const std::span<const int32_t> sys_prefix(ar->req.prompt_ids.data(), turn_ckpt);
                    if (!kv_store_->has_exact(sys_prefix)) {
                        ar->pf_turn_ckpt = turn_ckpt;
                    }
                }
            }

            slot.state     = SlotLifecycle::Prefilling;
            slot.last_used = ++use_seq_;
            slot.active    = std::move(ar);
            update_slot_metrics();
        }
        // Admitted slots enter `SlotLifecycle::Prefilling` and are immediately scheduled by `Qwen4LaneScheduler`!
        break;
        }  // end admission loop

        (void)df_prime_sids;
        return admitted_any;
    }

    // Execute ONE resumable prefill slice for `slot` (`SlotLifecycle::Prefilling`), yielding to active decode
    // rounds between slices and transitioning `Prefilling -> Active` as soon as the final slice completes.
    void step_prefill_slice(ServeSlot& slot, size_t n_decoding) {
        if (slot.state != SlotLifecycle::Prefilling || !slot.active) return;
        const int sid = slot.slot_id;
        auto& ar = *slot.active;
        const size_t prompt_len = ar.req.prompt_ids.size();

        if (ar.conn->cancelled.load(std::memory_order_acquire)) {
            finish_slot(slot, FINISH_CANCEL, "");
            return;
        }

        const size_t cur_pos = ar.pf_cur_pos;
        const size_t rem = (prompt_len > cur_pos) ? (prompt_len - cur_pos) : 0u;
        if (rem == 0u) {
            safe_reset_slot(sid);
            finish_slot_error(slot, "Prefill state error: zero remaining tokens");
            return;
        }

        const size_t slice_budget = tile_interleave_on_
            ? ((n_decoding > 0u) ? pf_slice_toks_concurrent_ : pf_slice_toks_solo_)
            : rem;
        size_t seg_end = std::min(prompt_len, cur_pos + slice_budget);
        bool is_ckpt_boundary = false;

        size_t earliest_ckpt = 0u;
        if (ar.pf_next_ckpt > cur_pos && ar.pf_next_ckpt <= seg_end && ar.pf_next_ckpt < prompt_len) {
            earliest_ckpt = ar.pf_next_ckpt;
        }
        if (ar.pf_turn_ckpt > cur_pos && ar.pf_turn_ckpt <= seg_end && ar.pf_turn_ckpt < prompt_len) {
            if (earliest_ckpt == 0u || ar.pf_turn_ckpt < earliest_ckpt) earliest_ckpt = ar.pf_turn_ckpt;
        }
        if (earliest_ckpt > 0u) {
            seg_end = earliest_ckpt;
            is_ckpt_boundary = true;
        } else if (seg_end < prompt_len && (prompt_len - seg_end) < 512u) {
            // Avoid tiny orphan final slice unless pinned to a checkpoint boundary
            seg_end = prompt_len;
        }

        const bool is_final = (seg_end == prompt_len);
        const bool overlaps_df_tail = (seg_end + 2048u > prompt_len);
        const bool overlaps_next_ckpt =
            (ar.pf_next_ckpt > 0u && seg_end <= ar.pf_next_ckpt && seg_end + 2048u > ar.pf_next_ckpt) ||
            (ar.pf_turn_ckpt > 0u && seg_end <= ar.pf_turn_ckpt && seg_end + 2048u > ar.pf_turn_ckpt);
        const bool cap_df_seg = (ar.eff_spec == SpecMode::DFlash2) &&
                                (overlaps_df_tail || is_ckpt_boundary || overlaps_next_ckpt);

        PrefillResult pf{};
        try {
            const int seg_n = int(seg_end - cur_pos);
            backend_->prefill(sid, ar.req.prompt_ids.data() + cur_pos,
                              seg_n, cap_df_seg, &pf,
                              is_final && ar.need_cpu_sampling,
                              /*defer_dflash_ctx_update=*/is_final);
            ar.pf_total_ms += pf.elapsed_ms;
            slot.committed_tokens.insert(slot.committed_tokens.end(),
                                         ar.req.prompt_ids.begin() + cur_pos,
                                         ar.req.prompt_ids.begin() + seg_end);
            slot.mtp_warm_synced       = false;
            slot.mtp_expected_next_tok = -1;
            ar.pf_cur_pos              = seg_end;

            if (is_ckpt_boundary) {
                save_slot_to_kv_store(slot, /*overwrite=*/false);
                if (seg_end == ar.pf_next_ckpt && cfg_.kv_ckpt_step > 0u) {
                    const size_t nxt = ar.pf_next_ckpt + size_t(cfg_.kv_ckpt_step);
                    ar.pf_next_ckpt = (nxt < prompt_len) ? nxt : 0u;
                }
                if (seg_end == ar.pf_turn_ckpt) {
                    ar.pf_turn_ckpt = 0u;
                }
            }
        } catch (const std::exception& e) {
            const std::string msg = std::string("Prefill failed: ") + e.what();
            safe_reset_slot(sid);
            finish_slot_error(slot, msg);
            return;
        }

        if (ar.conn->cancelled.load(std::memory_order_acquire)) {
            finish_slot(slot, FINISH_CANCEL, "");
            return;
        }

        if (!is_final) {
            return;  // Yield cleanly back to `scheduler_loop()` so active decode lanes step!
        }

        const double t_pf_done = now_ms();
        ar.ttft_ms         = std::max(0.01, t_pf_done - ar.t_start_ms);
        ar.decode_start_ms = t_pf_done;
        const int delta_n  = int(prompt_len - ar.pf_prefix_hit);
        metrics_.record_prefill(delta_n, ar.pf_total_ms);

        // NaN/Inf circuit-breaker check on prefill logits if available
        if (ar.need_cpu_sampling && pf.last_logits_bf16.size() == Qwen4Dims::V &&
            !ar.cb.check_logits_bf16(pf.last_logits_bf16.data(), Qwen4Dims::V)) {
            metrics_.cb_nan_trips.fetch_add(1, std::memory_order_relaxed);
            safe_reset_slot(sid);
            finish_slot_error(slot, "Circuit breaker: NaN/Inf detected in prefill logits");
            return;
        }

        int32_t tok0 = pf.next_token_argmax;
        if (ar.need_cpu_sampling && pf.last_logits_bf16.size() == Qwen4Dims::V) {
            const std::span<const int32_t> hist = ar.use_full_history_penalty
                ? std::span<const int32_t>(ar.req.prompt_ids)
                : std::span<const int32_t>(ar.generated_tokens);
            tok0 = sample_token_bf16(pf.last_logits_bf16.data(), int(Qwen4Dims::V),
                                     ar.sp, uint64_t(backend_->slot_pos(sid)), hist);
        }
        if (tok0 < 0 || tok0 >= int32_t(Qwen4Dims::V)) {
            std::fprintf(stderr,
                         "[qwen4_serve][ERR] req=%llu slot=%d prompt=%zu kv_cap=%u invalid/NaN prefill tok0=%d max_logit=%.4g\n",
                         static_cast<unsigned long long>(ar.req.req_id), sid,
                         ar.req.prompt_ids.size(), backend_->slot_kv_cap(sid),
                         tok0, double(pf.next_token_max_logit));
            std::fflush(stderr);
            metrics_.cb_nan_trips.fetch_add(1, std::memory_order_relaxed);
            safe_reset_slot(sid);
            finish_slot_error(slot, "Prefill produced invalid/NaN logits (tok0=" + std::to_string(tok0) + ")");
            return;
        }

        if (is_stop_token(ar, tok0)) {
            finish_slot(slot, FINISH_STOP, "");
            return;
        }

        ar.generated_tokens.push_back(tok0);
        ar.anchor_tok = tok0;
        (void)ar.cb.observe_token(tok0);

        const std::array<int32_t, 1> first_arr = {tok0};
        if (!ar.conn->send_tokens(ar.req.req_id, first_arr, 0u, static_cast<float>(ar.ttft_ms))) {
            ar.conn->cancelled.store(true, std::memory_order_release);
            finish_slot(slot, FINISH_CANCEL, "");
            return;
        }

        ar.decode_start_ms = now_ms();
        if (ar.generated_tokens.size() >= ar.max_new_clamped) {
            finish_slot(slot, FINISH_LENGTH, "");
            return;
        }

        if (ar.use_full_history_penalty) {
            ar.full_history_tokens = ar.req.prompt_ids;
            ar.full_history_tokens.push_back(tok0);
        }
        if (ar.use_gpu_topk64) {
            backend_->topk64_reset_presence(sid);
            if (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f) {
                const std::span<const int32_t> init_hist = ar.use_full_history_penalty
                    ? std::span<const int32_t>(ar.full_history_tokens)
                    : std::span<const int32_t>(ar.generated_tokens);
                backend_->topk64_add_presence(sid, init_hist);
            }
        }

        // Transition to Active decoding and prime initial drafts (flushing deferred DFlash2 ctx immediately!)
        slot.state = SlotLifecycle::Active;
        try {
            prime_initial_drafts(slot, ar.pf_prefix_hit);
        } catch (const std::exception& e) {
            if (cfg_.verbose) {
                std::fprintf(stderr, "[qwen4_serve][WARN] slot=%d draft prime fallback to none: %s\n",
                             sid, e.what());
            }
            ar.eff_spec   = SpecMode::None;
            ar.has_drafts = false;
        }
        update_slot_metrics();
    }

    void maybe_apply_pld(ActiveRequestState& ar) {
        if (!ar.use_suffix_pld) return;
        if (!ar.suffix_lu) {
            ar.suffix_lu = std::make_unique<CppSuffixLookup>(4, 16, 16);
            const size_t n_p = ar.req.prompt_ids.size();
            const size_t keep_n = std::min<size_t>(n_p, 32768u);
            ar.suffix_lu->append(ar.req.prompt_ids.data() + (n_p - keep_n), keep_n);
            for (int32_t g : ar.generated_tokens) ar.suffix_lu->append(g);
        }
        const bool sampled = (ar.need_cpu_sampling && ar.sp.temperature > 0.0f);
        const int spliced = apply_confidence_cut_pld(
            *ar.suffix_lu, ar.pld_hyst,
            ar.drafts, ar.draft_k_avail,
            ar.draft_top1_probs, ar.has_draft_top1_probs,
            &ar.draft_dists, ar.has_draft_dists,
            sampled);
        if (spliced > 0) {
            if (ar.draft_k_avail >= 7) ar.blk4_rounds_since_probe = 0;
            metrics_.pld_splices.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void prime_initial_drafts(ServeSlot& slot, size_t /*prefix_hit*/) {
        auto& ar = *slot.active;
        const int sid = slot.slot_id;
        if (ar.eff_spec == SpecMode::DFlash2) {
            (void)backend_->flush_deferred_dflash_ctx(sid);
            if (ar.need_cpu_sampling && ar.sp.temperature > 0.0f) {
                const std::span<const int32_t> hist = ar.use_full_history_penalty
                    ? std::span<const int32_t>(ar.full_history_tokens)
                    : std::span<const int32_t>(ar.generated_tokens);
                backend_->dflash2_configure_sampling(ar.sp, 0ull, hist);
            } else {
                backend_->dflash2_clear_sampling();
            }
            (void)backend_->dflash2_update_and_draft(sid, /*n_accepted=*/0, ar.anchor_tok,
                                                     ar.drafts.data(), UINT32_MAX);
            const SparseProbDist* qd = backend_->dflash2_last_draft_dists();
            if (qd != nullptr) {
                for (size_t i = 0; i < 7; ++i) ar.draft_dists[i] = qd[i];
                ar.has_draft_dists = true;
            } else {
                ar.has_draft_dists = false;
            }
            if (const float* tp = backend_->dflash2_last_top1_probs(); tp != nullptr) {
                for (size_t i = 0; i < 7; ++i) ar.draft_top1_probs[i] = tp[i];
                ar.has_draft_top1_probs = true;
            } else {
                ar.has_draft_top1_probs = false;
            }
            ar.draft_k_avail           = 7;
            ar.blk4_rounds_since_probe = 0;
            ar.soft_k0_rounds          = 0;
            maybe_apply_pld(ar);
            ar.has_drafts              = true;
        } else if (ar.eff_spec == SpecMode::Mtp) {
            const int n_mh = int(backend_->slot_saved_mh_count(sid));
            if (n_mh <= 0) {
                ar.eff_spec   = SpecMode::None;
                ar.has_drafts = false;
                return;
            }
            const int p_off = int(ar.req.prompt_ids.size()) - n_mh;
            std::vector<int32_t> shifted0(static_cast<size_t>(n_mh), 0);
            for (int i = 0; i < n_mh - 1; ++i) {
                shifted0[size_t(i)] = ar.req.prompt_ids[size_t(p_off + i + 1)];
            }
            shifted0[size_t(n_mh - 1)] = ar.anchor_tok;
            const bool stoch_mtp = (ar.sp.temperature > 0.0f && ar.use_gpu_topk64 && backend_->supports_gpu_topk64());
            const std::span<const int32_t> hist_pf = ar.use_full_history_penalty
                ? std::span<const int32_t>(ar.full_history_tokens)
                : std::span<const int32_t>(ar.generated_tokens);
            (void)backend_->mtp_prefill_and_draft(sid, shifted0.data(), n_mh, ar.eff_mtp_k,
                                                  ar.drafts.data(), /*use_prefill_saved_mh=*/true,
                                                  stoch_mtp ? &ar.sp : nullptr,
                                                  stoch_mtp ? ar.draft_dists.data() : nullptr,
                                                  stoch_mtp ? hist_pf : std::span<const int32_t>{});
            slot.mtp_warm_synced = true;
            ar.draft_k_avail     = ar.eff_mtp_k;
            ar.has_draft_dists   = stoch_mtp;
            ar.has_drafts        = true;
        }
    }

    void step_active_slot(ServeSlot& slot) {
        auto& ar = *slot.active;
        const int sid = slot.slot_id;
        const double t_step0 = now_ms();

        // Guard against KV capacity exhaustion before decoding (grow Dynamic Buddy live if needed!)
        const uint32_t cur_pos = backend_->slot_pos(sid);
        const uint32_t max_cap = backend_->kv_cap();
        if (cur_pos + 1u >= max_cap) {
            finish_slot(slot, FINISH_LENGTH, "");
            return;
        }
        if (backend_->dynamic_kv_pool() && cur_pos + 16u >= backend_->slot_kv_cap(sid) &&
            backend_->slot_kv_cap(sid) < max_cap) {
            (void)ensure_buddy_capacity_for_slot(sid, std::min<uint32_t>(max_cap, cur_pos + 65536u));
        }
        const uint32_t kv_cap = backend_->slot_kv_cap(sid);
        if (cur_pos + 1u >= kv_cap) {
            finish_slot(slot, FINISH_LENGTH, "");
            return;
        }

        // If fewer than 9 KV positions remain, drop to T=1 so verify never exceeds kv_cap
        if (ar.eff_spec != SpecMode::None && cur_pos + 8u >= kv_cap) {
            ar.eff_spec   = SpecMode::None;
            ar.has_drafts = false;
        }

        try {
            if (ar.eff_spec == SpecMode::None || !ar.has_drafts) {
                // Non-Speculative T=1 step
                StepResult sr{};
                if (ar.use_gpu_topk64) {
                    backend_->decode_verify_step_topk64(sid, &ar.anchor_tok, 1, /*commit_all=*/true,
                                                        /*capture_dflash_taps=*/false, ar.sp, &sr);
                } else {
                    backend_->decode_verify_step(sid, &ar.anchor_tok, 1, /*commit_all=*/true,
                                                 /*capture_dflash_taps=*/false, &sr, ar.need_cpu_sampling);
                }
                slot.committed_tokens.push_back(ar.anchor_tok);
                slot.mtp_warm_synced = false;

                int32_t nxt = sr.argmax_ids[0];
#ifndef QWEN4_SERVE_MOCK_ONLY
                if (ar.use_gpu_topk64 && sr.topk64_valid) {
                    if (!ar.cb.check_f32_finite(sr.topk64.vals[0].data(), kGpuTopK64K)) {
                        metrics_.cb_nan_trips.fetch_add(1, std::memory_order_relaxed);
                        safe_reset_slot(sid);
                        finish_slot_error(slot, "Circuit breaker: NaN/Inf detected in decode topk64 logits");
                        return;
                    }
                    const bool has_pen = (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f);
                    const auto dist = build_filtered_dist_topk(
                        sr.topk64.ids[0].data(), sr.topk64.vals[0].data(), int(kGpuTopK64K),
                        ar.sp, {}, /*penalties_already_applied=*/has_pen);
                    nxt = (ar.sp.temperature <= 0.0f)
                              ? dist.argmax_id
                              : dist.sample(deterministic_uniform01(ar.sp.seed, uint64_t(cur_pos + 1u),
                                                                    0x73616d706c653031ull));
                } else
#endif
                if (ar.need_cpu_sampling && sr.logits_bf16.size() == Qwen4Dims::V) {
                    if (!ar.cb.check_logits_bf16(sr.logits_bf16.data(), Qwen4Dims::V)) {
                        metrics_.cb_nan_trips.fetch_add(1, std::memory_order_relaxed);
                        safe_reset_slot(sid);
                        finish_slot_error(slot, "Circuit breaker: NaN/Inf detected in decode BF16 logits");
                        return;
                    }
                    const std::span<const int32_t> hist = ar.use_full_history_penalty
                        ? std::span<const int32_t>(ar.full_history_tokens)
                        : std::span<const int32_t>(ar.generated_tokens);
                    nxt = sample_token_bf16(sr.logits_bf16.data(), int(Qwen4Dims::V),
                                            ar.sp, uint64_t(cur_pos + 1u), hist);
                }

                ar.decode_rounds += 1;
                const float step_ms = static_cast<float>(now_ms() - t_step0);

                if (is_stop_token(ar, nxt)) {
                    finish_slot(slot, FINISH_STOP, "");
                    return;
                }

                ar.generated_tokens.push_back(nxt);
                if (ar.use_full_history_penalty) ar.full_history_tokens.push_back(nxt);
                if (ar.cb.observe_token(nxt) && !ar.cb_loop_logged) {
                    ar.cb_loop_logged = true;
                    metrics_.cb_loop_trips.fetch_add(1, std::memory_order_relaxed);
                    if (cfg_.verbose) {
                        std::fprintf(stderr, "[qwen4_serve][CB] req=%llu slot=%d repetition loop detected (period=%zu)\n",
                                     static_cast<unsigned long long>(ar.req.req_id), sid, ar.cb.detected_period());
                    }
                }
                if (ar.use_gpu_topk64 && (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f)) {
                    const std::array<int32_t, 1> add1 = {nxt};
                    backend_->topk64_add_presence(sid, add1);
                }
                ar.anchor_tok = nxt;
                ar.decode_emitted += 1;

                const std::array<int32_t, 1> emit1 = {nxt};
                if (!ar.conn->send_tokens(ar.req.req_id, emit1, 0u, step_ms)) {
                    ar.conn->cancelled.store(true, std::memory_order_release);
                    finish_slot(slot, FINISH_CANCEL, "");
                    return;
                }
                if (cb_abort_on_loop_ && ar.cb.loop_tripped()) {
                    finish_slot(slot, FINISH_STOP, "");
                    return;
                }
                if (ar.generated_tokens.size() >= ar.max_new_clamped) {
                    finish_slot(slot, FINISH_LENGTH, "");
                }
                return;
            }

            // Speculative Verify Step (`MTP K=1..5` OR `DFlash2 V in {4,6,8}`)
            const bool is_df = (ar.eff_spec == SpecMode::DFlash2);
            int K = is_df ? 7 : std::min(ar.eff_mtp_k, (ar.draft_k_avail > 0) ? ar.draft_k_avail : ar.eff_mtp_k);
            if (is_df) {
                if (batch_spec_k_override_ > 0) {
                    K = std::min(batch_spec_k_override_, ar.draft_k_avail);
                } else if (adaptive_v_on_ && ar.has_draft_top1_probs) {
                    const auto t_c1 = cost_model_.predict_c1_ms(cur_pos);
                    const int  v_c1[3] = {4, 6, 8};
                    const size_t rem_tok = (ar.max_new_clamped > ar.generated_tokens.size())
                        ? (ar.max_new_clamped - ar.generated_tokens.size()) : 1u;
                    int best_v = std::min(8, ar.draft_k_avail + 1);
                    double best_u = -1.0;
                    for (int vi = 0; vi < 3; ++vi) {
                        if (v_c1[vi] > ar.draft_k_avail + 1) break;
                        if (vi > 0 && size_t(v_c1[vi - 1]) >= rem_tok) break;
                        const double u = ar.prob_cal.expected_al(
                            ar.draft_top1_probs.data(), ar.has_draft_top1_probs,
                            ar.draft_k_avail, v_c1[vi], ar.sp.temperature, /*for_batch=*/false) / t_c1[size_t(vi)];
                        if (u > best_u) { best_u = u; best_v = v_c1[vi]; }
                    }
                    K = std::max(1, best_v - 1);
                } else {
                    K = std::min(K, ar.draft_k_avail);
                }
            }
            const int T_ver  = K + 1;

            std::array<int32_t, 8> ver_toks{};
            ver_toks[0] = ar.anchor_tok;
            for (int i = 0; i < K; ++i) ver_toks[size_t(1 + i)] = ar.drafts[size_t(i)];

            const uint32_t old_pos = cur_pos;
            StepResult sr{};
            if (ar.use_gpu_topk64) {
                backend_->decode_verify_step_topk64(sid, ver_toks.data(), T_ver, /*commit_all=*/false,
                                                    /*capture_dflash_taps=*/is_df, ar.sp, &sr);
            } else {
                backend_->decode_verify_step(sid, ver_toks.data(), T_ver, /*commit_all=*/false,
                                             /*capture_dflash_taps=*/is_df, &sr, ar.need_cpu_sampling);
            }

            SpecVerifyOutput vo;
            if (!ar.need_cpu_sampling) {
                vo = verify_speculative_greedy(ar.drafts.data(), K, sr.argmax_ids.data());
            } else {
                const std::span<const int32_t> hist = ar.use_full_history_penalty
                    ? std::span<const int32_t>(ar.full_history_tokens)
                    : std::span<const int32_t>(ar.generated_tokens);
#ifndef QWEN4_SERVE_MOCK_ONLY
                if (ar.use_gpu_topk64 && sr.topk64_valid) {
                    const bool has_pen = (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f);
                    if (is_df || ar.sp.temperature <= 0.0f) {
                        // P0+P2: Exact Lossless Block Verification over 4 KB GPU Top-64 (zero 4 MB D2H!)
                        vo = sr.topk64.verify_speculative_block(
                            std::span<const int32_t>(ar.drafts.data(), size_t(K)),
                            (is_df && ar.sp.temperature > 0.0f && ar.has_draft_dists) ? ar.draft_dists.data() : nullptr,
                            ar.sp, uint64_t(old_pos), has_pen, hist);
                    } else {
                        // MTP chain verification over GPU Top-64 with exact rolling in-block penalties
                        std::vector<int32_t> roll;
                        roll.reserve(size_t(K));
                        auto in_base = [&](int32_t tid) noexcept {
                            for (int32_t h : hist) if (h == tid) return true;
                            return false;
                        };
                        std::array<SparseProbDist, 8> td{};
                        for (int i = 0; i <= K; ++i) {
                            td[size_t(i)] = build_filtered_dist_topk(
                                sr.topk64.ids[size_t(i)].data(), sr.topk64.vals[size_t(i)].data(),
                                int(kGpuTopK64K), ar.sp, roll, /*penalties_already_applied=*/false);
                            if (i < K && has_pen && !in_base(ar.drafts[size_t(i)])) {
                                roll.push_back(ar.drafts[size_t(i)]);
                            }
                        }
                        vo = verify_speculative_chain_dists(
                            ar.drafts.data(), K, td.data(),
                            (ar.has_draft_dists && ar.sp.temperature > 0.0f) ? ar.draft_dists.data() : nullptr,
                            ar.sp.seed, uint64_t(old_pos));
                    }
                } else
#endif
                if (is_df && ar.sp.temperature > 0.0f) {
                    // P0: Exact Lossless Sun et al. (2024) Block Verification with DFlash2's real Top-16 q_draft!
                    vo = verify_speculative_block_bf16(ar.drafts.data(), K, sr.logits_bf16.data(),
                                                       int(Qwen4Dims::V), ar.sp,
                                                       uint64_t(old_pos),
                                                       ar.has_draft_dists ? ar.draft_dists.data() : nullptr,
                                                       hist);
                } else {
                    vo = verify_speculative_chain_bf16(
                        ar.drafts.data(), K, sr.logits_bf16.data(),
                        int(Qwen4Dims::V), ar.sp,
                        uint64_t(old_pos),
                        (ar.has_draft_dists && ar.sp.temperature > 0.0f) ? ar.draft_dists.data() : nullptr,
                        hist);
                }
            }

            // Filter emitted tokens against stop_set and max_new_clamped BEFORE committing KV!
            // That ensures we NEVER commit tokens past `<|im_end|>` or `max_tokens`, keeping
            // `slot.committed_tokens` and HBM KV/GDN/PLE state 100% aligned for multi-turn prefix reuse!
            std::vector<int32_t> to_send;
            to_send.reserve(vo.emitted.size());
            bool    hit_stop = false;
            bool    hit_len  = false;
            int32_t stop_tok = -1;
            for (int32_t tid : vo.emitted) {
                if (is_stop_token(ar, tid)) {
                    hit_stop = true;
                    stop_tok = tid;
                    break;
                }
                to_send.push_back(tid);
                ar.generated_tokens.push_back(tid);
                if (ar.use_full_history_penalty) ar.full_history_tokens.push_back(tid);
                if (ar.use_suffix_pld && ar.suffix_lu) ar.suffix_lu->append(tid);
                if (ar.cb.observe_token(tid) && !ar.cb_loop_logged) {
                    ar.cb_loop_logged = true;
                    metrics_.cb_loop_trips.fetch_add(1, std::memory_order_relaxed);
                    if (cfg_.verbose) {
                        std::fprintf(stderr, "[qwen4_serve][CB] req=%llu slot=%d repetition loop detected (period=%zu)\n",
                                     static_cast<unsigned long long>(ar.req.req_id), sid, ar.cb.detected_period());
                    }
                }
                if (cb_abort_on_loop_ && ar.cb.loop_tripped()) {
                    hit_stop = true;
                    break;
                }
                if (ar.generated_tokens.size() >= ar.max_new_clamped) {
                    hit_len = true;
                    break;
                }
            }

            if (!to_send.empty() && ar.use_gpu_topk64 &&
                (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f)) {
                backend_->topk64_add_presence(sid, to_send);
            }

            // `ver_toks` = [anchor, d0, ..., d_{K-1}]; `vo.emitted` = [d0, ..., d_{acc-1}, bonus].
            // Committing `commit_n` stores `ver_toks[0 .. commit_n-1]`, stopping cleanly right before
            // any stop token or max_tokens boundary!
            const int commit_n = (hit_stop || hit_len)
                ? std::min(vo.accepted_count + 1, static_cast<int>(to_send.size()) + 1)
                : (vo.accepted_count + 1);
            if (is_df) {
                ar.prob_cal.update(ar.draft_top1_probs.data(), ar.has_draft_top1_probs, vo.accepted_count, K);
                ar.pld_hyst.observe_verify(vo.accepted_count);
            } else {
                const double obs_al = double(vo.accepted_count + 1);
                if (ar.spec_probe_rounds < 4) {
                    ar.ema_spec_al = (ar.ema_spec_al * double(ar.spec_probe_rounds) + obs_al) /
                                     double(ar.spec_probe_rounds + 1);
                } else {
                    ar.ema_spec_al = 0.78 * ar.ema_spec_al + 0.22 * obs_al;
                }
                ar.spec_probe_rounds += 1;
            }
            (void)backend_->commit_speculative(sid, commit_n, T_ver);
            for (int i = 0; i < commit_n; ++i) {
                slot.committed_tokens.push_back(ver_toks[size_t(i)]);
            }

            ar.decode_rounds  += 1;
            ar.decode_emitted += static_cast<int>(to_send.size());
            const float step_ms = static_cast<float>(now_ms() - t_step0);

            if (!to_send.empty()) {
                if (!ar.conn->send_tokens(ar.req.req_id, to_send, static_cast<uint32_t>(K), step_ms)) {
                    ar.conn->cancelled.store(true, std::memory_order_release);
                    finish_slot(slot, FINISH_CANCEL, "");
                    return;
                }
            }

            if (hit_stop || hit_len) {
                // Capture true decode end BEFORE post-generation warm-cache maintenance!
                ar.decode_end_ms = now_ms();
                if (is_df) {
                    // Sync this slot's isolated DFlash2 SWA-2048 context KV ONLY (skips throwaway draft_step!)
                    try {
                        const int32_t sync_anchor = ver_toks[size_t(commit_n - 1)];
                        (void)backend_->dflash2_sync_context_only(sid, commit_n, sync_anchor, old_pos);
                        backend_->dflash2_clear_sampling();
                    } catch (...) {
                    }
                } else if (!is_df && hit_stop && stop_tok >= 0) {
                    // Sync per-slot MTP KV through the final `commit_n` tokens using `stop_tok` (e.g. <|im_end|>)
                    // as the exact shifted token at position `wlen - 1`, enabling bit-exact warm prefix hit in MTP mode!
                    try {
                        std::array<int32_t, 8> shifted{};
                        for (int i = 0; i < commit_n - 1; ++i) {
                            shifted[size_t(i)] = ver_toks[size_t(1 + i)];
                        }
                        shifted[size_t(commit_n - 1)] = stop_tok;
                        std::array<int32_t, 7> dummy_drafts{};
                        (void)backend_->mtp_prefill_and_draft(sid, shifted.data(), commit_n, /*K_draft=*/1,
                                                              dummy_drafts.data(), /*use_prefill_saved_mh=*/false);
                        slot.mtp_warm_synced       = true;
                        slot.mtp_expected_next_tok = stop_tok;
                    } catch (...) {
                        slot.mtp_warm_synced       = false;
                        slot.mtp_expected_next_tok = -1;
                    }
                } else {
                    slot.mtp_warm_synced       = false;
                    slot.mtp_expected_next_tok = -1;
                }
                finish_slot(slot, hit_stop ? FINISH_STOP : FINISH_LENGTH, "");
                return;
            }

            ar.anchor_tok = vo.bonus_token;

            // Advance drafter & propose next K tokens for the next round!
            if (is_df) {
                if (ar.need_cpu_sampling && ar.sp.temperature > 0.0f) {
                    const std::span<const int32_t> next_hist = ar.use_full_history_penalty
                        ? std::span<const int32_t>(ar.full_history_tokens)
                        : std::span<const int32_t>(ar.generated_tokens);
                    backend_->dflash2_configure_sampling(ar.sp, uint64_t(ar.decode_rounds), next_hist);
                } else {
                    backend_->dflash2_clear_sampling();
                }
                (void)backend_->dflash2_update_and_draft(sid, commit_n, ar.anchor_tok,
                                                         ar.drafts.data(), old_pos);
                const SparseProbDist* qd = backend_->dflash2_last_draft_dists();
                if (qd != nullptr) {
                    for (size_t i = 0; i < 7; ++i) ar.draft_dists[i] = qd[i];
                    ar.has_draft_dists = true;
                } else {
                    ar.has_draft_dists = false;
                }
                if (const float* tp = backend_->dflash2_last_top1_probs(); tp != nullptr) {
                    for (size_t i = 0; i < 7; ++i) ar.draft_top1_probs[i] = tp[i];
                    ar.has_draft_top1_probs = true;
                } else {
                    ar.has_draft_top1_probs = false;
                }
                ar.draft_k_avail           = 7;
                ar.blk4_rounds_since_probe = 0;
                ar.soft_k0_rounds          = 0;
                maybe_apply_pld(ar);
                ar.has_drafts              = true;
                if (!cfg_.mock_mode) {
                    cost_model_.observe_c1(T_ver, old_pos, now_ms() - t_step0);
                }
            } else {
                std::array<int32_t, 8> shifted{};
                for (int i = 0; i < commit_n - 1; ++i) {
                    shifted[size_t(i)] = ver_toks[size_t(1 + i)];
                }
                shifted[size_t(commit_n - 1)] = ar.anchor_tok;
                int next_k = ar.eff_mtp_k;
                if (adaptive_v_on_ && batch_spec_k_override_ < 0 && ar.eff_mtp_k >= 4 &&
                    ar.spec_probe_rounds >= 4 && ar.ema_spec_al < 2.25) {
                    next_k = 3;
                }
                const bool stoch_mtp = (ar.sp.temperature > 0.0f && ar.use_gpu_topk64 && backend_->supports_gpu_topk64());
                const std::span<const int32_t> hist_drf = ar.use_full_history_penalty
                    ? std::span<const int32_t>(ar.full_history_tokens)
                    : std::span<const int32_t>(ar.generated_tokens);
                (void)backend_->mtp_prefill_and_draft(sid, shifted.data(), commit_n, next_k,
                                                      ar.drafts.data(), /*use_prefill_saved_mh=*/false,
                                                      stoch_mtp ? &ar.sp : nullptr,
                                                      stoch_mtp ? ar.draft_dists.data() : nullptr,
                                                      stoch_mtp ? hist_drf : std::span<const int32_t>{});
                slot.mtp_warm_synced = true;
                ar.draft_k_avail     = next_k;
                ar.has_draft_dists   = stoch_mtp;
                ar.has_drafts        = true;
            }
        } catch (const std::exception& e) {
            const std::string msg = std::string("Decode failed: ") + e.what();
            safe_reset_slot(sid);
            finish_slot_error(slot, msg);
        }
    }

    void step_active_batch(const std::vector<int>& active_ids, size_t& rr_cursor) {
        if (active_ids.empty()) return;
        const size_t n_act = active_ids.size();

        // Single active slot or non-batching backend -> direct zero-overhead single-slot path (456-526 tok/s!)
        if (n_act == 1u || !backend_->supports_batched_decode()) {
            for (size_t k = 0; k < n_act; ++k) {
                if (g_stop_signal.load(std::memory_order_acquire)) break;
                const int sid = active_ids[(rr_cursor + k) % n_act];
                auto& slot = slots_[size_t(sid)];
                if (slot.state != SlotLifecycle::Active || !slot.active) continue;
                if (slot.active->conn->cancelled.load(std::memory_order_acquire)) {
                    finish_slot(slot, FINISH_CANCEL, "");
                    continue;
                }
                step_active_slot(slot);
            }
            rr_cursor = (rr_cursor + 1u) % std::max<size_t>(1u, n_act);
            return;
        }

        struct BatchGroup {
            bool             is_df_spec  = false;
            bool             is_mtp_spec = false;
            bool             use_topk64  = false;
            uint32_t         slot_kv_cap = 0u;
            bool             over_64k    = false;
            std::vector<int> sids;
        };
        std::vector<BatchGroup> groups;
        std::vector<int> serial_sids;

        const uint32_t max_cap = backend_->kv_cap();
        // Keep active slot ordering deterministic (ascending slot_id) inside batched groups so
        // `bound_sids` HBM-ECB caches stay 99%+ hot instead of rotating & re-flushing 40 layers/step!
        for (size_t k = 0; k < n_act; ++k) {
            const int sid = active_ids[k];
            auto& slot = slots_[size_t(sid)];
            if (slot.state != SlotLifecycle::Active || !slot.active) continue;
            auto& ar = *slot.active;
            if (ar.conn->cancelled.load(std::memory_order_acquire)) {
                finish_slot(slot, FINISH_CANCEL, "");
                continue;
            }
            const uint32_t cur_pos = backend_->slot_pos(sid);
            if (cur_pos + 1u >= max_cap) {
                finish_slot(slot, FINISH_LENGTH, "");
                continue;
            }
            if (backend_->dynamic_kv_pool() && cur_pos + 16u >= backend_->slot_kv_cap(sid) &&
                backend_->slot_kv_cap(sid) < max_cap) {
                (void)ensure_buddy_capacity_for_slot(sid, std::min<uint32_t>(max_cap, cur_pos + 65536u));
            }
            const uint32_t skv = backend_->slot_kv_cap(sid);
            if (cur_pos + 1u >= skv) {
                // Buddy pool temporarily busy with other active slots: defer until one completes
                continue;
            }
            if (ar.eff_spec != SpecMode::None && cur_pos + 8u >= skv) {
                ar.eff_spec   = SpecMode::None;
                ar.has_drafts = false;
            }

            const bool need_cpu_bf16 = (ar.need_cpu_sampling && !ar.use_gpu_topk64);
            const bool over_128k     = (cur_pos >= 131000u);
            if (need_cpu_bf16 || over_128k) {
                serial_sids.push_back(sid);
                continue;
            }

            const bool is_df_spec  = (ar.eff_spec == SpecMode::DFlash2 && ar.has_drafts);
            const bool is_mtp_spec = (ar.eff_spec == SpecMode::Mtp && ar.has_drafts && backend_->has_mtp_kv());
            const bool use_tk64    = ar.use_gpu_topk64;
            const bool over_64k    = (cur_pos >= 65500u);
            bool placed = false;
            for (auto& g : groups) {
                if (g.is_df_spec == is_df_spec && g.is_mtp_spec == is_mtp_spec &&
                    g.use_topk64 == use_tk64 && g.slot_kv_cap == skv) {
                    g.over_64k |= over_64k;
                    g.sids.push_back(sid);
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                BatchGroup g{};
                g.is_df_spec  = is_df_spec;
                g.is_mtp_spec = is_mtp_spec;
                g.use_topk64  = use_tk64;
                g.slot_kv_cap = skv;
                g.over_64k    = over_64k;
                g.sids.push_back(sid);
                groups.push_back(std::move(g));
            }
        }

        // Execute compatible batched groups (`B=2..16`)
        for (const auto& g : groups) {
            if (g_stop_signal.load(std::memory_order_acquire)) break;
            const size_t G = g.sids.size();
            if (G == 0u) continue;
            if (G == 1u) {
                auto& s = slots_[size_t(g.sids[0])];
                if (s.state == SlotLifecycle::Active && s.active) step_active_slot(s);
                continue;
            }

            int T_slot = 1;
            size_t max_B = g.over_64k ? 8u : 16u;
            bool run_df_spec  = g.is_df_spec;
            bool run_mtp_spec = g.is_mtp_spec;
            bool soft_k0_sync = false;
            if (run_mtp_spec) {
                int min_mtp_k = 5;
                double sum_al = 0.0;
                int min_probe = 1000000;
                uint32_t max_pos_g = 0u;
                for (int sid : g.sids) {
                    const auto& ar = *slots_[size_t(sid)].active;
                    const int avail = (ar.draft_k_avail > 0) ? ar.draft_k_avail : ar.eff_mtp_k;
                    min_mtp_k = std::min(min_mtp_k, std::min(ar.eff_mtp_k, avail));
                    sum_al   += ar.ema_spec_al;
                    min_probe = std::min(min_probe, ar.spec_probe_rounds);
                    max_pos_g = std::max(max_pos_g, backend_->slot_pos(sid));
                }
                const double avg_al   = sum_al / double(G);
                (void)max_pos_g;
                if (batch_spec_k_override_ == 0) {
                    T_slot       = 1;
                    run_mtp_spec = false;
                } else if (batch_spec_k_override_ == 1) {
                    T_slot = 2;
                    max_B  = std::min<size_t>(max_B, 16u);
                } else if (batch_spec_k_override_ == 3) {
                    T_slot = (min_mtp_k >= 3) ? 4 : 2;
                    max_B  = std::min<size_t>(max_B, 16u);
                } else if (batch_spec_k_override_ >= 5) {
                    T_slot = (min_mtp_k >= 5) ? 6 : ((min_mtp_k >= 3) ? 4 : 2);
                    max_B  = std::min<size_t>(max_B, (T_slot == 6) ? 8u : 16u);
                } else if (G <= 8u) {
                    // B=2..8: With native R6 idx_score + V7 Union + V8 MME M48 Dense QSA, K=5 (T_slot=6)
                    // beats K=3 by +16..24% on BOTH dense & sparse when AL >= 2.4!
                    if (min_mtp_k >= 5 && (min_probe < 4 || avg_al >= 2.40)) {
                        T_slot = 6;
                        max_B  = std::min<size_t>(max_B, 8u);
                    } else if (min_mtp_k >= 3 && (min_probe < 4 || avg_al >= 1.55)) {
                        T_slot = 4;
                        max_B  = std::min<size_t>(max_B, 8u);
                    } else {
                        T_slot = 2;
                        max_B  = std::min<size_t>(max_B, 8u);
                    }
                } else {
                    // B=9..16: T_slot=4 (K=3 -> B*4 <= 64) or T_slot=2 (K=1)
                    if (min_mtp_k >= 3 && (min_probe < 4 || avg_al >= 1.55)) {
                        T_slot = 4;
                        max_B  = std::min<size_t>(max_B, 16u);
                    } else {
                        T_slot = 2;
                        max_B  = std::min<size_t>(max_B, 16u);
                    }
                }
            } else if (run_df_spec) {
                bool& run_spec = run_df_spec;
                int min_draft_k = 7;
                for (int sid : g.sids) {
                    min_draft_k = std::min(min_draft_k, slots_[size_t(sid)].active->draft_k_avail);
                }
                if (batch_spec_k_override_ == 0) {
                    T_slot   = 1;
                    run_spec = false;
                } else if (batch_spec_k_override_ == 1) {
                    T_slot = 2;
                    max_B  = std::min<size_t>(max_B, 16u);
                } else if (batch_spec_k_override_ == 3) {
                    T_slot = std::min(4, min_draft_k + 1);
                    max_B  = std::min<size_t>(max_B, 16u);
                } else if (batch_spec_k_override_ == 5) {
                    T_slot = std::min(6, min_draft_k + 1);
                    max_B  = std::min<size_t>(max_B, 8u);
                } else if (batch_spec_k_override_ == 7) {
                    T_slot = std::min(8, min_draft_k + 1);
                    max_B  = std::min<size_t>(max_B, 8u);
                } else {
                    // Decode V8 + DFlash2 V8 BLK=4/BLK=8 utility-optimal adaptive speculative depth selector:
                    //   - Includes V=2 (K=1, BLK=4, ~11.2 ms @ B=8) tier BEFORE Soft K=0 -> beats K=0 on Prose_QA!
                    //   - Temperature-scaled prob_cal adaptive V enabled for BOTH greedy (T=0) AND stochastic (T>0)!
                    //   - Soft K=0 only triggers below V=2 break-even (avg_al < 1.32) AND caps at 10 rounds w/ ctx-only sync!
                    double sum_al = 0.0;
                    int min_probe = 1000000;
                    int max_soft_k0 = 0;
                    uint32_t max_pos_g = 0u;
                    bool all_have_probs = adaptive_v_on_;
                    for (int sid : g.sids) {
                        const auto& ar = *slots_[size_t(sid)].active;
                        sum_al += ar.ema_spec_al;
                        min_probe = std::min(min_probe, ar.spec_probe_rounds);
                        max_soft_k0 = std::max(max_soft_k0, ar.soft_k0_rounds);
                        max_pos_g = std::max(max_pos_g, backend_->slot_pos(sid));
                        if (!ar.has_draft_top1_probs) all_have_probs = false;
                    }
                    const double avg_al = sum_al / double(G);
                    const bool has_sparse = (max_pos_g >= 2048u);
                    const bool use_prob_u_batch = all_have_probs;
                    const bool allow_soft_k0 = (max_soft_k0 < 10);

                    if (G <= 4u) {
                        if (use_prob_u_batch) {
                            const auto t_b4 = cost_model_.predict_b4_ms(max_pos_g);
                            const int  v_b4[3] = {2, 4, 8};
                            int best_v = std::min(4, min_draft_k + 1);
                            double best_u = -1.0;
                            for (int vi = 0; vi < 3; ++vi) {
                                if (v_b4[vi] > min_draft_k + 1) continue;
                                double sum_e = 0.0;
                                for (int sid : g.sids) {
                                    const auto& a_s = *slots_[size_t(sid)].active;
                                    sum_e += a_s.prob_cal.expected_al(
                                        a_s.draft_top1_probs.data(), a_s.has_draft_top1_probs,
                                        a_s.draft_k_avail, v_b4[vi], a_s.sp.temperature, /*for_batch=*/true);
                                }
                                const double u = (sum_e / double(G)) / t_b4[size_t(vi)];
                                if (u > best_u) { best_u = u; best_v = v_b4[vi]; }
                            }
                            T_slot = best_v;
                        } else if (min_probe >= 4 && avg_al < 1.60) {
                            T_slot = 2;
                        } else if (min_probe >= 4 && avg_al < 2.35) {
                            T_slot = std::min(4, min_draft_k + 1);
                        } else {
                            T_slot = std::min(8, min_draft_k + 1);
                        }
                        max_B = std::min<size_t>(max_B, 4u);
                    } else if (G <= 8u) {
                        if (allow_soft_k0 && min_probe >= 12 && avg_al < 1.38) {
                            // Recoverable Soft K=0 (strictly below V=2 break-even): keep DFlash2 KV synced via ctx_only!
                            T_slot       = 1;
                            run_spec     = false;
                            soft_k0_sync = true;
                        } else if (use_prob_u_batch) {
                            const auto t_b8 = cost_model_.predict_b8_ms(max_pos_g);
                            const int  v_b8[4] = {2, 4, 6, 8};
                            int best_v = 2;
                            double best_u = -1.0;
                            for (int vi = 0; vi < 4; ++vi) {
                                if (v_b8[vi] > min_draft_k + 1) continue;
                                if (has_sparse && v_b8[vi] == 6) continue;
                                double sum_e = 0.0;
                                for (int sid : g.sids) {
                                    const auto& a_s = *slots_[size_t(sid)].active;
                                    sum_e += a_s.prob_cal.expected_al(
                                        a_s.draft_top1_probs.data(), a_s.has_draft_top1_probs,
                                        a_s.draft_k_avail, v_b8[vi], a_s.sp.temperature, /*for_batch=*/true);
                                }
                                const double u = (sum_e / double(G)) / t_b8[size_t(vi)];
                                if (u > best_u) { best_u = u; best_v = v_b8[vi]; }
                            }
                            T_slot = best_v;
                        } else if (min_probe < 4) {
                            T_slot = std::min(4, min_draft_k + 1);
                        } else if (avg_al < 1.85) {
                            T_slot = 2;
                        } else if ((!has_sparse && avg_al >= 3.60) || (has_sparse && avg_al >= 3.70)) {
                            T_slot = std::min(8, min_draft_k + 1);
                        } else if (!has_sparse && avg_al >= 2.55) {
                            T_slot = std::min(6, min_draft_k + 1);
                        } else {
                            T_slot = std::min(4, min_draft_k + 1);
                        }
                        max_B = std::min<size_t>(max_B, 8u);
                    } else {
                        if (allow_soft_k0 && min_probe >= 12 && avg_al < 1.45) {
                            T_slot       = 1;
                            run_spec     = false;
                            soft_k0_sync = true;
                        } else if (use_prob_u_batch) {
                            const auto t_b16 = cost_model_.predict_b16_ms(max_pos_g);
                            const int  v_b16[2] = {2, 4};
                            int best_v = 2;
                            double best_u = -1.0;
                            for (int vi = 0; vi < 2; ++vi) {
                                if (v_b16[vi] > min_draft_k + 1) continue;
                                double sum_e = 0.0;
                                for (int sid : g.sids) {
                                    const auto& a_s = *slots_[size_t(sid)].active;
                                    sum_e += a_s.prob_cal.expected_al(
                                        a_s.draft_top1_probs.data(), a_s.has_draft_top1_probs,
                                        a_s.draft_k_avail, v_b16[vi], a_s.sp.temperature, /*for_batch=*/true);
                                }
                                const double u = (sum_e / double(G)) / t_b16[size_t(vi)];
                                if (u > best_u) { best_u = u; best_v = v_b16[vi]; }
                            }
                            T_slot = best_v;
                        } else if (min_probe >= 4 && avg_al < 1.95) {
                            T_slot = 2;
                        } else {
                            T_slot = std::min(4, min_draft_k + 1);
                        }
                        max_B = std::min<size_t>(max_B, 16u);
                    }
                }
            }

            for (size_t off = 0u; off < G; off += max_B) {
                if (g_stop_signal.load(std::memory_order_acquire)) break;
                const size_t cnt = std::min(max_B, G - off);
                if (cnt == 1u) {
                    auto& s = slots_[size_t(g.sids[off])];
                    if (s.state == SlotLifecycle::Active && s.active) step_active_slot(s);
                } else {
                    std::span<const int> chunk(g.sids.data() + off, cnt);
                    execute_batch_chunk(chunk, run_df_spec, run_mtp_spec, g.use_topk64, T_slot, soft_k0_sync);
                }
            }
        }

        // Execute any serial-only slots (CPU-BF16 sampling / >128K context)
        for (int sid : serial_sids) {
            if (g_stop_signal.load(std::memory_order_acquire)) break;
            auto& slot = slots_[size_t(sid)];
            if (slot.state != SlotLifecycle::Active || !slot.active) continue;
            if (slot.active->conn->cancelled.load(std::memory_order_acquire)) {
                finish_slot(slot, FINISH_CANCEL, "");
                continue;
            }
            step_active_slot(slot);
        }

        rr_cursor = (rr_cursor + 1u) % std::max<size_t>(1u, n_act);
    }

    void execute_batch_chunk(std::span<const int> chunk_sids,
                             bool is_df_spec,
                             bool is_mtp_spec,
                             bool use_topk64,
                             int T_slot,
                             bool soft_k0_sync = false) {
        const size_t B = chunk_sids.size();
        const int K    = T_slot - 1;
        const bool is_spec = ((is_df_spec || is_mtp_spec) && T_slot > 1);
        const double t_step0 = now_ms();

        std::vector<std::array<int32_t, 8>> ver_toks(B);
        std::vector<BatchDecodeSlotReq> reqs(B);
        std::vector<uint32_t> old_pos(B, 0u);

        for (size_t bi = 0; bi < B; ++bi) {
            const int sid = chunk_sids[bi];
            auto& ar = *slots_[size_t(sid)].active;
            old_pos[bi] = backend_->slot_pos(sid);
            ver_toks[bi][0] = ar.anchor_tok;
            if (is_spec) {
                for (int k = 0; k < K; ++k) ver_toks[bi][size_t(1 + k)] = ar.drafts[size_t(k)];
            }
            reqs[bi].slot_id             = sid;
            reqs[bi].tokens              = ver_toks[bi].data();
            reqs[bi].T                   = T_slot;
            reqs[bi].commit_all          = !is_spec;
            reqs[bi].capture_dflash_taps = is_df_spec ? (is_spec || soft_k0_sync) : false;
            reqs[bi].use_topk64          = use_topk64;
            reqs[bi].sp                  = ar.sp;
        }

        std::vector<StepResult> outs;
        try {
            backend_->decode_batch_step(reqs, outs);
        } catch (const std::exception& e) {
            const std::string msg = std::string("Batched decode failed: ") + e.what();
            for (size_t bi = 0; bi < B; ++bi) {
                const int sid = chunk_sids[bi];
                safe_reset_slot(sid);
                finish_slot_error(slots_[size_t(sid)], msg);
            }
            return;
        }

        if (!is_spec) {
            // Non-Speculative Batched T_slot=1 (`B=2..16`), plus recoverable Soft K=0 DFlash2 ctx sync!
            const float step_ms = static_cast<float>(now_ms() - t_step0);
            std::vector<BatchDFlash2LaneReq> k0_df_reqs;
            std::vector<size_t> k0_lane_idx;
            std::vector<bool> k0_done(B, false);
            bool do_recovery_draft = false;
            if (soft_k0_sync) {
                k0_df_reqs.reserve(B);
                k0_lane_idx.reserve(B);
                for (size_t bi = 0; bi < B; ++bi) {
                    if (slots_[size_t(chunk_sids[bi])].active->soft_k0_rounds >= 9) do_recovery_draft = true;
                }
            }
            for (size_t bi = 0; bi < B; ++bi) {
                const int sid = chunk_sids[bi];
                auto& slot = slots_[size_t(sid)];
                auto& ar   = *slot.active;
                const auto& sr = outs[bi];

                slot.committed_tokens.push_back(ar.anchor_tok);
                slot.mtp_warm_synced = false;

                int32_t nxt = sr.argmax_ids[0];
#ifndef QWEN4_SERVE_MOCK_ONLY
                if (use_topk64 && sr.topk64_valid) {
                    if (!ar.cb.check_f32_finite(sr.topk64.vals[0].data(), kGpuTopK64K)) {
                        metrics_.cb_nan_trips.fetch_add(1, std::memory_order_relaxed);
                        safe_reset_slot(sid);
                        finish_slot_error(slot, "Circuit breaker: NaN/Inf detected in batched topk64 logits");
                        continue;
                    }
                    const bool has_pen = (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f);
                    const auto dist = build_filtered_dist_topk(
                        sr.topk64.ids[0].data(), sr.topk64.vals[0].data(), int(kGpuTopK64K),
                        ar.sp, {}, /*penalties_already_applied=*/has_pen);
                    nxt = (ar.sp.temperature <= 0.0f)
                              ? dist.argmax_id
                              : dist.sample(deterministic_uniform01(ar.sp.seed, uint64_t(old_pos[bi] + 1u),
                                                                    0x73616d706c653031ull));
                }
#endif
                ar.decode_rounds += 1;
                if (is_stop_token(ar, nxt)) {
                    if (soft_k0_sync) {
                        BatchDFlash2LaneReq dr{};
                        dr.slot_id = sid; dr.lane_row_off = int(bi); dr.n_accepted = 1;
                        dr.ctx_start_pos = old_pos[bi]; dr.skip_draft = true; dr.anchor_token = ver_toks[bi][0];
                        k0_df_reqs.push_back(dr); k0_lane_idx.push_back(bi); k0_done[bi] = true;
                    }
                    finish_slot(slot, FINISH_STOP, "");
                    continue;
                }
                ar.generated_tokens.push_back(nxt);
                if (ar.use_full_history_penalty) ar.full_history_tokens.push_back(nxt);
                if (ar.use_suffix_pld && ar.suffix_lu) ar.suffix_lu->append(nxt);
                if (ar.cb.observe_token(nxt) && !ar.cb_loop_logged) {
                    ar.cb_loop_logged = true;
                    metrics_.cb_loop_trips.fetch_add(1, std::memory_order_relaxed);
                    if (cfg_.verbose) {
                        std::fprintf(stderr, "[qwen4_serve][CB] req=%llu slot=%d repetition loop detected (period=%zu)\n",
                                     static_cast<unsigned long long>(ar.req.req_id), sid, ar.cb.detected_period());
                    }
                }
                if (use_topk64 && (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f)) {
                    const std::array<int32_t, 1> add1 = {nxt};
                    backend_->topk64_add_presence(sid, add1);
                }
                ar.anchor_tok = nxt;
                ar.decode_emitted += 1;

                const std::array<int32_t, 1> emit1 = {nxt};
                if (!ar.conn->send_tokens(ar.req.req_id, emit1, 0u, step_ms)) {
                    ar.conn->cancelled.store(true, std::memory_order_release);
                    finish_slot(slot, FINISH_CANCEL, "");
                    continue;
                }
                if ((cb_abort_on_loop_ && ar.cb.loop_tripped()) ||
                    ar.generated_tokens.size() >= ar.max_new_clamped) {
                    if (soft_k0_sync) {
                        BatchDFlash2LaneReq dr{};
                        dr.slot_id = sid; dr.lane_row_off = int(bi); dr.n_accepted = 1;
                        dr.ctx_start_pos = old_pos[bi]; dr.skip_draft = true; dr.anchor_token = ver_toks[bi][0];
                        k0_df_reqs.push_back(dr); k0_lane_idx.push_back(bi); k0_done[bi] = true;
                    }
                    finish_slot(slot, (cb_abort_on_loop_ && ar.cb.loop_tripped()) ? FINISH_STOP : FINISH_LENGTH, "");
                    continue;
                }
                if (soft_k0_sync) {
                    ar.soft_k0_rounds += 1;
                    BatchDFlash2LaneReq dr{};
                    dr.slot_id       = sid;
                    dr.lane_row_off  = int(bi);
                    dr.n_accepted    = 1;
                    dr.ctx_start_pos = old_pos[bi];
                    dr.skip_draft    = !do_recovery_draft;
                    dr.anchor_token  = ar.anchor_tok;
                    dr.draft_k       = 3u;
                    if (do_recovery_draft && ar.need_cpu_sampling && ar.sp.temperature > 0.0f) {
                        dr.sampling.enabled            = true;
                        dr.sampling.temperature        = ar.sp.temperature;
                        dr.sampling.top_p              = ar.sp.top_p;
                        dr.sampling.top_k              = ar.sp.top_k;
                        dr.sampling.min_p              = ar.sp.min_p;
                        dr.sampling.presence_penalty   = ar.sp.presence_penalty;
                        dr.sampling.repetition_penalty = ar.sp.repetition_penalty;
                        dr.sampling.temp_scale         = 0.0f;
                        dr.sampling.seed               = ar.sp.seed;
                        dr.sampling.step_salt          = static_cast<uint64_t>(ar.decode_rounds);
                        dr.history_tokens = ar.use_full_history_penalty
                            ? std::span<const int32_t>(ar.full_history_tokens)
                            : std::span<const int32_t>(ar.generated_tokens);
                    }
                    k0_df_reqs.push_back(dr);
                    k0_lane_idx.push_back(bi);
                }
            }
            if (soft_k0_sync && !k0_df_reqs.empty()) {
                std::vector<DFlash2BatchLaneOut> k0_outs;
                try {
                    (void)backend_->dflash2_update_and_draft_batch(k0_df_reqs, k0_outs);
                    if (do_recovery_draft) {
                        for (size_t j = 0; j < k0_df_reqs.size(); ++j) {
                            const size_t bi = k0_lane_idx[j];
                            if (k0_done[bi]) continue;
                            auto& slot = slots_[size_t(chunk_sids[bi])];
                            if (slot.state != SlotLifecycle::Active || !slot.active) continue;
                            auto& ar = *slot.active;
                            ar.drafts                  = k0_outs[j].draft_ids;
                            ar.draft_k_avail           = 3;
                            ar.blk4_rounds_since_probe = 1;
                            ar.has_draft_dists         = k0_outs[j].has_draft_dists;
                            if (ar.has_draft_dists) ar.draft_dists = k0_outs[j].draft_dists;
                            ar.has_draft_top1_probs    = k0_outs[j].has_top1_prob;
                            if (ar.has_draft_top1_probs) ar.draft_top1_probs = k0_outs[j].top1_prob;
                            ar.has_drafts              = true;
                        }
                    }
                } catch (...) {
                    for (size_t bi = 0; bi < B; ++bi) {
                        auto& slot = slots_[size_t(chunk_sids[bi])];
                        if (slot.state == SlotLifecycle::Active && slot.active) {
                            slot.active->eff_spec = SpecMode::None;
                            slot.active->has_drafts = false;
                        }
                    }
                }
            }
            return;
        }

        // Batched DFlash2 / MTP Speculative Verify (`B=2..16`, `T_slot in {2, 4, 6, 8}`, `K in {1, 3, 5, 7}`)
        std::vector<int> commit_sids(B, 0);
        std::vector<int> commit_ns(B, 1);
        std::vector<int32_t> bonus_toks(B, 0);
        std::vector<int32_t> stop_toks(B, -1);
        std::vector<std::vector<int32_t>> to_send(B);
        std::vector<bool> hit_stop(B, false);
        std::vector<bool> hit_len(B, false);
        std::vector<bool> send_failed(B, false);

        for (size_t bi = 0; bi < B; ++bi) {
            const int sid = chunk_sids[bi];
            auto& ar = *slots_[size_t(sid)].active;
            const auto& sr = outs[bi];

            SpecVerifyOutput vo;
            if (!ar.need_cpu_sampling) {
                vo = verify_speculative_greedy(ar.drafts.data(), K, sr.argmax_ids.data());
            } else {
#ifndef QWEN4_SERVE_MOCK_ONLY
                const std::span<const int32_t> hist = ar.use_full_history_penalty
                    ? std::span<const int32_t>(ar.full_history_tokens)
                    : std::span<const int32_t>(ar.generated_tokens);
                const bool has_pen = (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f);
                vo = sr.topk64.verify_speculative_block(
                    std::span<const int32_t>(ar.drafts.data(), size_t(K)),
                    (is_df_spec && ar.sp.temperature > 0.0f && ar.has_draft_dists) ? ar.draft_dists.data() : nullptr,
                    ar.sp, uint64_t(old_pos[bi]), has_pen, hist);
#else
                vo = verify_speculative_greedy(ar.drafts.data(), K, sr.argmax_ids.data());
#endif
            }

            to_send[bi].reserve(vo.emitted.size());
            for (int32_t tid : vo.emitted) {
                if (is_stop_token(ar, tid)) {
                    hit_stop[bi] = true;
                    stop_toks[bi] = tid;
                    break;
                }
                to_send[bi].push_back(tid);
                ar.generated_tokens.push_back(tid);
                if (ar.use_full_history_penalty) ar.full_history_tokens.push_back(tid);
                if (ar.use_suffix_pld && ar.suffix_lu) ar.suffix_lu->append(tid);
                if (ar.cb.observe_token(tid) && !ar.cb_loop_logged) {
                    ar.cb_loop_logged = true;
                    metrics_.cb_loop_trips.fetch_add(1, std::memory_order_relaxed);
                    if (cfg_.verbose) {
                        std::fprintf(stderr, "[qwen4_serve][CB] req=%llu slot=%d repetition loop detected (period=%zu)\n",
                                     static_cast<unsigned long long>(ar.req.req_id), sid, ar.cb.detected_period());
                    }
                }
                if (cb_abort_on_loop_ && ar.cb.loop_tripped()) {
                    hit_stop[bi] = true;
                    break;
                }
                if (ar.generated_tokens.size() >= ar.max_new_clamped) {
                    hit_len[bi] = true;
                    break;
                }
            }

            if (!to_send[bi].empty() && use_topk64 &&
                (ar.sp.presence_penalty != 0.0f || ar.sp.repetition_penalty != 1.0f)) {
                backend_->topk64_add_presence(sid, to_send[bi]);
            }

            commit_sids[bi] = sid;
            commit_ns[bi]   = (hit_stop[bi] || hit_len[bi])
                ? std::min(vo.accepted_count + 1, static_cast<int>(to_send[bi].size()) + 1)
                : (vo.accepted_count + 1);
            bonus_toks[bi]  = vo.bonus_token;
            const double obs_al = double(vo.accepted_count + 1);
            if (ar.spec_probe_rounds < 6) {
                ar.ema_spec_al = (ar.ema_spec_al * double(ar.spec_probe_rounds) + obs_al) /
                                 double(ar.spec_probe_rounds + 1);
            } else {
                ar.ema_spec_al = 0.82 * ar.ema_spec_al + 0.18 * obs_al;
            }
            ar.spec_probe_rounds += 1;
            if (is_df_spec) {
                ar.prob_cal.update(ar.draft_top1_probs.data(), ar.has_draft_top1_probs, vo.accepted_count, K);
                ar.pld_hyst.observe_verify(vo.accepted_count);
            }
        }

        try {
            (void)backend_->commit_speculative_batch(commit_sids, commit_ns, T_slot);
        } catch (const std::exception& e) {
            const std::string msg = std::string("Batched speculative commit failed: ") + e.what();
            for (size_t bi = 0; bi < B; ++bi) {
                const int sid = chunk_sids[bi];
                safe_reset_slot(sid);
                finish_slot_error(slots_[size_t(sid)], msg);
            }
            return;
        }

        // Immediately record committed tokens and stream all accepted tokens to clients!
        const float step_ms = static_cast<float>(now_ms() - t_step0);
        for (size_t bi = 0; bi < B; ++bi) {
            const int sid = chunk_sids[bi];
            auto& slot = slots_[size_t(sid)];
            auto& ar   = *slot.active;
            for (int i = 0; i < commit_ns[bi]; ++i) {
                slot.committed_tokens.push_back(ver_toks[bi][size_t(i)]);
            }
            ar.decode_rounds  += 1;
            ar.decode_emitted += static_cast<int>(to_send[bi].size());
            if (!to_send[bi].empty()) {
                if (!ar.conn->send_tokens(ar.req.req_id, to_send[bi], static_cast<uint32_t>(K), step_ms)) {
                    ar.conn->cancelled.store(true, std::memory_order_release);
                    send_failed[bi] = true;
                }
            }
            if (hit_stop[bi] || hit_len[bi]) {
                ar.decode_end_ms = now_ms();
            }
        }

        if (is_mtp_spec) {
            // True Batched Multi-Slot MTP Update + Autoregressive Draft across ALL B lanes in ONE chain!
            int next_mtp_k = K;
            int min_surv_eff_k = 5;
            size_t n_surv_mtp  = 0u;
            std::vector<BatchMtpLaneReq> bmtp_reqs(B);
            for (size_t bi = 0; bi < B; ++bi) {
                const int sid = chunk_sids[bi];
                auto& slot = slots_[size_t(sid)];
                auto& ar   = *slot.active;
                auto& mr   = bmtp_reqs[bi];
                mr.slot_id      = sid;
                mr.lane_row_off = static_cast<int>(bi) * T_slot;
                mr.n_accepted   = commit_ns[bi];
                if (send_failed[bi] || hit_len[bi]) {
                    for (int i = 0; i < commit_ns[bi]; ++i) mr.shifted_tokens[size_t(i)] = ver_toks[bi][size_t(i)];
                    mr.skip_draft = true;
                } else if (hit_stop[bi]) {
                    for (int i = 0; i < commit_ns[bi] - 1; ++i) {
                        mr.shifted_tokens[size_t(i)] = ver_toks[bi][size_t(1 + i)];
                    }
                    mr.shifted_tokens[size_t(commit_ns[bi] - 1)] =
                        (stop_toks[bi] >= 0) ? stop_toks[bi] : ver_toks[bi][size_t(commit_ns[bi] - 1)];
                    mr.skip_draft = true;
                } else {
                    ar.anchor_tok = bonus_toks[bi];
                    for (int i = 0; i < commit_ns[bi] - 1; ++i) {
                        mr.shifted_tokens[size_t(i)] = ver_toks[bi][size_t(1 + i)];
                    }
                    mr.shifted_tokens[size_t(commit_ns[bi] - 1)] = ar.anchor_tok;
                    mr.skip_draft = false;
                    min_surv_eff_k = std::min(min_surv_eff_k, std::min(5, ar.eff_mtp_k));
                    ++n_surv_mtp;
                }
            }
            if (n_surv_mtp > 0u) {
                if (batch_spec_k_override_ >= 0) {
                    next_mtp_k = std::min(min_surv_eff_k, std::max(1, std::min(5, batch_spec_k_override_)));
                } else if (n_surv_mtp <= 8u && min_surv_eff_k >= 5 && T_slot == 6) {
                    // Keep K = 5 across B=2..8 when T_slot=6 is active (matches V8 M48 dense + V7 Union T=6!)
                    next_mtp_k = 5;
                } else {
                    next_mtp_k = std::min(min_surv_eff_k, 3);
                }
            }
            std::vector<std::array<int32_t, 7>> bmtp_outs;
            bool mtp_ok = true;
            try {
                (void)backend_->mtp_update_and_draft_batch(bmtp_reqs, T_slot, next_mtp_k, bmtp_outs);
            } catch (const std::exception& e) {
                mtp_ok = false;
                if (cfg_.verbose) {
                    std::fprintf(stderr, "[qwen4_serve][WARN] batched MTP fallback to none: %s\n", e.what());
                }
            }
            for (size_t bi = 0; bi < B; ++bi) {
                const int sid = chunk_sids[bi];
                auto& slot = slots_[size_t(sid)];
                auto& ar   = *slot.active;
                if (send_failed[bi]) {
                    slot.mtp_warm_synced       = false;
                    slot.mtp_expected_next_tok = -1;
                    finish_slot(slot, FINISH_CANCEL, "");
                    continue;
                }
                if (hit_stop[bi] || hit_len[bi]) {
                    if (mtp_ok && hit_stop[bi] && stop_toks[bi] >= 0) {
                        slot.mtp_warm_synced       = true;
                        slot.mtp_expected_next_tok = stop_toks[bi];
                    } else {
                        slot.mtp_warm_synced       = false;
                        slot.mtp_expected_next_tok = -1;
                    }
                    finish_slot(slot, hit_stop[bi] ? FINISH_STOP : FINISH_LENGTH, "");
                    continue;
                }
                if (!mtp_ok) {
                    slot.mtp_warm_synced       = false;
                    slot.mtp_expected_next_tok = -1;
                    ar.eff_spec                = SpecMode::None;
                    ar.has_drafts              = false;
                    continue;
                }
                ar.drafts            = bmtp_outs[bi];
                ar.draft_k_avail     = next_mtp_k;
                ar.has_draft_dists   = false;
                ar.has_drafts        = true;
                slot.mtp_warm_synced = true;
            }
            return;
        }

        // Update ALL B lanes' isolated DFlash2 SWA-2048 KV + draft next K tokens (adaptive BLK=4/BLK=8!) in ONE chain!
        double sum_al_surv = 0.0;
        double sum_obs_surv = 0.0;
        int max_blk4_probe = 0;
        size_t n_surv = 0u;
        for (size_t bi = 0; bi < B; ++bi) {
            if (send_failed[bi] || hit_stop[bi] || hit_len[bi]) continue;
            const auto& ar = *slots_[size_t(chunk_sids[bi])].active;
            sum_al_surv += ar.ema_spec_al;
            sum_obs_surv += double(commit_ns[bi]);
            max_blk4_probe = std::max(max_blk4_probe, ar.blk4_rounds_since_probe);
            ++n_surv;
        }
        uint32_t next_draft_k = 7u;
        if (batch_spec_k_override_ >= 0) {
            next_draft_k = (batch_spec_k_override_ <= 3) ? 3u : 7u;
        } else if (B > 8u || n_surv > 8u) {
            next_draft_k = 3u;
        } else if (n_surv > 0u) {
            const double avg_al_post = sum_al_surv / double(n_surv);
            const double obs_al_mean = sum_obs_surv / double(n_surv);
            if (B >= 5u) {
                if (T_slot <= 4 && avg_al_post < 2.25) {
                    // Use 2x faster BLK=4 (`~0.97 ms`) on low-AL stretches (Prose_QA/General),
                    // while keeping BLK=8 unlocked for Code/JSON/Doc_QA/Math_Logic (V=6/8) + instant upward promotion!
                    const bool promote_up = (avg_al_post >= 1.90 && (max_blk4_probe >= 5 || obs_al_mean >= 3.00));
                    next_draft_k = promote_up ? 7u : 3u;
                } else {
                    next_draft_k = 7u;
                }
            } else {
                if (T_slot <= 4 && avg_al_post < 1.95 && max_blk4_probe < 5 && obs_al_mean < 3.00) {
                    next_draft_k = 3u;
                } else {
                    next_draft_k = 7u;
                }
            }
        }

        std::vector<BatchDFlash2LaneReq> bdf_reqs;
        std::vector<size_t> bdf_lane_idx;
        bdf_reqs.reserve(B);
        bdf_lane_idx.reserve(B);

        for (size_t bi = 0; bi < B; ++bi) {
            const int sid = chunk_sids[bi];
            auto& slot = slots_[size_t(sid)];
            auto& ar   = *slot.active;
            if (send_failed[bi]) {
                finish_slot(slot, FINISH_CANCEL, "");
                continue;
            }
            ar.soft_k0_rounds = 0;
            BatchDFlash2LaneReq dr{};
            dr.slot_id       = sid;
            dr.lane_row_off  = static_cast<int>(bi) * T_slot;
            dr.n_accepted    = commit_ns[bi];
            dr.ctx_start_pos = old_pos[bi];
            dr.draft_k       = next_draft_k;
            if (hit_stop[bi] || hit_len[bi]) {
                dr.skip_draft   = true;
                dr.anchor_token = ver_toks[bi][size_t(commit_ns[bi] - 1)];
            } else {
                ar.anchor_tok   = bonus_toks[bi];
                dr.skip_draft   = false;
                dr.anchor_token = ar.anchor_tok;
                if (ar.need_cpu_sampling && ar.sp.temperature > 0.0f) {
                    dr.sampling.enabled            = true;
                    dr.sampling.temperature        = ar.sp.temperature;
                    dr.sampling.top_p              = ar.sp.top_p;
                    dr.sampling.top_k              = ar.sp.top_k;
                    dr.sampling.min_p              = ar.sp.min_p;
                    dr.sampling.presence_penalty   = ar.sp.presence_penalty;
                    dr.sampling.repetition_penalty = ar.sp.repetition_penalty;
                    dr.sampling.temp_scale         = 0.0f;
                    dr.sampling.seed               = ar.sp.seed;
                    dr.sampling.step_salt          = static_cast<uint64_t>(ar.decode_rounds);
                    dr.history_tokens = ar.use_full_history_penalty
                        ? std::span<const int32_t>(ar.full_history_tokens)
                        : std::span<const int32_t>(ar.generated_tokens);
                }
            }
            bdf_reqs.push_back(dr);
            bdf_lane_idx.push_back(bi);
        }

        if (!bdf_reqs.empty()) {
            std::vector<DFlash2BatchLaneOut> bdf_outs;
            bool df_ok = true;
            try {
                (void)backend_->dflash2_update_and_draft_batch(bdf_reqs, bdf_outs);
            } catch (const std::exception& e) {
                df_ok = false;
                if (cfg_.verbose) {
                    std::fprintf(stderr, "[qwen4_serve][WARN] batched DFlash2 fallback to none: %s\n", e.what());
                }
            }
            for (size_t j = 0; j < bdf_reqs.size(); ++j) {
                const size_t bi = bdf_lane_idx[j];
                const int sid = chunk_sids[bi];
                auto& slot = slots_[size_t(sid)];
                auto& ar   = *slot.active;
                if (hit_stop[bi] || hit_len[bi]) {
                    finish_slot(slot, hit_stop[bi] ? FINISH_STOP : FINISH_LENGTH, "");
                    continue;
                }
                if (!df_ok) {
                    ar.eff_spec   = SpecMode::None;
                    ar.has_drafts = false;
                    continue;
                }
                ar.drafts               = bdf_outs[j].draft_ids;
                ar.draft_k_avail        = int(next_draft_k);
                if (next_draft_k <= 3u) ar.blk4_rounds_since_probe += 1;
                else                    ar.blk4_rounds_since_probe  = 0;
                ar.has_draft_dists      = bdf_outs[j].has_draft_dists;
                if (ar.has_draft_dists) ar.draft_dists = bdf_outs[j].draft_dists;
                ar.has_draft_top1_probs = bdf_outs[j].has_top1_prob;
                if (ar.has_draft_top1_probs) ar.draft_top1_probs = bdf_outs[j].top1_prob;
                maybe_apply_pld(ar);
                ar.has_drafts = true;
            }
            if (!cfg_.mock_mode && is_df_spec) {
                uint32_t max_pos_b = 0u;
                for (uint32_t p : old_pos) max_pos_b = std::max(max_pos_b, p);
                cost_model_.observe_batch(B, T_slot, max_pos_b, now_ms() - t_step0);
            }
        }
    }

    static bool is_stop_token(const ActiveRequestState& ar, int32_t tid) noexcept {
        return !ar.stop_set.empty() && ar.stop_set.find(tid) != ar.stop_set.end();
    }

    void send_error_done(const std::shared_ptr<ClientConn>& conn,
                         uint64_t req_id,
                         uint32_t prompt_tokens,
                         const std::string& err) {
        DoneMessage dm{};
        dm.req_id        = req_id;
        dm.finish_reason = FINISH_ERROR;
        dm.prompt_tokens = prompt_tokens;
        dm.err_msg       = err;
        if (conn) (void)conn->send_done(dm);
        metrics_.requests_errors.fetch_add(1, std::memory_order_relaxed);
    }

    void finish_slot_error(ServeSlot& slot, const std::string& err) {
        if (!slot.active) return;
        metrics_.hbm_pool_plans.store(backend_->hbm_pool_plans(), std::memory_order_relaxed);
        metrics_.hbm_pool_used_bytes.store(backend_->hbm_pool_used_bytes(), std::memory_order_relaxed);
        if (err.find("plan alloc failed") != std::string::npos) {
            std::fprintf(stderr, "[qwen4_serve] PlanCache[OOM]: %s\n", backend_->plan_cache_summary().c_str());
            std::fflush(stderr);
        }
        const auto& ar = *slot.active;
        DoneMessage dm{};
        dm.req_id            = ar.req.req_id;
        dm.finish_reason     = FINISH_ERROR;
        dm.prompt_tokens     = static_cast<uint32_t>(ar.req.prompt_ids.size());
        dm.completion_tokens = static_cast<uint32_t>(ar.generated_tokens.size());
        dm.ttft_ms           = static_cast<float>(ar.ttft_ms);
        dm.err_msg           = err;
        (void)ar.conn->send_done(dm);
        if (cfg_.verbose) {
            std::fprintf(stderr, "[qwen4_serve][ERROR] req=%llu slot=%d prompt=%u: %s\n",
                         static_cast<unsigned long long>(dm.req_id), slot.slot_id,
                         dm.prompt_tokens, err.c_str());
        }
        metrics_.requests_errors.fetch_add(1, std::memory_order_relaxed);
        slot.active.reset();
        slot.state     = SlotLifecycle::IdleClean;
        slot.last_used = ++use_seq_;
        update_slot_metrics();
    }

    void finish_slot(ServeSlot& slot, FinishReason reason, const std::string& err_msg) {
        if (!slot.active) return;
        auto& ar = *slot.active;
        const double t_end = (ar.decode_end_ms > 0.0) ? ar.decode_end_ms : now_ms();
        const double dec_ms = (ar.decode_start_ms > 0.0) ? std::max(0.0, t_end - ar.decode_start_ms) : 0.0;
        const double mean_al = (ar.decode_rounds > 0)
                                   ? (double(std::max(1, ar.decode_emitted)) / double(ar.decode_rounds))
                                   : 1.0;

        DoneMessage dm{};
        dm.req_id            = ar.req.req_id;
        dm.finish_reason     = static_cast<uint32_t>(reason);
        dm.prompt_tokens     = static_cast<uint32_t>(ar.req.prompt_ids.size());
        dm.completion_tokens = static_cast<uint32_t>(ar.generated_tokens.size());
        dm.ttft_ms           = static_cast<float>(ar.ttft_ms);
        dm.decode_ms         = static_cast<float>(dec_ms);
        dm.mean_al           = static_cast<float>(mean_al);
        dm.err_msg           = err_msg;
        (void)ar.conn->send_done(dm);

        metrics_.hbm_pool_plans.store(backend_->hbm_pool_plans(), std::memory_order_relaxed);
        metrics_.hbm_pool_used_bytes.store(backend_->hbm_pool_used_bytes(), std::memory_order_relaxed);
        static const bool log_plan_stats = []() {
            const char* ev = std::getenv("QWEN4_LOG_PLAN_STATS");
            return ev && ev[0] && std::strcmp(ev, "0") != 0;
        }();
        if (log_plan_stats) {
            const uint64_t comp = metrics_.requests_completed.load(std::memory_order_relaxed);
            if (comp <= 5u || (comp % 10u) == 0u) {
                std::printf("[qwen4_serve] PlanCache[req=%llu]: %s\n",
                            static_cast<unsigned long long>(comp), backend_->plan_cache_summary().c_str());
                std::fflush(stdout);
            }
        }
        if (reason == FINISH_CANCEL) {
            metrics_.requests_cancelled.fetch_add(1, std::memory_order_relaxed);
        } else if (reason == FINISH_ERROR) {
            metrics_.requests_errors.fetch_add(1, std::memory_order_relaxed);
        } else {
            metrics_.requests_completed.fetch_add(1, std::memory_order_relaxed);
            metrics_.total_prompt_tokens.fetch_add(dm.prompt_tokens, std::memory_order_relaxed);
            metrics_.total_completion_tokens.fetch_add(dm.completion_tokens, std::memory_order_relaxed);
            if (ar.decode_emitted > 0 && dec_ms > 0.1) {
                metrics_.record_decode(ar.decode_emitted, dec_ms, mean_al);
            }
        }

        if (cfg_.verbose) {
            const double dec_tps = (ar.decode_emitted > 0 && dec_ms > 0.1)
                                       ? (1000.0 * double(ar.decode_emitted) / dec_ms)
                                       : 0.0;
            std::printf("[qwen4_serve] req=%llu slot=%d spec=%s finish=%u prompt=%u gen=%u ttft=%.1fms dec=%.1fms (%.1f tok/s, AL=%.2f)\n",
                        static_cast<unsigned long long>(dm.req_id), slot.slot_id,
                        spec_mode_str(ar.eff_spec), dm.finish_reason,
                        dm.prompt_tokens, dm.completion_tokens,
                        dm.ttft_ms, dm.decode_ms, dec_tps, dm.mean_al);
            std::fflush(stdout);
        }

        slot.active.reset();
        slot.last_used = ++use_seq_;
        // Keep completed slot warm in HBM for 0-ms multi-turn reuse, and mark it for deferred
        // idle-time / on-eviction Tier-1 Host-RAM offload (zero TTFT / decode / back-to-back queue stall!).
        if (cfg_.prefix_cache && !slot.committed_tokens.empty() && reason != FINISH_ERROR) {
            slot.state = SlotLifecycle::IdleWarm;
            slot.needs_kv_offload = (kv_store_ != nullptr && slot.committed_tokens.size() >= 1024u);
        } else {
            safe_reset_slot(slot.slot_id, /*offload_before_reset=*/false);
        }
        update_slot_metrics();
    }

    ServeConfig cfg_;
    std::unique_ptr<IServeBackend> backend_;
    std::unique_ptr<Qwen4TieredKvStore> kv_store_;
    std::vector<ServeSlot> slots_;
    Qwen4LaneScheduler lane_sched_{};
    Qwen4AdaptiveCostModel cost_model_{};
    RestoreCostGate restore_gate_{};

    int batch_spec_k_override_ = -1;  // -1=auto (B<=4->K=7, B=5..8->adaptive K=3/5/7, B>8->K=3), or env QWEN4_BATCH_SPEC_K in {0,1,3,5,7}
    bool adaptive_v_on_ = true;       // Decode V6 D5: E(V)/T(V) adaptive V via DFlash2 top1_prob[7] + online CtxCostModel
    bool tile_interleave_on_ = true;  // Resumable tile-interleaved prefill + SRPT/aging (`Qwen4LaneScheduler`)
    size_t pf_slice_toks_solo_ = 8192u;
    size_t pf_slice_toks_concurrent_ = 4096u;
    bool cb_abort_on_loop_ = false;   // Set QWEN4_SERVE_CIRCUIT_BREAKER=1 to abort on 8-gram repetition loop
    bool restore_gate_on_ = true;     // Dynamic `hc_copy_wins` Tier-2 SSD vs V7 prefill cost gate
    uint64_t arrive_seq_ = 0ull;
    uint64_t use_seq_ = 0ull;
    std::atomic<uint64_t> seed_seq_{1ull};

    int listen_fd_ = -1;
    std::thread io_thread_;
    std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    std::deque<PendingJob> pending_queue_;
    std::atomic<bool> has_pending_{false};
    ServerMetrics metrics_;
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT,  handle_signal);
    std::signal(SIGTERM, handle_signal);

    try {
        ServeConfig cfg{};
        if (!parse_args(argc, argv, cfg)) return 0;

        std::unique_ptr<IServeBackend> backend;
#ifdef QWEN4_SERVE_MOCK_ONLY
        cfg.mock_mode = true;
        backend = std::make_unique<MockQwen4Backend>();
#else
        if (cfg.mock_mode) {
            backend = std::make_unique<MockQwen4Backend>();
        } else {
            // Check module_id validity + optional QWEN4_ALLOWED_MODULES right at CLI entry before touching Synapse!
            if (!is_allowed_gaudi_module(cfg.module_id)) {
                const char* allow = std::getenv("QWEN4_ALLOWED_MODULES");
                throw std::invalid_argument(
                    "BLOCKED: --module-id " + std::to_string(cfg.module_id) +
                    " is not allowed (valid range 0..7" +
                    ((allow && *allow) ? (", QWEN4_ALLOWED_MODULES=" + std::string(allow)) : "") + ").");
            }
            backend = std::make_unique<RealQwen4Backend>();
        }
#endif

        Qwen4Server server(cfg, std::move(backend));
        server.start();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[qwen4_serve][FATAL] %s\n", e.what());
        return 1;
    }
}
