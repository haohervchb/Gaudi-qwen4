// SPDX-License-Identifier: Apache-2.0
// Standalone Bare-Metal Direct-SCAL Qwen4-35B-A3B-Dflash2 5-Layer Speculative Drafter Engine.
//
// Architecture (`Qwen4-35B-A3B-Dflash2`):
//   - 5 layers, H = 2048, I = 6144, Hq = 16, Hkv = 2 (8Q/KV), head_dim = 128, SWA = 2048
//   - is_causal = true within 8-token draft block [anchor, MASK x 7] (configurable)
//   - use_gemma_norm = false (ALL RMSNorms unshifted * w, eps = 1e-6)
//   - Full 128-dim NeoX split-half RoPE (theta = 10,000,000)
//   - 2-tap DFlashGroupedConv (num_groups = 128, group_size = 16) before & after Attention and MLP
//   - Shared target `embed_tokens` (BF16 [248320, 2048]) and `lm_head` (FP8 or BF16 [248320, 2048])
//   - 24-TPC exact Top-16 candidate extraction + Host-RAM CandidateSelector left-to-right greedy walk
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_sampling.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace qwen4_direct {

struct DFlash2Dims {
    static constexpr uint32_t kNumLayers    = 5;
    static constexpr uint32_t kHidden       = 2048;
    static constexpr uint32_t kInter        = 6144;
    static constexpr uint32_t kTapDim       = 10240;  // 5 target layers * 2048
    static constexpr uint32_t kNumQHeads    = 16;
    static constexpr uint32_t kNumKVHeads   = 2;
    static constexpr uint32_t kHeadDim      = 128;
    static constexpr uint32_t kQDim         = 2048;
    static constexpr uint32_t kKVDim        = 256;
    static constexpr uint32_t kQKVDim       = 2560;   // Q(2048) + K(256) + V(256)
    static constexpr uint32_t kConvProjDim  = 512;    // 2 sides * 2 taps * 128 groups
    static constexpr uint32_t kSwaWindow    = 2048;
    static constexpr uint32_t kBlockSize    = 8;
    static constexpr uint32_t kDraftSteps   = 7;
    static constexpr uint32_t kVocab        = 248320;
    static constexpr uint32_t kSelectorRank = 256;
    static constexpr uint32_t kSelectorTopK = 16;
    static constexpr int32_t  kMaskTokenId  = 248077;
    static constexpr float    kRmsNormEps   = 1.0e-6f;
    static constexpr double   kRopeTheta    = 10000000.0;
};

struct DFlash2Config {
    std::string tpc_dir  = fp8_path("kernels/build");
    std::string desc_dir = fp8_path("direct/mme_descs_df");

    // Precision toggles:
    //   use_fp8_layers: FP8 per-channel GEMMs for df.fc, df.kv5, qkv, o, mlp_w13, mlp_w2 (conv_proj & sel_proj stay BF16)
    //   use_fp8_lm_head: FP8 per-channel GEMM for shared target lm_head (2x faster, 100% token parity!)
    bool use_fp8_layers  = true;
    bool use_fp8_lm_head = true;
    bool causal          = true;   // Official Qwen4-35B-A3B-Dflash2 config: is_causal = true

    uint32_t max_rope_seq   = 65536;
    uint32_t max_slots      = 16;    // Independent per-slot SWA-2048 KV caches (10 MiB/slot -> 160 MiB for 16 slots!)
    uint32_t split_kv_thresh = 128;  // Use 24-TPC split-3 FlashGQA when ctx_len > split_kv_thresh
    uint32_t split_kv_parts  = 3;    // 16 items * 3 splits = 48 items = exact 2x 24-TPC saturation

    // External shared target weights in HBM (required; not stored in qwen4_dflash2.ep4w):
    uint64_t external_embed_tokens_bf16 = 0;  // BF16 [248320, 2048]
    uint64_t external_lm_head_bf16      = 0;  // BF16 [248320, 2048] (required if !use_fp8_lm_head)
    uint64_t external_lm_head_f8_w      = 0;  // F8   [248320, 2048] (required if use_fp8_lm_head)
    uint64_t external_lm_head_f8_s_int  = 0;  // F32  [248320] pre-interleaved scales (required if use_fp8_lm_head)

    // Phase 6B MME SWA-2048 fast-path (auto-enabled when opt kernels/descs exist; auto-falls back to TPC split-3 if missing):
    std::string opt_tpc_dir  = fp8_path("kernels/build_opt");
    std::string opt_desc_dir = fp8_path("direct/mme_descs_opt");
    bool enable_mme_swa      = true;
    uint32_t mme_swa_thresh  = 32;   // Use direct TPC for ctx_len <= 32; MME SWA (W=512/1024/2048) for ctx_len > 32
};

struct DFlash2Timings {
    double ctx_upload_us    = 0.0;
    double ctx_gpu_us       = 0.0;
    double draft_upload_us  = 0.0;
    double draft_gpu_us     = 0.0;
    double draft_dl_us      = 0.0;
    double selector_cpu_us  = 0.0;
    double total_draft_us   = 0.0;  // draft_upload + draft_gpu + draft_dl + selector_cpu
};

struct DFlash2StepDebug {
    std::array<int32_t, 7 * 16> candidate_ids{};
    std::array<float,   7 * 16> unary_logits{};
    std::array<uint16_t, 7 * 256> selector_hidden_bf16{};
    std::vector<uint16_t> final_norm_hidden_bf16;  // optional [8, 2048] if `capture_hidden == true`
    bool capture_hidden = false;
};

// Stochastic conditional draft sampling controls for lossless Sun et al. (2024) Block Verification.
// When `enabled == false` or `temperature <= 0.0f`, DFlash2 uses bit-exact greedy CandidateSelector.
struct DFlash2DraftSampling {
    bool     enabled            = false;
    float    temperature        = 0.0f;
    float    top_p              = 1.0f;
    int32_t  top_k              = 0;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    float    temp_scale         = 0.0f;  // <= 0 => auto: 1.00 (exact target temperature; Card 5 zero-var optimal)
    uint64_t seed               = 0;
    uint64_t step_salt          = 0;
};

struct DFlash2BatchLaneReq {
    uint32_t slot_id         = 0;
    uint32_t n_accepted      = 0;      // 0..8 newly accepted target taps
    uint32_t ctx_start_pos   = 0;      // position of first accepted tap (ignored if n_accepted == 0)
    int32_t  anchor_token_id = 0;      // bonus token for next draft block
    uint32_t draft_k         = 7u;     // requested draft tokens (1..7); <=3 enables BLK=4 fast path
    bool     skip_draft      = false;  // true = sync context KV only (e.g., finished slot)
    DFlash2DraftSampling     sampling{};
    std::span<const int32_t> history_tokens{};
};

struct DFlash2BatchLaneOut {
    std::array<int32_t, 7>        draft_ids{};
    std::array<SparseProbDist, 7> draft_dists{};
    bool                          has_draft_dists = false;
    std::array<float, 7>          top1_prob{};
    bool                          has_top1_prob = false;
};

struct DFlash2ProjAddr {
    uint64_t bf16  = 0;
    uint64_t w     = 0;
    uint64_t s     = 0;
    uint64_t s_int = 0;
};

struct DFlash2LayerWeights {
    uint64_t in_norm        = 0;  // F32 [2048] UNSHIFTED
    uint64_t post_norm      = 0;  // F32 [2048] UNSHIFTED
    uint64_t attn_conv_base = 0;  // BF16 [2, 2, 2048]
    uint64_t attn_conv_proj = 0;  // BF16 [512, 2048]
    uint64_t mlp_conv_base  = 0;  // BF16 [2, 2, 2048]
    uint64_t mlp_conv_proj  = 0;  // BF16 [512, 2048]
    DFlash2ProjAddr qkv_proj{};   // [2560, 2048]
    uint64_t q_norm         = 0;  // F32 [128] UNSHIFTED
    uint64_t k_norm         = 0;  // F32 [128] UNSHIFTED
    DFlash2ProjAddr o_proj{};     // [2048, 2048]
    DFlash2ProjAddr mlp_w13{};    // [12288, 2048]
    DFlash2ProjAddr mlp_w2{};     // [2048, 6144]
};

class Qwen4DFlash2Engine {
public:
    Qwen4DFlash2Engine(ep4_direct::DirectRuntime& rt,
                       const ep4_direct::Ep4wLoader& df_pack,
                       const DFlash2Config& cfg);
    ~Qwen4DFlash2Engine();

    Qwen4DFlash2Engine(const Qwen4DFlash2Engine&) = delete;
    Qwen4DFlash2Engine& operator=(const Qwen4DFlash2Engine&) = delete;

    // Per-slot SWA-2048 context KV selection (O(1) host_shared patch_addr, zero extra plan compilation!).
    uint32_t max_slots() const noexcept { return uint32_t(slot_ctx_len_.size()); }
    uint32_t active_slot() const noexcept { return active_slot_; }
    void select_slot(uint32_t slot_id);

    // Reset or roll back committed SWA-2048 context length (O(1), zero GPU work, strictly per-slot!).
    void reset_kv() noexcept { reset_kv(active_slot_); }
    void reset_kv(uint32_t slot_id) noexcept {
        if (slot_id < slot_ctx_len_.size()) {
            slot_ctx_len_[slot_id] = 0u;
            if (slot_id == active_slot_) {
                pending_ctx_T_ = 0u;
                pending_ctx_pos_ = 0u;
            }
        }
    }
    void rollback_kv(uint32_t new_ctx_len) noexcept { rollback_kv(active_slot_, new_ctx_len); }
    void rollback_kv(uint32_t slot_id, uint32_t new_ctx_len) noexcept {
        if (slot_id < slot_ctx_len_.size()) {
            if (new_ctx_len < slot_ctx_len_[slot_id]) slot_ctx_len_[slot_id] = new_ctx_len;
            if (slot_id == active_slot_) {
                pending_ctx_T_ = 0u;
                pending_ctx_pos_ = 0u;
            }
        }
    }
    uint32_t ctx_len() const noexcept { return ctx_len(active_slot_); }
    uint32_t ctx_len(uint32_t slot_id) const noexcept {
        return (slot_id < slot_ctx_len_.size()) ? slot_ctx_len_[slot_id] : 0u;
    }

    // Flush any deferred `update_context_kv` (when `fuse_ctx_with_draft_ == true`) so HBM KV cache is fully materialized.
    void flush_pending_ctx();

    // Tiered KV snapshot export/import for DFlash2 SWA-2048 context KV (<= 10 MiB).
    static uint64_t ctx_snapshot_bytes(uint32_t ctx_len) noexcept;
    uint64_t export_ctx_snapshot(void* dst_buf, uint64_t dst_cap, uint32_t& out_ctx_len, bool non_temporal = true);
    void import_ctx_snapshot(const void* src_buf, uint64_t src_bytes, uint32_t restored_ctx_len);

    // Reusable HBM input buffer for `update_context_kv` (`BF16 [512, 10240]` = 10 MiB).
    uint64_t d_ctx_in_addr() const noexcept { return d_ctx_in_; }

    // Project `T_ctx` newly committed target tap hidden states (`BF16 [T_ctx, 10240]`) -> `df.fc` ->
    // `df.hidden_norm` -> 5-layer stacked `kv_proj` + `k_norm` + NeoX RoPE-128 -> SWA-2048 ring KV cache
    // at positions `[ctx_start_pos .. ctx_start_pos + T_ctx - 1]`. Advances `ctx_len_ = ctx_start_pos + T_ctx`.
    // Returns GPU execution time in microseconds.
    double update_context_kv(uint64_t d_target_hidden_10240, uint32_t T_ctx, uint32_t ctx_start_pos);

    // Host convenience overload: uploads `h_target_hidden_10240` (BF16 [T_ctx, 10240]) then runs `update_context_kv`.
    double update_context_kv_host(const uint16_t* h_target_hidden_10240,
                                  uint32_t T_ctx,
                                  uint32_t ctx_start_pos,
                                  double* out_upload_us = nullptr);

    // Run ONE complete 7-token DFlash2 draft round at `ctx_len` (using committed SWA-2048 KV cache):
    //   Embed gather -> 5 layers (norm, attn_conv, qkv, qknorm+RoPE, FlashGQA, o_proj, attn_conv, post_norm,
    //   mlp_conv, w13, SwiGLU, w2, mlp_conv) -> df.norm -> sel.hidden_proj + lm_head + 24-TPC Top-16
    //   -> 4.6 KiB download -> Host-RAM CandidateSelector left-to-right walk -> 7 draft token IDs!
    // When `set_draft_sampling()` is active with `temperature > 0`, samples conditionally from DFlash2's
    // real Top-16 distributions `q_0..q_6` and stores them in `last_draft_dists()` for lossless Block Verification.
    DFlash2Timings draft_step(int32_t anchor_token_id,
                              uint32_t ctx_len,
                              std::array<int32_t, 7>& out_draft_ids,
                              DFlash2StepDebug* dbg = nullptr);

    // Explicit stochastic draft step returning both 7 draft IDs and their exact conditional Top-16 `q_dists[7]`.
    DFlash2Timings draft_step_with_probs(int32_t anchor_token_id,
                                         uint32_t ctx_len,
                                         const DFlash2DraftSampling& ds,
                                         std::span<const int32_t> history_tokens,
                                         std::array<int32_t, 7>& out_draft_ids,
                                         std::array<SparseProbDist, 7>& out_draft_dists,
                                         DFlash2StepDebug* dbg = nullptr);

    // Configure stateful stochastic drafting used automatically by subsequent `draft_step()` calls
    // (including via `Qwen4ModelEngine::dflash2_update_and_draft()` without modifying `qwen4_model.*`).
    void set_draft_sampling(const DFlash2DraftSampling& ds,
                            std::span<const int32_t> history_tokens = {});
    void clear_draft_sampling() noexcept;
    bool has_last_draft_dists() const noexcept { return has_last_draft_dists_; }
    const SparseProbDist* last_draft_dists() const noexcept {
        return has_last_draft_dists_ ? last_draft_dists_.data() : nullptr;
    }
    bool has_last_top1_probs() const noexcept { return has_last_top1_probs_; }
    const float* last_top1_probs() const noexcept {
        return has_last_top1_probs_ ? last_top1_probs_.data() : nullptr;
    }

    // Decode V6 D4b: Overlap TPC-only target speculative commit behind MME-heavy DFlash2 lm_head!
    using CommitEmitFn = std::function<void(ep4_direct::DirectPlan& plan, int free_sob)>;
    void attach_deferred_commit(uint64_t commit_key,
                                uint32_t commit_B,
                                CommitEmitFn emit_fn,
                                std::function<void()> flush_fn);
    bool has_deferred_commit() const noexcept { return deferred_commit_active_; }
    void flush_deferred_commit();

    // Update SWA-2048 context KV without running a draft_step (e.g. final warm-cache sync on hit_stop/hit_len).
    double update_context_only(uint64_t d_target_hidden_10240, uint32_t T_ctx, uint32_t ctx_start_pos) {
        return update_context_kv(d_target_hidden_10240, T_ctx, ctx_start_pos);
    }
    // One-shot flag causing the immediately following `draft_step()` call (e.g. inside
    // `Qwen4ModelEngine::dflash2_update_and_draft`) to skip GPU drafting after updating context KV.
    void set_skip_next_draft_step(bool skip) noexcept { skip_next_draft_step_ = skip; }

    // Fuse `update_context_kv(d_ctx_in_, 1..8, start_pos)` + immediately following `draft_step()`
    // into ONE single `upload_batch_sync` + ONE hardware-chained `run_chain({p_ctx, p0, p1})`!
    // Defaults to false so standalone `update_context_kv()` callers remain immediately synchronous.
    void set_fuse_ctx_with_draft(bool enable) noexcept { fuse_ctx_with_draft_ = enable; }
    bool fast_p3_enabled() const noexcept { return fast_p3_ready_; }

    // Single-chain update + draft helper (1 upload + 1 hardware chain + 1 download).
    DFlash2Timings update_and_draft_chained(uint64_t d_target_hidden_10240,
                                            uint32_t T_ctx,
                                            uint32_t ctx_start_pos,
                                            int32_t anchor_token_id,
                                            std::array<int32_t, 7>& out_draft_ids,
                                            DFlash2StepDebug* dbg = nullptr);

    // Decode V7: One-shot pre-plan (e.g. 24-TPC tap_gather) + optional small host upload fused into the next
    // `draft_step` / `update_context_kv` / `batch_update_and_draft` upload_batch_sync + run_chain!
    void set_next_pre_plan(ep4_direct::DirectPlan* plan,
                           const void* up_src = nullptr,
                           uint64_t up_dst = 0,
                           uint64_t up_bytes = 0) noexcept {
        next_pre_plan_ = plan;
        next_pre_up_dst_ = up_dst;
        next_pre_up_bytes_ = (up_src && up_dst && up_bytes > 0 && up_bytes <= sizeof(next_pre_up_buf_)) ? up_bytes : 0ull;
        if (next_pre_up_bytes_ > 0ull) {
            std::memcpy(next_pre_up_buf_.data(), up_src, size_t(next_pre_up_bytes_));
        }
    }

    // True Batched Multi-Slot DFlash2 (`B = 2..8` lanes in ONE upload + ONE hardware chain + ONE download,
    // reading 670 MB weights ONCE instead of B times — ~5x faster than serial per-lane drafting!).
    // `d_ctx_in_` must already contain each lane `bi`'s `n_accepted` taps at rows `[bi * ctx_stride ..]`.
    bool batch_ready() const noexcept { return batch_ready_; }
    uint32_t max_batch_lanes() const noexcept { return v8_batch_ready_ ? kMaxBatchLanes : 8u; }
    double batch_update_and_draft(std::span<const DFlash2BatchLaneReq> reqs,
                                  uint32_t ctx_stride,
                                  std::vector<DFlash2BatchLaneOut>& outs);

    // Exact Host-RAM CandidateSelector greedy left-to-right walk (exposed for unit tests / golden validation).
    void run_candidate_selector_greedy(int32_t anchor_token_id,
                                       const int32_t* cand_ids_7x16,
                                       const float* unary_logits_7x16,
                                       const uint16_t* sel_h_bf16_7x256,
                                       std::array<int32_t, 7>& out_draft_ids,
                                       float* out_top1_probs_7 = nullptr) const;

    // Fast AVX2 Host-RAM CandidateSelector stochastic conditional walk (< 12 us!):
    // computes exact Top-16 conditional distributions `q_0..q_6` and samples `d_0..d_6 ~ q_0..q_6`.
    void run_candidate_selector_stochastic(int32_t anchor_token_id,
                                           const int32_t* cand_ids_7x16,
                                           const float* unary_logits_7x16,
                                           const uint16_t* sel_h_bf16_7x256,
                                           const DFlash2DraftSampling& ds,
                                           const std::unordered_set<int32_t>* base_history_set,
                                           std::array<int32_t, 7>& out_draft_ids,
                                           std::array<SparseProbDist, 7>& out_draft_dists,
                                           float* out_top1_probs_7 = nullptr) const;

    // Optional full [7, 16, 16] edge-score matrix computation for exact golden parity comparison.
    void compute_selector_edge_scores(int32_t anchor_token_id,
                                      const int32_t* cand_ids_7x16,
                                      const float* unary_logits_7x16,
                                      const uint16_t* sel_h_bf16_7x256,
                                      float* out_scores_7x16x16) const;

    // Accessors for HBM diagnostics / golden KV inspection.
    static constexpr uint64_t kSlotKvHalfBytes =
        uint64_t(DFlash2Dims::kNumLayers) * uint64_t(DFlash2Dims::kNumKVHeads) *
        uint64_t(DFlash2Dims::kSwaWindow) * uint64_t(DFlash2Dims::kHeadDim) * 2ull;  // 5 MiB per slot
    uint64_t slot_k_addr(uint32_t slot_id) const noexcept { return d_k_cache_ + uint64_t(slot_id) * kSlotKvHalfBytes; }
    uint64_t slot_v_addr(uint32_t slot_id) const noexcept { return d_v_cache_ + uint64_t(slot_id) * kSlotKvHalfBytes; }
    uint64_t d_k_cache_addr() const noexcept { return slot_k_addr(active_slot_); }
    uint64_t d_v_cache_addr() const noexcept { return slot_v_addr(active_slot_); }
    uint64_t d_h_final_addr() const noexcept { return d_h_final_; }
    uint64_t hbm_used_bytes() const noexcept { return hbm_cur_; }
    uint64_t sram_peak_bytes() const noexcept { return sram_peak_; }
    bool mme_swa_enabled() const noexcept { return mme_swa_ready_; }
    const DFlash2Config& config() const noexcept { return cfg_; }

private:
    uint64_t hbm_alloc(uint64_t bytes, uint64_t align = 256ull);
    uint64_t upload_tensor(const ep4_direct::Ep4wLoader& pack, const std::string& name);
    DFlash2ProjAddr upload_proj(const ep4_direct::Ep4wLoader& pack, const std::string& prefix);
    void build_ctx_plans();
    void build_draft_plans();
    void bind_ctx_plan_slot(ep4_direct::DirectPlan* plan, uint32_t slot_id);
    void bind_draft_plan_slot(ep4_direct::DirectPlan* plan, uint32_t slot_id);
    void append_layer_stages(ep4_direct::DirectPlan& plan,
                             uint32_t li,
                             bool use_split_attn,
                             uint32_t mme_swa_W,
                             int& sob,
                             int& prev_sob,
                             uint32_t& prev_target,
                             bool end_plan_at_l4 = false);
    ep4_direct::DirectPlan* get_or_build_c1_body_plan(bool use_split_attn, uint32_t mme_swa_W);
    ep4_direct::DirectPlan* get_or_build_c1_head_commit_plan(uint64_t commit_key, const CommitEmitFn& emit_fn);
    ep4_direct::DirectPlan* get_or_build_batch_head_plan(uint32_t B, uint32_t blk_sz);
    ep4_direct::DirectPlan* get_or_build_batch_head_commit_plan(uint32_t B,
                                                                uint32_t blk_sz,
                                                                uint64_t commit_key,
                                                                const CommitEmitFn& emit_fn,
                                                                int commit_mode);
    ep4_direct::DirectPlan* get_or_build_batch_commit_only_plan(uint64_t commit_key, const CommitEmitFn& emit_fn);
    const ep4_direct::MmeTemplate& get_or_load_bgemm_template(bool is_pv, uint32_t G, uint32_t Q, uint32_t W);
    void run_selector_greedy_n(int32_t anchor_token_id,
                               const int32_t* cand_ids,
                               const float* unary_logits,
                               const uint16_t* sel_h_bf16,
                               uint32_t n_steps,
                               std::array<int32_t, 7>& out_draft_ids,
                               float* out_top1_probs_7 = nullptr) const;

    ep4_direct::DirectRuntime& rt_;
    DFlash2Config cfg_;
    std::vector<uint32_t> slot_ctx_len_;
    uint32_t active_slot_ = 0;
    std::unordered_map<ep4_direct::DirectPlan*, uint32_t> plan_bound_slot_;

    // HBM Arena
    ep4_direct::DeviceMem hbm_arena_;
    uint64_t hbm_cur_ = 0;
    uint64_t sram_peak_ = 0;

    // Host RAM CandidateSelector codebooks (254 MiB total, ZERO HBM used!)
    std::vector<uint16_t> h_pred_cb_;  // BF16 [248320, 256]
    std::vector<uint16_t> h_succ_cb_;  // BF16 [248320, 256]

    // TPC Kernel ISAs (all < 32 KiB .text, LUT-free)
    uint64_t isa_rmsnorm_conv_ = 0;
    uint64_t isa_qknorm_rope_  = 0;
    uint64_t isa_attn_direct_  = 0;
    uint64_t isa_attn_split_   = 0;
    uint64_t isa_attn_merge_   = 0;
    uint64_t isa_swiglu_       = 0;
    uint64_t isa_topk16_       = 0;
    uint64_t isa_mme_sm_blk_   = 0;
    uint64_t isa_mme_o_quant_  = 0;
    uint64_t isa_conv_res_norm_     = 0;
    uint64_t isa_topk16_fast_       = 0;
    uint64_t isa_qknorm_rope_fast_  = 0;
    uint64_t isa_v8_ctx_scatter_    = 0;
    uint64_t isa_v8_swa_gather_     = 0;
    uint64_t isa_v8_mme_sm_batch_   = 0;
    uint64_t isa_v8_attn_direct_b_  = 0;
    uint64_t isa_v8_swiglu_lut_     = 0;
    bool     v8_batch_ready_        = false;
    bool     mme_swa_ready_         = false;
    bool     fast_p3_ready_         = false;
    bool     mme_swa_b2_ready_      = false;
    bool     lm_tiled_ready_        = false;
    bool     lm_tiled_batch_ready_  = false;
    bool     batch_ready_           = false;

    // Batched Multi-Slot DFlash2 (`B = 2..16`, `BLK in {4, 8}`) MME templates, scratch & cached host-code plans
    static constexpr uint32_t kMaxBatchLanes = 16u;
    struct BatchCtxPlanEntry {
        std::unique_ptr<ep4_direct::DirectPlan> plan;
        std::array<uint32_t, kMaxBatchLanes> bound_slots{};
        bool bound_valid      = false;
        bool slot_independent = false;
    };
    struct BatchDraftChainEntry {
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, 5> layer_plans;
        std::array<uint8_t, 5> layer_owner{0, 1, 2, 3, 4};
        uint8_t num_body_plans = 5;
        std::unique_ptr<ep4_direct::DirectPlan> head_plan;
        std::array<uint32_t, kMaxBatchLanes> bound_slots{};
        bool bound_valid      = false;
        bool slot_independent = false;
    };
    BatchCtxPlanEntry&    get_or_build_batch_ctx_plan(uint32_t B, uint32_t ctx_stride);
    BatchDraftChainEntry& get_or_build_batch_draft_chain(uint32_t B, uint32_t blk_sz, uint32_t mme_swa_W);

    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_conv_proj_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_qkv_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_o_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_w13_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_w2_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_sel_proj_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_lm_full_b_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_lm_t62080_b_;
    std::unordered_map<uint64_t, ep4_direct::MmeTemplate> m_bgemm_cache_;

    // Batched SRAM buffers (body starts at sram_base + 0x10000, strictly < 0x1FC0000 Decode V6 pin guard!)
    uint64_t sb_h_res_       = 0;
    uint64_t sb_h_final_     = 0;
    uint64_t sb_h_final_f8_  = 0;
    uint64_t sb_h_final_sx_  = 0;
    uint64_t sb_x_bf16_      = 0;
    uint64_t sb_coeffs_      = 0;
    uint64_t sb_conv_bf16_   = 0;
    uint64_t sb_conv_f8_     = 0;
    uint64_t sb_conv_sx_     = 0;
    uint64_t sb_qkv_raw_     = 0;
    uint64_t sb_q_blk_       = 0;
    uint64_t sb_k_blk_       = 0;
    uint64_t sb_v_blk_       = 0;
    uint64_t sb_o_bf16_      = 0;
    uint64_t sb_o_f8_        = 0;
    uint64_t sb_o_sx_        = 0;
    uint64_t sb_o_raw_       = 0;
    uint64_t sb_gu_raw_      = 0;
    uint64_t sb_mlp_bf16_    = 0;
    uint64_t sb_mlp_f8_      = 0;
    uint64_t sb_mlp_sx_      = 0;
    uint64_t sb_m_raw_       = 0;
    uint64_t sb_swa_base_    = 0;
    uint64_t sb_swa_limit_   = 0;
    uint64_t sb_part_vals_   = 0;
    uint64_t sb_part_ids_    = 0;

    // Batched HBM buffers (logits + SWA HBM spill for huge B=16 W=2048 + fallback meta/out if PCIe IO disabled)
    uint64_t d_batch_logits_    = 0;
    uint64_t d_batch_swa_hbm_   = 0;  // 80 MiB HBM spill for 3D BGEMM K/V/scores when > SRAM budget
    uint64_t d_batch_meta_buf_  = 0;  // Fallback HBM or PCIe VA for block_ids + lane_meta
    uint64_t d_batch_lane_meta_ = 0;  // VA of [64, 16] I32 lane meta
    uint64_t d_batch_ctx_pos_   = 0;  // VA of [128] I32 ctx pos
    uint64_t d_batch_ctx_slots_ = 0;  // VA of [16] I32 slot_ids
    uint64_t d_batch_out_buf_   = 0;
    uint64_t d_batch_cand_vals_ = 0;
    uint64_t d_batch_cand_ids_  = 0;
    uint64_t d_batch_sel_h_     = 0;

    // DFlash2 V8 Zero-DMA Coherent PCIe Host IO Arena (128 KiB, page-aligned, unmapped in destructor)
    void*    pcie_io_raw_       = nullptr;
    uint64_t pcie_io_va_        = 0;
    bool     pcie_io_enabled_   = false;

    std::unordered_map<uint64_t, BatchCtxPlanEntry>    batch_ctx_plans_;
    std::unordered_map<uint64_t, BatchDraftChainEntry> batch_draft_chains_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_head_plans_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_commit_only_plans_;

    // MME Templates
    static constexpr std::array<uint32_t, 14> kCtxBuckets = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512};
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_fc_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> m_kv5_;
    ep4_direct::MmeTemplate m_conv_proj_;
    ep4_direct::MmeTemplate m_qkv_;
    ep4_direct::MmeTemplate m_o_;
    ep4_direct::MmeTemplate m_w13_;
    ep4_direct::MmeTemplate m_w2_;
    ep4_direct::MmeTemplate m_sel_proj_;
    ep4_direct::MmeTemplate m_lm_full_;
    ep4_direct::MmeTemplate m_lm_t62080_;
    ep4_direct::MmeTemplate m_gqa_qk_256_;
    ep4_direct::MmeTemplate m_gqa_pv_256_;
    ep4_direct::MmeTemplate m_gqa_qk_512_;
    ep4_direct::MmeTemplate m_gqa_pv_512_;
    ep4_direct::MmeTemplate m_gqa_qk_1024_;
    ep4_direct::MmeTemplate m_gqa_pv_1024_;
    ep4_direct::MmeTemplate m_gqa_qk_2048_;
    ep4_direct::MmeTemplate m_gqa_pv_2048_;

    // Weights in HBM
    DFlash2ProjAddr w_fc_{};
    DFlash2ProjAddr w_kv5_{};      // 5 stacked layers [2560, 2048]
    uint64_t w_k_norm5_      = 0;  // F32 [128, 5]
    uint64_t w_hidden_norm_  = 0;  // F32 [2048]
    uint64_t w_final_norm_   = 0;  // F32 [2048]
    uint64_t w_sel_hproj_    = 0;  // BF16 [256, 2048]
    std::array<DFlash2LayerWeights, 5> layers_{};

    // Persistent HBM State & Metadata
    uint64_t d_k_cache_       = 0;  // BF16 [128, 2048, 2, 5] (5 MiB)
    uint64_t d_v_cache_       = 0;  // BF16 [128, 2048, 2, 5] (5 MiB)
    uint64_t d_cos_           = 0;  // F32  [64, max_rope_seq]
    uint64_t d_sin_           = 0;  // F32  [64, max_rope_seq]
    uint64_t d_ctx_in_        = 0;  // BF16 [10240, 512] (10 MiB)
    uint64_t d_ctx_pos_       = 0;  // I32  [512]
    uint64_t d_step_meta_buf_ = 0;  // [0..255]: block_ids I32[8]; [256..511]: draft_meta I32[4]
    uint64_t d_block_ids_     = 0;
    uint64_t d_draft_meta_    = 0;
    uint64_t d_h_res_         = 0;  // BF16 [2048, 8]
    uint64_t d_h_final_       = 0;  // BF16 [2048, 8]
    uint64_t d_out_bundle_    = 0;  // [0]: cand_vals F32[16,7]; [512]: cand_ids I32[16,7]; [1024]: sel_h BF16[256,7]
    uint64_t d_out_cand_vals_ = 0;
    uint64_t d_out_cand_ids_  = 0;
    uint64_t d_out_sel_h_     = 0;
    uint64_t d_dummy_         = 0;

    // Intra-Plan Gaudi2 SRAM Buffers (< 17 MiB / 48 MiB)
    uint64_t s_ctx_f8_       = 0;
    uint64_t s_ctx_sx_       = 0;
    uint64_t s_fc_raw_       = 0;
    uint64_t s_ctx_h_bf16_   = 0;
    uint64_t s_ctx_h_f8_     = 0;
    uint64_t s_ctx_h_sx_     = 0;
    uint64_t s_kv5_raw_      = 0;

    uint64_t s_x_bf16_       = 0;
    uint64_t s_x_f8_         = 0;
    uint64_t s_x_sx_         = 0;
    uint64_t s_coeffs_       = 0;
    uint64_t s_conv_bf16_    = 0;
    uint64_t s_conv_f8_      = 0;
    uint64_t s_conv_sx_      = 0;
    uint64_t s_qkv_raw_      = 0;
    uint64_t s_q_blk_        = 0;
    uint64_t s_k_blk_        = 0;
    uint64_t s_v_blk_        = 0;
    uint64_t s_part_o_       = 0;
    uint64_t s_part_m_       = 0;
    uint64_t s_part_l_       = 0;
    uint64_t s_mme_sc_       = 0;
    uint64_t s_mme_pr_       = 0;
    uint64_t s_mme_octx_     = 0;
    uint64_t s_mme_oblk_     = 0;
    uint64_t s_mme_invl_     = 0;
    uint64_t s_o_bf16_       = 0;
    uint64_t s_o_f8_         = 0;
    uint64_t s_o_sx_         = 0;
    uint64_t s_o_raw_        = 0;
    uint64_t s_o_conv_       = 0;
    uint64_t s_gu_raw_       = 0;
    uint64_t s_mlp_bf16_     = 0;
    uint64_t s_mlp_f8_       = 0;
    uint64_t s_mlp_sx_       = 0;
    uint64_t s_m_raw_        = 0;
    uint64_t s_m_conv_       = 0;
    uint64_t s_h_final_f8_   = 0;
    uint64_t s_h_final_sx_   = 0;
    uint64_t s_logits_       = 0;
    uint64_t s_part_vals_    = 0;
    uint64_t s_part_ids_     = 0;

    // Prepared Hardware-Chained DirectPlans
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> plans_ctx_;
    // Draft plans split cleanly into 2 ARC-chained plans (p0: Embed + L0..L2; p1: L3..L4 + FinalNorm + Sel + LMHead + TopK16)
    // executed in ONE `rt_.run_chain({p0, p1})` submission (zero host wait, zero monitor overflow!).
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_direct_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_direct_p1_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_split_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_split_p1_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme256_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme256_p1_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme512_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme512_p1_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme1024_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme1024_p1_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme2048_p0_;
    std::unique_ptr<ep4_direct::DirectPlan> plan_draft_mme2048_p1_;

    // Stateful stochastic drafting configuration & last emitted Top-16 conditional distributions
    DFlash2DraftSampling draft_sampling_{};
    std::unordered_set<int32_t> draft_history_set_;
    std::array<SparseProbDist, 7> last_draft_dists_{};
    bool has_last_draft_dists_ = false;
    bool skip_next_draft_step_ = false;

    // P3 ctx_kv + draft_step ARC-chain fusion state
    bool     fuse_ctx_with_draft_ = false;
    uint32_t pending_ctx_T_       = 0;
    uint32_t pending_ctx_pos_     = 0;

    // Decode V6 D5: last emitted step-0..6 top-1 probabilities
    std::array<float, 7> last_top1_probs_{};
    bool has_last_top1_probs_ = false;

    // Decode V6 D4b: deferred target speculative commit overlapped behind DFlash2 lm_head MME
    bool                  deferred_commit_active_ = false;
    uint64_t              deferred_commit_key_    = 0;
    uint32_t              deferred_commit_B_      = 0;
    CommitEmitFn          deferred_commit_emit_;
    std::function<void()> deferred_commit_flush_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> c1_body_plans_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> c1_head_commit_plans_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_head_commit_plans_;

    // Decode V7: One-shot chained pre-plan (e.g., 24-TPC tap_gather) + small inline upload buffer
    ep4_direct::DirectPlan* next_pre_plan_     = nullptr;
    uint64_t                next_pre_up_dst_   = 0;
    uint64_t                next_pre_up_bytes_ = 0;
    std::array<uint8_t, 256> next_pre_up_buf_{};
};

}  // namespace qwen4_direct
