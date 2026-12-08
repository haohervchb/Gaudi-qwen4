// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Qwen4-35B-A3B DFlash2 (`DFlash2DraftModel`) Speculative Drafter for Gaudi2.
//
// Zero weight duplication: borrows target model's HBM `lm_head` pointer and host-mmap `embed_tokens`.
// Keeps 254 MB candidate_selector codebooks on host mmap (0 GiB HBM) and 536 MB draft weights in 1 HBM arena.
// Packs ALL 5 causal GQA layers + 4-slice pipelined lm_head + overlapped sel_hp + 2-stage 24-TPC top-16
// into ONE single `host_code` DirectPlan (0 mid-draft host syncs, 0 PDMA downloads!), plus fused
// `ingest_and_draft` single-`run_chain` submission, followed by a ~5 us AVX-512 CPU candidate_selector walk.
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_dims.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4_direct {

struct DFlash2Dims {
    static constexpr uint32_t kNumLayers     = 5;
    static constexpr uint32_t kH             = 2048;
    static constexpr uint32_t kTapCatH       = 10240;  // 5 target layers * 2048
    static constexpr uint32_t kHq            = 16;
    static constexpr uint32_t kHkv           = 2;
    static constexpr uint32_t kHeadDim       = 128;
    static constexpr uint32_t kKvProjDim     = 512;    // 2*128 (K) + 2*128 (V)
    static constexpr uint32_t kInter         = 6144;
    static constexpr uint32_t kGateUpDim     = 12288;  // 2 * 6144
    static constexpr uint32_t kConvKpDim     = 512;    // 2 sides * 2 taps * 128 groups
    static constexpr uint32_t kSlidingWin    = 2048;
    static constexpr uint32_t kBlockSize     = 8;
    static constexpr uint32_t kDraftTokens   = 7;      // block_size - 1
    static constexpr uint32_t kVocab         = 248320;
    static constexpr uint32_t kSelRank       = 256;
    static constexpr uint32_t kSelTopK       = 16;
    static constexpr uint32_t kLmSlices      = 8;      // 8 x 31040 = 248320 pipelined lm_head + Radix-2 top-16 (fastest on Card 6!)
    static constexpr uint32_t kLmSliceCols   = 31040;
    static constexpr uint32_t kTopkPartsPerSlice = 3;  // 21 TPCs/slice (81 vecs/TPC -> ~11 us tail!)
    static constexpr uint32_t kTopkParts     = 24;     // 8 * 3 = 24 parts -> 384 partials/row!
    static constexpr uint32_t kGqaSplits     = 6;      // 2 kvg x 2 q_halves x 6 splits = 24 TPCs!
    static constexpr uint32_t kMaxSlots      = 64;     // True C=64 multi-slot KV ring pool
    static constexpr uint32_t kMaxBatchR     = 128;    // Max native single-plan tokens (B=32xK=4 or B=64xK=2)
    static constexpr uint32_t kMaxBatchRd    = 96;     // Max native single-plan draft tokens (B=32x3)
    static constexpr uint32_t kMaxBatchIngR  = 128;    // Max single-plan batched accepted ingest tokens
    static constexpr uint32_t kMaxNativeB_K2 = 64;     // Native single-plan B for K_block=2 (full C=64!)
    static constexpr uint32_t kMaxNativeB_K3 = 32;     // Native single-plan B for K_block=3 (auto-chunks >32)
    static constexpr uint32_t kMaxNativeB_K4 = 32;     // Native single-plan B for K_block=4 (auto-chunks >32)
    static constexpr uint32_t kMaxNativeB_K6 = 16;     // Native single-plan B for K_block=6 (auto-chunks >16)
    static constexpr uint32_t kSramKvMaxB    = 8;      // B<=8 keeps MME K/V gather in SRAM; B>8 uses HBM!
    static constexpr int32_t  kMaskTokenId   = 248077;
    static constexpr float    kRmsEps        = 1.0e-6f;
    static constexpr float    kRopeTheta     = 10000000.0f;
    static constexpr float    kAttnScale     = 0.08838834764831845f;  // 1 / sqrt(128)
};

struct DFlash2InitOpts {
    std::string ep4w_path        = qwen4_direct::pack_path("qwen4_dflash2_bf16.ep4w");
    std::string kernel_dir       = qwen4_direct::bf16_path("kernels/build");
    std::string mme_dir          = qwen4_direct::bf16_path("direct/mme_descs_df2");
    std::string batch_kernel_dir = qwen4_direct::bf16_path("kernels/build_df2_batch");
    std::string batch_mme_dir    = qwen4_direct::bf16_path("direct/mme_descs_df2_batch");
    uint32_t kv_cap              = 4096;   // Power of 2 >= 2048 (4096 = exact 2048 window; 2048 = lean 2040 window)
    uint32_t max_pos             = 524416; // RoPE cos/sin table rows (512K + 128 native for 500K context!)
    uint32_t max_slots           = 1;      // 1 = C=1 fast path only (0 extra HBM/SRAM); 2..64 = multi-slot batching!
    uint64_t sram_offset         = kScalReserveBytes;
    bool use_host_code           = true;   // Card 6 A/B: 1-plan host_code saves 24..39 us vs sync flush_patches PDMA!
    bool verbose                 = true;
};

enum class DFlash2AttnMode {
    Auto = 0,        // Direct (short ctx) -> MME Q8_K{512,1024,2048} (medium/long ctx, tuned on Card 6!)
    ForceDirect = 1, // Always use 1-pass df2_flash_gqa_d128 single DirectPlan
    ForceSplit  = 2, // Always use 24-TPC df2_flash_gqa_split + df2_flash_gqa_merge single DirectPlan
    ForceMme    = 3, // Always use MME Q8_K{512,1024,2048} attention single DirectPlan
};

struct DFlash2DraftStats {
    double total_ms    = 0.0;
    double device_ms   = 0.0;
    double download_us = 0.0;
    double selector_us = 0.0;
    bool   used_split  = false;
};

class DFlash2Drafter {
public:
    DFlash2Drafter();
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Initialize weights, KV ring cache, RoPE tables, TPC kernels, MME templates, and pre-built SCAL plans.
    // `lm_head_hbm` points to target's BF16 [248320, 2048] lm_head in HBM.
    // `embed_host` points to target's BF16 [248320, 2048] embed_tokens on host RAM (mmap).
    void init(ep4_direct::DirectRuntime& rt,
              uint64_t lm_head_hbm,
              const uint16_t* embed_host,
              const DFlash2InitOpts& opts = {});

    void reset() noexcept { reset_slot(0u); }
    void reset_slot(uint32_t slot) noexcept;
    void rollback(int new_ctx_len) noexcept { rollback_slot(0u, new_ctx_len); }
    void rollback_slot(uint32_t slot, int new_ctx_len) noexcept;
    int ctx_len(uint32_t slot = 0u) const noexcept;
    uint32_t max_slots() const noexcept { return max_slots_; }

    // Project target Tap-A concatenated hidden states H_cat [n_toks, 10240] BF16 (in HBM) ->
    // C = hidden_norm(H_cat @ W_fc^T) -> overwrite draft KV cache ring slots [pos_start .. pos_start + n_toks - 1].
    // Returns elapsed wall-clock milliseconds.
    double ingest_context(uint64_t h_cat_hbm, int pos_start, int n_toks);
    double ingest_context_slot(uint32_t slot, uint64_t h_cat_hbm, int pos_start, int n_toks);
    double ingest_context_batch(uint32_t B,
                                const uint32_t* slot_ids,
                                const uint64_t* h_cat_hbms,
                                const int* pos_starts,
                                const int* n_toks);

    // Pre-build and cache batched DirectPlans for native B range at given K_block in {2, 3, 4, 6}.
    // Optional (plans are also lazily built & cached on first use).
    void warmup_batch_plans(uint32_t K_block = 4u);

    // True batched speculative drafting for ANY B in [1..max_slots_] (up to 64!) and K_block in {2, 3, 4, 6}.
    // Native single-plan for B<=64 (K=2), B<=32 (K=3), B<=32 (K=4), B<=16 (K=6); automatically balanced
    // micro-batch chunking for larger B (e.g. B=64 K=4 -> 32+32; B=32 K=6 -> 16+16).
    //   K_block = 2 -> 1 draft token/slot  (`out_drafts[b]`)
    //   K_block = 3 -> 2 draft tokens/slot (`out_drafts[b*2 + 0..1]`)
    //   K_block = 4 -> 3 draft tokens/slot (`out_drafts[b*3 + 0..2]`)
    //   K_block = 6 -> 5 draft tokens/slot (`out_drafts[b*5 + 0..4]`)
    // Optional per-slot `temperatures[B]`, `top_ps[B]`, `rng_states[B]` (nullptr => greedy 0.0f / top_p=1.0f).
    double draft_batch(uint32_t B,
                       const uint32_t* slot_ids,
                       const int32_t* anchor_tokens,
                       const int* pos_starts,
                       uint32_t K_block,
                       int32_t* out_drafts,
                       const float* temperatures = nullptr,
                       const float* top_ps = nullptr,
                       uint64_t* rng_states = nullptr,
                       DFlash2DraftStats* stats = nullptr);

    // Fused batched Tap-A context ingest (gathering variable `acc_counts[b]` accepted tokens per slot
    // from `tap_dev_addr + (b * tap_row_stride + 0..acc_counts[b]-1) * 10240 * 2B`) hardware-chained
    // directly into `draft_batch` via ONE single SCAL `run_chain` (zero host sync bubble!).
    // Draft block for slot b runs at `pos_L = ing_pos_starts[b] + acc_counts[b]`.
    double ingest_and_draft_batch(uint32_t B,
                                  const uint32_t* slot_ids,
                                  uint64_t tap_dev_addr,
                                  uint32_t tap_row_stride,
                                  const int* ing_pos_starts,
                                  const uint32_t* acc_counts,
                                  const int32_t* anchor_tokens,
                                  uint32_t K_block,
                                  int32_t* out_drafts,
                                  const float* temperatures = nullptr,
                                  const float* top_ps = nullptr,
                                  uint64_t* rng_states = nullptr,
                                  DFlash2DraftStats* stats = nullptr);

    // Run 5-layer DFlash2 draft block [anchor_tok, MASK*7] at positions [pos_L .. pos_L + 7] +
    // 4-slice pipelined shared lm_head + overlapped sel_hp + 2-stage top-16 in ONE single `host_code`
    // DirectPlan + AVX-512 CPU candidate_selector walk -> 7 draft tokens.
    // If temperature <= 0.0f: exact greedy argmax. Otherwise: temperature / top_p sampling.
    // Returns total elapsed milliseconds.
    double draft_block(int32_t anchor_tok,
                       int pos_L,
                       int32_t out_draft_7[7],
                       float temperature = 0.0f,
                       float top_p = 1.0f,
                       uint64_t* rng_state = nullptr,
                       DFlash2DraftStats* stats = nullptr);

    // Fused `ingest_context(h_cat_hbm, pos_start, n_toks)` + `draft_block(anchor_tok, pos_start + n_toks)`
    // in ONE single SCAL `run_chain` submission when `n_toks` is a single bucket (1..8, 16, 32, 64, 128, 256, 512),
    // eliminating the host sync bubble between context ingest and draft!
    double ingest_and_draft(uint64_t h_cat_hbm,
                            int pos_start,
                            int n_toks,
                            int32_t anchor_tok,
                            int32_t out_draft_7[7],
                            float temperature = 0.0f,
                            float top_p = 1.0f,
                            uint64_t* rng_state = nullptr,
                            DFlash2DraftStats* stats = nullptr);

    void set_attn_mode(DFlash2AttnMode mode) noexcept { attn_mode_ = mode; }
    void set_split_kv_threshold(int threshold) noexcept { split_kv_threshold_ = threshold; }
    DFlash2AttnMode attn_mode() const noexcept { return attn_mode_; }
    int split_kv_threshold() const noexcept { return split_kv_threshold_; }

    // Pure-CPU candidate_selector walk (exposed for unit verification & flexibility).
    void run_candidate_selector(int32_t anchor_tok,
                                const float* top16_vals_7x16,
                                const int32_t* top16_idx_7x16,
                                const uint16_t* z_proj_7x256_bf16,
                                int32_t out_draft_7[7],
                                float temperature = 0.0f,
                                float top_p = 1.0f,
                                uint64_t* rng_state = nullptr) const;
    void run_candidate_selector_n(int32_t anchor_tok,
                                  const float* top16_vals_nx16,
                                  const int32_t* top16_idx_nx16,
                                  const uint16_t* z_proj_nx256_bf16,
                                  uint32_t n_draft,
                                  int32_t* out_draft_n,
                                  float temperature = 0.0f,
                                  float top_p = 1.0f,
                                  uint64_t* rng_state = nullptr) const;

    // Accessors for parity verification & diagnostics
    uint64_t gpu_weights_bytes() const noexcept { return gpu_weights_bytes_; }
    uint64_t state_hbm_bytes() const noexcept { return state_hbm_.size(); }
    uint64_t sram_peak_bytes() const noexcept { return sram_peak_bytes_; }
    uint32_t kv_cap() const noexcept { return kv_cap_; }
    uint32_t win_size() const noexcept { return win_size_; }
    uint64_t ctx_c_norm_addr() const noexcept { return ctx_c_norm_hbm_; }
    uint64_t h_final7_addr() const noexcept { return h_sram_ + uint64_t(DFlash2Dims::kH) * 2ull; }
    uint64_t z_proj_sram_addr() const noexcept { return z_proj_va_; }
    uint64_t x_sram_addr() const noexcept { return x_sram_; }
    uint64_t k_cache_addr(int layer, uint32_t slot = 0u) const noexcept;
    uint64_t v_cache_addr(int layer, uint32_t slot = 0u) const noexcept;
    const float* host_top16_vals() const noexcept { return top16_vals_host_; }
    const int32_t* host_top16_idx() const noexcept { return top16_idx_host_; }
    const uint16_t* host_z_proj() const noexcept { return z_proj_host_; }
    const float* host_batch_top16_vals() const noexcept { return b_top16_vals_host_; }
    const int32_t* host_batch_top16_idx() const noexcept { return b_top16_idx_host_; }
    const uint16_t* host_batch_z_proj() const noexcept { return b_z_proj_host_; }
    size_t draft_plan_stage_count(bool split_kv) const noexcept;
    bool draft_plan_is_host_code() const noexcept;

private:
    struct LayerWeightAddrs {
        uint64_t in_norm = 0;
        uint64_t post_norm = 0;
        uint64_t attn_conv_base = 0;
        uint64_t attn_conv_kp = 0;
        uint64_t mlp_conv_base = 0;
        uint64_t mlp_conv_kp = 0;
        uint64_t q_proj = 0;
        uint64_t kv_proj = 0;
        uint64_t o_proj = 0;
        uint64_t q_norm = 0;
        uint64_t k_norm = 0;
        uint64_t gate_up = 0;
        uint64_t down = 0;
    };

    void load_weights_and_tables(const DFlash2InitOpts& opts);
    void allocate_buffers(const DFlash2InitOpts& opts);
    void load_kernels_and_mme(const DFlash2InitOpts& opts);
    void build_ingest_plans(bool use_host_code);
    void build_draft_plans(bool use_host_code);
    // mme_ck == 0: TPC (use_split_kv=false -> Direct, true -> Split-KV); mme_ck in {512,1024,2048}: MME Q8_K{ck}
    std::unique_ptr<ep4_direct::DirectPlan> build_single_draft_plan(bool use_split_kv, bool use_host_code, uint32_t mme_ck = 0u);
    ep4_direct::DirectPlan* select_draft_plan(int pos_L, bool* out_used_split = nullptr) const noexcept;
    ep4_direct::DirectPlan* get_or_build_batch_draft_plan(uint32_t B, uint32_t K_block, uint32_t mme_ck);
    ep4_direct::DirectPlan* get_or_build_batch_ingest_plan(uint32_t R_ing);
    const ep4_direct::MmeTemplate& load_batch_mme(const std::string& name);
    double draft_batch_native(uint32_t B,
                              const uint32_t* slot_ids,
                              const int32_t* anchor_tokens,
                              const int* pos_starts,
                              uint32_t K_block,
                              int32_t* out_drafts,
                              const float* temperatures,
                              const float* top_ps,
                              uint64_t* rng_states,
                              double* out_dev_us,
                              double* out_sel_us);
    double ingest_and_draft_batch_native(uint32_t B,
                                         const uint32_t* slot_ids,
                                         uint64_t tap_dev_addr,
                                         uint32_t tap_row_stride,
                                         const int* ing_pos_starts,
                                         const uint32_t* acc_counts,
                                         const int32_t* anchor_tokens,
                                         uint32_t K_block,
                                         int32_t* out_drafts,
                                         const float* temperatures,
                                         const float* top_ps,
                                         uint64_t* rng_states,
                                         double* out_dev_us,
                                         double* out_sel_us);

    ep4_direct::DirectRuntime* rt_ = nullptr;
    uint64_t lm_head_hbm_ = 0;
    const uint16_t* embed_host_ = nullptr;
    uint32_t kv_cap_ = 4096;
    uint32_t kv_mask_ = 4095;
    uint32_t win_size_ = DFlash2Dims::kSlidingWin;
    uint32_t max_pos_ = 65536;
    uint32_t max_slots_ = 1;
    uint64_t kv_layer_bytes_ = 0;
    uint64_t kv_5l_bytes_ = 0;
    bool use_host_code_ = true;
    std::string batch_mme_dir_;
    int cur_ctx_len_ = 0;
    std::array<int, DFlash2Dims::kMaxSlots> ctx_len_{};
    DFlash2AttnMode attn_mode_ = DFlash2AttnMode::Auto;
    int split_kv_threshold_ = 0;    // MME Q8_K{512,1024,2176} beats Direct even at ctx=64 on Card 6!
    uint64_t gpu_weights_bytes_ = 0;
    uint64_t sram_peak_bytes_ = 0;

    // Weight pack mmap + single contiguous GPU weight arena
    std::unique_ptr<ep4_direct::Ep4wLoader> pack_;
    ep4_direct::DeviceMem weights_hbm_;
    uint64_t w_fc_ = 0;
    uint64_t w_hidden_norm_ = 0;
    uint64_t w_norm_ = 0;
    uint64_t w_sel_hp_ = 0;
    std::array<LayerWeightAddrs, DFlash2Dims::kNumLayers> lw_{};
    const uint16_t* sel_pred_cb_host_ = nullptr;  // [248320, 256] BF16 on host mmap
    const uint16_t* sel_succ_cb_host_ = nullptr;  // [248320, 256] BF16 on host mmap

    // HBM buffers: RoPE cos/sin + contiguous 5-layer KV ring cache + packed 5L ingest weights + context scratch
    ep4_direct::DeviceMem state_hbm_;
    uint64_t cos_tab_hbm_ = 0;
    uint64_t sin_tab_hbm_ = 0;
    uint64_t k_cache_5l_ = 0;
    uint64_t v_cache_5l_ = 0;
    std::array<uint64_t, DFlash2Dims::kNumLayers> k_cache_hbm_{};
    std::array<uint64_t, DFlash2Dims::kNumLayers> v_cache_hbm_{};
    uint64_t ctx_c_raw_hbm_ = 0;
    uint64_t ctx_c_norm_hbm_ = 0;
    uint64_t ctx_kv_raw_hbm_ = 0;
    uint64_t ctx_kv_5l_hbm_ = 0;
    uint64_t w_kv_proj_5l_ = 0;
    uint64_t w_k_norm_5l_ = 0;
    uint64_t b_mme_k_gath_hbm_ = 0;  // HBM K/V gather for B > 8 (max 34 MiB + 34 MiB when max_slots_ > 8)
    uint64_t b_mme_v_gath_hbm_ = 0;

    // PCIe-mapped host IO arena (64 KiB page-aligned): embed_blk + top16_vals + top16_idx + z_proj (0 PDMA download!)
    void* io_raw_ = nullptr;
    uint64_t io_bytes_ = 0;
    uint64_t io_pcie_va_ = 0;
    uint16_t* embed_blk_host_ = nullptr;
    float*    top16_vals_host_ = nullptr;
    int32_t*  top16_idx_host_ = nullptr;
    uint16_t* z_proj_host_ = nullptr;
    uint64_t  embed_blk_va_ = 0;
    uint64_t  top16_vals_va_ = 0;
    uint64_t  top16_idx_va_ = 0;
    uint64_t  z_proj_va_ = 0;

    // SRAM activation layout (~4.4 MiB out of 48 MiB)
    uint64_t x_sram_ = 0;
    uint64_t r_sram_ = 0;
    uint64_t h_sram_ = 0;
    uint64_t h2_sram_ = 0;
    uint64_t delta_sram_ = 0;
    uint64_t q_raw_sram_ = 0;
    uint64_t kv_raw_sram_ = 0;
    uint64_t q_rot_sram_ = 0;
    uint64_t part_o_sram_ = 0;
    uint64_t part_m_sram_ = 0;
    uint64_t part_l_sram_ = 0;
    uint64_t attn_out_sram_ = 0;
    uint64_t gate_up_sram_ = 0;
    uint64_t swiglu_sram_ = 0;
    uint64_t logits_sram_ = 0;
    uint64_t top16_part_vals_sram_ = 0;
    uint64_t top16_part_idx_sram_ = 0;
    // MME Q8_K{512,1024,2048} attention scratch (+3.6 MiB SRAM, total ~8.0 MiB << 48 MiB)
    uint64_t mme_q_grp_sram_ = 0;
    uint64_t mme_k_gath_sram_ = 0;
    uint64_t mme_v_gath_sram_ = 0;
    uint64_t mme_s_sram_ = 0;
    uint64_t mme_p_sram_ = 0;
    uint64_t mme_pv_sram_ = 0;
    uint64_t mme_m_sram_ = 0;
    uint64_t mme_l_sram_ = 0;

    // Loaded TPC ISA addresses
    uint64_t isa_rmsnorm_1c_ = 0;
    uint64_t isa_grouped_conv_ = 0;
    uint64_t isa_qknorm_neox128_kv_ = 0;
    uint64_t isa_flash_gqa_d128_ = 0;
    uint64_t isa_swiglu_6144_ = 0;
    uint64_t isa_vocab_top16_ = 0;
    uint64_t isa_conv_fin_res_norm_ = 0;
    uint64_t isa_flash_gqa_split_ = 0;
    uint64_t isa_flash_gqa_merge_ = 0;
    uint64_t isa_mme_gather_d128_ = 0;
    uint64_t isa_mme_softmax_d128_ = 0;
    uint64_t isa_mme_finalize_d128_ = 0;
    uint64_t isa_kp_conv_s0_ = 0;
    uint64_t isa_kp_s1_ = 0;
    uint64_t isa_qknorm_mme16_ = 0;
    uint64_t isa_ingest_knorm_5l_ = 0;

    // Loaded MME templates
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> mme_fc_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> mme_kv_proj_;
    std::unordered_map<uint32_t, ep4_direct::MmeTemplate> mme_kv_proj_5l_;
    ep4_direct::MmeTemplate mme_kp_r8_;
    ep4_direct::MmeTemplate mme_qo_r8_;
    ep4_direct::MmeTemplate mme_gate_up_r8_;
    ep4_direct::MmeTemplate mme_down_r8_;
    ep4_direct::MmeTemplate mme_sel_hp_r7_;
    ep4_direct::MmeTemplate mme_lm_head_s8_r7_;
    ep4_direct::MmeTemplate mme_qk_512_;
    ep4_direct::MmeTemplate mme_pv_512_;
    ep4_direct::MmeTemplate mme_qk_1024_;
    ep4_direct::MmeTemplate mme_pv_1024_;
    ep4_direct::MmeTemplate mme_qk_2176_;
    ep4_direct::MmeTemplate mme_pv_2176_;

    // Pre-built SCAL plans (EACH draft plan is ONE single DirectPlan!)
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> ingest_plans_;
    std::unique_ptr<ep4_direct::DirectPlan> draft_plan_direct_;
    std::unique_ptr<ep4_direct::DirectPlan> draft_plan_split_;
    std::unique_ptr<ep4_direct::DirectPlan> draft_plan_mme_512_;
    std::unique_ptr<ep4_direct::DirectPlan> draft_plan_mme_1024_;
    std::unique_ptr<ep4_direct::DirectPlan> draft_plan_mme_2176_;

    // ---- True C=64 Multi-Slot Batched Resources (allocated ONLY when max_slots_ > 1) ----
    // PCIe-mapped batched host IO arena (embed_k2/k3/k4/k6 + meta + top16_vals + top16_idx + z_proj)
    void*     io_batch_raw_          = nullptr;
    uint64_t  io_batch_bytes_        = 0;
    uint64_t  io_batch_pcie_va_      = 0;
    uint16_t* b_embed_k2_host_       = nullptr;
    uint16_t* b_embed_k3_host_       = nullptr;
    uint16_t* b_embed_k4_host_       = nullptr;
    uint16_t* b_embed_k6_host_       = nullptr;
    int32_t*  b_meta_host_           = nullptr;  // [6, 128] I32
    float*    b_top16_vals_host_     = nullptr;  // [96, 16] F32
    int32_t*  b_top16_idx_host_      = nullptr;  // [96, 16] I32
    uint16_t* b_z_proj_host_         = nullptr;  // [96, 256] BF16
    uint64_t  b_embed_k2_va_         = 0;
    uint64_t  b_embed_k3_va_         = 0;
    uint64_t  b_embed_k4_va_         = 0;
    uint64_t  b_embed_k6_va_         = 0;
    uint64_t  b_meta_va_             = 0;
    uint64_t  b_top16_vals_va_       = 0;
    uint64_t  b_top16_idx_va_        = 0;
    uint64_t  b_z_proj_va_           = 0;

    // Batched SRAM buffers (time-multiplexed with C=1 scratch starting at opts.sram_offset)
    uint64_t b_x_sram_               = 0;
    uint64_t b_r_sram_               = 0;
    uint64_t b_h_sram_               = 0;
    uint64_t b_h2_sram_              = 0;
    uint64_t b_h_draft_sram_         = 0;
    uint64_t b_delta_sram_           = 0;
    uint64_t b_q_raw_sram_           = 0;
    uint64_t b_kv_raw_sram_          = 0;
    uint64_t b_q_rot_sram_           = 0;
    uint64_t b_part_o_sram_          = 0;
    uint64_t b_part_m_sram_          = 0;
    uint64_t b_part_l_sram_          = 0;
    uint64_t b_attn_out_sram_        = 0;
    uint64_t b_gate_up_sram_         = 0;
    uint64_t b_swiglu_sram_          = 0;
    uint64_t b_logits_sram_          = 0;
    uint64_t b_top16_pvals_sram_     = 0;
    uint64_t b_top16_pidx_sram_      = 0;
    uint64_t b_ing_tap_sram_         = 0;
    uint64_t b_ing_c_raw_sram_       = 0;
    uint64_t b_ing_c_norm_sram_      = 0;
    uint64_t b_ing_kv_5l_sram_       = 0;
    // Batched MME BGEMM attention scratch (time-multiplexed with b_part_* and b_logits_sram_!)
    //   B <= 8: Q/S/P/PV/L + K/V_gath all in SRAM (`b_mme_*_sram_`, peak ~35.5 MiB)
    //   B >  8: K/V_gath in HBM (`b_mme_k/v_gath_hbm_`), Q/S/P/PV/L in SRAM (`b_mme_*_big_sram_`, peak ~21.9 MiB)
    uint64_t b_mme_q_grp_sram_       = 0;
    uint64_t b_mme_k_gath_sram_      = 0;
    uint64_t b_mme_v_gath_sram_      = 0;
    uint64_t b_mme_s_sram_           = 0;
    uint64_t b_mme_p_sram_           = 0;
    uint64_t b_mme_pv_sram_          = 0;
    uint64_t b_mme_l_sram_           = 0;
    uint64_t b_mme_q_grp_big_sram_   = 0;
    uint64_t b_mme_s_big_sram_       = 0;
    uint64_t b_mme_p_big_sram_       = 0;
    uint64_t b_mme_pv_big_sram_      = 0;
    uint64_t b_mme_l_big_sram_       = 0;

    // Batched TPC ISA addresses (from kernels/build_df2_batch/)
    uint64_t isa_b_grouped_conv_      = 0;
    uint64_t isa_b_conv_fin_res_norm_ = 0;
    uint64_t isa_b_qknorm_rope_       = 0;
    uint64_t isa_b_attn_split_        = 0;
    uint64_t isa_b_attn_merge_        = 0;
    uint64_t isa_b_tap_gather_        = 0;
    uint64_t isa_b_ingest_knorm_5l_   = 0;
    uint64_t isa_b_vocab_top16_       = 0;
    uint64_t isa_b_mme_gather_        = 0;
    uint64_t isa_b_qknorm_mme_        = 0;
    uint64_t isa_b_mme_softmax_       = 0;
    uint64_t isa_b_mme_finalize_      = 0;

    // Lazily cached batched MME templates and SCAL DirectPlans
    std::unordered_map<std::string, ep4_direct::MmeTemplate> batch_mme_cache_;
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_draft_plans_;
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_ingest_plans_;
};

}  // namespace qwen4_direct
