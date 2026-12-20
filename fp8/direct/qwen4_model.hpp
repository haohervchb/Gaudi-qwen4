// SPDX-License-Identifier: Apache-2.0
// Complete 1-GPU Direct-SCAL Qwen4-35B-A3B-FP8 40-Layer + Host-RAM PLE + MTP + DFlash2 Engine.
//
// Architecture Highlights:
//   - 40 layers (30 Gated DeltaNet + 10 QSA FullAttn w/ Compressed-4 Sparse Indexer + Layer-1 Host-RAM PLE)
//   - 4-stream Hyper-Connections (`attn_hc`, `mlp_hc`, `final_hc`) + 256-expert FP8 MoE (Top-8 + gated shared expert)
//   - Decode/Verify (`T in 1..8`): 100% SRAM activations, ARC-chained 40-layer DirectPlans, 24-TPC FP8 GEMV MoE,
//     zero-cost SRAM tap capture for DFlash2 (`attn_in[20, 24, 28, 32, 36]`), and 100% exact speculative rollback!
//   - Prefill (`T = 1..65536+`): Exact small-batch path (`<= 64`) + chunked `128..2048` path with Chunk-128
//     SRAM-resident WY GDN, 24-TPC PLE Prefill overlapped with Layer 0, 1-Plan Ping-Pong HBM-FP8 MME MoE (B=12),
//     and Dense (MME FlashGQA, L <= 2051) + Sparse-Indexer (24-TPC FlashGQA, L > 2051) QSA Attention.
//   - Multi-slot HBM KV/GDN/PLE/MTP pools ready for multi-tenant serving (`qwen4_serve`).
#pragma once

#include "direct_runtime.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_card_guard.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_gpu_topk64.hpp"
#include "qwen4_kv_store.hpp"
#include "qwen4_ple_host.hpp"
#include "qwen4_sampling.hpp"
#include "qwen4_sram.hpp"
#include "qwen4_weights.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4_direct {

enum class SpecMode {
    None    = 0,  // Non-speculative T=1 target decode
    Mtp     = 1,  // Multi-Token Predictor (`mtp.layers.0`, grouped=1, K=1..5)
    DFlash2 = 2,  // Qwen4-35B-A3B-Dflash2 5-layer parallel block-8 drafter (K=7)
};

struct Qwen4EngineConfig {
    int         module_id         = 0;
    std::string scal_cfg_path     = fp8_path("runtime/scal-gaudi2-direct.json");
    std::string full_ep4w_path    = pack_path("qwen4_full.ep4w");
    std::string dflash2_ep4w_path = pack_path("qwen4_dflash2.ep4w");
    std::string ple_meta_path     = pack_path("ple_ngram_meta.json");
    std::string ple_bin_path      = "";  // empty -> resolved from ple_ngram_meta.json
    std::string tpc_dir           = fp8_path("kernels/build");
    std::string flush_elf_path    = fp8_path("kernels/build/direct_icache_flush_gaudi2.o");
    std::string mme_desc_dir      = fp8_path("direct/mme_descs");
    std::string df_mme_desc_dir   = fp8_path("direct/mme_descs_df");

    // Default: DenseFp8Core (35.86 GiB HBM, FP8 for gdn.qkvz, qsa.qkv, sh_w13 + FP8 lm_head for MTP/DFlash2,
    // BF16 for hc, o_proj, gdn.out, sh_w2, router, embed, target lm_head).
    // Set `Qwen4WeightMode::DenseBf16All(true)` for pure BF16 dense golden parity!
    Qwen4WeightMode weight_mode = Qwen4WeightMode::DenseFp8Core(/*also_lm_head_fp8=*/true);

    bool     enable_dflash2     = true;
    bool     dflash2_fp8_layers = true;
    bool     dflash2_fp8_lm_head = true;
    bool     mtp_fp8_lm_head    = true;
    int      max_slots          = 4;
    uint32_t kv_cap             = 36864;  // Multiple of 1024; comfortably holds 32768 prefill + 4K decode
    int      ple_threads        = 16;
    bool     verbose            = true;

    // Phase 6C Wave-2 Fast Decode / Speculative Verify / Fast Commit / Fast MTP controls (strictly additive)
    std::string opt_tpc_dir        = fp8_path("kernels/build_opt");
    bool        use_fast_decode_6c = true;   // 4L-Superblock + fused opt_dec_* kernels + 1-plan fast commit + chained MTP
    bool        use_gdn_bf16_state = true;   // BF16 GDN recurrent state mirror for 2x lower GDN HBM BW on decode & rollback
    bool        use_fp8_out_fused  = false;  // Optional static-scale FP8 gdn.out & qsa.o (BF16 default for full 40L parity)
    bool        use_fp8_hc_down    = false;  // Optional FP8 hc.down (BF16 default enables 4x branch-parallel HC + higher parity)
    bool        use_fp8_kv         = true;   // Direct Zero-Scale FP8 QSA KV Cache (2x HBM & RAM/SSD savings + faster QSA!)
    bool        allocate_mtp_kv    = true;   // Allocate per-slot MTP QSA KV cache (disable at >256K DFlash2 to save ~2.3 GiB/1M-slot!)
    uint32_t    kv_pool_tokens     = 2097152u;  // Shared Dynamic Binary-Buddy HBM QSA KV pool tokens (auto-bumps to 3M in FP8 KV!)
};

// Optional diagnostic capture hooks for exact layer-by-layer golden verification (zero overhead when nullptr).
struct LayerCaptureHooks {
    bool capture_golden_layers = false;  // captures L0, L1, L3, L39 + final_multi_hidden + final_sample_hidden + last_logits
    std::unordered_map<std::string, std::vector<uint16_t>> bf16;
    std::unordered_map<std::string, std::vector<float>>    f32;
    std::unordered_map<std::string, std::vector<int32_t>>  i32;

    void clear() {
        bf16.clear();
        f32.clear();
        i32.clear();
    }
};

struct PrefillResult {
    int32_t next_token_argmax    = -1;
    float   next_token_max_logit = 0.0f;
    std::vector<uint16_t> last_logits_bf16;         // [V] if return_logits==true
    std::vector<uint16_t> final_multi_hidden_last;  // [8192]
    double  elapsed_ms           = 0.0;
    double  ple_cpu_ms           = 0.0;
    double  dflash_ctx_ms        = 0.0;
    bool    qsa_sparse_used      = false;
};

struct StepResult {
    int T = 0;
    std::vector<int32_t>  argmax_ids;   // [T]
    std::vector<float>    max_logits;   // [T]
    std::vector<uint16_t> logits_bf16;  // [T * V] if return_logits==true
    double elapsed_us = 0.0;
    double ple_cpu_us = 0.0;
    // Stage 2B GPU Top-64 extracted result (populated by `decode_verify_step_topk64`)
    bool            topk64_valid = false;
    GpuTopK64Result topk64{};
};

struct BatchDecodeSlotReq {
    int            slot_id             = 0;
    const int32_t* tokens              = nullptr;
    int            T                   = 1;      // 1, 2, 4, or 8 (uniform across batch!)
    bool           commit_all          = true;   // true = non-spec; false = speculative verify
    bool           capture_dflash_taps = false;
    bool           use_topk64          = false;
    SamplingParams sp{};
};

struct BatchDFlash2LaneReq {
    int                      slot_id       = 0;
    int                      lane_row_off  = 0;
    int                      n_accepted    = 0;
    int32_t                  anchor_token  = 0;
    uint32_t                 ctx_start_pos = UINT32_MAX;
    uint32_t                 draft_k       = 7u;  // requested draft tokens (1..7); <=3 enables BLK=4 fast path
    bool                     skip_draft    = false;
    DFlash2DraftSampling     sampling{};
    std::span<const int32_t> history_tokens{};
};

struct BatchMtpLaneReq {
    int                    slot_id        = 0;
    int                    lane_row_off   = 0;     // row offset in `spec_buf_.ver_final_mh` (bi * T_slot)
    int                    n_accepted     = 1;     // 1..T_slot newly committed tokens
    std::array<int32_t, 8> shifted_tokens{};       // [0..n_accepted-1]: shifted tokens for MTP update
    bool                   skip_draft     = false; // finished lane: update MTP KV only (skip drafting)
};

struct GenerateStats {
    std::vector<int32_t> generated_tokens;
    double prefill_ms            = 0.0;
    double decode_ms             = 0.0;
    double target_ms             = 0.0;
    double draft_ms              = 0.0;
    double commit_ms             = 0.0;
    int    rounds                = 0;
    int    total_accepted_drafts = 0;
    int    total_proposed_drafts = 0;
    double mean_accept_len       = 1.0;  // mean emitted tokens per decode round
    double decode_tok_per_s      = 0.0;
};

// Metadata returned by `Qwen4ModelEngine::import_slot_snapshot`.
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

// Persistent per-sequence slot state in HBM + Host PLE n-gram context.
struct Qwen4SlotState {
    int      slot_id        = 0;
    uint32_t pos            = 0;
    uint32_t kv_cap         = 0;
    uint32_t comp_cap       = 0;
    uint32_t comp_cap_alloc = 0;  // rounded up to multiple of 4096 for safe MME W4096 indexer reads

    // 10 QSA Full Attention layers (l = 3, 7, ..., 39)
    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_k{};       // BF16 [256, kv_cap, 2]
    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_v{};       // BF16 [256, kv_cap, 2]
    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_raw_k{};   // BF16 [128, kv_cap]
    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_comp_k{};     // BF16 [128, comp_cap_alloc]
    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_comp_k_f8{};  // F8   [128, comp_cap_alloc] (Prefill-V5 FP8 Indexer)
    std::array<uint32_t, Qwen4Dims::NUM_FULL_LAYERS> qsa_comp_k_f8_blks{};  // synced block count for lazy restore/tail cast

    // 30 GDN Linear Attention layers (l % 4 != 3)
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> gdn_conv{};     // BF16 [8192, 3]
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> gdn_rec{};      // F32  [128, 128, 32]

    // Layer 1 PLE state (GPU dilated conv state + Host rolling 2-token n-gram context)
    uint64_t       ple_conv = 0;  // BF16 [8192, 9]
    PleSlotContext ple_ctx;

    // MTP (`mtp.L0`) persistent QSA KV cache + current multi-hidden
    uint64_t mtp_k      = 0;  // BF16 [256, kv_cap, 2]
    uint64_t mtp_v      = 0;  // BF16 [256, kv_cap, 2]
    uint64_t mtp_raw_k  = 0;  // BF16 [128, kv_cap]
    uint64_t mtp_comp_k = 0;  // BF16 [128, comp_cap_alloc]
    uint32_t mtp_kv_pos = 0;
    uint64_t mtp_cur_mh = 0;  // BF16 [8192]

    // Saved target final_multi_hidden from last prefill (up to 2048 tokens) or verify step (up to 8 tokens)
    uint64_t saved_mh_buf   = 0;  // BF16 [8192, 2048]
    uint32_t saved_mh_count = 0;

    // DFlash2 logical context tracking
    uint32_t dflash_ctx_len = 0;

    // Pending speculative verify bookkeeping (cleared on commit_speculative)
    std::vector<int32_t> pending_tokens;
    uint32_t pending_T        = 0;
    bool     has_pending_spec = false;

    // Phase 6C BF16 GDN recurrent state mirror (synced lazily from F32 `gdn_rec` once after prefill)
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> gdn_rec_bf16{};  // BF16 [128, 128, 32]
    uint32_t gdn_bf16_synced_pos = 0xFFFFFFFFu;

    // Stage 2B GPU Top-64 per-slot presence/repetition bitset (31 KB) + 4 KB output bundle in HBM
    uint64_t          topk64_pen_bitset = 0;
    uint64_t          topk64_out_bundle = 0;
    GpuPresenceBitset topk64_presence;

    // Dynamic Binary-Buddy QSA KV Pool allocation state (-1 when static or currently detached)
    int buddy_unit  = -1;
    int buddy_order = -1;
};

// =============================================================================
// Internal SRAM & HBM Workspace Structures (exposed inside namespace for split .cpp)
// =============================================================================

struct DecodeSramLayout {
    uint32_t max_R = 16;

    // Residual & HC
    uint64_t x_res_a = 0, x_res_b = 0;   // BF16 [8192, max_R] (ping-pong)
    uint64_t x_norm = 0;                 // BF16 [8192, max_R]
    uint64_t z_low = 0;                  // BF16 [256, max_R]
    uint64_t hc_up = 0;                  // BF16 [8192, max_R]
    uint64_t alpha = 0;                  // F32  [64, max_R]
    uint64_t u_bf16 = 0;                 // BF16 [2048, max_R]
    uint64_t u_f8 = 0;                   // F8   [2048, max_R]
    uint64_t u_s = 0;                    // F32  [64, max_R]  (and compact [1, max_R] when needed)
    uint64_t block_out = 0;              // BF16 [2048, max_R]
    uint64_t dummy_f8 = 0, dummy_s = 0;

    // Zero-cost DFlash2 tap capture slots (attn_in of L20, L24, L28, L32, L36): 5 x BF16 [2048, max_R]
    std::array<uint64_t, 5> tap_u{};

    // PLE (Layer 1)
    uint64_t e_ple = 0, ple_k = 0, ple_v = 0;

    // GDN
    uint64_t qkvz = 0, ab = 0, qkvgb = 0, gdn_normed = 0;
    uint64_t conv_mid = 0, rec_mid = 0;  // intermediate for T=16 (2x8 decode scan)

    // QSA + Sparse Indexer
    uint64_t qkvg = 0, idx_qk = 0, q_grp = 0, idx_q = 0;
    uint64_t attn_gated = 0, blk_ids = 0, tok_ids = 0, sel_lens = 0, blk_mask = 0;
    uint64_t idx_dots = 0, idx_scores = 0;
    uint64_t positions = 0, tok_ids_in = 0;

    // MoE (T <= 16 -> S <= 128)
    uint64_t router_logits = 0, sh_gu_raw = 0, sh_gu = 0, sh_act = 0, sh_out = 0;
    uint64_t topk_ids = 0, topk_wts = 0, slot_rank = 0, src_rows = 0, chunks = 0;
    uint64_t h_f8 = 0, h_s = 0, y_f32 = 0;

    // Final HC + LM-Head + Argmax
    uint64_t sample_bf16 = 0, sample_f8 = 0, sample_s = 0;
    uint64_t logits_raw = 0;             // BF16 [248320, 8] = 3.79 MiB (fits in SRAM!)
    uint64_t arg_pv = 0, arg_pi = 0, arg_fv = 0, arg_fi = 0;

    // MTP fusion scratch
    uint64_t mtp_e_init = 0, mtp_h_in = 0, mtp_e_norm = 0, mtp_h_norm = 0;
    uint64_t mtp_e_proj = 0, mtp_h_proj = 0;

    // Phase 6C Wave-2 fast decode + chained MTP scratch (additive)
    uint64_t x_norm_f8 = 0, x_norm_s = 0;
    uint64_t gdn_normed_f8 = 0, attn_gated_f8 = 0;
    uint64_t mtp_pos_slots = 0;   // 6 x 256B position slots for chained MTP steps 0..5
    uint64_t mtp_draft_toks = 0;  // 6 x 256B draft token ID slots for on-device MTP chaining

    uint64_t total_bytes = 0;

    static DecodeSramLayout build(uint64_t sram_base, uint64_t sram_size, uint32_t max_R = 16u);
};

struct PrefillHbmWorkspace {
    static constexpr uint32_t kMaxChunk = 2048u;
    static constexpr uint32_t kMaxWaves = 4u;

    ep4_direct::DeviceMem arena;
    uint64_t total_bytes = 0;

    uint64_t tok_ids = 0, positions = 0;
    uint64_t x_a = 0, x_b = 0, x_norm = 0, z_low = 0, hc_up = 0;
    uint64_t alpha1 = 0, alpha2 = 0, dummy_f8 = 0, dummy_s = 0;
    uint64_t attn_in = 0, attn_f8 = 0, attn_s = 0;
    uint64_t mlp_in = 0, mlp_f8 = 0, mlp_s = 0;

    // PLE prefill
    uint64_t ple_e = 0, ple_k = 0, ple_v = 0;

    // GDN prefill
    uint64_t qkvz = 0, ab = 0, gdn_normed = 0, block_out = 0;
    uint64_t cs_m0 = 0, cs_m1 = 0, rec_bf_tmp = 0;

    // QSA prefill (dense + sparse)
    uint64_t qkvg = 0, idx_qk = 0, q_grp = 0, idx_q = 0, attn_gated = 0;
    uint64_t blk_ids = 0, tok_ids_sel = 0, sel_lens = 0, blk_mask = 0;

    // MoE prefill (1-Plan B=12 MME MoE)
    uint64_t router_logits = 0, sh_gu_raw = 0, sh_gu = 0, sh_act = 0, sh_out = 0;
    uint64_t topk_ids = 0, topk_wts = 0, moe_out = 0;
    std::array<uint64_t, kMaxWaves> wave_meta{};
    std::array<uint64_t, kMaxWaves> wave_wt{};

    // DFlash2 prefill tap capture (5 layers x [2048, 2048] + interleaved [2048, 10240])
    std::array<uint64_t, 5> tap_layers{};
    uint64_t tap_concat = 0;

    void allocate(synDeviceId dev_id, uint32_t kv_cap = 131072u);
};

struct SpecRollbackBuffers {
    static constexpr uint32_t kMaxSpecT       = 64u;  // Supports single-slot T=8 AND batched B*T <= 64!
    static constexpr uint32_t kMaxBatchLanes  = 16u;

    ep4_direct::DeviceMem arena;
    uint64_t total_bytes = 0;

    // Shadow outputs written during speculative verify (leaving slot.gdn_rec/conv & ple_conv untouched!)
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> tmp_gdn_conv{};  // BF16 [8192, 3]
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> tmp_gdn_rec{};   // F32  [128, 128, 32]
    uint64_t tmp_ple_conv = 0;                                       // BF16 [8192, 9]

    // Saved per-GDN-layer inputs from verify pass so rollback-commit skips all MMEs & MoE!
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> ver_qkvz{};      // BF16 [12288, kMaxSpecT]
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> ver_ab{};        // BF16 [64, kMaxSpecT]
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> ver_attn_s{};    // F32  [64, kMaxSpecT]

    // Saved L1 PLE inputs from verify pass
    uint64_t ver_ple_xin = 0;   // BF16 [8192, kMaxSpecT]
    uint64_t ver_ple_k   = 0;   // BF16 [8192, kMaxSpecT]
    uint64_t ver_ple_v   = 0;   // BF16 [2048, kMaxSpecT]
    uint64_t ver_ple_out = 0;   // BF16 [8192, kMaxSpecT] (scratch output during rollback-commit)
    uint64_t ver_gdn_out = 0;   // BF16 [4096, kMaxSpecT] (scratch output during rollback-commit)

    // Saved verify final_multi_hidden [8192, kMaxSpecT] for MTP!
    uint64_t ver_final_mh = 0;  // BF16 [8192, kMaxSpecT]

    // Phase 6C BF16 GDN shadow state buffers for speculative verify (lane 0 alias + batched lanes 0..15!)
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> tmp_gdn_rec_bf16{};  // BF16 [128, 128, 32]
    uint64_t batch_tmp_gdn_conv     = 0;  // kMaxBatchLanes x 30 x 48 KiB
    uint64_t batch_tmp_gdn_rec_bf16 = 0;  // kMaxBatchLanes x 30 x 1 MiB
    uint64_t batch_tmp_ple_conv     = 0;  // kMaxBatchLanes x 144 KiB
    uint64_t batch_logits_hbm       = 0;  // BF16 [248320, kMaxSpecT] (~30.3 MiB for batched R=16/32/64!)
    uint64_t batch_qsa_part_o       = 0;  // F32 split-K scratch for batched QSA when B*T > 8 (~16 MiB)
    uint64_t batch_qsa_part_ml      = 0;  // F32 split-K m/l scratch for batched QSA (~1 MiB)
    uint64_t batch_gdn_conv_stride  = 0;
    uint64_t batch_gdn_rec_stride   = 0;
    uint64_t batch_ple_conv_stride  = 0;

    void allocate(synDeviceId dev_id);
};

// =============================================================================
// Main Full 40-Layer Qwen4-35B-A3B-FP8 Engine
// =============================================================================

class Qwen4ModelEngine {
public:
    Qwen4ModelEngine();
    ~Qwen4ModelEngine();

    Qwen4ModelEngine(const Qwen4ModelEngine&) = delete;
    Qwen4ModelEngine& operator=(const Qwen4ModelEngine&) = delete;

    // Initialize hardware guard (strictly `cfg.module_id`), DirectRuntime, 40L HBM weights,
    // Host-RAM PLE table, optional DFlash2 engine, TPC kernel bank + L1I flush, MME cache, and slot pools.
    void init(const Qwen4EngineConfig& cfg);

    // Zero all KV, GDN, PLE, MTP, and DFlash2 state for `slot_id`.
    void reset_slot(int slot_id);

    // Pre-compile Prefill-V5 T=8192 long-context `Q8-S16K-HBM` & `g1_mega` HBM-resident plans
    // (up to `min(kv_cap, max_ctx_tokens)`) ONCE at startup so request #1 runs with 0 ms compile tax!
    void warmup_v5_long_ctx_plans(uint32_t max_ctx_tokens = 524288u);

    // Dynamic Binary-Buddy 2M-Token HBM QSA KV Pool API (supports 16x64K .. 2x1M dynamically in 46.25 GiB!):
    bool     dynamic_kv_pool_active() const noexcept { return dynamic_kv_pool_; }
    uint32_t kv_pool_total_units() const noexcept { return buddy_total_units_; }
    uint32_t kv_pool_free_units() const noexcept;
    bool     has_slot_kv_block(int slot_id) const noexcept;
    bool     ensure_slot_kv_cap(int slot_id, uint32_t min_tokens);
    void     release_slot_kv_block(int slot_id);

    // Tiered Host-RAM / NVMe SSD Slot Snapshot Export & Import (`Q4KV0001` format):
    //   - Computes exact logical byte size of `slot_id`'s current committed state.
    uint64_t slot_snapshot_bytes(int slot_id,
                                 bool include_dflash2 = true,
                                 bool include_mtp = false) const;

    //   - Exports `slot_id`'s HBM KV/GDN/PLE (+ optional DFlash2/MTP) state into `dst_buf` via
    //     ping-pong pinned streaming DMA (with optional non-temporal MOVNTDQ stores).
    uint64_t export_slot_snapshot(int slot_id,
                                  std::span<const int32_t> tokens,
                                  void* dst_buf,
                                  uint64_t dst_cap,
                                  bool include_dflash2 = true,
                                  bool include_mtp = false,
                                  int32_t mtp_expected_next_tok = -1,
                                  bool non_temporal = true,
                                  const std::atomic<bool>* abort_flag = nullptr);

    //   - Imports a Q4KV0001 snapshot into `slot_id` (any `kv_cap >= hdr.pos`), seamlessly restoring
    //     both F32 prefill-end and BF16 post-decode GDN states for immediate decode OR multi-turn prefill!
    void import_slot_snapshot(int slot_id,
                              const void* src_buf,
                              uint64_t src_bytes,
                              bool restore_dflash2 = true,
                              bool restore_mtp = false,
                              SlotRestoreInfo* out_info = nullptr);

    //   - Ensures F32 `slot.gdn_rec` reflects BF16 `slot.gdn_rec_bf16` before multi-turn delta prefill
    //     on a warm HBM slot that previously ran decode steps.
    void sync_gdn_bf16_to_f32_if_needed(int slot_id);

    // Prefill arbitrary prompt length (`1..kv_cap`).
    //   - `n_tokens <= 64`: exact small-batch path (`{16, 8, 6, 5, 4, 1}`) with zero padding artifacts.
    //   - `n_tokens > 64`: chunked `2048/1024/512/256/128` path (Chunk-128 WY GDN, 24-TPC PLE Prefill
    //     overlapped with Layer 0, 1-Plan B=12 HBM-FP8 MME MoE, Dense + Sparse-Indexer QSA) + small tail!
    void prefill(int slot_id,
                 const int32_t* tokens,
                 int n_tokens,
                 bool capture_dflash_taps,
                 PrefillResult* out,
                 bool return_logits = false,
                 LayerCaptureHooks* hooks = nullptr,
                 bool defer_dflash_ctx_update = false);

    // Flush deferred last-chunk DFlash2 context KV update (`pf_hbm_.tap_layers[0..4]` -> DFlash2 SWA ring)
    // AFTER streaming `tok0` for instant TTFT! Returns elapsed ms (0.0 if nothing pending for `slot_id`).
    double flush_deferred_dflash_ctx(int slot_id);

    // Execute all 40 layers + L1 PLE + final_hc + BF16 lm_head + GPU argmax for `T in 1..8` tokens.
    //   - `commit_all == true`: updates GDN/PLE/QSA/pos in-place immediately (fast non-spec path!).
    //   - `commit_all == false`: writes GDN/PLE outputs to rollback shadow buffers so `commit_speculative()`
    //     can commit any `accepted_count in 1..T` with 100% bit-exact state integrity!
    void decode_verify_step(int slot_id,
                            const int32_t* tokens,
                            int T,
                            bool commit_all,
                            bool capture_dflash_taps,
                            StepResult* out,
                            bool return_logits = false,
                            LayerCaptureHooks* hooks = nullptr);

    // Stage 2B GPU Top-64 API (replaces 4 MB BF16 D2H + CPU 248K scan with 4 KB D2H + GPU bitset penalties!)
    bool has_gpu_topk64() const noexcept;
    void topk64_reset_presence(int slot_id);
    void topk64_add_presence(int slot_id, std::span<const int32_t> tokens);
    void decode_verify_step_topk64(int slot_id,
                                   const int32_t* tokens,
                                   int T,
                                   bool commit_all,
                                   bool capture_dflash_taps,
                                   const SamplingParams& sp,
                                   StepResult* out);

    // Commit `accepted_count` (`1..T_verified`) tokens after a `decode_verify_step(..., commit_all=false)`.
    // Returns commit/rollback elapsed microseconds.
    double commit_speculative(int slot_id, int accepted_count, int T_verified);

    // Advance MTP (`mtp.layers.0`, `grouped=1`, FP8 or BF16 `lm_head`) on `T_new` newly committed
    // `(shifted_tokens, target_multi_hidden)` pairs, then autoregressively draft `K_draft` (`1..5`) tokens!
    // If `d_target_mh_addr == 0`, automatically uses `slot.saved_mh_buf` (from prefill) or `spec_buf_.ver_final_mh` (from verify).
    // Returns elapsed microseconds.
    double mtp_prefill_and_draft(int slot_id,
                                 const int32_t* shifted_tokens,
                                 int T_new,
                                 int K_draft,
                                 int32_t* out_draft_ids,
                                 uint64_t d_target_mh_addr = 0,
                                 const SamplingParams* sp = nullptr,
                                 SparseProbDist* out_draft_dists = nullptr,
                                 std::span<const int32_t> history_tokens = {});

    // Update DFlash2 SWA-2048 context KV with `n_accepted` newly committed target tap vectors
    // (captured at zero cost in `dec_sram_.tap_u[0..4]`) and run parallel block-8 drafting -> 7 draft tokens!
    // Pass `n_accepted = 0` after prefill (when prefill already populated DFlash2 KV) to run `draft_step` directly.
    // Returns elapsed microseconds.
    double dflash2_update_and_draft(int slot_id,
                                    int n_accepted,
                                    int32_t anchor_token,
                                    int32_t out_draft_ids[7],
                                    uint32_t ctx_start_pos = UINT32_MAX);

    // True Batched Multi-Slot Decode (`B = 2..16` slots, uniform `T_slot in {1, 4, 8}`, `B * T_slot <= 64`)
    // in ONE 40-layer SCAL forward pass using slot-agnostic host_shared ECB patching!
    void decode_batch_step(std::span<const BatchDecodeSlotReq> reqs,
                           std::vector<StepResult>& outs);

    // Batched Speculative Rollback/Commit across `B` slots in ONE unbarriered DirectPlan submission!
    double commit_speculative_batch(std::span<const int> slot_ids,
                                    std::span<const int> accepted_counts,
                                    int T_verified);

    // Update DFlash2 per-slot SWA-2048 context KV from batched `dec_sram_.tap_u[0..4]` slice `[lane_row_off..]`
    // for `slot_id` and draft 7 tokens!
    double dflash2_update_and_draft_lane(int slot_id,
                                         int lane_row_off,
                                         int n_accepted,
                                         int32_t anchor_token,
                                         int32_t out_draft_ids[7],
                                         uint32_t ctx_start_pos = UINT32_MAX);

    // True Batched Multi-Slot DFlash2 across `B = 1..16` lanes (1 copy_batch_sync + 1 hardware chain per <=8 lanes)!
    double dflash2_update_and_draft_batch(std::span<const BatchDFlash2LaneReq> reqs,
                                          std::vector<DFlash2BatchLaneOut>& outs);

    // True Batched Multi-Slot MTP across `B = 1..16` lanes (`T_slot in {2, 4, 6}`, `B * T_slot <= 64`, `K_draft in 1..5`):
    //   Step 0 advances all B lanes' MTP KV caches from `spec_buf_.ver_final_mh` and emits draft[0][0..B-1];
    //   Steps 1..K_draft-1 chain autoregressively on-device at R=B with pipelined vocab-sliced FP8 LM head!
    double mtp_update_and_draft_batch(std::span<const BatchMtpLaneReq> reqs,
                                      int T_slot,
                                      int K_draft,
                                      std::vector<std::array<int32_t, 7>>& out_draft_ids);

    // High-level end-to-end generation loop supporting Non-Spec, MTP (`K=1..5`), and DFlash2 (`block=8`)
    // with greedy OR stochastic sampling (`SamplingParams`).
    GenerateStats generate(int slot_id,
                           const std::vector<int32_t>& prompt_ids,
                           int max_new_tokens,
                           const SamplingParams& sp,
                           SpecMode spec_mode,
                           int mtp_k = 4,
                           bool stop_on_eos = false);

    // Accessors
    const Qwen4EngineConfig&  config() const noexcept { return cfg_; }
    ep4_direct::DirectRuntime& runtime() { return *rt_; }
    const Qwen4ModelWeights&  weights() const noexcept { return resident_.weights; }
    const Qwen4LoadStats&     load_stats() const noexcept { return resident_.stats; }
    const Qwen4PleHost&       ple_host() const { return *ple_host_; }
    Qwen4DFlash2Engine*       dflash2() noexcept { return dflash2_.get(); }
    const Qwen4SlotState&     slot(int slot_id) const { return slots_.at(size_t(slot_id)); }
    bool                      use_fp8_core() const noexcept { return use_fp8_core_; }
    bool                      has_mtp_kv() const noexcept { return cfg_.allocate_mtp_kv; }
    bool                      fp8_kv_active() const noexcept { return fp8_kv_active_; }
    uint64_t                  kv_elem_bytes() const noexcept { return fp8_kv_active_ ? 1ull : 2ull; }
    ep4_direct::DType         kv_dtype() const noexcept { return fp8_kv_active_ ? ep4_direct::DType::F8 : ep4_direct::DType::BF16; }
    double                    total_hbm_gib() const noexcept { return total_hbm_gib_; }
    size_t                    hbm_pool_plans() const noexcept;
    size_t                    hbm_pool_used_bytes() const noexcept;
    std::string               plan_cache_summary() const;

    enum class SlotPatchKind : uint8_t {
        PleConv    = 0,
        GdnConv    = 1,
        GdnRecF32  = 2,
        GdnRecBf16 = 3,
        QsaK       = 4,
        QsaV       = 5,
        QsaRawK    = 6,
        QsaCompK   = 7,
    };
    struct SlotPatchEntry {
        uint16_t      plan_idx  = 0;
        int           tag       = -1;
        SlotPatchKind kind      = SlotPatchKind::PleConv;
        uint8_t       layer_idx = 0;
        uint64_t      byte_off  = 0;
    };

private:
    struct DecodeChainKey {
        int      slot_id    = 0;
        uint32_t T          = 1;
        uint32_t R_mme      = 1;
        bool     is_spec    = false;
        uint32_t idx_tiles  = 0;  // 0 = dense (pos <= 2051), 1..16 = sparse W4096 tiles
        uint32_t kv_cap     = 0;
        int      buddy_unit = -1;

        bool operator==(const DecodeChainKey& o) const noexcept {
            return slot_id == o.slot_id && T == o.T && R_mme == o.R_mme &&
                   is_spec == o.is_spec && idx_tiles == o.idx_tiles &&
                   kv_cap == o.kv_cap && buddy_unit == o.buddy_unit;
        }
    };
    struct DecodeChainKeyHash {
        size_t operator()(const DecodeChainKey& k) const noexcept {
            uint64_t h = uint64_t(k.slot_id) * 1000003ull ^ (uint64_t(k.T) << 8) ^
                         (uint64_t(k.R_mme) << 16) ^ (uint64_t(k.is_spec) << 24) ^
                         (uint64_t(k.idx_tiles) << 32) ^ (uint64_t(k.kv_cap) * 0x9e3779b97f4a7c15ull) ^
                         (uint64_t(k.buddy_unit + 2) * 0xbf58476d1ce4e5b9ull);
            return size_t(h);
        }
    };
    struct Fast6cNonQsaCore {
        std::unique_ptr<ep4_direct::DirectPlan> plan_l0;
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, 10> gdn_blocks;
        std::unique_ptr<ep4_direct::DirectPlan> plan_head;
        std::vector<SlotPatchEntry> slot_patches;  // plan_idx: 0=l0, 1..10=gdn_blocks[0..9], 11=head
        int      patched_slot       = -1;
        int      patched_buddy_unit = -2;
        uint32_t patched_kv_cap     = 0u;
    };
    struct CachedDecodeChain {
        Fast6cNonQsaCore* shared_core = nullptr;  // non-owning shared L0+GDN+Head for split_qsa chains
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> plans;
        std::vector<ep4_direct::DirectPlan*> ptrs;
        std::vector<SlotPatchEntry> slot_patches;
        int      patched_slot       = -1;
        int      patched_buddy_unit = -2;
        uint32_t patched_kv_cap     = 0u;
    };

    // Internal helpers shared between `qwen4_model.cpp` and `qwen4_model_prefill.cpp`
    void validate_slot(int slot_id) const;
    std::string prefill_plan_cache_summary() const;
    static uint32_t decode_mme_bucket(uint32_t T);
    static uint32_t idx_tiles_for_pos(uint32_t max_pos, uint32_t W_blk = 4096u);
    void patch_chain_for_slot(CachedDecodeChain& ch, const Qwen4SlotState& slot);

    CachedDecodeChain& get_or_build_decode_chain(const DecodeChainKey& key, const Qwen4SlotState& init_slot);
    std::unique_ptr<ep4_direct::DirectPlan> build_decode_gdn_layer_plan(
        int lid, const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
        bool is_spec, uint64_t x_in_addr, uint64_t x_out_addr,
        std::vector<SlotPatchEntry>* patch_log = nullptr, uint16_t plan_idx = 0u, bool use_host_code = false);
    std::unique_ptr<ep4_direct::DirectPlan> build_decode_qsa_layer_plan(
        int lid, const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
        uint32_t idx_tiles, uint64_t x_in_addr, uint64_t x_out_addr,
        std::vector<SlotPatchEntry>* patch_log = nullptr, uint16_t plan_idx = 0u, bool use_host_code = false);
    std::unique_ptr<ep4_direct::DirectPlan> build_decode_ple_plan(
        const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
        bool is_spec, uint64_t x_in_addr, uint64_t x_out_addr,
        std::vector<SlotPatchEntry>* patch_log = nullptr, uint16_t plan_idx = 0u, bool use_host_code = false);
    std::unique_ptr<ep4_direct::DirectPlan> build_decode_head_plan(
        uint32_t T, uint32_t R_mme, uint64_t x_in_addr, uint64_t save_mh_dst);

    // Diagnostic (non-chained) execution path when `hooks != nullptr`
    void run_decode_with_hooks(Qwen4SlotState& slot,
                               const int32_t* tokens,
                               uint32_t T,
                               uint32_t R_mme,
                               bool commit_all,
                               bool capture_dflash_taps,
                               StepResult* out,
                               bool return_logits,
                               LayerCaptureHooks& hooks);

    // Prefill internals (implemented in `qwen4_model_prefill.cpp`)
    void prefill_small_chunk(Qwen4SlotState& slot,
                             const int32_t* tokens,
                             uint32_t T,
                             bool capture_dflash_taps,
                             bool is_last_chunk,
                             bool return_logits,
                             PrefillResult* out,
                             LayerCaptureHooks* hooks,
                             uint32_t mh_write_offset);

    void prefill_large_chunk(Qwen4SlotState& slot,
                             const int32_t* tokens,
                             uint32_t T_chunk,
                             bool capture_dflash_taps,
                             bool is_last_chunk,
                             bool return_logits,
                             PrefillResult* out,
                             uint32_t mh_write_offset,
                             bool defer_dflash_ctx_update = false);

    void prefill_large_chunk_8k(Qwen4SlotState& slot,
                                const int32_t* tokens,
                                bool capture_dflash_taps,
                                bool is_last_chunk,
                                bool return_logits,
                                PrefillResult* out,
                                uint32_t mh_write_offset,
                                bool defer_dflash_ctx_update = false);

    void run_prefill_gdn_layer(int lid, Qwen4SlotState& slot, uint32_t T_chunk,
                               uint64_t x_in, uint64_t x_out, bool capture_tap, int tap_idx);
    void run_prefill_qsa_layer(int lid, Qwen4SlotState& slot, uint32_t T_chunk,
                               uint64_t x_in, uint64_t x_out, bool& sparse_used);
    void run_prefill_moe_block(int lid, uint32_t T_chunk, uint64_t x_mid, uint64_t x_out);

    // V11 Ultra-Fast MTP KV-Only Prefill (embed -> mtp_pre_norm -> fc -> attn_hc -> qkv+idx_qk -> qsa_pre):
    //   Populates exact full-context `slot.mtp_{k,v,raw_k,comp_k}` at ~2M+ tok/s with ZERO QSA attn & ZERO MoE!
    void run_prefill_mtp_kv_only(Qwen4SlotState& slot,
                                 const int32_t* shifted_tokens,
                                 uint64_t h_in_base,
                                 uint32_t pos_start,
                                 uint32_t n_real);
    bool has_fast_mtp_kv_prefill() const noexcept;

    // MTP internal chunk helper (T in {1, 4, 5, 6, 8, 16})
    void run_mtp_chunk(Qwen4SlotState& slot,
                       const int32_t* shifted_tokens,
                       uint32_t T,
                       uint32_t pos0,
                       uint64_t d_hid_addr,
                       bool gpu_embed_t1,
                       bool run_lm_head_last,
                       int32_t* out_last_tok,
                       float* out_last_logit);

    Qwen4EngineConfig cfg_;
    bool initialized_  = false;
    bool use_fp8_core_ = false;
    bool fp8_kv_active_ = false;
    bool has_hc_up_f8_ = false;
    std::array<std::pair<uint64_t, uint64_t>, 80> hc_up_f8_{};  // [0..39]=attn_hc.up, [40..79]=mlp_hc.up (up_mme, up_sint)
    double total_hbm_gib_ = 0.0;

    // Hardware ownership (card guard released last on destruction!)
    SafeGaudiCardGuard card_guard_;
    std::unique_ptr<ep4_direct::DeviceSession> sess_;
    std::unique_ptr<ep4_direct::DirectRuntime> rt_;

    // Weights, kernels, MME cache, Host PLE, DFlash2
    std::unique_ptr<ep4_direct::Ep4wLoader> full_loader_;
    Qwen4HbmResident resident_;
    Qwen4KernelBank  kb_;
    MmeCache         mme_;
    std::unique_ptr<Qwen4PleHost> ple_host_;
    std::unique_ptr<ep4_direct::Ep4wLoader> df_loader_;
    std::unique_ptr<Qwen4DFlash2Engine> dflash2_;

    // Precomputed RoPE cos/sin table (`F32 [64, kv_cap]`)
    ep4_direct::DeviceMem d_rope_;

    // Multi-slot persistent HBM pool (+ Dynamic Binary-Buddy QSA KV Arena when enabled)
    static constexpr uint32_t kBuddyUnitTokens = 65536u;
    static constexpr uint32_t kMaxBuddyOrder   = 4u;  // order 0..4 => 64K, 128K, 256K, 512K, 1M
    uint64_t buddy_unit_bytes() const noexcept {
        const uint64_t kv_eb = kv_elem_bytes();
        return uint64_t(Qwen4Dims::NUM_FULL_LAYERS) *
               (uint64_t(Qwen4Dims::QSA_HKV) * kBuddyUnitTokens * Qwen4Dims::QSA_D * kv_eb * 2ull +
                uint64_t(kBuddyUnitTokens) * Qwen4Dims::QSA_IDX_D * 2ull +
                uint64_t(kBuddyUnitTokens / Qwen4Dims::QSA_IDX_RATIO) * Qwen4Dims::QSA_IDX_D * 3ull);  // 860 MiB (FP8) / 1,500 MiB (BF16)
    }

    ep4_direct::DeviceMem slots_hbm_arena_;
    ep4_direct::DeviceMem kv_buddy_arena_;
    bool     dynamic_kv_pool_   = false;
    uint32_t buddy_total_units_ = 0u;
    std::array<std::vector<int>, kMaxBuddyOrder + 1u> buddy_free_;
    std::vector<Qwen4SlotState> slots_;

    int  buddy_alloc_locked(int order);
    void buddy_free_locked(int unit, int order);
    void assign_slot_buddy_ptrs(Qwen4SlotState& st, int unit, int order) noexcept;
    uint64_t any_valid_qsa_base_addr() const noexcept;

    // SRAM & HBM workspaces
    DecodeSramLayout    dec_sram_;
    SpecRollbackBuffers spec_buf_;
    PrefillHbmWorkspace pf_hbm_;

    // Host scratch for PLE gather & MTP embedding gather
    std::vector<uint16_t> h_ple_scratch_;

    // Bounded cache of slot-agnostic prepared 40-layer decode/verify chains (high cap = 0 bump-allocator evictions!)
    static constexpr size_t kMaxCachedDecodeChains = 256;
    std::unordered_map<uint64_t, std::unique_ptr<Fast6cNonQsaCore>> fast6c_shared_nonqsa_;
    std::unordered_map<DecodeChainKey, CachedDecodeChain, DecodeChainKeyHash> decode_chains_;
    std::deque<DecodeChainKey> decode_chain_lru_;

    // Slot-agnostic host_shared patchable Batched Multi-Slot Decode chains (`B = 2..16`)
    // Head plan is factored out to `dec_v2->hybrid_head_plans` (shared across T=0 and T>0!).
    struct BatchDecodeChain {
        uint32_t B = 0, T_slot = 0, R_mme = 0, kv_cap = 0, sparse_w = 0;
        bool is_spec = false;
        bool uses_shared_sparse_core = false;
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> plans;
        std::vector<ep4_direct::DirectPlan*> ptrs;
        std::array<int, Qwen4Dims::NUM_LAYERS> layer_plan_idx{};
    };
    std::unordered_map<uint64_t, BatchDecodeChain> batch_decode_chains_;
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> batch_commit_plans_;
    BatchDecodeChain& get_or_build_batch_decode_chain(uint32_t B, uint32_t T_slot, uint32_t R_mme,
                                                      bool is_spec, uint32_t kv_cap, uint32_t sparse_w,
                                                      bool dense_splitk);

    // Cached small-chunk prefill backbone chains keyed by (slot_id, T, idx_tiles)
    std::unordered_map<uint64_t, CachedDecodeChain> small_pf_chains_;

    // Reusable patchable R=1 prefill LM-head plan (shared across small & large prefill)
    std::unique_ptr<ep4_direct::DirectPlan> pf_head_r1_;

    // Reusable patchable large-chunk prefill plan templates per T_chunk ({128,256,512,1024,2048})
    // Eliminates ephemeral DirectPlan churn across all 40 layers, all chunks (8K/32K/64K), and all requests!
    struct PrefillChunkTemplates {
        uint32_t T_chunk = 0;
        uint32_t max_blks_aligned = 2048u;
        std::unique_ptr<ep4_direct::DirectPlan> p_emb;
        std::unique_ptr<ep4_direct::DirectPlan> p_ple;
        std::unique_ptr<ep4_direct::DirectPlan> p_gdn_a;
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, 4> p_gdn_wy;        // [load_S*2 + store_S]
        std::unique_ptr<ep4_direct::DirectPlan> p_gdn_c;
        std::unique_ptr<ep4_direct::DirectPlan> p_qsa_a;
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, 4> p_qsa_dense;     // [n_kvt - 1] for n_kvt=1..4
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, 8> p_qsa_sparse_idx;// [n_itiles - 1] for n_itiles=1..8
        std::unique_ptr<ep4_direct::DirectPlan> p_qsa_sparse_attn;
        std::unique_ptr<ep4_direct::DirectPlan> p_qsa_c;
        std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> p_moe_waves;
        std::unique_ptr<ep4_direct::DirectPlan> p_moe_combine;
    };
    std::unordered_map<uint64_t, std::unique_ptr<PrefillChunkTemplates>> pf_templates_;

    PrefillChunkTemplates& get_pf_templates(uint32_t T_chunk, uint32_t slot_kv_cap = 0u);
    void run_pf_head_r1(uint64_t fhc_in_addr);

    // Cached rollback-commit plans keyed by (slot_id, accepted_count in 1..7)
    std::unordered_map<uint64_t, CachedDecodeChain> rollback_chains_;

    // Cached MTP T=1 autoregressive draft step plan per slot
    std::unordered_map<uint64_t, std::unique_ptr<ep4_direct::DirectPlan>> mtp_t1_plans_;

    // Phase 6C Wave-2 internal state, helpers & caches (strictly additive)
    bool fast_decode_6c_active_ = false;
    bool gdn_bf16_active_       = false;
    std::vector<uint16_t> h_mtp_emb_scratch_;
    std::unordered_map<int, std::unique_ptr<ep4_direct::DirectPlan>> gdn_f32_to_bf16_plans_;
    struct FastMtpPlanEntry {
        std::unique_ptr<ep4_direct::DirectPlan> plan;
        std::vector<SlotPatchEntry> comp_k_patches;
        int patched_slot = -1;
    };
    std::unordered_map<uint64_t, FastMtpPlanEntry> mtp_fast_plans_;
    struct HeadTopK64CacheEntry {
        std::unique_ptr<ep4_direct::DirectPlan> plan;
        int patched_slot = -1;
    };
    std::unordered_map<uint64_t, HeadTopK64CacheEntry> head_topk64_plans_;

    ep4_direct::DirectPlan* get_or_build_head_topk64_plan(const Qwen4SlotState& slot,
                                                          uint32_t T,
                                                          uint32_t R_mme);

    void sync_gdn_f32_to_bf16(Qwen4SlotState& slot);
    CachedDecodeChain build_fast6c_decode_chain(const DecodeChainKey& key, const Qwen4SlotState& init_slot);
    void run_fast6c_decode_with_hooks(Qwen4SlotState& slot,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      uint32_t R_mme,
                                      bool commit_all,
                                      bool capture_dflash_taps,
                                      StepResult* out,
                                      bool return_logits,
                                      LayerCaptureHooks& hooks);
    ep4_direct::DirectPlan* get_or_build_fast_mtp_plan(const Qwen4SlotState& slot,
                                                       uint32_t T,
                                                       uint32_t idx_tiles,
                                                       bool gpu_embed_t1,
                                                       bool run_lm_head_last,
                                                       bool mh_from_ver_hbm,
                                                       int chain_step_idx,
                                                       int ovl_cmt_T_ver = 0,
                                                       int ovl_gi_beg = 0,
                                                       int ovl_gi_end = 0,
                                                       bool ovl_do_ple = false,
                                                       bool emit_topk64 = false);

    // Cached patchable DirectPlans for V11 MTP KV-only prefill (keyed by R in {128,256,512,1024,2048})
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> mtp_kv_pf_plans_;

    // Deferred C=1 Bit-Exact GDN/PLE Commit overlapped behind MTP's MME LM-head (~0.40ms -> ~0.02ms, cos=1.0!)
    struct PendingMtpCommit {
        bool                  active         = false;
        int                   slot_id        = -1;
        int                   accepted_count = 0;
        int                   T_verified     = 0;
        std::function<void()> flush_fn;
    };
    PendingMtpCommit pending_mtp_commit_{};
    void flush_pending_mtp_commit();

    // Background MADV_WILLNEED pre-fault thread for the 19.07 GiB Host-RAM PLE mmap table
    std::atomic<bool> ple_prefault_stop_{false};
    std::thread       ple_prefault_thread_;

    // Deferred trailing DFlash2 context KV updates (up to 2 disjoint workspaces: 4K/8K + <=2K tail, flushed after `tok0`!)
    struct PendingDFlashPrefill {
        bool     valid    = false;
        int      slot_id  = -1;
        uint32_t T_chunk  = 0u;
        uint32_t df_start = 0u;
        uint32_t df_len   = 0u;
        uint32_t pos_base = 0u;
    };
    std::array<PendingDFlashPrefill, 2> pending_df_pf_q_{};
    int pending_df_pf_cnt_ = 0;

    // Fast 2x32 MiB pinned ping-pong DMA ring + 8-thread parallel MOVNTDQ/memcpy pool for KV offload
    void zero_hbm_range(uint64_t addr, uint64_t bytes);
    struct KvFastDmaRing;
    std::unique_ptr<KvFastDmaRing> kv_dma_ring_;
};

}  // namespace qwen4_direct
