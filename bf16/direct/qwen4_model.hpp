// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) 1-GPU Direct-SCAL Inference Engine (Gaudi2).
//
// Features:
//   - Single contiguous 65.92 GiB HBM weight upload (double-buffered pread + async H2D)
//   - Zero-HBM host-mmap embed_tokens (0.947 GiB) + zero-copy host-mmap PLE n-gram table (40.96 GB)
//   - Multi-slot continuous-batching & speculative-rollback ready per-sequence state (Qwen4SeqState)
//   - Zero-PDMA host-code DirectPlans (`set_host_code(true)`) + PCIe-mapped `cnt_out` & argmax
//   - 1-Plan pipelined pure-BF16 MoE (16 dedicated SRAM slots, zero-gather R=1, inline finalize+inject)
//   - Chunkwise-64 pure-F32 SRAM GDN prefill + 64 KiB VLM fused GDN decode/verify (R=1..63)
//   - Full Attention GQA (16Q/2KV, D=256) + exact weight-free QSA 4-token block sparse indexer (>2051)
//   - MTP 1-layer Full-Attn + MoE prefill & multi-step self-drafting (ungrouped 8192 pre_fc_norm_hidden)
//   - Optional DFlash2 target hidden-state capture hook (layers [19, 23, 27, 31, 35])
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_ple_host.hpp"
#include "qwen4_qsa_pf_sparse.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4_direct {

struct Qwen4ModelConfig {
    int module_id = 4;
    uint32_t kv_cap = 262144;          // Per-sequence legacy C=1 KV cache capacity (tokens, must be multiple of 4)
    uint32_t max_rope_pos = 524288;    // Precomputed RoPE table length (512K!)
    uint32_t max_verify_r = 8;         // Max speculative verify window R (for rollback snapshot pool)
    uint32_t prefill_chunk = 512;      // Max prefill macro-chunk (64, 128, 256, or 512)
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;

    std::string pack_path    = qwen4_direct::pack_path("qwen4_bf16.ep4w");
    std::string ple_manifest = qwen4_direct::pack_path("ple_mmap_manifest.json");
    std::string desc_dir     = qwen4_direct::bf16_path("direct/mme_descs");
    std::string tpc_dir      = qwen4_direct::bf16_path("kernels/build");
    std::string argmax_elf   = qwen4_direct::bf16_path("kernels/build/direct_vocab_argmax.o");

    bool verbose = true;
};

// Optional debug / golden-parity intermediate tensor capture (host BF16 / F32 vectors).
struct Qwen4ParityCapture {
    bool capture_prefill_tensors = false;  // embed, ple_e_ple, ple_out, after_l0/1/3/39, final_x
    bool capture_layer_outputs = false;    // after_l0, after_l1, after_l3, after_l39
    bool capture_all_layers = false;       // optional all 40 layers [40][R * 8192] BF16
    bool capture_logits = false;           // logits [R_out, 248320] F32 (or last-token for prefill)
    bool capture_mtp_mh = false;           // mtp_multi_hidden [1, 8192] BF16

    std::vector<uint16_t> embed_bf16;
    std::vector<uint16_t> ple_e_ple_bf16;
    std::vector<uint16_t> ple_out_bf16;
    std::vector<uint16_t> after_l0_bf16;
    std::vector<uint16_t> after_l1_bf16;
    std::vector<uint16_t> after_l3_bf16;
    std::vector<uint16_t> after_l39_bf16;
    std::array<std::vector<uint16_t>, Qwen4Dims::kNumLayers> all_layers_bf16;
    std::vector<uint16_t> final_x_bf16;
    std::vector<float>    logits_f32;
    std::vector<uint16_t> mtp_multi_hidden_bf16;
};

// Optional DFlash2 target hidden-state capture hook (Tap A, empirically verified PR #55182):
// Captures [R, 2048] BF16 `x_in` right after `attn_hc_collapse` entering `layers.{20, 24, 28, 32, 36}`
// (i.e. `layers[k+1].attn_hc.mix(R^(k))` for `k in {19, 23, 27, 31, 35}`).
struct Qwen4DFlashHook {
    bool enabled = false;
    bool row_major_10240 = true;  // true: write [R, 10240] BF16 (concat along hidden dim); false: [5, R, 2048]
    std::array<uint32_t, 5> tap_layers = {20, 24, 28, 32, 36};  // 0-indexed layer indices whose attn_hc x_in is tapped
    uint64_t tap_dev_addr = 0;     // Device buffer: [tap_max_tokens, 10240] BF16 (or [5, tap_stride_bytes])
    uint32_t tap_max_tokens = 0;   // Token capacity for prefill/verify (0 = exact R)
    uint32_t tap_stride_bytes = 0; // Layer byte stride when row_major_10240 == false (0 = R * 2048 * 2)
    uint32_t tap_start_token = 0;  // Start global token index within prefill to capture (0 = from token 0)
};

struct Qwen4StepTimings {
    double host_prep_ms = 0.0;
    double backbone_ms  = 0.0;
    double head_ms      = 0.0;
    double total_ms     = 0.0;
    uint32_t total_moe_bins = 0;
};

// Detailed per-stage profiler (active ONLY when attached via `set_profile(&prof)`; 0 overhead when nullptr).
struct Qwen4ProfileStats {
    double host_prep_ms      = 0.0;
    double ple_ms            = 0.0;
    double hc_prep_ms        = 0.0;
    double gdn_proj_conv_ms  = 0.0;
    double gdn_core_ms       = 0.0;
    double gdn_out_ms        = 0.0;
    double attn_pre_ms       = 0.0;
    double attn_core_ms      = 0.0;
    double attn_out_ms       = 0.0;
    double partA_gdn_ms      = 0.0;
    double partA_attn_ms     = 0.0;
    double moe_route_sh_ms   = 0.0;
    double moe_read_patch_ms = 0.0;
    double moe_exec_ms       = 0.0;
    double x39_copy_ms       = 0.0;
    double head_ms           = 0.0;
    double total_ms          = 0.0;
    uint64_t total_moe_bins  = 0;
    uint64_t n_calls         = 0;

    // Fine-grained Warroom prefill telemetry (active only when prof_ != nullptr)
    double host_embed_ple_ms         = 0.0;
    double host_h2d_embed_ms         = 0.0;
    double attn_kblk_gather_ms       = 0.0;
    double attn_qsa_score_ms         = 0.0;
    double attn_qsa_v2_cpu_union_ms  = 0.0;
    double attn_qsa_v2_cpu_exp_ms    = 0.0;
    double attn_qsa_v2_gpu_ms        = 0.0;
    double moe_poll_hist_ms          = 0.0;
    double moe_cpu_bin_patch_ms      = 0.0;
    double moe_wait_sh_ms            = 0.0;
    double moe_waves_ms              = 0.0;
    double moe_fin_ms                = 0.0;
    uint64_t total_moe_pad_rows      = 0;
    uint64_t total_moe_active_routes = 0;
    uint64_t total_qsa_u_blocks      = 0;
    uint64_t total_qsa_mme_tiles     = 0;
    uint64_t total_qsa_clustered     = 0;
    uint64_t total_qsa_dense_fast    = 0;

    void reset() { *this = Qwen4ProfileStats{}; }
};

// Per-sequence HBM + host state (designed for multi-slot batching & zero-recompute speculative rollback).
struct Qwen4SeqState {
    static constexpr uint32_t kNumFullAttnSlots = Qwen4Dims::kNumFullAttnLayers + 1u;  // 10 backbone + 1 MTP = 11
    static constexpr uint32_t kMtpFaSlot        = Qwen4Dims::kNumFullAttnLayers;       // 10

    uint32_t kv_cap = 0;
    uint32_t max_verify_r = 0;
    uint32_t seq_len = 0;          // Backbone tokens committed in KV / GDN / PLE
    uint32_t mtp_seq_len = 0;      // MTP KV cache committed length

    ep4_direct::DeviceMem arena;

    // 11 Full-Attn layers (0..9 backbone, 10 MTP)
    std::array<uint64_t, kNumFullAttnSlots> k_cache{};      // [2, kv_cap, 256] BF16
    std::array<uint64_t, kNumFullAttnSlots> v_cache{};      // [2, kv_cap, 256] BF16
    std::array<uint64_t, kNumFullAttnSlots> k_comp{};       // [kv_cap / 4, 128] BF16
    std::array<std::array<uint64_t, 2>, kNumFullAttnSlots> k_tail{};  // Ping-pong [3, 128] BF16
    std::array<uint8_t, kNumFullAttnSlots>  k_tail_cur{};   // Active ping-pong index (0 or 1)
    std::array<uint64_t, kNumFullAttnSlots> verify_idx_qk{}; // [max_verify_r, 640] BF16 for exact QSA rollback

    // 30 GDN layers
    std::array<uint64_t, Qwen4Dims::kNumGdnLayers> gdn_state{};        // [32, 128, 128] F32
    std::array<uint64_t, Qwen4Dims::kNumGdnLayers> gdn_state_snaps{};  // [max_verify_r, 32, 128, 128] F32
    std::array<uint64_t, Qwen4Dims::kNumGdnLayers> gdn_conv{};         // [3, 8192] BF16
    std::array<uint64_t, Qwen4Dims::kNumGdnLayers> gdn_conv_snaps{};   // [max_verify_r, 3, 8192] BF16

    // Layer 1 PLE conv1d state
    uint64_t ple_conv = 0;        // [9, 8192] BF16
    uint64_t ple_conv_snaps = 0;  // [max_verify_r, 9, 8192] BF16

    // MTP handoff buffers
    uint64_t last_x39 = 0;        // [max_verify_r, 8192] BF16 (saved post-L39 residual for MTP)
    uint64_t mtp_mh = 0;          // [1, 8192] BF16 (MTP multi_hidden carried across self-draft steps)

    // Host PLE token history (16 bytes) + speculative rollback backup
    qwen4_bf16::PleSeqState ple_host{};
    qwen4_bf16::PleSeqState ple_host_bak{};
    std::vector<int32_t>    verify_tok_ids;  // Saved during verify(R > 1) for exact PleSeqState advance on commit
    uint32_t                verify_pos_start = 0;
    uint32_t                verify_pending_r = 0;

    // MTP rollback backup (host copy of MTP k_tail before self-drafting)
    uint32_t mtp_kv_len_bak = 0;
    uint8_t  mtp_k_tail_bak_idx = 0;
    std::array<uint16_t, 3 * 128> mtp_k_tail_bak_data{};
};

// Per-slot host metadata inside a contiguous multi-slot Qwen4KvPool.
struct Qwen4KvPoolSlot {
    uint32_t seq_len = 0;
    uint32_t kv_base_tok = 0;          // Token offset inside contiguous k_cache/v_cache (multiple of 4)
    uint32_t kv_cap = 0;               // Per-slot KV capacity (tokens, multiple of 4)
    std::array<uint8_t, Qwen4Dims::kNumFullAttnLayers> k_tail_cur{};  // Active ping-pong index (0 or 1)
    qwen4_bf16::PleSeqState ple_host{};
    qwen4_bf16::PleSeqState ple_host_bak{};
    uint32_t pending_gdn_a = 0;        // Pending lazy rank-a GDN commit count (0..max_verify_k)
    uint32_t gdn_log_cur = 0;          // Active ping-pong log bank (0 or 1) holding pending_gdn_a logs
    uint32_t verify_pending_k = 0;     // Pending K from last verify_batch (0 when idle)
    uint32_t verify_pos_start = 0;
    std::vector<int32_t> verify_tok_ids;
};

// Contiguous multi-slot KV + recurrent state pool for C = 1..8 continuous batching (Slot 0 full 256K + Slots 1..7 96K/128K).
struct Qwen4KvPool {
    static constexpr uint32_t kNumFullAttn = Qwen4Dims::kNumFullAttnLayers;  // 10
    static constexpr uint32_t kNumGdn      = Qwen4Dims::kNumGdnLayers;       // 30

    uint32_t max_slots = 0;
    uint32_t max_verify_k = 8;
    uint32_t total_kv_toks = 0;        // Sum of slots[s].kv_cap
    uint32_t total_k_blk_alloc = 0;    // (total_kv_toks / 4) + 32768 safe MME Nb over-read pad
    uint64_t total_bytes = 0;          // Total HBM bytes across arena + kv_arenas

    ep4_direct::DeviceMem arena;                       // Recurrent/conv/k_blk/log pool (~1.4 GiB)
    std::vector<ep4_direct::DeviceMem> kv_arenas;      // Per-layer contiguous K+V pools (~1.9 GiB each, fragmentation-safe!)

    // Single contiguous pool layout matching kernels/build_batch8/ exact ABI:
    std::array<uint64_t, kNumFullAttn> k_cache{};            // BF16 [256, total_kv_toks, 2]
    std::array<uint64_t, kNumFullAttn> v_cache{};            // BF16 [256, total_kv_toks, 2]
    std::array<uint64_t, kNumFullAttn> k_blk{};              // BF16 [128, total_k_blk_alloc]
    std::array<uint64_t, kNumFullAttn> k_tail_pool{};        // BF16 [128, 3, 2, max_slots]
    std::array<uint64_t, kNumFullAttn> verify_idx_qk_pool{}; // BF16 [640, max_verify_k, max_slots]

    std::array<uint64_t, kNumGdn> gdn_state_pool{};          // F32  [128, 128, 32, max_slots]
    std::array<uint64_t, kNumGdn> gdn_log_pool{};            // F32  [128, 65, max_verify_k, 2, max_slots]
    std::array<uint64_t, kNumGdn> gdn_conv_pool{};           // BF16 [8192, 3, max_slots]
    std::array<uint64_t, kNumGdn> gdn_conv_snaps_pool{};     // BF16 [8192, 3, max_verify_k, max_slots]

    uint64_t ple_conv_pool = 0;                              // BF16 [8192, 9, max_slots]
    uint64_t ple_conv_snaps_pool = 0;                        // BF16 [8192, 9, max_verify_k, max_slots]
    uint64_t last_x39_pool = 0;                              // BF16 [8192, max_verify_k, max_slots]

    std::vector<Qwen4KvPoolSlot> slots;
};

// Per-slot host metadata inside a dynamic paged Qwen4PagedKvPool (max_slots up to 64, ANY slot up to 256K!).
struct Qwen4PagedSlot {
    uint32_t seq_len = 0;
    uint32_t kv_cap  = 524288u;        // Logical per-slot max tokens (multiple of 256, up to 512K!)
    std::vector<int32_t> pages;        // Allocated physical page IDs [0 .. num_pages-1], each page = 256 tokens
    std::array<uint8_t, Qwen4Dims::kNumFullAttnLayers> k_tail_cur{};
    qwen4_bf16::PleSeqState ple_host{};
    qwen4_bf16::PleSeqState ple_host_bak{};
    uint32_t pending_gdn_a = 0;        // Pending lazy rank-a GDN commit count (0..max_verify_k)
    uint32_t gdn_log_cur = 0;          // Ping-pong bank (0 or 1) holding pending_gdn_a logs
    uint32_t verify_pending_k = 0;     // Pending K from last verify_batch (0 when idle)
    uint32_t verify_pos_start = 0;
    bool     verify_used_k8_bank = false;  // True when K > pool.max_verify_k used dedicated 1-slot K=8 bank
    std::vector<int32_t> verify_tok_ids;
};

// Dynamic Paged KV + Recurrent State Pool (PAGE_SIZE = 256, max_slots = 64, ANY slot up to 512K!).
struct Qwen4PagedKvPool {
    static constexpr uint32_t kNumFullAttn     = Qwen4Dims::kNumFullAttnLayers;  // 10
    static constexpr uint32_t kNumGdn          = Qwen4Dims::kNumGdnLayers;       // 30
    static constexpr uint32_t kPageSize        = 256u;                           // 256 tokens / KV page
    static constexpr uint32_t kBlocksPerPage   = 64u;                            // 64 QSA 4-tok blocks / page
    static constexpr uint32_t kMaxPagesPerSlot = 2048u;                          // 2048 * 256 = 524,288 (512K!)
    static constexpr uint32_t kMaxSlotsLimit   = 64u;

    uint32_t max_slots    = 0;
    uint32_t num_pages    = 0;         // Total physical KV pages in pool (default 3400 = 870,400 dynamic tokens)
    uint32_t max_verify_k = 4;         // Verify K depth in main 64-slot pool (default 4; K=5..8 uses k8 bank for B=1!)
    uint32_t total_kv_toks = 0;        // num_pages * kPageSize
    uint32_t total_k_blks  = 0;        // num_pages * kBlocksPerPage
    uint64_t total_bytes   = 0;        // Total HBM bytes across arena + kv_arenas

    ep4_direct::DeviceMem arena;                  // Recurrent/conv/k_blk/log/page_table/k8-bank/kblk-scratch pool
    std::vector<ep4_direct::DeviceMem> kv_arenas; // Per-layer contiguous K+V page slabs (fragmentation-safe!)

    // Physical paged KV & QSA block storage (indexed by phys_page * kPageSize + tok_in_page):
    std::array<uint64_t, kNumFullAttn> k_cache{};            // BF16 [256, num_pages * 256, 2]
    std::array<uint64_t, kNumFullAttn> v_cache{};            // BF16 [256, num_pages * 256, 2]
    std::array<uint64_t, kNumFullAttn> k_blk{};              // BF16 [128, num_pages * 64]
    uint64_t k_blk_contig_scratch = 0;                       // BF16 [128, 131072 + 32768] (40 MiB, 512K QSA score gather!)

    // Device & host page table: I32 [kMaxPagesPerSlot=2048, max_slots], unused entries = -1
    uint64_t page_table_dev = 0;
    std::vector<int32_t> page_table_host;                    // Size = max_slots * kMaxPagesPerSlot
    std::vector<int32_t> free_pages;                         // LIFO free physical page stack

    // Fixed per-slot recurrent/conv/verify state across all max_slots (<= 64):
    std::array<uint64_t, kNumFullAttn> k_tail_pool{};        // BF16 [128, 3, 2, max_slots]
    std::array<uint64_t, kNumFullAttn> verify_idx_qk_pool{}; // BF16 [640, max_verify_k, max_slots]
    std::array<uint64_t, kNumGdn> gdn_state_pool{};          // F32  [128, 128, 32, max_slots]
    std::array<uint64_t, kNumGdn> gdn_log_pool{};            // F32  [128, 65, max_verify_k, 2, max_slots]
    std::array<uint64_t, kNumGdn> gdn_conv_pool{};           // BF16 [8192, 3, max_slots]
    std::array<uint64_t, kNumGdn> gdn_conv_snaps_pool{};     // BF16 [8192, 3, max_verify_k, max_slots]
    uint64_t ple_conv_pool       = 0;                        // BF16 [8192, 9, max_slots]
    uint64_t ple_conv_snaps_pool = 0;                        // BF16 [8192, 9, max_verify_k, max_slots]
    uint64_t last_x39_pool       = 0;                        // BF16 [8192, max_verify_k, max_slots]

    // Dedicated 1-slot K=8 scratch bank (~27.7 MiB) so B=1 K=8 speculative verify works with max_verify_k=4!
    std::array<uint64_t, kNumGdn>      k8_gdn_log{};         // F32  [128, 65, 8, 2]
    std::array<uint64_t, kNumGdn>      k8_gdn_conv_snaps{};  // BF16 [8192, 3, 8]
    std::array<uint64_t, kNumFullAttn> k8_verify_idx_qk{};   // BF16 [640, 8]
    uint64_t k8_ple_conv_snaps = 0;                          // BF16 [8192, 9, 8]
    uint64_t k8_last_x39       = 0;                          // BF16 [8192, 8]

    std::vector<Qwen4PagedSlot> slots;

    uint32_t num_free_pages() const noexcept { return uint32_t(free_pages.size()); }
    uint32_t num_used_pages() const noexcept { return num_pages - uint32_t(free_pages.size()); }
};

// One request item for packed multi-request `prefill_batch()`.
struct Qwen4PrefillBatchItem {
    uint32_t slot_id = 0;
    std::vector<int32_t> prompt_ids;
};

// Device address views for Qwen4 weights inside the single 65.92 GiB weight arena.
struct Qwen4HcAddrs {
    uint64_t norm = 0;    // [8192] F32 (pre-folded 1+w)
    uint64_t w_down = 0;  // [256, 8192] BF16
    uint64_t w_up = 0;    // [8192, 256] BF16
    uint64_t w_inj = 0;   // [4, 8192] BF16 (0 for final_hc)
};

struct Qwen4GdnAddrs {
    uint64_t in_proj_qkv = 0;  // [8192, 2048] BF16
    uint64_t in_proj_z = 0;    // [4096, 2048] BF16
    uint64_t in_proj_ab = 0;   // [64, 2048] BF16
    uint64_t out_proj = 0;     // [2048, 4096] BF16
    uint64_t conv_w = 0;       // [4, 8192] F32
    uint64_t neg_exp_A = 0;    // [32] F32
    uint64_t dt_bias = 0;      // [32] F32
    uint64_t norm = 0;         // [128] F32 (RAW 1-centered!)
};

struct Qwen4AttnAddrs {
    uint64_t q_proj = 0;       // [8192, 2048] BF16
    uint64_t kv_proj = 0;      // [1024, 2048] BF16
    uint64_t o_proj = 0;       // [2048, 4096] BF16
    uint64_t q_norm = 0;       // [256] F32 (1+w)
    uint64_t k_norm = 0;       // [256] F32 (1+w)
    uint64_t idx_qk_proj = 0;  // [640, 2048] BF16
    uint64_t idx_q_norm = 0;   // [128] F32 (1+w)
    uint64_t idx_k_norm = 0;   // [128] F32 (1+w)
};

struct Qwen4MoeAddrs {
    uint64_t router = 0;           // [256, 2048] BF16
    uint64_t shared_gate_up = 0;   // [1024, 2048] BF16
    uint64_t shared_down = 0;      // [2048, 512] BF16
    uint64_t shared_gate = 0;      // [1, 2048] BF16
    uint64_t shared_gate_f32 = 0;  // [2048] F32
    uint64_t experts_gate_up = 0;  // [256, 1024, 2048] BF16
    uint64_t experts_down = 0;     // [256, 2048, 512] BF16

    uint64_t expert_gu(uint32_t e) const noexcept {
        return experts_gate_up + uint64_t(e) * 1024ull * 2048ull * 2ull;
    }
    uint64_t expert_dn(uint32_t e) const noexcept {
        return experts_down + uint64_t(e) * 2048ull * 512ull * 2ull;
    }
};

struct Qwen4PleAddrs {
    uint64_t key_proj = 0;    // [8192, 2048] BF16
    uint64_t value_proj = 0;  // [2048, 2048] BF16
    uint64_t conv_w = 0;      // [4, 8192] F32
    uint64_t norm_key = 0;    // [8192] F32 (1+w)
    uint64_t norm_query = 0;  // [8192] F32 (1+w)
    uint64_t norm_conv = 0;   // [8192] F32 (1+w)
};

struct Qwen4LayerAddrs {
    uint32_t layer_id = 0;
    bool is_full_attn = false;
    uint32_t sub_idx = 0;  // 0..29 for GDN, 0..9 for Full Attn (10 for MTP)
    Qwen4HcAddrs   attn_hc;
    Qwen4GdnAddrs  gdn;
    Qwen4AttnAddrs attn;
    Qwen4HcAddrs   mlp_hc;
    Qwen4MoeAddrs  moe;
};

struct Qwen4MtpAddrs {
    uint64_t pre_fc_norm_embedding = 0;  // [2048] F32 (1+w)
    uint64_t pre_fc_norm_hidden = 0;     // [8192] F32 (1+w, UNGROUPED!)
    uint64_t fc_embedding = 0;           // [2048, 2048] BF16
    uint64_t fc_hidden = 0;              // [2048, 2048] BF16
    Qwen4HcAddrs    final_hc;
    Qwen4LayerAddrs l0;
};

class Qwen4Model {
public:
    Qwen4Model(ep4_direct::DirectRuntime& rt, const Qwen4ModelConfig& cfg);
    ~Qwen4Model();

    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    const Qwen4ModelConfig& cfg() const noexcept { return cfg_; }
    uint64_t weight_bytes() const noexcept { return weight_arena_.size(); }
    uint64_t scratch_bytes() const noexcept { return scratch_arena_.size(); }
    bool pcie_cnt_active() const noexcept { return d_cnt_out_pcie_ != 0; }
    double weight_load_sec() const noexcept { return weight_load_sec_; }
    double weight_load_gbps() const noexcept { return weight_load_gbps_; }

    // Allocate & initialize a per-sequence state slot in HBM (kv_cap=0 uses cfg_.kv_cap).
    Qwen4SeqState alloc_seq_state(uint32_t kv_cap = 0, uint32_t max_verify_r = 0);

    // Reset all recurrent/conv/KV/PLE state of `seq` to pristine seq_len=0.
    void reset_seq(Qwen4SeqState& seq);

    // Optional DFlash2 target hidden-state capture hook.
    void set_dflash_hook(const Qwen4DFlashHook& hook) { dflash_hook_ = hook; }
    const Qwen4DFlashHook& dflash_hook() const noexcept { return dflash_hook_; }

    // Optional per-stage profiler (pass nullptr to disable with zero overhead).
    void set_profile(Qwen4ProfileStats* prof) noexcept { prof_ = prof; }

    // Pre-build decode bucket plans for R in {1, 2, 4, 6, 8} (lazy-built on first use if not pre-warmed).
    void prepare_decode_bucket(uint32_t R);

    // Prefill arbitrary prompt length T >= 1 (chunked 512/256/128/64 + exact <64 tail).
    // Returns greedy argmax next token ID in `out_next_token`.
    // Also saves full last-chunk X_39 in `d_pf_x39_all_` (if `save_all_x39_for_mtp` is true, up to T <= 512,
    // or caller can call `mtp_prefill` directly after prefill!).
    Qwen4StepTimings prefill(Qwen4SeqState& seq,
                             const std::vector<int32_t>& prompt_ids,
                             int32_t& out_next_token,
                             Qwen4ParityCapture* cap = nullptr,
                             bool save_all_x39_for_mtp = false);

    // Single-token decode (R = 1): commits state in-place, returns next greedy token ID.
    Qwen4StepTimings decode_step(Qwen4SeqState& seq,
                                 int32_t token_id,
                                 int32_t& out_next_token,
                                 Qwen4ParityCapture* cap = nullptr);

    // Speculative verification step (R in {1, 2, 4, 6, 8}):
    //   - When R > 1 and `save_rollback = true`, snapshots GDN state, GDN conv, PLE conv, QSA k_raw, and PleSeqState
    //     WITHOUT mutating live state yet! Caller MUST call `commit_verify(seq, accepted)` afterward!
    //   - When `save_rollback = false` (or R == 1), commits all R tokens in-place immediately.
    //   - Outputs `out_next_tokens` of size R (greedy argmax at every verified position).
    Qwen4StepTimings verify_step(Qwen4SeqState& seq,
                                 const std::vector<int32_t>& token_ids,
                                 std::vector<int32_t>& out_next_tokens,
                                 bool save_rollback = true,
                                 Qwen4ParityCapture* cap = nullptr);

    // Commit `accepted` tokens (0 <= accepted <= R_verified) from the last `verify_step(..., save_rollback=true)`.
    // Rolls back GDN state, GDN conv, PLE conv, QSA k_tail, KV len, and host PleSeqState bit-exact!
    void commit_verify(Qwen4SeqState& seq, uint32_t accepted);

    // -------------------------------------------------------------------------
    // True C = 1..8 Multi-Slot Continuous Batching APIs (Slot 0 256K + Slots 1..7 96K/128K)
    // -------------------------------------------------------------------------

    // Allocate single contiguous multi-slot KV + recurrent pool in HBM.
    Qwen4KvPool alloc_kv_pool(uint32_t max_slots = 8,
                              uint32_t slot0_kv_cap = 262144,
                              uint32_t other_slot_kv_cap = 98304);

    // Reset a single slot inside `pool` to pristine seq_len = 0 (does not touch other slots!).
    void reset_slot(Qwen4KvPool& pool, uint32_t slot_id);

    // Zero-copy in-place prefill into `pool.slots[slot_id]` (reuses 100% of Mega-Batch Prefill!).
    Qwen4StepTimings prefill_slot(Qwen4KvPool& pool,
                                  uint32_t slot_id,
                                  const std::vector<int32_t>& prompt_ids,
                                  int32_t& out_next_token,
                                  Qwen4ParityCapture* cap = nullptr,
                                  bool save_all_x39_for_mtp = false);

    // Batched multi-slot decode (B in 1..8, K = 1; handles mixed dense + QSA sparse lengths).
    Qwen4StepTimings decode_batch(Qwen4KvPool& pool,
                                  std::span<const uint32_t> active_slots,
                                  std::span<const int32_t> cur_tokens,
                                  std::vector<int32_t>& out_next_tokens);

    // Batched multi-slot speculative verification (B in 1..8, K in 1..8, B*K <= 32; supports DFlash2 Tap-A hook).
    // `cand_tokens` has B * K elements in slot-major order [b * K + k].
    // Outputs `out_next_tokens` of size B * K. When `save_rollback == true` and K > 1, caller MUST call
    // `commit_verify_batch(pool, active_slots, accepted)` afterward.
    Qwen4StepTimings verify_batch(Qwen4KvPool& pool,
                                  std::span<const uint32_t> active_slots,
                                  uint32_t K,
                                  std::span<const int32_t> cand_tokens,
                                  std::vector<int32_t>& out_next_tokens,
                                  bool save_rollback = true);

    // Commit heterogeneous accepted counts `accepted[i] in [0..K]` from the last `verify_batch(..., save_rollback=true)`.
    // Uses lazy rank-a GDN log commit (~0.03 ms, 0-DMA for GDN states!).
    void commit_verify_batch(Qwen4KvPool& pool,
                             std::span<const uint32_t> active_slots,
                             std::span<const uint32_t> accepted);

    // -------------------------------------------------------------------------
    // Dynamic Paged KV Pool (PAGE_SIZE=256, max_slots=64, ANY slot up to 256K) +
    // B=1..64 Batched Decode/Verify + Packed `prefill_batch` APIs
    // -------------------------------------------------------------------------

    // Allocate dynamic paged KV + recurrent pool in HBM (~21.9 GiB at max_slots=64, num_pages=3400, max_verify_k=4).
    Qwen4PagedKvPool alloc_paged_kv_pool(uint32_t max_slots = 64,
                                         uint32_t num_pages = 3400,
                                         uint32_t max_verify_k = 4);

    // Ensure `pool.slots[slot_id]` has enough allocated 256-tok KV pages for `needed_toks` tokens;
    // syncs newly allocated entries into `pool.page_table_dev`. Returns true on success, false on OOM/cap overflow.
    bool ensure_slot_pages(Qwen4PagedKvPool& pool, uint32_t slot_id, uint32_t needed_toks);

    // Return all physical pages owned by `slot_id` to `pool.free_pages` and clear its device page-table row.
    void free_slot_pages(Qwen4PagedKvPool& pool, uint32_t slot_id);

    // Reset a single slot inside `Qwen4PagedKvPool` to pristine seq_len = 0 and free all its pages.
    void reset_slot(Qwen4PagedKvPool& pool, uint32_t slot_id);

    // Pre-warm paged serving decode/verify buckets, fixed-chunk ns3b MoE waves, and mega prefill plans
    // once at startup so live requests see zero cold-compile latency spikes.
    void prewarm_paged_serving(Qwen4PagedKvPool& pool, bool verbose = false);

    // Zero-copy paged prefill into ANY slot `0..max_slots-1` up to 256K tokens!
    Qwen4StepTimings prefill_slot(Qwen4PagedKvPool& pool,
                                  uint32_t slot_id,
                                  const std::vector<int32_t>& prompt_ids,
                                  int32_t& out_next_token,
                                  Qwen4ParityCapture* cap = nullptr,
                                  bool save_all_x39_for_mtp = false);

    // Packed multi-request prefill: batches multiple waiting prompts (total tokens <= 4096) through ONE
    // stateless 40-layer pass (reading 66 GiB weights ONCE instead of N times!) + per-sequence GDN & paged Attn!
    // Outputs `out_next_tokens` of size `items.size()` (greedy next token for each item's final prompt token).
    Qwen4StepTimings prefill_batch(Qwen4PagedKvPool& pool,
                                   std::span<const Qwen4PrefillBatchItem> items,
                                   std::vector<int32_t>& out_next_tokens);

    // Dynamic paged batched decode (B in 1..64, K = 1; arbitrary mixed dense + QSA sparse lengths up to 256K!).
    Qwen4StepTimings decode_batch(Qwen4PagedKvPool& pool,
                                  std::span<const uint32_t> active_slots,
                                  std::span<const int32_t> cur_tokens,
                                  std::vector<int32_t>& out_next_tokens);

    // Dynamic paged batched speculative verify (B in 1..64, K in 1..8, B*K <= 128; supports DFlash2 Tap-A hook!).
    // `cand_tokens` and `out_next_tokens` have B * K elements in slot-major order [b * K + k].
    Qwen4StepTimings verify_batch(Qwen4PagedKvPool& pool,
                                  std::span<const uint32_t> active_slots,
                                  uint32_t K,
                                  std::span<const int32_t> cand_tokens,
                                  std::vector<int32_t>& out_next_tokens,
                                  bool save_rollback = true);

    // Commit heterogeneous accepted counts `accepted[i] in [0..K]` from last paged `verify_batch(..., true)`.
    void commit_verify_batch(Qwen4PagedKvPool& pool,
                             std::span<const uint32_t> active_slots,
                             std::span<const uint32_t> accepted);

    // MTP Prefill (Step 0): feeds `next_token_ids` [T] (e.g. prompt_ids[1:] + [d0]) paired with
    // saved prefill X_39 [T, 8192] (from `prefill(..., save_all_x39_for_mtp=true)`), updates MTP KV/QSA cache,
    // saves last-position `multi_hidden` into `seq.mtp_mh`, and returns predicted next token `out_draft_token`.
    Qwen4StepTimings mtp_prefill(Qwen4SeqState& seq,
                                 const std::vector<int32_t>& next_token_ids,
                                 int32_t& out_draft_token,
                                 Qwen4ParityCapture* cap = nullptr);

    // Same as `mtp_prefill`, but uploads an explicit host `x39_bf16` [T, 8192] BF16 tensor (for isolated parity tests).
    Qwen4StepTimings mtp_prefill_with_x39(Qwen4SeqState& seq,
                                          const std::vector<int32_t>& next_token_ids,
                                          const std::vector<uint16_t>& x39_bf16,
                                          int32_t& out_draft_token,
                                          Qwen4ParityCapture* cap = nullptr);

    // MTP Single-Step Self-Drafting (`k >= 1` or 1-step teacher-forced):
    //   - If `use_backbone_x39 == true`, uses `seq.last_x39` (from backbone); else uses `seq.mtp_mh` (self-draft!).
    //   - Updates `seq.mtp_mh` with new `multi_hidden` and advances `seq.mtp_seq_len` by 1.
    Qwen4StepTimings mtp_step(Qwen4SeqState& seq,
                              int32_t token_id,
                              int32_t& out_draft_token,
                              bool use_backbone_x39 = false,
                              Qwen4ParityCapture* cap = nullptr);

    // Batched teacher-forced MTP sync on `token_ids` [1..8] paired with `seq.last_x39[0..n-1]` (call BEFORE commit_verify!).
    Qwen4StepTimings mtp_step_batch(Qwen4SeqState& seq,
                                    const std::vector<int32_t>& token_ids,
                                    int32_t& out_draft_token);

    // Snapshot / rollback MTP KV length & k_tail around multi-step self-drafting.
    void mtp_save_rollback(Qwen4SeqState& seq);
    void mtp_restore_rollback(Qwen4SeqState& seq);

    // Host helpers
    const uint16_t* embed_table_host() const noexcept { return embed_host_; }
    const qwen4_bf16::Qwen4PleHostTable& ple_host_table() const noexcept { return ple_host_; }
    std::vector<float> download_logits_f32(uint32_t R);

private:
    struct MoePool {
        uint32_t R = 0;
        uint32_t cap = 1;
        uint32_t max_bins = 8;
        uint32_t max_pipe = 16;
        bool direct_r1 = false;
        bool use_mme_pair = false;
        bool has_inline_finalize = true;
        bool single_wave_direct = false;
        bool cpu_tok_slots = false;
        static constexpr uint32_t kMaxPipeCap = 256u;
        // K = 1..max_pipe pipelined plans (with inline finalize if has_inline_finalize)
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> rem_fin;
        // K = max_pipe chunk plans WITHOUT finalize (for n_bins > max_pipe)
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> full_chunks;
        // Optional lazy plan factory (avoids eagerly building unused K values for large max_pipe!)
        std::function<std::unique_ptr<ep4_direct::DirectPlan>(int, bool)> plan_factory;

        ep4_direct::DirectPlan* get_rem_fin(uint32_t k) {
            auto& slot = rem_fin[size_t(k - 1u)];
            if (!slot && plan_factory) slot = plan_factory(int(k), has_inline_finalize);
            return slot.get();
        }
        ep4_direct::DirectPlan* get_full_chunk(uint32_t idx) {
            auto& slot = full_chunks[size_t(idx)];
            if (!slot && plan_factory) slot = plan_factory(int(max_pipe), false);
            return slot.get();
        }
    };

    struct DecodeBucket {
        uint32_t R = 0;
        uint32_t cap = 1;
        uint32_t max_bins = 8;
        uint32_t n_splits_long = 1;
        bool ready = false;
        bool use_hbm_ecb_static = false;
        uint64_t last_static_seq_base = 0;
        uint64_t last_static_df_key = 0;
        bool last_static_snaps = false;

        std::unique_ptr<ep4_direct::DirectPlan> plan_embed;
        std::unique_ptr<ep4_direct::DirectPlan> plan_ple_nosnap;
        std::unique_ptr<ep4_direct::DirectPlan> plan_ple_snap;

        // Per-layer Part A plans (AttnHC -> GDN/FullAttn -> AttnResInject -> MlpHC -> Router+Route+Shared)
        // For GDN layers: partA_main = nosnap (in-place), partA_alt = snap (rollback, when R > 1).
        // For Full-Attn layers:
        //   partA_main       = dense short (seq_len <= 256, n_splits=1 direct — zero HBM partials/merge!)
        //   partA_dense_long = dense long  (256 < seq_len <= 2051, n_splits_long split-KV!)
        //   partA_alt        = QSA sparse  (seq_len > 2051, qsa_topk + n_splits_long split-KV!)
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, Qwen4Dims::kNumLayers> partA_main;
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, Qwen4Dims::kNumLayers> partA_dense_long;
        std::array<std::unique_ptr<ep4_direct::DirectPlan>, Qwen4Dims::kNumLayers> partA_alt;

        std::unique_ptr<ep4_direct::DirectPlan> plan_head_argmax;

        MoePool moe;
    };

    // Reusable host-code plans for prefill / tail / MTP (patched per layer & chunk!)
    struct PrefillBucket {
        uint32_t R = 0;
        uint32_t cap = 16;
        uint32_t max_bins = 320;
        bool has_chunk64 = false;
        bool ready = false;

        std::unique_ptr<ep4_direct::DirectPlan> plan_embed;
        std::unique_ptr<ep4_direct::DirectPlan> plan_ple;
        std::unique_ptr<ep4_direct::DirectPlan> plan_hc_prep;        // norm -> down -> silu -> up -> collapse+alpha
        std::unique_ptr<ep4_direct::DirectPlan> plan_hc_prep_final;  // do_alpha = 0 (final_hc / mtp.final_hc)
        std::unique_ptr<ep4_direct::DirectPlan> plan_hc_inject;
        std::unique_ptr<ep4_direct::DirectPlan> plan_gdn_proj_conv;  // qkv, z, ab, conv, ab2gb
        std::unique_ptr<ep4_direct::DirectPlan> plan_gdn_chunk64;    // 1-chunk (64 tok) F32 WY GDN in SRAM!
        std::unique_ptr<ep4_direct::DirectPlan> plan_gdn_recur;      // R_valid < 64 VLM GDN decode kernel
        std::unique_ptr<ep4_direct::DirectPlan> plan_gdn_out;        // out_proj + hc_res_inject
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_pre_grp;   // q, kv, qsa_qk, qknorm(grp_major=1), qsa_idx
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_pre_flat;  // q, kv, qsa_qk, qknorm(grp_major=0), qsa_idx
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_qsa_dec;   // qsa_topk (optional) + gqa_dec_direct
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_dense_dec; // gqa_dec_direct (is_sparse=0, for R<64 tail!)
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_mme_tile;  // single Ck=256 MME FlashGQA tile
        std::unique_ptr<ep4_direct::DirectPlan> plan_attn_out;       // o_proj + hc_res_inject
        std::unique_ptr<ep4_direct::DirectPlan> plan_moe_route_sh;   // router + route_24 + plan_1tpc + shared_gu/sw/dn
        std::unique_ptr<ep4_direct::DirectPlan> plan_mtp_pre;        // mtp_pre_fc_norms + fc_emb + fc_hid + bcast_add

        MoePool moe;
    };

    ep4_direct::DirectRuntime& rt_;
    Qwen4ModelConfig cfg_;
    std::unique_ptr<ep4_direct::Ep4wLoader> pack_;
    qwen4_bf16::Qwen4PleHostTable ple_host_;
    const uint16_t* embed_host_ = nullptr;

    ep4_direct::DeviceMem weight_arena_;
    ep4_direct::DeviceMem scratch_arena_;
    uint64_t scratch_cur_ = 0;
    double weight_load_sec_ = 0.0;
    double weight_load_gbps_ = 0.0;

    // Weight device addresses
    std::array<Qwen4LayerAddrs, Qwen4Dims::kNumLayers> layers_{};
    Qwen4PleAddrs  ple_w_{};
    Qwen4HcAddrs   final_hc_w_{};
    uint64_t       lm_head_w_ = 0;
    Qwen4MtpAddrs  mtp_w_{};

    // TPC Kernel ISAs (20 Qwen4 + argmax + icache flush)
    uint64_t isa_hc_norm_elem_ = 0;
    uint64_t isa_hc_collapse_  = 0;
    uint64_t isa_hc_mtp_norms_ = 0;
    uint64_t isa_ple_ops_      = 0;
    uint64_t isa_gdn_conv_     = 0;
    uint64_t isa_gdn_decode_   = 0;
    uint64_t isa_gdn_pf_l2_    = 0;
    uint64_t isa_gdn_pf_tril_  = 0;
    uint64_t isa_gdn_pf_prep_  = 0;
    uint64_t isa_gdn_pf_comb_  = 0;
    uint64_t isa_qsa_qknorm_   = 0;
    uint64_t isa_qsa_idx_      = 0;
    uint64_t isa_qsa_topk_     = 0;
    uint64_t isa_gqa_direct_   = 0;
    uint64_t isa_gqa_split_    = 0;
    uint64_t isa_gqa_merge_    = 0;
    uint64_t isa_gqa_pf_sm_    = 0;
    uint64_t isa_gqa_pf_pv_    = 0;
    uint64_t isa_qsa_pf_gather_ = 0;
    uint64_t isa_qsa_pf_mask_sm_ = 0;
    uint64_t isa_moe_route_    = 0;
    uint64_t isa_moe_exec_     = 0;
    uint64_t isa_moe_batched_  = 0;
    uint64_t isa_argmax_       = 0;

    // Cached MME templates
    std::unordered_map<std::string, ep4_direct::MmeTemplate> mme_cache_;

    // Shared HBM scratch buffers
    uint64_t d_dummy_ = 0;
    uint64_t d_zero_2m_ = 0;      // 2 MiB zeroed HBM buffer for sub-0.3ms on-device HBM->HBM reset_slot/reset_seq!
    uint64_t d_X_ = 0;            // [512, 8192] BF16 = 8 MiB (HBM so DMA copy/download is always valid!)
    uint64_t d_x_in_ = 0;         // [512, 2048] BF16 = 2 MiB
    uint64_t d_moe_acc_ = 0;      // [512, 2048] F32 = 4 MiB (zeroed once in HBM, auto-zeroed by finalize_shared!)
    uint64_t d_cos_tab_ = 0, d_sin_tab_ = 0;
    uint64_t d_embed_ = 0, d_e_ple_ = 0;
    uint64_t d_qkv_raw_ = 0, d_qkv_silu_ = 0, d_z_ = 0, d_ab_ = 0, d_g_ = 0, d_beta_ = 0, d_gdn_o_ = 0;
    uint64_t d_q_gate_ = 0, d_kv_raw_ = 0, d_q_out_ = 0, d_gate_out_ = 0, d_o_bf16_ = 0;
    uint64_t d_idx_qk_ = 0, d_q_idx_ = 0, d_top_blocks_ = 0, d_tail_meta_ = 0, d_req_meta_ = 0;
    uint64_t d_part_o_ = 0, d_part_m_ = 0, d_part_l_ = 0;
    uint64_t d_pf_ktile_ = 0, d_pf_vtile_ = 0;  // [8, 2, 256, 256] BF16 for MME FlashGQA
    uint64_t d_pf_oacc_ = 0, d_pf_m_ = 0, d_pf_l_ = 0, d_pf_alpha_ = 0, d_q_pos_ = 0;
    uint64_t d_topk_idx_ = 0, d_topk_w_ = 0, d_tok_slots_ = 0, d_bin_meta_ = 0, d_bin_w_ = 0;
    uint64_t d_cnt_out_hbm_ = 0;
    uint64_t d_logits_ = 0, d_argmax_val_ = 0, d_argmax_idx_ = 0, d_tok_val_ = 0, d_tok_id_ = 0;
    uint64_t d_mtp_e_hat_ = 0, d_mtp_h_hat_ = 0, d_mtp_e_proj_ = 0, d_mtp_h_proj_ = 0;
    uint64_t d_pf_x39_all_ = 0;    // [512, 8192] BF16 for MTP prefill handoff
    uint64_t d_dflash_stage_ = 0;  // [5, max_verify_r, 2048] BF16 for R>1 DFlash2 [R, 10240] transpose
    uint32_t pf_x39_saved_len_ = 0;

    // Persistent SRAM layout (48 MiB Gaudi2 SRAM, 64 KiB SCAL reserved)
    uint64_t s_block_out_ = 0;    // [512, 2048] BF16 = 2 MiB
    uint64_t s_alpha_ = 0;        // [512, 4] F32 = 8 KiB
    uint64_t s_hc_down_ = 0;      // [512, 256] BF16 = 256 KiB
    uint64_t s_hc_u_ = 0;         // [512, 256] BF16 = 256 KiB
    uint64_t s_sh_gu_ = 0;        // [512, 1024] BF16 = 1 MiB
    uint64_t s_sh_h_ = 0;         // [512, 512] BF16 = 512 KiB
    uint64_t s_sh_dn_ = 0;        // [512, 2048] BF16 = 2 MiB
    uint64_t s_router_logits_ = 0;// [512, 256] F32 = 512 KiB
    uint64_t s_phase_base_ = 0;   // Phase-reused SRAM mark (~6.5 MiB -> 41.4 MiB available!)

    // Phase-reused SRAM aliases:
    // 1. HC phase
    uint64_t s_X_hat_ = 0, s_hc_up_ = 0;
    // 2. PLE phase
    uint64_t s_ple_k_ = 0, s_ple_v_ = 0, s_ple_z_ = 0, s_ple_zhat_ = 0;
    // 3. GDN chunkwise-64 (nc = 1, 14.5 MiB total!)
    uint64_t s_gdn_qs_ = 0, s_gdn_kn_ = 0, s_gdn_gcum_ = 0, s_gdn_vb_ = 0, s_gdn_kbe_ = 0;
    uint64_t s_gdn_kkt_ = 0, s_gdn_qkt_ = 0, s_gdn_linv_ = 0, s_gdn_u_ = 0, s_gdn_w_ = 0;
    uint64_t s_gdn_qexp_ = 0, s_gdn_kdec_ = 0, s_gdn_qkd_ = 0;
    uint64_t s_gdn_ws_ = 0, s_gdn_qS_ = 0, s_gdn_vnew_ = 0, s_gdn_qkv_ = 0, s_gdn_kvn_ = 0;
    // 4. Prefill MME FlashGQA tile scratch
    uint64_t s_pf_s_ = 0, s_pf_p_ = 0, s_pf_pv_ = 0;
    // 5. 1-Plan BF16 MoE 16 dedicated SRAM slots (up to cap=64 -> 11.0 MiB total!)
    std::array<uint64_t, 16> s_moe_xt_{};
    std::array<uint64_t, 16> s_moe_gu_{};
    std::array<uint64_t, 16> s_moe_h_{};
    std::array<uint64_t, 16> s_moe_dn_{};

    // Host-mapped PCIe buffers (zero-DMA cnt_out + argmax readback!)
    void*    pcie_host_raw_ = nullptr;   // 16384 bytes: [0..8191]=cnt_out, [8192..12287]=tok_id, [12288..16383]=tok_val
    uint64_t d_cnt_out_pcie_ = 0;
    uint64_t d_tok_id_pcie_ = 0;
    uint64_t d_tok_val_pcie_ = 0;

    // Pinned host staging buffers for fast embed + E_ple uploads
    ep4_direct::HostMem host_embed_stage_;
    ep4_direct::HostMem host_ple_stage_;

    // Pre-built reusable plans
    std::unordered_map<uint32_t, DecodeBucket>  dec_buckets_;
    std::unordered_map<uint32_t, PrefillBucket> pf_buckets_;
    std::unordered_map<uint64_t, PrefillBucket> pool_pf_buckets_;
    std::unique_ptr<ep4_direct::DirectPlan>     plan_lm_head_r1_argmax_;

    struct Batch8Ext;
    std::unique_ptr<Batch8Ext>                  batch8_;
    struct Paged64Ext;
    std::unique_ptr<Paged64Ext>                 paged64_;

    // Dedicated 2-plan MTP R=1 fast path (PreFC+Attn+Router -> Pair-MME MoE+FinalHC+LMHead+Argmax)
    bool mtp_r1_ready_ = false;
    std::unique_ptr<ep4_direct::DirectPlan>     plan_mtp_r1_partA_short_;
    std::unique_ptr<ep4_direct::DirectPlan>     plan_mtp_r1_partA_long_;
    std::unique_ptr<ep4_direct::DirectPlan>     plan_mtp_r1_partA_sparse_;
    std::unique_ptr<ep4_direct::DirectPlan>     plan_mtp_r1_post_;

    // Layer-by-Layer Mega-Batch Prefill (`L_mega <= 8192`, 16 tiles of 512, batched nc=8 GDN, 6-bucket tight MoE!)
    static constexpr uint32_t kMegaMaxTokens  = 8192u;
    static constexpr uint32_t kMegaTile       = 512u;
    static constexpr uint32_t kMegaMaxTiles   = kMegaMaxTokens / kMegaTile;  // 16
    static constexpr uint32_t kMegaNumBuckets = 6u;
    static constexpr uint32_t kMegaMaxWaves   = 64u;
    static constexpr std::array<uint32_t, kMegaNumBuckets> kMegaBucketCaps    = {16u, 32u, 64u, 128u, 256u, 512u};
    static constexpr std::array<uint32_t, kMegaNumBuckets> kMegaBucketMaxBins = {256u, 256u, 256u, 256u, 256u, 256u};

    bool mega_ready_ = false;
    ep4_direct::DeviceMem mega_arena_;
    uint64_t d_mega_X_         = 0;
    uint64_t d_mega_embed_     = 0;
    uint64_t d_mega_e_ple_     = 0;
    uint64_t d_mega_xin_       = 0;
    uint64_t d_mega_alpha_     = 0;
    uint64_t d_mega_sh_dn_     = 0;
    uint64_t d_mega_moe_acc_   = 0;
    uint64_t d_mega_topk_idx_  = 0;
    uint64_t d_mega_topk_w_    = 0;
    uint64_t d_mega_tok_slots_ = 0;
    std::array<uint64_t, kMegaNumBuckets> d_mega_bm_{};
    std::array<uint64_t, kMegaNumBuckets> d_mega_bw_{};

    // Batched nc=8 (512-tok) chunk-outer GDN HBM outputs (inputs/kkt/tril live in SRAM!) + MME QSA scratch
    uint64_t d_gdn8_u_ = 0, d_gdn8_w_ = 0;
    uint64_t d_gdn8_qexp_ = 0, d_gdn8_kdec_ = 0, d_gdn8_qkd_ = 0;
    uint64_t d_mega_qsa_dots_   = 0;  // 16 MiB F32 for contiguous [Nb, 4, Q_sub] MME QSA scoring

    // Pinned host staging for Mega-Batch Prefill
    ep4_direct::HostMem host_mega_embed_;
    ep4_direct::HostMem host_mega_ple_;
    ep4_direct::HostMem host_mega_topk_idx_;
    ep4_direct::HostMem host_mega_topk_w_;
    ep4_direct::HostMem host_mega_tok_slots_;    // [kMegaMaxWaves, kMegaMaxTokens, 8] I32 = 16 MiB
    ep4_direct::HostMem host_mega_top_blocks_;   // [512, 512] I32 = 1 MiB for Qwen4QsaPrefillSparse!
    ep4_direct::HostMem host_mega_tail_meta_;    // [512, 4] I32 = 8 KiB
    std::array<ep4_direct::HostMem, kMegaNumBuckets> host_mega_bm_;
    std::array<ep4_direct::HostMem, kMegaNumBuckets> host_mega_bw_;

    // Pre-built chained 8-tile Mega-Batch plans (ZERO intra-stage host syncs!)
    static constexpr uint32_t kMegaQsaRegimes      = 7u;  // Nb in {1024, 2048, 4096, 8192, 16384, 32768, 65536}
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles>        mega_embed_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles>        mega_ple_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles>        mega_gdn_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles>        mega_mlp_prep_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles / 2>    mega_mlp_prep_1k_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaMaxTiles>        mega_moe_fin_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, 8>                    mega_attn_mme_tiles_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaQsaRegimes>      mega_qsa_score_plans_;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, kMegaQsaRegimes>      mega_qsa_sparse_plans_;
    std::unique_ptr<Qwen4QsaPrefillSparse>                                    qsa_pf_sparse_;
    std::unique_ptr<ep4_direct::DirectPlan>                                   mega_qsa_tpc_all_;
    std::unique_ptr<ep4_direct::DirectPlan> mega_attn_pre_grp_;
    std::unique_ptr<ep4_direct::DirectPlan> mega_attn_pre_flat_;
    std::unique_ptr<ep4_direct::DirectPlan> mega_attn_out_;
    std::unique_ptr<ep4_direct::DirectPlan> mega_final_hc_last_;
    std::unordered_map<uint32_t, std::array<MoePool, kMegaNumBuckets>>        mega_moe_pools_by_len_;
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>>     mega_moe_fin_whole_by_len_;

    Qwen4DFlashHook dflash_hook_;
    Qwen4ProfileStats* prof_ = nullptr;

    // Internal initialization helpers
    void load_weights_to_hbm();
    void load_tpc_kernels();
    void init_scratch_and_sram();
    void init_rope_tables();
    void init_lm_head_r1_plans();

    uint64_t hbm_alloc(uint64_t bytes, uint64_t align = 4096);
    const ep4_direct::MmeTemplate& get_mme(const std::string& name);

    // Plan builders
    void build_moe_pool(MoePool& pool, uint32_t R, uint32_t cap, uint32_t max_bins,
                        bool direct_r1, uint32_t n_full_chunks,
                        uint32_t max_pipe = 16u, bool use_mme_pair = false,
                        uint64_t x_in_addr = 0, uint64_t acc_addr = 0,
                        uint64_t sh_dn_addr = 0, uint64_t X_addr = 0,
                        uint64_t bin_meta_addr = 0, uint64_t bin_w_addr = 0,
                        bool with_inline_finalize = true,
                        uint64_t topk_idx_addr = 0, uint64_t topk_w_addr = 0,
                        uint64_t tok_slots_addr = 0, bool single_wave_direct = false,
                        bool cpu_tok_slots = false, bool lazy_plans = false);
    void build_decode_bucket(uint32_t R);
    void ensure_mtp_r1_plans();
    void ensure_mega_prefill();
    std::array<MoePool, kMegaNumBuckets>& ensure_mega_moe_pools(uint32_t mega_len);
    PrefillBucket& ensure_prefill_bucket(uint32_t R);
    PrefillBucket& ensure_prefill_bucket_active(uint32_t R);
    PrefillBucket& ensure_prefill_bucket_impl(PrefillBucket& b, uint32_t R,
                                              uint32_t slot_kv_cap, uint32_t kv_stride_toks);
    void ensure_batch8();
    void ensure_paged64();

    // Execution helpers
    void gather_embed_host(const int32_t* tok_ids, uint32_t n_toks, uint16_t* dst) const;
    void poison_cnt_out(uint32_t max_bins);
    int32_t read_cnt_out_n_bins(std::vector<std::pair<int32_t, int32_t>>& out_bins);
    void poison_tok_ids(uint32_t R);
    void read_tok_ids(int32_t* dst, uint32_t R);
    uint32_t execute_moe_pool(MoePool& pool,
                              const Qwen4MoeAddrs& moe_w,
                              uint32_t R_valid,
                              const std::vector<std::pair<int32_t, int32_t>>& bins,
                              std::span<ep4_direct::DirectPlan* const> chain_tail = {});
    bool append_moe_pool_plans(MoePool& pool,
                               const Qwen4MoeAddrs& moe_w,
                               uint32_t R_exec,
                               const std::vector<std::pair<int32_t, int32_t>>& bins,
                               std::vector<ep4_direct::DirectPlan*>& out_chain);

    void run_prefill_chunk(Qwen4SeqState& seq,
                           const int32_t* tok_ids,
                           uint32_t chunk_len,
                           uint32_t R_bucket,
                           Qwen4ParityCapture* cap,
                           uint32_t cap_offset,
                           bool save_x39_for_mtp);

    void run_prefill_megabatch(Qwen4SeqState& seq,
                               const int32_t* tok_ids,
                               uint32_t mega_len,
                               bool is_final_chunk);

    void run_mtp_impl(Qwen4SeqState& seq,
                      const int32_t* tok_ids,
                      uint32_t n_toks,
                      uint64_t hc_hidden_addr,
                      int32_t& out_draft_token,
                      Qwen4ParityCapture* cap);

    std::vector<uint16_t> download_bf16(uint64_t dev_addr, size_t numel);
};

}  // namespace qwen4_direct
