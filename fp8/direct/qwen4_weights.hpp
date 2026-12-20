// SPDX-License-Identifier: Apache-2.0
// Reusable Qwen4-35B-A3B-FP8 Weight Loader, Typed HBM Views, On-Demand MME Descriptor Cache,
// and Compiled TPC Kernel Bank (+ L1I I-cache flush) for Direct-SCAL Gaudi2 Execution.
//
// Matches `qwen4/pack/pack_qwen4_weights.py` exact EP4W0001 tensor names and supports both
// `qwen4_4l.ep4w` (4-layer + MTP bring-up pack) and `qwen4_full.ep4w` (40-layer + MTP full pack).
#pragma once

#include "direct_runtime.hpp"
#include "ep4w_loader.hpp"
#include "qwen4_dims.hpp"
#include "qwen4_paths.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4_direct {

// =============================================================================
// Weight Loading Mode & Selective Dense Dtype Policy
// =============================================================================
struct Qwen4WeightMode {
    // Dense projection dtype selection (mutually prioritized: load_both_dense > dense_bf16_all > dense_fp8_all > dense_fp8_core):
    //   - dense_bf16_all : Pure BF16 for ALL dense projections (exact golden parity; skips redundant dense FP8 blobs).
    //   - dense_fp8_core : FP8 (.w/.s/.s_int) for core bandwidth-heavy dense projections (`gdn.qkvz`, `qsa.qkv`,
    //                      `moe.sh_w13`, and optionally `lm_head` via `load_lm_head_fp8`), while keeping `hc.{down,up}`,
    //                      `qsa.o`, `gdn.out`, `moe.sh_w2`, `ple.{key,value}_proj`, `router`, `idx_qk`, `embed_tokens`,
    //                      and `lm_head.bf16` in BF16.
    //   - dense_fp8_all  : FP8 (.w/.s/.s_int) for ALL FP8-capable dense projections (minimizes HBM footprint).
    //   - load_both_dense: Load BOTH BF16 and FP8 for every dense projection (A/B precision & latency benchmarks).
    bool dense_bf16_all   = false;
    bool dense_fp8_core   = true;
    bool dense_fp8_all    = false;
    bool load_both_dense  = false;

    // Optional lm_head overrides (default: load BF16 lm_head for exact target logits + optional FP8 for 2x faster MTP/DFlash2):
    bool load_lm_head_bf16 = true;
    bool load_lm_head_fp8  = true;

    // Load MTP header (`mtp.*`) and `mtp.L0.*` if present in the `.ep4w` pack:
    bool load_mtp = true;

    // Optional layer filter: empty = load all backbone layers present in the `.ep4w` pack.
    // Non-empty = load ONLY those layer IDs (e.g. {3} for instant single-layer bring-up!).
    std::vector<uint32_t> layer_filter;

    // Double-buffered pinned host staging chunk size (MiB per slot; 2 slots allocated transiently during load).
    size_t staging_chunk_mib = 64;
    bool verbose = true;

    // Additive Phase 6C fast-decode support: under `dense_fp8_core`, also load FP8 (.w/.s/.s_int) for
    // `gdn.out`, `qsa.o`, `attn_hc.down`, `mlp_hc.down` AND BF16 for `moe.sh_w13` (+0.62 GiB HBM) while
    // keeping all BF16 tensors required by prefill intact.
    bool load_fast_decode_fp8 = true;

    static Qwen4WeightMode DenseBf16All(bool also_lm_head_fp8 = false) {
        Qwen4WeightMode m;
        m.dense_bf16_all    = true;
        m.dense_fp8_core    = false;
        m.dense_fp8_all     = false;
        m.load_both_dense   = false;
        m.load_lm_head_bf16 = true;
        m.load_lm_head_fp8  = also_lm_head_fp8;
        m.load_fast_decode_fp8 = false;
        return m;
    }

    static Qwen4WeightMode DenseFp8Core(bool also_lm_head_fp8 = true) {
        Qwen4WeightMode m;
        m.dense_bf16_all    = false;
        m.dense_fp8_core    = true;
        m.dense_fp8_all     = false;
        m.load_both_dense   = false;
        m.load_lm_head_bf16 = true;
        m.load_lm_head_fp8  = also_lm_head_fp8;
        return m;
    }

    static Qwen4WeightMode DenseFp8All(bool keep_lm_head_bf16 = false) {
        Qwen4WeightMode m;
        m.dense_bf16_all    = false;
        m.dense_fp8_core    = false;
        m.dense_fp8_all     = true;
        m.load_both_dense   = false;
        m.load_lm_head_bf16 = keep_lm_head_bf16;
        m.load_lm_head_fp8  = true;
        return m;
    }

    static Qwen4WeightMode BothDense() {
        Qwen4WeightMode m;
        m.dense_bf16_all    = false;
        m.dense_fp8_core    = false;
        m.dense_fp8_all     = false;
        m.load_both_dense   = true;
        m.load_lm_head_bf16 = true;
        m.load_lm_head_fp8  = true;
        return m;
    }
};

// =============================================================================
// Typed HBM Weight Views (matching `pack_qwen4_weights.py` exact names/layouts)
// =============================================================================

// Dual-dtype dense linear projection [N, K] (BF16 and/or per-row Gaudi2-safe FP8 + linear & interleaved scales).
struct Qwen4ProjView {
    ep4_direct::TensorView bf16;   // BF16 [N, K]
    ep4_direct::TensorView w;      // F8   [N, K] (Gaudi2-safe E4M3-143, codes < 0x78, no 0x80)
    ep4_direct::TensorView s;      // F32  [N]    linear per-row scales
    ep4_direct::TensorView s_int;  // F32  [N]    pre-interleaved [even64, odd64] scales for TPC

    bool has_bf16() const { return bf16.valid(); }
    bool has_fp8()  const { return w.valid() && s.valid() && s_int.valid(); }
    bool valid()    const { return has_bf16() || has_fp8(); }
};

// 4-Stream Hyper-Connection block (`attn_hc`, `mlp_hc`, `final_hc`, `mtp.final_hc`).
struct Qwen4HcWeights {
    ep4_direct::TensorView norm;   // F32  [8192] pre-folded (1 + w)
    Qwen4ProjView          down;   // [256, 8192]
    Qwen4ProjView          up;     // [8192, 256]
    ep4_direct::TensorView inj;    // BF16 [4, 8192] (absent on final_hc / mtp.final_hc)

    bool has_inject() const { return inj.valid(); }
    bool valid()      const { return norm.valid() && down.valid() && up.valid(); }
};

// Layer 1 Per-Layer Embedding (PLE) weights & host metadata.
struct Qwen4PleWeights {
    Qwen4ProjView          key_proj;     // [8192, 2048]
    Qwen4ProjView          value_proj;   // [2048, 2048]
    ep4_direct::TensorView norm_key;     // F32  [8192] pre-folded (1 + w)
    ep4_direct::TensorView norm_query;   // F32  [8192] pre-folded (1 + w)
    ep4_direct::TensorView norm_conv;    // F32  [8192] pre-folded (1 + w)
    ep4_direct::TensorView conv1d;       // BF16 [4, 8192] (transposed from [8192, 1, 4])

    // Optional HBM views + host-side copies of tiny PLE hash metadata (from .ep4w)
    ep4_direct::TensorView layer_multipliers;
    ep4_direct::TensorView ngram_vocab_sizes;
    ep4_direct::TensorView ngram_offsets;
    ep4_direct::TensorView ngram_scale;

    std::vector<int64_t> h_layer_multipliers;
    std::vector<int64_t> h_ngram_vocab_sizes;
    std::vector<int64_t> h_ngram_offsets;
    float                h_ngram_scale = 1.0f;

    bool valid() const {
        return key_proj.valid() && value_proj.valid() && norm_key.valid() &&
               norm_query.valid() && norm_conv.valid() && conv1d.valid();
    }
};

// Gated DeltaNet (GDN) linear attention weights (30 layers: i % 4 != 3).
struct Qwen4GdnWeights {
    Qwen4ProjView          qkvz;       // [12288, 2048] = [Q(2048)|K(2048)|V(4096)|Z(4096)]
    ep4_direct::TensorView ab;         // BF16 [64, 2048] = [in_proj_a(32)|in_proj_b(32)]
    ep4_direct::TensorView conv1d;     // BF16 [4, 8192]  (transposed from [8192, 1, 4])
    ep4_direct::TensorView neg_exp_A;  // F32  [32]       precomputed -exp(A_log)
    ep4_direct::TensorView dt_bias;    // F32  [32]
    ep4_direct::TensorView norm;       // F32  [128]      UNSHIFTED (do NOT add 1.0!)
    Qwen4ProjView          out;        // [2048, 4096]

    bool valid() const {
        return qkvz.valid() && ab.valid() && conv1d.valid() &&
               neg_exp_A.valid() && dt_bias.valid() && norm.valid() && out.valid();
    }
};

// QSA Full Attention + Compressed-4 Sparse Indexer weights (10 layers: i % 4 == 3, plus mtp.L0).
struct Qwen4QsaWeights {
    Qwen4ProjView          qkv;         // [9216, 2048] = [Q(4096)|K(512)|V(512)|Gate(4096)] (de-interleaved!)
    Qwen4ProjView          o;           // [2048, 4096]
    ep4_direct::TensorView q_norm;      // F32  [256]  pre-folded (1 + w)
    ep4_direct::TensorView k_norm;      // F32  [256]  pre-folded (1 + w)
    ep4_direct::TensorView idx_qk;      // BF16 [640, 2048] = [Q_idx(512)|K_raw(128)]
    ep4_direct::TensorView idx_q_norm;  // F32  [128]  pre-folded (1 + w)
    ep4_direct::TensorView idx_k_norm;  // F32  [128]  pre-folded (1 + w)

    bool valid() const {
        return qkv.valid() && o.valid() && q_norm.valid() && k_norm.valid() &&
               idx_qk.valid() && idx_q_norm.valid() && idx_k_norm.valid();
    }
};

// 256-Expert FP8 MoE + Gated Shared Expert weights (EKN layout shared by 24-TPC GEMV & MME prefill).
struct Qwen4MoeWeights {
    ep4_direct::TensorView router;     // BF16 [256, 2048]
    Qwen4ProjView          sh_w13;     // [1024, 2048] = [sh_gate(512)|sh_up(512)]
    Qwen4ProjView          sh_w2;      // [2048, 512]
    ep4_direct::TensorView sh_gate;    // F32  [2048]

    // Unified N-contiguous [E, K, N] Gaudi2-safe FP8 routed experts:
    ep4_direct::TensorView w13_w;      // F8   [256, 2048, 1024]  (TPC dims: [1024, 2048, 256])
    ep4_direct::TensorView w13_s;      // F32  [256, 1024]        (linear scales)
    ep4_direct::TensorView w13_s_int;  // F32  [256, 1024]        (pre-interleaved scales)
    ep4_direct::TensorView w2_w;       // F8   [256, 512, 2048]   (TPC dims: [2048, 512, 256])
    ep4_direct::TensorView w2_s;       // F32  [256, 2048]        (linear scales)
    ep4_direct::TensorView w2_s_int;   // F32  [256, 2048]        (pre-interleaved scales)

    bool valid() const {
        return router.valid() && sh_w13.valid() && sh_w2.valid() && sh_gate.valid() &&
               w13_w.valid() && w13_s.valid() && w13_s_int.valid() &&
               w2_w.valid() && w2_s.valid() && w2_s_int.valid();
    }
};

// Complete single transformer layer (backbone L0..L39 or mtp.L0).
struct Qwen4LayerWeights {
    uint32_t        layer_id = 0;
    bool            loaded   = false;
    bool            is_qsa   = false;  // true = full_attention (QSA), false = linear_attention (GDN)
    bool            has_ple  = false;  // true on L1

    Qwen4HcWeights  attn_hc;
    Qwen4HcWeights  mlp_hc;
    Qwen4PleWeights ple;
    Qwen4GdnWeights gdn;
    Qwen4QsaWeights qsa;
    Qwen4MoeWeights moe;

    bool valid() const {
        return loaded && attn_hc.valid() && mlp_hc.valid() && moe.valid() &&
               (is_qsa ? qsa.valid() : gdn.valid()) && (!has_ple || ple.valid());
    }
};

// Multi-Token Predictor (MTP) header + `mtp.L0` QSA+MoE layer.
struct Qwen4MtpWeights {
    bool                   loaded = false;
    ep4_direct::TensorView pre_fc_norm_emb;  // F32  [2048] pre-folded (1 + w)
    ep4_direct::TensorView pre_fc_norm_hid;  // F32  [8192] pre-folded (1 + w)
    ep4_direct::TensorView fc_emb;           // BF16 [2048, 2048]
    ep4_direct::TensorView fc_hid;           // BF16 [2048, 2048]
    Qwen4HcWeights         final_hc;         // mtp.final_hc.{norm, down, up} (no inj)
    Qwen4LayerWeights      layer;            // mtp.L0.* (QSA + MoE)

    bool valid() const {
        return loaded && pre_fc_norm_emb.valid() && pre_fc_norm_hid.valid() &&
               fc_emb.valid() && fc_hid.valid() && final_hc.valid() && layer.valid();
    }
};

// Top-level Qwen4-35B-A3B-FP8 HBM model weight views.
struct Qwen4ModelWeights {
    ep4_direct::TensorView embed_tokens;     // BF16 [248320, 2048]
    Qwen4ProjView          lm_head;          // [248320, 2048] (BF16 and/or FP8)
    Qwen4HcWeights         final_hc;         // final_hc.{norm, down, up} (no inj)
    std::vector<Qwen4LayerWeights> layers;   // size = 40; check `layers[i].loaded`
    Qwen4MtpWeights        mtp;
    std::unordered_map<std::string, ep4_direct::TensorView> by_name;

    const ep4_direct::TensorView* find(const std::string& name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &it->second;
    }
};

struct Qwen4LoadStats {
    std::string path;
    uint64_t    total_bytes     = 0;
    uint64_t    pack_data_bytes = 0;
    double      total_gib       = 0.0;
    double      elapsed_s       = 0.0;
    double      effective_gbps  = 0.0;
    size_t      tensors_loaded  = 0;
    size_t      tensors_skipped = 0;
    size_t      layers_loaded   = 0;
    bool        mtp_loaded      = false;
};

struct Qwen4HbmResident {
    ep4_direct::DeviceMem hbm_arena;
    Qwen4ModelWeights     weights;
    Qwen4LoadStats        stats;
};

// Stream selected tensors from an opened `Ep4wLoader` (either `qwen4_4l.ep4w` or `qwen4_full.ep4w`)
// into a single 4096-byte-aligned HBM arena via 4-thread pread overlapped with async H2D DMA.
Qwen4HbmResident load_qwen4_weights_to_hbm(synDeviceId dev_id,
                                           const ep4_direct::Ep4wLoader& loader,
                                           const Qwen4WeightMode& mode = Qwen4WeightMode::DenseFp8Core());

// Convenience overload opening `Ep4wLoader` directly from `ep4w_path`.
Qwen4HbmResident load_qwen4_weights_to_hbm(synDeviceId dev_id,
                                           const std::string& ep4w_path,
                                           const Qwen4WeightMode& mode = Qwen4WeightMode::DenseFp8Core());

// =============================================================================
// On-Demand MME Hardware Descriptor Cache (`<fp8_root>/direct/mme_descs`)
// =============================================================================
class MmeCache {
public:
    explicit MmeCache(std::string desc_dir = fp8_path("direct/mme_descs"))
        : desc_dir_(std::move(desc_dir)) {}

    const ep4_direct::MmeTemplate& get(const std::string& name);
    bool has(const std::string& name) const;
    size_t loaded_count() const noexcept { return cache_.size(); }
    const std::string& dir() const noexcept { return desc_dir_; }

private:
    std::string desc_dir_;
    std::unordered_map<std::string, ep4_direct::MmeTemplate> cache_;
};

// =============================================================================
// Compiled Qwen4 TPC ELF Kernel Bank + Hardware L1I Flush
// =============================================================================
struct Qwen4KernelBank {
    std::string tpc_dir;
    std::string flush_elf_path;

    // Hardware L1I I-cache flush (`direct_icache_flush_gaudi2.o`)
    uint64_t icache_flush = 0;

    // Track 0: Hyper-Connections, PLE, Norm/Quant, Scaled Argmax
    uint64_t hc_embed_init     = 0;
    uint64_t hc_combine_norm   = 0;
    uint64_t hc_silu_div4      = 0;
    uint64_t hc_mix_quant      = 0;
    uint64_t hc_inj_alpha      = 0;
    uint64_t ple_decode        = 0;
    uint64_t ple_prefill       = 0;
    uint64_t norm_quant_f8     = 0;
    uint64_t norm_scaled_argmax = 0;

    // Track 2: Gated DeltaNet (GDN)
    uint64_t gdn_conv_dec      = 0;
    uint64_t gdn_conv_prefill  = 0;
    uint64_t gdn_scan_dec      = 0;
    uint64_t gdn_scan_dec_bf16 = 0;
    uint64_t gdn_wy_inv64      = 0;
    uint64_t gdn_wy_inv128     = 0;
    uint64_t gdn_wy_post       = 0;

    // Track 3: QSA Full Attention + Compressed-4 Indexer
    uint64_t qsa_pre             = 0;
    uint64_t qsa_idx_reduce      = 0;
    uint64_t qsa_indexer         = 0;
    uint64_t qsa_kv_gather       = 0;
    uint64_t qsa_attn_dec_direct = 0;
    uint64_t qsa_attn_dec_split  = 0;
    uint64_t qsa_attn_dec_merge  = 0;
    uint64_t qsa_attn_prefill_sm = 0;
    uint64_t qsa_attn_prefill_pv = 0;

    // Track 5: MoE (Decode GEMV + Prefill 1-Plan MME) + MTP
    uint64_t moe_route            = 0;
    uint64_t moe_route_prefill    = 0;
    uint64_t moe_gemv_w13_swiglu  = 0;
    uint64_t moe_gemv_fp8         = 0;
    uint64_t moe_swiglu_quant     = 0;
    uint64_t moe_combine          = 0;
    uint64_t moe_mme_gather       = 0;
    uint64_t moe_mme_swsc         = 0;
    uint64_t moe_mme_fin          = 0;
    uint64_t moe_mme_ops          = 0;
    uint64_t mtp_pre_norm         = 0;
    uint64_t mtp_add_bcast        = 0;
    uint64_t mtp_ops              = 0;

    // Phase 6C Wave-2 Optimized Decode Kernels (`kernels/build_opt/opt_dec_*.o`, optional)
    uint64_t opt_dec_hc_comb_norm       = 0;
    uint64_t opt_dec_hc_mix_quant       = 0;
    uint64_t opt_dec_gdn_scan_bf16_q8   = 0;
    uint64_t opt_dec_gdn_commit_bf16    = 0;
    uint64_t opt_dec_qsa_pre            = 0;
    uint64_t opt_dec_qsa_attn_q8        = 0;
    uint64_t opt_dec_moe_route          = 0;
    uint64_t opt_dec_moe_route_p1       = 0;
    uint64_t opt_dec_moe_route_lpt      = 0;
    uint64_t opt_dec_moe_gemv_w13_half  = 0;
    uint64_t opt_dec_moe_gemv_w2_b256   = 0;
    uint64_t opt_dec_moe_comb_hc_norm   = 0;

    bool has_fast_decode_6c() const noexcept {
        return opt_dec_hc_comb_norm != 0ull && opt_dec_hc_mix_quant != 0ull &&
               opt_dec_gdn_scan_bf16_q8 != 0ull && opt_dec_qsa_pre != 0ull &&
               opt_dec_qsa_attn_q8 != 0ull && opt_dec_moe_route != 0ull &&
               opt_dec_moe_route_p1 != 0ull && opt_dec_moe_route_lpt != 0ull &&
               opt_dec_moe_gemv_w13_half != 0ull && opt_dec_moe_gemv_w2_b256 != 0ull &&
               opt_dec_moe_comb_hc_norm != 0ull;
    }

    // Lookup map of all loaded `.o` stems -> HBM ISA address
    std::unordered_map<std::string, uint64_t> by_name;

    uint64_t get(const std::string& stem) const;
    uint64_t require(const std::string& stem) const;
    size_t   loaded_count() const noexcept { return by_name.size(); }

    // Load all compiled Qwen4 `.o` kernels in `tpc_dir` + optional `opt_dec_*.o` in `opt_tpc_dir`
    // (defaults to sibling `../build_opt` if present) + `direct_icache_flush_gaudi2.o`,
    // and optionally immediately execute a 24-TPC hardware L1I I-cache flush!
    static Qwen4KernelBank load(
        ep4_direct::DirectRuntime& rt,
        const std::string& tpc_dir = fp8_path("kernels/build"),
        const std::string& flush_elf = fp8_path("kernels/build/direct_icache_flush_gaudi2.o"),
        bool run_icache_flush = true,
        const std::string& opt_tpc_dir = "");

    // Execute a 24-TPC hardware L1I I-cache flush (safe before/after loading kernels).
    void flush_icache(ep4_direct::DirectRuntime& rt) const;
};

}  // namespace qwen4_direct
