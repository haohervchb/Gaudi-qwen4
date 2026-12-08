// SPDX-License-Identifier: Apache-2.0
// Standalone Direct-SCAL Multi-Ck Double-Buffered MME Union-Sparse + Fast-TPC QSA Prefill
// & MME Q8_K2048 R=8 Speculative-Verify Decode Module for Qwen4-35B-A3B (BF16, D = 256, 16Q / 2KV).
//
// 100% mathematically exact per-token QSA sparse attention (complete 4-token blocks + 0..3 causal tail tokens,
// zero approximation) combining:
//   1. Adaptive Multi-Ck Double-Buffered Jchen DirectAttnCore MME Union-Sparse (`QK(t+1) + PV(t-1) || fused_step(t)`):
//        - Rq=8   x Ck=2048 (512 blks/tile -> O(1) gen-stamped R=8 decode in ~45-80 us GPU + ~5 us CPU!)
//        - Rq=16  x Ck=2048 (512 blks/tile -> ALL 2048 blocks in 4 tiles = 1 single DirectPlan, 23.0 MiB SRAM!)
//        - Rq=32  x Ck=2048 (512 blks/tile -> ALL 2048 blocks in 4 tiles = 1 single DirectPlan, 29.8 MiB SRAM!)
//        - Rq=64  x Ck=1024 (256 blks/tile -> ALL 2048 blocks in 8 tiles = 1 single DirectPlan, 31.6 MiB SRAM!)
//        - Rq=128 x Ck=512  (128 blks/tile -> ALL 2048 blocks in 16 tiles = 1 single DirectPlan, 35.2 MiB SRAM!)
//        - Rq=256 x Ck=256  ( 64 blks/tile -> 1024 blks/chunk double-buffered, 34.2 MiB SRAM!)
//        - Rq=512 x Ck=256  ( 64 blks/tile -> 1024 blks/chunk fused single-buffered, 40.2 MiB SRAM!)
//   2. 2-Bank Ping-Pong Hardware-Chained DirectPlan Pools (`rt_.submit_chain_async`) + 64-Slot PCIe Meta Arena:
//        - Eliminates inter-group and inter-wave host drain bubbles (66,000 -> ~2,560-5,120 submissions @ 131K!).
//        - HBM-ECB (`set_host_code(false)`) + `pin_shadow()` + overlapped `flush_patches_async()` eliminates
//          QMAN PCIe ECB fetch stalls while hiding PDMA patch upload behind the opposite bank's GPU execution!
//        - Parallel OpenMP per-group slot extraction overlaps 100% with the active hardware chain!
//   3. High-speed 24-TPC Block-64 Butterfly + BF16-Acc32 PV kernel (`qwen4_qsa_pf_tpc_fast.o`) as worst-case floor.
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace qwen4_direct {

class Qwen4QsaPrefillSparse {
public:
    static constexpr uint32_t kAttnD         = Qwen4Dims::kAttnD;          // 256
    static constexpr uint32_t kAttnHq        = Qwen4Dims::kAttnHq;         // 16
    static constexpr uint32_t kAttnHkv       = Qwen4Dims::kAttnHkv;        // 2
    static constexpr uint32_t kAttnGqaGroup  = Qwen4Dims::kAttnGqaGroup;   // 8
    static constexpr uint32_t kAttnODim      = Qwen4Dims::kAttnODim;       // 4096
    static constexpr uint32_t kQsaBudget     = Qwen4Dims::kQsaBlockBudget; // 512
    static constexpr uint32_t kMaxSramTiles  = 16u;                        // max tiles per DirectPlan
    static constexpr uint32_t kMaxWaveBlocks = 2048u;                      // 2048 unique blocks per wave (64 U32 mask words)
    static constexpr uint32_t kMaskWordsRow  = 64u;                        // 64 U32s = 256 B (1 TPC vector!)
    static constexpr uint32_t kSlotsPerBank  = 32u;                        // 32 waves/groups per chained bank
    static constexpr uint32_t kTotalSlots    = 2u * kSlotsPerBank;         // 64 ping-pong metadata slots (9 MiB host RAM)

    struct Config {
        uint32_t kv_cap             = 131072u; // KV cache token capacity (dim 1 of k_cache/v_cache)
        uint64_t sram_base          = 0ull;    // 0 -> rt.sram_base() + 7 MiB (safe above qwen4_model s_phase_base_)
        uint32_t max_rq             = 512u;    // Max adaptive group size in {64, 128, 256, 512}
        bool     q_grouped          = false;   // false: flat [R, 16, 256]; true: grouped [2, grouped_q_r, 8, 256]
        uint32_t grouped_q_r        = 512u;    // dim 2 size when q_grouped == true
        bool     eager_all          = false;   // true -> build all Rq families at init; false -> lazy-build optional ones
        std::string kernels_dir     = qwen4_direct::bf16_path("kernels/build");
        std::string mme_desc_dir    = qwen4_direct::bf16_path("direct/mme_descs");
        uint32_t force_rq           = 0u;      // 0 = auto; 16/32/64/128/256/512 = force MME Rq; 1 = force tpc_fast
        std::string extra_mme_dir   = qwen4_direct::bf16_path("direct/mme_descs_qsapf");
        bool     use_host_code      = false;   // false = HBM-ECB + pin_shadow() + overlapped async patch flush!
    };

    struct RunStats {
        double   cpu_union_ms     = 0.0;
        double   cpu_exposed_ms   = 0.0;
        double   device_wait_ms   = 0.0;
        double   total_ms         = 0.0;
        uint32_t groups_r512      = 0;
        uint32_t groups_r256      = 0;
        uint32_t groups_r128      = 0;
        uint32_t groups_r64       = 0;
        uint32_t groups_r32_split = 0;
        uint32_t multi_wave_count = 0;
        uint32_t total_u_blocks   = 0;
        uint32_t total_mme_tiles  = 0;
        uint32_t max_u_blocks     = 0;
        uint32_t groups_r16       = 0;
        uint32_t used_tpc_fast    = 0;
        uint32_t chain_submits    = 0;
    };

    Qwen4QsaPrefillSparse(ep4_direct::DirectRuntime& rt, const Config& cfg)
        : rt_(rt), cfg_(cfg)
    {
        if (cfg_.kv_cap == 0 || (cfg_.kv_cap & 3u) != 0u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse: kv_cap must be positive multiple of 4");
        }
        if (cfg_.max_rq != 64u && cfg_.max_rq != 128u && cfg_.max_rq != 256u && cfg_.max_rq != 512u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse: max_rq must be one of {64, 128, 256, 512}");
        }
        use_host_code_ = cfg_.use_host_code;
        if (const char* env_hc = std::getenv("QWEN4_QSAPF_HOST_CODE")) {
            use_host_code_ = (std::atoi(env_hc) != 0);
        }
#ifdef _OPENMP
        omp_threads_ = std::min<int>(8, std::max<int>(1, omp_get_max_threads()));
#else
        omp_threads_ = 1;
#endif
        scale_u32_ = f32_bits(0.0625f); // 1.0f / sqrt(256.0f)

        // 1. Load TPC ELFs (cached inside DirectRuntime)
        isa_gather_     = rt_.load_tpc_elf(cfg_.kernels_dir + "/qwen4_qsa_pf_gather.o");
        isa_fused_step_ = rt_.load_tpc_elf(cfg_.kernels_dir + "/qwen4_qsa_pf_fused_step.o");
        isa_tpc_fast_   = rt_.load_tpc_elf(cfg_.kernels_dir + "/qwen4_qsa_pf_tpc_fast.o");

        // 2. Load optimal Multi-Ck MME templates (prefer extra_mme_dir, fall back to mme_desc_dir!)
        auto has_mme = [&](const std::string& name) -> bool {
            return std::filesystem::is_directory(cfg_.extra_mme_dir + "/" + name)
                || std::filesystem::is_directory(cfg_.mme_desc_dir + "/" + name);
        };
        auto load_mme = [&](const std::string& name) -> ep4_direct::MmeTemplate {
            const std::string p_extra = cfg_.extra_mme_dir + "/" + name;
            if (std::filesystem::is_directory(p_extra)) {
                return ep4_direct::MmeTemplate::load_dir(p_extra);
            }
            return ep4_direct::MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + name);
        };
        auto load_pair = [&](uint32_t Rq, uint32_t Ck, ep4_direct::MmeTemplate& qk, ep4_direct::MmeTemplate& pv) {
            const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
            qk = load_mme("gqa_qk_f32" + tag);
            pv = load_mme("gqa_pv_f32" + tag);
        };
        if (has_mme("gqa_qk_f32_Q8_K2048") && has_mme("gqa_pv_f32_Q8_K2048")) {
            load_pair(8u, 2048u, mme_qk8_, mme_pv8_);
            has_r8_mme_ = true;
        }
        load_pair(16u,  2048u, mme_qk16_,  mme_pv16_);
        load_pair(32u,  2048u, mme_qk32_,  mme_pv32_);
        load_pair(64u,  1024u, mme_qk64_,  mme_pv64_);
        if (cfg_.max_rq >= 128u) load_pair(128u, 512u,  mme_qk128_, mme_pv128_);
        if (cfg_.max_rq >= 256u) load_pair(256u, 256u,  mme_qk256_, mme_pv256_);
        if (cfg_.max_rq >= 512u) load_pair(512u, 256u,  mme_qk512_, mme_pv512_);

        // 3. Carve aliased per-family SRAM layouts from `arena_base` (ALL <= 40.24 MiB, zero overlap across families!)
        const uint64_t arena_base = cfg_.sram_base ? cfg_.sram_base : (rt_.sram_base() + 7ull * 1024ull * 1024ull);
        const uint64_t sram_avail = (rt_.sram_base() + rt_.sram_size()) - arena_base;
        auto build_layout = [&](SramLayout& lay, uint32_t Rq, uint32_t Ck, uint32_t sram_tiles,
                                bool double_buf, bool oacc_in_hbm) -> uint64_t {
            uint64_t sb = arena_base;
            auto salloc = [&](uint64_t bytes) -> uint64_t {
                sb = (sb + 255ull) & ~255ull;
                const uint64_t a = sb;
                sb += bytes;
                if (sb > rt_.sram_base() + rt_.sram_size()) {
                    throw std::runtime_error("Qwen4QsaPrefillSparse: SRAM workspace overflow");
                }
                return a;
            };
            lay.double_buf   = double_buf;
            lay.ck           = Ck;
            lay.sram_tiles   = sram_tiles;
            lay.s_q_slice    = salloc(2ull * 8ull * Rq * kAttnD * 2ull);
            lay.s_s[0]       = salloc(2ull * 8ull * Rq * Ck * 4ull);
            lay.s_s[1]       = double_buf ? salloc(2ull * 8ull * Rq * Ck * 4ull) : lay.s_s[0];
            lay.s_p[0]       = salloc(2ull * 8ull * Rq * Ck * 2ull);
            lay.s_p[1]       = double_buf ? salloc(2ull * 8ull * Rq * Ck * 2ull) : lay.s_p[0];
            lay.s_pv[0]      = salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_pv[1]      = double_buf ? salloc(2ull * 8ull * Rq * kAttnD * 4ull) : lay.s_pv[0];
            lay.s_oacc       = oacc_in_hbm ? 0ull : salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_m          = salloc(2ull * 8ull * Rq * 4ull);
            lay.s_l          = salloc(2ull * 8ull * Rq * 4ull);
            lay.s_alpha[0]   = salloc(2ull * 8ull * Rq * 4ull);
            lay.s_alpha[1]   = double_buf ? salloc(2ull * 8ull * Rq * 4ull) : lay.s_alpha[0];
            lay.s_tok_pos    = salloc(uint64_t(sram_tiles) * Ck * 4ull);
            lay.s_q_pos      = salloc(uint64_t(Rq) * 4ull);
            lay.s_q_blk_mask = salloc(uint64_t(kMaskWordsRow) * Rq * 4ull);
            lay.s_k_gath     = salloc(uint64_t(sram_tiles) * 2ull * Ck * kAttnD * 2ull);
            lay.s_v_gath     = salloc(uint64_t(sram_tiles) * 2ull * Ck * kAttnD * 2ull);
            return sb - arena_base;
        };

        uint64_t max_used = 0ull;
        if (has_r8_mme_) {
            max_used = std::max(max_used, build_layout(lay8_, 8u, 2048u, 4u, true, false)); // 19.5 MiB (2048 blks!)
        }
        max_used = std::max(max_used, build_layout(lay16_,  16u,  2048u, 4u,  true, false));  // 23.0 MiB (2048 blks!)
        max_used = std::max(max_used, build_layout(lay32_,  32u,  2048u, 4u,  true, false));  // 29.8 MiB (2048 blks!)
        max_used = std::max(max_used, build_layout(lay64_,  64u,  1024u, 8u,  true, false));  // 31.6 MiB (2048 blks!)
        if (cfg_.max_rq >= 128u) {
            max_used = std::max(max_used, build_layout(lay128_, 128u, 512u, 16u, true, false)); // 35.2 MiB (2048 blks!)
        }
        if (cfg_.max_rq >= 256u) {
            const bool db256 = (sram_avail >= 35ull * 1024ull * 1024ull);
            max_used = std::max(max_used, build_layout(lay256_, 256u, 256u, 16u, db256, false)); // 34.2 MiB
        }
        if (cfg_.max_rq >= 512u) {
            const bool oacc512_sram = (sram_avail >= 41ull * 1024ull * 1024ull - 512ull * 1024ull);
            if (!oacc512_sram) {
                oacc512_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 2ull * 8ull * 512ull * kAttnD * 4ull);
            }
            max_used = std::max(max_used, build_layout(lay512_, 512u, 256u, 16u, false, !oacc512_sram)); // 40.2 MiB
            if (!oacc512_sram) lay512_.s_oacc = oacc512_hbm_.addr();
        }
        sram_used_bytes_ = max_used;

        dummy_hbm_  = ep4_direct::DeviceMem(rt_.device_id(), 4096ull);
        tpc_tb_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 512ull * kQsaBudget * sizeof(int32_t));
        tpc_tm_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 512ull * 4ull * sizeof(int32_t));

        // 4. Allocate 2 banks x 32 slots = 64 MME metadata slots (9.0 MiB host RAM via map_host_pcie, 0 HBM!)
        constexpr size_t kSlotBytes = 147456u; // 144 KiB (page-aligned)
        constexpr size_t kTotalMeta = size_t(kTotalSlots) * kSlotBytes;
        if (::posix_memalign(&meta_host_raw_, 4096, kTotalMeta) != 0 || !meta_host_raw_) {
            throw std::runtime_error("Qwen4QsaPrefillSparse: posix_memalign failed");
        }
        std::memset(meta_host_raw_, 0, kTotalMeta);

        if (std::getenv("QWEN4_NO_PCIE_META") == nullptr) {
            meta_pcie_va_ = rt_.map_host_pcie(meta_host_raw_, kTotalMeta);
        }
        if (meta_pcie_va_ == 0ull) {
            meta_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), kTotalMeta);
        }

        const uint64_t dev_base = meta_pcie_va_ ? meta_pcie_va_ : meta_hbm_.addr();
        for (uint32_t s = 0; s < kTotalSlots; ++s) {
            auto* hbase = static_cast<uint8_t*>(meta_host_raw_) + size_t(s) * kSlotBytes;
            const uint64_t dbase = dev_base + uint64_t(s) * kSlotBytes;
            slots_[s].h_u_blk_ids  = reinterpret_cast<int32_t*>(hbase + 0u);
            slots_[s].h_q_pos      = reinterpret_cast<int32_t*>(hbase + 8192u);
            slots_[s].h_q_blk_mask = reinterpret_cast<uint32_t*>(hbase + 10240u);
            slots_[s].d_u_blk_ids  = dbase + 0ull;
            slots_[s].d_q_pos      = dbase + 8192ull;
            slots_[s].d_q_blk_mask = dbase + 10240ull;
        }

        // 5. Pre-allocate 32 x 16-query L1 bitmaps + per-thread scratch + O(1) R=8 generation table!
        const uint32_t init_blks = std::max<uint32_t>(cfg_.kv_cap / 4u + 64u, 32768u);
        ensure_bitmap_capacity((init_blks + 63u) >> 6, init_blks);
        r8_seen_gen_.assign(init_blks, 0u);
        r8_blk_to_u_.assign(init_blks, 0u);

        // 6. Initialize family descriptors (plans lazily pooled per bank; primary bank-0 copy pre-built for fast start)
        init_family_meta(fam16_,  16u,  lay16_,  mme_qk16_,  mme_pv16_);
        init_family_meta(fam32_,  32u,  lay32_,  mme_qk32_,  mme_pv32_);
        init_family_meta(fam64_,  64u,  lay64_,  mme_qk64_,  mme_pv64_);
        if (cfg_.max_rq >= 128u) init_family_meta(fam128_, 128u, lay128_, mme_qk128_, mme_pv128_);
        if (cfg_.max_rq >= 256u) init_family_meta(fam256_, 256u, lay256_, mme_qk256_, mme_pv256_);
        if (cfg_.max_rq >= 512u) init_family_meta(fam512_, 512u, lay512_, mme_qk512_, mme_pv512_);

        if (has_r8_mme_) {
            init_family_meta(fam8_, 8u, lay8_, mme_qk8_, mme_pv8_);
            // Pre-build 4 R=8 plans (1..4 tiles of K=2048 -> U <= 2048!)
            for (uint32_t t = 1u; t <= 4u; ++t) {
                r8_plans_[t] = build_one_chunk_plan(8u, t, cfg_.q_grouped ? 2u : 1u,
                                                    true, true, false, lay8_, mme_qk8_, mme_pv8_,
                                                    /*force_host_code=*/true);
            }
        }

        // Pre-warm copy 0 of primary families (fast init; extra chained copies build lazily on first hit!)
        prewarm_family(fam64_, 1u);
        prewarm_family(fam32_, 1u);
        if (cfg_.max_rq >= 512u) prewarm_family(fam512_, 1u);
        if (cfg_.max_rq >= 256u) prewarm_family(fam256_, 1u);
        ensure_tpc_fast_plan(512u);
        if (cfg_.eager_all) {
            prewarm_family(fam16_, 1u);
            if (cfg_.max_rq >= 128u) prewarm_family(fam128_, 1u);
        }
    }

    ~Qwen4QsaPrefillSparse() {
        if (meta_pcie_va_) {
            rt_.unmap_host_pcie(meta_pcie_va_);
            meta_pcie_va_ = 0ull;
        }
        if (meta_host_raw_) {
            std::free(meta_host_raw_);
            meta_host_raw_ = nullptr;
        }
    }

    Qwen4QsaPrefillSparse(const Qwen4QsaPrefillSparse&) = delete;
    Qwen4QsaPrefillSparse& operator=(const Qwen4QsaPrefillSparse&) = delete;

    bool     using_pcie_meta() const noexcept { return meta_pcie_va_ != 0ull; }
    bool     using_host_code() const noexcept { return use_host_code_; }
    bool     has_decode_r8()   const noexcept { return has_r8_mme_; }
    uint64_t sram_used_bytes() const noexcept { return sram_used_bytes_; }
    void     set_force_rq(uint32_t frq) noexcept { cfg_.force_rq = frq; }

    // Ultra-fast exact MME Q8_K2048 Union-Sparse QSA decode for R = 8 speculative verify!
    // O(1) generation-stamped CPU union (~5 us even @ 131K) + single MME Q8_K2048 plan (~45-80 us GPU!).
    // Returns true if handled on MME (U <= 2048); returns false if !has_r8_mme_ or U > 2048 (caller uses TPC fallback).
    bool run_decode_r8(
        const int32_t* __restrict top_blocks_host, // [8, 512]
        const int32_t* __restrict tail_meta_host,  // [8, 4]: n_blocks, tail_start, tail_cnt, total_toks
        uint64_t d_q,                              // [256, 16, 8] (flat) or [256, 8, grouped_q_r, 2]
        uint64_t d_k_cache,                        // [256, kv_cap, 2]
        uint64_t d_v_cache,                        // [256, kv_cap, 2]
        uint64_t d_gate,                           // [4096, 8]
        uint64_t d_out,                            // [4096, 8]
        bool skip_gate = false,
        RunStats* out_stats = nullptr)
    {
        if (!has_r8_mme_) return false;
        const auto t_tot0 = std::chrono::steady_clock::now();

        // Advance O(1) generation stamp (zero memset except 1/65535 wrap!)
        uint16_t gen = ++r8_gen_;
        if (__builtin_expect(gen == 0u, 0)) {
            std::memset(r8_seen_gen_.data(), 0, r8_seen_gen_.size() * sizeof(uint16_t));
            gen = ++r8_gen_;
        }

        MetaSlot& slot = slots_[0];
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_pos  = slot.h_q_pos;
        uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
        uint16_t* __restrict seen   = r8_seen_gen_.data();
        uint16_t* __restrict b2u    = r8_blk_to_u_.data();
        const uint32_t cap_blks = uint32_t(r8_seen_gen_.size());
        constexpr size_t kU64PerRow = kMaskWordsRow / 2u; // 32

        // Clear all 8 rows of q_blk_mask (only 8 * 256 B = 2 KiB -> 100% L1D!)
        std::memset(mask64, 0, 8u * kU64PerRow * sizeof(uint64_t));

        uint32_t U = 0u;
        int32_t max_qp = -1;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const int32_t* __restrict tb = top_blocks_host + size_t(r) * kQsaBudget;
            const int32_t* __restrict tm = tail_meta_host  + size_t(r) * 4u;
            const uint32_t n_sel   = uint32_t(tm[0]);
            const int32_t  t_start = tm[1];
            const uint32_t t_cnt   = uint32_t(tm[2]);
            const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
            q_pos[r] = qp;
            if (qp > max_qp) max_qp = qp;

            uint64_t* __restrict mq = mask64 + size_t(r) * kU64PerRow;
            for (uint32_t k = 0u; k < n_sel; ++k) {
                const uint32_t b = uint32_t(tb[k]);
                if (__builtin_expect(b >= cap_blks, 0)) return false;
                uint32_t u;
                if (seen[b] != gen) {
                    if (__builtin_expect(U >= kMaxWaveBlocks, 0)) return false;
                    seen[b] = gen;
                    u = U++;
                    b2u[b] = uint16_t(u);
                    u_ids[u] = int32_t(b);
                } else {
                    u = b2u[b];
                }
                mq[u >> 6] |= (1ull << (u & 63u));
            }
            if (t_cnt > 0u) {
                const uint32_t b = uint32_t(t_start >> 2);
                if (__builtin_expect(b >= cap_blks, 0)) return false;
                uint32_t u;
                if (seen[b] != gen) {
                    if (__builtin_expect(U >= kMaxWaveBlocks, 0)) return false;
                    seen[b] = gen;
                    u = U++;
                    b2u[b] = uint16_t(u);
                    u_ids[u] = int32_t(b);
                } else {
                    u = b2u[b];
                }
                mq[u >> 6] |= (1ull << (u & 63u));
            }
        }

        const uint32_t nt = std::max<uint32_t>(1u, (U + 511u) >> 9); // ceil(U / 512) in 1..4
        const uint32_t U_pad = nt << 9;
        for (uint32_t u = U; u < U_pad; ++u) u_ids[u] = -1;

        if (meta_pcie_va_ != 0ull) {
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            std::array<ep4_direct::DirectRuntime::UploadSpan, 3> ops = {{
                {slot.h_u_blk_ids,  slot.d_u_blk_ids,  size_t(U_pad) * sizeof(int32_t)},
                {slot.h_q_pos,      slot.d_q_pos,      8u * sizeof(int32_t)},
                {slot.h_q_blk_mask, slot.d_q_blk_mask, 8u * kMaskWordsRow * sizeof(uint32_t)},
            }};
            rt_.upload_batch_sync(ops);
        }

        auto& pl = *r8_plans_[nt];
        patch_chunk_plan(pl, 0u, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out,
                         (nt == 1u), true, skip_gate);
        const double cpu_ms = elapsed_ms(t_tot0);

        const auto td0 = std::chrono::steady_clock::now();
        if (!pl.is_host_code()) {
            ep4_direct::DirectPlan* p = &pl;
            rt_.flush_patches({&p, 1});
        }
        (void)pl.run();
        const double dev_ms = elapsed_ms(td0);

        if (out_stats) {
            *out_stats = RunStats{};
            out_stats->cpu_union_ms    = cpu_ms;
            out_stats->cpu_exposed_ms  = cpu_ms;
            out_stats->device_wait_ms  = dev_ms;
            out_stats->total_ms        = elapsed_ms(t_tot0);
            out_stats->total_u_blocks  = U;
            out_stats->max_u_blocks    = U;
            out_stats->total_mme_tiles = nt;
            out_stats->chain_submits   = 1u;
        }
        return true;
    }

    RunStats run_prefill(
        uint32_t R,
        const int32_t* top_blocks_host,
        const int32_t* tail_meta_host,
        uint64_t d_q,
        uint64_t d_k_cache,
        uint64_t d_v_cache,
        uint64_t d_gate,
        uint64_t d_out,
        bool skip_gate = false)
    {
        return run_prefill_impl(R, top_blocks_host, tail_meta_host, 0ull, 0ull,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

    RunStats run_prefill_from_device(
        uint32_t R,
        uint64_t d_top_blocks,
        uint64_t d_tail_meta,
        uint64_t d_q,
        uint64_t d_k_cache,
        uint64_t d_v_cache,
        uint64_t d_gate,
        uint64_t d_out,
        bool skip_gate = false)
    {
        if (cfg_.force_rq == 1u) {
            return run_prefill_impl(R, nullptr, nullptr, d_top_blocks, d_tail_meta,
                                    d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
        }
        dl_top_blocks_.resize(size_t(R) * kQsaBudget);
        dl_tail_meta_.resize(size_t(R) * 4u);
        std::array<ep4_direct::DirectRuntime::DownloadSpan, 2> spans = {{
            {d_top_blocks, dl_top_blocks_.data(), dl_top_blocks_.size() * sizeof(int32_t)},
            {d_tail_meta,  dl_tail_meta_.data(),  dl_tail_meta_.size() * sizeof(int32_t)},
        }};
        rt_.download_batch_sync(spans);
        return run_prefill_impl(R, dl_top_blocks_.data(), dl_tail_meta_.data(), d_top_blocks, d_tail_meta,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

private:
    struct SramLayout {
        bool     double_buf   = false;
        uint32_t ck           = 256u;
        uint32_t sram_tiles   = 16u;
        uint64_t s_q_slice    = 0ull;
        uint64_t s_s[2]       = {0ull, 0ull};
        uint64_t s_p[2]       = {0ull, 0ull};
        uint64_t s_pv[2]      = {0ull, 0ull};
        uint64_t s_oacc       = 0ull;
        uint64_t s_m          = 0ull;
        uint64_t s_l          = 0ull;
        uint64_t s_alpha[2]   = {0ull, 0ull};
        uint64_t s_tok_pos    = 0ull;
        uint64_t s_q_pos      = 0ull;
        uint64_t s_q_blk_mask = 0ull;
        uint64_t s_k_gath     = 0ull;
        uint64_t s_v_gath     = 0ull;
    };

    struct MetaSlot {
        int32_t*  h_u_blk_ids  = nullptr;
        int32_t*  h_q_pos      = nullptr;
        uint32_t* h_q_blk_mask = nullptr;
        uint64_t  d_u_blk_ids  = 0ull;
        uint64_t  d_q_pos      = 0ull;
        uint64_t  d_q_blk_mask = 0ull;
    };

    enum class PlanKind : uint8_t { Full = 0, Head = 1, MidLo = 2, MidHi = 3, TailLo = 4, TailHi = 5 };

    struct PlanPool {
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> copies;
        uint32_t cursor = 0u;
    };

    struct BankPools {
        std::array<PlanPool, kMaxSramTiles + 1u> full;
        PlanPool                                 head;
        std::array<PlanPool, kMaxSramTiles + 1u> tail_hi;
        PlanPool                                 mid_lo;
        PlanPool                                 mid_hi;
        std::array<PlanPool, kMaxSramTiles + 1u> tail_lo;

        void reset_cursors() noexcept {
            head.cursor = 0u;
            mid_lo.cursor = 0u;
            mid_hi.cursor = 0u;
            for (auto& p : full) p.cursor = 0u;
            for (auto& p : tail_hi) p.cursor = 0u;
            for (auto& p : tail_lo) p.cursor = 0u;
        }
    };

    struct PlanFamily {
        bool     ready         = false;
        uint32_t rq            = 0u;
        uint32_t ck            = 256u;
        uint32_t blks_per_tile = 64u;   // ck / 4
        uint32_t tile_shift    = 6u;    // log2(blks_per_tile): 6, 7, 8, 9
        uint32_t sram_tiles    = 16u;   // tiles per single DirectPlan
        uint32_t wave_tiles    = 32u;   // 2048 / blks_per_tile (equals sram_tiles for Ck >= 512!)
        bool     two_half_wave = false; // true iff wave_tiles == 2 * sram_tiles (Ck == 256)
        const SramLayout*              lay  = nullptr;
        const ep4_direct::MmeTemplate* m_qk = nullptr;
        const ep4_direct::MmeTemplate* m_pv = nullptr;
        std::array<BankPools, 2>       banks{};
    };

    static uint32_t f32_bits(float v) noexcept {
        uint32_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u;
    }
    static double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static uint32_t log2_u32(uint32_t x) noexcept {
        uint32_t r = 0u; while ((1u << r) < x) ++r; return r;
    }
    static ep4_direct::DirectTpcTensor t1(uint64_t a, ep4_direct::DType dt, uint32_t d0) {
        return {a, dt, 1u, {d0, 1u, 1u, 1u, 1u}};
    }
    static ep4_direct::DirectTpcTensor t2(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1) {
        return {a, dt, 2u, {d0, d1, 1u, 1u, 1u}};
    }
    static ep4_direct::DirectTpcTensor t3(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        return {a, dt, 3u, {d0, d1, d2, 1u, 1u}};
    }
    static ep4_direct::DirectTpcTensor t4(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        return {a, dt, 4u, {d0, d1, d2, d3, 1u}};
    }

    PlanFamily& family_for(uint32_t Rq) {
        if (Rq == 512u) return fam512_;
        if (Rq == 256u) return fam256_;
        if (Rq == 128u) return fam128_;
        if (Rq == 64u)  return fam64_;
        if (Rq == 32u)  return fam32_;
        return fam16_;
    }

    void reset_all_bank_cursors(int bank) noexcept {
        fam16_.banks[bank].reset_cursors();
        fam32_.banks[bank].reset_cursors();
        fam64_.banks[bank].reset_cursors();
        fam128_.banks[bank].reset_cursors();
        fam256_.banks[bank].reset_cursors();
        fam512_.banks[bank].reset_cursors();
    }

    void init_family_meta(
        PlanFamily& fam,
        uint32_t Rq,
        const SramLayout& lay,
        const ep4_direct::MmeTemplate& m_qk,
        const ep4_direct::MmeTemplate& m_pv)
    {
        fam.rq            = Rq;
        fam.ck            = lay.ck;
        fam.blks_per_tile = lay.ck >> 2;
        fam.tile_shift    = log2_u32(fam.blks_per_tile);
        fam.sram_tiles    = lay.sram_tiles;
        fam.wave_tiles    = kMaxWaveBlocks / fam.blks_per_tile;
        fam.two_half_wave = (fam.wave_tiles > fam.sram_tiles);
        fam.lay           = &lay;
        fam.m_qk          = &m_qk;
        fam.m_pv          = &m_pv;
        fam.ready         = true;
    }

    ep4_direct::DirectPlan* acquire_plan(PlanFamily& fam, int bank, PlanKind kind, uint32_t n_tiles) {
        BankPools& bp = fam.banks[bank];
        PlanPool* pool = nullptr;
        uint32_t q_mode = cfg_.q_grouped ? 2u : 1u;
        bool is_first = true, is_last = true, mask_hi16 = false;
        uint32_t nt = n_tiles;

        switch (kind) {
            case PlanKind::Full:
                pool = &bp.full[nt];
                break;
            case PlanKind::Head:
                pool = &bp.head;
                nt = fam.sram_tiles;
                is_first = true; is_last = false; mask_hi16 = false;
                break;
            case PlanKind::MidLo:
                pool = &bp.mid_lo;
                nt = fam.sram_tiles;
                q_mode = 4u; is_first = false; is_last = false; mask_hi16 = false;
                break;
            case PlanKind::MidHi:
                pool = &bp.mid_hi;
                nt = fam.sram_tiles;
                q_mode = 3u; is_first = false; is_last = false; mask_hi16 = true;
                break;
            case PlanKind::TailLo:
                pool = &bp.tail_lo[nt];
                q_mode = 4u; is_first = false; is_last = true; mask_hi16 = false;
                break;
            case PlanKind::TailHi:
                pool = &bp.tail_hi[nt];
                q_mode = 3u; is_first = false; is_last = true; mask_hi16 = true;
                break;
        }
        if (pool->cursor == pool->copies.size()) {
            pool->copies.push_back(build_one_chunk_plan(
                fam.rq, nt, q_mode, is_first, is_last, mask_hi16,
                *fam.lay, *fam.m_qk, *fam.m_pv, use_host_code_));
        }
        return pool->copies[pool->cursor++].get();
    }

    void prewarm_family(PlanFamily& fam, uint32_t n_copies) {
        if (!fam.ready) return;
        for (uint32_t c = 0u; c < n_copies; ++c) {
            for (uint32_t t = 1u; t <= fam.sram_tiles; ++t) {
                (void)acquire_plan(fam, 0, PlanKind::Full, t);
            }
            (void)acquire_plan(fam, 0, PlanKind::Head, fam.sram_tiles);
        }
        fam.banks[0].reset_cursors();
    }

    ep4_direct::DirectPlan& ensure_tpc_fast_plan(uint32_t R) {
        auto it = tpc_fast_plans_.find(R);
        if (it != tpc_fast_plans_.end()) return *it->second;
        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        pl->set_host_code(use_host_code_);
        ep4_direct::DirectTpcTensor t_q = cfg_.q_grouped
            ? t4(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, cfg_.grouped_q_r, kAttnHkv)
            : t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnHq, R);
        std::array<ep4_direct::DirectTpcTensor, 7> td = {
            t_q,
            t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, cfg_.kv_cap, kAttnHkv),
            t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, cfg_.kv_cap, kAttnHkv),
            t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  4u, R),
            t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kQsaBudget, R),
            t2(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnODim, R),
            t2(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnODim, R),
        };
        std::array<int, 7> ptd = {0, 1, 2, 3, 4, 5, 6};
        std::array<uint32_t, 2> sd = {scale_u32_, cfg_.q_grouped ? 2u : 0u};
        std::array<int, 2> std_tags = {-1, 0};
        pl->add_tpc(isa_tpc_fast_, td, sd, 2u * R, 24u, -1, 0u, -1, 0xf, ptd, std_tags);
        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        auto& ref = *pl;
        tpc_fast_plans_.emplace(R, std::move(pl));
        return ref;
    }

    void run_tpc_fast_slice(
        uint32_t q_off, uint32_t R_slice,
        const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_top_blocks_dev, uint64_t d_tail_meta_dev,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate, RunStats& st)
    {
        uint32_t off = 0u;
        while (off < R_slice) {
            const uint32_t chunk = std::min<uint32_t>(512u, R_slice - off);
            const uint32_t q0 = q_off + off;
            auto& pl = ensure_tpc_fast_plan(chunk);

            uint64_t tb_addr = 0ull, tm_addr = 0ull;
            if (d_top_blocks_dev != 0ull && d_tail_meta_dev != 0ull) {
                tb_addr = d_top_blocks_dev + uint64_t(q0) * kQsaBudget * sizeof(int32_t);
                tm_addr = d_tail_meta_dev  + uint64_t(q0) * 4ull * sizeof(int32_t);
            } else {
                const size_t tb_bytes = size_t(chunk) * kQsaBudget * sizeof(int32_t);
                const size_t tm_bytes = size_t(chunk) * 4u * sizeof(int32_t);
                std::array<ep4_direct::DirectRuntime::UploadSpan, 2> ups = {{
                    {top_blocks_host + size_t(q0) * kQsaBudget, tpc_tb_hbm_.addr(), tb_bytes},
                    {tail_meta_host  + size_t(q0) * 4u,         tpc_tm_hbm_.addr(), tm_bytes},
                }};
                rt_.upload_batch_sync(ups);
                tb_addr = tpc_tb_hbm_.addr();
                tm_addr = tpc_tm_hbm_.addr();
            }

            const uint64_t q_addr = cfg_.q_grouped
                ? (d_q + uint64_t(q0) * kAttnGqaGroup * kAttnD * 2ull)
                : (d_q + uint64_t(q0) * kAttnODim * 2ull);
            const uint64_t row_off = uint64_t(q0) * kAttnODim * 2ull;
            pl.patch_addr(0, q_addr);
            pl.patch_addr(1, d_k_cache);
            pl.patch_addr(2, d_v_cache);
            pl.patch_addr(3, tm_addr);
            pl.patch_addr(4, tb_addr);
            pl.patch_addr(5, skip_gate ? dummy_hbm_.addr() : (d_gate + row_off));
            pl.patch_addr(6, d_out + row_off);
            pl.patch_srf(0, (skip_gate ? 1u : 0u) | (cfg_.q_grouped ? 2u : 0u));

            const auto tw = std::chrono::steady_clock::now();
            if (!pl.is_host_code()) {
                ep4_direct::DirectPlan* p = &pl;
                rt_.flush_patches({&p, 1});
            }
            pl.run();
            st.device_wait_ms += elapsed_ms(tw);
            st.used_tpc_fast += 1u;
            st.chain_submits += 1u;
            off += chunk;
        }
    }

    void ensure_bitmap_capacity(uint32_t n_words, uint32_t max_b) {
        if (__builtin_expect(merged_bmp_.size() < n_words, 0)) {
            const size_t cap_w = std::max<size_t>(n_words, 512u);
            merged_bmp_.resize(cap_w, 0ull);
            for (int s = 0; s < 32; ++s) slice16_bmp_[s].resize(cap_w, 0ull);
            for (int t = 0; t < 8; ++t)  thr_bmp_[t].resize(cap_w, 0ull);
        }
        if (__builtin_expect(bmp_blk_to_u_.size() < max_b, 0)) {
            const size_t cap_b = std::max<size_t>(max_b, 32768u);
            bmp_blk_to_u_.resize(cap_b, 0u);
            for (int t = 0; t < 8; ++t) thr_b2u_[t].resize(cap_b, 0u);
        }
    }

    // Serial per-group helper (used inside parallel-over-groups loop; NEVER invokes nested OpenMP!)
    static uint32_t fill_slot_from_bitmap_serial(
        uint32_t Rq,
        uint32_t blks_per_tile,
        const uint64_t* __restrict bmp,
        uint32_t n_words,
        const int32_t* __restrict top_blocks,
        const int32_t* __restrict tail_meta,
        uint16_t* __restrict b2u,
        MetaSlot& slot)
    {
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_pos  = slot.h_q_pos;
        uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
        constexpr size_t kU64PerRow = kMaskWordsRow / 2u; // 32 x uint64_t = 256 B

        uint32_t U = 0u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            uint64_t bits = bmp[w];
            const uint32_t base_b = w << 6;
            while (bits != 0ull) {
                const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                const uint32_t b = base_b + tz;
                b2u[b] = uint16_t(U);
                u_ids[U] = int32_t(b);
                ++U;
                bits &= bits - 1ull;
            }
        }
        const uint32_t U_pad = std::max<uint32_t>(blks_per_tile, (U + blks_per_tile - 1u) & ~(blks_per_tile - 1u));
        for (uint32_t u = U; u < U_pad; ++u) u_ids[u] = -1;
        const size_t active_u64 = size_t(U_pad >> 6);

        const uint16_t* __restrict rb2u = b2u;
        for (uint32_t q = 0u; q < Rq; ++q) {
            const int32_t* __restrict tb = top_blocks + size_t(q) * kQsaBudget;
            const int32_t* __restrict tm = tail_meta + size_t(q) * 4u;
            const uint32_t n_sel   = uint32_t(tm[0]);
            const int32_t  t_start = tm[1];
            const uint32_t t_cnt   = uint32_t(tm[2]);
            q_pos[q] = t_start + int32_t(t_cnt) - 1;

            uint64_t* __restrict mq = mask64 + size_t(q) * kU64PerRow;
            std::memset(mq, 0, active_u64 * sizeof(uint64_t));
            if (n_sel >= 8u
                && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))
                && ((rb2u[uint32_t(tb[4])] >> 6) == (rb2u[uint32_t(tb[5])] >> 6))) {
                uint32_t cw = rb2u[uint32_t(tb[0])] >> 6;
                uint64_t acc = 0ull;
                for (uint32_t k = 0u; k < n_sel; ++k) {
                    const uint32_t u = rb2u[uint32_t(tb[k])];
                    const uint32_t w = u >> 6;
                    if (__builtin_expect(w != cw, 0)) {
                        mq[cw] |= acc;
                        cw = w;
                        acc = 0ull;
                    }
                    acc |= (1ull << (u & 63u));
                }
                mq[cw] |= acc;
            } else {
                for (uint32_t k = 0u; k < n_sel; ++k) {
                    const uint32_t u = rb2u[uint32_t(tb[k])];
                    mq[u >> 6] |= (1ull << (u & 63u));
                }
            }
            if (t_cnt > 0u) {
                const uint32_t u = rb2u[uint32_t(t_start >> 2)];
                mq[u >> 6] |= (1ull << (u & 63u));
            }
        }
        return U;
    }

    void queue_slot_upload_if_hbm(int bank, const MetaSlot& slot, uint32_t Rq, uint32_t u_pad_blks) {
        if (meta_pcie_va_ != 0ull) return;
        auto& ups = bank_uploads_[bank];
        ups.push_back({slot.h_u_blk_ids,  slot.d_u_blk_ids,  size_t(u_pad_blks) * sizeof(int32_t)});
        ups.push_back({slot.h_q_pos,      slot.d_q_pos,      size_t(Rq) * sizeof(int32_t)});
        ups.push_back({slot.h_q_blk_mask, slot.d_q_blk_mask, size_t(Rq) * kMaskWordsRow * sizeof(uint32_t)});
    }

    // Append a 1-wave group (1 or 2 plans) directly onto `bank_chains_[bank]`!
    void append_single_wave_to_bank(
        int bank, PlanFamily& fam, uint32_t Rq, uint32_t q_off, uint32_t n_tiles, int32_t max_q_pos,
        const MetaSlot& slot,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        queue_slot_upload_if_hbm(bank, slot, Rq, n_tiles * fam.blks_per_tile);
        if (n_tiles <= fam.sram_tiles) {
            auto* pl = acquire_plan(fam, bank, PlanKind::Full, n_tiles);
            patch_chunk_plan(*pl, q_off, max_q_pos,
                             slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                             d_q, d_k_cache, d_v_cache, d_gate, d_out,
                             (n_tiles == 1u), true, skip_gate);
            bank_chains_[bank].push_back(pl);
            return;
        }
        const uint32_t t2 = n_tiles - fam.sram_tiles;
        auto* p1 = acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles);
        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
        patch_chunk_plan(*p1, q_off, max_q_pos,
                         slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out,
                         false, false, skip_gate);
        patch_chunk_plan(*p2, q_off, max_q_pos,
                         slot.d_u_blk_ids + uint64_t(fam.sram_tiles * fam.blks_per_tile) * sizeof(int32_t),
                         slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out,
                         false, true, skip_gate);
        bank_chains_[bank].push_back(p1);
        bank_chains_[bank].push_back(p2);
    }

    RunStats run_prefill_impl(
        uint32_t R,
        const int32_t* top_blocks_host,
        const int32_t* tail_meta_host,
        uint64_t d_top_blocks_dev,
        uint64_t d_tail_meta_dev,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        if (R == 0u || ((R & 15u) != 0u)) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse: R must be a positive multiple of 16");
        }
        const auto t_total0 = std::chrono::steady_clock::now();
        RunStats st{};

        if (cfg_.force_rq == 1u) {
            run_tpc_fast_slice(0u, R, top_blocks_host, tail_meta_host, d_top_blocks_dev, d_tail_meta_dev,
                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, st);
            st.total_ms = elapsed_ms(t_total0);
            return st;
        }

        // 2-Bank Ping-Pong Hardware-Chained Execution State:
        //   Bank 0 owns slots [0..31] + banks[0] plans; Bank 1 owns slots [32..63] + banks[1] plans.
        //   While `inflight_bank` executes back-to-back on GPU via SM2 SOB hardware chaining,
        //   CPU builds `cur_bank` (parallel OpenMP slot fill + plan patch + async HBM-ECB PDMA)!
        bank_chains_[0].clear(); bank_chains_[1].clear();
        bank_uploads_[0].clear(); bank_uploads_[1].clear();
        reset_all_bank_cursors(0);
        reset_all_bank_cursors(1);

        bool in_flight = false;
        uint64_t prev_cr = 0ull;
        int inflight_bank = -1;
        int cur_bank = 0;
        uint32_t cur_slot_in_bank = 0u;

        auto drain_inflight = [&]() {
            if (in_flight) {
                const auto tw = std::chrono::steady_clock::now();
                rt_.wait_async(prev_cr);
                st.device_wait_ms += elapsed_ms(tw);
                in_flight = false;
                if (inflight_bank >= 0) {
                    reset_all_bank_cursors(inflight_bank);
                    inflight_bank = -1;
                }
            }
        };

        auto flush_cur_bank = [&]() {
            auto& chain = bank_chains_[cur_bank];
            if (chain.empty()) return;

            if (meta_pcie_va_ != 0ull) {
                std::atomic_thread_fence(std::memory_order_release);
            } else if (!bank_uploads_[cur_bank].empty()) {
                rt_.upload_batch_sync(bank_uploads_[cur_bank]);
                bank_uploads_[cur_bank].clear();
            }

            // Overlap THIS bank's HBM-ECB pinned PDMA patch upload with PREVIOUS bank's GPU execution!
            if (!use_host_code_) {
                rt_.flush_patches_async(chain);
            }

            // Wait for PREVIOUS bank to finish on GPU (and reset its cursors), then ensure patches landed!
            drain_inflight();
            if (!use_host_code_) {
                rt_.sync_patches();
            }

            // Submit ENTIRE bank chain in ONE single hardware-chained SCAL submission!
            prev_cr = rt_.submit_chain_async(chain);
            in_flight = true;
            inflight_bank = cur_bank;
            st.chain_submits += 1u;
            chain.clear();

            cur_bank ^= 1;
            cur_slot_in_bank = 0u;
        };

        auto record_group = [&](uint32_t Rq, uint32_t U, uint32_t n_tiles) {
            if      (Rq == 512u) st.groups_r512      += 1u;
            else if (Rq == 256u) st.groups_r256      += 1u;
            else if (Rq == 128u) st.groups_r128      += 1u;
            else if (Rq == 64u)  st.groups_r64       += 1u;
            else if (Rq == 32u)  st.groups_r32_split += 1u;
            else if (Rq == 16u)  st.groups_r16       += 1u;
            st.total_u_blocks  += U;
            st.total_mme_tiles += n_tiles;
            if (U > st.max_u_blocks) st.max_u_blocks = U;
        };

        auto append_wave_plans = [&](
            int bank, PlanFamily& fam, uint32_t Rq, uint32_t gq_off, int32_t max_qp,
            uint32_t total_tiles, uint32_t n_waves, const MetaSlot* wave_slots)
        {
            const uint32_t bpt = fam.blks_per_tile;
            const uint32_t wt  = fam.wave_tiles;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                const uint32_t tile_start = w * wt;
                const uint32_t wave_tiles = std::min<uint32_t>(wt, total_tiles - tile_start);
                const bool is_first_wave = (w == 0u);
                const bool is_last_wave  = (w + 1u == n_waves);
                const MetaSlot& slot = wave_slots[w];

                queue_slot_upload_if_hbm(bank, slot, Rq, wave_tiles * bpt);
                if (n_waves == 1u) {
                    append_single_wave_to_bank(bank, fam, Rq, gq_off, wave_tiles, max_qp, slot,
                                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                } else if (!fam.two_half_wave) {
                    if (is_first_wave) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    } else if (!is_last_wave) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    } else {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    }
                } else {
                    const uint64_t hi_id_off = uint64_t(fam.sram_tiles * bpt) * sizeof(int32_t);
                    if (is_first_wave) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::MidHi, fam.sram_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, gq_off, max_qp, slot.d_u_blk_ids + hi_id_off, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1);
                        bank_chains_[bank].push_back(p2);
                    } else if (!is_last_wave) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::MidHi, fam.sram_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, gq_off, max_qp, slot.d_u_blk_ids + hi_id_off, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1);
                        bank_chains_[bank].push_back(p2);
                    } else if (wave_tiles <= fam.sram_tiles) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    } else {
                        const uint32_t t2 = wave_tiles - fam.sram_tiles;
                        auto* p1 = acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
                        patch_chunk_plan(*p1, gq_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, gq_off, max_qp, slot.d_u_blk_ids + hi_id_off, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1);
                        bank_chains_[bank].push_back(p2);
                    }
                }
            }
        };

        auto run_window_bitmap = [&](uint32_t q_off, uint32_t win_r) {
            const auto tc0 = std::chrono::steady_clock::now();
            const uint32_t n_s16 = win_r >> 4; // 1..32

            uint32_t max_blk = 0u;
            for (uint32_t q = 0u; q < win_r; ++q) {
                const uint32_t b = uint32_t(tail_meta_host[size_t(q_off + q) * 4u + 1u] >> 2);
                if (b > max_blk) max_blk = b;
            }
            const uint32_t n_words = (max_blk + 64u) >> 6;
            ensure_bitmap_capacity(n_words, max_blk + 64u);

            const int32_t* __restrict tb_base = top_blocks_host + size_t(q_off) * kQsaBudget;
            const int32_t* __restrict tm_base = tail_meta_host  + size_t(q_off) * 4u;
            std::array<int32_t, 32> max_qp16{};

#ifdef _OPENMP
            // CONSTANT num_threads(omp_threads_) across ALL parallel regions -> ZERO libgomp team resizes!
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
            for (int s = 0; s < int(n_s16); ++s) {
                uint64_t* __restrict lbmp = slice16_bmp_[s].data();
                std::memset(lbmp, 0, size_t(n_words) * sizeof(uint64_t));
                int32_t mq = -1;
                const uint32_t q0 = uint32_t(s) << 4;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t q = q0 + i;
                    const int32_t* __restrict tb = tb_base + size_t(q) * kQsaBudget;
                    const int32_t* __restrict tm = tm_base + size_t(q) * 4u;
                    const uint32_t n_sel   = uint32_t(tm[0]);
                    const int32_t  t_start = tm[1];
                    const uint32_t t_cnt   = uint32_t(tm[2]);
                    const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
                    if (qp > mq) mq = qp;
                    if (n_sel >= 8u
                        && ((uint32_t(tb[0]) >> 6) == (uint32_t(tb[1]) >> 6))
                        && ((uint32_t(tb[4]) >> 6) == (uint32_t(tb[5]) >> 6))) {
                        uint32_t cw = uint32_t(tb[0]) >> 6;
                        uint64_t acc = 0ull;
                        for (uint32_t k = 0u; k < n_sel; ++k) {
                            const uint32_t b = uint32_t(tb[k]);
                            const uint32_t w = b >> 6;
                            if (__builtin_expect(w != cw, 0)) { lbmp[cw] |= acc; cw = w; acc = 0ull; }
                            acc |= (1ull << (b & 63u));
                        }
                        lbmp[cw] |= acc;
                    } else {
                        for (uint32_t k = 0u; k < n_sel; ++k) {
                            const uint32_t b = uint32_t(tb[k]);
                            lbmp[b >> 6] |= (1ull << (b & 63u));
                        }
                    }
                    if (t_cnt > 0u) {
                        const uint32_t b = uint32_t(t_start >> 2);
                        lbmp[b >> 6] |= (1ull << (b & 63u));
                    }
                }
                max_qp16[s] = mq;
            }

            std::array<uint32_t, 32> u16{};
            std::array<uint32_t, 16> u32{};
            std::array<uint32_t, 8>  u64{};
            std::array<uint32_t, 4>  u128{};
            std::array<uint32_t, 2>  u256{};
            uint32_t u512 = 0u;

            for (uint32_t w = 0u; w < n_words; ++w) {
                uint64_t b512 = 0ull;
                for (uint32_t g256 = 0u; g256 < ((n_s16 + 15u) >> 4); ++g256) {
                    uint64_t b256 = 0ull;
                    const uint32_t d128_lo = g256 * 2u;
                    const uint32_t d128_hi = std::min<uint32_t>(d128_lo + 2u, (n_s16 + 7u) >> 3);
                    for (uint32_t g128 = d128_lo; g128 < d128_hi; ++g128) {
                        uint64_t b128 = 0ull;
                        const uint32_t d64_lo = g128 * 2u;
                        const uint32_t d64_hi = std::min<uint32_t>(d64_lo + 2u, (n_s16 + 3u) >> 2);
                        for (uint32_t g64 = d64_lo; g64 < d64_hi; ++g64) {
                            const uint32_t s0 = g64 * 4u;
                            const uint64_t a0 = (s0 + 0u < n_s16) ? slice16_bmp_[s0 + 0u][w] : 0ull;
                            const uint64_t a1 = (s0 + 1u < n_s16) ? slice16_bmp_[s0 + 1u][w] : 0ull;
                            const uint64_t a2 = (s0 + 2u < n_s16) ? slice16_bmp_[s0 + 2u][w] : 0ull;
                            const uint64_t a3 = (s0 + 3u < n_s16) ? slice16_bmp_[s0 + 3u][w] : 0ull;
                            if (s0 + 0u < n_s16) u16[s0 + 0u] += uint32_t(__builtin_popcountll(a0));
                            if (s0 + 1u < n_s16) u16[s0 + 1u] += uint32_t(__builtin_popcountll(a1));
                            if (s0 + 2u < n_s16) u16[s0 + 2u] += uint32_t(__builtin_popcountll(a2));
                            if (s0 + 3u < n_s16) u16[s0 + 3u] += uint32_t(__builtin_popcountll(a3));
                            const uint64_t p0 = a0 | a1;
                            const uint64_t p1 = a2 | a3;
                            if (g64 * 2u + 0u < (n_s16 >> 1)) u32[g64 * 2u + 0u] += uint32_t(__builtin_popcountll(p0));
                            if (g64 * 2u + 1u < (n_s16 >> 1)) u32[g64 * 2u + 1u] += uint32_t(__builtin_popcountll(p1));
                            const uint64_t q64 = p0 | p1;
                            if (g64 < (n_s16 >> 2)) u64[g64] += uint32_t(__builtin_popcountll(q64));
                            b128 |= q64;
                        }
                        if (g128 < (n_s16 >> 3)) u128[g128] += uint32_t(__builtin_popcountll(b128));
                        b256 |= b128;
                    }
                    if (g256 < (n_s16 >> 4)) u256[g256] += uint32_t(__builtin_popcountll(b256));
                    b512 |= b256;
                }
                if (win_r == 512u) {
                    merged_bmp_[w] = b512;
                    u512 += uint32_t(__builtin_popcountll(b512));
                }
            }

            const double p1_ms = elapsed_ms(tc0);
            st.cpu_union_ms += p1_ms;
            if (!in_flight) st.cpu_exposed_ms += p1_ms;

            // Hardware-chained + HBM-ECB calibrated cost model
            auto group_cost = [](uint32_t u, uint32_t bpt, uint32_t sram_t, double us_per_tile,
                                 double us_per_blk_gath, double base_us, double wave_us) -> double {
                const uint32_t nt = std::max<uint32_t>(1u, (u + bpt - 1u) / bpt);
                const uint32_t nw = (nt * bpt + kMaxWaveBlocks - 1u) / kMaxWaveBlocks;
                const uint32_t chunks = (nt + sram_t - 1u) / sram_t;
                return base_us + double(nt) * us_per_tile + double(u) * us_per_blk_gath
                       + double(chunks - 1u) * 6.0 + double(nw - 1u) * wave_us;
            };

            uint32_t win_rq = 16u;
            double best_est = 1e18;

            if (cfg_.force_rq != 0u) {
                win_rq = cfg_.force_rq;
                if (win_rq > win_r) win_rq = win_r;
                if (win_rq > cfg_.max_rq) win_rq = cfg_.max_rq;
            } else {
                if ((win_r & 15u) == 0u) {
                    double e16 = 0.0;
                    for (uint32_t i = 0u; i < n_s16; ++i) e16 += group_cost(u16[i], 512u, 4u, 15.0, 0.010, 14.0, 12.0);
                    if (e16 < best_est) { best_est = e16; win_rq = 16u; }
                }
                if ((win_r & 31u) == 0u) {
                    double e32 = 0.0;
                    for (uint32_t i = 0u; i < (n_s16 >> 1); ++i) e32 += group_cost(u32[i], 512u, 4u, 22.0, 0.014, 16.0, 14.0);
                    if (e32 < best_est) { best_est = e32; win_rq = 32u; }
                }
                if ((win_r & 63u) == 0u && cfg_.max_rq >= 64u) {
                    double e64 = 0.0;
                    for (uint32_t i = 0u; i < (n_s16 >> 2); ++i) e64 += group_cost(u64[i], 256u, 8u, 25.5, 0.014, 24.0, 18.0);
                    if (e64 < best_est) { best_est = e64; win_rq = 64u; }
                }
                if ((win_r & 127u) == 0u && cfg_.max_rq >= 128u) {
                    double e128 = 0.0;
                    for (uint32_t i = 0u; i < (n_s16 >> 3); ++i) e128 += group_cost(u128[i], 128u, 16u, 28.0, 0.014, 48.0, 22.0);
                    if (e128 < best_est) { best_est = e128; win_rq = 128u; }
                }
                if ((win_r & 255u) == 0u && cfg_.max_rq >= 256u) {
                    double e256 = 0.0;
                    for (uint32_t i = 0u; i < (n_s16 >> 4); ++i) e256 += group_cost(u256[i], 64u, 16u, 38.5, 0.014, 60.0, 28.0);
                    if (e256 < best_est) { best_est = e256; win_rq = 256u; }
                }
                if (win_r == 512u && cfg_.max_rq >= 512u) {
                    const double e512 = group_cost(u512, 64u, 16u, 82.0, 0.014, 100.0, 35.0);
                    if (e512 <= best_est * 1.02) { best_est = e512; win_rq = 512u; }
                }
                const double tpc_items_per_core = double((2u * win_r + 23u) / 24u);
                const double est_tpc_fast = tpc_items_per_core * 145.0 + 80.0;
                if (est_tpc_fast < best_est) {
                    flush_cur_bank();
                    drain_inflight();
                    run_tpc_fast_slice(q_off, win_r, top_blocks_host, tail_meta_host,
                                       d_top_blocks_dev, d_tail_meta_dev,
                                       d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, st);
                    return;
                }
            }

            const uint32_t slices_per_grp = win_rq >> 4;
            const uint32_t rq_shift = log2_u32(win_rq);
            const uint32_t n_grps = win_r / win_rq;
            PlanFamily& fam = family_for(win_rq);
            const uint32_t bpt = fam.blks_per_tile;
            const uint32_t wt  = fam.wave_tiles;

            // Gather per-group U, n_waves, and max_qp
            std::array<uint32_t, 32> grp_u{};
            std::array<uint32_t, 32> grp_tiles{};
            std::array<uint32_t, 32> grp_waves{};
            std::array<int32_t, 32>  grp_max_qp{};
            for (uint32_t g = 0u; g < n_grps; ++g) {
                const uint32_t s_lo = g * slices_per_grp;
                int32_t mq = -1;
                for (uint32_t ds = 0u; ds < slices_per_grp; ++ds) {
                    if (max_qp16[s_lo + ds] > mq) mq = max_qp16[s_lo + ds];
                }
                grp_max_qp[g] = mq;
                uint32_t gu = 0u;
                if      (win_rq == 512u) gu = u512;
                else if (win_rq == 256u) gu = u256[g];
                else if (win_rq == 128u) gu = u128[g];
                else if (win_rq == 64u)  gu = u64[g];
                else if (win_rq == 32u)  gu = u32[g];
                else                     gu = u16[g];
                grp_u[g] = gu;
                const uint32_t nt = std::max<uint32_t>(1u, (gu + bpt - 1u) / bpt);
                grp_tiles[g] = nt;
                grp_waves[g] = (nt + wt - 1u) / wt;
            }

            // Unified 2-bank hardware-chained parallel batch builder (handles BOTH 1-wave AND multi-wave!):
            //   - Batch 0 launches first ~25% of groups quickly so GPU starts immediately;
            //   - Subsequent batches fill remaining groups in parallel (100% overlapped with GPU + async PDMA!).
            //   - Uses CONSTANT num_threads(omp_threads_) and ZERO nested OpenMP!
            constexpr size_t kU64PerRow = kMaskWordsRow / 2u; // 32
            const uint32_t first_target = (n_grps >= 2u)
                ? std::max<uint32_t>(1u, std::min<uint32_t>(8u, n_grps / 4u))
                : 1u;

            uint32_t g_cur = 0u;
            bool is_first_batch = true;
            while (g_cur < n_grps) {
                const uint32_t max_g_end = is_first_batch ? std::min<uint32_t>(n_grps, g_cur + first_target) : n_grps;
                is_first_batch = false;

                // Pack as many consecutive groups as fit within kSlotsPerBank slots in cur_bank
                if (cur_slot_in_bank + grp_waves[g_cur] > kSlotsPerBank) {
                    flush_cur_bank();
                }
                uint32_t g_lo = g_cur;
                uint32_t g_hi = g_lo;
                uint32_t batch_slots = 0u;
                bool batch_has_mw = false;
                while (g_hi < max_g_end) {
                    const uint32_t nw = grp_waves[g_hi];
                    if (batch_slots > 0u && cur_slot_in_bank + batch_slots + nw > kSlotsPerBank) break;
                    batch_slots += nw;
                    if (nw > 1u) batch_has_mw = true;
                    ++g_hi;
                }
                g_cur = g_hi;
                const uint32_t cnt = g_hi - g_lo;
                const uint32_t slot_base = uint32_t(cur_bank) * kSlotsPerBank + cur_slot_in_bank;
                cur_slot_in_bank += batch_slots;

                std::array<uint32_t, 32> grp_slot_off{};
                {
                    uint32_t acc_s = slot_base;
                    for (uint32_t bi = 0u; bi < cnt; ++bi) {
                        grp_slot_off[bi] = acc_s;
                        acc_s += grp_waves[g_lo + bi];
                    }
                }

                const auto tcb = std::chrono::steady_clock::now();
                std::array<uint32_t, 32> out_u{};
                std::array<size_t, 32>   out_active_u64{};

                if (!batch_has_mw) {
                    // FAST PATH: all groups in batch fit in 1 wave (U <= 2048)!
                    if (cnt >= uint32_t(omp_threads_) && omp_threads_ > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_)
#endif
                        for (int bi = 0; bi < int(cnt); ++bi) {
#ifdef _OPENMP
                            const int tid = omp_get_thread_num();
#else
                            const int tid = 0;
#endif
                            const uint32_t g = g_lo + uint32_t(bi);
                            const uint32_t s_lo = g * slices_per_grp;
                            const uint32_t gq_off = q_off + g * win_rq;
                            const uint64_t* gbmp = nullptr;
                            if (win_rq == 16u) {
                                gbmp = slice16_bmp_[s_lo].data();
                            } else {
                                uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t v = slice16_bmp_[s_lo][w];
                                    for (uint32_t ds = 1u; ds < slices_per_grp; ++ds) v |= slice16_bmp_[s_lo + ds][w];
                                    dst_b[w] = v;
                                }
                                gbmp = dst_b;
                            }
                            out_u[bi] = fill_slot_from_bitmap_serial(
                                win_rq, bpt, gbmp, n_words,
                                top_blocks_host + size_t(gq_off) * kQsaBudget,
                                tail_meta_host  + size_t(gq_off) * 4u,
                                thr_b2u_[tid].data(),
                                slots_[grp_slot_off[bi]]);
                        }
                    } else {
                        // cnt < omp_threads_ (1..7): ONE flat parallel region, ALL omp_threads_ split cnt*win_rq rows!
#ifdef _OPENMP
#pragma omp parallel num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                        {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                            for (int bi = 0; bi < int(cnt); ++bi) {
                                const uint32_t g = g_lo + uint32_t(bi);
                                const uint32_t s_lo = g * slices_per_grp;
                                const uint64_t* gbmp = nullptr;
                                if (win_rq == 512u && win_r == 512u) {
                                    gbmp = merged_bmp_.data();
                                } else if (win_rq == 16u) {
                                    gbmp = slice16_bmp_[s_lo].data();
                                } else {
                                    uint64_t* __restrict dst_b = thr_bmp_[bi].data();
                                    for (uint32_t w = 0u; w < n_words; ++w) {
                                        uint64_t v = slice16_bmp_[s_lo][w];
                                        for (uint32_t ds = 1u; ds < slices_per_grp; ++ds) v |= slice16_bmp_[s_lo + ds][w];
                                        dst_b[w] = v;
                                    }
                                    gbmp = dst_b;
                                }
                                uint16_t* __restrict b2u   = thr_b2u_[bi].data();
                                int32_t*  __restrict u_ids = slots_[grp_slot_off[bi]].h_u_blk_ids;
                                uint32_t U = 0u;
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t bits = gbmp[w];
                                    const uint32_t base_b = w << 6;
                                    while (bits != 0ull) {
                                        const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                                        const uint32_t b = base_b + tz;
                                        b2u[b] = uint16_t(U);
                                        u_ids[U] = int32_t(b);
                                        ++U;
                                        bits &= bits - 1ull;
                                    }
                                }
                                const uint32_t U_pad = std::max<uint32_t>(bpt, (U + bpt - 1u) & ~(bpt - 1u));
                                for (uint32_t u = U; u < U_pad; ++u) u_ids[u] = -1;
                                out_u[bi] = U;
                                out_active_u64[bi] = size_t(U_pad >> 6);
                            }

                            const int total_q = int(cnt * win_rq);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                            for (int flat_q = 0; flat_q < total_q; ++flat_q) {
                                const uint32_t bi = uint32_t(flat_q) >> rq_shift;
                                const uint32_t q  = uint32_t(flat_q) & (win_rq - 1u);
                                const uint32_t gq = q_off + (g_lo + bi) * win_rq + q;
                                const int32_t*  __restrict tb   = top_blocks_host + size_t(gq) * kQsaBudget;
                                const int32_t*  __restrict tm   = tail_meta_host  + size_t(gq) * 4u;
                                const uint16_t* __restrict rb2u = thr_b2u_[bi].data();
                                MetaSlot& slot = slots_[grp_slot_off[bi]];

                                const uint32_t n_sel   = uint32_t(tm[0]);
                                const int32_t  t_start = tm[1];
                                const uint32_t t_cnt   = uint32_t(tm[2]);
                                slot.h_q_pos[q] = t_start + int32_t(t_cnt) - 1;

                                uint64_t* __restrict mq = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                std::memset(mq, 0, out_active_u64[bi] * sizeof(uint64_t));
                                if (n_sel >= 8u
                                    && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))
                                    && ((rb2u[uint32_t(tb[4])] >> 6) == (rb2u[uint32_t(tb[5])] >> 6))) {
                                    uint32_t cw = rb2u[uint32_t(tb[0])] >> 6;
                                    uint64_t acc = 0ull;
                                    for (uint32_t k = 0u; k < n_sel; ++k) {
                                        const uint32_t u = rb2u[uint32_t(tb[k])];
                                        const uint32_t w = u >> 6;
                                        if (__builtin_expect(w != cw, 0)) {
                                            mq[cw] |= acc;
                                            cw = w;
                                            acc = 0ull;
                                        }
                                        acc |= (1ull << (u & 63u));
                                    }
                                    mq[cw] |= acc;
                                } else {
                                    for (uint32_t k = 0u; k < n_sel; ++k) {
                                        const uint32_t u = rb2u[uint32_t(tb[k])];
                                        mq[u >> 6] |= (1ull << (u & 63u));
                                    }
                                }
                                if (t_cnt > 0u) {
                                    const uint32_t u = rb2u[uint32_t(t_start >> 2)];
                                    mq[u >> 6] |= (1ull << (u & 63u));
                                }
                            }
                        }
                    }
                } else {
                    // MULTI-WAVE PARALLEL PATH (single-pass w = u >> 11 scatter, unconditional q_pos per wave!):
                    if (cnt >= uint32_t(omp_threads_) && omp_threads_ > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_)
#endif
                        for (int bi = 0; bi < int(cnt); ++bi) {
#ifdef _OPENMP
                            const int tid = omp_get_thread_num();
#else
                            const int tid = 0;
#endif
                            const uint32_t g = g_lo + uint32_t(bi);
                            const uint32_t s_lo = g * slices_per_grp;
                            const uint32_t gq_off = q_off + g * win_rq;
                            const uint64_t* gbmp = nullptr;
                            if (win_rq == 16u) {
                                gbmp = slice16_bmp_[s_lo].data();
                            } else {
                                uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t v = slice16_bmp_[s_lo][w];
                                    for (uint32_t ds = 1u; ds < slices_per_grp; ++ds) v |= slice16_bmp_[s_lo + ds][w];
                                    dst_b[w] = v;
                                }
                                gbmp = dst_b;
                            }
                            const uint32_t nw = grp_waves[g];
                            const uint32_t tot_t = grp_tiles[g];
                            if (nw == 1u) {
                                out_u[bi] = fill_slot_from_bitmap_serial(
                                    win_rq, bpt, gbmp, n_words,
                                    top_blocks_host + size_t(gq_off) * kQsaBudget,
                                    tail_meta_host  + size_t(gq_off) * 4u,
                                    thr_b2u_[tid].data(),
                                    slots_[grp_slot_off[bi]]);
                            } else {
                                auto& ids = thr_mw_ids_[tid];
                                ids.clear();
                                uint16_t* __restrict b2u = thr_b2u_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t bits = gbmp[w];
                                    const uint32_t base_b = w << 6;
                                    while (bits != 0ull) {
                                        const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                                        const uint32_t b = base_b + tz;
                                        b2u[b] = uint16_t(ids.size());
                                        ids.push_back(int32_t(b));
                                        bits &= bits - 1ull;
                                    }
                                }
                                const uint32_t U = uint32_t(ids.size());
                                out_u[bi] = U;
                                ids.resize(size_t(tot_t) * bpt, -1);

                                std::array<uint64_t*, kSlotsPerBank> w_m64{};
                                std::array<int32_t*,  kSlotsPerBank> w_qp{};
                                std::array<size_t,    kSlotsPerBank> w_u64{};
                                for (uint32_t wv = 0u; wv < nw; ++wv) {
                                    const uint32_t wt_cur = std::min<uint32_t>(wt, tot_t - wv * wt);
                                    MetaSlot& sl = slots_[grp_slot_off[bi] + wv];
                                    std::memcpy(sl.h_u_blk_ids, ids.data() + size_t(wv * wt) * bpt,
                                                size_t(wt_cur) * bpt * sizeof(int32_t));
                                    w_m64[wv] = reinterpret_cast<uint64_t*>(sl.h_q_blk_mask);
                                    w_qp[wv]  = sl.h_q_pos;
                                    w_u64[wv] = size_t(wt_cur * (bpt >> 6));
                                }
                                const uint16_t* __restrict rb2u = b2u;
                                for (uint32_t q = 0u; q < win_rq; ++q) {
                                    const int32_t* __restrict tb = top_blocks_host + size_t(gq_off + q) * kQsaBudget;
                                    const int32_t* __restrict tm = tail_meta_host  + size_t(gq_off + q) * 4u;
                                    const uint32_t n_sel   = uint32_t(tm[0]);
                                    const int32_t  t_start = tm[1];
                                    const uint32_t t_cnt   = uint32_t(tm[2]);
                                    const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
                                    for (uint32_t wv = 0u; wv < nw; ++wv) {
                                        w_qp[wv][q] = qp;
                                        std::memset(w_m64[wv] + size_t(q) * kU64PerRow, 0, w_u64[wv] * sizeof(uint64_t));
                                    }
                                    for (uint32_t k = 0u; k < n_sel; ++k) {
                                        const uint32_t u = rb2u[uint32_t(tb[k])];
                                        const uint32_t wv = u >> 11;
                                        const uint32_t lu = u & 2047u;
                                        w_m64[wv][size_t(q) * kU64PerRow + (lu >> 6)] |= (1ull << (lu & 63u));
                                    }
                                    if (t_cnt > 0u) {
                                        const uint32_t u = rb2u[uint32_t(t_start >> 2)];
                                        const uint32_t wv = u >> 11;
                                        const uint32_t lu = u & 2047u;
                                        w_m64[wv][size_t(q) * kU64PerRow + (lu >> 6)] |= (1ull << (lu & 63u));
                                    }
                                }
                            }
                        }
                    } else {
                        // cnt < omp_threads_ (1..7): ONE flat parallel region across all cnt*win_rq rows!
                        std::array<std::array<size_t, kSlotsPerBank>, 8> grp_w_u64{};
#ifdef _OPENMP
#pragma omp parallel num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                        {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                            for (int bi = 0; bi < int(cnt); ++bi) {
                                const uint32_t g = g_lo + uint32_t(bi);
                                const uint32_t s_lo = g * slices_per_grp;
                                const uint64_t* gbmp = nullptr;
                                if (win_rq == 512u && win_r == 512u) {
                                    gbmp = merged_bmp_.data();
                                } else if (win_rq == 16u) {
                                    gbmp = slice16_bmp_[s_lo].data();
                                } else {
                                    uint64_t* __restrict dst_b = thr_bmp_[bi].data();
                                    for (uint32_t w = 0u; w < n_words; ++w) {
                                        uint64_t v = slice16_bmp_[s_lo][w];
                                        for (uint32_t ds = 1u; ds < slices_per_grp; ++ds) v |= slice16_bmp_[s_lo + ds][w];
                                        dst_b[w] = v;
                                    }
                                    gbmp = dst_b;
                                }
                                auto& ids = thr_mw_ids_[bi];
                                ids.clear();
                                uint16_t* __restrict b2u = thr_b2u_[bi].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t bits = gbmp[w];
                                    const uint32_t base_b = w << 6;
                                    while (bits != 0ull) {
                                        const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                                        const uint32_t b = base_b + tz;
                                        b2u[b] = uint16_t(ids.size());
                                        ids.push_back(int32_t(b));
                                        bits &= bits - 1ull;
                                    }
                                }
                                const uint32_t U = uint32_t(ids.size());
                                out_u[bi] = U;
                                const uint32_t tot_t = grp_tiles[g];
                                const uint32_t nw = grp_waves[g];
                                ids.resize(size_t(tot_t) * bpt, -1);
                                for (uint32_t wv = 0u; wv < nw; ++wv) {
                                    const uint32_t wt_cur = std::min<uint32_t>(wt, tot_t - wv * wt);
                                    MetaSlot& sl = slots_[grp_slot_off[bi] + wv];
                                    std::memcpy(sl.h_u_blk_ids, ids.data() + size_t(wv * wt) * bpt,
                                                size_t(wt_cur) * bpt * sizeof(int32_t));
                                    grp_w_u64[bi][wv] = size_t(wt_cur * (bpt >> 6));
                                }
                            }

                            const int total_q = int(cnt * win_rq);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                            for (int flat_q = 0; flat_q < total_q; ++flat_q) {
                                const uint32_t bi = uint32_t(flat_q) >> rq_shift;
                                const uint32_t q  = uint32_t(flat_q) & (win_rq - 1u);
                                const uint32_t g  = g_lo + bi;
                                const uint32_t gq = q_off + g * win_rq + q;
                                const uint32_t nw = grp_waves[g];
                                const uint32_t s0 = grp_slot_off[bi];
                                const int32_t*  __restrict tb   = top_blocks_host + size_t(gq) * kQsaBudget;
                                const int32_t*  __restrict tm   = tail_meta_host  + size_t(gq) * 4u;
                                const uint16_t* __restrict rb2u = thr_b2u_[bi].data();

                                const uint32_t n_sel   = uint32_t(tm[0]);
                                const int32_t  t_start = tm[1];
                                const uint32_t t_cnt   = uint32_t(tm[2]);
                                const int32_t  qp      = t_start + int32_t(t_cnt) - 1;

                                for (uint32_t wv = 0u; wv < nw; ++wv) {
                                    MetaSlot& sl = slots_[s0 + wv];
                                    sl.h_q_pos[q] = qp;
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(sl.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    std::memset(mq, 0, grp_w_u64[bi][wv] * sizeof(uint64_t));
                                }
                                for (uint32_t k = 0u; k < n_sel; ++k) {
                                    const uint32_t u  = rb2u[uint32_t(tb[k])];
                                    const uint32_t wv = u >> 11;
                                    const uint32_t lu = u & 2047u;
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(slots_[s0 + wv].h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    mq[lu >> 6] |= (1ull << (lu & 63u));
                                }
                                if (t_cnt > 0u) {
                                    const uint32_t u  = rb2u[uint32_t(t_start >> 2)];
                                    const uint32_t wv = u >> 11;
                                    const uint32_t lu = u & 2047u;
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(slots_[s0 + wv].h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    mq[lu >> 6] |= (1ull << (lu & 63u));
                                }
                            }
                        }
                    }
                }

                const double cb_ms = elapsed_ms(tcb);
                st.cpu_union_ms += cb_ms;
                if (!in_flight) st.cpu_exposed_ms += cb_ms;

                for (uint32_t bi = 0u; bi < cnt; ++bi) {
                    const uint32_t g = g_lo + bi;
                    const uint32_t gq_off = q_off + g * win_rq;
                    const uint32_t U = out_u[bi];
                    const uint32_t tot_t = grp_tiles[g];
                    const uint32_t nw = grp_waves[g];
                    record_group(win_rq, U, tot_t);
                    if (nw > 1u) st.multi_wave_count += 1u;
                    append_wave_plans(cur_bank, fam, win_rq, gq_off, grp_max_qp[g],
                                      tot_t, nw, &slots_[grp_slot_off[bi]]);
                }
                // Launch this bank immediately so the next batch overlaps 100% with GPU execution!
                flush_cur_bank();
            }
        };

        uint32_t q_off = 0u;
        while (q_off < R) {
            const uint32_t win = std::min<uint32_t>(512u, R - q_off);
            run_window_bitmap(q_off, win);
            q_off += win;
        }

        flush_cur_bank();
        drain_inflight();
        st.total_ms = elapsed_ms(t_total0);
        return st;
    }

    std::unique_ptr<ep4_direct::DirectPlan> build_one_chunk_plan(
        uint32_t Rq,
        uint32_t n_tiles,
        uint32_t q_mode,
        bool is_first_chunk,
        bool is_last_chunk,
        bool mask_hi16,
        const SramLayout& lay,
        const ep4_direct::MmeTemplate& m_qk,
        const ep4_direct::MmeTemplate& m_pv,
        bool host_code)
    {
        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        pl->set_host_code(host_code);

        const uint32_t Ck = lay.ck;
        const uint32_t bpt = Ck >> 2;
        const uint32_t tile_shift = log2_u32(bpt);
        const uint32_t rows = kAttnGqaGroup * Rq;
        const uint32_t tpc_grid_sm = 4u * Rq;
        const uint64_t tile_bytes = 2ull * uint64_t(Ck) * kAttnD * 2ull;
        const bool same_mme_mask = (m_qk.engine_mask == m_pv.engine_mask);
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;

        // Stage 0: 24-TPC gather -> signals sob 0 (+24)
        {
            ep4_direct::DirectTpcTensor t_qin = cfg_.q_grouped
                ? t4(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, cfg_.grouped_q_r, kAttnHkv)
                : t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnHq, Rq);
            std::array<ep4_direct::DirectTpcTensor, 12> tg = {
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, cfg_.kv_cap, kAttnHkv),
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, cfg_.kv_cap, kAttnHkv),
                t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  n_tiles * bpt),
                t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  Rq),
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                t_qin,
                t4(lay.s_k_gath,      ep4_direct::DType::BF16, kAttnD, Ck, kAttnHkv, n_tiles),
                t4(lay.s_v_gath,      ep4_direct::DType::BF16, kAttnD, Ck, kAttnHkv, n_tiles),
                t2(lay.s_tok_pos,     ep4_direct::DType::I32,  Ck, n_tiles),
                t4(lay.s_q_slice,     ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, Rq, kAttnHkv),
                t1(lay.s_q_pos,       ep4_direct::DType::I32,  Rq),
                t2(lay.s_q_blk_mask,  ep4_direct::DType::I32,  kMaskWordsRow, Rq),
            };
            std::array<int, 12> ptg = {0, 1, 2, 3, 4, 5, -1, -1, -1, -1, -1, -1};
            const uint32_t cfg_word = (q_mode & 0xffu) | ((n_tiles & 0xffu) << 8) | ((tile_shift & 0xfu) << 16);
            std::array<uint32_t, 4> sg = {Rq, 0u, cfg_word, 0u};
            std::array<int, 4> stg = {-1, 0, -1, 1};
            pl->add_tpc(isa_gather_, tg, sg, n_tiles * bpt, 24u, -1, 0u, 0, 0xf, ptg, stg);
        }

        auto emit_fused_step = [&](
            uint32_t sm_tile, uint32_t sm_buf, uint32_t pv_buf,
            bool do_pv, bool is_pv_first, bool do_sm, bool is_sm_first, bool is_pv_final,
            int wait_sob, uint32_t wait_target, int sig_sob)
        {
            std::array<ep4_direct::DirectTpcTensor, 13> tf = {
                t3(lay.s_s[sm_buf],      ep4_direct::DType::F32,  Ck, rows, kAttnHkv),
                t1(lay.s_q_pos,          ep4_direct::DType::I32,  Rq),
                t2(lay.s_tok_pos,        ep4_direct::DType::I32,  Ck, n_tiles),
                t2(lay.s_q_blk_mask,     ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                t3(lay.s_pv[pv_buf],     ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                t3(lay.s_alpha[pv_buf],  ep4_direct::DType::F32,  1u, rows, kAttnHkv),
                t2(dummy_hbm_.addr(),    ep4_direct::DType::BF16, kAttnODim, Rq),
                t3(lay.s_p[sm_buf],      ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
                t3(lay.s_m,              ep4_direct::DType::F32,  1u, rows, kAttnHkv),
                t3(lay.s_l,              ep4_direct::DType::F32,  1u, rows, kAttnHkv),
                t3(lay.s_alpha[sm_buf],  ep4_direct::DType::F32,  1u, rows, kAttnHkv),
                t3(lay.s_oacc,           ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                t2(dummy_hbm_.addr(),    ep4_direct::DType::BF16, kAttnODim, Rq),
            };
            std::array<int, 13> ptf = {
                -1, -1, -1, -1, -1, -1, is_pv_final ? 6 : -1,
                -1, -1, -1, -1, -1, is_pv_final ? 7 : -1
            };
            const uint32_t fl = (is_sm_first ? 1u : 0u)
                              | (mask_hi16   ? 2u : 0u)
                              | (do_pv       ? 4u : 0u)
                              | (is_pv_first ? 8u : 0u)
                              | (do_sm       ? 16u : 0u)
                              | (is_pv_final ? 32u : 0u);
            std::array<uint32_t, 3> sf = {scale_u32_, sm_tile, fl};
            std::array<int, 3> stf = {-1, -1, is_pv_final ? 2 : -1};
            pl->add_tpc(isa_fused_step_, tf, sf, tpc_grid_sm, 24u, wait_sob, wait_target, sig_sob, 0xf, ptf, stf);
        };

        if (n_tiles == 1u) {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_s[0], 0ull, 0, 24u, 1);
            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sc_qk, 2);
            pl->add_mme(m_pv, lay.s_p[0], lay.s_v_gath, lay.s_pv[0], 0ull, 2, 24u, 3);
            emit_fused_step(0u, 0u, 0u, true, is_first_chunk, false, false, is_last_chunk, 3, sc_pv, -1);
            pl->prepare();
            if (!pl->is_host_code()) pl->pin_shadow();
            return pl;
        }

        if (lay.double_buf) {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_s[0], 0ull, 0, 24u, 1);

            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sc_qk, 2);
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + tile_bytes, lay.s_s[1], 0ull, 1, sc_qk, 2);

            uint32_t prev_target = 24u + sc_qk;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t cur  = t & 1u;
                const uint32_t prev = (t - 1u) & 1u;
                const int prev_sob = int(t + 1u);
                const int cur_sob  = int(t + 2u);

                const bool do_pv = (t >= 2u);
                const bool pv_first = (is_first_chunk && t == 2u);
                emit_fused_step(t, cur, cur, do_pv, pv_first, true, false, false, prev_sob, prev_target, cur_sob);

                pl->add_mme(m_pv, lay.s_p[prev], lay.s_v_gath + uint64_t(t - 1u) * tile_bytes,
                            lay.s_pv[prev], 0ull, prev_sob, prev_target, cur_sob);
                uint32_t next_target = 24u + sc_pv;
                if (t + 1u < n_tiles) {
                    pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + uint64_t(t + 1u) * tile_bytes,
                                lay.s_s[prev], 0ull,
                                same_mme_mask ? -1 : prev_sob, same_mme_mask ? 0u : prev_target, cur_sob);
                    next_target += sc_qk;
                }
                prev_target = next_target;
            }

            const uint32_t p_prev = (n_tiles - 2u) & 1u;
            const uint32_t p_last = (n_tiles - 1u) & 1u;
            const int prev_sob = int(n_tiles + 1u);
            const int ep_sob   = int(n_tiles + 2u);
            emit_fused_step(0u, p_prev, p_prev, true, (is_first_chunk && n_tiles == 2u), false, false, false,
                            prev_sob, prev_target, ep_sob);
            pl->add_mme(m_pv, lay.s_p[p_last], lay.s_v_gath + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[p_last], 0ull, prev_sob, prev_target, ep_sob);

            emit_fused_step(0u, p_last, p_last, true, false, false, false, is_last_chunk,
                            ep_sob, 24u + sc_pv, -1);
        } else {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_s[0], 0ull, 0, 24u, 1);
            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sc_qk, 2);

            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const int prev_step_sob = int(2u * t);
                const int sob_mme       = int(2u * t + 1u);
                const int sob_step      = int(2u * t + 2u);

                pl->add_mme(m_pv, lay.s_p[0], lay.s_v_gath + uint64_t(t - 1u) * tile_bytes,
                            lay.s_pv[0], 0ull, prev_step_sob, 24u, sob_mme);
                pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + uint64_t(t) * tile_bytes,
                            lay.s_s[0], 0ull,
                            same_mme_mask ? -1 : prev_step_sob, same_mme_mask ? 0u : 24u, sob_mme);
                emit_fused_step(t, 0u, 0u, true, (is_first_chunk && t == 1u), true, false, false,
                                sob_mme, sc_pv + sc_qk, sob_step);
            }

            const int last_step_sob = int(2u * n_tiles);
            const int final_pv_sob  = int(2u * n_tiles + 1u);
            pl->add_mme(m_pv, lay.s_p[0], lay.s_v_gath + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[0], 0ull, last_step_sob, 24u, final_pv_sob);
            emit_fused_step(0u, 0u, 0u, true, false, false, false, is_last_chunk, final_pv_sob, sc_pv, -1);
        }

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        return pl;
    }

    void patch_chunk_plan(
        ep4_direct::DirectPlan& pl,
        uint32_t q_off, int32_t max_q_pos,
        uint64_t d_u_blk_ids, uint64_t d_q_pos, uint64_t d_q_blk_mask,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool is_first_single_tile, bool is_last_chunk, bool skip_gate)
    {
        pl.patch_addr(0, d_k_cache);
        pl.patch_addr(1, d_v_cache);
        pl.patch_addr(2, d_u_blk_ids);
        pl.patch_addr(3, d_q_pos);
        pl.patch_addr(4, d_q_blk_mask);
        if (cfg_.q_grouped) {
            pl.patch_addr(5, d_q);
            pl.patch_srf(0, q_off);
        } else {
            pl.patch_addr(5, d_q + uint64_t(q_off) * kAttnODim * 2ull);
            pl.patch_srf(0, 0u);
        }
        pl.patch_srf(1, uint32_t(max_q_pos));
        if (is_last_chunk) {
            const uint64_t row_off_bytes = uint64_t(q_off) * kAttnODim * 2ull;
            pl.patch_addr(6, skip_gate ? dummy_hbm_.addr() : (d_gate + row_off_bytes));
            pl.patch_addr(7, d_out + row_off_bytes);
            const uint32_t pv_flags = 4u | (is_first_single_tile ? 8u : 0u) | 32u | (skip_gate ? 64u : 0u);
            pl.patch_srf(2, pv_flags);
        }
    }

    ep4_direct::DirectRuntime& rt_;
    Config cfg_;
    bool use_host_code_ = false;
    bool has_r8_mme_    = false;
    int  omp_threads_   = 1;
    uint32_t scale_u32_ = 0u;

    uint64_t isa_gather_     = 0ull;
    uint64_t isa_fused_step_ = 0ull;
    uint64_t isa_tpc_fast_   = 0ull;

    ep4_direct::MmeTemplate mme_qk8_{},   mme_pv8_{};
    ep4_direct::MmeTemplate mme_qk16_{},  mme_pv16_{};
    ep4_direct::MmeTemplate mme_qk32_{},  mme_pv32_{};
    ep4_direct::MmeTemplate mme_qk64_{},  mme_pv64_{};
    ep4_direct::MmeTemplate mme_qk128_{}, mme_pv128_{};
    ep4_direct::MmeTemplate mme_qk256_{}, mme_pv256_{};
    ep4_direct::MmeTemplate mme_qk512_{}, mme_pv512_{};

    SramLayout lay8_{}, lay16_{}, lay32_{}, lay64_{}, lay128_{}, lay256_{}, lay512_{};
    uint64_t   sram_used_bytes_ = 0ull;

    ep4_direct::DeviceMem dummy_hbm_{};
    ep4_direct::DeviceMem tpc_tb_hbm_{};
    ep4_direct::DeviceMem tpc_tm_hbm_{};
    ep4_direct::DeviceMem oacc512_hbm_{};
    ep4_direct::DeviceMem meta_hbm_{};
    void*    meta_host_raw_ = nullptr;
    uint64_t meta_pcie_va_  = 0ull;
    std::array<MetaSlot, kTotalSlots> slots_{};

    std::array<std::vector<ep4_direct::DirectPlan*>, 2>                 bank_chains_{};
    std::array<std::vector<ep4_direct::DirectRuntime::UploadSpan>, 2>   bank_uploads_{};

    std::array<std::vector<uint64_t>, 32> slice16_bmp_{};
    std::array<std::vector<uint64_t>, 8>  thr_bmp_{};
    std::array<std::vector<uint16_t>, 8>  thr_b2u_{};
    std::vector<uint64_t> merged_bmp_;
    std::vector<uint16_t> bmp_blk_to_u_;

    // O(1) generation-stamped union scratch for R = 8 speculative verify decode!
    std::vector<uint16_t> r8_seen_gen_;
    std::vector<uint16_t> r8_blk_to_u_;
    uint16_t              r8_gen_ = 0u;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, 5> r8_plans_{};

    std::array<std::vector<int32_t>, 8> thr_mw_ids_{};
    std::vector<int32_t>  dl_top_blocks_;
    std::vector<int32_t>  dl_tail_meta_;

    PlanFamily fam8_{}, fam16_{}, fam32_{}, fam64_{}, fam128_{}, fam256_{}, fam512_{};
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> tpc_fast_plans_;
};

}  // namespace qwen4_direct
