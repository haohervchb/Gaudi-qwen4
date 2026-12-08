// SPDX-License-Identifier: Apache-2.0
// Standalone Direct-SCAL v2 BF16-Score In-Place Double-Buffered MME Union-Sparse + Query-Clustering +
// Dense-Causal + Fast-TPC QSA Prefill & MME Q8_K2048 R=8 Decode Module for Qwen4-35B-A3B (BF16, D=256, 16Q/2KV).
//
// Drop-in API-compatible v2 upgrade over Qwen4QsaPrefillSparse:
//   1. BF16-output QK MME + In-Place s_p[buf] == s_s[buf] -> 2x-4x larger Ck in <= 39.4 MiB SRAM (100% SRAM oacc!):
//        - Rq=8   x Ck=2048 (512 blks/tile, 4t = 2048 blks, 17.5 MiB SRAM, DBuf)
//        - Rq=16  x Ck=2048 (512 blks/tile, 4t = 2048 blks, 19.0 MiB SRAM, DBuf)
//        - Rq=32  x Ck=2048 (512 blks/tile, 4t = 2048 blks, 21.9 MiB SRAM, DBuf)
//        - Rq=64  x Ck=2048 (512 blks/tile, 4t = 2048 blks, 27.7 MiB SRAM, DBuf)  [2x Ck vs v1!]
//        - Rq=128 x Ck=2048 (512 blks/tile, 4t = 2048 blks, 39.4 MiB SRAM, DBuf)  [4x Ck vs v1!]
//        - Rq=256 x Ck=1024 (256 blks/tile, 4t = 1024 blks, 38.8 MiB SRAM, DBuf)  [4x Ck vs v1!]
//        - Rq=512 x Ck=512  (128 blks/tile, 8t = 1024 blks, 37.1 MiB SRAM, 1Buf)  [2x Ck vs v1!]
//   2. Rev-2 VLIW Kernels (`qwen4_qsa_pf_gather_v2.o` + `qwen4_qsa_pf_fused_step_v2.o`):
//        - Pre-scaled Q slice (kl folded in gather_v2 VPU slot), 100% LD/ST overlapped [1024, cap/4, 2] KV gather
//        - Pass 1 BF16 (128 keys/op) with true branch skip on empty mask words (`mw == 0`)
//        - Pass 2 compact active-chunk 8-way zero-NOP exp2 + 1-cycle `v_convert_f32_to_bf16_all_b`
//        - Packed `[64, 4*Rq]` vector s_ml/s_alpha state + 2-head 8-way unrolled epilogue
//   3. Exact Zero-Approximation Query-Similarity Clustering (via bit-packed q_pos = (q_orig << 20) | qp):
//        - Automatically clusters 512 queries by 64-bin attention fingerprint when consecutive U blowup is high,
//          re-evaluates exact GPU cost, and ONLY adopts clustering when strictly faster (> 4% gain)!
//   4. Fast Dense Causal Window (`pos < 2048`): skips bitmap construction, runs Q256xK1024 directly (~0.31 ms!).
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

class Qwen4QsaPrefillSparseV2 {
public:
    static constexpr uint32_t kAttnD         = Qwen4Dims::kAttnD;          // 256
    static constexpr uint32_t kAttnHq        = Qwen4Dims::kAttnHq;         // 16
    static constexpr uint32_t kAttnHkv       = Qwen4Dims::kAttnHkv;        // 2
    static constexpr uint32_t kAttnGqaGroup  = Qwen4Dims::kAttnGqaGroup;   // 8
    static constexpr uint32_t kAttnODim      = Qwen4Dims::kAttnODim;       // 4096
    static constexpr uint32_t kQsaBudget     = Qwen4Dims::kQsaBlockBudget; // 512
    static constexpr uint32_t kMaxSramTiles  = 16u;
    static constexpr uint32_t kMaxWaveBlocks = 2048u;
    static constexpr uint32_t kMaskWordsRow  = 64u;
    static constexpr uint32_t kSlotsPerBank  = 32u;
    static constexpr uint32_t kTotalSlots    = 2u * kSlotsPerBank;
    static constexpr uint16_t kDummyQo       = 0xffffu;
    // Signed q_out_row = (int32_t(0xfff00000u) >> 20) == -1 -> Gaudi2 HW ST_TNSR drops all OOB writes!
    static constexpr int32_t  kDummyQPos     = static_cast<int32_t>(0xfff00000u);

    struct Config {
        uint32_t kv_cap             = 131072u;
        uint64_t sram_base          = 0ull;    // 0 -> rt.sram_base() + 7 MiB
        uint32_t max_rq             = 512u;    // {64, 128, 256, 512}
        bool     q_grouped          = false;   // false: flat [R, 16, 256]; true: grouped [2, grouped_q_r, 8, 256]
        uint32_t grouped_q_r        = 512u;
        bool     eager_all          = false;
        std::string kernels_dir     = qwen4_direct::bf16_path("kernels/build_qsapf_256k");
        std::string tpc_fast_dir    = qwen4_direct::bf16_path("kernels/build");
        std::string mme_desc_dir    = qwen4_direct::bf16_path("direct/mme_descs_qsapf_v2");
        uint32_t force_rq           = 0u;      // 0 = auto; 16/32/64/128/256/512 = force MME Rq; 1 = force tpc_fast
        bool     use_host_code      = false;   // false = HBM-ECB + pin_shadow() + overlapped async patch flush!
        bool     enable_clustering  = true;    // exact 64-bin fingerprint query clustering on high-entropy windows
        bool     paged              = false;   // true = use qwen4_qsa_pf_gather_paged_v2.o with page_table[max_pages_per_slot, max_slots]
        uint32_t max_slots          = 64u;
        uint32_t max_pages_per_slot = 1024u;   // 1024 = 256K, 2048 = 512K (descriptor dim0 of page_table)
        std::string paged_gather_elf = qwen4_direct::bf16_path("kernels/build_paged512k/qwen4_qsa_pf_gather_paged_v2.o");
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
        uint32_t used_clustering  = 0;
        uint32_t used_dense_fast  = 0;
    };

    Qwen4QsaPrefillSparseV2(ep4_direct::DirectRuntime& rt, const Config& cfg)
        : rt_(rt), cfg_(cfg)
    {
        if (cfg_.kv_cap == 0 || (cfg_.kv_cap & 3u) != 0u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparseV2: kv_cap must be positive multiple of 4");
        }
        if (cfg_.max_rq != 64u && cfg_.max_rq != 128u && cfg_.max_rq != 256u && cfg_.max_rq != 512u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparseV2: max_rq must be one of {64, 128, 256, 512}");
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
        scale_u32_ = f32_bits(0.0625f);
        kl_u32_    = f32_bits(0.0625f * 1.4426950408889634f);

        // 1. Load v2 TPC ELFs + tpc_fast floor
        isa_gather_     = rt_.load_tpc_elf(cfg_.paged ? cfg_.paged_gather_elf
                                                      : (cfg_.kernels_dir + "/qwen4_qsa_pf_gather_v2.o"));
        isa_fused_step_ = rt_.load_tpc_elf(cfg_.kernels_dir  + "/qwen4_qsa_pf_fused_step_v2.o");
        isa_tpc_fast_   = rt_.load_tpc_elf(cfg_.tpc_fast_dir + "/qwen4_qsa_pf_tpc_fast.o");

        // 2. Load BF16-QK + F32-PV Large-Ck MME templates
        auto load_mme = [&](const std::string& name) -> ep4_direct::MmeTemplate {
            return ep4_direct::MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + name);
        };
        auto load_pair = [&](uint32_t Rq, uint32_t Ck, ep4_direct::MmeTemplate& qk, ep4_direct::MmeTemplate& pv) {
            const std::string tag = "_Q" + std::to_string(Rq) + "_K" + std::to_string(Ck);
            qk = load_mme("gqa_qk_bf16" + tag);
            pv = load_mme("gqa_pv_f32"  + tag);
        };
        if (std::filesystem::is_directory(cfg_.mme_desc_dir + "/gqa_qk_bf16_Q8_K2048")) {
            load_pair(8u, 2048u, mme_qk8_, mme_pv8_);
            has_r8_mme_ = true;
        }
        load_pair(16u,  2048u, mme_qk16_,  mme_pv16_);
        load_pair(32u,  2048u, mme_qk32_,  mme_pv32_);
        load_pair(64u,  2048u, mme_qk64_,  mme_pv64_);
        if (cfg_.max_rq >= 128u) load_pair(128u, 2048u, mme_qk128_, mme_pv128_);
        if (cfg_.max_rq >= 256u) load_pair(256u, 1024u, mme_qk256_, mme_pv256_);
        if (cfg_.max_rq >= 512u) load_pair(512u,  512u, mme_qk512_, mme_pv512_);

        // 3. Carve IN-PLACE (s_p[i] == s_s[i]) SRAM layouts (ALL <= 39.4 MiB <= 41 MiB, 100% SRAM oacc!)
        const uint64_t arena_base = cfg_.sram_base ? cfg_.sram_base : (rt_.sram_base() + 7ull * 1024ull * 1024ull);
        auto build_layout = [&](SramLayout& lay, uint32_t Rq, uint32_t Ck, uint32_t sram_tiles, bool double_buf) -> uint64_t {
            uint64_t sb = arena_base;
            auto salloc = [&](uint64_t bytes) -> uint64_t {
                sb = (sb + 255ull) & ~255ull;
                const uint64_t a = sb;
                sb += bytes;
                if (sb > rt_.sram_base() + rt_.sram_size()) {
                    throw std::runtime_error("Qwen4QsaPrefillSparseV2: SRAM workspace overflow");
                }
                return a;
            };
            const uint32_t bpt = Ck >> 2;
            lay.double_buf   = double_buf;
            lay.ck           = Ck;
            lay.sram_tiles   = sram_tiles;
            lay.s_q_slice    = salloc(2ull * 8ull * Rq * kAttnD * 2ull);
            lay.s_sp[0]      = salloc(2ull * 8ull * Rq * Ck * 2ull); // BF16 in-place s_s & s_p!
            lay.s_sp[1]      = double_buf ? salloc(2ull * 8ull * Rq * Ck * 2ull) : lay.s_sp[0];
            lay.s_pv[0]      = salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_pv[1]      = double_buf ? salloc(2ull * 8ull * Rq * kAttnD * 4ull) : lay.s_pv[0];
            lay.s_oacc       = salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_ml         = salloc(64ull * 4ull * Rq * 4ull);
            lay.s_alpha[0]   = salloc(64ull * 4ull * Rq * 4ull);
            lay.s_alpha[1]   = double_buf ? salloc(64ull * 4ull * Rq * 4ull) : lay.s_alpha[0];
            lay.s_blk_ids    = salloc(uint64_t(sram_tiles) * bpt * 4ull);
            lay.s_q_pos      = salloc(uint64_t(Rq) * 4ull);
            lay.s_q_blk_mask = salloc(uint64_t(kMaskWordsRow) * Rq * 4ull);
            lay.s_k_gath     = salloc(uint64_t(sram_tiles) * 2ull * Ck * kAttnD * 2ull);
            lay.s_v_gath     = salloc(uint64_t(sram_tiles) * 2ull * Ck * kAttnD * 2ull);
            return sb - arena_base;
        };

        uint64_t max_used = 0ull;
        if (has_r8_mme_) max_used = std::max(max_used, build_layout(lay8_, 8u, 2048u, 4u, true));  // 17.5 MiB
        max_used = std::max(max_used, build_layout(lay16_,  16u, 2048u, 4u, true));                 // 19.0 MiB
        max_used = std::max(max_used, build_layout(lay32_,  32u, 2048u, 4u, true));                 // 21.9 MiB
        max_used = std::max(max_used, build_layout(lay64_,  64u, 2048u, 4u, true));                 // 27.7 MiB
        if (cfg_.max_rq >= 128u) max_used = std::max(max_used, build_layout(lay128_, 128u, 2048u, 4u, true));  // 39.4 MiB
        if (cfg_.max_rq >= 256u) max_used = std::max(max_used, build_layout(lay256_, 256u, 1024u, 4u, true));  // 38.8 MiB
        if (cfg_.max_rq >= 512u) max_used = std::max(max_used, build_layout(lay512_, 512u,  512u, 8u, false)); // 37.1 MiB
        sram_used_bytes_ = max_used;

        dummy_hbm_  = ep4_direct::DeviceMem(rt_.device_id(), 4096ull);
        tpc_tb_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 512ull * kQsaBudget * sizeof(int32_t));
        tpc_tm_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 512ull * 4ull * sizeof(int32_t));

        // 4. Allocate 2 banks x 32 slots = 64 MME metadata slots (9.0 MiB host RAM via map_host_pcie, 0 HBM!)
        constexpr size_t kSlotBytes = 147456u;
        constexpr size_t kTotalMeta = size_t(kTotalSlots) * kSlotBytes;
        if (::posix_memalign(&meta_host_raw_, 4096, kTotalMeta) != 0 || !meta_host_raw_) {
            throw std::runtime_error("Qwen4QsaPrefillSparseV2: posix_memalign failed");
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

        // 5. Pre-allocate bitmaps + per-thread scratch + O(1) R=8 generation table
        const uint32_t init_blks = std::max<uint32_t>(cfg_.kv_cap / 4u + 64u, 32768u);
        ensure_bitmap_capacity((init_blks + 63u) >> 6, init_blks);
        r8_seen_gen_.assign(init_blks, 0u);
        r8_blk_to_u_.assign(init_blks, 0u);

        // 6. Initialize family descriptors
        init_family_meta(fam16_,  16u,  lay16_,  mme_qk16_,  mme_pv16_);
        init_family_meta(fam32_,  32u,  lay32_,  mme_qk32_,  mme_pv32_);
        init_family_meta(fam64_,  64u,  lay64_,  mme_qk64_,  mme_pv64_);
        if (cfg_.max_rq >= 128u) init_family_meta(fam128_, 128u, lay128_, mme_qk128_, mme_pv128_);
        if (cfg_.max_rq >= 256u) init_family_meta(fam256_, 256u, lay256_, mme_qk256_, mme_pv256_);
        if (cfg_.max_rq >= 512u) init_family_meta(fam512_, 512u, lay512_, mme_qk512_, mme_pv512_);

        if (has_r8_mme_) {
            init_family_meta(fam8_, 8u, lay8_, mme_qk8_, mme_pv8_);
            for (uint32_t t = 1u; t <= 4u; ++t) {
                r8_plans_[t] = build_one_chunk_plan(8u, t, cfg_.q_grouped ? 2u : 1u,
                                                    true, true, false, lay8_, mme_qk8_, mme_pv8_,
                                                    /*host_code=*/true, /*win_r_dim=*/8u);
            }
        }

        prewarm_family(fam64_, 1u);
        prewarm_family(fam32_, 1u);
        if (cfg_.max_rq >= 256u) prewarm_family(fam256_, 1u);
        if (cfg_.max_rq >= 128u) prewarm_family(fam128_, 1u);
        ensure_tpc_fast_plan(512u);
        if (cfg_.eager_all) {
            prewarm_family(fam16_, 1u);
            if (cfg_.max_rq >= 512u) prewarm_family(fam512_, 1u);
        }
    }

    ~Qwen4QsaPrefillSparseV2() {
        if (meta_pcie_va_) { rt_.unmap_host_pcie(meta_pcie_va_); meta_pcie_va_ = 0ull; }
        if (meta_host_raw_) { std::free(meta_host_raw_); meta_host_raw_ = nullptr; }
    }

    Qwen4QsaPrefillSparseV2(const Qwen4QsaPrefillSparseV2&) = delete;
    Qwen4QsaPrefillSparseV2& operator=(const Qwen4QsaPrefillSparseV2&) = delete;

    bool     using_pcie_meta() const noexcept { return meta_pcie_va_ != 0ull; }
    bool     using_host_code() const noexcept { return use_host_code_; }
    bool     has_decode_r8()   const noexcept { return has_r8_mme_; }
    uint64_t sram_used_bytes() const noexcept { return sram_used_bytes_; }
    void     set_force_rq(uint32_t frq) noexcept { cfg_.force_rq = frq; }
    void     set_enable_clustering(bool en) noexcept { cfg_.enable_clustering = en; }

    // Async prepare for R = 8 speculative verify: populates next cycling PCIe metadata slot,
    // patches `r8_plans_[nt]`, flushes HBM-ECB patches if needed, and returns `DirectPlan*`
    // WITHOUT executing `run()` so callers can chain it asynchronously via `submit_async`!
    ep4_direct::DirectPlan* prepare_decode_r8(
        const int32_t* __restrict top_blocks_host,
        const int32_t* __restrict tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool skip_gate = false,
        uint32_t* out_u = nullptr, uint32_t* out_nt = nullptr)
    {
        if (!has_r8_mme_) return nullptr;

        uint16_t gen = ++r8_gen_;
        if (__builtin_expect(gen == 0u, 0)) {
            std::memset(r8_seen_gen_.data(), 0, r8_seen_gen_.size() * sizeof(uint16_t));
            gen = ++r8_gen_;
        }

        MetaSlot& slot = slots_[r8_slot_];
        r8_slot_ = (r8_slot_ + 1u) % kTotalSlots;
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_pos  = slot.h_q_pos;
        uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
        uint16_t* __restrict seen   = r8_seen_gen_.data();
        uint16_t* __restrict b2u    = r8_blk_to_u_.data();
        const uint32_t cap_blks = uint32_t(r8_seen_gen_.size());
        constexpr size_t kU64PerRow = kMaskWordsRow / 2u;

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
            q_pos[r] = int32_t((r << 20) | (uint32_t(qp) & 0xfffffu));
            if (qp > max_qp) max_qp = qp;

            uint64_t* __restrict mq = mask64 + size_t(r) * kU64PerRow;
            for (uint32_t k = 0u; k < n_sel; ++k) {
                const uint32_t b = uint32_t(tb[k]);
                if (__builtin_expect(b >= cap_blks, 0)) return nullptr;
                uint32_t u;
                if (seen[b] != gen) {
                    if (__builtin_expect(U >= kMaxWaveBlocks, 0)) return nullptr;
                    seen[b] = gen; u = U++; b2u[b] = uint16_t(u); u_ids[u] = int32_t(b);
                } else {
                    u = b2u[b];
                }
                mq[u >> 6] |= (1ull << (u & 63u));
            }
            if (t_cnt > 0u) {
                const uint32_t b = uint32_t(t_start >> 2);
                if (__builtin_expect(b >= cap_blks, 0)) return nullptr;
                uint32_t u;
                if (seen[b] != gen) {
                    if (__builtin_expect(U >= kMaxWaveBlocks, 0)) return nullptr;
                    seen[b] = gen; u = U++; b2u[b] = uint16_t(u); u_ids[u] = int32_t(b);
                } else {
                    u = b2u[b];
                }
                mq[u >> 6] |= (1ull << (u & 63u));
            }
        }

        const uint32_t nt = std::max<uint32_t>(1u, (U + 511u) >> 9);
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

        auto* pl = r8_plans_[nt].get();
        patch_chunk_plan(*pl, 0u, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, (nt == 1u), true, skip_gate);
        if (!pl->is_host_code()) {
            rt_.flush_patches({&pl, 1});
        }
        if (out_u)  *out_u  = U;
        if (out_nt) *out_nt = nt;
        return pl;
    }

    // Ultra-fast exact BF16-Score MME Q8_K2048 Union-Sparse QSA decode for R = 8 speculative verify!
    bool run_decode_r8(
        const int32_t* __restrict top_blocks_host,
        const int32_t* __restrict tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool skip_gate = false, RunStats* out_stats = nullptr)
    {
        const auto t_tot0 = std::chrono::steady_clock::now();
        uint32_t U = 0u, nt = 0u;
        auto* pl = prepare_decode_r8(top_blocks_host, tail_meta_host,
                                     d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, &U, &nt);
        if (!pl) return false;
        const double cpu_ms = elapsed_ms(t_tot0);

        const auto td0 = std::chrono::steady_clock::now();
        (void)pl->run();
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
        uint32_t R, const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate = false)
    {
        return run_prefill_impl(R, top_blocks_host, tail_meta_host, 0ull, 0ull,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

    RunStats run_prefill_paged(
        uint32_t R, const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_page_table, uint32_t slot_id,
        uint64_t d_gate, uint64_t d_out, bool skip_gate = false)
    {
        if (!cfg_.paged) {
            throw std::logic_error("Qwen4QsaPrefillSparseV2::run_prefill_paged requires Config::paged = true");
        }
        cur_page_table_ = d_page_table;
        cur_slot_id_    = slot_id;
        return run_prefill_impl(R, top_blocks_host, tail_meta_host, 0ull, 0ull,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

    RunStats run_prefill_from_device(
        uint32_t R, uint64_t d_top_blocks, uint64_t d_tail_meta,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate = false)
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
        uint32_t ck           = 512u;
        uint32_t sram_tiles   = 4u;
        uint64_t s_q_slice    = 0ull;
        uint64_t s_sp[2]      = {0ull, 0ull};
        uint64_t s_pv[2]      = {0ull, 0ull};
        uint64_t s_oacc       = 0ull;
        uint64_t s_ml         = 0ull;
        uint64_t s_alpha[2]   = {0ull, 0ull};
        uint64_t s_blk_ids    = 0ull;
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
            head.cursor = 0u; mid_lo.cursor = 0u; mid_hi.cursor = 0u;
            for (auto& p : full) p.cursor = 0u;
            for (auto& p : tail_hi) p.cursor = 0u;
            for (auto& p : tail_lo) p.cursor = 0u;
        }
    };

    struct PlanFamily {
        bool     ready         = false;
        uint32_t rq            = 0u;
        uint32_t ck            = 512u;
        uint32_t blks_per_tile = 128u;
        uint32_t tile_shift    = 7u;
        uint32_t sram_tiles    = 4u;
        uint32_t wave_tiles    = 4u;
        bool     two_half_wave = false;
        const SramLayout*              lay  = nullptr;
        const ep4_direct::MmeTemplate* m_qk = nullptr;
        const ep4_direct::MmeTemplate* m_pv = nullptr;
        std::array<BankPools, 2>       banks{};
    };

    static uint32_t f32_bits(float v) noexcept { uint32_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u; }
    static double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static uint32_t log2_u32(uint32_t x) noexcept { uint32_t r = 0u; while ((1u << r) < x) ++r; return r; }
    static ep4_direct::DirectTpcTensor t1(uint64_t a, ep4_direct::DType dt, uint32_t d0) { return {a, dt, 1u, {d0, 1u, 1u, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t2(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1) { return {a, dt, 2u, {d0, d1, 1u, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t3(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) { return {a, dt, 3u, {d0, d1, d2, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t4(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) { return {a, dt, 4u, {d0, d1, d2, d3, 1u}}; }

    PlanFamily& family_for(uint32_t Rq) {
        if (Rq == 512u) return fam512_;
        if (Rq == 256u) return fam256_;
        if (Rq == 128u) return fam128_;
        if (Rq == 64u)  return fam64_;
        if (Rq == 32u)  return fam32_;
        return fam16_;
    }

    void reset_all_bank_cursors(int bank) noexcept {
        fam16_.banks[bank].reset_cursors(); fam32_.banks[bank].reset_cursors();
        fam64_.banks[bank].reset_cursors(); fam128_.banks[bank].reset_cursors();
        fam256_.banks[bank].reset_cursors(); fam512_.banks[bank].reset_cursors();
    }

    void init_family_meta(PlanFamily& fam, uint32_t Rq, const SramLayout& lay,
                          const ep4_direct::MmeTemplate& m_qk, const ep4_direct::MmeTemplate& m_pv) {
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
            case PlanKind::Full:   pool = &bp.full[nt]; break;
            case PlanKind::Head:   pool = &bp.head; nt = fam.sram_tiles; is_first = true; is_last = false; break;
            case PlanKind::MidLo:  pool = &bp.mid_lo; nt = fam.sram_tiles; q_mode = 4u; is_first = false; is_last = false; break;
            case PlanKind::MidHi:  pool = &bp.mid_hi; nt = fam.sram_tiles; q_mode = 3u; is_first = false; is_last = false; mask_hi16 = true; break;
            case PlanKind::TailLo: pool = &bp.tail_lo[nt]; q_mode = 4u; is_first = false; is_last = true; break;
            case PlanKind::TailHi: pool = &bp.tail_hi[nt]; q_mode = 3u; is_first = false; is_last = true; mask_hi16 = true; break;
        }
        if (pool->cursor == pool->copies.size()) {
            pool->copies.push_back(build_one_chunk_plan(
                fam.rq, nt, q_mode, is_first, is_last, mask_hi16,
                *fam.lay, *fam.m_qk, *fam.m_pv, use_host_code_, /*win_r_dim=*/512u));
        }
        return pool->copies[pool->cursor++].get();
    }

    void prewarm_family(PlanFamily& fam, uint32_t n_copies) {
        if (!fam.ready) return;
        for (uint32_t c = 0u; c < n_copies; ++c) {
            for (uint32_t t = 1u; t <= fam.sram_tiles; ++t) (void)acquire_plan(fam, 0, PlanKind::Full, t);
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
                std::array<ep4_direct::DirectRuntime::UploadSpan, 2> ups = {{
                    {top_blocks_host + size_t(q0) * kQsaBudget, tpc_tb_hbm_.addr(), size_t(chunk) * kQsaBudget * sizeof(int32_t)},
                    {tail_meta_host  + size_t(q0) * 4u,         tpc_tm_hbm_.addr(), size_t(chunk) * 4u * sizeof(int32_t)},
                }};
                rt_.upload_batch_sync(ups);
                tb_addr = tpc_tb_hbm_.addr(); tm_addr = tpc_tm_hbm_.addr();
            }
            const uint64_t q_addr = cfg_.q_grouped
                ? (d_q + uint64_t(q0) * kAttnGqaGroup * kAttnD * 2ull)
                : (d_q + uint64_t(q0) * kAttnODim * 2ull);
            const uint64_t row_off = uint64_t(q0) * kAttnODim * 2ull;
            pl.patch_addr(0, q_addr); pl.patch_addr(1, d_k_cache); pl.patch_addr(2, d_v_cache);
            pl.patch_addr(3, tm_addr); pl.patch_addr(4, tb_addr);
            pl.patch_addr(5, skip_gate ? dummy_hbm_.addr() : (d_gate + row_off));
            pl.patch_addr(6, d_out + row_off);
            pl.patch_srf(0, (skip_gate ? 1u : 0u) | (cfg_.q_grouped ? 2u : 0u));

            const auto tw = std::chrono::steady_clock::now();
            if (!pl.is_host_code()) { ep4_direct::DirectPlan* p = &pl; rt_.flush_patches({&p, 1}); }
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
            for (int s = 0; s < 32; ++s) {
                slice16_bmp_[s].resize(cap_w, 0ull);
                perm_slice16_bmp_[s].resize(cap_w, 0ull);
            }
            for (int t = 0; t < 8; ++t) thr_bmp_[t].resize(cap_w, 0ull);
        }
        if (__builtin_expect(bmp_blk_to_u_.size() < max_b, 0)) {
            const size_t cap_b = std::max<size_t>(max_b, 32768u);
            bmp_blk_to_u_.resize(cap_b, 0u);
            for (int t = 0; t < 8; ++t) thr_b2u_[t].resize(cap_b, 0u);
        }
    }

    // Serial per-group helper using perm[0..win_r-1] -> packs (q_orig << 20) | (qp & 0xFFFFF)!
    // Padded dummy queries (qo >= win_r) get kDummyQPos (q_out_row = -1 -> HW ST_TNSR drops write) + all-zero mask.
    static uint32_t fill_slot_from_bitmap_perm_serial(
        uint32_t Rq, uint32_t win_r, uint32_t blks_per_tile,
        const uint64_t* __restrict bmp, uint32_t n_words,
        const uint16_t* __restrict grp_perm,
        const int32_t*  __restrict tb_win,
        const int32_t*  __restrict tm_win,
        uint16_t* __restrict b2u, MetaSlot& slot)
    {
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_pos  = slot.h_q_pos;
        uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
        constexpr size_t kU64PerRow = kMaskWordsRow / 2u;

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
            const uint32_t qo = grp_perm[q];
            uint64_t* __restrict mq = mask64 + size_t(q) * kU64PerRow;
            std::memset(mq, 0, active_u64 * sizeof(uint64_t));
            if (qo >= win_r) {
                q_pos[q] = kDummyQPos;
                continue;
            }
            const int32_t* __restrict tb = tb_win + size_t(qo) * kQsaBudget;
            const int32_t* __restrict tm = tm_win + size_t(qo) * 4u;
            const uint32_t n_sel   = uint32_t(tm[0]);
            const int32_t  t_start = tm[1];
            const uint32_t t_cnt   = uint32_t(tm[2]);
            const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
            q_pos[q] = int32_t((qo << 20) | (uint32_t(qp) & 0xfffffu));

            if (n_sel >= 8u
                && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))
                && ((rb2u[uint32_t(tb[4])] >> 6) == (rb2u[uint32_t(tb[5])] >> 6))) {
                uint32_t cw = rb2u[uint32_t(tb[0])] >> 6;
                uint64_t acc = 0ull;
                for (uint32_t k = 0u; k < n_sel; ++k) {
                    const uint32_t u = rb2u[uint32_t(tb[k])];
                    const uint32_t w = u >> 6;
                    if (__builtin_expect(w != cw, 0)) { mq[cw] |= acc; cw = w; acc = 0ull; }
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

    void append_single_wave_to_bank(
        int bank, PlanFamily& fam, uint32_t Rq, uint32_t win_q_off, uint32_t n_tiles, int32_t max_q_pos,
        const MetaSlot& slot,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        queue_slot_upload_if_hbm(bank, slot, Rq, n_tiles * fam.blks_per_tile);
        if (n_tiles <= fam.sram_tiles) {
            auto* pl = acquire_plan(fam, bank, PlanKind::Full, n_tiles);
            patch_chunk_plan(*pl, win_q_off, max_q_pos, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                             d_q, d_k_cache, d_v_cache, d_gate, d_out, (n_tiles == 1u), true, skip_gate);
            bank_chains_[bank].push_back(pl);
            return;
        }
        const uint32_t t2 = n_tiles - fam.sram_tiles;
        auto* p1 = acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles);
        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
        patch_chunk_plan(*p1, win_q_off, max_q_pos, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
        patch_chunk_plan(*p2, win_q_off, max_q_pos,
                         slot.d_u_blk_ids + uint64_t(fam.sram_tiles * fam.blks_per_tile) * sizeof(int32_t),
                         slot.d_q_pos, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
        bank_chains_[bank].push_back(p1);
        bank_chains_[bank].push_back(p2);
    }

    RunStats run_prefill_impl(
        uint32_t R, const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_top_blocks_dev, uint64_t d_tail_meta_dev,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        if (R == 0u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparseV2: R must be positive");
        }
        const auto t_total0 = std::chrono::steady_clock::now();
        RunStats st{};

        if (cfg_.force_rq == 1u) {
            run_tpc_fast_slice(0u, R, top_blocks_host, tail_meta_host, d_top_blocks_dev, d_tail_meta_dev,
                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, st);
            st.total_ms = elapsed_ms(t_total0);
            return st;
        }

        bank_chains_[0].clear(); bank_chains_[1].clear();
        bank_uploads_[0].clear(); bank_uploads_[1].clear();
        reset_all_bank_cursors(0); reset_all_bank_cursors(1);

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
                if (inflight_bank >= 0) { reset_all_bank_cursors(inflight_bank); inflight_bank = -1; }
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
            if (!use_host_code_) rt_.flush_patches_async(chain);
            drain_inflight();
            if (!use_host_code_) rt_.sync_patches();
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
            int bank, PlanFamily& fam, uint32_t Rq, uint32_t win_q_off, int32_t max_qp,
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
                if (n_waves == 1u) {
                    append_single_wave_to_bank(bank, fam, Rq, win_q_off, wave_tiles, max_qp, slot,
                                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                } else if (!fam.two_half_wave) {
                    queue_slot_upload_if_hbm(bank, slot, Rq, wave_tiles * bpt);
                    auto* p1 = is_first_wave ? acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles)
                             : (!is_last_wave ? acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles)
                                              : acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles));
                    patch_chunk_plan(*p1, win_q_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                     d_q, d_k_cache, d_v_cache, d_gate, d_out, false, is_last_wave, skip_gate);
                    bank_chains_[bank].push_back(p1);
                } else {
                    queue_slot_upload_if_hbm(bank, slot, Rq, wave_tiles * bpt);
                    const uint64_t hi_id_off = uint64_t(fam.sram_tiles * bpt) * sizeof(int32_t);
                    if (is_first_wave || !is_last_wave) {
                        auto* p1 = acquire_plan(fam, bank, is_first_wave ? PlanKind::Head : PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::MidHi, fam.sram_tiles);
                        patch_chunk_plan(*p1, win_q_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, win_q_off, max_qp, slot.d_u_blk_ids + hi_id_off, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1); bank_chains_[bank].push_back(p2);
                    } else if (wave_tiles <= fam.sram_tiles) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles);
                        patch_chunk_plan(*p1, win_q_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    } else {
                        const uint32_t t2 = wave_tiles - fam.sram_tiles;
                        auto* p1 = acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
                        patch_chunk_plan(*p1, win_q_off, max_qp, slot.d_u_blk_ids, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, win_q_off, max_qp, slot.d_u_blk_ids + hi_id_off, slot.d_q_pos, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1); bank_chains_[bank].push_back(p2);
                    }
                }
            }
        };

        // v2 Silicon-Calibrated Cost Model (Card 6 Rev-2 measurements!)
        auto eval_best_rq = [&](uint32_t win_r, uint32_t n_s16,
                                const std::array<uint32_t, 32>& u16, const std::array<uint32_t, 16>& u32,
                                const std::array<uint32_t, 8>&  u64, const std::array<uint32_t, 4>&  u128,
                                const std::array<uint32_t, 2>&  u256, uint32_t u512,
                                uint32_t& out_rq, double& out_est)
        {
            auto gcost = [](uint32_t u, uint32_t bpt, uint32_t sram_t, double us_tile,
                            double us_blk, double base_us, double wave_us) -> double {
                const uint32_t nt = std::max<uint32_t>(1u, (u + bpt - 1u) / bpt);
                const uint32_t nw = (nt * bpt + kMaxWaveBlocks - 1u) / kMaxWaveBlocks;
                const uint32_t ch = (nt + sram_t - 1u) / sram_t;
                return base_us + double(nt) * us_tile + double(u) * us_blk
                       + double(ch - 1u) * 8.0 + double(nw - 1u) * wave_us;
            };
            out_rq = 16u; out_est = 1e18;
            const uint32_t n_g32  = (n_s16 + 1u) >> 1;
            const uint32_t n_g64  = (n_s16 + 3u) >> 2;
            const uint32_t n_g128 = (n_s16 + 7u) >> 3;
            const uint32_t n_g256 = (n_s16 + 15u) >> 4;
            {
                double e = 0.0;
                for (uint32_t i = 0; i < n_s16; ++i) e += gcost(u16[i], 512u, 4u, 12.0, 0.008, 13.0, 18.0);
                if (e < out_est) { out_est = e; out_rq = 16u; }
            }
            if (win_r > 16u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g32; ++i) e += gcost(u32[i], 512u, 4u, 14.5, 0.010, 15.0, 24.0);
                if (e < out_est) { out_est = e; out_rq = 32u; }
            }
            if (win_r > 32u && cfg_.max_rq >= 64u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g64; ++i) e += gcost(u64[i], 512u, 4u, 23.0, 0.011, 18.0, 24.0);
                if (e < out_est) { out_est = e; out_rq = 64u; }
            }
            if (win_r > 64u && cfg_.max_rq >= 128u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g128; ++i) e += gcost(u128[i], 512u, 4u, 39.0, 0.012, 24.0, 28.0);
                if (e < out_est) { out_est = e; out_rq = 128u; }
            }
            if (win_r > 128u && cfg_.max_rq >= 256u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g256; ++i) e += gcost(u256[i], 256u, 4u, 50.0, 0.012, 28.0, 45.0);
                if (e < out_est) { out_est = e; out_rq = 256u; }
            }
            if (win_r > 256u && cfg_.max_rq >= 512u) {
                const double e = gcost(u512, 128u, 8u, 79.0, 0.012, 45.0, 38.0);
                if (e < out_est) { out_est = e; out_rq = 512u; }
            }
        };

        auto reduce_slice16 = [&](const std::array<std::vector<uint64_t>, 32>& s16_bmp,
                                  uint32_t win_r, uint32_t n_s16, uint32_t n_words,
                                  std::array<uint32_t, 32>& u16, std::array<uint32_t, 16>& u32,
                                  std::array<uint32_t, 8>&  u64, std::array<uint32_t, 4>&  u128,
                                  std::array<uint32_t, 2>&  u256, uint32_t& u512,
                                  bool write_merged)
        {
            (void)win_r;
            u16.fill(0u); u32.fill(0u); u64.fill(0u); u128.fill(0u); u256.fill(0u); u512 = 0u;
            const uint32_t n_g256 = (n_s16 + 15u) >> 4;
            const uint32_t n_g128 = (n_s16 + 7u) >> 3;
            const uint32_t n_g64  = (n_s16 + 3u) >> 2;
            const uint32_t n_g32  = (n_s16 + 1u) >> 1;
            const bool do_par = (omp_threads_ > 1 && n_words >= 192u);
            struct LocalCnt {
                std::array<uint32_t, 32> c16{};
                std::array<uint32_t, 16> c32{};
                std::array<uint32_t, 8>  c64{};
                std::array<uint32_t, 4>  c128{};
                std::array<uint32_t, 2>  c256{};
                uint32_t c512 = 0u;
            };
            std::array<LocalCnt, 8> lcnt{};
#ifdef _OPENMP
#pragma omp parallel num_threads(omp_threads_) if(do_par)
#endif
            {
#ifdef _OPENMP
                const int tid = do_par ? omp_get_thread_num() : 0;
#else
                const int tid = 0;
#endif
                LocalCnt& lc = lcnt[tid];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int wi = 0; wi < int(n_words); ++wi) {
                    const uint32_t w = uint32_t(wi);
                    uint64_t b512 = 0ull;
                    for (uint32_t g256 = 0u; g256 < n_g256; ++g256) {
                        uint64_t b256 = 0ull;
                        const uint32_t d128_lo = g256 * 2u;
                        const uint32_t d128_hi = std::min<uint32_t>(d128_lo + 2u, n_g128);
                        for (uint32_t g128 = d128_lo; g128 < d128_hi; ++g128) {
                            uint64_t b128 = 0ull;
                            const uint32_t d64_lo = g128 * 2u;
                            const uint32_t d64_hi = std::min<uint32_t>(d64_lo + 2u, n_g64);
                            for (uint32_t g64 = d64_lo; g64 < d64_hi; ++g64) {
                                const uint32_t s0 = g64 * 4u;
                                const uint64_t a0 = (s0 + 0u < n_s16) ? s16_bmp[s0 + 0u][w] : 0ull;
                                const uint64_t a1 = (s0 + 1u < n_s16) ? s16_bmp[s0 + 1u][w] : 0ull;
                                const uint64_t a2 = (s0 + 2u < n_s16) ? s16_bmp[s0 + 2u][w] : 0ull;
                                const uint64_t a3 = (s0 + 3u < n_s16) ? s16_bmp[s0 + 3u][w] : 0ull;
                                if (s0 + 0u < n_s16) lc.c16[s0 + 0u] += uint32_t(__builtin_popcountll(a0));
                                if (s0 + 1u < n_s16) lc.c16[s0 + 1u] += uint32_t(__builtin_popcountll(a1));
                                if (s0 + 2u < n_s16) lc.c16[s0 + 2u] += uint32_t(__builtin_popcountll(a2));
                                if (s0 + 3u < n_s16) lc.c16[s0 + 3u] += uint32_t(__builtin_popcountll(a3));
                                const uint64_t p0 = a0 | a1;
                                const uint64_t p1 = a2 | a3;
                                if (g64 * 2u + 0u < n_g32) lc.c32[g64 * 2u + 0u] += uint32_t(__builtin_popcountll(p0));
                                if (g64 * 2u + 1u < n_g32) lc.c32[g64 * 2u + 1u] += uint32_t(__builtin_popcountll(p1));
                                const uint64_t q64 = p0 | p1;
                                lc.c64[g64] += uint32_t(__builtin_popcountll(q64));
                                b128 |= q64;
                            }
                            lc.c128[g128] += uint32_t(__builtin_popcountll(b128));
                            b256 |= b128;
                        }
                        lc.c256[g256] += uint32_t(__builtin_popcountll(b256));
                        b512 |= b256;
                    }
                    if (write_merged) merged_bmp_[w] = b512;
                    lc.c512 += uint32_t(__builtin_popcountll(b512));
                }
            }
            const int nt_used = do_par ? omp_threads_ : 1;
            for (int t = 0; t < nt_used; ++t) {
                for (uint32_t i = 0; i < 32u; ++i) u16[i]  += lcnt[t].c16[i];
                for (uint32_t i = 0; i < 16u; ++i) u32[i]  += lcnt[t].c32[i];
                for (uint32_t i = 0; i < 8u;  ++i) u64[i]  += lcnt[t].c64[i];
                for (uint32_t i = 0; i < 4u;  ++i) u128[i] += lcnt[t].c128[i];
                for (uint32_t i = 0; i < 2u;  ++i) u256[i] += lcnt[t].c256[i];
                u512 += lcnt[t].c512;
            }
        };

        auto run_window_bitmap = [&](uint32_t q_off, uint32_t win_r) {
            const auto tc0 = std::chrono::steady_clock::now();
            const uint32_t n_s16 = (win_r + 15u) >> 4;
            const int32_t* __restrict tb_base = top_blocks_host + size_t(q_off) * kQsaBudget;
            const int32_t* __restrict tm_base = tail_meta_host  + size_t(q_off) * 4u;

            uint32_t max_blk = 0u;
            bool is_dense_causal = (cfg_.force_rq == 0u);
            for (uint32_t q = 0u; q < win_r; ++q) {
                const int32_t n_sel   = tm_base[size_t(q) * 4u + 0u];
                const int32_t t_start = tm_base[size_t(q) * 4u + 1u];
                const int32_t t_cnt   = tm_base[size_t(q) * 4u + 2u];
                const uint32_t b = uint32_t(t_start >> 2);
                if (b > max_blk) max_blk = b;
                if (is_dense_causal) {
                    const uint32_t nb = b + (t_cnt > 0 ? 1u : 0u);
                    if (nb > 512u || uint32_t(n_sel) != b) is_dense_causal = false;
                }
            }

            // FAST DENSE CAUSAL WINDOW PATH (pos < 2048, ANY win_r in [1..512]!):
            // Skips bitmap construction completely (~10 us CPU!) and runs smallest exact MME Rq (pads tail with kDummyQPos!).
            if (is_dense_causal) {
                const uint32_t win_rq = (win_r > 128u && cfg_.max_rq >= 256u) ? 256u
                                      : (win_r > 64u  && cfg_.max_rq >= 128u) ? 128u
                                      : (win_r > 32u  && cfg_.max_rq >= 64u)  ? 64u
                                      : (win_r > 16u)                         ? 32u : 16u;
                const uint32_t n_grps = (win_r + win_rq - 1u) / win_rq;
                PlanFamily& fam = family_for(win_rq);
                const uint32_t bpt = fam.blks_per_tile;
                constexpr size_t kU64PerRow = kMaskWordsRow / 2u;

                for (uint32_t g = 0u; g < n_grps; ++g) {
                    if (cur_slot_in_bank >= kSlotsPerBank) flush_cur_bank();
                    MetaSlot& slot = slots_[uint32_t(cur_bank) * kSlotsPerBank + (cur_slot_in_bank++)];
                    int32_t max_qp = -1;
                    uint32_t max_b_g = 0u;
                    for (uint32_t q = 0u; q < win_rq; ++q) {
                        const uint32_t qo = g * win_rq + q;
                        if (qo >= win_r) continue;
                        const int32_t t_start = tm_base[size_t(qo) * 4u + 1u];
                        const int32_t t_cnt   = tm_base[size_t(qo) * 4u + 2u];
                        const int32_t qp      = t_start + t_cnt - 1;
                        if (qp > max_qp) max_qp = qp;
                        const uint32_t b = uint32_t(t_start >> 2) + (t_cnt > 0 ? 1u : 0u);
                        if (b > max_b_g) max_b_g = b;
                    }
                    const uint32_t U = std::max<uint32_t>(1u, max_b_g);
                    const uint32_t nt = std::max<uint32_t>(1u, (U + bpt - 1u) / bpt);
                    const uint32_t U_pad = nt * bpt;
                    for (uint32_t u = 0u; u < U; ++u) slot.h_u_blk_ids[u] = int32_t(u);
                    for (uint32_t u = U; u < U_pad; ++u) slot.h_u_blk_ids[u] = -1;
                    const size_t active_u64 = size_t(U_pad >> 6);
                    uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
                    for (uint32_t q = 0u; q < win_rq; ++q) {
                        const uint32_t qo = g * win_rq + q;
                        uint64_t* __restrict mq = mask64 + size_t(q) * kU64PerRow;
                        if (qo >= win_r) {
                            slot.h_q_pos[q] = kDummyQPos;
                            std::memset(mq, 0, active_u64 * sizeof(uint64_t));
                            continue;
                        }
                        const int32_t t_start = tm_base[size_t(qo) * 4u + 1u];
                        const int32_t t_cnt   = tm_base[size_t(qo) * 4u + 2u];
                        const int32_t qp      = t_start + t_cnt - 1;
                        slot.h_q_pos[q] = int32_t((qo << 20) | (uint32_t(qp) & 0xfffffu));
                        const uint32_t nb = uint32_t(t_start >> 2) + (t_cnt > 0 ? 1u : 0u);
                        const uint32_t full_w = nb >> 6;
                        const uint32_t rem_b  = nb & 63u;
                        for (uint32_t w = 0u; w < full_w; ++w) mq[w] = ~0ull;
                        if (full_w < active_u64) mq[full_w] = rem_b ? ((1ull << rem_b) - 1ull) : 0ull;
                        for (uint32_t w = full_w + 1u; w < active_u64; ++w) mq[w] = 0ull;
                    }
                    record_group(win_rq, U, nt);
                    append_single_wave_to_bank(cur_bank, fam, win_rq, q_off, nt, max_qp, slot,
                                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                }
                const double d_ms = elapsed_ms(tc0);
                st.cpu_union_ms += d_ms;
                if (!in_flight) st.cpu_exposed_ms += d_ms;
                st.used_dense_fast += 1u;
                flush_cur_bank();
                return;
            }

            const uint32_t n_words = (max_blk + 64u) >> 6;
            ensure_bitmap_capacity(n_words, max_blk + 64u);

            std::array<uint16_t, 512> win_perm{};
            win_perm.fill(kDummyQo);
            for (uint32_t q = 0u; q < win_r; ++q) win_perm[q] = uint16_t(q);

            std::array<int32_t, 32> max_qp16{};
            auto build_s16 = [&](std::array<std::vector<uint64_t>, 32>& dst_bmp,
                                 const std::array<uint16_t, 512>& perm,
                                 std::array<int32_t, 32>& dst_max_qp)
            {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                for (int s = 0; s < int(n_s16); ++s) {
                    uint64_t* __restrict lbmp = dst_bmp[s].data();
                    std::memset(lbmp, 0, size_t(n_words) * sizeof(uint64_t));
                    int32_t mq = -1;
                    const uint32_t q0 = uint32_t(s) << 4;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t qo = perm[q0 + i];
                        if (qo >= win_r) continue;
                        const int32_t* __restrict tb = tb_base + size_t(qo) * kQsaBudget;
                        const int32_t* __restrict tm = tm_base + size_t(qo) * 4u;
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
                    dst_max_qp[s] = mq;
                }
            };

            build_s16(slice16_bmp_, win_perm, max_qp16);

            std::array<uint32_t, 32> u16{};
            std::array<uint32_t, 16> u32{};
            std::array<uint32_t, 8>  u64{};
            std::array<uint32_t, 4>  u128{};
            std::array<uint32_t, 2>  u256{};
            uint32_t u512 = 0u;
            reduce_slice16(slice16_bmp_, win_r, n_s16, n_words, u16, u32, u64, u128, u256, u512, true);

            uint32_t win_rq = 16u;
            double best_est = 1e18;
            if (cfg_.force_rq != 0u) {
                win_rq = std::min<uint32_t>(cfg_.force_rq, cfg_.max_rq);
            } else {
                eval_best_rq(win_r, n_s16, u16, u32, u64, u128, u256, u512, win_rq, best_est);
            }

            // EXACT ZERO-APPROXIMATION QUERY-SIMILARITY CLUSTERING (< 10 us 64-query pre-screen gate!):
            // 1. Only considers windows with high local blowup (avg_u16 > 950u -> 0 us on correlated / Drift_Med!).
            // 2. Runs a tiny 64-query subsampled Hamming probe (~8 us!) to detect interleaved multi-regime queries;
            //    skips smoothly-drifting & uniform-random windows in < 10 us (zero false-positive bitmap rebuilds!).
            // 3. ONLY rebuilds 512-query bitmaps & adopts if exact GPU cost drops by > 5%!
            const std::array<std::vector<uint64_t>, 32>* active_s16 = &slice16_bmp_;
            if (cfg_.enable_clustering && win_r == 512u && max_blk >= 2048u) {
                uint32_t sum_u16 = 0u;
                for (uint32_t i = 0; i < 32u; ++i) sum_u16 += u16[i];
                if ((sum_u16 >> 5) > 950u) {
                    uint32_t bin_shift = 0u;
                    while (((max_blk + 1u) >> bin_shift) > 64u) ++bin_shift;
                    auto compute_sig = [&](uint32_t qi) -> uint64_t {
                        uint8_t cnt[64];
                        std::memset(cnt, 0, sizeof(cnt));
                        const int32_t* __restrict tb = tb_base + size_t(qi) * kQsaBudget;
                        const uint32_t n_sel = uint32_t(tm_base[size_t(qi) * 4u + 0u]);
                        for (uint32_t k = 0u; k < n_sel; k += 4u) {
                            ++cnt[(uint32_t(tb[k]) >> bin_shift) & 63u];
                        }
                        uint64_t s = 0ull;
                        for (uint32_t b = 0u; b < 64u; ++b) if (cnt[b] >= 2u) s |= (1ull << b);
                        if (s == 0ull) {
                            for (uint32_t b = 0u; b < 64u; ++b) if (cnt[b] >= 1u) s |= (1ull << b);
                        }
                        return s;
                    };

                    // Stage A: Ultra-fast 64-query pre-screen (~8 us total!)
                    std::array<uint64_t, 512> sig{};
                    for (uint32_t qi = 0u; qi < 64u; ++qi) sig[qi] = compute_sig(qi);
                    uint32_t orig_hd64 = 0u;
                    for (uint32_t i = 0u; i < 63u; ++i) orig_hd64 += uint32_t(__builtin_popcountll(sig[i] ^ sig[i + 1u]));
                    uint32_t perm_hd64 = 0u;
                    {
                        uint8_t rem64[64];
                        for (uint32_t i = 0u; i < 64u; ++i) rem64[i] = uint8_t(i);
                        uint32_t nr = 63u;
                        rem64[0] = rem64[63];
                        uint32_t cur = 0u;
                        for (uint32_t step = 1u; step < 64u; ++step) {
                            const uint64_t sc = sig[cur];
                            uint32_t best_i = 0u, best_d = 1000u;
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint32_t d = uint32_t(__builtin_popcountll(sc ^ sig[rem64[i]]));
                                if (d < best_d) { best_d = d; best_i = i; if (d == 0u) break; }
                            }
                            perm_hd64 += best_d;
                            cur = rem64[best_i];
                            rem64[best_i] = rem64[--nr];
                        }
                    }

                    // Stage B: Only run full 512-query clustering when pre-screen shows > 32% Hamming drop!
                    if (orig_hd64 > 0u && perm_hd64 * 100u < orig_hd64 * 68u) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                        for (int qi = 64; qi < 512; ++qi) {
                            sig[qi] = compute_sig(uint32_t(qi));
                        }
                        std::array<uint16_t, 512> rem{};
                        std::array<uint16_t, 512> cand_perm{};
                        for (uint32_t i = 0; i < 512u; ++i) rem[i] = uint16_t(i);
                        uint32_t n_rem = 512u;
                        uint16_t cur = 0u;
                        cand_perm[0] = 0u;
                        rem[0] = rem[--n_rem];
                        for (uint32_t step = 1u; step < 512u; ++step) {
                            const uint64_t sc = sig[cur];
                            uint32_t best_idx = 0u;
                            uint32_t best_d = 1000u;
                            for (uint32_t i = 0u; i < n_rem; ++i) {
                                const uint16_t qj = rem[i];
                                const uint32_t d = uint32_t(__builtin_popcountll(sc ^ sig[qj]));
                                if (d < best_d) { best_d = d; best_idx = i; if (d == 0u) break; }
                            }
                            cur = rem[best_idx];
                            cand_perm[step] = cur;
                            rem[best_idx] = rem[--n_rem];
                        }

                        std::array<int32_t, 32> p_max_qp16{};
                        build_s16(perm_slice16_bmp_, cand_perm, p_max_qp16);
                        std::array<uint32_t, 32> pu16{}; std::array<uint32_t, 16> pu32{};
                        std::array<uint32_t, 8>  pu64{}; std::array<uint32_t, 4>  pu128{};
                        std::array<uint32_t, 2>  pu256{}; uint32_t pu512 = 0u;
                        reduce_slice16(perm_slice16_bmp_, win_r, n_s16, n_words, pu16, pu32, pu64, pu128, pu256, pu512, false);

                        uint32_t p_rq = win_rq;
                        double p_est = 1e18;
                        if (cfg_.force_rq != 0u) {
                            uint32_t old_u = 0u, new_u = 0u;
                            if      (win_rq == 16u)  { for (uint32_t i=0;i<32;++i) { old_u+=u16[i]; new_u+=pu16[i]; } }
                            else if (win_rq == 32u)  { for (uint32_t i=0;i<16;++i) { old_u+=u32[i]; new_u+=pu32[i]; } }
                            else if (win_rq == 64u)  { for (uint32_t i=0;i<8; ++i) { old_u+=u64[i]; new_u+=pu64[i]; } }
                            else if (win_rq == 128u) { for (uint32_t i=0;i<4; ++i) { old_u+=u128[i]; new_u+=pu128[i]; } }
                            else if (win_rq == 256u) { for (uint32_t i=0;i<2; ++i) { old_u+=u256[i]; new_u+=pu256[i]; } }
                            if (new_u * 100u < old_u * 94u) p_est = 0.0;
                        } else {
                            eval_best_rq(win_r, n_s16, pu16, pu32, pu64, pu128, pu256, pu512, p_rq, p_est);
                        }
                        if (p_est < best_est * 0.95) {
                            win_perm = cand_perm;
                            max_qp16 = p_max_qp16;
                            u16 = pu16; u32 = pu32; u64 = pu64; u128 = pu128; u256 = pu256; u512 = pu512;
                            win_rq = p_rq; best_est = p_est;
                            active_s16 = &perm_slice16_bmp_;
                            st.used_clustering += 1u;
                        }
                    }
                }
            }

            const double p1_ms = elapsed_ms(tc0);
            st.cpu_union_ms += p1_ms;
            if (!in_flight) st.cpu_exposed_ms += p1_ms;

            if (!cfg_.paged && cfg_.force_rq == 0u) {
                const double tpc_items_per_core = double((2u * win_r + 23u) / 24u);
                const double est_tpc_fast = tpc_items_per_core * 148.0 + 90.0;
                if (est_tpc_fast < best_est) {
                    flush_cur_bank(); drain_inflight();
                    run_tpc_fast_slice(q_off, win_r, top_blocks_host, tail_meta_host,
                                       d_top_blocks_dev, d_tail_meta_dev,
                                       d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, st);
                    return;
                }
            }

            const uint32_t slices_per_grp = win_rq >> 4;
            const uint32_t rq_shift = log2_u32(win_rq);
            const uint32_t n_grps = (win_r + win_rq - 1u) / win_rq;
            PlanFamily& fam = family_for(win_rq);
            const uint32_t bpt = fam.blks_per_tile;
            const uint32_t wt  = fam.wave_tiles;

            std::array<uint32_t, 32> grp_u{}, grp_tiles{}, grp_waves{};
            std::array<int32_t, 32>  grp_max_qp{};
            for (uint32_t g = 0u; g < n_grps; ++g) {
                const uint32_t s_lo = g * slices_per_grp;
                const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                int32_t mq = -1;
                for (uint32_t s = s_lo; s < s_hi; ++s) if (max_qp16[s] > mq) mq = max_qp16[s];
                grp_max_qp[g] = mq;
                uint32_t gu = (win_rq == 512u) ? u512 : (win_rq == 256u) ? u256[g] : (win_rq == 128u) ? u128[g]
                            : (win_rq == 64u)  ? u64[g] : (win_rq == 32u) ? u32[g] : u16[g];
                grp_u[g] = gu;
                const uint32_t nt = std::max<uint32_t>(1u, (gu + bpt - 1u) / bpt);
                grp_tiles[g] = nt;
                grp_waves[g] = (nt + wt - 1u) / wt;
            }

            // Unified 2-bank hardware-chained parallel batch builder (constant num_threads(omp_threads_), zero nesting!)
            constexpr size_t kU64PerRow = kMaskWordsRow / 2u;
            const uint32_t first_target = (n_grps >= 2u) ? std::max<uint32_t>(1u, std::min<uint32_t>(8u, n_grps / 4u)) : 1u;

            uint32_t g_cur = 0u;
            bool is_first_batch = true;
            while (g_cur < n_grps) {
                const uint32_t max_g_end = is_first_batch ? std::min<uint32_t>(n_grps, g_cur + first_target) : n_grps;
                is_first_batch = false;

                if (cur_slot_in_bank + grp_waves[g_cur] > kSlotsPerBank) flush_cur_bank();
                uint32_t g_lo = g_cur, g_hi = g_lo, batch_slots = 0u;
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
                { uint32_t acc_s = slot_base; for (uint32_t bi = 0; bi < cnt; ++bi) { grp_slot_off[bi] = acc_s; acc_s += grp_waves[g_lo + bi]; } }

                const auto tcb = std::chrono::steady_clock::now();
                std::array<uint32_t, 32> out_u{};
                std::array<size_t, 32>   out_active_u64{};
                const auto& s16_ref = *active_s16;

                if (!batch_has_mw) {
                    if (omp_threads_ <= 1 || cnt >= uint32_t(omp_threads_)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                        for (int bi = 0; bi < int(cnt); ++bi) {
#ifdef _OPENMP
                            const int tid = (omp_threads_ > 1) ? omp_get_thread_num() : 0;
#else
                            const int tid = 0;
#endif
                            const uint32_t g = g_lo + uint32_t(bi);
                            const uint32_t s_lo = g * slices_per_grp;
                            const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                            const uint64_t* gbmp = (s_hi <= s_lo + 1u) ? s16_ref[s_lo].data() : [&]() {
                                uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t v = s16_ref[s_lo][w];
                                    for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= s16_ref[s][w];
                                    dst_b[w] = v;
                                }
                                return static_cast<const uint64_t*>(dst_b);
                            }();
                            out_u[bi] = fill_slot_from_bitmap_perm_serial(
                                win_rq, win_r, bpt, gbmp, n_words,
                                &win_perm[g * win_rq], tb_base, tm_base,
                                thr_b2u_[tid].data(), slots_[grp_slot_off[bi]]);
                        }
                    } else {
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
                                const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                                const uint64_t* gbmp = nullptr;
                                if (win_rq == 512u && active_s16 == &slice16_bmp_) {
                                    gbmp = merged_bmp_.data();
                                } else if (s_hi <= s_lo + 1u) {
                                    gbmp = s16_ref[s_lo].data();
                                } else {
                                    uint64_t* __restrict dst_b = thr_bmp_[bi].data();
                                    for (uint32_t w = 0u; w < n_words; ++w) {
                                        uint64_t v = s16_ref[s_lo][w];
                                        for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= s16_ref[s][w];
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
                                        b2u[b] = uint16_t(U); u_ids[U] = int32_t(b); ++U;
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
                                const uint32_t qo = win_perm[(g_lo + bi) * win_rq + q];
                                MetaSlot& slot = slots_[grp_slot_off[bi]];
                                uint64_t* __restrict mq = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                std::memset(mq, 0, out_active_u64[bi] * sizeof(uint64_t));
                                if (qo >= win_r) {
                                    slot.h_q_pos[q] = kDummyQPos;
                                    continue;
                                }
                                const int32_t*  __restrict tb   = tb_base + size_t(qo) * kQsaBudget;
                                const int32_t*  __restrict tm   = tm_base + size_t(qo) * 4u;
                                const uint16_t* __restrict rb2u = thr_b2u_[bi].data();

                                const uint32_t n_sel   = uint32_t(tm[0]);
                                const int32_t  t_start = tm[1];
                                const uint32_t t_cnt   = uint32_t(tm[2]);
                                const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
                                slot.h_q_pos[q] = int32_t((qo << 20) | (uint32_t(qp) & 0xfffffu));

                                if (n_sel >= 8u
                                    && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))
                                    && ((rb2u[uint32_t(tb[4])] >> 6) == (rb2u[uint32_t(tb[5])] >> 6))) {
                                    uint32_t cw = rb2u[uint32_t(tb[0])] >> 6;
                                    uint64_t acc = 0ull;
                                    for (uint32_t k = 0u; k < n_sel; ++k) {
                                        const uint32_t u = rb2u[uint32_t(tb[k])];
                                        const uint32_t w = u >> 6;
                                        if (__builtin_expect(w != cw, 0)) { mq[cw] |= acc; cw = w; acc = 0ull; }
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
                    // MULTI-WAVE PARALLEL PATH (single-pass w = u >> 11 scatter, unconditional packed q_pos!)
                    if (omp_threads_ <= 1 || cnt >= uint32_t(omp_threads_)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                        for (int bi = 0; bi < int(cnt); ++bi) {
#ifdef _OPENMP
                            const int tid = (omp_threads_ > 1) ? omp_get_thread_num() : 0;
#else
                            const int tid = 0;
#endif
                            const uint32_t g = g_lo + uint32_t(bi);
                            const uint32_t s_lo = g * slices_per_grp;
                            const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                            const uint64_t* gbmp = (s_hi <= s_lo + 1u) ? s16_ref[s_lo].data() : [&]() {
                                uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t v = s16_ref[s_lo][w];
                                    for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= s16_ref[s][w];
                                    dst_b[w] = v;
                                }
                                return static_cast<const uint64_t*>(dst_b);
                            }();
                            const uint32_t nw = grp_waves[g];
                            const uint32_t tot_t = grp_tiles[g];
                            if (nw == 1u) {
                                out_u[bi] = fill_slot_from_bitmap_perm_serial(
                                    win_rq, win_r, bpt, gbmp, n_words, &win_perm[g * win_rq], tb_base, tm_base,
                                    thr_b2u_[tid].data(), slots_[grp_slot_off[bi]]);
                            } else {
                                auto& ids = thr_mw_ids_[tid]; ids.clear();
                                uint16_t* __restrict b2u = thr_b2u_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t bits = gbmp[w];
                                    const uint32_t base_b = w << 6;
                                    while (bits != 0ull) {
                                        const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                                        const uint32_t b = base_b + tz;
                                        b2u[b] = uint16_t(ids.size()); ids.push_back(int32_t(b));
                                        bits &= bits - 1ull;
                                    }
                                }
                                out_u[bi] = uint32_t(ids.size());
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
                                    const uint32_t qo = win_perm[g * win_rq + q];
                                    if (qo >= win_r) {
                                        for (uint32_t wv = 0u; wv < nw; ++wv) {
                                            w_qp[wv][q] = kDummyQPos;
                                            std::memset(w_m64[wv] + size_t(q) * kU64PerRow, 0, w_u64[wv] * sizeof(uint64_t));
                                        }
                                        continue;
                                    }
                                    const int32_t* __restrict tb = tb_base + size_t(qo) * kQsaBudget;
                                    const int32_t* __restrict tm = tm_base + size_t(qo) * 4u;
                                    const uint32_t n_sel   = uint32_t(tm[0]);
                                    const int32_t  t_start = tm[1];
                                    const uint32_t t_cnt   = uint32_t(tm[2]);
                                    const int32_t  packed  = int32_t((qo << 20) | (uint32_t(t_start + int32_t(t_cnt) - 1) & 0xfffffu));
                                    for (uint32_t wv = 0u; wv < nw; ++wv) {
                                        w_qp[wv][q] = packed;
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
                                const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                                const uint64_t* gbmp = nullptr;
                                if (win_rq == 512u && active_s16 == &slice16_bmp_) {
                                    gbmp = merged_bmp_.data();
                                } else if (s_hi <= s_lo + 1u) {
                                    gbmp = s16_ref[s_lo].data();
                                } else {
                                    uint64_t* __restrict dst_b = thr_bmp_[bi].data();
                                    for (uint32_t w = 0u; w < n_words; ++w) {
                                        uint64_t v = s16_ref[s_lo][w];
                                        for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= s16_ref[s][w];
                                        dst_b[w] = v;
                                    }
                                    gbmp = dst_b;
                                }
                                auto& ids = thr_mw_ids_[bi]; ids.clear();
                                uint16_t* __restrict b2u = thr_b2u_[bi].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t bits = gbmp[w];
                                    const uint32_t base_b = w << 6;
                                    while (bits != 0ull) {
                                        const uint32_t tz = uint32_t(__builtin_ctzll(bits));
                                        const uint32_t b = base_b + tz;
                                        b2u[b] = uint16_t(ids.size()); ids.push_back(int32_t(b));
                                        bits &= bits - 1ull;
                                    }
                                }
                                out_u[bi] = uint32_t(ids.size());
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
                                const uint32_t qo = win_perm[g * win_rq + q];
                                const uint32_t nw = grp_waves[g];
                                const uint32_t s0 = grp_slot_off[bi];
                                if (qo >= win_r) {
                                    for (uint32_t wv = 0u; wv < nw; ++wv) {
                                        MetaSlot& sl = slots_[s0 + wv];
                                        sl.h_q_pos[q] = kDummyQPos;
                                        uint64_t* mq = reinterpret_cast<uint64_t*>(sl.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                        std::memset(mq, 0, grp_w_u64[bi][wv] * sizeof(uint64_t));
                                    }
                                    continue;
                                }
                                const int32_t*  __restrict tb   = tb_base + size_t(qo) * kQsaBudget;
                                const int32_t*  __restrict tm   = tm_base + size_t(qo) * 4u;
                                const uint16_t* __restrict rb2u = thr_b2u_[bi].data();

                                const uint32_t n_sel   = uint32_t(tm[0]);
                                const int32_t  t_start = tm[1];
                                const uint32_t t_cnt   = uint32_t(tm[2]);
                                const int32_t  packed  = int32_t((qo << 20) | (uint32_t(t_start + int32_t(t_cnt) - 1) & 0xfffffu));
                                for (uint32_t wv = 0u; wv < nw; ++wv) {
                                    MetaSlot& sl = slots_[s0 + wv];
                                    sl.h_q_pos[q] = packed;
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
                    const uint32_t U = out_u[bi];
                    const uint32_t tot_t = grp_tiles[g];
                    const uint32_t nw = grp_waves[g];
                    record_group(win_rq, U, tot_t);
                    if (nw > 1u) st.multi_wave_count += 1u;
                    append_wave_plans(cur_bank, fam, win_rq, q_off, grp_max_qp[g],
                                      tot_t, nw, &slots_[grp_slot_off[bi]]);
                }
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
        uint32_t Rq, uint32_t n_tiles, uint32_t q_mode,
        bool is_first_chunk, bool is_last_chunk, bool mask_hi16,
        const SramLayout& lay, const ep4_direct::MmeTemplate& m_qk, const ep4_direct::MmeTemplate& m_pv,
        bool host_code, uint32_t win_r_dim)
    {
        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        pl->set_host_code(host_code);

        const uint32_t Ck = lay.ck;
        const uint32_t bpt = Ck >> 2;
        const uint32_t tile_shift = log2_u32(bpt);
        const uint32_t rows = kAttnGqaGroup * Rq;
        const uint32_t tpc_grid_sm = 4u * Rq;
        const uint64_t tile_bytes = 2ull * uint64_t(Ck) * kAttnD * 2ull;
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;

        // Stage 0: Selective Split-Gather pipelining!
        //   - For Rq >= 32 && n_tiles >= 3: gather(tile 0 + Q + mask) -> sob 0, unlocking QK(0) immediately
        //     while gather(tiles 1..n-1, q_mode=5) overlaps 100% with QK(0) -> both signal sob 1!
        //   - For Rq <= 16 or n_tiles <= 2: single gather(0..n-1) -> sob 0 (avoids extra TPC launch/patch cost!).
        const bool do_split_gather = (Rq >= 32u && n_tiles >= 3u);
        auto emit_gather = [&](uint32_t g_q_mode, uint32_t g_tile_off, uint32_t g_n_tiles, int sig_sob) {
            ep4_direct::DirectTpcTensor t_qin = cfg_.q_grouped
                ? t4(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, cfg_.grouped_q_r, kAttnHkv)
                : t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnHq, win_r_dim);
            const uint32_t cfg_word = (g_q_mode & 0xffu) | ((g_n_tiles & 0xffu) << 8)
                                    | ((tile_shift & 0xfu) << 16) | ((g_tile_off & 0xffu) << 20);
            if (cfg_.paged) {
                std::array<ep4_direct::DirectTpcTensor, 13> tg = {
                    t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                    t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                    t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  n_tiles * bpt),
                    t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  Rq),
                    t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                    t_qin,
                    t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  cfg_.max_pages_per_slot, cfg_.max_slots),
                    t4(lay.s_k_gath,      ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles),
                    t4(lay.s_v_gath,      ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles),
                    t2(lay.s_blk_ids,     ep4_direct::DType::I32,  bpt, n_tiles),
                    t4(lay.s_q_slice,     ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, Rq, kAttnHkv),
                    t1(lay.s_q_pos,       ep4_direct::DType::I32,  Rq),
                    t2(lay.s_q_blk_mask,  ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                };
                std::array<int, 13> ptg = (g_q_mode == 5u)
                    ? std::array<int, 13>{0, 1, 2, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1}
                    : std::array<int, 13>{0, 1, 2,  3,  4,  5, 8, -1, -1, -1, -1, -1, -1};
                std::array<uint32_t, 6> sg = {Rq, 0u, cfg_word, 0u, kl_u32_, 0u};
                std::array<int, 6> stg = (g_q_mode == 5u)
                    ? std::array<int, 6>{-1, -1, -1, 1, -1, 3}
                    : std::array<int, 6>{-1,  0, -1, 1, -1, 3};
                pl->add_tpc(isa_gather_, tg, sg, g_n_tiles * bpt, 24u, -1, 0u, sig_sob, 0xf, ptg, stg);
            } else {
                std::array<ep4_direct::DirectTpcTensor, 12> tg = {
                    t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                    t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                    t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  n_tiles * bpt),
                    t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  Rq),
                    t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                    t_qin,
                    t4(lay.s_k_gath,      ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles),
                    t4(lay.s_v_gath,      ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles),
                    t2(lay.s_blk_ids,     ep4_direct::DType::I32,  bpt, n_tiles),
                    t4(lay.s_q_slice,     ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, Rq, kAttnHkv),
                    t1(lay.s_q_pos,       ep4_direct::DType::I32,  Rq),
                    t2(lay.s_q_blk_mask,  ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                };
                std::array<int, 12> ptg = (g_q_mode == 5u)
                    ? std::array<int, 12>{0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1}
                    : std::array<int, 12>{0, 1, 2,  3,  4,  5, -1, -1, -1, -1, -1, -1};
                std::array<uint32_t, 5> sg = {Rq, 0u, cfg_word, 0u, kl_u32_};
                std::array<int, 5> stg = (g_q_mode == 5u)
                    ? std::array<int, 5>{-1, -1, -1, 1, -1}
                    : std::array<int, 5>{-1,  0, -1, 1, -1};
                pl->add_tpc(isa_gather_, tg, sg, g_n_tiles * bpt, 24u, -1, 0u, sig_sob, 0xf, ptg, stg);
            }
        };
        if (do_split_gather) {
            emit_gather(q_mode, 0u, 1u, 0);
            emit_gather(5u, 1u, n_tiles - 1u, 1);
        } else {
            emit_gather(q_mode, 0u, n_tiles, 0);
        }
        const uint32_t sob1_target = do_split_gather ? (24u + sc_qk) : sc_qk;

        auto emit_fused_step = [&](
            uint32_t sm_tile, uint32_t sm_buf, uint32_t pv_buf,
            bool do_pv, bool is_pv_first, bool do_sm, bool is_sm_first, bool is_pv_final,
            int wait_sob, uint32_t wait_target, int sig_sob)
        {
            const uint64_t sp_addr = lay.s_sp[sm_buf];
            std::array<ep4_direct::DirectTpcTensor, 12> tf = {
                t3(sp_addr,             ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
                t1(lay.s_q_pos,         ep4_direct::DType::I32,  Rq),
                t2(lay.s_blk_ids,       ep4_direct::DType::I32,  bpt, n_tiles),
                t2(lay.s_q_blk_mask,    ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                t3(lay.s_pv[pv_buf],    ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                t2(lay.s_alpha[pv_buf], ep4_direct::DType::F32,  64u, 4u * Rq),
                t2(dummy_hbm_.addr(),   ep4_direct::DType::BF16, kAttnODim, win_r_dim),
                t3(sp_addr,             ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
                t2(lay.s_ml,            ep4_direct::DType::F32,  64u, 4u * Rq),
                t2(lay.s_alpha[sm_buf], ep4_direct::DType::F32,  64u, 4u * Rq),
                t3(lay.s_oacc,          ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                t2(dummy_hbm_.addr(),   ep4_direct::DType::BF16, kAttnODim, win_r_dim),
            };
            std::array<int, 12> ptf = {
                -1, -1, -1, -1, -1, -1, is_pv_final ? 6 : -1,
                -1, -1, -1, -1, is_pv_final ? 7 : -1
            };
            const uint32_t fl = (is_sm_first ? 1u : 0u) | (mask_hi16 ? 2u : 0u) | (do_pv ? 4u : 0u)
                              | (is_pv_first ? 8u : 0u) | (do_sm ? 16u : 0u) | (is_pv_final ? 32u : 0u);
            std::array<uint32_t, 3> sf = {kl_u32_, sm_tile, fl};
            std::array<int, 3> stf = {-1, -1, is_pv_final ? 2 : -1};
            pl->add_tpc(isa_fused_step_, tf, sf, tpc_grid_sm, 24u, wait_sob, wait_target, sig_sob, 0xf, ptf, stf);
        };

        if (n_tiles == 1u) {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sc_qk, 2);
            pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath, lay.s_pv[0], 0ull, 2, 24u, 3);
            emit_fused_step(0u, 0u, 0u, true, is_first_chunk, false, false, is_last_chunk, 3, sc_pv, -1);
            pl->prepare();
            if (!pl->is_host_code()) pl->pin_shadow();
            return pl;
        }

        if (lay.double_buf) {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sob1_target, 2);
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + tile_bytes, lay.s_sp[1], 0ull, 1, sob1_target, 2);

            int sob = 3;
            int prev_sob = 2;
            uint32_t prev_target = 24u + sc_qk;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t cur  = t & 1u;
                const uint32_t prev = (t - 1u) & 1u;
                // Explicit cross-MME0/MME1 WAR barrier on in-place lay.s_sp[prev]: m_pv splits across MME0/MME1
                // by kv_head while m_qk splits by K-columns across both kv_heads on Q8/Q16/Q32/Q128/Q512!
                if (t + 1u < n_tiles) {
                    const int pv_sob  = sob++;
                    const int cur_sob = sob++;
                    emit_fused_step(t, cur, cur, (t >= 2u), (is_first_chunk && t == 2u), true, false, false,
                                    prev_sob, prev_target, cur_sob);
                    pl->add_mme(m_pv, lay.s_sp[prev], lay.s_v_gath + uint64_t(t - 1u) * tile_bytes,
                                lay.s_pv[prev], 0ull, prev_sob, prev_target, pv_sob);
                    pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + uint64_t(t + 1u) * tile_bytes,
                                lay.s_sp[prev], 0ull, pv_sob, sc_pv, cur_sob);
                    prev_sob    = cur_sob;
                    prev_target = 24u + sc_qk;
                } else {
                    const int cur_sob = sob++;
                    emit_fused_step(t, cur, cur, (t >= 2u), (is_first_chunk && t == 2u), true, false, false,
                                    prev_sob, prev_target, cur_sob);
                    pl->add_mme(m_pv, lay.s_sp[prev], lay.s_v_gath + uint64_t(t - 1u) * tile_bytes,
                                lay.s_pv[prev], 0ull, prev_sob, prev_target, cur_sob);
                    prev_sob    = cur_sob;
                    prev_target = 24u + sc_pv;
                }
            }
            const uint32_t p_prev = (n_tiles - 2u) & 1u;
            const uint32_t p_last = (n_tiles - 1u) & 1u;
            const int ep_sob = sob++;
            emit_fused_step(0u, p_prev, p_prev, true, (is_first_chunk && n_tiles == 2u), false, false, false,
                            prev_sob, prev_target, ep_sob);
            pl->add_mme(m_pv, lay.s_sp[p_last], lay.s_v_gath + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[p_last], 0ull, prev_sob, prev_target, ep_sob);
            emit_fused_step(0u, p_last, p_last, true, false, false, false, is_last_chunk, ep_sob, 24u + sc_pv, -1);
        } else {
            pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath, lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_step(0u, 0u, 0u, false, false, true, is_first_chunk, false, 1, sob1_target, 2);
            int sob = 3;
            int prev_step_sob = 2;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const int sob_pv   = sob++;
                const int sob_qk   = sob++;
                const int sob_step = sob++;
                pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath + uint64_t(t - 1u) * tile_bytes,
                            lay.s_pv[0], 0ull, prev_step_sob, 24u, sob_pv);
                pl->add_mme(m_qk, lay.s_q_slice, lay.s_k_gath + uint64_t(t) * tile_bytes,
                            lay.s_sp[0], 0ull, sob_pv, sc_pv, sob_qk);
                emit_fused_step(t, 0u, 0u, true, (is_first_chunk && t == 1u), true, false, false,
                                sob_qk, sc_qk, sob_step);
                prev_step_sob = sob_step;
            }
            const int final_pv_sob = sob++;
            pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[0], 0ull, prev_step_sob, 24u, final_pv_sob);
            emit_fused_step(0u, 0u, 0u, true, false, false, false, is_last_chunk, final_pv_sob, sc_pv, -1);
        }

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        return pl;
    }

    // Notice win_q_off is the WINDOW base offset (since q_orig in [0..win_r-1] is packed in q_pos >> 20!)
    void patch_chunk_plan(
        ep4_direct::DirectPlan& pl, uint32_t win_q_off, int32_t max_q_pos,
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
            pl.patch_srf(0, win_q_off);
        } else {
            pl.patch_addr(5, d_q + uint64_t(win_q_off) * kAttnODim * 2ull);
            pl.patch_srf(0, 0u);
        }
        pl.patch_srf(1, uint32_t(max_q_pos));
        if (cfg_.paged) {
            pl.patch_addr(8, cur_page_table_);
            pl.patch_srf(3, cur_slot_id_);
        }
        if (is_last_chunk) {
            const uint64_t win_row_bytes = uint64_t(win_q_off) * kAttnODim * 2ull;
            pl.patch_addr(6, skip_gate ? dummy_hbm_.addr() : (d_gate + win_row_bytes));
            pl.patch_addr(7, d_out + win_row_bytes);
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
    uint32_t kl_u32_    = 0u;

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

    ep4_direct::DeviceMem dummy_hbm_{}, tpc_tb_hbm_{}, tpc_tm_hbm_{}, meta_hbm_{};
    void*    meta_host_raw_ = nullptr;
    uint64_t meta_pcie_va_  = 0ull;
    std::array<MetaSlot, kTotalSlots> slots_{};

    std::array<std::vector<ep4_direct::DirectPlan*>, 2>               bank_chains_{};
    std::array<std::vector<ep4_direct::DirectRuntime::UploadSpan>, 2> bank_uploads_{};

    std::array<std::vector<uint64_t>, 32> slice16_bmp_{};
    std::array<std::vector<uint64_t>, 32> perm_slice16_bmp_{};
    std::array<std::vector<uint64_t>, 8>  thr_bmp_{};
    std::array<std::vector<uint16_t>, 8>  thr_b2u_{};
    std::vector<uint64_t> merged_bmp_;
    std::vector<uint16_t> bmp_blk_to_u_;

    std::vector<uint16_t> r8_seen_gen_, r8_blk_to_u_;
    uint16_t              r8_gen_ = 0u;
    uint32_t              r8_slot_ = 0u;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, 5> r8_plans_{};

    std::array<std::vector<int32_t>, 8> thr_mw_ids_{};
    std::vector<int32_t>  dl_top_blocks_, dl_tail_meta_;
    uint64_t              cur_page_table_ = 0ull;
    uint32_t              cur_slot_id_    = 0u;

    PlanFamily fam8_{}, fam16_{}, fam32_{}, fam64_{}, fam128_{}, fam256_{}, fam512_{};
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>> tpc_fast_plans_;
};

}  // namespace qwen4_direct
