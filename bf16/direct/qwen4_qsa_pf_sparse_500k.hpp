// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Zero-Decay 500K QSA Sparse-Prefill + R=8 Decode Engine (`Qwen4QsaPrefillSparse500k`)
//
// Warroom Pillar 1 Breakthroughs over Qwen4QsaPrefillSparseV2:
//   1. Native 524,288-token (500K, scalable to 1M+) Support (Contiguous AND Dynamic Paged KV!):
//        - Fixes >256K uint16 block-ID overflow via SRF `blk_base = max(0, min_q_blk - 1)` relative shift.
//        - Separate 32-bit `q_meta[Rq_pad, 2]` (`y=0: qp`, `y=1: q_orig`) eliminates the 2048-query packing cap!
//        - Parameterized `page_table[max_pages, max_slots]` (`max_pages = 2048` for 524,288 tokens).
//   2. Double-Buffered Cross-Group Mega-Plan Pipelining (`gather(g+1) || PV(g, last)` + `QK(g+1, 0..1) || epi(g)`):
//        - Packs K = 4..8 groups of Rq in {16, 32, 64} into ONE DirectPlan with 2 SRAM KV banks (<= 38.3 MiB!).
//        - Hides 100% of QK + PV MME latency behind TPC and eliminates inter-group global drains!
//   3. Zero-`s_oacc` 2-Tile Fused Epilogue (`pv_epi_2buf`):
//        - Eliminates the trailing `pv_acc(0)` TPC stage + `s_oacc` round-trip on all 2-tile Full groups!
//   4. Wide 4K-16K Exact Hierarchical Clustering (`256-bit 1/8-subsampled Bloom` + Parallel Recursive Bisection):
//        - Context-length invariant from 8K -> 500K (fixes 64-bin saturation!), ~0.15-0.35 ms on 8 OMP threads,
//          zero approximation, strictly cost-gated per 512-query subtree!
//   5. SW_L0CS Streaming Gather + 1-Ahead Pipelined Page-Table Resolution (`qsa500k_pf_gather[_paged].o`).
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
#include <future>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4_direct {

class Qwen4QsaPrefillSparse500k {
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
    static constexpr uint32_t kSlotsPerBank  = 192u;
    static constexpr uint32_t kTotalSlots    = 2u * kSlotsPerBank;
    static constexpr size_t   kBankMetaBytes = 12u * 1024u * 1024u; // 12 MiB contiguous per bank -> 1 single DMA!
    static constexpr uint32_t kR8Slots       = 32u;
    static constexpr uint32_t kDummyQo       = 0xffffffffu;

    struct Config {
        uint32_t kv_cap            = 524288u; // 500K native!
        uint32_t max_pages         = 2048u;   // 2048 * 256 = 524,288 tokens!
        uint64_t sram_base         = 0ull;    // 0 -> rt.sram_base() + 7 MiB
        uint32_t max_rq            = 256u;    // {64, 128, 256, 512}
        uint32_t max_mega_r        = 16384u;  // max queries per wide-clustered call (flat Q/gate/out OOB dim)
        bool     q_grouped         = false;
        uint32_t grouped_q_r       = 512u;
        bool     eager_all         = false;
        std::string kernels_dir    = qwen4_direct::bf16_path("kernels/build_qsa500k");
        std::string tpc_fast_dir   = qwen4_direct::bf16_path("kernels/build");
        std::string mme_desc_dir   = qwen4_direct::bf16_path("direct/mme_descs_qsapf_v2");
        uint32_t force_rq          = 0u;      // 0 = auto; 16/32/64/128/256/512 = force MME Rq
        bool     use_host_code     = true;    // true = zero-PDMA host-mapped ECB (Card 6 A/B: -2 us/tok @ 131K-500K!)
        bool     enable_clustering   = true;    // wide 4K-16K MinHash-32 OPH recursive-bisection clustering!
        bool     enable_mega_plan    = true;    // double-buffered cross-group Mega-Plan for Rq in {16, 32, 64, 128}!
        bool     enable_multiwave_pp = true;    // double-buffered multi-wave ping-pong streaming for Q16/Q32/Q64/Q128!
        bool     enable_qsort        = false;   // optional fine Q-SORT (see qsort_mode: 0=off, 1=fine, 2=coarse8)
        uint32_t qsort_mode          = 0u;      // 0=off (or enable_qsort->1), 1=fine (2*Rq+1), 2=coarse8 (page-friendly!)
        bool     use_step8           = true;    // Wave 5 8-head kvg-wide step8_core + step8_epi (-35%..45% TPC!)
        bool     paged               = false;
        uint32_t max_slots           = 64u;
    };

    struct RunStats {
        double   cpu_union_ms          = 0.0;
        double   cpu_exposed_ms        = 0.0;
        double   device_wait_ms        = 0.0;
        double   total_ms              = 0.0;
        uint32_t groups_r512           = 0;
        uint32_t groups_r256           = 0;
        uint32_t groups_r128           = 0;
        uint32_t groups_r64            = 0;
        uint32_t groups_r32_split      = 0;
        uint32_t groups_r16            = 0;
        uint32_t multi_wave_count      = 0;
        uint32_t total_u_blocks        = 0;
        uint32_t total_mme_tiles       = 0;
        uint32_t max_u_blocks          = 0;
        uint32_t used_tpc_fast         = 0;
        uint32_t chain_submits         = 0;
        uint32_t used_clustering       = 0;
        uint32_t used_dense_fast       = 0;
        uint32_t mega_plans_launched   = 0;
        uint32_t wide_clusters_adopted = 0;
    };

    Qwen4QsaPrefillSparse500k(ep4_direct::DirectRuntime& rt, const Config& cfg)
        : rt_(rt), cfg_(cfg)
    {
        if (cfg_.kv_cap == 0 || (cfg_.kv_cap & 3u) != 0u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse500k: kv_cap must be positive multiple of 4");
        }
        if (cfg_.max_rq != 64u && cfg_.max_rq != 128u && cfg_.max_rq != 256u && cfg_.max_rq != 512u) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse500k: max_rq must be one of {64, 128, 256, 512}");
        }
        if (cfg_.max_pages == 0u || (!cfg_.paged && cfg_.max_pages < (cfg_.kv_cap >> 8))) {
            cfg_.max_pages = cfg_.kv_cap >> 8;
        }
        if (cfg_.max_mega_r < 512u) cfg_.max_mega_r = 512u;

        use_host_code_ = cfg_.use_host_code;
        if (const char* env_hc = std::getenv("QWEN4_QSAPF_HOST_CODE")) {
            use_host_code_ = (std::atoi(env_hc) != 0);
        }
        use_step8_ = cfg_.use_step8;
        if (const char* env_s8 = std::getenv("QWEN4_QSAPF_STEP8")) {
            use_step8_ = (std::atoi(env_s8) != 0);
        }
        if (cfg_.qsort_mode == 0u && cfg_.enable_qsort) cfg_.qsort_mode = 1u;
        if (const char* env_qs = std::getenv("QWEN4_QSAPF_QSORT")) {
            cfg_.qsort_mode = uint32_t(std::max(0, std::atoi(env_qs)));
            cfg_.enable_qsort = (cfg_.qsort_mode != 0u);
        }
        if (const char* env_rq = std::getenv("QWEN4_QSAPF_FORCE_RQ")) {
            const int rqv = std::atoi(env_rq);
            if (rqv > 0) cfg_.force_rq = uint32_t(rqv);
        }
#ifdef _OPENMP
        omp_threads_ = std::min<int>(8, std::max<int>(1, omp_get_max_threads()));
#else
        omp_threads_ = 1;
#endif
        scale_u32_ = f32_bits(0.0625f);
        kl_u32_    = f32_bits(0.0625f * 1.4426950408889634f);

        // 1. Load 500K TPC ELFs (from isolated build_qsa500k/)
        const uint64_t isa_copy_q_flush = rt_.load_tpc_elf(cfg_.kernels_dir + "/qsa500k_copy_q.o");
        isa_gather_     = rt_.load_tpc_elf(cfg_.kernels_dir + (cfg_.paged ? "/qsa500k_pf_gather_paged.o"
                                                                          : "/qsa500k_pf_gather.o"));
        isa_fused_step_ = rt_.load_tpc_elf(cfg_.kernels_dir + "/qsa500k_pf_fused_step.o");
        if (use_step8_) {
            isa_step8_core_ = rt_.load_tpc_elf(cfg_.kernels_dir + "/qsa500k_pf_step8_core.o");
            isa_step8_epi_  = rt_.load_tpc_elf(cfg_.kernels_dir + "/qsa500k_pf_step8_epi.o");
        }

        // 2. Load BF16-QK + F32-PV MME templates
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

        // 3. Carve SRAM layouts (reserve 8 KiB at arena_base for active slot's page_table + layouts <= 39.6 MiB!)
        const uint64_t arena_base = cfg_.sram_base ? cfg_.sram_base : (rt_.sram_base() + 7ull * 1024ull * 1024ull);
        s_pt_slot_ = (arena_base + 255ull) & ~255ull;
        const uint64_t pt_bytes = uint64_t(cfg_.max_pages) * sizeof(int32_t);
        const uint64_t lay_base = (s_pt_slot_ + pt_bytes + 255ull) & ~255ull;
        auto build_layout = [&](SramLayout& lay, uint32_t Rq, uint32_t Ck, uint32_t sram_tiles,
                                bool double_buf, uint32_t kv_banks, uint32_t mega_bank_tiles,
                                bool shared_q_slice = false) -> uint64_t
        {
            uint64_t sb = lay_base;
            auto salloc = [&](uint64_t bytes) -> uint64_t {
                sb = (sb + 255ull) & ~255ull;
                const uint64_t a = sb;
                sb += bytes;
                if (sb > rt_.sram_base() + rt_.sram_size()) {
                    throw std::runtime_error("Qwen4QsaPrefillSparse500k: SRAM overflow");
                }
                return a;
            };
            const uint32_t bpt    = Ck >> 2;
            const uint32_t rq_pad = std::max<uint32_t>(64u, Rq);
            lay.double_buf       = double_buf;
            lay.ck               = Ck;
            lay.sram_tiles       = sram_tiles;
            lay.kv_banks         = kv_banks;
            lay.mega_bank_tiles  = mega_bank_tiles;
            lay.s_sp[0]          = salloc(2ull * 8ull * Rq * Ck * 2ull);
            lay.s_sp[1]          = double_buf ? salloc(2ull * 8ull * Rq * Ck * 2ull) : lay.s_sp[0];
            lay.s_pv[0]          = salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_pv[1]          = double_buf ? salloc(2ull * 8ull * Rq * kAttnD * 4ull) : lay.s_pv[0];
            lay.s_oacc           = salloc(2ull * 8ull * Rq * kAttnD * 4ull);
            lay.s_ml             = salloc(64ull * 4ull * Rq * 4ull);
            lay.s_alpha[0]       = salloc(64ull * 4ull * Rq * 4ull);
            lay.s_alpha[1]       = double_buf ? salloc(64ull * 4ull * Rq * 4ull) : lay.s_alpha[0];

            const uint32_t tiles_per_bank = (kv_banks == 2u) ? mega_bank_tiles : sram_tiles;
            for (uint32_t bk = 0u; bk < kv_banks; ++bk) {
                lay.s_q_slice[bk]    = (bk == 0u || !shared_q_slice)
                                     ? salloc(2ull * 8ull * Rq * kAttnD * 2ull) : lay.s_q_slice[0];
                lay.s_blk_ids[bk]    = salloc(uint64_t(tiles_per_bank) * bpt * 4ull);
                lay.s_q_meta[bk]     = salloc(5ull * rq_pad * 4ull); // y=0..3: qp,qo,nz_lo,nz_hi; y=4: blk_base!
                lay.s_q_blk_mask[bk] = salloc(uint64_t(kMaskWordsRow) * Rq * 4ull);
                lay.s_k_gath[bk]     = salloc(uint64_t(tiles_per_bank) * 2ull * Ck * kAttnD * 2ull);
                lay.s_v_gath[bk]     = salloc(uint64_t(tiles_per_bank) * 2ull * Ck * kAttnD * 2ull);
            }
            if (kv_banks == 1u) {
                lay.s_q_slice[1]    = lay.s_q_slice[0];
                lay.s_blk_ids[1]    = lay.s_blk_ids[0];
                lay.s_q_meta[1]     = lay.s_q_meta[0];
                lay.s_q_blk_mask[1] = lay.s_q_blk_mask[0];
                lay.s_k_gath[1]     = lay.s_k_gath[0];
                lay.s_v_gath[1]     = lay.s_v_gath[0];
            }
            return sb - arena_base;
        };

        uint64_t max_used = 0ull;
        if (has_r8_mme_) max_used = std::max(max_used, build_layout(lay8_, 8u, 2048u, 4u, true, 1u, 0u));
        // Q16 (35.3 MiB) & Q32 (38.5 MiB) fit TWO full 4-tile (2048-blk!) KV banks -> 100% Mega-Plan + MultiWave PP!
        max_used = std::max(max_used, build_layout(lay16_, 16u, 2048u, 4u, true, 2u, 4u));
        max_used = std::max(max_used, build_layout(lay32_, 32u, 2048u, 4u, true, 2u, 4u));
        // Q64 single-group layout (27.7 MiB, 4 tiles) + Q64 2-bank layout (36.8 MiB, 2x 3-tile banks)!
        max_used = std::max(max_used, build_layout(lay64_,      64u, 2048u, 4u, true, 1u, 0u));
        max_used = std::max(max_used, build_layout(lay64_mega_, 64u, 2048u, 3u, true, 2u, 3u));
        // Q128 single-group (39.4 MiB, 4 tiles) + Q128 2-bank Mega-Plan & MultiWave PP (40.45 MiB <= 40.99 MiB avail!)
        const uint64_t avail_sram = (rt_.sram_base() + rt_.sram_size()) - lay_base;
        const bool q128_sep_q = (avail_sram >= 42500000ull);
        if (cfg_.max_rq >= 128u) {
            max_used = std::max(max_used, build_layout(lay128_,      128u, 2048u, 4u, true, 1u, 0u));
            max_used = std::max(max_used, build_layout(lay128_mega_, 128u, 2048u, 2u, true, 2u, 2u, /*shared_q_slice=*/!q128_sep_q));
        }
        if (cfg_.max_rq >= 256u) max_used = std::max(max_used, build_layout(lay256_, 256u, 1024u, 4u, true, 1u, 0u));
        if (cfg_.max_rq >= 512u) max_used = std::max(max_used, build_layout(lay512_, 512u,  512u, 8u, false, 1u, 0u));
        sram_used_bytes_ = max_used;

        // One-time 24-TPC I-cache invalidation barrier after load_tpc_elf() so runtime plans safely use tpc_cmd=0xe
        // (dcache|lcache|tcache, skipping per-stage icache_invalidate while guaranteeing 100% L0 scalar/vector coherency!).
        {
            ep4_direct::DirectPlan fpl(rt_);
            std::array<ep4_direct::DirectTpcTensor, 2> ft = {
                t2(lay16_.s_sp[0], ep4_direct::DType::BF16, 512u, 24u),
                t2(lay16_.s_sp[0], ep4_direct::DType::BF16, 512u, 24u),
            };
            fpl.add_tpc(isa_copy_q_flush, ft, std::array<uint32_t, 0>{}, 24u, 24u, -1, 0u, -1, 0x10fu);
            fpl.prepare();
            (void)fpl.run();
        }

        dummy_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), 4096ull);

        // 4a. Prefill metadata banks: 2 x 12 MiB contiguous pinned HostMem -> HBM (tight dynamic per-Rq packing!)
        //     Every flush uploads ONE single contiguous synMemCopyAsync instead of 40-100 scattered spans!
        //     Layout per packed slot (256B-aligned; 20 KiB for Q32, 28 KiB for Q64, 45 KiB for Q128):
        //       [0      .. 8192)              u_blk_ids[2048]  I32 (8192 B)
        //       [8192   .. 12288)             q_meta[2 * 512]  I32 (4096 B)
        //       [12288  .. 12288 + Rq*256)    q_blk_mask[Rq*64] U32
        constexpr size_t kTotalMeta = 2u * kBankMetaBytes;
        const bool force_pcie_pf = (std::getenv("QWEN4_FORCE_PCIE_META") != nullptr) &&
                                   (std::atoi(std::getenv("QWEN4_FORCE_PCIE_META")) != 0);
        if (force_pcie_pf) {
            if (::posix_memalign(&meta_host_raw_, 4096, kTotalMeta) != 0 || !meta_host_raw_) {
                throw std::runtime_error("Qwen4QsaPrefillSparse500k: posix_memalign failed");
            }
            std::memset(meta_host_raw_, 0, kTotalMeta);
            meta_pcie_va_ = rt_.map_host_pcie(meta_host_raw_, kTotalMeta);
        }
        uint8_t* pf_host_base = nullptr;
        uint64_t pf_dev_base  = 0ull;
        if (meta_pcie_va_ != 0ull) {
            use_hbm_meta_prefill_ = false;
            pf_host_base = static_cast<uint8_t*>(meta_host_raw_);
            pf_dev_base  = meta_pcie_va_;
        } else {
            use_hbm_meta_prefill_ = true;
            meta_host_pinned_ = ep4_direct::HostMem(rt_.device_id(), kTotalMeta);
            std::memset(meta_host_pinned_.data(), 0, kTotalMeta);
            meta_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), kTotalMeta);
            pf_host_base = meta_host_pinned_.as<uint8_t>();
            pf_dev_base  = meta_hbm_.addr();
        }
        for (int b = 0; b < 2; ++b) {
            bank_host_base_[b] = pf_host_base + size_t(b) * kBankMetaBytes;
            bank_dev_base_[b]  = pf_dev_base  + uint64_t(b) * kBankMetaBytes;
            bank_meta_off_[b]  = 0u;
        }

        // 4b. Dedicated 0-sync PCIe ring for async `prepare_decode_r8` (32 slots x 16 KiB = 512 KiB!)
        constexpr size_t kR8SlotBytes = 16384u;
        constexpr size_t kR8TotalMeta = size_t(kR8Slots) * kR8SlotBytes;
        if (::posix_memalign(&r8_meta_host_raw_, 4096, kR8TotalMeta) != 0 || !r8_meta_host_raw_) {
            throw std::runtime_error("Qwen4QsaPrefillSparse500k: r8 posix_memalign failed");
        }
        std::memset(r8_meta_host_raw_, 0, kR8TotalMeta);
        if (std::getenv("QWEN4_NO_PCIE_META") == nullptr) {
            r8_meta_pcie_va_ = rt_.map_host_pcie(r8_meta_host_raw_, kR8TotalMeta);
        }
        if (r8_meta_pcie_va_ == 0ull) {
            r8_meta_hbm_ = ep4_direct::DeviceMem(rt_.device_id(), kR8TotalMeta);
        }
        const uint64_t r8_dev_base = r8_meta_pcie_va_ ? r8_meta_pcie_va_ : r8_meta_hbm_.addr();
        for (uint32_t s = 0; s < kR8Slots; ++s) {
            auto* hbase = static_cast<uint8_t*>(r8_meta_host_raw_) + size_t(s) * kR8SlotBytes;
            const uint64_t dbase = r8_dev_base + uint64_t(s) * kR8SlotBytes;
            r8_slots_[s].h_u_blk_ids  = reinterpret_cast<int32_t*>(hbase + 0u);
            r8_slots_[s].h_q_meta     = reinterpret_cast<int32_t*>(hbase + 8192u);
            r8_slots_[s].h_q_blk_mask = reinterpret_cast<uint32_t*>(hbase + 12288u);
            r8_slots_[s].d_u_blk_ids  = dbase + 0ull;
            r8_slots_[s].d_q_meta     = dbase + 8192ull;
            r8_slots_[s].d_q_blk_mask = dbase + 12288ull;
        }

        // 5. Pre-allocate bitmaps + O(1) R=8 generation table for full kv_cap (up to 524,288+ tokens!)
        const uint32_t init_blks = std::max<uint32_t>(cfg_.kv_cap / 4u + 64u, 131136u);
        ensure_bitmap_capacity((init_blks + 63u) >> 6, init_blks);
        r8_seen_gen_.assign(init_blks, 0u);
        r8_blk_to_u_.assign(init_blks, 0u);

        // 6. Initialize family descriptors
        init_family_meta(fam16_,  16u,  lay16_,  &lay16_,      true,  mme_qk16_,  mme_pv16_);
        init_family_meta(fam32_,  32u,  lay32_,  &lay32_,      true,  mme_qk32_,  mme_pv32_);
        init_family_meta(fam64_,  64u,  lay64_,  &lay64_mega_, true,  mme_qk64_,  mme_pv64_);
        if (cfg_.max_rq >= 128u) init_family_meta(fam128_, 128u, lay128_, &lay128_mega_, q128_sep_q, mme_qk128_, mme_pv128_);
        if (cfg_.max_rq >= 256u) init_family_meta(fam256_, 256u, lay256_, nullptr,       false, mme_qk256_, mme_pv256_);
        if (cfg_.max_rq >= 512u) init_family_meta(fam512_, 512u, lay512_, nullptr,       false, mme_qk512_, mme_pv512_);

        if (has_r8_mme_) {
            init_family_meta(fam8_, 8u, lay8_, nullptr, false, mme_qk8_, mme_pv8_);
            for (uint32_t t = 1u; t <= 4u; ++t) {
                r8_plans_[t] = build_one_chunk_plan(8u, t, cfg_.q_grouped ? 2u : 1u,
                                                    true, true, false, lay8_, mme_qk8_, mme_pv8_,
                                                    /*host_code=*/true, /*win_r_dim=*/8u);
            }
        }

        // Prewarm common plans
        prewarm_family(fam64_, 1u);
        prewarm_family(fam32_, 1u);
        if (cfg_.max_rq >= 128u) prewarm_family(fam128_, 1u);
        if (cfg_.max_rq >= 256u) prewarm_family(fam256_, 1u);
        if (cfg_.eager_all) {
            prewarm_family(fam16_, 1u);
            if (cfg_.max_rq >= 512u) prewarm_family(fam512_, 1u);
        }
    }

    ~Qwen4QsaPrefillSparse500k() {
        clear_async_clusters();
        if (meta_pcie_va_) { rt_.unmap_host_pcie(meta_pcie_va_); meta_pcie_va_ = 0ull; }
        if (meta_host_raw_) { std::free(meta_host_raw_); meta_host_raw_ = nullptr; }
        if (r8_meta_pcie_va_) { rt_.unmap_host_pcie(r8_meta_pcie_va_); r8_meta_pcie_va_ = 0ull; }
        if (r8_meta_host_raw_) { std::free(r8_meta_host_raw_); r8_meta_host_raw_ = nullptr; }
    }

    Qwen4QsaPrefillSparse500k(const Qwen4QsaPrefillSparse500k&) = delete;
    Qwen4QsaPrefillSparse500k& operator=(const Qwen4QsaPrefillSparse500k&) = delete;

    bool     using_pcie_meta()        const noexcept { return r8_meta_pcie_va_ != 0ull; }
    bool     using_hbm_meta_prefill() const noexcept { return use_hbm_meta_prefill_; }
    bool     using_host_code()        const noexcept { return use_host_code_; }
    bool     has_decode_r8()          const noexcept { return has_r8_mme_; }
    uint64_t sram_used_bytes()        const noexcept { return sram_used_bytes_; }
    bool     using_step8()            const noexcept { return use_step8_; }
    uint32_t qsort_mode()             const noexcept { return cfg_.qsort_mode; }
    void     set_force_rq(uint32_t frq) noexcept { cfg_.force_rq = frq; }
    void     set_enable_clustering(bool en) noexcept { cfg_.enable_clustering = en; }
    void     set_enable_mega_plan(bool en) noexcept { cfg_.enable_mega_plan = en; }
    void     set_enable_multiwave_pp(bool en) noexcept { cfg_.enable_multiwave_pp = en; }
    void     set_enable_qsort(bool en) noexcept { cfg_.enable_qsort = en; cfg_.qsort_mode = en ? 1u : 0u; }
    void     set_qsort_mode(uint32_t mode) noexcept { cfg_.qsort_mode = mode; cfg_.enable_qsort = (mode != 0u); }

    // Wave 5 Streaming Async Pre-Clustering API:
    //   Call while QSA_score_500k is running remaining windows on GPU (e.g., as soon as Win0 [0..2048)
    //   or [0..4096) top_blocks/tail_meta land in host RAM!). run_prefill[_paged] automatically consumes
    //   any matching pre-clustered window -> 0.00 ms exposed CPU AND Win0 gets full MH64/Chunk-S8 clustering!
    void begin_async_cluster(uint32_t q_off, uint32_t len,
                             const int32_t* top_blocks_host,
                             const int32_t* tail_meta_host)
    {
        if (!cfg_.enable_clustering || len < 512u || !top_blocks_host || !tail_meta_host) return;
        const int32_t* tb_cw = top_blocks_host + size_t(q_off) * kQsaBudget;
        const int32_t* tm_cw = tail_meta_host  + size_t(q_off) * 4u;
        if (tm_cw[size_t(len - 1u) * 4u + 1u] < 2048) return;
        PreClusterEntry ent{};
        ent.q_off = q_off;
        ent.len   = len;
        ent.fut   = std::async(std::launch::async, run_cluster_window_bg,
                               len, (len >= 4096u), cfg_.enable_clustering, cfg_.force_rq,
                               tb_cw, tm_cw);
        pre_clusters_.push_back(std::move(ent));
    }

    void clear_async_clusters() {
        for (auto& e : pre_clusters_) {
            if (e.fut.valid()) (void)e.fut.get();
        }
        pre_clusters_.clear();
    }

    // Pre-compile all standard PlanFamily, Dense2K, Mega-Plan, and Multi-Wave PP DirectPlans into both
    // double-buffer banks cleanly at startup (eliminates >16K / 500K cold-compile spikes on live serving!).
    void prewarm() {
        auto warm_base = [&](PlanFamily& fam, uint32_t copies) {
            if (!fam.ready) return;
            for (int bk = 0; bk < 2; ++bk) {
                for (uint32_t c = 0u; c < copies; ++c) {
                    for (uint32_t t = 1u; t <= fam.sram_tiles; ++t) (void)acquire_plan(fam, bk, PlanKind::Full, t);
                    (void)acquire_plan(fam, bk, PlanKind::Head, fam.sram_tiles);
                    (void)acquire_plan(fam, bk, PlanKind::MidLo, fam.sram_tiles);
                    for (uint32_t t = 1u; t <= fam.sram_tiles; ++t) (void)acquire_plan(fam, bk, PlanKind::TailLo, t);
                }
            }
        };
        warm_base(fam16_, 1u);
        warm_base(fam32_, 2u);
        warm_base(fam64_, 2u);
        warm_base(fam128_, 1u);
        warm_base(fam256_, 2u);

        // Prewarm common Cross-Group Mega-Plans (Q32/Q64/Q128 nt=1..2, K=2..4)
        if (cfg_.enable_mega_plan) {
            for (PlanFamily* fp : {&fam32_, &fam64_, &fam128_}) {
                if (!fp->ready || !fp->allow_cross_mega || !fp->mega_lay) continue;
                for (int bk = 0; bk < 2; ++bk) {
                    for (uint32_t nt = 1u; nt <= std::min<uint32_t>(2u, fp->mega_lay->mega_bank_tiles); ++nt) {
                        for (uint32_t k = 2u; k <= 4u; ++k) (void)acquire_mega_plan(*fp, bk, nt, k);
                    }
                }
            }
        }

        // Prewarm common Multi-Wave PP plans (Q32, Q64, Q128) across both banks (2 copies -> 0 cold builds on 1st 500K call!)
        if (cfg_.enable_multiwave_pp) {
            auto warm_mw = [&](PlanFamily& fam, uint32_t max_nc, uint32_t copies, bool warm_chain) {
                if (!fam.ready || !fam.mega_lay) return;
                const uint32_t bt = fam.mega_lay->mega_bank_tiles;
                const uint32_t cap_nc = std::min<uint32_t>(8u, 24u / bt);
                const uint32_t lim_nc = std::min<uint32_t>(max_nc, cap_nc);
                for (int bk = 0; bk < 2; ++bk) {
                    for (uint32_t c = 0u; c < copies; ++c) {
                        for (uint32_t nc = 2u; nc <= lim_nc; ++nc) {
                            for (uint32_t lt = 1u; lt <= bt; ++lt) {
                                (void)acquire_multiwave_plan(fam, bk, nc, lt, true, true);
                            }
                        }
                        if (warm_chain && cap_nc >= 7u) {
                            (void)acquire_multiwave_plan(fam, bk, cap_nc, bt, true, false);
                            (void)acquire_multiwave_plan(fam, bk, cap_nc - 1u, bt, true, false);
                            for (uint32_t nc = 2u; nc <= std::min<uint32_t>(5u, cap_nc); ++nc) {
                                for (uint32_t lt = 1u; lt <= bt; ++lt) {
                                    (void)acquire_multiwave_plan(fam, bk, nc, lt, false, true);
                                }
                            }
                        }
                    }
                }
            };
            warm_mw(fam32_, 5u, 2u, false);
            warm_mw(fam64_, 8u, 2u, true);
            warm_mw(fam128_, 8u, 1u, true);
        }
        reset_all_bank_cursors(0);
        reset_all_bank_cursors(1);
    }

    // Async prepare for R = 8 speculative verify (exact up to 524,288+ tokens, contiguous OR paged!)
    ep4_direct::DirectPlan* prepare_decode_r8(
        const int32_t* __restrict top_blocks_host,
        const int32_t* __restrict tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool skip_gate = false,
        uint32_t* out_u = nullptr, uint32_t* out_nt = nullptr,
        uint64_t d_page_table = 0ull, uint32_t slot_id = 0u)
    {
        if (!has_r8_mme_) return nullptr;
        if (cfg_.paged) { cur_page_table_ = d_page_table; cur_slot_id_ = slot_id; }

        uint16_t gen = ++r8_gen_;
        if (__builtin_expect(gen == 0u, 0)) {
            std::memset(r8_seen_gen_.data(), 0, r8_seen_gen_.size() * sizeof(uint16_t));
            gen = ++r8_gen_;
        }

        MetaSlot& slot = r8_slots_[r8_slot_];
        r8_slot_ = (r8_slot_ + 1u) % kR8Slots;
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_qp   = slot.h_q_meta;
        int32_t*  __restrict q_qo   = slot.h_q_meta + 64u; // rq_pad = 64 for Rq=8!
        uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
        uint16_t* __restrict seen   = r8_seen_gen_.data();
        uint16_t* __restrict b2u    = r8_blk_to_u_.data();
        const uint32_t cap_blks = uint32_t(r8_seen_gen_.size());
        constexpr size_t kU64PerRow = kMaskWordsRow / 2u;

        std::memset(mask64, 0, 8u * kU64PerRow * sizeof(uint64_t));
        uint32_t U = 0u;
        int32_t min_qp = 0x7fffffff, max_qp = -1;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const int32_t* __restrict tb = top_blocks_host + size_t(r) * kQsaBudget;
            const int32_t* __restrict tm = tail_meta_host  + size_t(r) * 4u;
            const uint32_t n_sel   = uint32_t(tm[0]);
            const int32_t  t_start = tm[1];
            const uint32_t t_cnt   = uint32_t(tm[2]);
            const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
            q_qp[r] = qp;
            q_qo[r] = int32_t(r);
            if (qp < min_qp) min_qp = qp;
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
        const int32_t blk_base = calc_blk_base(min_qp);

        if (r8_meta_pcie_va_ != 0ull) {
            std::atomic_thread_fence(std::memory_order_release);
        } else {
            std::array<ep4_direct::DirectRuntime::UploadSpan, 3> ops = {{
                {slot.h_u_blk_ids,  slot.d_u_blk_ids,  size_t(U_pad) * sizeof(int32_t)},
                {slot.h_q_meta,     slot.d_q_meta,     128u * sizeof(int32_t)},
                {slot.h_q_blk_mask, slot.d_q_blk_mask, 8u * kMaskWordsRow * sizeof(uint32_t)},
            }};
            rt_.upload_batch_sync(ops);
        }

        auto* pl = r8_plans_[nt].get();
        patch_chunk_plan(*pl, 0u, max_qp, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, (nt == 1u), true, skip_gate);
        if (!pl->is_host_code()) {
            rt_.flush_patches({&pl, 1});
        }
        if (out_u)  *out_u  = U;
        if (out_nt) *out_nt = nt;
        return pl;
    }

    bool run_decode_r8(
        const int32_t* __restrict top_blocks_host,
        const int32_t* __restrict tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool skip_gate = false, RunStats* out_stats = nullptr,
        uint64_t d_page_table = 0ull, uint32_t slot_id = 0u)
    {
        const auto t_tot0 = std::chrono::steady_clock::now();
        uint32_t U = 0u, nt = 0u;
        auto* pl = prepare_decode_r8(top_blocks_host, tail_meta_host,
                                     d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate, &U, &nt,
                                     d_page_table, slot_id);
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
        return run_prefill_impl(R, top_blocks_host, tail_meta_host,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

    RunStats run_prefill_paged(
        uint32_t R, const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_page_table, uint32_t slot_id,
        uint64_t d_gate, uint64_t d_out, bool skip_gate = false)
    {
        if (!cfg_.paged) {
            throw std::logic_error("Qwen4QsaPrefillSparse500k::run_prefill_paged requires Config::paged = true");
        }
        // Stage active slot's 8 KiB page_table row ONCE into on-chip SRAM (0.0001 us/tok amortized,
        // eliminates HBM page_table RTT on EVERY gather -> -0.5 us/gather -> 1,038 GB/s gather_paged!).
        const uint64_t pt_row_bytes = uint64_t(cfg_.max_pages) * sizeof(int32_t);
        rt_.copy_sync(d_page_table + uint64_t(slot_id) * pt_row_bytes, s_pt_slot_, pt_row_bytes);
        cur_page_table_ = s_pt_slot_;
        cur_slot_id_    = 0u;
        return run_prefill_impl(R, top_blocks_host, tail_meta_host,
                                d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
    }

    // Descriptor for one dense causal sequence (pos_start + R <= 2048) in `run_prefill_paged_batch_dense`.
    struct PagedDenseSeq {
        uint32_t slot_id   = 0u;
        uint32_t R         = 0u;
        uint32_t pos_start = 0u;
        uint64_t d_q       = 0ull;
        uint64_t d_gate    = 0ull;
        uint64_t d_out     = 0ull;
    };

    // Multi-sequence dense causal paged prefill batcher (`pos_start + R <= 2048` per sequence):
    // Packs ALL B sequences into ONE contiguous metadata upload + ONE SCAL `run_chain` (zero per-seq host syncs!).
    RunStats run_prefill_paged_batch_dense(
        uint32_t B,
        const PagedDenseSeq* seqs,
        uint64_t d_k_cache,
        uint64_t d_v_cache,
        uint64_t d_page_table,
        bool skip_gate = false)
    {
        if (!cfg_.paged) {
            throw std::logic_error("Qwen4QsaPrefillSparse500k::run_prefill_paged_batch_dense requires Config::paged = true");
        }
        if (B == 0u || !seqs) {
            throw std::invalid_argument("Qwen4QsaPrefillSparse500k::run_prefill_paged_batch_dense: empty batch");
        }
        const auto t_total0 = std::chrono::steady_clock::now();
        RunStats st{};

        bank_chains_[0].clear(); bank_chains_[1].clear();
        bank_uploads_[0].clear(); bank_uploads_[1].clear();
        bank_meta_off_[0] = 0u;  bank_meta_off_[1] = 0u;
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
            if (!use_hbm_meta_prefill_) {
                std::atomic_thread_fence(std::memory_order_release);
            } else if (bank_meta_off_[cur_bank] > 0u) {
                const ep4_direct::DirectRuntime::UploadSpan one_span{
                    bank_host_base_[cur_bank], bank_dev_base_[cur_bank], bank_meta_off_[cur_bank]
                };
                rt_.upload_pinned_batch_sync(std::span<const ep4_direct::DirectRuntime::UploadSpan>(&one_span, 1u));
            }
            if (!use_host_code_) rt_.flush_patches_async(chain);
            drain_inflight();
            if (!use_host_code_) rt_.sync_patches();
            prev_cr = rt_.submit_chain_async(chain);
            in_flight = true;
            inflight_bank = cur_bank;
            st.chain_submits += 1u;
            chain.clear();
            bank_uploads_[cur_bank].clear();
            bank_meta_off_[cur_bank] = 0u;
            cur_bank ^= 1;
            cur_slot_in_bank = 0u;
        };

        constexpr size_t kU64PerRow = kMaskWordsRow / 2u;
        cur_page_table_ = d_page_table;

        const auto tc0 = std::chrono::steady_clock::now();
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const PagedDenseSeq& seq = seqs[bi];
            if (seq.R == 0u) continue;
            if (seq.pos_start + seq.R > 2048u) {
                throw std::invalid_argument("Qwen4QsaPrefillSparse500k::run_prefill_paged_batch_dense: pos_start + R > 2048");
            }
            if (seq.slot_id >= cfg_.max_slots) {
                throw std::out_of_range("Qwen4QsaPrefillSparse500k::run_prefill_paged_batch_dense: slot_id >= max_slots");
            }
            cur_slot_id_ = seq.slot_id;
            uint32_t g_off = 0u;
            while (g_off < seq.R) {
                const uint32_t rem = seq.R - g_off;
                const uint32_t win_rq = (rem > 64u && cfg_.max_rq >= 256u) ? 256u
                                      : (rem > 32u && cfg_.max_rq >= 64u)  ? 64u
                                      : (rem > 16u)                        ? 32u : 16u;
                const uint32_t rq_pad = std::max<uint32_t>(64u, win_rq);
                PlanFamily& fam = family_for(win_rq);
                const uint32_t bpt = fam.blks_per_tile;
                const size_t dense_sb = packed_slot_bytes(win_rq);
                if (bank_chains_[cur_bank].size() >= 16u || cur_slot_in_bank >= kSlotsPerBank ||
                    bank_meta_off_[cur_bank] + dense_sb > kBankMetaBytes) {
                    flush_cur_bank();
                }
                const uint32_t sidx = uint32_t(cur_bank) * kSlotsPerBank + (cur_slot_in_bank++);
                bind_packed_slot(cur_bank, sidx, win_rq);
                MetaSlot& slot = slots_[sidx];

                const uint32_t g_cnt = std::min<uint32_t>(win_rq, rem);
                const int32_t min_qp = int32_t(seq.pos_start + g_off);
                const int32_t max_qp = int32_t(seq.pos_start + g_off + g_cnt - 1u);
                const uint32_t U     = uint32_t((max_qp >> 2) + 1);
                const uint32_t nt    = std::max<uint32_t>(1u, (U + bpt - 1u) / bpt);
                const uint32_t U_pad = nt * bpt;
                for (uint32_t u = 0u; u < U; ++u) slot.h_u_blk_ids[u] = int32_t(u);
                for (uint32_t u = U; u < U_pad; ++u) slot.h_u_blk_ids[u] = -1;

                const size_t active_u64 = size_t(U_pad >> 6);
                uint64_t* __restrict mask64 = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask);
                int32_t*  __restrict q_qp   = slot.h_q_meta;
                int32_t*  __restrict q_qo   = slot.h_q_meta + rq_pad;
                for (uint32_t q = 0u; q < win_rq; ++q) {
                    uint64_t* __restrict mq = mask64 + size_t(q) * kU64PerRow;
                    if (q >= g_cnt) {
                        q_qp[q] = -1; q_qo[q] = -1;
                        std::memset(mq, 0, active_u64 * sizeof(uint64_t));
                        continue;
                    }
                    const int32_t qp = int32_t(seq.pos_start + g_off + q);
                    q_qp[q] = qp;
                    q_qo[q] = int32_t(g_off + q);
                    const uint32_t nb = uint32_t((qp >> 2) + 1);
                    const uint32_t full_w = nb >> 6;
                    const uint32_t rem_b  = nb & 63u;
                    for (uint32_t w = 0u; w < full_w; ++w) mq[w] = ~0ull;
                    if (full_w < active_u64) mq[full_w] = rem_b ? ((1ull << rem_b) - 1ull) : 0ull;
                    for (uint32_t w = full_w + 1u; w < active_u64; ++w) mq[w] = 0ull;
                }
                if      (win_rq == 256u) st.groups_r256 += 1u;
                else if (win_rq == 64u)  st.groups_r64  += 1u;
                else if (win_rq == 32u)  st.groups_r32_split += 1u;
                else                     st.groups_r16  += 1u;
                st.total_u_blocks  += U;
                st.total_mme_tiles += nt;
                if (U > st.max_u_blocks) st.max_u_blocks = U;

                append_single_wave_to_bank(cur_bank, fam, win_rq, 0u, nt, max_qp, calc_blk_base(min_qp),
                                           slot, seq.d_q, d_k_cache, d_v_cache, seq.d_gate, seq.d_out, skip_gate);
                g_off += win_rq;
            }
            st.used_dense_fast += 1u;
        }
        const double cpu_ms = elapsed_ms(tc0);
        st.cpu_union_ms = cpu_ms;
        if (!in_flight) st.cpu_exposed_ms = cpu_ms;
        flush_cur_bank();
        drain_inflight();
        st.total_ms = elapsed_ms(t_total0);
        return st;
    }

private:
    struct SramLayout {
        bool     double_buf      = false;
        uint32_t ck              = 512u;
        uint32_t sram_tiles      = 4u;
        uint32_t kv_banks        = 1u;
        uint32_t mega_bank_tiles = 0u;
        uint64_t s_q_slice[2]    = {0ull, 0ull};
        uint64_t s_sp[2]         = {0ull, 0ull};
        uint64_t s_pv[2]         = {0ull, 0ull};
        uint64_t s_oacc          = 0ull;
        uint64_t s_ml            = 0ull;
        uint64_t s_alpha[2]      = {0ull, 0ull};
        uint64_t s_blk_ids[2]    = {0ull, 0ull};
        uint64_t s_q_meta[2]     = {0ull, 0ull};
        uint64_t s_q_blk_mask[2] = {0ull, 0ull};
        uint64_t s_k_gath[2]     = {0ull, 0ull};
        uint64_t s_v_gath[2]     = {0ull, 0ull};
    };

    struct MetaSlot {
        int32_t*  h_u_blk_ids  = nullptr;
        int32_t*  h_q_meta     = nullptr;
        uint32_t* h_q_blk_mask = nullptr;
        uint64_t  d_u_blk_ids  = 0ull;
        uint64_t  d_q_meta     = 0ull;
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
        // Key = (nt << 8) | K for Double-Buffered Cross-Group Mega-Plans!
        std::unordered_map<uint32_t, PlanPool>   mega;
        // Key = (is_first | (is_last << 1) | (n_chunks << 2) | (last_tiles << 8)) for Multi-Wave Ping-Pong!
        std::unordered_map<uint32_t, PlanPool>   multiwave;

        void reset_cursors() noexcept {
            head.cursor = 0u; mid_lo.cursor = 0u; mid_hi.cursor = 0u;
            for (auto& p : full)    p.cursor = 0u;
            for (auto& p : tail_hi) p.cursor = 0u;
            for (auto& p : tail_lo) p.cursor = 0u;
            for (auto& kv : mega)      kv.second.cursor = 0u;
            for (auto& kv : multiwave) kv.second.cursor = 0u;
        }
    };

    struct PlanFamily {
        bool     ready            = false;
        bool     allow_cross_mega = false;
        uint32_t rq               = 0u;
        uint32_t ck               = 512u;
        uint32_t blks_per_tile    = 128u;
        uint32_t tile_shift       = 7u;
        uint32_t sram_tiles       = 4u;
        uint32_t wave_tiles       = 4u;
        bool     two_half_wave    = false;
        const SramLayout*              lay      = nullptr;
        const SramLayout*              mega_lay = nullptr;
        const ep4_direct::MmeTemplate* m_qk     = nullptr;
        const ep4_direct::MmeTemplate* m_pv     = nullptr;
        std::array<BankPools, 2>       banks{};
    };

    // 64-bin One-Permutation MinHash (1 cache line = 64B, single-instruction AVX-512BW _mm512_cmpeq_epi8_mask!)
    struct alignas(64) MinHash64 {
        uint8_t v[64];
    };

    static inline uint32_t mh64_eq_scalar(const MinHash64& a, const MinHash64& b) noexcept {
        uint32_t eq = 0u;
        for (int i = 0; i < 64; ++i) eq += uint32_t(a.v[i] == b.v[i]);
        return eq;
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx512bw,avx512f,popcnt")))
    static inline uint32_t mh64_eq_avx512(const MinHash64& a, const MinHash64& b) noexcept {
        const __m512i va = _mm512_load_si512(a.v);
        const uint64_t m = uint64_t(_mm512_cmpeq_epi8_mask(va, _mm512_load_si512(b.v)));
        return uint32_t(__builtin_popcountll(m));
    }

    __attribute__((target("avx512bw,avx512f,popcnt")))
    static uint32_t nn64_find_best_avx512(const MinHash64& cur, const MinHash64* __restrict rp, uint32_t nr) noexcept {
        const __m512i c0 = _mm512_load_si512(cur.v);
        uint32_t best_eq = 0u, best_i = 0u, i = 0u;
        for (; i + 4u <= nr; i += 4u) {
            const uint64_t m0 = uint64_t(_mm512_cmpeq_epi8_mask(c0, _mm512_load_si512(rp[i + 0u].v)));
            const uint64_t m1 = uint64_t(_mm512_cmpeq_epi8_mask(c0, _mm512_load_si512(rp[i + 1u].v)));
            const uint64_t m2 = uint64_t(_mm512_cmpeq_epi8_mask(c0, _mm512_load_si512(rp[i + 2u].v)));
            const uint64_t m3 = uint64_t(_mm512_cmpeq_epi8_mask(c0, _mm512_load_si512(rp[i + 3u].v)));
            const uint32_t e0 = uint32_t(__builtin_popcountll(m0));
            const uint32_t e1 = uint32_t(__builtin_popcountll(m1));
            const uint32_t e2 = uint32_t(__builtin_popcountll(m2));
            const uint32_t e3 = uint32_t(__builtin_popcountll(m3));
            if (e0 > best_eq) { best_eq = e0; best_i = i + 0u; }
            if (e1 > best_eq) { best_eq = e1; best_i = i + 1u; }
            if (e2 > best_eq) { best_eq = e2; best_i = i + 2u; }
            if (e3 > best_eq) { best_eq = e3; best_i = i + 3u; }
            if (best_eq == 64u) return best_i;
        }
        for (; i < nr; ++i) {
            const uint64_t m0 = uint64_t(_mm512_cmpeq_epi8_mask(c0, _mm512_load_si512(rp[i].v)));
            const uint32_t e0 = uint32_t(__builtin_popcountll(m0));
            if (e0 > best_eq) { best_eq = e0; best_i = i; if (e0 == 64u) return best_i; }
        }
        return best_i;
    }

    __attribute__((target("avx2,popcnt")))
    static inline uint32_t mh64_eq_avx2(const MinHash64& a, const MinHash64& b) noexcept {
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.v + 0));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.v + 32));
        const uint32_t m0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(b.v + 0)))));
        const uint32_t m1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(b.v + 32)))));
        return uint32_t(__builtin_popcountll((uint64_t(m1) << 32) | m0));
    }

    __attribute__((target("avx2,popcnt")))
    static uint32_t nn64_find_best_avx2(const MinHash64& cur, const MinHash64* __restrict rp, uint32_t nr) noexcept {
        const __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cur.v + 0));
        const __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cur.v + 32));
        uint32_t best_eq = 0u, best_i = 0u, i = 0u;
        for (; i + 4u <= nr; i += 4u) {
            const uint32_t a0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 0u].v + 0)))));
            const uint32_t a1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 0u].v + 32)))));
            const uint32_t b0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 1u].v + 0)))));
            const uint32_t b1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 1u].v + 32)))));
            const uint32_t d0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 2u].v + 0)))));
            const uint32_t d1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 2u].v + 32)))));
            const uint32_t f0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 3u].v + 0)))));
            const uint32_t f1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i + 3u].v + 32)))));
            const uint32_t e0 = uint32_t(__builtin_popcountll((uint64_t(a1) << 32) | a0));
            const uint32_t e1 = uint32_t(__builtin_popcountll((uint64_t(b1) << 32) | b0));
            const uint32_t e2 = uint32_t(__builtin_popcountll((uint64_t(d1) << 32) | d0));
            const uint32_t e3 = uint32_t(__builtin_popcountll((uint64_t(f1) << 32) | f0));
            if (e0 > best_eq) { best_eq = e0; best_i = i + 0u; }
            if (e1 > best_eq) { best_eq = e1; best_i = i + 1u; }
            if (e2 > best_eq) { best_eq = e2; best_i = i + 2u; }
            if (e3 > best_eq) { best_eq = e3; best_i = i + 3u; }
            if (best_eq == 64u) return best_i;
        }
        for (; i < nr; ++i) {
            const uint32_t a0 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i].v + 0)))));
            const uint32_t a1 = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(rp[i].v + 32)))));
            const uint32_t e0 = uint32_t(__builtin_popcountll((uint64_t(a1) << 32) | a0));
            if (e0 > best_eq) { best_eq = e0; best_i = i; if (e0 == 64u) return best_i; }
        }
        return best_i;
    }

    static inline bool cpu_has_avx512bw() noexcept {
        static const bool ok = (__builtin_cpu_supports("avx512bw") != 0) && (__builtin_cpu_supports("avx512f") != 0);
        return ok;
    }

    static inline uint32_t mh64_eq_fast(const MinHash64& a, const MinHash64& b) noexcept {
        return cpu_has_avx512bw() ? mh64_eq_avx512(a, b) : mh64_eq_avx2(a, b);
    }

    static inline uint32_t nn64_find_best_fast(const MinHash64& cur, const MinHash64* __restrict rp, uint32_t nr) noexcept {
        return cpu_has_avx512bw() ? nn64_find_best_avx512(cur, rp, nr) : nn64_find_best_avx2(cur, rp, nr);
    }
#else
    static inline uint32_t mh64_eq_fast(const MinHash64& a, const MinHash64& b) noexcept {
        return mh64_eq_scalar(a, b);
    }

    static uint32_t nn64_find_best_fast(const MinHash64& cur, const MinHash64* __restrict rp, uint32_t nr) noexcept {
        uint32_t best_i = 0u, best_eq = 0u;
        for (uint32_t i = 0u; i < nr; ++i) {
            const uint32_t eq = mh64_eq_scalar(cur, rp[i]);
            if (eq > best_eq) { best_eq = eq; best_i = i; if (eq == 64u) break; }
        }
        return best_i;
    }
#endif

    static inline int32_t calc_blk_base(int32_t min_qp) noexcept {
        if (min_qp <= 0) return 0;
        const int32_t min_b = min_qp >> 2;
        return (min_b > 0) ? (min_b - 1) : 0;
    }

    static uint32_t f32_bits(float v) noexcept { uint32_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u; }
    static double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static uint32_t log2_u32(uint32_t x) noexcept { uint32_t r = 0u; while ((1u << r) < x) ++r; return r; }
    static ep4_direct::DirectTpcTensor t1(uint64_t a, ep4_direct::DType dt, uint32_t d0) { return {a, dt, 1u, {d0, 1u, 1u, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t2(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1) { return {a, dt, 2u, {d0, d1, 1u, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t3(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) { return {a, dt, 3u, {d0, d1, d2, 1u, 1u}}; }
    static ep4_direct::DirectTpcTensor t4(uint64_t a, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) { return {a, dt, 4u, {d0, d1, d2, d3, 1u}}; }

    static constexpr uint32_t max_mega_k_for_nt(uint32_t nt) noexcept {
        if (nt == 1u) return 8u;
        if (nt == 2u) return 8u;
        if (nt == 3u) return 5u;
        return 4u;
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
        fam16_.banks[bank].reset_cursors(); fam32_.banks[bank].reset_cursors();
        fam64_.banks[bank].reset_cursors(); fam128_.banks[bank].reset_cursors();
        fam256_.banks[bank].reset_cursors(); fam512_.banks[bank].reset_cursors();
    }

    void init_family_meta(PlanFamily& fam, uint32_t Rq, const SramLayout& lay, const SramLayout* mega_lay,
                          bool allow_cross_mega,
                          const ep4_direct::MmeTemplate& m_qk, const ep4_direct::MmeTemplate& m_pv)
    {
        fam.rq               = Rq;
        fam.ck               = lay.ck;
        fam.blks_per_tile    = lay.ck >> 2;
        fam.tile_shift       = log2_u32(fam.blks_per_tile);
        fam.sram_tiles       = lay.sram_tiles;
        fam.wave_tiles       = kMaxWaveBlocks / fam.blks_per_tile;
        fam.two_half_wave    = (fam.wave_tiles > fam.sram_tiles);
        fam.lay              = &lay;
        fam.mega_lay         = mega_lay;
        fam.allow_cross_mega = allow_cross_mega;
        fam.m_qk             = &m_qk;
        fam.m_pv             = &m_pv;
        fam.ready            = true;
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
                *fam.lay, *fam.m_qk, *fam.m_pv, use_host_code_, cfg_.max_mega_r));
        }
        return pool->copies[pool->cursor++].get();
    }

    ep4_direct::DirectPlan* acquire_mega_plan(PlanFamily& fam, int bank, uint32_t n_tiles, uint32_t K) {
        BankPools& bp = fam.banks[bank];
        const uint32_t key = (n_tiles << 8) | K;
        PlanPool& pool = bp.mega[key];
        if (pool.cursor == pool.copies.size()) {
            pool.copies.push_back(build_mega_plan(
                fam.rq, n_tiles, K, cfg_.q_grouped ? 2u : 1u,
                *fam.mega_lay, *fam.m_qk, *fam.m_pv, use_host_code_, cfg_.max_mega_r));
        }
        return pool.copies[pool.cursor++].get();
    }

    ep4_direct::DirectPlan* acquire_multiwave_plan(
        PlanFamily& fam, int bank, uint32_t n_chunks, uint32_t last_tiles, bool is_first, bool is_last)
    {
        BankPools& bp = fam.banks[bank];
        const uint32_t key = (is_first ? 1u : 0u) | (is_last ? 2u : 0u)
                           | (n_chunks << 2) | (last_tiles << 8);
        PlanPool& pool = bp.multiwave[key];
        if (pool.cursor == pool.copies.size()) {
            pool.copies.push_back(build_multiwave_plan(
                fam.rq, fam.mega_lay->mega_bank_tiles, n_chunks, last_tiles,
                is_first, is_last, cfg_.q_grouped ? 2u : 1u,
                *fam.mega_lay, *fam.m_qk, *fam.m_pv, use_host_code_, cfg_.max_mega_r));
        }
        return pool.copies[pool.cursor++].get();
    }

    void prewarm_family(PlanFamily& fam, uint32_t n_copies) {
        if (!fam.ready) return;
        for (uint32_t c = 0u; c < n_copies; ++c) {
            for (uint32_t t = 1u; t <= fam.sram_tiles; ++t) (void)acquire_plan(fam, 0, PlanKind::Full, t);
            (void)acquire_plan(fam, 0, PlanKind::Head, fam.sram_tiles);
        }
        fam.banks[0].reset_cursors();
    }

    void ensure_bitmap_capacity(uint32_t n_words, uint32_t max_b) {
        if (__builtin_expect(merged_bmp_.size() < n_words, 0)) {
            const size_t cap_w = std::max<size_t>(n_words, 2048u);
            merged_bmp_.resize(cap_w, 0ull);
            for (int s = 0; s < 32; ++s) {
                slice16_bmp_[s].resize(cap_w, 0ull);
                perm_slice16_bmp_[s].resize(cap_w, 0ull);
            }
            for (int t = 0; t < 8; ++t) thr_bmp_[t].resize(cap_w, 0ull);
        }
        if (__builtin_expect(bmp_blk_to_u_.size() < max_b, 0)) {
            const size_t cap_b = std::max<size_t>(max_b, 131136u);
            bmp_blk_to_u_.resize(cap_b, 0u);
            for (int t = 0; t < 8; ++t) thr_b2u_[t].resize(cap_b, 0u);
        }
    }

    struct ClusterWindowResult {
        bool adopted = false;
        std::vector<uint32_t> perm;
    };

    static inline MinHash64 make_mh64_mid_static(
        const int32_t* __restrict tb_base,
        const int32_t* __restrict tm_base,
        uint32_t q) noexcept
    {
        MinHash64 mh;
        std::memset(mh.v, 0xff, sizeof(mh.v));
        const int32_t* __restrict tb = tb_base + size_t(q) * kQsaBudget;
        const int32_t* __restrict tm = tm_base + size_t(q) * 4u;
        const uint32_t n_sel = uint32_t(tm[0]);
        const uint32_t qblk  = uint32_t(tm[1] >> 2);
        const uint32_t hi_cut = (qblk > 512u) ? (qblk - 512u) : qblk;
        const uint32_t lo_cut = (hi_cut > 64u) ? 64u : 0u;
        if (n_sel >= 4u && tb[0] <= tb[n_sel - 1u]) {
            uint32_t k = 0u;
            while (k < n_sel && uint32_t(tb[k]) < lo_cut) ++k;
            for (; k < n_sel; ++k) {
                const uint32_t b = uint32_t(tb[k]);
                if (b >= hi_cut) break;
                const uint32_t h = b * 0x9E3779B1u;
                const uint32_t bin = h >> 26;
                uint8_t sig = uint8_t((h >> 18) & 0xffu);
                if (sig == 0xffu) sig = 0xfeu;
                if (sig < mh.v[bin]) mh.v[bin] = sig;
            }
        } else {
            for (uint32_t k = 0u; k < n_sel; ++k) {
                const uint32_t b = uint32_t(tb[k]);
                if (b < lo_cut || b >= hi_cut) continue;
                const uint32_t h = b * 0x9E3779B1u;
                const uint32_t bin = h >> 26;
                uint8_t sig = uint8_t((h >> 18) & 0xffu);
                if (sig == 0xffu) sig = 0xfeu;
                if (sig < mh.v[bin]) mh.v[bin] = sig;
            }
        }
        return mh;
    }

    static inline MinHash64 make_mh64_chunk_mid_static(
        const int32_t* __restrict tb_base,
        const int32_t* __restrict tm_base,
        uint32_t q_beg, uint32_t q_end) noexcept
    {
        MinHash64 mh;
        std::memset(mh.v, 0xff, sizeof(mh.v));
        for (uint32_t q = q_beg; q < q_end; ++q) {
            const int32_t* __restrict tb = tb_base + size_t(q) * kQsaBudget;
            const int32_t* __restrict tm = tm_base + size_t(q) * 4u;
            const uint32_t n_sel = uint32_t(tm[0]);
            const uint32_t qblk  = uint32_t(tm[1] >> 2);
            const uint32_t hi_cut = (qblk > 512u) ? (qblk - 512u) : qblk;
            const uint32_t lo_cut = (hi_cut > 64u) ? 64u : 0u;
            if (n_sel >= 4u && tb[0] <= tb[n_sel - 1u]) {
                uint32_t k = 0u;
                while (k < n_sel && uint32_t(tb[k]) < lo_cut) ++k;
                for (; k < n_sel; ++k) {
                    const uint32_t b = uint32_t(tb[k]);
                    if (b >= hi_cut) break;
                    const uint32_t h = b * 0x9E3779B1u;
                    const uint32_t bin = h >> 26;
                    uint8_t sig = uint8_t((h >> 18) & 0xffu);
                    if (sig == 0xffu) sig = 0xfeu;
                    if (sig < mh.v[bin]) mh.v[bin] = sig;
                }
            } else {
                for (uint32_t k = 0u; k < n_sel; ++k) {
                    const uint32_t b = uint32_t(tb[k]);
                    if (b < lo_cut || b >= hi_cut) continue;
                    const uint32_t h = b * 0x9E3779B1u;
                    const uint32_t bin = h >> 26;
                    uint8_t sig = uint8_t((h >> 18) & 0xffu);
                    if (sig == 0xffu) sig = 0xfeu;
                    if (sig < mh.v[bin]) mh.v[bin] = sig;
                }
            }
        }
        return mh;
    }

    static uint64_t score_perm_tiles_sample_static(
        uint32_t cw_len, const int32_t* __restrict tb_cw, const int32_t* __restrict tm_cw,
        const uint32_t* cand, uint32_t n_words, std::vector<uint64_t>& lb) noexcept
    {
        const uint32_t grp_sz = (cw_len >= 512u) ? 64u : 32u;
        const uint32_t n_grps = cw_len / grp_sz;
        const uint32_t n_samp = std::min<uint32_t>(16u, n_grps);
        const uint32_t lstep  = std::max<uint32_t>(1u, n_grps / n_samp);
        uint64_t t_sum = 0ull;
        for (uint32_t s = 0u; s < n_samp; ++s) {
            std::memset(lb.data(), 0, size_t(n_words) * sizeof(uint64_t));
            const uint32_t q0 = (s * lstep) * grp_sz;
            for (uint32_t i = 0u; i < grp_sz; ++i) {
                const uint32_t qo = cand ? cand[q0 + i] : (q0 + i);
                const int32_t* __restrict tb = tb_cw + size_t(qo) * kQsaBudget;
                const int32_t* __restrict tm = tm_cw + size_t(qo) * 4u;
                const uint32_t ns = uint32_t(tm[0]);
                for (uint32_t k = 0u; k < ns; ++k) {
                    const uint32_t b = uint32_t(tb[k]);
                    lb[b >> 6] |= (1ull << (b & 63u));
                }
                if (tm[2] > 0) {
                    const uint32_t b = uint32_t(tm[1] >> 2);
                    lb[b >> 6] |= (1ull << (b & 63u));
                }
            }
            uint32_t cnt = 0u;
            for (uint32_t w = 0u; w < n_words; ++w) cnt += uint32_t(__builtin_popcountll(lb[w]));
            t_sum += uint64_t((cnt + 511u) >> 9);
        }
        return t_sum;
    }

    static void run_chunk_s8_nn_static(
        uint32_t cw_len, const int32_t* __restrict tb_cw, const int32_t* __restrict tm_cw,
        std::vector<uint32_t>& cand)
    {
        cand.resize(cw_len);
        const uint32_t n_ch = (cw_len + 7u) >> 3;
        std::vector<uint32_t>  rem_id(n_ch);
        std::vector<MinHash64> rem_mh(n_ch);
        const uint32_t n_thr = (n_ch >= 256u) ? 4u : 2u;
        std::vector<std::thread> cth;
        for (uint32_t t = 1u; t < n_thr; ++t) {
            cth.emplace_back([&, t]() {
                const uint32_t a = t * (n_ch / n_thr);
                const uint32_t e = (t + 1u == n_thr) ? n_ch : (t + 1u) * (n_ch / n_thr);
                for (uint32_t c = a; c < e; ++c) {
                    rem_id[c] = c;
                    rem_mh[c] = make_mh64_chunk_mid_static(tb_cw, tm_cw, c * 8u, std::min<uint32_t>(cw_len, (c + 1u) * 8u));
                }
            });
        }
        for (uint32_t c = 0u; c < n_ch / n_thr; ++c) {
            rem_id[c] = c;
            rem_mh[c] = make_mh64_chunk_mid_static(tb_cw, tm_cw, c * 8u, std::min<uint32_t>(cw_len, (c + 1u) * 8u));
        }
        for (auto& th : cth) th.join();
        uint32_t nr = n_ch, out_p = 0u;
        MinHash64 cur = rem_mh[0];
        const uint32_t c0 = rem_id[0];
        for (uint32_t q = c0 * 8u; q < std::min<uint32_t>(cw_len, (c0 + 1u) * 8u); ++q) cand[out_p++] = q;
        --nr;
        rem_id[0] = rem_id[nr];
        rem_mh[0] = rem_mh[nr];
        while (nr > 0u) {
            const uint32_t bi = nn64_find_best_fast(cur, rem_mh.data(), nr);
            cur = rem_mh[bi];
            const uint32_t c = rem_id[bi];
            for (uint32_t q = c * 8u; q < std::min<uint32_t>(cw_len, (c + 1u) * 8u); ++q) cand[out_p++] = q;
            --nr;
            rem_id[bi] = rem_id[nr];
            rem_mh[bi] = rem_mh[nr];
        }
    }

    // Wave 4 Zero-OpenMP Dual-Path Clustering Worker (runs on dedicated std::async thread 100% hidden behind GPU!):
    //   Path 1: AVX-512BW / AVX2 MinHash-64 mid-context Greedy NN (`sub_w=4096` -> -17% real_L3, -58% needle_L3!)
    //   Path 2: Chunk-S8 8-query union MH64 Greedy NN across 7.5K window (-> -13.5% needle_L39!)
    //   Strictly cost-gated via 32-group exact Q64 tile validation (< 93% -> 0.00% regression on L19 / real_L39!).
    static ClusterWindowResult run_cluster_window_bg(
        uint32_t cw_len, bool wide_bg, bool enable_clustering, uint32_t force_rq,
        const int32_t* __restrict tb_cw, const int32_t* __restrict tm_cw)
    {
        ClusterWindowResult res{};
        if (!enable_clustering || cw_len < 512u) return res;
        uint32_t max_blk_cw = 0u;
        bool all_dense = (force_rq == 0u);
        for (uint32_t q = 0u; q < cw_len; ++q) {
            const int32_t n_sel   = tm_cw[size_t(q) * 4u + 0u];
            const int32_t t_start = tm_cw[size_t(q) * 4u + 1u];
            const int32_t t_cnt   = tm_cw[size_t(q) * 4u + 2u];
            const uint32_t b = uint32_t(t_start >> 2);
            if (b > max_blk_cw) max_blk_cw = b;
            if (all_dense) {
                const uint32_t nb = b + (t_cnt > 0 ? 1u : 0u);
                if (nb > 512u || uint32_t(n_sel) != b) all_dense = false;
            }
        }
        if (all_dense || max_blk_cw < 2048u) return res;

        // 1. 128-pool / 32-anchor prime-offset (q vs q+7) MH64 mid-context probe (~0.5 ms!)
        constexpr uint32_t kPool = 128u;
        constexpr uint32_t kAnch = 32u;
        const uint32_t p_span = std::min<uint32_t>(cw_len, 4096u);
        const uint32_t step   = std::max<uint32_t>(1u, ((p_span - 8u) / kPool) | 1u);
        std::array<MinHash64, kPool> pool{};
        std::array<MinHash64, kAnch> adj7{};
        for (uint32_t i = 0u; i < kPool; ++i) pool[i] = make_mh64_mid_static(tb_cw, tm_cw, (i * step) % (p_span - 7u));
        for (uint32_t i = 0u; i < kAnch; ++i) adj7[i] = make_mh64_mid_static(tb_cw, tm_cw, ((i * 4u) * step) % (p_span - 7u) + 7u);
        uint32_t adj_sum = 0u, rem_sum = 0u;
        for (uint32_t i = 0u; i < kAnch; ++i) {
            const uint32_t pi = i * 4u;
            adj_sum += mh64_eq_fast(pool[pi], adj7[i]);
            uint32_t best = 0u;
            for (uint32_t j = 0u; j < kPool; ++j) {
                if (j + 3u >= pi && pi + 3u >= j) continue;
                const uint32_t eq = mh64_eq_fast(pool[pi], pool[j]);
                if (eq > best) best = eq;
            }
            rem_sum += best;
        }

        const bool p1_fire = (rem_sum >= 400u && rem_sum * 100u >= adj_sum * 170u);

        const uint32_t n_words = (max_blk_cw + 64u) >> 6;
        std::vector<uint32_t> best_cand;
        bool adopted = false;

        if (p1_fire) {
            // Adaptive sub-window: w1 (behind ~10ms w0 GPU) uses 4x1792 (~7.5ms, 0ms stall);
            // w2+ (behind ~25-35ms w1 GPU) uses 2x3584 (~15ms, 0ms stall + deeper clustering!).
            const uint32_t sub_w = wide_bg ? ((cw_len >= 6144u) ? 3584u : 2048u)
                                           : ((cw_len >= 6144u) ? 1792u : 1536u);
            const uint32_t n_sub = (cw_len + sub_w - 1u) / sub_w;
            std::vector<uint32_t> cand1(cw_len);

            auto run_sub = [&](uint32_t swi) {
                const uint32_t lo = swi * sub_w;
                const uint32_t hi = std::min<uint32_t>(cw_len, lo + sub_w);
                const uint32_t sz = hi - lo;
                std::vector<uint32_t>  rem_id(sz);
                std::vector<MinHash64> rem_mh(sz);
                for (uint32_t i = 0u; i < sz; ++i) {
                    rem_id[i] = lo + i;
                    rem_mh[i] = make_mh64_mid_static(tb_cw, tm_cw, lo + i);
                }
                uint32_t nr = sz, out_p = lo;
                MinHash64 cur_mh = rem_mh[0];
                cand1[out_p++] = rem_id[0];
                --nr;
                rem_id[0] = rem_id[nr];
                rem_mh[0] = rem_mh[nr];
                while (nr > 0u) {
                    const uint32_t best_i = nn64_find_best_fast(cur_mh, rem_mh.data(), nr);
                    cur_mh = rem_mh[best_i];
                    cand1[out_p++] = rem_id[best_i];
                    --nr;
                    rem_id[best_i] = rem_id[nr];
                    rem_mh[best_i] = rem_mh[nr];
                }
            };

            std::vector<std::thread> workers;
            for (uint32_t swi = 1u; swi < n_sub; ++swi) workers.emplace_back([&, swi]() { run_sub(swi); });
            run_sub(0u);
            for (auto& th : workers) th.join();

            uint64_t orig_t = 0ull, t1 = 0ull;
            std::thread tv([&]() {
                std::vector<uint64_t> lb0(n_words, 0ull);
                orig_t = score_perm_tiles_sample_static(cw_len, tb_cw, tm_cw, nullptr, n_words, lb0);
            });
            {
                std::vector<uint64_t> lb1(n_words, 0ull);
                t1 = score_perm_tiles_sample_static(cw_len, tb_cw, tm_cw, cand1.data(), n_words, lb1);
            }
            tv.join();
            if (t1 * 100ull < orig_t * 92ull) {
                best_cand = std::move(cand1); adopted = true;
            }
        } else if (cw_len >= 2048u) {
            // Path 2: 2-thread Chunk-S8 probe (~0.7 ms; rejects L19/real_L39 <=1.03x, fires on needle_L39 1.37x!)
            const uint32_t n_ch  = (cw_len + 7u) >> 3;
            const uint32_t cp    = std::min<uint32_t>(128u, n_ch);
            const uint32_t cstep = std::max<uint32_t>(1u, (n_ch - 2u) / cp);
            std::vector<MinHash64> cpool(cp);
            std::array<MinHash64, 32> cadj{};
            const uint32_t cp_mid = cp >> 1;
            std::thread tp([&]() {
                for (uint32_t i = cp_mid; i < cp; ++i) {
                    const uint32_t c = (i * cstep) % (n_ch - 1u);
                    cpool[i] = make_mh64_chunk_mid_static(tb_cw, tm_cw, c * 8u, std::min<uint32_t>(cw_len, (c + 1u) * 8u));
                }
                for (uint32_t i = 0u; i < 32u && i * 4u < cp; ++i) {
                    const uint32_t c = ((i * 4u) * cstep) % (n_ch - 1u) + 1u;
                    cadj[i] = make_mh64_chunk_mid_static(tb_cw, tm_cw, c * 8u, std::min<uint32_t>(cw_len, (c + 1u) * 8u));
                }
            });
            for (uint32_t i = 0u; i < cp_mid; ++i) {
                const uint32_t c = (i * cstep) % (n_ch - 1u);
                cpool[i] = make_mh64_chunk_mid_static(tb_cw, tm_cw, c * 8u, std::min<uint32_t>(cw_len, (c + 1u) * 8u));
            }
            tp.join();
            uint32_t ca_sum = 0u, cr_sum = 0u;
            for (uint32_t i = 0u; i < 32u && i * 4u < cp; ++i) {
                const uint32_t pi = i * 4u;
                ca_sum += mh64_eq_fast(cpool[pi], cadj[i]);
                uint32_t best = 0u;
                for (uint32_t j = 0u; j < cp; ++j) {
                    if (j + 2u >= pi && pi + 2u >= j) continue;
                    const uint32_t eq = mh64_eq_fast(cpool[pi], cpool[j]);
                    if (eq > best) best = eq;
                }
                cr_sum += best;
            }
            if (cr_sum >= 400u && cr_sum * 100u >= ca_sum * 112u) {
                std::vector<uint32_t> cand2;
                run_chunk_s8_nn_static(cw_len, tb_cw, tm_cw, cand2);
                uint64_t orig_t = 0ull, t2 = 0ull;
                std::thread tv([&]() {
                    std::vector<uint64_t> lb0(n_words, 0ull);
                    orig_t = score_perm_tiles_sample_static(cw_len, tb_cw, tm_cw, nullptr, n_words, lb0);
                });
                {
                    std::vector<uint64_t> lb1(n_words, 0ull);
                    t2 = score_perm_tiles_sample_static(cw_len, tb_cw, tm_cw, cand2.data(), n_words, lb1);
                }
                tv.join();
                if (t2 * 100ull < orig_t * 92ull) {
                    best_cand = std::move(cand2); adopted = true;
                }
            }
        }

        if (adopted) {
            res.adopted = true;
            res.perm = std::move(best_cand);
        }
        return res;
    }

    // O(sum(n_sel) + U) linear-time Q-SORT of u_ids[0..U-1]:
    //   Bucket 0          : shared blocks (cnt >= Rq/2) -> packed densely in first tiles!
    //   Buckets 1 .. 2*Rq : remaining blocks ordered by quantized mean query index `(qsum * 2) / cnt`!
    // Preserves ascending blk_id within each bucket (keeps HBM spatial locality!) and unlocks
    // 1.33x-2.72x fewer active 32-block EXP2 words + 16-39% Zero-Tile `skip_pv` (100.0000% exact!).
    struct QSortScratch {
        std::vector<uint16_t> cnt;
        std::vector<uint32_t> qsum;
        std::vector<uint16_t> bkt;
        std::vector<int32_t>  tmp_ids;
        std::array<uint32_t, 1026> bcnt{};
    };

    static void qsort_u_ids_in_place(
        uint32_t Rq, uint32_t win_r, uint32_t U, uint32_t qsort_mode,
        const uint32_t* __restrict grp_perm,
        const int32_t*  __restrict tb_win,
        const int32_t*  __restrict tm_win,
        int32_t*  __restrict u_ids,
        uint16_t* __restrict b2u,
        QSortScratch& sc)
    {
        if (qsort_mode == 0u || Rq < 32u || U < 64u || Rq > 512u) return;
        sc.cnt.assign(U, 0u);
        sc.qsum.assign(U, 0u);
        uint16_t* __restrict cnt  = sc.cnt.data();
        uint32_t* __restrict qsum = sc.qsum.data();
        const uint16_t* __restrict rb2u = b2u;

        for (uint32_t q = 0u; q < Rq; ++q) {
            const uint32_t qo = grp_perm[q];
            if (qo >= win_r) continue;
            const int32_t* __restrict tb = tb_win + size_t(qo) * kQsaBudget;
            const int32_t* __restrict tm = tm_win + size_t(qo) * 4u;
            const uint32_t n_sel = uint32_t(tm[0]);
            for (uint32_t k = 0u; k < n_sel; ++k) {
                const uint32_t u = rb2u[uint32_t(tb[k])];
                cnt[u]  += 1u;
                qsum[u] += q;
            }
            if (tm[2] > 0) {
                const uint32_t u = rb2u[uint32_t(tm[1] >> 2)];
                cnt[u]  += 1u;
                qsum[u] += q;
            }
        }

        // Mode 2 (Coarse-8 Page-Aware): Bucket 0 = shared (cnt >= Rq/2), Buckets 1..8 = 8 coarse query bands!
        // Preserves 8x longer ascending blk_id runs (HBM page locality!) while cutting active 32-blk words & zero tiles.
        const bool coarse8     = (qsort_mode >= 2u);
        const uint32_t n_bkts  = coarse8 ? 9u : (2u * Rq + 1u);
        const uint16_t half_rq = uint16_t(Rq >> 1);
        std::memset(sc.bcnt.data(), 0, size_t(n_bkts) * sizeof(uint32_t));
        sc.bkt.resize(U);
        uint16_t* __restrict bkt = sc.bkt.data();
        for (uint32_t u = 0u; u < U; ++u) {
            const uint16_t c = cnt[u];
            uint32_t bi = 0u;
            if (c > 0u && c < half_rq) {
                if (coarse8) {
                    bi = 1u + (qsum[u] * 8u) / (uint32_t(c) * Rq);
                } else {
                    bi = 1u + (qsum[u] * 2u) / uint32_t(c);
                }
                if (bi >= n_bkts) bi = n_bkts - 1u;
            }
            bkt[u] = uint16_t(bi);
            sc.bcnt[bi] += 1u;
        }
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < n_bkts; ++b) {
            const uint32_t c = sc.bcnt[b];
            sc.bcnt[b] = acc;
            acc += c;
        }
        sc.tmp_ids.resize(U);
        int32_t* __restrict tmp = sc.tmp_ids.data();
        for (uint32_t u = 0u; u < U; ++u) {
            const uint32_t nu = sc.bcnt[bkt[u]]++;
            const int32_t blk = u_ids[u];
            tmp[nu]  = blk;
            b2u[uint32_t(blk)] = uint16_t(nu);
        }
        std::memcpy(u_ids, tmp, size_t(U) * sizeof(int32_t));
    }

    static uint32_t fill_slot_from_bitmap_perm_serial(
        uint32_t Rq, uint32_t win_r, uint32_t blks_per_tile,
        const uint64_t* __restrict bmp, uint32_t n_words,
        const uint32_t* __restrict grp_perm,
        const int32_t*  __restrict tb_win,
        const int32_t*  __restrict tm_win,
        uint16_t* __restrict b2u, MetaSlot& slot,
        uint32_t qsort_mode, QSortScratch& qsc)
    {
        const uint32_t rq_pad = std::max<uint32_t>(64u, Rq);
        int32_t*  __restrict u_ids  = slot.h_u_blk_ids;
        int32_t*  __restrict q_qp   = slot.h_q_meta;
        int32_t*  __restrict q_qo   = slot.h_q_meta + rq_pad;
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
        if (qsort_mode != 0u && Rq >= 32u && U >= 64u) {
            qsort_u_ids_in_place(Rq, win_r, U, qsort_mode, grp_perm, tb_win, tm_win, u_ids, b2u, qsc);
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
                q_qp[q] = -1;
                q_qo[q] = -1;
                continue;
            }
            const int32_t* __restrict tb = tb_win + size_t(qo) * kQsaBudget;
            const int32_t* __restrict tm = tm_win + size_t(qo) * 4u;
            const uint32_t n_sel   = uint32_t(tm[0]);
            const int32_t  t_start = tm[1];
            const uint32_t t_cnt   = uint32_t(tm[2]);
            const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
            q_qp[q] = qp;
            q_qo[q] = int32_t(qo);

            if (n_sel >= 8u && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))) {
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

    static constexpr size_t packed_slot_bytes(uint32_t Rq) noexcept {
        return (12288u + size_t(Rq) * kMaskWordsRow * sizeof(uint32_t) + 255u) & ~size_t(255u);
    }

    void bind_packed_slot(int bank, uint32_t slot_idx, uint32_t Rq) noexcept {
        const size_t sb  = packed_slot_bytes(Rq);
        const size_t off = bank_meta_off_[bank];
        bank_meta_off_[bank] = off + sb;
        uint8_t* const hbase = bank_host_base_[bank] + off;
        const uint64_t dbase = bank_dev_base_[bank]  + uint64_t(off);
        MetaSlot& s = slots_[slot_idx];
        s.h_u_blk_ids  = reinterpret_cast<int32_t*>(hbase + 0u);
        s.h_q_meta     = reinterpret_cast<int32_t*>(hbase + 8192u);
        s.h_q_blk_mask = reinterpret_cast<uint32_t*>(hbase + 12288u);
        s.d_u_blk_ids  = dbase + 0ull;
        s.d_q_meta     = dbase + 8192ull;
        s.d_q_blk_mask = dbase + 12288ull;
    }

    void queue_slot_upload_if_hbm(int /*bank*/, const MetaSlot& /*slot*/, uint32_t /*Rq*/, uint32_t /*u_pad_blks*/) {
        // Contiguous bank packing uploads [0 .. bank_meta_off_[bank]) in ONE single synMemCopyAsync at flush!
    }

    void append_single_wave_to_bank(
        int bank, PlanFamily& fam, uint32_t Rq, uint32_t win_q_off, uint32_t n_tiles,
        int32_t max_q_pos, int32_t blk_base, const MetaSlot& slot,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        queue_slot_upload_if_hbm(bank, slot, Rq, n_tiles * fam.blks_per_tile);
        if (n_tiles <= fam.sram_tiles) {
            auto* pl = acquire_plan(fam, bank, PlanKind::Full, n_tiles);
            patch_chunk_plan(*pl, win_q_off, max_q_pos, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                             d_q, d_k_cache, d_v_cache, d_gate, d_out, (n_tiles == 1u), true, skip_gate);
            bank_chains_[bank].push_back(pl);
            return;
        }
        const uint32_t t2 = n_tiles - fam.sram_tiles;
        auto* p1 = acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles);
        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
        patch_chunk_plan(*p1, win_q_off, max_q_pos, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
        patch_chunk_plan(*p2, win_q_off, max_q_pos, blk_base,
                         slot.d_u_blk_ids + uint64_t(fam.sram_tiles * fam.blks_per_tile) * sizeof(int32_t),
                         slot.d_q_meta, slot.d_q_blk_mask,
                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
        bank_chains_[bank].push_back(p1);
        bank_chains_[bank].push_back(p2);
    }

    RunStats run_prefill_impl(
        uint32_t R, const int32_t* top_blocks_host, const int32_t* tail_meta_host,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        if (R == 0u) throw std::invalid_argument("Qwen4QsaPrefillSparse500k: R must be positive");
        const auto t_total0 = std::chrono::steady_clock::now();
        RunStats st{};

        bank_chains_[0].clear(); bank_chains_[1].clear();
        bank_uploads_[0].clear(); bank_uploads_[1].clear();
        bank_meta_off_[0] = 0u; bank_meta_off_[1] = 0u;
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
            if (!use_hbm_meta_prefill_) {
                std::atomic_thread_fence(std::memory_order_release);
            } else if (bank_meta_off_[cur_bank] > 0u) {
                // ONE single contiguous pinned H2D PDMA for the entire packed bank, overlapped with GPU compute!
                const ep4_direct::DirectRuntime::UploadSpan one_span{
                    bank_host_base_[cur_bank], bank_dev_base_[cur_bank], bank_meta_off_[cur_bank]
                };
                rt_.upload_pinned_batch_sync(std::span<const ep4_direct::DirectRuntime::UploadSpan>(&one_span, 1u));
            }
            if (!use_host_code_) rt_.flush_patches_async(chain);
            drain_inflight();
            if (!use_host_code_) rt_.sync_patches();
            prev_cr = rt_.submit_chain_async(chain);
            in_flight = true;
            inflight_bank = cur_bank;
            st.chain_submits += 1u;
            chain.clear();
            bank_uploads_[cur_bank].clear();
            bank_meta_off_[cur_bank] = 0u;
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

        // Card-6 Action-1 Silicon-Calibrated Cost Model (P5+SRAM pt + HBM meta + Q-SORT + Zero-Tile skip_pv + Multi-Wave PP!)
        auto eval_best_rq = [&](uint32_t win_r, uint32_t n_s16,
                                const std::array<uint32_t, 32>& u16, const std::array<uint32_t, 16>& u32,
                                const std::array<uint32_t, 8>&  u64, const std::array<uint32_t, 4>&  u128,
                                const std::array<uint32_t, 2>&  u256, uint32_t u512,
                                uint32_t& out_rq, double& out_est)
        {
            auto gcost = [](uint32_t u, uint32_t bpt, uint32_t sram_t, double us_tile_base,
                            double us_active_512, double gather_per_blk, double base_us, double wave_us,
                            bool has_mw_pp) -> double {
                const uint32_t nt = std::max<uint32_t>(1u, (u + bpt - 1u) / bpt);
                const uint32_t nw = (nt * bpt + kMaxWaveBlocks - 1u) / kMaxWaveBlocks;
                const uint32_t ch = (nt + sram_t - 1u) / sram_t;
                const double g_eff = (has_mw_pp && nt > sram_t) ? (double(bpt * 2u) * gather_per_blk) : (double(u) * gather_per_blk);
                const double ch_pen = (has_mw_pp && nt > sram_t) ? (double((nt + 15u) / 16u - 1u) * 5.0)
                                                                 : (double(ch - 1u) * 6.0);
                return base_us + us_active_512 + double(nt) * us_tile_base + g_eff
                       + ch_pen + double(nw - 1u) * wave_us;
            };
            out_rq = 16u; out_est = 1e18;
            const uint32_t n_g32  = (n_s16 + 1u) >> 1;
            const uint32_t n_g64  = (n_s16 + 3u) >> 2;
            const uint32_t n_g128 = (n_s16 + 7u) >> 3;
            const uint32_t n_g256 = (n_s16 + 15u) >> 4;
            const double mp_disc  = cfg_.enable_mega_plan ? 0.85 : 1.0;
            const bool mw_pp      = cfg_.enable_multiwave_pp;
            const double g_blk    = use_step8_ ? 0.0068 : 0.008;
            {
                double e = 0.0;
                for (uint32_t i = 0; i < n_s16; ++i) {
                    const double d = (u16[i] <= 2048u) ? mp_disc : 1.0;
                    e += gcost(u16[i], 512u, 4u, use_step8_ ? 13.0 : 13.5, 3.0, g_blk, 9.0, mw_pp ? 3.0 : 14.0, mw_pp) * d;
                }
                if (e < out_est) { out_est = e; out_rq = 16u; }
            }
            if (win_r > 16u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g32; ++i) {
                    const double d = (u32[i] <= 2048u) ? mp_disc : 1.0;
                    e += gcost(u32[i], 512u, 4u, use_step8_ ? 16.0 : 16.4, 4.0, g_blk, 9.0, mw_pp ? 2.5 : 18.0, mw_pp) * d;
                }
                if (e < out_est) { out_est = e; out_rq = 32u; }
            }
            if (win_r > 32u && cfg_.max_rq >= 64u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g64; ++i) {
                    const double d = (u64[i] <= 1536u && cfg_.enable_mega_plan) ? 0.85 : 1.0;
                    e += gcost(u64[i], 512u, 4u, use_step8_ ? 21.6 : 22.2, 5.5, g_blk, 9.5, mw_pp ? 2.0 : 18.0, mw_pp) * d;
                }
                if (e < out_est) { out_est = e; out_rq = 64u; }
            }
            if (win_r > 64u && cfg_.max_rq >= 128u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g128; ++i) {
                    const double d = (u128[i] <= 1024u && fam128_.allow_cross_mega && cfg_.enable_mega_plan) ? 0.85 : 1.0;
                    e += gcost(u128[i], 512u, 4u, use_step8_ ? 31.2 : 32.5, 9.0, g_blk, 11.0, mw_pp ? 2.0 : 22.0, mw_pp) * d;
                }
                if (e < out_est) { out_est = e; out_rq = 128u; }
            }
            if (win_r > 128u && cfg_.max_rq >= 256u) {
                double e = 0.0;
                for (uint32_t i = 0; i < n_g256; ++i) {
                    e += gcost(u256[i], 256u, 4u, use_step8_ ? 34.0 : 35.0, 24.0, g_blk, 16.0, 24.0, false);
                }
                if (e < out_est) { out_est = e; out_rq = 256u; }
            }
            if (win_r > 256u && cfg_.max_rq >= 512u) {
                const double e = gcost(u512, 128u, 8u, use_step8_ ? 46.5 : 48.0, 40.0, g_blk, 22.0, 28.0, false);
                if (e < out_est) { out_est = e; out_rq = 512u; }
            }
        };

        auto reduce_slice16 = [&](const std::array<std::vector<uint64_t>, 32>& s16_bmp,
                                  uint32_t n_s16, uint32_t n_words,
                                  std::array<uint32_t, 32>& u16, std::array<uint32_t, 16>& u32,
                                  std::array<uint32_t, 8>&  u64, std::array<uint32_t, 4>&  u128,
                                  std::array<uint32_t, 2>&  u256, uint32_t& u512,
                                  bool write_merged)
        {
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

        auto append_wave_plans = [&](
            int bank, PlanFamily& fam, uint32_t Rq, uint32_t mega_q_off, int32_t max_qp, int32_t blk_base,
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
                    append_single_wave_to_bank(bank, fam, Rq, mega_q_off, wave_tiles, max_qp, blk_base, slot,
                                               d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                } else if (!fam.two_half_wave) {
                    queue_slot_upload_if_hbm(bank, slot, Rq, wave_tiles * bpt);
                    auto* p1 = is_first_wave ? acquire_plan(fam, bank, PlanKind::Head, fam.sram_tiles)
                             : (!is_last_wave ? acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles)
                                              : acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles));
                    patch_chunk_plan(*p1, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                                     d_q, d_k_cache, d_v_cache, d_gate, d_out, false, is_last_wave, skip_gate);
                    bank_chains_[bank].push_back(p1);
                } else {
                    queue_slot_upload_if_hbm(bank, slot, Rq, wave_tiles * bpt);
                    const uint64_t hi_id_off = uint64_t(fam.sram_tiles * bpt) * sizeof(int32_t);
                    if (is_first_wave || !is_last_wave) {
                        auto* p1 = acquire_plan(fam, bank, is_first_wave ? PlanKind::Head : PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::MidHi, fam.sram_tiles);
                        patch_chunk_plan(*p1, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids + hi_id_off, slot.d_q_meta, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        bank_chains_[bank].push_back(p1); bank_chains_[bank].push_back(p2);
                    } else if (wave_tiles <= fam.sram_tiles) {
                        auto* p1 = acquire_plan(fam, bank, PlanKind::TailLo, wave_tiles);
                        patch_chunk_plan(*p1, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1);
                    } else {
                        const uint32_t t2 = wave_tiles - fam.sram_tiles;
                        auto* p1 = acquire_plan(fam, bank, PlanKind::MidLo, fam.sram_tiles);
                        auto* p2 = acquire_plan(fam, bank, PlanKind::TailHi, t2);
                        patch_chunk_plan(*p1, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids, slot.d_q_meta, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, false, skip_gate);
                        patch_chunk_plan(*p2, mega_q_off, max_qp, blk_base, slot.d_u_blk_ids + hi_id_off, slot.d_q_meta, slot.d_q_blk_mask,
                                         d_q, d_k_cache, d_v_cache, d_gate, d_out, false, true, skip_gate);
                        bank_chains_[bank].push_back(p1); bank_chains_[bank].push_back(p2);
                    }
                }
            }
        };

        auto append_multiwave_pp_plans = [&](
            int bank, PlanFamily& fam, uint32_t Rq, uint32_t mega_q_off, int32_t max_qp, int32_t blk_base,
            uint32_t total_tiles, uint32_t n_chunks, const MetaSlot* chunk_slots)
        {
            const uint32_t bpt = fam.blks_per_tile;
            const uint32_t bt  = fam.mega_lay->mega_bank_tiles;
            // Private monitor pool cap = 100 MME mons (4 MME mons/tile -> <= 24 tiles/plan = 96 <= 100!).
            const uint32_t max_take = std::min<uint32_t>(8u, 24u / bt);
            uint32_t c_off = 0u;
            while (c_off < n_chunks) {
                const uint32_t rem = n_chunks - c_off;
                // Keep every sub-plan in [2 .. max_take] chunks (so total_tiles >= 3 always!): (max_take+1) -> (max_take-1) + 2!
                const uint32_t take = (rem <= max_take) ? rem : ((rem == max_take + 1u) ? (max_take - 1u) : max_take);
                const bool is_first = (c_off == 0u);
                const bool is_last  = (c_off + take == n_chunks);
                const uint32_t rem_tiles_at_end = total_tiles - (c_off + take - 1u) * bt;
                const uint32_t last_t = is_last ? rem_tiles_at_end : bt;
                auto* pl = acquire_multiwave_plan(fam, bank, take, last_t, is_first, is_last);
                patch_multiwave_plan_shared(*pl, mega_q_off, max_qp, blk_base,
                                            d_q, d_k_cache, d_v_cache, d_gate, d_out, is_last, skip_gate);
                for (uint32_t ci = 0u; ci < take; ++ci) {
                    const uint32_t ct = (ci + 1u == take) ? last_t : bt;
                    const MetaSlot& sl = chunk_slots[c_off + ci];
                    queue_slot_upload_if_hbm(bank, sl, Rq, ct * bpt);
                    patch_multiwave_plan_chunk(*pl, ci, sl.d_u_blk_ids, sl.d_q_meta, sl.d_q_blk_mask);
                }
                bank_chains_[bank].push_back(pl);
                st.mega_plans_launched += 1u;
                c_off += take;
            }
        };

        // Process mega-windows of up to cfg_.max_mega_r (streaming 2K/4K clustering windows overlapped behind GPU!)
        auto run_mega_window = [&](uint32_t mega_q_off, uint32_t mega_r) {
            const int32_t* __restrict tb_mega = top_blocks_host + size_t(mega_q_off) * kQsaBudget;
            const int32_t* __restrict tm_mega = tail_meta_host  + size_t(mega_q_off) * 4u;

            // Wave 4 Zero-Exposure Streaming Schedule:
            //   - When mega_r >= 4096: Win0 (1024 queries) launches UNCLUSTERED immediately (~0.25 ms CPU exposure ->
            //     GPU starts at t=0.25ms and runs ~5-8 ms!), while BG 3-thread AVX-512BW 64B MH64 / Chunk-S8 clusters
            //     Win1 (7680 queries) in ~2.5 ms (100% hidden behind GPU, ZERO stall!).
            std::vector<uint32_t> mega_perm(mega_r);
            std::iota(mega_perm.begin(), mega_perm.end(), 0u);
            std::future<ClusterWindowResult> pref_fut;
            uint32_t cw_off = 0u;
            while (cw_off < mega_r) {
                uint32_t cw_len = 0u;
                // Consume any externally pre-clustered window launched via begin_async_cluster()!
                if (!pref_fut.valid() && !pre_clusters_.empty()) {
                    const uint32_t abs_off = mega_q_off + cw_off;
                    for (auto it = pre_clusters_.begin(); it != pre_clusters_.end(); ++it) {
                        if (it->q_off == abs_off && it->len > 0u && it->len <= mega_r - cw_off) {
                            cw_len = it->len;
                            pref_fut = std::move(it->fut);
                            pre_clusters_.erase(it);
                            break;
                        }
                    }
                }
                if (cw_len == 0u) {
                    const uint32_t cw_target = (cw_off == 0u && mega_r >= 4096u)
                        ? ((mega_r >= 8192u) ? 2048u : 1024u)
                        : 7168u;
                    cw_len = std::min<uint32_t>(cw_target, mega_r - cw_off);
                }
                const auto tm0 = std::chrono::steady_clock::now();

                bool did_wide_cluster = false;
                if (pref_fut.valid()) {
                    ClusterWindowResult cres = pref_fut.get();
                    if (cres.adopted && cres.perm.size() == cw_len) {
                        for (uint32_t i = 0u; i < cw_len; ++i) mega_perm[cw_off + i] = cw_off + cres.perm[i];
                        did_wide_cluster = true;
                        st.wide_clusters_adopted += 1u;
                        st.used_clustering += 1u;
                    }
                } else if (cfg_.enable_clustering && cw_len >= 512u && !(cw_off == 0u && mega_r >= 4096u)) {
                    const int32_t* __restrict tb_cw = tb_mega + size_t(cw_off) * kQsaBudget;
                    const int32_t* __restrict tm_cw = tm_mega + size_t(cw_off) * 4u;
                    if (tm_cw[size_t(cw_len - 1u) * 4u + 1u] >= 2048) {
                        ClusterWindowResult cres = run_cluster_window_bg(
                            cw_len, false, cfg_.enable_clustering, cfg_.force_rq, tb_cw, tm_cw);
                        if (cres.adopted && cres.perm.size() == cw_len) {
                            for (uint32_t i = 0u; i < cw_len; ++i) mega_perm[cw_off + i] = cw_off + cres.perm[i];
                            did_wide_cluster = true;
                            st.wide_clusters_adopted += 1u;
                            st.used_clustering += 1u;
                        }
                    }
                }

                // Prefetch the NEXT wide clustering window asynchronously while GPU executes this window's sub-chunks!
                const uint32_t next_off = cw_off + cw_len;
                if (cfg_.enable_clustering && next_off < mega_r) {
                    const uint32_t next_len = std::min<uint32_t>(7168u, mega_r - next_off);
                    if (next_len >= 512u && tm_mega[size_t(next_off + next_len - 1u) * 4u + 1u] >= 2048) {
                        const int32_t* tb_nxt = tb_mega + size_t(next_off) * kQsaBudget;
                        const int32_t* tm_nxt = tm_mega + size_t(next_off) * 4u;
                        const bool use_wide_bg = (cw_off > 0u);
                        pref_fut = std::async(std::launch::async, run_cluster_window_bg,
                                              next_len, use_wide_bg, cfg_.enable_clustering, cfg_.force_rq, tb_nxt, tm_nxt);
                    }
                }

                const double clus_ms = elapsed_ms(tm0);
                st.cpu_union_ms += clus_ms;
                if (!in_flight) st.cpu_exposed_ms += clus_ms;

                // Process 512-query subtree chunks over mega_perm[cw_off .. cw_off + cw_len - 1]!
                for (uint32_t sub_off = cw_off; sub_off < cw_off + cw_len; sub_off += 512u) {
                    const uint32_t sub_r = std::min<uint32_t>(512u, cw_off + cw_len - sub_off);
                const auto tc0 = std::chrono::steady_clock::now();
                const uint32_t n_s16 = (sub_r + 15u) >> 4;

                uint32_t max_blk = 0u;
                bool is_dense_causal = (cfg_.force_rq == 0u) && !did_wide_cluster;
                for (uint32_t i = 0u; i < sub_r; ++i) {
                    const uint32_t qo = mega_perm[sub_off + i];
                    const int32_t n_sel   = tm_mega[size_t(qo) * 4u + 0u];
                    const int32_t t_start = tm_mega[size_t(qo) * 4u + 1u];
                    const int32_t t_cnt   = tm_mega[size_t(qo) * 4u + 2u];
                    const uint32_t b = uint32_t(t_start >> 2);
                    if (b > max_blk) max_blk = b;
                    if (is_dense_causal) {
                        const uint32_t nb = b + (t_cnt > 0 ? 1u : 0u);
                        if (nb > 512u || uint32_t(n_sel) != b) is_dense_causal = false;
                    }
                }

                // FAST DENSE CAUSAL PATH (pos < 2048): Q256_K1024 for >=64 tail (1K tile beats Q128_K2048 2K tile!)
                if (is_dense_causal) {
                    constexpr size_t kU64PerRow = kMaskWordsRow / 2u;
                    uint32_t g_off = 0u;
                    while (g_off < sub_r) {
                        const uint32_t rem = sub_r - g_off;
                        const uint32_t win_rq = (rem > 64u  && cfg_.max_rq >= 256u) ? 256u
                                              : (rem > 32u  && cfg_.max_rq >= 64u)  ? 64u
                                              : (rem > 16u)                         ? 32u : 16u;
                        const uint32_t rq_pad = std::max<uint32_t>(64u, win_rq);
                        PlanFamily& fam = family_for(win_rq);
                        const uint32_t bpt = fam.blks_per_tile;
                        const size_t dense_sb = packed_slot_bytes(win_rq);
                        if (cur_slot_in_bank >= kSlotsPerBank || bank_meta_off_[cur_bank] + dense_sb > kBankMetaBytes) {
                            flush_cur_bank();
                        }
                        const uint32_t sidx = uint32_t(cur_bank) * kSlotsPerBank + (cur_slot_in_bank++);
                        bind_packed_slot(cur_bank, sidx, win_rq);
                        MetaSlot& slot = slots_[sidx];
                        int32_t min_qp = 0x7fffffff, max_qp = -1;
                        uint32_t max_b_g = 0u;
                        for (uint32_t q = 0u; q < win_rq; ++q) {
                            const uint32_t idx = g_off + q;
                            if (idx >= sub_r) continue;
                            const uint32_t qo = mega_perm[sub_off + idx];
                            const int32_t t_start = tm_mega[size_t(qo) * 4u + 1u];
                            const int32_t t_cnt   = tm_mega[size_t(qo) * 4u + 2u];
                            const int32_t qp      = t_start + t_cnt - 1;
                            if (qp < min_qp) min_qp = qp;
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
                        int32_t*  __restrict q_qp   = slot.h_q_meta;
                        int32_t*  __restrict q_qo   = slot.h_q_meta + rq_pad;
                        for (uint32_t q = 0u; q < win_rq; ++q) {
                            const uint32_t idx = g_off + q;
                            uint64_t* __restrict mq = mask64 + size_t(q) * kU64PerRow;
                            if (idx >= sub_r) {
                                q_qp[q] = -1; q_qo[q] = -1;
                                std::memset(mq, 0, active_u64 * sizeof(uint64_t));
                                continue;
                            }
                            const uint32_t qo = mega_perm[sub_off + idx];
                            const int32_t t_start = tm_mega[size_t(qo) * 4u + 1u];
                            const int32_t t_cnt   = tm_mega[size_t(qo) * 4u + 2u];
                            q_qp[q] = t_start + t_cnt - 1;
                            q_qo[q] = int32_t(qo);
                            const uint32_t nb = uint32_t(t_start >> 2) + (t_cnt > 0 ? 1u : 0u);
                            const uint32_t full_w = nb >> 6;
                            const uint32_t rem_b  = nb & 63u;
                            for (uint32_t w = 0u; w < full_w; ++w) mq[w] = ~0ull;
                            if (full_w < active_u64) mq[full_w] = rem_b ? ((1ull << rem_b) - 1ull) : 0ull;
                            for (uint32_t w = full_w + 1u; w < active_u64; ++w) mq[w] = 0ull;
                        }
                        record_group(win_rq, U, nt);
                        append_single_wave_to_bank(cur_bank, fam, win_rq, mega_q_off, nt, max_qp, calc_blk_base(min_qp),
                                                   slot, d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                        g_off += win_rq;
                    }
                    const double d_ms = elapsed_ms(tc0);
                    st.cpu_union_ms += d_ms;
                    if (!in_flight) st.cpu_exposed_ms += d_ms;
                    st.used_dense_fast += 1u;
                    if (!in_flight || bank_chains_[cur_bank].size() >= 12u ||
                        cur_slot_in_bank + 8u >= kSlotsPerBank ||
                        bank_meta_off_[cur_bank] + 2u * 1024u * 1024u >= kBankMetaBytes) {
                        flush_cur_bank();
                    }
                    continue;
                }

                const uint32_t n_words = (max_blk + 64u) >> 6;
                ensure_bitmap_capacity(n_words, max_blk + 64u);

                std::array<uint32_t, 512> sub_perm{};
                sub_perm.fill(kDummyQo);
                for (uint32_t i = 0u; i < sub_r; ++i) sub_perm[i] = mega_perm[sub_off + i];

                std::array<int32_t, 32> min_qp16{}, max_qp16{};
                auto build_s16 = [&](std::array<std::vector<uint64_t>, 32>& dst_bmp,
                                     const std::array<uint32_t, 512>& perm)
                {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(omp_threads_) if(omp_threads_ > 1)
#endif
                    for (int s = 0; s < int(n_s16); ++s) {
                        uint64_t* __restrict lbmp = dst_bmp[s].data();
                        std::memset(lbmp, 0, size_t(n_words) * sizeof(uint64_t));
                        int32_t mnq = 0x7fffffff, mxq = -1;
                        const uint32_t q0 = uint32_t(s) << 4;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t qo = perm[q0 + i];
                            if (qo >= mega_r) continue;
                            const int32_t* __restrict tb = tb_mega + size_t(qo) * kQsaBudget;
                            const int32_t* __restrict tm = tm_mega + size_t(qo) * 4u;
                            const uint32_t n_sel   = uint32_t(tm[0]);
                            const int32_t  t_start = tm[1];
                            const uint32_t t_cnt   = uint32_t(tm[2]);
                            const int32_t  qp      = t_start + int32_t(t_cnt) - 1;
                            if (qp < mnq) mnq = qp;
                            if (qp > mxq) mxq = qp;
                            if (n_sel >= 8u && ((uint32_t(tb[0]) >> 6) == (uint32_t(tb[1]) >> 6))) {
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
                        min_qp16[s] = mnq;
                        max_qp16[s] = mxq;
                    }
                };

                build_s16(slice16_bmp_, sub_perm);

                std::array<uint32_t, 32> u16{};
                std::array<uint32_t, 16> u32{};
                std::array<uint32_t, 8>  u64{};
                std::array<uint32_t, 4>  u128{};
                std::array<uint32_t, 2>  u256{};
                uint32_t u512 = 0u;
                reduce_slice16(slice16_bmp_, n_s16, n_words, u16, u32, u64, u128, u256, u512, true);

                uint32_t win_rq = 16u;
                double best_est = 1e18;
                if (cfg_.force_rq != 0u) {
                    win_rq = std::min<uint32_t>(cfg_.force_rq, cfg_.max_rq);
                } else {
                    eval_best_rq(sub_r, n_s16, u16, u32, u64, u128, u256, u512, win_rq, best_est);
                }

                const double p1_ms = elapsed_ms(tc0);
                st.cpu_union_ms += p1_ms;
                if (!in_flight) st.cpu_exposed_ms += p1_ms;

                const uint32_t slices_per_grp = win_rq >> 4;
                const uint32_t rq_shift = log2_u32(win_rq);
                const uint32_t n_grps = (sub_r + win_rq - 1u) / win_rq;
                PlanFamily& fam = family_for(win_rq);
                const uint32_t bpt = fam.blks_per_tile;
                const uint32_t wt  = fam.wave_tiles;

                std::array<uint32_t, 32> grp_u{}, grp_tiles{}, grp_waves{};
                std::array<bool, 32>     grp_mw_pp{};
                std::array<int32_t, 32>  grp_min_qp{}, grp_max_qp{};
                for (uint32_t g = 0u; g < n_grps; ++g) {
                    const uint32_t s_lo = g * slices_per_grp;
                    const uint32_t s_hi = std::min<uint32_t>(s_lo + slices_per_grp, n_s16);
                    int32_t mnq = 0x7fffffff, mxq = -1;
                    for (uint32_t s = s_lo; s < s_hi; ++s) {
                        if (min_qp16[s] < mnq) mnq = min_qp16[s];
                        if (max_qp16[s] > mxq) mxq = max_qp16[s];
                    }
                    grp_min_qp[g] = mnq;
                    grp_max_qp[g] = mxq;
                    const uint32_t gu = (win_rq == 512u) ? u512 : (win_rq == 256u) ? u256[g] : (win_rq == 128u) ? u128[g]
                                      : (win_rq == 64u)  ? u64[g] : (win_rq == 32u) ? u32[g] : u16[g];
                    grp_u[g] = gu;
                    const uint32_t nt = std::max<uint32_t>(1u, (gu + bpt - 1u) / bpt);
                    grp_tiles[g] = nt;
                    bool use_pp = false;
                    uint32_t nw = (nt + wt - 1u) / wt;
                    if (cfg_.enable_multiwave_pp && fam.mega_lay != nullptr && nt > fam.sram_tiles) {
                        const uint32_t bt = fam.mega_lay->mega_bank_tiles;
                        const uint32_t nc = (nt + bt - 1u) / bt;
                        if (nc >= 2u && nc <= kSlotsPerBank) {
                            use_pp = true;
                            nw = nc;
                        }
                    }
                    grp_mw_pp[g] = use_pp;
                    grp_waves[g] = nw;
                }

                // Parallel metadata slot build + Cross-Group Double-Buffered Mega-Plan batching!
                // On the very first sub-chunk (when GPU is idle), launch a small fast first batch (`first_target`)
                // immediately so the remaining groups overlap 100% behind the GPU!
                constexpr size_t kU64PerRow = kMaskWordsRow / 2u;
                const uint32_t first_target = (!in_flight && n_grps >= 2u)
                    ? std::max<uint32_t>(1u, std::min<uint32_t>(8u, n_grps / 4u)) : n_grps;
                bool is_first_batch = true;
                uint32_t g_cur = 0u;
                const size_t slot_sb = packed_slot_bytes(win_rq);
                while (g_cur < n_grps) {
                    const uint32_t max_g_end = is_first_batch ? std::min<uint32_t>(n_grps, g_cur + first_target) : n_grps;
                    is_first_batch = false;
                    if (cur_slot_in_bank + grp_waves[g_cur] > kSlotsPerBank ||
                        bank_meta_off_[cur_bank] + size_t(grp_waves[g_cur]) * slot_sb > kBankMetaBytes) {
                        flush_cur_bank();
                    }
                    uint32_t g_lo = g_cur, g_hi = g_lo, batch_slots = 0u;
                    bool batch_has_mw = false;
                    while (g_hi < max_g_end) {
                        const uint32_t nw = grp_waves[g_hi];
                        if (batch_slots > 0u &&
                            (cur_slot_in_bank + batch_slots + nw > kSlotsPerBank ||
                             bank_meta_off_[cur_bank] + size_t(batch_slots + nw) * slot_sb > kBankMetaBytes)) {
                            break;
                        }
                        batch_slots += nw;
                        if (nw > 1u) batch_has_mw = true;
                        ++g_hi;
                    }
                    g_cur = g_hi;
                    const uint32_t cnt = g_hi - g_lo;
                    const uint32_t slot_base = uint32_t(cur_bank) * kSlotsPerBank + cur_slot_in_bank;
                    for (uint32_t si = 0u; si < batch_slots; ++si) {
                        bind_packed_slot(cur_bank, slot_base + si, win_rq);
                    }
                    cur_slot_in_bank += batch_slots;

                    std::array<uint32_t, 32> grp_slot_off{};
                    { uint32_t acc_s = slot_base; for (uint32_t bi = 0; bi < cnt; ++bi) { grp_slot_off[bi] = acc_s; acc_s += grp_waves[g_lo + bi]; } }

                    const auto tcb = std::chrono::steady_clock::now();
                    std::array<uint32_t, 32> out_u{};
                    std::array<size_t, 32>   out_active_u64{};
                    const uint32_t rq_pad = std::max<uint32_t>(64u, win_rq);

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
                                const uint64_t* gbmp = (s_hi <= s_lo + 1u) ? slice16_bmp_[s_lo].data() : [&]() {
                                    uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                    for (uint32_t w = 0u; w < n_words; ++w) {
                                        uint64_t v = slice16_bmp_[s_lo][w];
                                        for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= slice16_bmp_[s][w];
                                        dst_b[w] = v;
                                    }
                                    return static_cast<const uint64_t*>(dst_b);
                                }();
                                out_u[bi] = fill_slot_from_bitmap_perm_serial(
                                    win_rq, mega_r, bpt, gbmp, n_words,
                                    &sub_perm[g * win_rq], tb_mega, tm_mega,
                                    thr_b2u_[tid].data(), slots_[grp_slot_off[bi]],
                                    cfg_.qsort_mode, thr_qsort_[tid]);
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
                                    if (win_rq == 512u) {
                                        gbmp = merged_bmp_.data();
                                    } else if (s_hi <= s_lo + 1u) {
                                        gbmp = slice16_bmp_[s_lo].data();
                                    } else {
                                        uint64_t* __restrict dst_b = thr_bmp_[bi].data();
                                        for (uint32_t w = 0u; w < n_words; ++w) {
                                            uint64_t v = slice16_bmp_[s_lo][w];
                                            for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= slice16_bmp_[s][w];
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
                                    if (cfg_.qsort_mode != 0u && win_rq >= 32u && U >= 64u) {
                                        qsort_u_ids_in_place(win_rq, mega_r, U, cfg_.qsort_mode, &sub_perm[g * win_rq],
                                                             tb_mega, tm_mega, u_ids, b2u, thr_qsort_[bi]);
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
                                    const uint32_t qo = sub_perm[(g_lo + bi) * win_rq + q];
                                    MetaSlot& slot = slots_[grp_slot_off[bi]];
                                    uint64_t* __restrict mq = reinterpret_cast<uint64_t*>(slot.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    std::memset(mq, 0, out_active_u64[bi] * sizeof(uint64_t));
                                    if (qo >= mega_r) {
                                        slot.h_q_meta[q] = -1;
                                        slot.h_q_meta[rq_pad + q] = -1;
                                        continue;
                                    }
                                    const int32_t*  __restrict tb   = tb_mega + size_t(qo) * kQsaBudget;
                                    const int32_t*  __restrict tm   = tm_mega + size_t(qo) * 4u;
                                    const uint16_t* __restrict rb2u = thr_b2u_[bi].data();
                                    const uint32_t n_sel   = uint32_t(tm[0]);
                                    const int32_t  t_start = tm[1];
                                    const uint32_t t_cnt   = uint32_t(tm[2]);
                                    slot.h_q_meta[q]          = t_start + int32_t(t_cnt) - 1;
                                    slot.h_q_meta[rq_pad + q] = int32_t(qo);
                                    if (n_sel >= 8u && ((rb2u[uint32_t(tb[0])] >> 6) == (rb2u[uint32_t(tb[1])] >> 6))) {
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
                        // MULTI-WAVE PARALLEL PATH (U > 2048 blocks)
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
                            const uint64_t* gbmp = (s_hi <= s_lo + 1u) ? slice16_bmp_[s_lo].data() : [&]() {
                                uint64_t* __restrict dst_b = thr_bmp_[tid].data();
                                for (uint32_t w = 0u; w < n_words; ++w) {
                                    uint64_t v = slice16_bmp_[s_lo][w];
                                    for (uint32_t s = s_lo + 1u; s < s_hi; ++s) v |= slice16_bmp_[s][w];
                                    dst_b[w] = v;
                                }
                                return static_cast<const uint64_t*>(dst_b);
                            }();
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
                            if (cfg_.qsort_mode != 0u && win_rq >= 32u && ids.size() >= 64u) {
                                qsort_u_ids_in_place(win_rq, mega_r, uint32_t(ids.size()), cfg_.qsort_mode,
                                                     &sub_perm[g * win_rq], tb_mega, tm_mega,
                                                     ids.data(), b2u, thr_qsort_[tid]);
                            }
                            const uint32_t tot_t   = grp_tiles[g];
                            const uint32_t nw      = grp_waves[g];
                            const uint32_t c_tiles = grp_mw_pp[g] ? fam.mega_lay->mega_bank_tiles : wt;
                            const uint32_t c_blks  = c_tiles * bpt;
                            ids.resize(size_t(tot_t) * bpt, -1);
                            const uint32_t s0 = grp_slot_off[bi];
                            for (uint32_t wv = 0u; wv < nw; ++wv) {
                                const uint32_t wt_cur = std::min<uint32_t>(c_tiles, tot_t - wv * c_tiles);
                                MetaSlot& sl = slots_[s0 + wv];
                                std::memcpy(sl.h_u_blk_ids, ids.data() + size_t(wv * c_tiles) * bpt,
                                            size_t(wt_cur) * bpt * sizeof(int32_t));
                            }
                            for (uint32_t q = 0u; q < win_rq; ++q) {
                                const uint32_t qo = sub_perm[g * win_rq + q];
                                for (uint32_t wv = 0u; wv < nw; ++wv) {
                                    const uint32_t wt_cur = std::min<uint32_t>(c_tiles, tot_t - wv * c_tiles);
                                    MetaSlot& sl = slots_[s0 + wv];
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(sl.h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    std::memset(mq, 0, size_t(wt_cur * (bpt >> 6)) * sizeof(uint64_t));
                                    if (qo >= mega_r) {
                                        sl.h_q_meta[q] = -1; sl.h_q_meta[rq_pad + q] = -1;
                                    } else {
                                        const int32_t* tm = tm_mega + size_t(qo) * 4u;
                                        sl.h_q_meta[q]          = tm[1] + tm[2] - 1;
                                        sl.h_q_meta[rq_pad + q] = int32_t(qo);
                                    }
                                }
                                if (qo >= mega_r) continue;
                                const int32_t* tb = tb_mega + size_t(qo) * kQsaBudget;
                                const int32_t* tm = tm_mega + size_t(qo) * 4u;
                                const uint32_t n_sel = uint32_t(tm[0]);
                                for (uint32_t k = 0u; k < n_sel; ++k) {
                                    const uint32_t u  = b2u[uint32_t(tb[k])];
                                    const uint32_t wv = u / c_blks;
                                    const uint32_t lu = u - wv * c_blks;
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(slots_[s0 + wv].h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    mq[lu >> 6] |= (1ull << (lu & 63u));
                                }
                                if (tm[2] > 0) {
                                    const uint32_t u  = b2u[uint32_t(tm[1] >> 2)];
                                    const uint32_t wv = u / c_blks;
                                    const uint32_t lu = u - wv * c_blks;
                                    uint64_t* mq = reinterpret_cast<uint64_t*>(slots_[s0 + wv].h_q_blk_mask) + size_t(q) * kU64PerRow;
                                    mq[lu >> 6] |= (1ull << (lu & 63u));
                                }
                            }
                        }
                    }

                    const double cb_ms = elapsed_ms(tcb);
                    st.cpu_union_ms += cb_ms;
                    if (!in_flight) st.cpu_exposed_ms += cb_ms;

                    // Emit Double-Buffered Cross-Group Mega-Plans for contiguous runs of same-(Rq, nt) groups!
                    uint32_t bi = 0u;
                    while (bi < cnt) {
                        const uint32_t g0 = g_lo + bi;
                        const uint32_t nt = grp_tiles[g0];
                        const uint32_t nw = grp_waves[g0];
                        const bool can_mega = cfg_.enable_mega_plan && fam.allow_cross_mega && fam.mega_lay != nullptr &&
                                              nw == 1u && nt >= 1u && nt <= fam.mega_lay->mega_bank_tiles;
                        if (can_mega) {
                            const uint32_t max_k = max_mega_k_for_nt(nt);
                            uint32_t run_k = 1u;
                            while (bi + run_k < cnt && run_k < max_k &&
                                   grp_waves[g_lo + bi + run_k] == 1u && grp_tiles[g_lo + bi + run_k] == nt) {
                                ++run_k;
                            }
                            if (run_k >= 2u) {
                                auto* mpl = acquire_mega_plan(fam, cur_bank, nt, run_k);
                                patch_mega_plan_shared(*mpl, mega_q_off, nt, d_q, d_k_cache, d_v_cache, d_gate, d_out, skip_gate);
                                for (uint32_t k = 0u; k < run_k; ++k) {
                                    const uint32_t gk = g_lo + bi + k;
                                    const MetaSlot& sl = slots_[grp_slot_off[bi + k]];
                                    queue_slot_upload_if_hbm(cur_bank, sl, win_rq, nt * bpt);
                                    record_group(win_rq, out_u[bi + k], nt);
                                    patch_mega_plan_group(*mpl, k, grp_max_qp[gk], calc_blk_base(grp_min_qp[gk]),
                                                          sl.d_u_blk_ids, sl.d_q_meta, sl.d_q_blk_mask);
                                }
                                bank_chains_[cur_bank].push_back(mpl);
                                st.mega_plans_launched += 1u;
                                bi += run_k;
                                continue;
                            }
                        }
                        record_group(win_rq, out_u[bi], nt);
                        if (nw > 1u) st.multi_wave_count += 1u;
                        if (grp_mw_pp[g0]) {
                            append_multiwave_pp_plans(cur_bank, fam, win_rq, mega_q_off,
                                                      grp_max_qp[g0], calc_blk_base(grp_min_qp[g0]),
                                                      nt, nw, &slots_[grp_slot_off[bi]]);
                        } else {
                            append_wave_plans(cur_bank, fam, win_rq, mega_q_off, grp_max_qp[g0], calc_blk_base(grp_min_qp[g0]),
                                              nt, nw, &slots_[grp_slot_off[bi]]);
                        }
                        ++bi;
                    }
                    // Flush every 512-query sub-chunk to keep GPU 100% continuously overlapped with CPU union building!
                    flush_cur_bank();
                }
            }
            cw_off += cw_len;
        }
        };

        uint32_t q_off = 0u;
        while (q_off < R) {
            const uint32_t mega_r = std::min<uint32_t>(cfg_.max_mega_r, R - q_off);
            run_mega_window(q_off, mega_r);
            q_off += mega_r;
        }
        flush_cur_bank();
        drain_inflight();
        clear_async_clusters();
        st.total_ms = elapsed_ms(t_total0);
        return st;
    }

    // Helper: emit gather TPC stage into any DirectPlan
    void emit_gather_stage(
        ep4_direct::DirectPlan& pl, uint32_t Rq, uint32_t n_tiles_total, uint32_t g_n_tiles,
        uint32_t g_tile_off, uint32_t g_q_mode, uint32_t bpt, uint32_t tile_shift, uint32_t win_r_dim,
        const SramLayout& lay, uint32_t kv_bk,
        int wait_sob, uint32_t wait_tgt, int sig_sob,
        int tag_k, int tag_v, int tag_ids, int tag_qmeta, int tag_mask, int tag_q, int tag_pt,
        int stag_qoff, int stag_maxqp, int stag_blkbase, int stag_slot)
    {
        const uint32_t rq_pad = std::max<uint32_t>(64u, Rq);
        ep4_direct::DirectTpcTensor t_qin = cfg_.q_grouped
            ? t4(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, cfg_.grouped_q_r, kAttnHkv)
            : t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, kAttnD, kAttnHq, win_r_dim);
        const uint32_t cfg_word = (g_q_mode & 0xffu) | ((g_n_tiles & 0xffu) << 8)
                                | ((tile_shift & 0xfu) << 16) | ((g_tile_off & 0xffu) << 20);
        if (cfg_.paged) {
            std::array<ep4_direct::DirectTpcTensor, 13> tg = {
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  n_tiles_total * bpt),
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  rq_pad, 2u),
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                t_qin,
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  cfg_.max_pages, cfg_.max_slots),
                t4(lay.s_k_gath[kv_bk],     ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles_total),
                t4(lay.s_v_gath[kv_bk],     ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles_total),
                t2(lay.s_blk_ids[kv_bk],    ep4_direct::DType::I32,  bpt, n_tiles_total),
                t4(lay.s_q_slice[kv_bk],    ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, Rq, kAttnHkv),
                t2(lay.s_q_meta[kv_bk],     ep4_direct::DType::I32,  rq_pad, 5u),
                t2(lay.s_q_blk_mask[kv_bk], ep4_direct::DType::I32,  kMaskWordsRow, Rq),
            };
            std::array<int, 13> ptg = (g_q_mode == 5u)
                ? std::array<int, 13>{tag_k, tag_v, tag_ids, -1, -1, -1, tag_pt, -1, -1, -1, -1, -1, -1}
                : std::array<int, 13>{tag_k, tag_v, tag_ids, tag_qmeta, tag_mask, tag_q, tag_pt, -1, -1, -1, -1, -1, -1};
            std::array<uint32_t, 6> sg = {Rq, 0u, cfg_word, 0u, 0u, 0u};
            std::array<int, 6> stg = (g_q_mode == 5u)
                ? std::array<int, 6>{-1, -1, -1, stag_maxqp, -1, stag_slot}
                : std::array<int, 6>{-1, stag_qoff, -1, stag_maxqp, stag_blkbase, stag_slot};
            pl.add_tpc(isa_gather_, tg, sg, g_n_tiles * bpt, 24u, wait_sob, wait_tgt, sig_sob, 0xe, ptg, stg);
        } else {
            std::array<ep4_direct::DirectTpcTensor, 12> tg = {
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                t3(dummy_hbm_.addr(), ep4_direct::DType::BF16, 1024u, cfg_.kv_cap >> 2, kAttnHkv),
                t1(dummy_hbm_.addr(), ep4_direct::DType::I32,  n_tiles_total * bpt),
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  rq_pad, 2u),
                t2(dummy_hbm_.addr(), ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                t_qin,
                t4(lay.s_k_gath[kv_bk],     ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles_total),
                t4(lay.s_v_gath[kv_bk],     ep4_direct::DType::BF16, 1024u, bpt, kAttnHkv, n_tiles_total),
                t2(lay.s_blk_ids[kv_bk],    ep4_direct::DType::I32,  bpt, n_tiles_total),
                t4(lay.s_q_slice[kv_bk],    ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, Rq, kAttnHkv),
                t2(lay.s_q_meta[kv_bk],     ep4_direct::DType::I32,  rq_pad, 5u),
                t2(lay.s_q_blk_mask[kv_bk], ep4_direct::DType::I32,  kMaskWordsRow, Rq),
            };
            std::array<int, 12> ptg = (g_q_mode == 5u)
                ? std::array<int, 12>{tag_k, tag_v, tag_ids, -1, -1, -1, -1, -1, -1, -1, -1, -1}
                : std::array<int, 12>{tag_k, tag_v, tag_ids, tag_qmeta, tag_mask, tag_q, -1, -1, -1, -1, -1, -1};
            std::array<uint32_t, 5> sg = {Rq, 0u, cfg_word, 0u, 0u};
            std::array<int, 5> stg = (g_q_mode == 5u)
                ? std::array<int, 5>{-1, -1, -1, stag_maxqp, -1}
                : std::array<int, 5>{-1, stag_qoff, -1, stag_maxqp, stag_blkbase};
            pl.add_tpc(isa_gather_, tg, sg, g_n_tiles * bpt, 24u, wait_sob, wait_tgt, sig_sob, 0xe, ptg, stg);
        }
    }

    // Helper: emit Wave 5 step8_core/step8_epi (or legacy fused_step when use_step8_==false!)
    void emit_fused_stage(
        ep4_direct::DirectPlan& pl, uint32_t Rq, uint32_t n_tiles, uint32_t bpt, uint32_t win_r_dim,
        const SramLayout& lay, uint32_t kv_bk,
        uint32_t sm_tile, uint32_t sm_buf, uint32_t pv_buf, uint64_t oacc_addr,
        bool do_pv, bool is_pv_first, bool do_sm, bool is_sm_first, bool is_pv_final, bool mask_hi16,
        int wait_sob, uint32_t wait_tgt, int sig_sob,
        int tag_gate, int tag_out, int stag_pvflags, int stag_blkbase)
    {
        const uint32_t Ck = lay.ck;
        const uint32_t rows = kAttnGqaGroup * Rq;
        const uint32_t rq_pad = std::max<uint32_t>(64u, Rq);
        const uint64_t sp_addr = lay.s_sp[sm_buf];
        const uint32_t fl = (is_sm_first ? 1u : 0u) | (mask_hi16 ? 2u : 0u) | (do_pv ? 4u : 0u)
                          | (is_pv_first ? 8u : 0u) | (do_sm ? 16u : 0u) | (is_pv_final ? 32u : 0u);
        if (use_step8_) {
            if (is_pv_final) {
                std::array<ep4_direct::DirectTpcTensor, 7> te = {
                    t2(lay.s_q_meta[kv_bk],      ep4_direct::DType::I32,  rq_pad, 5u),
                    t3(lay.s_pv[pv_buf],         ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                    t2(lay.s_alpha[pv_buf],      ep4_direct::DType::F32,  64u, 2u * Rq),
                    t2(lay.s_ml,                 ep4_direct::DType::F32,  64u, 2u * Rq),
                    t2(dummy_hbm_.addr(),        ep4_direct::DType::BF16, kAttnODim, win_r_dim),
                    t3(oacc_addr,                ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                    t2(dummy_hbm_.addr(),        ep4_direct::DType::BF16, kAttnODim, win_r_dim),
                };
                std::array<int, 7> pte = {-1, -1, -1, -1, tag_gate, -1, tag_out};
                std::array<uint32_t, 1> se  = {fl};
                std::array<int, 1>      ste = {stag_pvflags};
                pl.add_tpc(isa_step8_epi_, te, se, 2u * Rq, 24u, wait_sob, wait_tgt, sig_sob, 0xe, pte, ste);
            } else {
                std::array<ep4_direct::DirectTpcTensor, 10> tc = {
                    t3(sp_addr,                  ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
                    t2(lay.s_q_meta[kv_bk],      ep4_direct::DType::I32,  rq_pad, 5u),
                    t2(lay.s_blk_ids[kv_bk],     ep4_direct::DType::I32,  bpt, n_tiles),
                    t2(lay.s_q_blk_mask[kv_bk],  ep4_direct::DType::I32,  kMaskWordsRow, Rq),
                    t3(lay.s_pv[pv_buf],         ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                    t2(lay.s_alpha[pv_buf],      ep4_direct::DType::F32,  64u, 2u * Rq),
                    t3(sp_addr,                  ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
                    t2(lay.s_ml,                 ep4_direct::DType::F32,  64u, 2u * Rq),
                    t2(lay.s_alpha[sm_buf],      ep4_direct::DType::F32,  64u, 2u * Rq),
                    t3(oacc_addr,                ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
                };
                std::array<int, 10> ptc = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                std::array<uint32_t, 3> sc  = {kl_u32_, sm_tile, fl};
                std::array<int, 3>      stc = {-1, -1, -1};
                pl.add_tpc(isa_step8_core_, tc, sc, 2u * Rq, 24u, wait_sob, wait_tgt, sig_sob, 0xe, ptc, stc);
            }
            return;
        }
        std::array<ep4_direct::DirectTpcTensor, 12> tf = {
            t3(sp_addr,                  ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
            t2(lay.s_q_meta[kv_bk],      ep4_direct::DType::I32,  rq_pad, 5u),
            t2(lay.s_blk_ids[kv_bk],     ep4_direct::DType::I32,  bpt, n_tiles),
            t2(lay.s_q_blk_mask[kv_bk],  ep4_direct::DType::I32,  kMaskWordsRow, Rq),
            t3(lay.s_pv[pv_buf],         ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
            t2(lay.s_alpha[pv_buf],      ep4_direct::DType::F32,  64u, 4u * Rq),
            t2(dummy_hbm_.addr(),        ep4_direct::DType::BF16, kAttnODim, win_r_dim),
            t3(sp_addr,                  ep4_direct::DType::BF16, Ck, rows, kAttnHkv),
            t2(lay.s_ml,                 ep4_direct::DType::F32,  64u, 4u * Rq),
            t2(lay.s_alpha[sm_buf],      ep4_direct::DType::F32,  64u, 4u * Rq),
            t3(oacc_addr,                ep4_direct::DType::F32,  kAttnD, rows, kAttnHkv),
            t2(dummy_hbm_.addr(),        ep4_direct::DType::BF16, kAttnODim, win_r_dim),
        };
        std::array<int, 12> ptf = {
            -1, -1, -1, -1, -1, -1, is_pv_final ? tag_gate : -1,
            -1, -1, -1, -1, is_pv_final ? tag_out : -1
        };
        std::array<uint32_t, 4> sf  = {kl_u32_, sm_tile, fl, 0u};
        std::array<int, 4>      stf = {-1, -1, is_pv_final ? stag_pvflags : -1, do_sm ? stag_blkbase : -1};
        pl.add_tpc(isa_fused_step_, tf, sf, 4u * Rq, 24u, wait_sob, wait_tgt, sig_sob, 0xe, ptf, stf);
    }

    // =========================================================================
    // DOUBLE-BUFFERED CROSS-GROUP MEGA-PLAN BUILDER (`K` groups in ONE DirectPlan!)
    //   - Uses 2 SRAM KV banks (`bk = g & 1`) with 100% MME/TPC overlap:
    //       * `gather(g+1 -> bk^1)` overlaps with `PV(g, last)`!
    //       * `QK(g+1, 0)` (and `QK(g+1, 1)` for nt>=2!) overlaps with `epi(g)`!
    //   - Uses zero-`s_oacc` 2-tile fused epilogue (`out3 = s_pv[0], in4 = s_pv[1]`) when nt == 2!
    //   - Reuses 8 cumulative SOBs (0..7) across all K groups!
    // =========================================================================
    std::unique_ptr<ep4_direct::DirectPlan> build_mega_plan(
        uint32_t Rq, uint32_t n_tiles, uint32_t K, uint32_t q_mode,
        const SramLayout& lay, const ep4_direct::MmeTemplate& m_qk, const ep4_direct::MmeTemplate& m_pv,
        bool host_code, uint32_t win_r_dim)
    {
        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        pl->set_host_code(host_code);

        const uint32_t Ck = lay.ck;
        const uint32_t bpt = Ck >> 2;
        const uint32_t tile_shift = log2_u32(bpt);
        const uint64_t tile_bytes = 2ull * uint64_t(Ck) * kAttnD * 2ull;
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;

        // Cumulative SOB allocation (only 7 SOBs total — 100% explicit RAW/WAR barriers!)
        constexpr int kSobGath  = 0;  // gather(g=0) completion
        constexpr int kSobQk0   = 1;  // QK(g, 0) [+ epi(g-1) when g>=1]
        constexpr int kSobSm0   = 2;  // sm(g, even) + QK(g, odd) [or PV(n-2) on final tile]
        constexpr int kSobSm1   = 3;  // sm(g, odd) + QK(g, even) [or PV(n-2) on final tile]
        constexpr int kSobPv0   = 4;  // PV(g, even)
        constexpr int kSobPv1   = 5;  // PV(g, odd)
        constexpr int kSobReady = 6;  // combined {PV(g, last) [+ pv_acc(g, n-2)] + gather(g+1)} barrier!
        uint32_t acc[7] = {};

        // Shared tags: 0=k, 1=v, 2=q, 3=gate, 4=out, 5=pt; SRFs: 0=qoff, 1=slot, 2=pvflags
        // Group k tags: addr 10+k*3+{0:ids, 1:qmeta, 2:mask}; SRF 10+k*2+{0:maxqp, 1:blkbase}
        auto g_tag_ids  = [](uint32_t k) { return int(10u + k * 3u + 0u); };
        auto g_tag_qm   = [](uint32_t k) { return int(10u + k * 3u + 1u); };
        auto g_tag_msk  = [](uint32_t k) { return int(10u + k * 3u + 2u); };
        auto g_stag_mqp = [](uint32_t k) { return int(10u + k * 2u + 0u); };
        auto g_stag_bb  = [](uint32_t k) { return int(10u + k * 2u + 1u); };

        // Prologue: gather(g=0 -> bk=0) -> QK(g=0, t=0) [and QK(g=0, t=1) joining sm(0,0) on kSobSm0 if nt>=2!]
        emit_gather_stage(*pl, Rq, n_tiles, n_tiles, 0u, q_mode, bpt, tile_shift, win_r_dim,
                          lay, 0u, -1, 0u, kSobGath, 0, 1, g_tag_ids(0), g_tag_qm(0), g_tag_msk(0), 2, 5,
                          0, g_stag_mqp(0), g_stag_bb(0), 1);
        acc[kSobGath] += 24u;

        pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull,
                    kSobGath, acc[kSobGath], kSobQk0);
        acc[kSobQk0] += sc_qk;
        if (n_tiles >= 2u) {
            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + tile_bytes, lay.s_sp[1], 0ull,
                        kSobGath, acc[kSobGath], kSobSm0);
            acc[kSobSm0] += sc_qk;
        }

        for (uint32_t g = 0u; g < K; ++g) {
            const uint32_t bk      = g & 1u;
            const uint32_t bk_next = bk ^ 1u;
            const bool     has_nxt = (g + 1u < K);

            if (n_tiles == 1u) {
                // sm(g, 0) waits QK(g, 0) [+ epi(g-1) when g>=1] -> 100% WAR-safe on s_ml & s_pv[0]!
                emit_fused_stage(*pl, Rq, 1u, bpt, win_r_dim, lay, bk,
                                 0u, 0u, 0u, lay.s_oacc, false, false, true, true, false, false,
                                 kSobQk0, acc[kSobQk0], kSobSm0, 3, 4, 2, g_stag_bb(g));
                acc[kSobSm0] += 24u;

                if (has_nxt) {
                    // PV(g, 0) || gather(g+1 -> bk_next) -> BOTH signal kSobReady!
                    // For g>=1, gather waits kSobSm0 (strictly after epi(g-1) finished reading bk_next!).
                    pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[bk], lay.s_pv[0], 0ull,
                                kSobSm0, acc[kSobSm0], kSobReady);
                    acc[kSobReady] += sc_pv;
                    const int g_wsob = (g == 0u) ? -1 : kSobSm0;
                    const uint32_t g_wtgt = (g == 0u) ? 0u : acc[kSobSm0];
                    emit_gather_stage(*pl, Rq, 1u, 1u, 0u, q_mode, bpt, tile_shift, win_r_dim,
                                      lay, bk_next, g_wsob, g_wtgt, kSobReady, 0, 1,
                                      g_tag_ids(g + 1u), g_tag_qm(g + 1u), g_tag_msk(g + 1u), 2, 5,
                                      0, g_stag_mqp(g + 1u), g_stag_bb(g + 1u), 1);
                    acc[kSobReady] += 24u;
                    // epi(g) || QK(g+1, 0) -> BOTH wait kSobReady AND BOTH signal kSobQk0!
                    emit_fused_stage(*pl, Rq, 1u, bpt, win_r_dim, lay, bk,
                                     0u, 0u, 0u, lay.s_oacc, true, true, false, false, true, false,
                                     kSobReady, acc[kSobReady], kSobQk0, 3, 4, 2, g_stag_bb(g));
                    acc[kSobQk0] += 24u;
                    pl->add_mme(m_qk, lay.s_q_slice[bk_next], lay.s_k_gath[bk_next], lay.s_sp[0], 0ull,
                                kSobReady, acc[kSobReady], kSobQk0);
                    acc[kSobQk0] += sc_qk;
                } else {
                    pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[bk], lay.s_pv[0], 0ull,
                                kSobSm0, acc[kSobSm0], kSobPv0);
                    acc[kSobPv0] += sc_pv;
                    emit_fused_stage(*pl, Rq, 1u, bpt, win_r_dim, lay, bk,
                                     0u, 0u, 0u, lay.s_oacc, true, true, false, false, true, false,
                                     kSobPv0, acc[kSobPv0], -1, 3, 4, 2, g_stag_bb(g));
                }
            } else if (n_tiles == 2u) {
                // ZERO-OACC 2-TILE PIPELINE (`pv_epi_2buf`!):
                // Both PV(g,0) & PV(g,1) signal `pv_dst` -> 100% cross-MME0/1 race-free before epi(g)!
                const int pv_dst = has_nxt ? kSobReady : kSobPv1;
                // sm(g, 0) waits QK(g, 0) [+ epi(g-1) when g>=1], joins QK(g, 1) on kSobSm0!
                emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, bk,
                                 0u, 0u, 0u, lay.s_oacc, false, false, true, true, false, false,
                                 kSobQk0, acc[kSobQk0], kSobSm0, 3, 4, 2, g_stag_bb(g));
                acc[kSobSm0] += 24u;

                pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[bk], lay.s_pv[0], 0ull,
                            kSobSm0, acc[kSobSm0], pv_dst);
                acc[pv_dst] += sc_pv;

                // sm(g, 1) waits kSobSm0 (BOTH sm(g, 0) AND QK(g, 1)!) -> 100% WAR-safe on s_ml & s_alpha[1]!
                emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, bk,
                                 1u, 1u, 1u, lay.s_oacc, false, false, true, false, false, false,
                                 kSobSm0, acc[kSobSm0], kSobSm1, 3, 4, 2, g_stag_bb(g));
                acc[kSobSm1] += 24u;

                pl->add_mme(m_pv, lay.s_sp[1], lay.s_v_gath[bk] + tile_bytes, lay.s_pv[1], 0ull,
                            kSobSm1, acc[kSobSm1], pv_dst);
                acc[pv_dst] += sc_pv;

                if (has_nxt) {
                    // For g>=1, gather(g+1 -> bk_next) waits kSobSm0 (strictly after epi(g-1) finished reading bk_next!).
                    const int g_wsob = (g == 0u) ? -1 : kSobSm0;
                    const uint32_t g_wtgt = (g == 0u) ? 0u : acc[kSobSm0];
                    emit_gather_stage(*pl, Rq, 2u, 2u, 0u, q_mode, bpt, tile_shift, win_r_dim,
                                      lay, bk_next, g_wsob, g_wtgt, kSobReady, 0, 1,
                                      g_tag_ids(g + 1u), g_tag_qm(g + 1u), g_tag_msk(g + 1u), 2, 5,
                                      0, g_stag_mqp(g + 1u), g_stag_bb(g + 1u), 1);
                    acc[kSobReady] += 24u;

                    // epi(g) [zero-oacc] || QK(g+1, 0) -> BOTH signal kSobQk0; QK(g+1, 1) -> signals kSobSm0!
                    emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, bk,
                                     0u, 1u, 1u, lay.s_pv[0], true, false, false, false, true, false,
                                     kSobReady, acc[kSobReady], kSobQk0, 3, 4, 2, g_stag_bb(g));
                    acc[kSobQk0] += 24u;

                    pl->add_mme(m_qk, lay.s_q_slice[bk_next], lay.s_k_gath[bk_next], lay.s_sp[0], 0ull,
                                kSobReady, acc[kSobReady], kSobQk0);
                    acc[kSobQk0] += sc_qk;
                    pl->add_mme(m_qk, lay.s_q_slice[bk_next], lay.s_k_gath[bk_next] + tile_bytes, lay.s_sp[1], 0ull,
                                kSobReady, acc[kSobReady], kSobSm0);
                    acc[kSobSm0] += sc_qk;
                } else {
                    emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, bk,
                                     0u, 1u, 1u, lay.s_pv[0], true, false, false, false, true, false,
                                     kSobPv1, acc[kSobPv1], -1, 3, 4, 2, g_stag_bb(g));
                }
            } else {
                // General nt in {3, 4}: 100% explicit RAW/WAR barriers + overlapped gather(g+1) & QK(g+1, 0..1)!
                // sm(g, 0) waits QK(g, 0) [+ epi(g-1) when g>=1], joins QK(g, 1) on kSobSm0!
                emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                 0u, 0u, 0u, lay.s_oacc, false, false, true, true, false, false,
                                 kSobQk0, acc[kSobQk0], kSobSm0, 3, 4, 2, g_stag_bb(g));
                acc[kSobSm0] += 24u;

                for (uint32_t t = 1u; t < n_tiles; ++t) {
                    const uint32_t cur = t & 1u, prv = (t - 1u) & 1u;
                    const int s_wait   = prv ? kSobSm1 : kSobSm0;
                    const int s_cur    = cur ? kSobSm1 : kSobSm0;
                    const int s_pv_prv = prv ? kSobPv1 : kSobPv0;

                    if (t + 1u < n_tiles) {
                        // PV(t-1) waits s_wait (sm(t-1)+QK(t)); QK(t+1) waits PV(t-1) and joins sm(t) on s_cur!
                        pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[bk] + uint64_t(t - 1u) * tile_bytes,
                                    lay.s_pv[prv], 0ull, s_wait, acc[s_wait], s_pv_prv);
                        acc[s_pv_prv] += sc_pv;

                        emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                         t, cur, cur, lay.s_oacc, (t >= 2u), (t == 2u), true, false, false, false,
                                         s_wait, acc[s_wait], s_cur, 3, 4, 2, g_stag_bb(g));
                        acc[s_cur] += 24u;

                        pl->add_mme(m_qk, lay.s_q_slice[bk], lay.s_k_gath[bk] + uint64_t(t + 1u) * tile_bytes,
                                    lay.s_sp[prv], 0ull, s_pv_prv, acc[s_pv_prv], s_cur);
                        acc[s_cur] += sc_qk;
                    } else {
                        // Final tile t == n_tiles-1: PV(n-2) AND sm(n-1) BOTH join on s_cur (s_sm_lst)!
                        pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[bk] + uint64_t(t - 1u) * tile_bytes,
                                    lay.s_pv[prv], 0ull, s_wait, acc[s_wait], s_cur);
                        acc[s_cur] += sc_pv;

                        emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                         t, cur, cur, lay.s_oacc, (t >= 2u), (t == 2u), true, false, false, false,
                                         s_wait, acc[s_wait], s_cur, 3, 4, 2, g_stag_bb(g));
                        acc[s_cur] += 24u;
                    }
                }
                const uint32_t pp   = (n_tiles - 2u) & 1u;
                const uint32_t plst = (n_tiles - 1u) & 1u;
                const int s_sm_lst  = plst ? kSobSm1 : kSobSm0;
                const int s_pv_lst  = plst ? kSobPv1 : kSobPv0;
                const int epi_w     = has_nxt ? kSobReady : s_pv_lst;

                // pv_acc(n-2) waits s_sm_lst (BOTH PV(n-2) AND sm(n-1)!) and joins PV(n-1) on epi_w!
                emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                 0u, pp, pp, lay.s_oacc, true, false, false, false, false, false,
                                 s_sm_lst, acc[s_sm_lst], epi_w, 3, 4, 2, g_stag_bb(g));
                acc[epi_w] += 24u;

                pl->add_mme(m_pv, lay.s_sp[plst], lay.s_v_gath[bk] + uint64_t(n_tiles - 1u) * tile_bytes,
                            lay.s_pv[plst], 0ull, s_sm_lst, acc[s_sm_lst], epi_w);
                acc[epi_w] += sc_pv;

                if (has_nxt) {
                    // For g>=1, gather(g+1 -> bk_next) waits s_sm_lst (strictly after epi(g-1) finished reading bk_next!).
                    const int g_wsob = (g == 0u) ? -1 : s_sm_lst;
                    const uint32_t g_wtgt = (g == 0u) ? 0u : acc[s_sm_lst];
                    emit_gather_stage(*pl, Rq, n_tiles, n_tiles, 0u, q_mode, bpt, tile_shift, win_r_dim,
                                      lay, bk_next, g_wsob, g_wtgt, kSobReady, 0, 1,
                                      g_tag_ids(g + 1u), g_tag_qm(g + 1u), g_tag_msk(g + 1u), 2, 5,
                                      0, g_stag_mqp(g + 1u), g_stag_bb(g + 1u), 1);
                    acc[kSobReady] += 24u;

                    // epi(g) || QK(g+1, 0) -> BOTH signal kSobQk0; QK(g+1, 1) -> signals kSobSm0!
                    emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                     0u, plst, plst, lay.s_oacc, true, false, false, false, true, false,
                                     kSobReady, acc[kSobReady], kSobQk0, 3, 4, 2, g_stag_bb(g));
                    acc[kSobQk0] += 24u;

                    pl->add_mme(m_qk, lay.s_q_slice[bk_next], lay.s_k_gath[bk_next], lay.s_sp[0], 0ull,
                                kSobReady, acc[kSobReady], kSobQk0);
                    acc[kSobQk0] += sc_qk;
                    pl->add_mme(m_qk, lay.s_q_slice[bk_next], lay.s_k_gath[bk_next] + tile_bytes, lay.s_sp[1], 0ull,
                                kSobReady, acc[kSobReady], kSobSm0);
                    acc[kSobSm0] += sc_qk;
                } else {
                    emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, bk,
                                     0u, plst, plst, lay.s_oacc, true, false, false, false, true, false,
                                     s_pv_lst, acc[s_pv_lst], -1, 3, 4, 2, g_stag_bb(g));
                }
            }
        }

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        return pl;
    }

    // =========================================================================
    // DOUBLE-BUFFERED MULTI-WAVE PING-PONG PLAN BUILDER (`n_chunks` in [2..8], 100% overlapped gather!)
    //   - Streams ONE multi-wave query group (Q32/Q64/Q128, U > 2048 -> 5..24+ tiles!) across 2 SRAM KV banks!
    //   - `gather(c)` runs on TPC in parallel with `PV(T0-2) + QK(T0-1)` on MME -> 0 exposed gather!
    //   - Single continuous `s_oacc` & `s_ml` accumulation across all chunks; `Q` copied ONCE on chunk 0!
    //   - Zero inter-wave host/GPU drains; supports chaining (`is_first_plan`, `is_last_plan`) for unbounded U!
    // =========================================================================
    std::unique_ptr<ep4_direct::DirectPlan> build_multiwave_plan(
        uint32_t Rq, uint32_t bank_tiles, uint32_t n_chunks, uint32_t last_tiles,
        bool is_first_plan, bool is_last_plan, uint32_t q_mode,
        const SramLayout& lay, const ep4_direct::MmeTemplate& m_qk, const ep4_direct::MmeTemplate& m_pv,
        bool host_code, uint32_t win_r_dim)
    {
        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        pl->set_host_code(host_code);

        const uint32_t Ck = lay.ck;
        const uint32_t bpt = Ck >> 2;
        const uint32_t tile_shift = log2_u32(bpt);
        const uint64_t tile_bytes = 2ull * uint64_t(Ck) * kAttnD * 2ull;
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;
        const uint32_t N = (n_chunks - 1u) * bank_tiles + last_tiles;

        auto chunk_of     = [&](uint32_t T) { return T / bank_tiles; };
        auto lt_of        = [&](uint32_t T) { return T % bank_tiles; };
        auto ct_of        = [&](uint32_t c) { return (c + 1u == n_chunks) ? last_tiles : bank_tiles; };
        auto is_join_tile = [&](uint32_t T) { return (T + 1u < N) && (((T + 1u) % bank_tiles) == 0u); };

        // 12 cumulative SOBs (0..11) — 100% explicit hardware barriers for every RAW/WAR edge!
        constexpr int kSobG0    = 0;
        constexpr int kSobQk0   = 1;
        constexpr int kSobPv0   = 2;
        constexpr int kSobPv1   = 3;
        constexpr int kSobSm0   = 4;
        constexpr int kSobSm1   = 5;
        constexpr int kSobStep0 = 6;
        constexpr int kSobStep1 = 7;
        constexpr int kSobJoin  = 8;
        constexpr int kSobEpi   = 9;
        constexpr int kSobEpi2  = 10;
        constexpr int kSobG1    = 11;
        uint32_t acc[12] = {};

        // Shared addr tags: 0=k, 1=v, 2=q, 3=gate, 4=out, 5=pt
        // Shared SRF tags:  0=qoff, 1=slot, 2=pvflags, 3=maxqp, 4=blkbase
        // Per-chunk c tags: 10 + c*3 + {0:ids, 1:qmeta, 2:mask}
        auto c_tag_ids = [](uint32_t c) { return int(10u + c * 3u + 0u); };
        auto c_tag_qm  = [](uint32_t c) { return int(10u + c * 3u + 1u); };
        auto c_tag_msk = [](uint32_t c) { return int(10u + c * 3u + 2u); };

        // Prologue: Split gather(c=0) into tile 0 (kSobG0 -> starts QK(0) immediately!) + tiles 1..bt-1 (kSobG1 -> separate SOB so QK(0) cannot fire prematurely!)
        const uint32_t qm0 = is_first_plan ? q_mode : 0u;
        int qk1_wsob = kSobG0;
        if (bank_tiles >= 2u) {
            emit_gather_stage(*pl, Rq, bank_tiles, 1u, 0u, qm0, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, kSobG0, 0, 1, c_tag_ids(0), c_tag_qm(0), c_tag_msk(0), 2, 5,
                              0, 3, 4, 1);
            acc[kSobG0] += 24u;

            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull,
                        kSobG0, acc[kSobG0], kSobQk0);
            acc[kSobQk0] += sc_qk;

            emit_gather_stage(*pl, Rq, bank_tiles, bank_tiles - 1u, 1u, 5u, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, kSobG1, 0, 1, c_tag_ids(0), c_tag_qm(0), c_tag_msk(0), 2, 5,
                              0, 3, 4, 1);
            acc[kSobG1] += 24u;
            qk1_wsob = kSobG1;
        } else {
            emit_gather_stage(*pl, Rq, bank_tiles, bank_tiles, 0u, qm0, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, kSobG0, 0, 1, c_tag_ids(0), c_tag_qm(0), c_tag_msk(0), 2, 5,
                              0, 3, 4, 1);
            acc[kSobG0] += 24u;

            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull,
                        kSobG0, acc[kSobG0], kSobQk0);
            acc[kSobQk0] += sc_qk;
        }

        const bool j1 = is_join_tile(1u);
        const int s_qk1 = j1 ? kSobSm0 : kSobStep1;
        pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + tile_bytes, lay.s_sp[1], 0ull,
                    qk1_wsob, acc[qk1_wsob], s_qk1);
        acc[s_qk1] += sc_qk;

        const int s_sm0 = j1 ? kSobSm0 : kSobStep1;
        emit_fused_stage(*pl, Rq, bank_tiles, bpt, win_r_dim, lay, 0u,
                         0u, 0u, 0u, lay.s_oacc, false, false, true, is_first_plan, false, false,
                         kSobQk0, acc[kSobQk0], s_sm0, 3, 4, 2, 4);
        acc[s_sm0] += 24u;

        // Steady-state ping-pong across ALL remaining tiles T = 1 .. N - 1!
        for (uint32_t t = 1u; t < N; ++t) {
            const uint32_t cur    = t & 1u;
            const uint32_t prv    = (t - 1u) & 1u;
            const uint32_t c_cur  = chunk_of(t);
            const uint32_t bk_cur = c_cur & 1u;
            const uint32_t ct_cur = ct_of(c_cur);
            const uint32_t lt_cur = lt_of(t);
            const uint32_t c_prv  = chunk_of(t - 1u);
            const uint32_t bk_prv = c_prv & 1u;
            const uint32_t lt_prv = lt_of(t - 1u);
            const bool do_pv_cur  = (t >= 2u);
            const bool pv_f_cur   = (is_first_plan && t == 2u);

            if (is_join_tile(t)) {
                const uint32_t c_nxt  = c_cur + 1u;
                const uint32_t bk_nxt = c_nxt & 1u;
                const uint32_t ct_nxt = ct_of(c_nxt);
                const int s_sm_prv = prv ? kSobSm1 : kSobSm0;

                // PV(t-1) || gather(c_nxt -> bk_nxt): BOTH wait s_sm_prv (sm(t-1)+QK(t)) and join on kSobJoin!
                // Monotonic TPC & MME fence order guaranteed: s_sm_prv is strictly after sm(t-1), QK(t), and PV(t-2)!
                pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[bk_prv] + uint64_t(lt_prv) * tile_bytes,
                            lay.s_pv[prv], 0ull, s_sm_prv, acc[s_sm_prv], kSobJoin);
                acc[kSobJoin] += sc_pv;

                emit_gather_stage(*pl, Rq, ct_nxt, ct_nxt, 0u, 0u, bpt, tile_shift, win_r_dim,
                                  lay, bk_nxt, s_sm_prv, acc[s_sm_prv], kSobJoin, 0, 1,
                                  c_tag_ids(c_nxt), c_tag_qm(c_nxt), c_tag_msk(c_nxt), 2, 5,
                                  0, 3, 4, 1);
                acc[kSobJoin] += 24u;

                // sm(t) || QK(t+1, bk_nxt, lt=0) -> BOTH wait on kSobJoin, signal kSobStep[(t+1)&1]!
                const int s_step_nxt = prv ? kSobStep1 : kSobStep0; // (t+1)&1 == prv!
                emit_fused_stage(*pl, Rq, ct_cur, bpt, win_r_dim, lay, bk_cur,
                                 lt_cur, cur, cur, lay.s_oacc, do_pv_cur, pv_f_cur, true, false, false, false,
                                 kSobJoin, acc[kSobJoin], s_step_nxt, 3, 4, 2, 4);
                acc[s_step_nxt] += 24u;

                pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[bk_nxt], lay.s_sp[prv], 0ull,
                            kSobJoin, acc[kSobJoin], s_step_nxt);
                acc[s_step_nxt] += sc_qk;
            } else if (t + 1u < N) {
                const int s_step_cur = cur ? kSobStep1 : kSobStep0;
                const int s_pv_prv   = prv ? kSobPv1   : kSobPv0;
                const bool nxt_j     = is_join_tile(t + 1u);
                const int s_sm_sig   = nxt_j ? (cur ? kSobSm1 : kSobSm0) : (prv ? kSobStep1 : kSobStep0);
                const int s_qk_sig   = s_sm_sig;
                const uint32_t c_nt  = chunk_of(t + 1u);
                const uint32_t bk_nt = c_nt & 1u;
                const uint32_t lt_nt = lt_of(t + 1u);

                emit_fused_stage(*pl, Rq, ct_cur, bpt, win_r_dim, lay, bk_cur,
                                 lt_cur, cur, cur, lay.s_oacc, do_pv_cur, pv_f_cur, true, false, false, false,
                                 s_step_cur, acc[s_step_cur], s_sm_sig, 3, 4, 2, 4);
                acc[s_sm_sig] += 24u;

                // PV(t-1) -> QK(t+1) overlaps 100% with sm(t) for ALL bank_tiles (including bank_tiles==2 Q128)!
                pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[bk_prv] + uint64_t(lt_prv) * tile_bytes,
                            lay.s_pv[prv], 0ull, s_step_cur, acc[s_step_cur], s_pv_prv);
                acc[s_pv_prv] += sc_pv;

                pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[bk_nt] + uint64_t(lt_nt) * tile_bytes,
                            lay.s_sp[prv], 0ull, s_pv_prv, acc[s_pv_prv], s_qk_sig);
                acc[s_qk_sig] += sc_qk;
            } else {
                // Final tile t == N - 1
                const int s_step_cur = cur ? kSobStep1 : kSobStep0;
                emit_fused_stage(*pl, Rq, ct_cur, bpt, win_r_dim, lay, bk_cur,
                                 lt_cur, cur, cur, lay.s_oacc, do_pv_cur, pv_f_cur, true, false, false, false,
                                 s_step_cur, acc[s_step_cur], kSobEpi, 3, 4, 2, 4);
                acc[kSobEpi] += 24u;

                pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[bk_prv] + uint64_t(lt_prv) * tile_bytes,
                            lay.s_pv[prv], 0ull, s_step_cur, acc[s_step_cur], kSobEpi);
                acc[kSobEpi] += sc_pv;
            }
        }

        // Epilogue: pv_acc(N-2) || PV(N-1) -> epi(N-1)
        const uint32_t p_prev  = (N - 2u) & 1u;
        const uint32_t p_last  = (N - 1u) & 1u;
        const uint32_t c_last  = n_chunks - 1u;
        const uint32_t bk_last = c_last & 1u;
        const uint32_t lt_last = last_tiles - 1u;

        emit_fused_stage(*pl, Rq, last_tiles, bpt, win_r_dim, lay, bk_last,
                         0u, p_prev, p_prev, lay.s_oacc, true, false, false, false, false, false,
                         kSobEpi, acc[kSobEpi], kSobEpi2, 3, 4, 2, 4);
        acc[kSobEpi2] += 24u;

        pl->add_mme(m_pv, lay.s_sp[p_last], lay.s_v_gath[bk_last] + uint64_t(lt_last) * tile_bytes,
                    lay.s_pv[p_last], 0ull, kSobEpi, acc[kSobEpi], kSobEpi2);
        acc[kSobEpi2] += sc_pv;

        emit_fused_stage(*pl, Rq, last_tiles, bpt, win_r_dim, lay, bk_last,
                         0u, p_last, p_last, lay.s_oacc, true, false, false, false, is_last_plan, false,
                         kSobEpi2, acc[kSobEpi2], -1, 3, 4, 2, 4);

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        return pl;
    }

    // Single-chunk plan builder (for Q8 decode, Q128/256/512, multi-wave, or lone-group fallback!)
    // Includes zero-`s_oacc` 2-tile fused epilogue (`is_first_chunk && is_last_chunk && n_tiles == 2`)!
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
        const uint64_t tile_bytes = 2ull * uint64_t(Ck) * kAttnD * 2ull;
        const uint32_t sc_qk   = m_qk.signal_count;
        const uint32_t sc_pv   = m_pv.signal_count;
        const uint32_t sc_step = std::min<uint32_t>(24u, use_step8_ ? (2u * Rq) : (4u * Rq));

        const bool do_split_gather = (Rq >= 32u && n_tiles >= 3u);
        if (do_split_gather) {
            emit_gather_stage(*pl, Rq, n_tiles, 1u, 0u, q_mode, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, 0, 0, 1, 2, 3, 4, 5, 8, 0, 1, 4, 3);
            emit_gather_stage(*pl, Rq, n_tiles, n_tiles - 1u, 1u, 5u, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, 1, 0, 1, 2, 3, 4, 5, 8, 0, 1, 4, 3);
        } else {
            emit_gather_stage(*pl, Rq, n_tiles, n_tiles, 0u, q_mode, bpt, tile_shift, win_r_dim,
                              lay, 0u, -1, 0u, 0, 0, 1, 2, 3, 4, 5, 8, 0, 1, 4, 3);
        }
        const uint32_t sob1_target = do_split_gather ? (24u + sc_qk) : sc_qk;

        if (n_tiles == 1u) {
            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_stage(*pl, Rq, 1u, bpt, win_r_dim, lay, 0u,
                             0u, 0u, 0u, lay.s_oacc, false, false, true, is_first_chunk, false, mask_hi16,
                             1, sc_qk, 2, 6, 7, 2, 4);
            pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[0], lay.s_pv[0], 0ull, 2, sc_step, 3);
            emit_fused_stage(*pl, Rq, 1u, bpt, win_r_dim, lay, 0u,
                             0u, 0u, 0u, lay.s_oacc, true, is_first_chunk, false, false, is_last_chunk, mask_hi16,
                             3, sc_pv, -1, 6, 7, 2, 4);
            pl->prepare();
            if (!pl->is_host_code()) pl->pin_shadow();
            return pl;
        }

        if (lay.double_buf) {
            if (n_tiles == 2u && is_first_chunk && is_last_chunk) {
                // ZERO-OACC 2-TILE FAST PLAN (`pv_epi_2buf`!): eliminates entire pv_acc(0) stage!
                pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull, 0, 24u, 1);
                emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, 0u,
                                 0u, 0u, 0u, lay.s_oacc, false, false, true, true, false, mask_hi16,
                                 1, sc_qk, 2, 6, 7, 2, 4);
                pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + tile_bytes, lay.s_sp[1], 0ull, 1, sc_qk, 2);
                emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, 0u,
                                 1u, 1u, 1u, lay.s_oacc, false, false, true, false, false, mask_hi16,
                                 2, sc_step + sc_qk, 3, 6, 7, 2, 4);
                pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[0], lay.s_pv[0], 0ull, 2, sc_step + sc_qk, 4);
                pl->add_mme(m_pv, lay.s_sp[1], lay.s_v_gath[0] + tile_bytes, lay.s_pv[1], 0ull, 3, sc_step, 4);
                // epi waits for BOTH PV(0) AND PV(1) on sob 4 (`2 * sc_pv`) -> 100% cross-MME0/1 race-free!
                emit_fused_stage(*pl, Rq, 2u, bpt, win_r_dim, lay, 0u,
                                 0u, 1u, 1u, lay.s_pv[0], true, false, false, false, true, mask_hi16,
                                 4, 2u * sc_pv, -1, 6, 7, 2, 4);
                pl->prepare();
                if (!pl->is_host_code()) pl->pin_shadow();
                return pl;
            }

            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                             0u, 0u, 0u, lay.s_oacc, false, false, true, is_first_chunk, false, mask_hi16,
                             1, sob1_target, 2, 6, 7, 2, 4);
            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + tile_bytes, lay.s_sp[1], 0ull, 1, sob1_target, 2);

            int sob = 3, prev_sob = 2;
            uint32_t prev_target = sc_step + sc_qk;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const uint32_t cur = t & 1u, prv = (t - 1u) & 1u;
                if (t + 1u < n_tiles) {
                    const int pv_sob = sob++, cur_sob = sob++;
                    emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                                     t, cur, cur, lay.s_oacc, (t >= 2u), (is_first_chunk && t == 2u), true, false, false, mask_hi16,
                                     prev_sob, prev_target, cur_sob, 6, 7, 2, 4);
                    pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[0] + uint64_t(t - 1u) * tile_bytes,
                                lay.s_pv[prv], 0ull, prev_sob, prev_target, pv_sob);
                    pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + uint64_t(t + 1u) * tile_bytes,
                                lay.s_sp[prv], 0ull, pv_sob, sc_pv, cur_sob);
                    prev_sob = cur_sob; prev_target = sc_step + sc_qk;
                } else {
                    const int cur_sob = sob++;
                    emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                                     t, cur, cur, lay.s_oacc, (t >= 2u), (is_first_chunk && t == 2u), true, false, false, mask_hi16,
                                     prev_sob, prev_target, cur_sob, 6, 7, 2, 4);
                    pl->add_mme(m_pv, lay.s_sp[prv], lay.s_v_gath[0] + uint64_t(t - 1u) * tile_bytes,
                                lay.s_pv[prv], 0ull, prev_sob, prev_target, cur_sob);
                    prev_sob = cur_sob; prev_target = sc_step + sc_pv;
                }
            }
            const uint32_t p_prev = (n_tiles - 2u) & 1u, p_last = (n_tiles - 1u) & 1u;
            const int ep_sob = sob++;
            emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                             0u, p_prev, p_prev, lay.s_oacc, true, (is_first_chunk && n_tiles == 2u), false, false, false, mask_hi16,
                             prev_sob, prev_target, ep_sob, 6, 7, 2, 4);
            pl->add_mme(m_pv, lay.s_sp[p_last], lay.s_v_gath[0] + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[p_last], 0ull, prev_sob, prev_target, ep_sob);
            emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                             0u, p_last, p_last, lay.s_oacc, true, false, false, false, is_last_chunk, mask_hi16,
                             ep_sob, sc_step + sc_pv, -1, 6, 7, 2, 4);
        } else {
            pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0], lay.s_sp[0], 0ull, 0, 24u, 1);
            emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                             0u, 0u, 0u, lay.s_oacc, false, false, true, is_first_chunk, false, mask_hi16,
                             1, sob1_target, 2, 6, 7, 2, 4);
            int sob = 3, prev_step_sob = 2;
            for (uint32_t t = 1u; t < n_tiles; ++t) {
                const int sob_pv = sob++, sob_qk = sob++, sob_step = sob++;
                pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[0] + uint64_t(t - 1u) * tile_bytes,
                            lay.s_pv[0], 0ull, prev_step_sob, sc_step, sob_pv);
                pl->add_mme(m_qk, lay.s_q_slice[0], lay.s_k_gath[0] + uint64_t(t) * tile_bytes,
                            lay.s_sp[0], 0ull, sob_pv, sc_pv, sob_qk);
                emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                                 t, 0u, 0u, lay.s_oacc, true, (is_first_chunk && t == 1u), true, false, false, mask_hi16,
                                 sob_qk, sc_qk, sob_step, 6, 7, 2, 4);
                prev_step_sob = sob_step;
            }
            const int final_pv_sob = sob++;
            pl->add_mme(m_pv, lay.s_sp[0], lay.s_v_gath[0] + uint64_t(n_tiles - 1u) * tile_bytes,
                        lay.s_pv[0], 0ull, prev_step_sob, sc_step, final_pv_sob);
            emit_fused_stage(*pl, Rq, n_tiles, bpt, win_r_dim, lay, 0u,
                             0u, 0u, 0u, lay.s_oacc, true, false, false, false, is_last_chunk, mask_hi16,
                             final_pv_sob, sc_pv, -1, 6, 7, 2, 4);
        }

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        return pl;
    }

    void patch_chunk_plan(
        ep4_direct::DirectPlan& pl, uint32_t win_q_off, int32_t max_q_pos, int32_t blk_base,
        uint64_t d_u_blk_ids, uint64_t d_q_meta, uint64_t d_q_blk_mask,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out,
        bool is_first_single_tile, bool is_last_chunk, bool skip_gate)
    {
        pl.patch_addr(0, d_k_cache);
        pl.patch_addr(1, d_v_cache);
        pl.patch_addr(2, d_u_blk_ids);
        pl.patch_addr(3, d_q_meta);
        pl.patch_addr(4, d_q_blk_mask);
        if (cfg_.q_grouped) {
            pl.patch_addr(5, d_q);
            pl.patch_srf(0, win_q_off);
        } else {
            pl.patch_addr(5, d_q + uint64_t(win_q_off) * kAttnODim * 2ull);
            pl.patch_srf(0, 0u);
        }
        pl.patch_srf(1, uint32_t(max_q_pos));
        pl.patch_srf(4, uint32_t(blk_base));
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

    void patch_mega_plan_shared(
        ep4_direct::DirectPlan& pl, uint32_t win_q_off, uint32_t nt,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool skip_gate)
    {
        const uint64_t win_row_bytes = uint64_t(win_q_off) * kAttnODim * 2ull;
        pl.patch_addr(0, d_k_cache);
        pl.patch_addr(1, d_v_cache);
        if (cfg_.q_grouped) {
            pl.patch_addr(2, d_q);
            pl.patch_srf(0, win_q_off);
        } else {
            pl.patch_addr(2, d_q + win_row_bytes);
            pl.patch_srf(0, 0u);
        }
        pl.patch_addr(3, skip_gate ? dummy_hbm_.addr() : (d_gate + win_row_bytes));
        pl.patch_addr(4, d_out + win_row_bytes);
        if (cfg_.paged) {
            pl.patch_addr(5, cur_page_table_);
            pl.patch_srf(1, cur_slot_id_);
        }
        const uint32_t pv_flags = 4u | ((nt == 1u) ? 8u : 0u) | 32u | (skip_gate ? 64u : 0u);
        pl.patch_srf(2, pv_flags);
    }

    void patch_mega_plan_group(
        ep4_direct::DirectPlan& pl, uint32_t k, int32_t max_q_pos, int32_t blk_base,
        uint64_t d_u_blk_ids, uint64_t d_q_meta, uint64_t d_q_blk_mask)
    {
        pl.patch_addr(int(10u + k * 3u + 0u), d_u_blk_ids);
        pl.patch_addr(int(10u + k * 3u + 1u), d_q_meta);
        pl.patch_addr(int(10u + k * 3u + 2u), d_q_blk_mask);
        pl.patch_srf(int(10u + k * 2u + 0u), uint32_t(max_q_pos));
        pl.patch_srf(int(10u + k * 2u + 1u), uint32_t(blk_base));
    }

    void patch_multiwave_plan_shared(
        ep4_direct::DirectPlan& pl, uint32_t win_q_off, int32_t max_q_pos, int32_t blk_base,
        uint64_t d_q, uint64_t d_k_cache, uint64_t d_v_cache,
        uint64_t d_gate, uint64_t d_out, bool is_last_plan, bool skip_gate)
    {
        const uint64_t win_row_bytes = uint64_t(win_q_off) * kAttnODim * 2ull;
        pl.patch_addr(0, d_k_cache);
        pl.patch_addr(1, d_v_cache);
        if (cfg_.q_grouped) {
            pl.patch_addr(2, d_q);
            pl.patch_srf(0, win_q_off);
        } else {
            pl.patch_addr(2, d_q + win_row_bytes);
            pl.patch_srf(0, 0u);
        }
        pl.patch_srf(3, uint32_t(max_q_pos));
        pl.patch_srf(4, uint32_t(blk_base));
        if (cfg_.paged) {
            pl.patch_addr(5, cur_page_table_);
            pl.patch_srf(1, cur_slot_id_);
        }
        if (is_last_plan) {
            pl.patch_addr(3, skip_gate ? dummy_hbm_.addr() : (d_gate + win_row_bytes));
            pl.patch_addr(4, d_out + win_row_bytes);
            const uint32_t pv_flags = 4u | 32u | (skip_gate ? 64u : 0u);
            pl.patch_srf(2, pv_flags);
        }
    }

    void patch_multiwave_plan_chunk(
        ep4_direct::DirectPlan& pl, uint32_t c,
        uint64_t d_u_blk_ids, uint64_t d_q_meta, uint64_t d_q_blk_mask)
    {
        pl.patch_addr(int(10u + c * 3u + 0u), d_u_blk_ids);
        pl.patch_addr(int(10u + c * 3u + 1u), d_q_meta);
        pl.patch_addr(int(10u + c * 3u + 2u), d_q_blk_mask);
    }

    ep4_direct::DirectRuntime& rt_;
    Config cfg_;
    bool use_host_code_        = false;
    bool use_step8_            = true;
    bool use_hbm_meta_prefill_ = true;
    bool has_r8_mme_           = false;
    int  omp_threads_          = 1;
    uint32_t scale_u32_        = 0u;
    uint32_t kl_u32_           = 0u;

    uint64_t isa_gather_     = 0ull;
    uint64_t isa_fused_step_ = 0ull;
    uint64_t isa_step8_core_ = 0ull;
    uint64_t isa_step8_epi_  = 0ull;

    struct PreClusterEntry {
        uint32_t q_off = 0u;
        uint32_t len   = 0u;
        std::future<ClusterWindowResult> fut;
    };
    std::vector<PreClusterEntry> pre_clusters_;

    ep4_direct::MmeTemplate mme_qk8_{},   mme_pv8_{};
    ep4_direct::MmeTemplate mme_qk16_{},  mme_pv16_{};
    ep4_direct::MmeTemplate mme_qk32_{},  mme_pv32_{};
    ep4_direct::MmeTemplate mme_qk64_{},  mme_pv64_{};
    ep4_direct::MmeTemplate mme_qk128_{}, mme_pv128_{};
    ep4_direct::MmeTemplate mme_qk256_{}, mme_pv256_{};
    ep4_direct::MmeTemplate mme_qk512_{}, mme_pv512_{};

    uint64_t   s_pt_slot_ = 0ull;
    SramLayout lay8_{}, lay16_{}, lay32_{}, lay64_{}, lay64_mega_{}, lay128_{}, lay128_mega_{}, lay256_{}, lay512_{};
    uint64_t   sram_used_bytes_ = 0ull;

    ep4_direct::DeviceMem dummy_hbm_{}, meta_hbm_{}, r8_meta_hbm_{};
    ep4_direct::HostMem   meta_host_pinned_{};
    void*    meta_host_raw_    = nullptr;
    uint64_t meta_pcie_va_     = 0ull;
    void*    r8_meta_host_raw_ = nullptr;
    uint64_t r8_meta_pcie_va_  = 0ull;
    std::array<MetaSlot, kTotalSlots> slots_{};
    std::array<MetaSlot, kR8Slots>    r8_slots_{};
    std::array<uint8_t*, 2>           bank_host_base_{nullptr, nullptr};
    std::array<uint64_t, 2>           bank_dev_base_{0ull, 0ull};
    std::array<size_t, 2>             bank_meta_off_{0u, 0u};

    std::array<std::vector<ep4_direct::DirectPlan*>, 2>               bank_chains_{};
    std::array<std::vector<ep4_direct::DirectRuntime::UploadSpan>, 2> bank_uploads_{};

    std::array<std::vector<uint64_t>, 32> slice16_bmp_{};
    std::array<std::vector<uint64_t>, 32> perm_slice16_bmp_{};
    std::array<std::vector<uint64_t>, 8>  thr_bmp_{};
    std::array<std::vector<uint16_t>, 8>  thr_b2u_{};
    std::array<QSortScratch, 8>           thr_qsort_{};
    std::vector<uint64_t> merged_bmp_;
    std::vector<uint16_t> bmp_blk_to_u_;
    std::vector<int64_t>  wide_keys_;

    std::vector<uint16_t> r8_seen_gen_, r8_blk_to_u_;
    uint16_t              r8_gen_ = 0u;
    uint32_t              r8_slot_ = 0u;
    std::array<std::unique_ptr<ep4_direct::DirectPlan>, 5> r8_plans_{};

    std::array<std::vector<int32_t>, 8> thr_mw_ids_{};
    uint64_t cur_page_table_ = 0ull;
    uint32_t cur_slot_id_    = 0u;

    PlanFamily fam8_{}, fam16_{}, fam32_{}, fam64_{}, fam128_{}, fam256_{}, fam512_{};
};

}  // namespace qwen4_direct
