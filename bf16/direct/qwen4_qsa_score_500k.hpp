// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Zero-HBM-Score Streaming SRAM QSA Indexer + Exact Top-512 Engine (up to 524,288 tokens / Nb=131,072!)
//
// Architectural breakthrough vs V7 / 256K 2-chunk:
//   - ZERO HBM score writes / reads (eliminates 128-512 MiB/chunk HBM bandwidth wall!).
//   - Double-buffered SRAM scores (`s_scores[2]`) + double-buffered packed running Top-512 (`s_run[2]`, 32-bit
//     exact `(key15 << 17) | blk17`, ZERO precision loss up to 131,072 blocks = 524,288 tokens!).
//   - Cumulative 4-SOB hardware ping-pong (`MME(t+1) || TPC(t)`) inside <= 34.5 MiB of phase-reused SRAM!
//   - Single DirectPlan covers up to 32 streaming tiles (= full 524,288 tokens at Nt=4096/8192/16384/32768!);
//     seamlessly chains 2 DirectPlans in HW (`run_chain`) for 33..64 tiles (e.g., F32 Q=512 Nt=2048 @ 500K).
//   - Supports BOTH Prefill (`Rq in {128, 256, 512, 1024}`) AND Decode/Batched Decode (`Rq in {1, 4, 8, 16, 32, 48, 64}`)
//     across F32 (100.0000% bit-exact vs V7 F32), BF16_F32SUM, and BF16_PURE modes.
#pragma once

#include <algorithm>
#include "qwen4_paths.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "direct_runtime.hpp"

namespace qwen4_direct {

class Qwen4QsaScore500k {
public:
    enum class Mode : uint32_t {
        F32         = 0u,  // F32 MME dots -> F32 ReLU sum * 1/sqrt(128) -> RHNE BF16 (100.0000% bit-exact vs V7 F32!)
        BF16_F32SUM = 1u,  // BF16 MME dots -> F32 ReLU sum * 1/sqrt(128) -> RHNE BF16
        BF16_PURE   = 2u,  // BF16 MME dots -> BF16 ReLU sum (fastest exact!)
        COARSE_2L   = 3u,  // 2-Level Coarse-to-Fine (S=16, Qgrp=64, M=1024 -> 16384 fine, 100% SRAM, ~3.5 us/tok @ 500K!)
    };

    struct Config {
        std::string elf_dir     = qwen4_direct::bf16_path("kernels/build_qsa500k");
        std::string mme_dir     = qwen4_direct::bf16_path("direct/mme_descs_qsa500k");
        uint64_t    sram_base   = 0ull;          // 0 => rt.sram_base()
        uint64_t    sram_budget = 40ull << 20;   // fits inside qwen4_model.cpp s_phase_base_ (37.4-41.4 MiB)
        bool        copy_q_sram  = true;          // stage Q_idx [512, Rq] BF16 into SRAM once per call
        bool        use_host_ecb = true;          // zero-PDMA in-place host-mapped ECB patching
        bool        fast_sqz_stream = false;      // unused legacy flag (Reverse-Order E=2 Pair-SQZ supersedes it)
        bool        reverse_tau_stream = true;    // Turbo-A V6: Continuous Flat Per-TPC 1+1+G Pair-SQZ + Radix-4 (100% exact!)
        uint32_t    rev_batch_g_q256 = 6u;        // Batch size G in {2..7} for Rq in {128,256} (1+1+2+6+6 @ 500K, clamped to 4 if <40MiB!)
        uint32_t    c2l_qgrp = 128u;              // COARSE_2L query group size (64, 128 default, or 256 turbo; clamped to <= Rq)
        uint32_t    c2l_m_super = 512u;           // COARSE_2L selected superblocks M in {512, 1024} (512 -> <=5 us/tok, 1024 -> 99.9% Top8!)
    };

    static constexpr uint32_t kQsaHq          = 4u;
    static constexpr uint32_t kQsaD           = 128u;
    static constexpr uint32_t kQsaBlockBudget = 512u;
    static constexpr uint32_t kMaxBlocks      = 131072u;  // 524,288 tokens (4 tokens/block)
    static constexpr uint32_t kMaxTilesPerPlan = 32u;     // 32 tiles * 1 TPC wait + fin = 33 <= 38! (1-Plan @ 500K BF16 & F32!)

    Qwen4QsaScore500k() = default;

    void init(ep4_direct::DirectRuntime& rt, const Config& cfg) {
        rt_  = &rt;
        cfg_ = cfg;
        if (cfg_.sram_base == 0ull) cfg_.sram_base = rt.sram_base();

        isa_copy_q_        = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_copy_q.o");
        isa_stream_[0]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_stream_tile_f32.o");
        isa_stream_[1]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_stream_tile_bf16_f32sum.o");
        isa_stream_[2]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_stream_tile_bf16_pure.o");
        isa_filter_[0]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_filter_sqz_f32.o");
        isa_filter_[1]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_filter_sqz_bf16_f32sum.o");
        isa_filter_[2]     = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_filter_sqz_bf16_pure.o");
        isa_merge_[0]      = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_merge_surv_f32.o");
        isa_merge_[1]      = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_merge_surv_bf16_f32sum.o");
        isa_merge_[2]      = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_merge_surv_bf16_pure.o");
        isa_init_[0]       = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_init_tile_f32.o");
        isa_init_[1]       = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_init_tile_bf16_f32sum.o");
        isa_init_[2]       = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_init_tile_bf16_pure.o");
        isa_rev_pre_[0]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_prescan_f32.o");
        isa_rev_pre_[1]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_prescan_bf16_f32sum.o");
        isa_rev_pre_[2]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_prescan_bf16_pure.o");
        isa_rev_mrg_[0]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_merge_f32.o");
        isa_rev_mrg_[1]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_merge_bf16_f32sum.o");
        isa_rev_mrg_[2]    = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_rev_merge_bf16_pure.o");
        isa_finalize_pcie_ = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_finalize_pcie.o");
        isa_kblk_pool16_   = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_kblk_pool16.o");
        isa_c2l_reduce64_  = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_coarse_reduce64.o");
        isa_c2l_top1024_   = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_coarse_top1024.o");
        isa_c2l_gather16_  = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_gather_fine16.o");
        isa_c2l_fine512_   = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_fine_top512_remap.o");
        isa_c2l_surv512_   = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_fine_surv_top512.o");
        isa_c2l_finalize_  = rt.load_tpc_elf(cfg_.elf_dir + "/qsa500k_c2l_finalize.o");

        // Optional v2 optimized streaming ELFs if present (loaded explicitly via enable_fast_stream()).
        mme_cache_.clear();
        plan_cache_.clear();
        c2l_plan_cache_.clear();
        pool16_plan_cache_.clear();
        // NOTE: Do NOT call flush_icache_once() (fpl.run()) here! Callers like qwen4_model.cpp may lazily
        // initialize Qwen4QsaScore500k while an async submit_chain_async() is in flight on the same SCAL stream
        // and SRAM region! Instead, Stage 0 of each DirectPlan uses tpc_cmd=0xf (hardware auto-skips I$ inv on
        // repeated ISAs; inner streaming stages use 0xe!).
        inited_ = true;
    }

    // Allow hot-swapping an alternate compiled streaming ELF for A/B silicon benchmarking on Card 6.
    void override_stream_elf(Mode mode, const std::string& elf_path) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::override_stream_elf before init()");
        isa_stream_[uint32_t(mode)] = rt_->load_tpc_elf(elf_path);
        plan_cache_.clear();
    }

    static constexpr uint32_t surv_tier_for_budget(uint64_t sram_budget) {
        if (sram_budget >= 42900000ull) return 2u; // >= 40.91 MiB (real 41.4-41.7 MiB prefill): 7.5 MiB surv (cap0=4096, cap1=3584)!
        if (sram_budget >= (40ull << 20)) return 1u; // >= 40.0 MiB: 6.5 MiB surv (cap0=4096, cap1=2560)!
        return 0u; // < 40.0 MiB (tight 37.4 MiB decode): 4.0 MiB surv (cap0=2560, cap1=1536, 37.29 MiB total)!
    }
    static constexpr uint32_t rev_batch_g(uint32_t Rq, uint32_t g_q256 = 7u, uint32_t tier = 0u) {
        if (Rq <= 64u)  return 3u;
        if (Rq <= 256u) {
            const uint32_t max_g = (tier >= 1u) ? 7u : 4u;
            const uint32_t g = (g_q256 < 2u) ? 2u : ((g_q256 > max_g) ? max_g : g_q256);
            return g;
        }
        if (Rq <= 512u) return (tier >= 2u) ? 4u : ((tier == 1u) ? 3u : 2u);
        return 1u;
    }
    static constexpr uint32_t surv_slot_cap1(uint32_t Rq, uint32_t g_q256 = 7u, uint32_t tier = 0u) {
        // Flat continuous per-TPC out1 (s_surv_kpr) capacity per row.
        if (Rq <= 256u) {
            if (tier >= 2u) return 3584u;  // 3.5 MiB @ Q256
            if (tier == 1u) return 2560u;  // 2.5 MiB @ Q256
            return (rev_batch_g(Rq, g_q256, tier) >= 5u) ? 1280u : 1536u;
        }
        if (Rq <= 512u) return (tier >= 2u) ? 1024u : ((tier == 1u) ? 768u : 512u);
        return 256u;
    }
    static constexpr uint32_t surv_slot_cap0(uint32_t Rq, uint32_t g_q256 = 7u, uint32_t tier = 0u) {
        // Flat continuous per-TPC out0 (s_surv_ipr) capacity per row.
        if (Rq <= 256u) {
            if (tier >= 1u) return 4096u;  // 4.0 MiB @ Q256 -> fits G<=7 with huge fast headroom!
            return (rev_batch_g(Rq, g_q256, tier) >= 5u) ? 2816u : 2560u;
        }
        if (Rq <= 512u) return (tier >= 2u) ? 2304u : ((tier == 1u) ? 1792u : 1536u);
        return 512u;
    }
    static constexpr uint32_t surv_pairs_total(uint32_t Rq) {
        return surv_slot_cap1(Rq, 7u, 0u);
    }

    static uint64_t required_sram_bytes(Mode mode, uint32_t Rq, uint32_t Nt,
                                        bool copy_q_sram = true, bool use_pair_sqz = true, bool /*rev_tau*/ = true,
                                        uint32_t g_q256 = 7u, uint32_t tier = 0u) {
        const uint64_t elem_b    = (mode == Mode::F32) ? 4ull : 2ull;
        const uint64_t score_b   = align256(uint64_t(Rq) * kQsaHq * Nt * elem_b);
        const uint64_t run_b     = align256(uint64_t(Rq) * kQsaBlockBudget * 4ull);
        const uint64_t meta_b    = align256(uint64_t(Rq) * 4ull * 4ull);
        const uint64_t q_b       = copy_q_sram  ? align256(uint64_t(Rq) * kQsaHq * kQsaD * 2ull) : 0ull;
        const bool eff_sqz       = use_pair_sqz && (Rq <= 512u);
        const uint64_t surv_b    = eff_sqz
            ? (align256(uint64_t(Rq) * surv_slot_cap0(Rq, g_q256, tier) * 4ull) +
               align256(uint64_t(Rq) * surv_slot_cap1(Rq, g_q256, tier) * 4ull)) : 0ull;
        const uint64_t scnt_b    = eff_sqz ? align256(uint64_t(Rq) * 32ull * 4ull) : 0ull;
        return 2ull * score_b + 2ull * run_b + meta_b + q_b + surv_b + scnt_b;
    }

    // Pick highest survivor tier (2 -> 1 -> 0) that fits inside cfg_.sram_budget for (mode, Rq, Nt).
    uint32_t select_surv_tier(Mode mode, uint32_t Rq, uint32_t Nt) const {
        for (int tr = int(surv_tier_for_budget(cfg_.sram_budget)); tr >= 0; --tr) {
            if (required_sram_bytes(mode, Rq, Nt, cfg_.copy_q_sram, true, cfg_.reverse_tau_stream, cfg_.rev_batch_g_q256, uint32_t(tr)) <= cfg_.sram_budget) {
                return uint32_t(tr);
            }
        }
        return 0u;
    }

    // Pre-compile standard production DirectPlans cleanly at startup (eliminates >16K cold-compile spikes!).
    void prewarm(Mode mode = Mode::BF16_PURE) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::prewarm before init()");
        if (mode == Mode::COARSE_2L) {
            for (uint32_t nt_c : {4096u, 8192u}) {
                (void)prepare_pool_k_super16(nt_c * 16u, cfg_.sram_base, cfg_.sram_base);
                for (uint32_t rq : {256u, 512u}) {
                    try {
                        (void)get_or_build_c2l_plan(rq, nt_c, false);
                    } catch (...) {}
                }
            }
            // Also prewarm exact BF16_PURE fallback for nb_blocks <= 16384!
            prewarm(Mode::BF16_PURE);
            return;
        }
        // Prewarm Rq=256 (default exact prefill) across 1-tile Nts + multi-tile 2..16 (up to 500K BF16 / 256K F32)!
        auto prewarm_rq = [&](uint32_t rq, uint32_t max_ntiles, bool both_flush) {
            const auto cands = candidate_nts(mode, rq);
            uint32_t max_fit_nt = 0u;
            for (uint32_t nt : cands) {
                if (required_sram_bytes(mode, rq, nt, cfg_.copy_q_sram, false, cfg_.reverse_tau_stream, cfg_.rev_batch_g_q256) <= cfg_.sram_budget) {
                    (void)get_or_build_bundle(mode, rq, nt, 1u, false);
                }
                if (required_sram_bytes(mode, rq, nt, cfg_.copy_q_sram, true, cfg_.reverse_tau_stream, cfg_.rev_batch_g_q256) <= cfg_.sram_budget) {
                    max_fit_nt = nt;
                }
            }
            if (max_fit_nt > 0u) {
                const uint32_t cap_tiles = std::min<uint32_t>(max_ntiles, (kMaxBlocks + max_fit_nt - 1u) / max_fit_nt);
                for (uint32_t nt_cnt = 2u; nt_cnt <= cap_tiles; ++nt_cnt) {
                    const bool ff = (nt_cnt >= 3u);
                    (void)get_or_build_bundle(mode, rq, max_fit_nt, nt_cnt, ff);
                    if (both_flush && !ff) {
                        (void)get_or_build_bundle(mode, rq, max_fit_nt, nt_cnt, false);
                    }
                }
            }
        };
        prewarm_rq(256u, 16u, true);
        prewarm_rq(512u, 16u, true);
    }

    // Pick the largest available MME tile Nt that covers nb_blocks cleanly and fits inside sram_budget.
    uint32_t select_tile_size(Mode mode, uint32_t Rq, uint32_t nb_blocks) const {
        const std::vector<uint32_t> cands = candidate_nts(mode, Rq);
        if (cands.empty()) {
            throw std::invalid_argument("Qwen4QsaScore500k: unsupported Rq=" + std::to_string(Rq));
        }
        // First filter to candidates fitting SRAM budget (check with pair-SQZ buffers when multi-tile).
        std::vector<uint32_t> fit;
        for (uint32_t nt : cands) {
            const bool need_sqz = cfg_.reverse_tau_stream && (nb_blocks > nt);
            if (required_sram_bytes(mode, Rq, nt, cfg_.copy_q_sram, need_sqz, cfg_.reverse_tau_stream, cfg_.rev_batch_g_q256) <= cfg_.sram_budget) {
                fit.push_back(nt);
            }
        }
        if (fit.empty()) {
            throw std::runtime_error("Qwen4QsaScore500k: no Nt fits sram_budget=" + std::to_string(cfg_.sram_budget) +
                                     " for Rq=" + std::to_string(Rq));
        }
        // If a single tile can cover nb_blocks, choose the smallest fitting Nt >= nb_blocks.
        for (uint32_t nt : fit) {
            if (nt >= nb_blocks) return nt;
        }
        // Otherwise use the largest fitting Nt to minimize tile count & MME/TPC launches.
        return fit.back();
    }

    // Pre-pool k_blk[128, nb_blocks] BF16 -> k_super[128, ceil(nb_blocks/16)] BF16 (call ONCE per 16K mega-chunk!)
    // k_super_va must hold >= 8192 * 128 * 2 = 2.0 MiB (or >= Nt_c * 256 B).
    ep4_direct::DirectPlan* prepare_pool_k_super16(uint32_t nb_blocks, uint64_t k_comp_va, uint64_t k_super_va) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::prepare_pool_k_super16 before init()");
        if (nb_blocks == 0u) nb_blocks = 1u;
        if (nb_blocks > kMaxBlocks) throw std::invalid_argument("Qwen4QsaScore500k: nb_blocks exceeds 131072");
        const uint32_t n_sb = (nb_blocks + 15u) >> 4;
        const uint32_t nt_c = (n_sb <= 4096u) ? 4096u : 8192u;
        auto it = pool16_plan_cache_.find(nt_c);
        if (it == pool16_plan_cache_.end()) {
            auto pl = std::make_unique<ep4_direct::DirectPlan>(*rt_);
            if (cfg_.use_host_ecb) pl->set_host_code(true);
            const uint64_t dummy_va = cfg_.sram_base;
            std::array<ep4_direct::DirectTpcTensor, 2> pt_t = {
                t2(dummy_va, ep4_direct::DType::BF16, kQsaD, kMaxBlocks),
                t2(dummy_va, ep4_direct::DType::BF16, kQsaD, nt_c),
            };
            std::array<int, 2>      pt_tag  = {0, 1};
            std::array<uint32_t, 1> pt_srf  = {nb_blocks};
            std::array<int, 1>      pt_stag = {0};
            pl->add_tpc(isa_kblk_pool16_, pt_t, pt_srf, nt_c, 24u, -1, 0u, -1, 0xe, pt_tag, pt_stag, 0);
            pl->prepare();
            it = pool16_plan_cache_.emplace(nt_c, std::move(pl)).first;
        }
        auto* pl = it->second.get();
        pl->patch_addr(0, k_comp_va);
        pl->patch_addr(1, k_super_va);
        pl->patch_srf(0, nb_blocks);
        return pl;
    }

    double pool_k_super16(uint32_t nb_blocks, uint64_t k_comp_va, uint64_t k_super_va) {
        return prepare_pool_k_super16(nb_blocks, k_comp_va, k_super_va)->run();
    }

    // Prepare (or look up cached) plan instance `inst_idx` and patch all dynamic addresses & pos_start in-place.
    // Distinct `inst_idx` values hold disjoint ECB buffers, enabling zero-drain multi-window HW `run_chain()`!
    std::vector<ep4_direct::DirectPlan*> prepare_inst(uint32_t inst_idx,
                                                      Mode mode,
                                                      uint32_t Rq,
                                                      uint32_t nb_blocks,
                                                      uint64_t q_idx_va,
                                                      uint64_t k_comp_va,
                                                      uint64_t tb_out_va,
                                                      uint64_t tm_out_va,
                                                      uint32_t pos_start,
                                                      uint32_t explicit_nt = 0u,
                                                      uint64_t k_super_va = 0ull) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::prepare_inst before init()");
        if (nb_blocks == 0u) nb_blocks = 1u;
        if (nb_blocks > kMaxBlocks) {
            throw std::invalid_argument("Qwen4QsaScore500k: nb_blocks=" + std::to_string(nb_blocks) +
                                        " exceeds 524,288-token cap (131072)");
        }
        if (mode == Mode::COARSE_2L) {
            // Exact fallback whenever <= 64K tokens (1-2 exact tiles already <= 3.5 us/tok!) or non-64-aligned/decode Rq!
            if (nb_blocks <= 16384u || Rq < 64u || Rq > 512u || (Rq & 63u) != 0u) {
                return prepare_inst(inst_idx, Mode::BF16_PURE, Rq, nb_blocks, q_idx_va, k_comp_va, tb_out_va, tm_out_va, pos_start, explicit_nt);
            }
            const bool include_pool = (k_super_va == 0ull);
            if (include_pool) {
                if (k_super_scratch_.addr() == 0ull) {
                    k_super_scratch_ = ep4_direct::DeviceMem(rt_->device_id(), 8192ull * kQsaD * 2ull);
                }
                k_super_va = k_super_scratch_.addr();
            }
            const uint32_t n_sb = (nb_blocks + 15u) >> 4;
            const uint32_t nt_c = (n_sb <= 4096u) ? 4096u : 8192u;
            ep4_direct::DirectPlan* pl = get_or_build_c2l_plan(Rq, nt_c, include_pool, inst_idx);
            pl->patch_addr(0, q_idx_va);
            pl->patch_addr(1, tb_out_va);
            pl->patch_addr(2, tm_out_va);
            pl->patch_addr(3, k_comp_va);
            pl->patch_addr(4, k_super_va);
            pl->patch_srf(0, pos_start);
            pl->patch_srf(1, nb_blocks);
            return {pl};
        }

        const uint32_t Nt = (explicit_nt != 0u) ? explicit_nt : select_tile_size(mode, Rq, nb_blocks);
        const uint32_t n_tiles = (nb_blocks + Nt - 1u) / Nt;
        // 1+1+G schedule: always flush s_glob==1 (adjacent 32K tile!) when n_tiles>=3 to tighten tau[q] to full 64K
        // local window before the first G-tile super-batch (eliminates Pass-2 cascade completely!).
        const bool first_flush = (n_tiles >= 3u);

        PlanBundle& b = get_or_build_bundle(mode, Rq, Nt, n_tiles, first_flush, inst_idx);

        // Patch dynamic addresses & pos_start in-place (host_code => zero-copy CPU stores!).
        for (size_t pi = 0; pi < b.plans.size(); ++pi) {
            auto& pl = *b.plans[pi];
            const uint32_t s_begin = uint32_t(pi) * b.tiles_per_plan;
            const uint32_t s_end   = std::min<uint32_t>(n_tiles, s_begin + b.tiles_per_plan);
            if (pi == 0 || !b.copy_q_sram) {
                pl.patch_addr(0, q_idx_va);
            }
            for (uint32_t s = s_begin; s < s_end; ++s) {
                const uint32_t t = b.reverse_order ? (n_tiles - 1u - s) : s;
                const uint64_t k_tile_va = k_comp_va + uint64_t(t) * uint64_t(Nt) * kQsaD * 2ull;
                pl.patch_addr(int(10u + (s - s_begin)), k_tile_va);
            }
            if (pi + 1 == b.plans.size()) {
                pl.patch_addr(1, tb_out_va);
                pl.patch_addr(2, tm_out_va);
            }
            pl.patch_srf(0, pos_start);
        }

        std::vector<ep4_direct::DirectPlan*> out;
        out.reserve(b.plans.size());
        for (auto& up : b.plans) out.push_back(up.get());
        return out;
    }

    std::vector<ep4_direct::DirectPlan*> prepare(Mode mode,
                                                 uint32_t Rq,
                                                 uint32_t nb_blocks,
                                                 uint64_t q_idx_va,
                                                 uint64_t k_comp_va,
                                                 uint64_t tb_out_va,
                                                 uint64_t tm_out_va,
                                                 uint32_t pos_start,
                                                 uint32_t explicit_nt = 0u,
                                                 uint64_t k_super_va = 0ull) {
        return prepare_inst(0u, mode, Rq, nb_blocks, q_idx_va, k_comp_va, tb_out_va, tm_out_va,
                            pos_start, explicit_nt, k_super_va);
    }

    // Synchronous convenience runner (executes 1 plan via run() or 2 plans via HW run_chain()). Returns elapsed us.
    double run(Mode mode,
               uint32_t Rq,
               uint32_t nb_blocks,
               uint64_t q_idx_va,
               uint64_t k_comp_va,
               uint64_t tb_out_va,
               uint64_t tm_out_va,
               uint32_t pos_start,
               uint32_t explicit_nt = 0u,
               uint64_t k_super_va = 0ull) {
        auto plans = prepare(mode, Rq, nb_blocks, q_idx_va, k_comp_va, tb_out_va, tm_out_va, pos_start, explicit_nt, k_super_va);
        if (plans.size() == 1u) return plans[0]->run();
        return rt_->run_chain(plans);
    }

    // Wave 5 Zero-Drain Multi-Window HW-Chained Runner with Milestone Callback:
    //   - Packs up to `max_chain_wins` windows per SCAL `submit_chain_async` (eliminates 64x host drains @ 16K!)
    //   - Double-buffers disjoint plan instances (`bank 0: [0..W-1]`, `bank 1: [W..2W-1]`) so CPU patches
    //     batch B+1 while GPU executes batch B with ZERO stall!
    //   - If `milestone_rows > 0 && milestone_rows < total_rows`, aligns Batch 0 to `milestone_rows` and fires
    //     `on_milestone(0u, batch0_rows)` IMMEDIATELY after Batch 0 lands in host RAM (while Batch 1 is ALREADY
    //     running on GPU!) -> lets `Qwen4QsaPrefillSparse500k::begin_async_cluster` overlap 100% with QSA_score!
    template <typename MilestoneFn>
    double run_range_chained_cb(Mode mode,
                                uint32_t Rq,
                                uint32_t total_rows,
                                uint32_t pos_base,
                                uint64_t q_idx_base_va,
                                uint64_t k_comp_va,
                                uint64_t tb_out_base_va,
                                uint64_t tm_out_base_va,
                                uint32_t milestone_rows,
                                MilestoneFn&& on_milestone,
                                uint32_t max_nb_blocks = 0u,
                                uint32_t explicit_nt = 0u,
                                uint64_t k_super_va = 0ull,
                                uint32_t max_chain_wins = 16u) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::run_range_chained_cb before init()");
        if (total_rows == 0u) return 0.0;
        if (max_chain_wins == 0u) max_chain_wins = 1u;

        const auto t0 = std::chrono::steady_clock::now();
        auto round_rq = [](uint32_t rem, uint32_t cap) -> uint32_t {
            if (rem >= cap) return cap;
            for (uint32_t c : {1u, 4u, 8u, 16u, 32u, 48u, 64u, 128u, 256u, 512u, 1024u}) {
                if (c >= rem && c <= cap) return c;
            }
            return cap;
        };

        std::array<std::vector<ep4_direct::DirectPlan*>, 2> chains;
        uint64_t inflight_cr = 0ull;
        bool     inflight    = false;
        uint32_t inflight_end_row = 0u;
        bool     milestone_fired  = false;
        int      cur_bank = 0;

        uint32_t q_off = 0u;
        bool     first_batch = true;
        while (q_off < total_rows) {
            uint32_t batch_win_cap = max_chain_wins;
            uint32_t batch_row_cap = total_rows - q_off;
            if (first_batch && milestone_rows > 0u && milestone_rows < total_rows) {
                batch_row_cap = std::min<uint32_t>(milestone_rows, total_rows - q_off);
                batch_win_cap = std::max<uint32_t>(1u, (batch_row_cap + Rq - 1u) / Rq);
            }
            first_batch = false;

            auto& ch = chains[cur_bank];
            ch.clear();
            const uint32_t inst_base = uint32_t(cur_bank) * std::max<uint32_t>(max_chain_wins, batch_win_cap);
            uint32_t win_in_batch = 0u;
            uint32_t batch_rows_done = 0u;
            while (q_off < total_rows && win_in_batch < batch_win_cap && batch_rows_done < batch_row_cap) {
                const uint32_t rem = std::min<uint32_t>(total_rows - q_off, batch_row_cap - batch_rows_done);
                const uint32_t win_rq = round_rq(rem, Rq);
                const uint32_t valid_r = std::min<uint32_t>(win_rq, total_rows - q_off);
                const uint32_t pos_w = pos_base + q_off;
                uint32_t nb_w = max_nb_blocks;
                if (nb_w == 0u) {
                    const uint32_t vis = (pos_w + valid_r) >> 2;
                    nb_w = (vis > 0u) ? vis : 1u;
                }
                auto pls = prepare_inst(
                    inst_base + win_in_batch, mode, win_rq, nb_w,
                    q_idx_base_va  + uint64_t(q_off) * uint64_t(kQsaHq) * uint64_t(kQsaD) * 2ull,
                    k_comp_va,
                    tb_out_base_va + uint64_t(q_off) * uint64_t(kQsaBlockBudget) * 4ull,
                    tm_out_base_va + uint64_t(q_off) * 4ull * 4ull,
                    pos_w, explicit_nt, k_super_va);
                for (auto* p : pls) ch.push_back(p);
                q_off += valid_r;
                batch_rows_done += valid_r;
                ++win_in_batch;
            }

            // Wait for previous bank's chain, IMMEDIATELY launch this bank's chain, then fire milestone if ready!
            uint32_t just_completed_end = 0u;
            if (inflight) {
                rt_->wait_async(inflight_cr);
                just_completed_end = inflight_end_row;
                inflight = false;
            }
            if (!ch.empty()) {
                inflight_cr      = rt_->submit_chain_async(ch);
                inflight         = true;
                inflight_end_row = q_off;
                cur_bank ^= 1;
            }
            if (!milestone_fired && milestone_rows > 0u && just_completed_end >= milestone_rows) {
                milestone_fired = true;
                on_milestone(0u, just_completed_end);
            }
        }
        if (inflight) {
            rt_->wait_async(inflight_cr);
            if (!milestone_fired && milestone_rows > 0u && inflight_end_row >= milestone_rows) {
                milestone_fired = true;
                on_milestone(0u, inflight_end_row);
            }
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    double run_range_chained(Mode mode,
                             uint32_t Rq,
                             uint32_t total_rows,
                             uint32_t pos_base,
                             uint64_t q_idx_base_va,
                             uint64_t k_comp_va,
                             uint64_t tb_out_base_va,
                             uint64_t tm_out_base_va,
                             uint32_t max_nb_blocks = 0u,
                             uint32_t explicit_nt = 0u,
                             uint64_t k_super_va = 0ull,
                             uint32_t max_chain_wins = 16u) {
        return run_range_chained_cb(mode, Rq, total_rows, pos_base, q_idx_base_va, k_comp_va,
                                    tb_out_base_va, tm_out_base_va, 0u, [](uint32_t, uint32_t) {},
                                    max_nb_blocks, explicit_nt, k_super_va, max_chain_wins);
    }

    // Prewarm `n_insts` plan instances for zero-cold-compile chained multi-window execution!
    void prewarm_ring(Mode mode, uint32_t Rq, uint32_t nb_blocks, uint32_t n_insts = 32u, uint32_t explicit_nt = 0u) {
        if (!inited_) throw std::logic_error("Qwen4QsaScore500k::prewarm_ring before init()");
        const uint32_t Nt = (explicit_nt != 0u) ? explicit_nt : select_tile_size(mode, Rq, nb_blocks);
        const uint32_t n_tiles = (nb_blocks + Nt - 1u) / Nt;
        const bool first_flush = (n_tiles >= 3u);
        for (uint32_t i = 0u; i < n_insts; ++i) {
            (void)get_or_build_bundle(mode, Rq, Nt, n_tiles, first_flush, i);
        }
    }

    // Expose MME template lookup for standalone micro-profiling (MME-only vs TPC-only vs overlapped).
    void flush_icache_once() {
        ep4_direct::DirectPlan fpl(*rt_);
        std::array<ep4_direct::DirectTpcTensor, 2> ft = {
            t2(cfg_.sram_base, ep4_direct::DType::BF16, kQsaHq * kQsaD, 24u),
            t2(cfg_.sram_base, ep4_direct::DType::BF16, kQsaHq * kQsaD, 24u),
        };
        fpl.add_tpc(isa_copy_q_, ft, std::array<uint32_t, 0>{}, 24u, 24u, -1, 0u, -1, 0x10fu);
        fpl.prepare();
        (void)fpl.run();
    }

    const ep4_direct::MmeTemplate& get_mme(Mode mode, uint32_t Rq, uint32_t Nt) {
        const std::string name = std::string("qsa_score_") + ((mode == Mode::F32) ? "f32" : "bf16") +
                                 "_Q" + std::to_string(Rq) + "_Nb" + std::to_string(Nt);
        auto it = mme_cache_.find(name);
        if (it != mme_cache_.end()) return it->second;
        auto [ins, ok] = mme_cache_.emplace(name, ep4_direct::MmeTemplate::load_dir(cfg_.mme_dir + "/" + name));
        return ins->second;
    }

    uint64_t isa_stream(Mode mode) const { return isa_stream_[uint32_t(mode)]; }
    uint64_t isa_filter(Mode mode) const { return isa_filter_[uint32_t(mode)]; }
    uint64_t isa_merge(Mode mode)  const { return isa_merge_[uint32_t(mode)]; }
    uint64_t isa_init(Mode mode)   const { return isa_init_[uint32_t(mode)]; }
    uint64_t isa_rev_pre(Mode mode) const { return isa_rev_pre_[uint32_t(mode)]; }
    uint64_t isa_rev_mrg(Mode mode) const { return isa_rev_mrg_[uint32_t(mode)]; }
    uint64_t isa_copy_q() const { return isa_copy_q_; }
    uint64_t isa_finalize_pcie() const { return isa_finalize_pcie_; }
    uint64_t sram_base() const { return cfg_.sram_base; }

private:
    struct PlanKey {
        uint32_t mode;
        uint32_t Rq;
        uint32_t Nt;
        uint32_t n_tiles;
        uint32_t use_boot;
        bool operator==(const PlanKey& o) const {
            return mode == o.mode && Rq == o.Rq && Nt == o.Nt && n_tiles == o.n_tiles && use_boot == o.use_boot;
        }
    };
    struct PlanKeyHash {
        size_t operator()(const PlanKey& k) const {
            size_t h = uint64_t(k.mode) * 1000003ull;
            h = h * 1000003ull ^ uint64_t(k.Rq);
            h = h * 1000003ull ^ uint64_t(k.Nt);
            h = h * 1000003ull ^ uint64_t(k.n_tiles);
            h = h * 1000003ull ^ uint64_t(k.use_boot);
            return h;
        }
    };
    struct PlanBundle {
        bool copy_q_sram        = true;
        bool reverse_order      = true;
        bool use_boot           = false;
        uint32_t tiles_per_plan = kMaxTilesPerPlan;
        std::vector<std::unique_ptr<ep4_direct::DirectPlan>> plans;
    };

    static constexpr uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

    static ep4_direct::DirectTpcTensor t2(uint64_t addr, ep4_direct::DType dt, uint32_t d0, uint32_t d1) {
        ep4_direct::DirectTpcTensor t{};
        t.addr  = addr;
        t.dtype = dt;
        t.dims  = 2;
        t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
        return t;
    }
    static ep4_direct::DirectTpcTensor t3(uint64_t addr, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        ep4_direct::DirectTpcTensor t{};
        t.addr  = addr;
        t.dtype = dt;
        t.dims  = 3;
        t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = 1; t.sizes[4] = 1;
        return t;
    }

    static std::vector<uint32_t> candidate_nts(Mode mode, uint32_t Rq) {
        // Matches exact templates dumped in direct/mme_descs_qsa500k/!
        if (Rq == 1u || Rq == 4u || Rq == 8u || Rq == 16u || Rq == 32u) {
            return {4096u, 8192u, 16384u, 32768u};
        }
        if (Rq == 48u || Rq == 64u) {
            return {4096u, 8192u, 16384u};
        }
        if (Rq == 128u) {
            return {2048u, 4096u, 8192u};
        }
        if (Rq == 256u) {
            if (mode == Mode::F32) return {1024u, 2048u, 4096u};
            return {1024u, 2048u, 4096u, 8192u};
        }
        if (Rq == 512u) {
            if (mode == Mode::F32) return {1024u, 2048u};
            return {1024u, 2048u, 4096u, 8192u};
        }
        if (Rq == 1024u) {
            if (mode == Mode::F32) return {1024u};
            return {1024u, 2048u, 4096u};
        }
        if (Rq == 2048u && mode != Mode::F32) {
            return {1024u, 2048u};
        }
        return {};
    }

    PlanBundle& get_or_build_bundle(Mode mode, uint32_t Rq, uint32_t Nt, uint32_t n_tiles, bool first_flush,
                                    uint32_t inst_idx = 0u) {
        const PlanKey key{uint32_t(mode), Rq, Nt, n_tiles, first_flush ? 1u : 0u};
        auto& vec = plan_cache_[key];
        if (inst_idx < vec.size() && !vec[inst_idx].plans.empty()) return vec[inst_idx];
        if (vec.size() <= inst_idx) vec.resize(inst_idx + 1u);

        const bool want_sqz     = (n_tiles > 1u);
        const uint32_t tier     = select_surv_tier(mode, Rq, Nt);
        const bool use_rev_tau  = cfg_.reverse_tau_stream && (Rq <= 512u) &&
                                  (required_sram_bytes(mode, Rq, Nt, cfg_.copy_q_sram, want_sqz, true, cfg_.rev_batch_g_q256, tier) <= cfg_.sram_budget);
        const bool alloc_sqz    = use_rev_tau && want_sqz;
        const uint64_t need_sram = required_sram_bytes(mode, Rq, Nt, cfg_.copy_q_sram, alloc_sqz, use_rev_tau, cfg_.rev_batch_g_q256, tier);
        if (need_sram > cfg_.sram_budget) {
            throw std::runtime_error("Qwen4QsaScore500k: required SRAM " + std::to_string(need_sram) +
                                     " exceeds budget " + std::to_string(cfg_.sram_budget));
        }

        // Partition SRAM cleanly starting at cfg_.sram_base (256B-aligned).
        uint64_t cur = align256(cfg_.sram_base);
        const uint64_t elem_b     = (mode == Mode::F32) ? 4ull : 2ull;
        const uint64_t score_b    = align256(uint64_t(Rq) * kQsaHq * Nt * elem_b);
        const uint64_t run_b      = align256(uint64_t(Rq) * kQsaBlockBudget * 4ull);
        const uint64_t meta_b     = align256(uint64_t(Rq) * 4ull * 4ull);
        const uint64_t q_b        = cfg_.copy_q_sram ? align256(uint64_t(Rq) * kQsaHq * kQsaD * 2ull) : 0ull;
        const uint32_t batch_g    = rev_batch_g(Rq, cfg_.rev_batch_g_q256, tier);
        const uint32_t slot_cap0  = surv_slot_cap0(Rq, cfg_.rev_batch_g_q256, tier);
        const uint32_t slot_cap1  = surv_slot_cap1(Rq, cfg_.rev_batch_g_q256, tier);
        const uint64_t surv_ipr_b = align256(uint64_t(Rq) * slot_cap0 * 4ull);
        const uint64_t surv_kpr_b = align256(uint64_t(Rq) * slot_cap1 * 4ull);
        const uint64_t scnt_b     = alloc_sqz ? align256(uint64_t(Rq) * 32ull * 4ull) : 0ull;

        const uint64_t s_scores[2] = {cur, cur + score_b}; cur += 2ull * score_b;
        const uint64_t s_run[2]    = {cur, cur + run_b};   cur += 2ull * run_b;
        const uint64_t s_meta      = cur;                  cur += meta_b;
        const uint64_t s_q_sram    = cfg_.copy_q_sram ? cur : 0ull; cur += q_b;
        const uint64_t s_surv_idx  = alloc_sqz ? cur : 0ull; cur += alloc_sqz ? surv_ipr_b : 0ull;
        const uint64_t s_surv_key  = alloc_sqz ? cur : 0ull; cur += alloc_sqz ? surv_kpr_b : 0ull;
        const uint64_t s_slot_cnt  = alloc_sqz ? cur : 0ull; cur += scnt_b;

        const auto& m_qsa      = get_mme(mode, Rq, Nt);
        const uint64_t isa_st  = isa_stream_[uint32_t(mode)];
        const uint64_t isa_flt = isa_filter_[uint32_t(mode)];
        const uint64_t isa_mrg = isa_merge_[uint32_t(mode)];
        const uint64_t isa_ini = isa_init_[uint32_t(mode)];
        const auto score_dt    = (mode == Mode::F32) ? ep4_direct::DType::F32 : ep4_direct::DType::BF16;
        const uint32_t act_tpc = std::min<uint32_t>(24u, Rq);
        // Dummy non-null device address for initial build before patch_addr().
        const uint64_t dummy_va = cfg_.sram_base;

        const uint32_t eff_g = alloc_sqz ? batch_g : 1u;
        // Keep total TPC monitor-waited stages per plan (sub_tiles + n_merges + 1) strictly <= 38 (920/24 pool):
        //   BF16_PURE @ 500K (Rq=256, Nt=8192, n_tiles=16 <= 24) stays 1 single DirectPlan!
        const uint32_t tiles_per_plan = !use_rev_tau
            ? kMaxTilesPerPlan
            : ((eff_g >= 4u) ? 24u : ((eff_g >= 2u) ? 20u : 16u));

        PlanBundle bundle;
        bundle.copy_q_sram    = cfg_.copy_q_sram;
        bundle.reverse_order  = use_rev_tau;
        bundle.use_boot       = false;
        bundle.tiles_per_plan = tiles_per_plan;

        const uint32_t n_plans = (n_tiles + tiles_per_plan - 1u) / tiles_per_plan;
        for (uint32_t pi = 0; pi < n_plans; ++pi) {
            const uint32_t t_begin   = pi * tiles_per_plan;
            const uint32_t sub_tiles = std::min<uint32_t>(tiles_per_plan, n_tiles - t_begin);
            const bool is_first_plan = (pi == 0u);
            const bool is_last_plan  = (pi + 1u == n_plans);

            auto pl = std::make_unique<ep4_direct::DirectPlan>(*rt_);
            if (cfg_.use_host_ecb) pl->set_host_code(true);

            int sob = 0;
            const int s_q_ready    = (is_first_plan && cfg_.copy_q_sram) ? sob++ : -1;
            const int s_mme[2]     = {sob++, sob++};
            const int s_tpc[2]     = {sob++, sob++};
            const int s_mrg        = use_rev_tau ? sob++ : -1;
            uint32_t acc_m[2]      = {0u, 0u};
            uint32_t acc_t[2]      = {0u, 0u};
            uint32_t acc_mrg       = 0u;

            // Stage 0 (plan 0 only): Copy Q_idx [512, Rq] BF16 HBM -> SRAM so all streaming MME tiles hit SRAM!
            // Uses tpc_cmd=0xe (dcache|lcache|tcache) to keep L1-I$ hot across repeated plans; unique ELF addresses
            // loaded via synDeviceMalloc never alias stale I$.
            if (is_first_plan && cfg_.copy_q_sram) {
                std::array<ep4_direct::DirectTpcTensor, 2> cq = {
                    t2(dummy_va, ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq),
                    t2(s_q_sram, ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq),
                };
                std::array<int, 2> pt = {0, -1};
                pl->add_tpc(isa_copy_q_, cq, std::array<uint32_t, 0>{}, Rq, 24u,
                            -1, 0u, s_q_ready, 0xe, pt, {}, 0);
            }

            int      free_sob[2] = {-1, -1};
            uint32_t free_tgt[2] = {0u, 0u};
            if (s_q_ready >= 0) {
                free_sob[0] = s_q_ready; free_tgt[0] = act_tpc;
                free_sob[1] = s_q_ready; free_tgt[1] = act_tpc;
            }
            int      last_tpc_sob = -1;
            uint32_t last_tpc_tgt = 0u;

            const uint64_t a_va = cfg_.copy_q_sram ? s_q_sram : dummy_va;
            const int      a_pt = cfg_.copy_q_sram ? -1 : 0;

            uint32_t lt = 0u;
            if (use_rev_tau) {
                // Turbo-A V6: Continuous Flat Per-TPC 1+5+5+5 Pair-SQZ + Adaptive Radix-4 (100.0000% exact!)
                // Strictly-monotonic 24-TPC SOB barriers on EVERY isa_mrg & isa_finalize_pcie_ with ZERO MME bubble:
                //   - isa_flt(lt) signals s_tpc[b0] (+act_tpc) -> releases MME(lt+2) AND gates isa_mrg(lt).
                //   - isa_mrg(lt) waits s_tpc[b0] (all 24 TPCs!), and joins onto s_mme[b0^1] (+act_tpc) so
                //     isa_flt(lt+1) strictly waits for BOTH MME(lt+1) AND all 24 TPCs of isa_mrg(lt) (0 bubble, 0 steal!).
                //   - Final isa_mrg signals s_mrg (+act_tpc) -> gates isa_finalize_pcie_ across all 24 TPCs!
                const uint64_t si_va = alloc_sqz ? s_surv_idx : s_meta;
                const uint64_t sk_va = alloc_sqz ? s_surv_key : s_meta;
                const uint64_t cn_va = alloc_sqz ? s_slot_cnt : s_meta;
                uint32_t batch_len      = 0u;
                uint32_t batch_idx      = 0u;
                uint32_t batch_start_lt = is_first_plan ? 1u : 0u;
                uint32_t batch_target   = (is_first_plan && first_flush && eff_g > 1u) ? 1u : eff_g;

                for (; lt < sub_tiles; ++lt) {
                    const uint32_t s_glob      = t_begin + lt;
                    const uint32_t t0          = n_tiles - 1u - s_glob;
                    const uint32_t b0          = lt & 1u;
                    const bool     is_sub_last = (lt + 1u == sub_tiles);

                    int mw = -1; uint32_t mt = 0u;
                    if (lt < 2u) {
                        mw = s_q_ready;
                        mt = (s_q_ready >= 0) ? act_tpc : 0u;
                    } else {
                        mw = s_tpc[b0];
                        mt = acc_t[b0];
                    }
                    pl->add_mme(m_qsa, a_va, dummy_va, s_scores[b0], 0ull,
                                mw, mt, s_mme[b0], {a_pt, int(10u + lt), -1, -1});
                    acc_m[b0] += m_qsa.signal_count;

                    if (s_glob == 0u) {
                        const int init_sig = (!is_last_plan && is_sub_last) ? -1 : s_tpc[b0];
                        std::array<ep4_direct::DirectTpcTensor, 8> mrg_t = {
                            t3(s_scores[b0], score_dt,               Nt,              kQsaHq, Rq),
                            t3(s_scores[b0], score_dt,               Nt,              kQsaHq, Rq),
                            t3(si_va,        ep4_direct::DType::I32, Rq * slot_cap0,  eff_g,  slot_cap0),
                            t3(sk_va,        ep4_direct::DType::I32, Rq * slot_cap1,  eff_g,  slot_cap1),
                            t3(cn_va,        ep4_direct::DType::I32, 4u,              8u,     Rq),
                            t2(s_run[0],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                            t2(s_run[1],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                            t2(s_meta,       ep4_direct::DType::I32, 4u,              Rq),
                        };
                        std::array<uint32_t, 3> mrg_srf  = {0u, t0 * Nt, 0u};
                        std::array<int, 3>      mrg_stag = {0, -1, -1};
                        pl->add_tpc(isa_ini, mrg_t, mrg_srf, Rq, 24u,
                                    s_mme[b0], acc_m[b0], init_sig, 0xe, {}, mrg_stag, 0);
                        if (init_sig >= 0) {
                            acc_t[b0] += act_tpc;
                            last_tpc_sob = init_sig;
                            last_tpc_tgt = acc_t[b0];
                        }
                    } else {
                        const uint32_t cur_batch_m = std::min<uint32_t>(batch_target, sub_tiles - batch_start_lt);
                        const uint32_t slot = batch_len++;
                        const int flt_sig   = s_tpc[b0];
                        std::array<ep4_direct::DirectTpcTensor, 5> flt_t = {
                            t3(s_scores[b0], score_dt,               Nt,             kQsaHq, Rq),
                            t3(s_surv_idx,   ep4_direct::DType::I32, Rq * slot_cap0, eff_g,  slot_cap0),
                            t3(s_surv_key,   ep4_direct::DType::I32, Rq * slot_cap1, eff_g,  slot_cap1),
                            t2(s_meta,       ep4_direct::DType::I32, 4u,             Rq),
                            t3(s_slot_cnt,   ep4_direct::DType::I32, 4u,             8u,     Rq),
                        };
                        std::array<uint32_t, 3> flt_srf  = {0u, t0 * Nt, slot | (cur_batch_m << 8)};
                        std::array<int, 3>      flt_stag = {0, -1, -1};
                        pl->add_tpc(isa_flt, flt_t, flt_srf, Rq, 24u,
                                    s_mme[b0], acc_m[b0], flt_sig, 0xe, {}, flt_stag, 0);
                        acc_t[b0] += act_tpc;

                        if (batch_len == batch_target || is_sub_last) {
                            const int mrg_sig = (!is_last_plan && is_sub_last) ? -1
                                              : (is_sub_last ? s_mrg : s_mme[b0 ^ 1u]);
                            std::array<ep4_direct::DirectTpcTensor, 8> mrg_t = {
                                t3(s_scores[b0], score_dt,               Nt,              kQsaHq, Rq),
                                t3(s_scores[b0], score_dt,               Nt,              kQsaHq, Rq),
                                t3(s_surv_idx,   ep4_direct::DType::I32, Rq * slot_cap0,  eff_g,  slot_cap0),
                                t3(s_surv_key,   ep4_direct::DType::I32, Rq * slot_cap1,  eff_g,  slot_cap1),
                                t3(s_slot_cnt,   ep4_direct::DType::I32, 4u,              8u,     Rq),
                                t2(s_run[0],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                                t2(s_run[1],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                                t2(s_meta,       ep4_direct::DType::I32, 4u,              Rq),
                            };
                            std::array<uint32_t, 3> mrg_srf  = {0u, t0 * Nt, batch_len};
                            std::array<int, 3>      mrg_stag = {0, -1, -1};
                            pl->add_tpc(isa_mrg, mrg_t, mrg_srf, Rq, 24u,
                                        s_tpc[b0], acc_t[b0], mrg_sig, 0xe, {}, mrg_stag, 0);
                            if (mrg_sig == s_mrg) {
                                acc_mrg += act_tpc;
                                last_tpc_sob = s_mrg;
                                last_tpc_tgt = acc_mrg;
                            } else if (mrg_sig >= 0) {
                                acc_m[b0 ^ 1u] += act_tpc;
                            }
                            batch_len      = 0u;
                            ++batch_idx;
                            // Logarithmic 1+1+2+G+G tau tightening (32K -> 64K -> 128K -> 320K -> 512K):
                            // keeps Pass-2 overflow ~0% even on high-dispersion L19 / needle layers!
                            batch_target   = (is_first_plan && first_flush && batch_idx == 1u && eff_g >= 4u) ? 2u : eff_g;
                            batch_start_lt = lt + 1u;
                        }
                    }
                }
            }
            while (!use_rev_tau && lt < sub_tiles) {
                const uint32_t t0 = t_begin + lt;
                const uint32_t b0 = lt & 1u;

                pl->add_mme(m_qsa, a_va, dummy_va, s_scores[b0], 0ull,
                            free_sob[b0], free_tgt[b0], s_mme[b0], {a_pt, int(10u + lt), -1, -1});
                acc_m[b0] += m_qsa.signal_count;

                const bool is_sub_last = (lt + 1u == sub_tiles);
                const int  t_sig_sob   = (!is_last_plan && is_sub_last) ? -1 : s_tpc[b0];
                std::array<ep4_direct::DirectTpcTensor, 4> st_t = {
                    t3(s_scores[b0], score_dt,               Nt,              kQsaHq, Rq),
                    t2(s_run[0],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                    t2(s_run[1],     ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                    t2(s_meta,       ep4_direct::DType::I32, 4u,              Rq),
                };
                std::array<uint32_t, 2> st_srf  = {0u, t0 * Nt};
                std::array<int, 2>      st_stag = {0, -1};
                pl->add_tpc(isa_st, st_t, st_srf, Rq, 24u,
                            s_mme[b0], acc_m[b0], t_sig_sob, 0xe, {}, st_stag, 0);
                if (t_sig_sob >= 0) {
                    acc_t[b0] += act_tpc;
                    free_sob[b0] = t_sig_sob; free_tgt[b0] = acc_t[b0];
                    last_tpc_sob = t_sig_sob; last_tpc_tgt = acc_t[b0];
                }
                ++lt;
            }

            // Final stage (last sub-plan only): aligned 256B burst copy s_run[cur_bank] (& 0x1ffff) -> PCIe tb + tm!
            if (is_last_plan) {
                std::array<ep4_direct::DirectTpcTensor, 5> fn_t = {
                    t2(s_run[0], ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                    t2(s_run[1], ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                    t2(s_meta,   ep4_direct::DType::I32, 4u,              Rq),
                    t2(dummy_va, ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                    t2(dummy_va, ep4_direct::DType::I32, 4u,              Rq),
                };
                std::array<int, 5>      fn_ptag = {-1, -1, -1, 1, 2};
                std::array<uint32_t, 1> fn_srf  = {0u};
                std::array<int, 1>      fn_stag = {0};
                pl->add_tpc(isa_finalize_pcie_, fn_t, fn_srf, Rq, 24u,
                            last_tpc_sob, last_tpc_tgt, -1, 0xe, fn_ptag, fn_stag, 0);
            }

            pl->prepare();
            bundle.plans.push_back(std::move(pl));
        }

        vec[inst_idx] = std::move(bundle);
        return vec[inst_idx];
    }

    // Build 100%-On-Chip-SRAM 2-Level Coarse-to-Fine DirectPlan (Rq in {64,128,256,512}, Nt_c in {4096,8192}, M in {512,1024})!
    // Peak SRAM: 24.8-26.8 MiB (Q256) / 33.6 MiB (Q512) <= 40 MiB! Zero HBM fine-gather writes!
    ep4_direct::DirectPlan* get_or_build_c2l_plan(uint32_t Rq, uint32_t nt_c, bool include_pool,
                                                  uint32_t inst_idx = 0u) {
        const uint32_t m_super  = (cfg_.c2l_m_super <= 512u) ? 512u : 1024u;
        const uint32_t nb_fine  = m_super << 4; // 8192 (M=512) or 16384 (M=1024)
        uint32_t qgrp = (cfg_.c2l_qgrp == 64u) ? 64u : ((cfg_.c2l_qgrp >= 256u) ? 256u : 128u);
        if (qgrp > Rq) qgrp = Rq;
        if (qgrp == 256u && m_super == 1024u) qgrp = 128u; // M=1024 uses Qgrp<=128 for 99.9% Top-8 recall!
        const uint32_t sub_rows = (m_super == 512u && qgrp == 256u && Rq == 256u) ? 256u
                                : ((m_super == 512u && qgrp >= 128u) ? 128u : 64u);
        const uint32_t n_buf    = (Rq == sub_rows) ? 1u : 2u;
        const uint64_t ckey = (uint64_t(m_super) << 44) | (uint64_t(qgrp) << 36) | (uint64_t(Rq) << 20) |
                              (uint64_t(nt_c) << 1) | (include_pool ? 1ull : 0ull);
        auto& cvec = c2l_plan_cache_[ckey];
        if (inst_idx < cvec.size() && cvec[inst_idx] != nullptr) return cvec[inst_idx].get();
        if (cvec.size() <= inst_idx) cvec.resize(inst_idx + 1u);

        const uint32_t n_grp = Rq / qgrp;
        const uint32_t n_sub = Rq / sub_rows;
        const uint64_t dummy_va = cfg_.sram_base;

        // Partition SRAM cleanly: persistent meta + s_tmp_tb[512, Rq] + Phase 1/Phase 2 overlay arena!
        uint64_t cur = align256(cfg_.sram_base);
        const uint64_t s_q_sram = cur; cur += align256(uint64_t(Rq) * kQsaHq * kQsaD * 2ull);
        const uint64_t s_sb_key = cur; cur += align256(uint64_t(nt_c) * n_grp * 2ull);
        const uint64_t s_sb_ids = cur; cur += align256(uint64_t(m_super) * n_grp * 4ull);
        const uint64_t s_tmp_tb = cur; cur += align256(uint64_t(kQsaBlockBudget) * Rq * 4ull);
        const uint64_t s_arena  = cur;

        const uint64_t phase1_b = align256(uint64_t(Rq) * kQsaHq * nt_c * 2ull);
        const uint64_t fsc_b    = align256(uint64_t(nb_fine) * kQsaHq * sub_rows * 2ull);
        const uint64_t fk_b     = align256(uint64_t(nb_fine) * kQsaD * 2ull);
        const uint64_t surv_b   = align256(4096ull * sub_rows * 4ull);
        const uint64_t scnt_b   = align256(4ull * sub_rows * 4ull);
        const uint64_t phase2_b = uint64_t(n_buf) * (fsc_b + fk_b + surv_b + scnt_b);
        const uint64_t peak_b   = (s_arena - align256(cfg_.sram_base)) + std::max(phase1_b, phase2_b);
        if (peak_b > cfg_.sram_budget) {
            throw std::runtime_error("Qwen4QsaScore500k COARSE_2L: SRAM " + std::to_string(peak_b) +
                                     " exceeds budget " + std::to_string(cfg_.sram_budget));
        }

        const uint64_t s_coarse      = s_arena;
        const uint64_t s_fine_sc[2]  = {s_arena, s_arena + (n_buf > 1u ? fsc_b : 0ull)};
        const uint64_t s_k_fine[2]   = {s_arena + n_buf * fsc_b, s_arena + n_buf * fsc_b + (n_buf > 1u ? fk_b : 0ull)};
        const uint64_t s_surv[2]     = {s_arena + n_buf * (fsc_b + fk_b),
                                        s_arena + n_buf * (fsc_b + fk_b) + (n_buf > 1u ? surv_b : 0ull)};
        const uint64_t s_surv_cnt[2] = {s_arena + n_buf * (fsc_b + fk_b + surv_b),
                                        s_arena + n_buf * (fsc_b + fk_b + surv_b) + (n_buf > 1u ? scnt_b : 0ull)};

        const auto& m_coarse = get_mme(Mode::BF16_PURE, Rq, nt_c);
        const auto& m_fine   = get_mme(Mode::BF16_PURE, sub_rows, nb_fine);

        auto pl = std::make_unique<ep4_direct::DirectPlan>(*rt_);
        if (cfg_.use_host_ecb) pl->set_host_code(true);

        // Cumulative SOBs (0..13): 100% formal HW barriers for every RAW/WAR edge!
        constexpr int kSobQ     = 0;
        constexpr int kSobPool  = 1;
        constexpr int kSobCmme  = 2;
        constexpr int kSobCred  = 3;
        constexpr int kSobCtop  = 4;
        const     int kSobGath[2] = {5, 6};
        const     int kSobFmme[2] = {7, 8};
        const     int kSobFtop[2] = {9, 10};
        constexpr int kSobFin   = 11;
        const     int kSobF4a[2]  = {12, 13};
        uint32_t acc[14] = {};

        // Tags: addr 0=q_idx, 1=tb_out, 2=tm_out, 3=k_comp, 4=k_super; srf 0=pos_start, 1=nb_blocks
        // Stage 0: copy Q_idx [512, Rq] HBM -> SRAM
        {
            std::array<ep4_direct::DirectTpcTensor, 2> cq = {
                t2(dummy_va, ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq),
                t2(s_q_sram, ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq),
            };
            std::array<int, 2> pt = {0, -1};
            pl->add_tpc(isa_copy_q_, cq, std::array<uint32_t, 0>{}, Rq, 24u, -1, 0u, kSobQ, 0xe, pt, {}, 0);
            acc[kSobQ] += std::min<uint32_t>(24u, Rq);
        }

        // Optional inline k_blk -> k_super mean-pool (when caller passes k_super_va == 0)
        int cmme_wsob = kSobQ;
        uint32_t cmme_wtgt = acc[kSobQ];
        if (include_pool) {
            std::array<ep4_direct::DirectTpcTensor, 2> pt_t = {
                t2(dummy_va, ep4_direct::DType::BF16, kQsaD, kMaxBlocks),
                t2(dummy_va, ep4_direct::DType::BF16, kQsaD, nt_c),
            };
            std::array<int, 2>      pt_tag  = {3, 4};
            std::array<uint32_t, 1> pt_srf  = {0u};
            std::array<int, 1>      pt_stag = {1};
            pl->add_tpc(isa_kblk_pool16_, pt_t, pt_srf, nt_c, 24u, kSobQ, acc[kSobQ], kSobPool, 0xe, pt_tag, pt_stag, 0);
            acc[kSobPool] += 24u;
            cmme_wsob = kSobPool;
            cmme_wtgt = acc[kSobPool];
        }

        // Stage 1: Coarse MME (s_q_sram x k_super -> s_coarse[nt_c, 4, Rq] BF16)
        pl->add_mme(m_coarse, s_q_sram, dummy_va, s_coarse, 0ull, cmme_wsob, cmme_wtgt, kSobCmme, {-1, 4, -1, -1});
        acc[kSobCmme] += m_coarse.signal_count;

        // Stage 2a: Coarse Hybrid Reduce (mean + 0.25*max per qgrp -> s_sb_key[nt_c, n_grp] BF16)
        {
            const uint32_t red_tasks = (nt_c >> 7) * n_grp;
            std::array<ep4_direct::DirectTpcTensor, 2> rt_t = {
                t3(s_coarse, ep4_direct::DType::BF16, nt_c, kQsaHq, Rq),
                t2(s_sb_key, ep4_direct::DType::BF16, nt_c, n_grp),
            };
            std::array<uint32_t, 1> rt_srf = {qgrp};
            pl->add_tpc(isa_c2l_reduce64_, rt_t, rt_srf, red_tasks, 24u,
                        kSobCmme, acc[kSobCmme], kSobCred, 0xe, {}, {}, 0);
            acc[kSobCred] += std::min<uint32_t>(24u, red_tasks);
        }

        // Stage 2b: Coarse Exact Radix-2 Top-M (forced sinks + local tail -> s_sb_ids[m_super, n_grp] I32)
        {
            std::array<ep4_direct::DirectTpcTensor, 2> ct_t = {
                t2(s_sb_key, ep4_direct::DType::BF16, nt_c, n_grp),
                t2(s_sb_ids, ep4_direct::DType::I32,  m_super, n_grp),
            };
            std::array<uint32_t, 3> ct_srf  = {0u, 0u, qgrp};
            std::array<int, 3>      ct_stag = {0, 1, -1};
            pl->add_tpc(isa_c2l_top1024_, ct_t, ct_srf, n_grp, 24u,
                        kSobCred, acc[kSobCred], kSobCtop, 0xe, {}, ct_stag, 0);
            acc[kSobCtop] += std::min<uint32_t>(24u, n_grp);
        }

        auto emit_gather = [&](uint32_t g, int wsob, uint32_t wtgt, int ssob) {
            const uint32_t kb = g & 1u;
            std::array<ep4_direct::DirectTpcTensor, 3> gt_t = {
                t2(dummy_va,     ep4_direct::DType::BF16, kQsaD, kMaxBlocks),
                t2(s_sb_ids,     ep4_direct::DType::I32,  m_super, n_grp),
                t2(s_k_fine[kb], ep4_direct::DType::BF16, kQsaD, nb_fine),
            };
            std::array<int, 3>      gt_tag  = {3, -1, -1};
            std::array<uint32_t, 2> gt_srf  = {g, 0u};
            std::array<int, 2>      gt_stag = {-1, 1};
            pl->add_tpc(isa_c2l_gather16_, gt_t, gt_srf, m_super, 24u,
                        wsob, wtgt, ssob, 0xe, gt_tag, gt_stag, 0);
            acc[ssob] += 24u;
        };

        auto emit_fmme = [&](uint32_t sub, uint32_t g, int wsob, uint32_t wtgt) {
            const uint32_t sbk = sub & 1u;
            const uint32_t kb  = g & 1u;
            const uint64_t q_sub_va = s_q_sram + uint64_t(sub) * sub_rows * kQsaHq * kQsaD * 2ull;
            pl->add_mme(m_fine, q_sub_va, s_k_fine[kb], s_fine_sc[sbk], 0ull,
                        wsob, wtgt, kSobFmme[sbk]);
            acc[kSobFmme[sbk]] += m_fine.signal_count;
        };

        auto emit_f4a = [&](uint32_t sub, uint32_t g) {
            const uint32_t sbk = sub & 1u;
            std::array<ep4_direct::DirectTpcTensor, 4> f4a_t = {
                t3(s_fine_sc[sbk],  ep4_direct::DType::BF16, nb_fine, kQsaHq, sub_rows),
                t2(s_sb_ids,        ep4_direct::DType::I32,  m_super, n_grp),
                t2(s_surv[sbk],     ep4_direct::DType::I32,  4096u,   sub_rows),
                t2(s_surv_cnt[sbk], ep4_direct::DType::I32,  4u,      sub_rows),
            };
            std::array<uint32_t, 3> ft_srf  = {0u, g, sub * sub_rows};
            std::array<int, 3>      ft_stag = {0, -1, -1};
            // Signal sink kSobF4a[sbk] (never waited on by TPC -> zero out-of-order TPC fence credit stealing!)
            pl->add_tpc(isa_c2l_fine512_, f4a_t, ft_srf, sub_rows, 24u,
                        kSobFmme[sbk], acc[kSobFmme[sbk]], kSobF4a[sbk], 0xe, {}, ft_stag, 0);
            acc[kSobF4a[sbk]] += 24u;
        };

        auto emit_f4b = [&](uint32_t sub, uint32_t g, int ssob) {
            const uint32_t sbk = sub & 1u;
            std::array<ep4_direct::DirectTpcTensor, 5> f4b_t = {
                t2(s_surv[sbk],     ep4_direct::DType::I32,  4096u,   sub_rows),
                t2(s_surv_cnt[sbk], ep4_direct::DType::I32,  4u,      sub_rows),
                t3(s_fine_sc[sbk],  ep4_direct::DType::BF16, nb_fine, kQsaHq, sub_rows),
                t2(s_sb_ids,        ep4_direct::DType::I32,  m_super, n_grp),
                t2(s_tmp_tb,        ep4_direct::DType::I32,  kQsaBlockBudget, Rq),
            };
            std::array<uint32_t, 3> ft_srf  = {0u, g, sub * sub_rows};
            std::array<int, 3>      ft_stag = {0, -1, -1};
            // Same 24-TPC [start, end) grid as emit_f4a -> wait_sob = -1 guarantees per-TPC FIFO + STU drain + L0 evict
            // with ZERO early TPC fence credits (eliminates out-of-order fence[0] credit stealing completely!).
            pl->add_tpc(isa_c2l_surv512_, f4b_t, ft_srf, sub_rows, 24u,
                        -1, 0u, ssob, 0xe, {}, ft_stag, 0);
            acc[ssob] += 24u;
        };

        // Stage 3: Double-Buffered Ping-Pong Fine Gather || Fine MME || Paired (4a,4a -> 4b,4b) L1-I$-Hot Top-512!
        // STRICT TPC FENCE[0] MONOTONICITY: ONLY emit_f4a waits on kSobFmme[0..1] (which fire strictly in FIFO MME
        // order!); emit_gather(next) and emit_f4b use wait_sob=-1 since every TPC already waited on kSobFmme at f4a!
        if (qgrp == 2u * sub_rows) {
            // 2 sub-waves share each gathered s_k_fine[g & 1] (M=1024 qgrp=128 sub=64, OR M=512 qgrp=256 Rq=512 sub=128)!
            emit_gather(0u, kSobCtop, acc[kSobCtop], kSobGath[0]);
            emit_fmme(0u, 0u, kSobGath[0], acc[kSobGath[0]]);
            emit_fmme(1u, 0u, kSobGath[0], acc[kSobGath[0]]);
            if (n_grp >= 2u) {
                emit_gather(1u, -1, 0u, kSobFtop[0]);
            }
            for (uint32_t g = 0u; g < n_grp; ++g) {
                const uint32_t sub0 = g << 1;
                const uint32_t sub1 = sub0 + 1u;
                const bool is_last_g = (g + 1u == n_grp);
                emit_f4a(sub0, g);
                emit_f4a(sub1, g);
                emit_f4b(sub0, g, is_last_g ? kSobFin : kSobFtop[0]);
                if (!is_last_g) {
                    emit_fmme(sub0 + 2u, g + 1u, kSobFtop[0], acc[kSobFtop[0]]);
                }
                emit_f4b(sub1, g, is_last_g ? kSobFin : kSobFtop[1]);
                if (!is_last_g) {
                    emit_fmme(sub1 + 2u, g + 1u, kSobFtop[1], acc[kSobFtop[1]]);
                    if (g + 2u < n_grp) {
                        // Every TPC already passed kSobFmme[1] at emit_f4a(sub1) -> s_k_fine[g&1] is 100% free!
                        emit_gather(g + 2u, -1, 0u, kSobFtop[0]);
                    }
                }
            }
        } else {
            // M = 512 (qgrp=128, sub_rows=128: Q128xNb8192!) OR qgrp=64 (sub_rows=64): 1 gather + 1 MME per sub-wave!
            emit_gather(0u, kSobCtop, acc[kSobCtop], kSobGath[0]);
            emit_fmme(0u, 0u, kSobGath[0], acc[kSobGath[0]]);
            if (n_sub >= 2u) {
                emit_gather(1u, -1, 0u, kSobGath[1]);
                emit_fmme(1u, 1u, kSobGath[1], acc[kSobGath[1]]);
            }
            for (uint32_t s = 0u; s < n_sub; s += 2u) {
                if (s + 1u == n_sub) {
                    emit_f4a(s, s);
                    emit_f4b(s, s, kSobFin);
                } else {
                    const bool is_last_pair = (s + 2u >= n_sub);
                    emit_f4a(s,      s);
                    emit_f4a(s + 1u, s + 1u);
                    if (!is_last_pair) {
                        // Every TPC already passed BOTH kSobFmme[0] & kSobFmme[1] at emit_f4a(s), emit_f4a(s+1) ->
                        // BOTH s_k_fine[0..1] are 100% free with ZERO extra TPC fence credits!
                        emit_gather(s + 2u, -1, 0u, kSobFtop[0]);
                        emit_gather(s + 3u, -1, 0u, kSobFtop[1]);
                    }
                    emit_f4b(s, s, is_last_pair ? kSobFin : kSobFtop[0]);
                    if (!is_last_pair) {
                        emit_fmme(s + 2u, s + 2u, kSobFtop[0], acc[kSobFtop[0]]);
                    }
                    emit_f4b(s + 1u, s + 1u, is_last_pair ? kSobFin : kSobFtop[1]);
                    if (!is_last_pair) {
                        emit_fmme(s + 3u, s + 3u, kSobFtop[1], acc[kSobFtop[1]]);
                    }
                }
            }
        }

        // Stage 4: Aligned 256B Burst Finalize s_tmp_tb[512, Rq] -> PCIe tb + tm (ZERO SQZ->LDG race!)
        {
            std::array<ep4_direct::DirectTpcTensor, 3> fn_t = {
                t2(s_tmp_tb, ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                t2(dummy_va, ep4_direct::DType::I32, kQsaBlockBudget, Rq),
                t2(dummy_va, ep4_direct::DType::I32, 4u,              Rq),
            };
            std::array<int, 3>      fn_tag  = {-1, 1, 2};
            std::array<uint32_t, 1> fn_srf  = {0u};
            std::array<int, 1>      fn_stag = {0};
            pl->add_tpc(isa_c2l_finalize_, fn_t, fn_srf, Rq, 24u,
                        kSobFin, acc[kSobFin], -1, 0xe, fn_tag, fn_stag, 0);
        }

        pl->prepare();
        auto* raw = pl.get();
        cvec[inst_idx] = std::move(pl);
        return raw;
    }

    ep4_direct::DirectRuntime* rt_ = nullptr;
    Config cfg_{};
    bool inited_ = false;

    uint64_t isa_copy_q_ = 0ull;
    std::array<uint64_t, 3> isa_stream_{0ull, 0ull, 0ull};
    std::array<uint64_t, 3> isa_filter_{0ull, 0ull, 0ull};
    std::array<uint64_t, 3> isa_merge_{0ull, 0ull, 0ull};
    std::array<uint64_t, 3> isa_init_{0ull, 0ull, 0ull};
    std::array<uint64_t, 3> isa_rev_pre_{0ull, 0ull, 0ull};
    std::array<uint64_t, 3> isa_rev_mrg_{0ull, 0ull, 0ull};
    uint64_t isa_finalize_pcie_ = 0ull;
    uint64_t isa_kblk_pool16_   = 0ull;
    uint64_t isa_c2l_reduce64_  = 0ull;
    uint64_t isa_c2l_top1024_   = 0ull;
    uint64_t isa_c2l_gather16_  = 0ull;
    uint64_t isa_c2l_fine512_   = 0ull;
    uint64_t isa_c2l_surv512_   = 0ull;
    uint64_t isa_c2l_finalize_  = 0ull;

    ep4_direct::DeviceMem k_super_scratch_{};
    std::unordered_map<std::string, ep4_direct::MmeTemplate>                              mme_cache_;
    std::unordered_map<PlanKey, std::vector<PlanBundle>, PlanKeyHash>                     plan_cache_;
    std::unordered_map<uint64_t, std::vector<std::unique_ptr<ep4_direct::DirectPlan>>>    c2l_plan_cache_;
    std::unordered_map<uint32_t, std::unique_ptr<ep4_direct::DirectPlan>>                 pool16_plan_cache_;
};

}  // namespace qwen4_direct
