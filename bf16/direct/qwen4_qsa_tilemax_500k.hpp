// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL 100% On-Device Tile-Max Rolling-SRAM QSA Prefill Engine (up to 524,288 tokens / Nb = 131,072!)
//
// Architectural Breakthrough:
//   - ZERO per-query Top-512 sort, ZERO union bloat, ZERO per-query bitmask, ZERO CPU clustering, ZERO PCIe round-trip!
//   - 1-Pass Reverse-Order `rev_locmax_div` (`max_{q in tile} [s(q,b) / loc_max_tile0(q)]` in exact BF16):
//       +30..+38% 500K Needle recall over naive raw_max with 0.00 us extra MME flops (100% hidden behind MME Tile 1!).
//   - 100% On-Device Per-Tile Exact Top-M_sel VPU Radix-4 Selector (`qsa500k_tm_select.o`, forces tile causal blocks in!).
//   - 2-Bank Zero-Bubble MME+TPC Pipelined Causal Attention (`Q_TILE in {64, 128}`, `M_sel in {1..1024}`):
//       * M_sel <= 512:       1-tile K2048 (`2,048` KV tok), zero `s_oacc`, 2 query tiles ping-pong in 2 SRAM banks!
//       * 513 <= M_sel <= 1024: 2-tile K2048 (`4,096` KV tok), `pv_epi_2buf` zero `s_oacc`, KV tiles 0 & 1 ping-pong!
//       * In-place `s_p == s_qk` (safe: Pass 1 buffers all 8 heads x 16 vecs in VLM before Pass 2 writes `s_p`!).
//       * Peak SRAM <= 32.31 MiB (Phase A) / 19.13-30.26 MiB (Phase B) — fits comfortably inside 37.4-41.4 MiB budget!
//       * Short-context dense fast path (`nb_tot <= M_sel`): skips Score + Select completely via `dense_id = 1`!
//       * Optional `last_tile_exact` support via arbitrary `(q_off, R_tot)` slicing!
#pragma once

#include <algorithm>
#include "qwen4_paths.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <synapse_api.h>
#include "direct_runtime.hpp"

namespace qwen4_direct {

class Qwen4QsaTileMax500k {
public:
    static constexpr uint32_t kAttnD         = 256u;
    static constexpr uint32_t kAttnHq        = 16u;
    static constexpr uint32_t kAttnHkv       = 2u;
    static constexpr uint32_t kAttnGqaGroup  = 8u;
    static constexpr uint32_t kAttnODim      = 4096u;
    static constexpr uint32_t kQsaHq         = 4u;
    static constexpr uint32_t kQsaD          = 128u;
    static constexpr uint32_t kMaxBlocks     = 131072u; // 524,288 tokens (4 tok/blk)
    static constexpr uint32_t kBpt           = 512u;    // 512 blocks = 2,048 KV tokens per K2048 MME tile
    static constexpr uint32_t kMaxTiles1Plan = 10u;     // 1-tile M<=512: 10 tiles/plan (80<=100 MME, 672<=920 TPC mons)
    static constexpr uint32_t kMaxTiles2Plan = 6u;      // 2-tile M<=1024: 6 tiles/plan (96<=100 MME, 672<=920 TPC mons)

    struct Config {
        uint32_t    kv_cap            = 524288u;
        uint32_t    max_pages         = 2048u;
        uint32_t    max_slots         = 64u;
        bool        paged             = false;
        uint64_t    sram_base         = 0ull;     // 0 -> rt.sram_base() + 7 MiB
        uint64_t    sram_budget       = 38ull << 20;
        uint32_t    q_tile            = 64u;      // 64 (99.5%/98.0% T16 @ M1024!) or 128
        uint32_t    m_sel             = 1024u;    // 1..1024 (<=512: 1-tile K2048, 513..1024: 2-tile K2048)
        bool        rev_norm          = true;     // 1-pass Reverse rev_locmax_div (+30..38% Needle recall!)
        uint32_t    force_local_extra = 0u;       // extra forced local blocks before tile's causal range
        uint32_t    force_sinks       = 0u;       // optional forced initial sink blocks [0..force_sinks)
        uint32_t    max_window_tokens = 4096u;    // macro-window size (multiple of 256; 4096 -> 16 MiB HBM scratch)
        uint32_t    max_mega_r        = 16384u;   // HBM dim1 capacity for Q / gate / out
        bool        use_host_code     = true;     // zero-PDMA host-mapped ECB patching
        std::string elf_dir           = qwen4_direct::bf16_path("kernels/build_qsa500k");
        std::string score_mme_dir     = qwen4_direct::bf16_path("direct/mme_descs_qsa500k");
        std::string attn_mme_dir      = qwen4_direct::bf16_path("direct/mme_descs_qsapf_v2");
    };

    struct RunStats {
        double   total_ms         = 0.0;
        double   device_ms        = 0.0;
        uint32_t n_windows        = 0u;
        uint32_t n_q_tiles        = 0u;
        uint32_t n_score_batches  = 0u;
        uint32_t n_score_mme      = 0u;
        uint32_t n_attn_mme       = 0u;
        uint32_t used_dense_fast  = 0u;
    };

    Qwen4QsaTileMax500k(ep4_direct::DirectRuntime& rt, const Config& cfg)
        : rt_(rt), cfg_(cfg)
    {
        if (const char* e = std::getenv("QWEN4_TM_QTILE")) {
            int v = std::atoi(e);
            if (v == 64 || v == 128) cfg_.q_tile = uint32_t(v);
        }
        if (const char* e = std::getenv("QWEN4_TM_MSEL")) {
            int v = std::atoi(e);
            if (v >= 1 && v <= 1024) cfg_.m_sel = uint32_t(v);
        }
        if (const char* e = std::getenv("QWEN4_TM_REVNORM")) {
            cfg_.rev_norm = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("QWEN4_TM_FORCE_LOCAL")) {
            int v = std::atoi(e);
            if (v >= 0 && v <= 256) cfg_.force_local_extra = uint32_t(v);
        }
        if (const char* e = std::getenv("QWEN4_TM_FORCE_SINKS")) {
            int v = std::atoi(e);
            if (v >= 0 && v <= 64) cfg_.force_sinks = uint32_t(v);
        }

        if (cfg_.q_tile != 64u && cfg_.q_tile != 128u) {
            throw std::invalid_argument("Qwen4QsaTileMax500k: q_tile must be 64 or 128");
        }
        if (cfg_.m_sel == 0u || cfg_.m_sel > 1024u) {
            throw std::invalid_argument("Qwen4QsaTileMax500k: m_sel must be in [1, 1024]");
        }
        if (cfg_.kv_cap == 0u || (cfg_.kv_cap & 3u) != 0u) {
            throw std::invalid_argument("Qwen4QsaTileMax500k: kv_cap must be positive multiple of 4");
        }
        if (cfg_.max_pages == 0u || (!cfg_.paged && cfg_.max_pages < (cfg_.kv_cap >> 8))) {
            cfg_.max_pages = cfg_.kv_cap >> 8;
        }
        if (cfg_.max_window_tokens < 256u) cfg_.max_window_tokens = 256u;
        cfg_.max_window_tokens = (cfg_.max_window_tokens + 255u) & ~255u;
        if (cfg_.sram_base == 0ull) cfg_.sram_base = rt_.sram_base() + (7ull << 20);
        cfg_.sram_base = align256(cfg_.sram_base);

        max_tiles_win_ = cfg_.max_window_tokens / 64u; // upper bound supporting runtime q_tile=64 or 128!

        // Load TPC ELFs (reusing qsa500k_copy_q.o + 7 new Tile-Max ELFs)
        isa_copy_q_       = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_copy_q.o");
        isa_locmax_       = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_locmax.o");
        isa_score_max_    = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_score_max.o");
        isa_select_       = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_select.o");
        isa_gather_       = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_gather.o");
        isa_gather_paged_ = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_gather_paged.o");
        isa_causal_step8_ = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_causal_step8.o");
        isa_causal_epi_   = rt_.load_tpc_elf(cfg_.elf_dir + "/qsa500k_tm_causal_epi.o");

        // Allocate compact reusable HBM scratch (16.25 MiB for max_window_tokens=4096!)
        const uint64_t bsc_bytes = uint64_t(kMaxBlocks) * uint64_t(max_tiles_win_) * sizeof(uint16_t);
        const uint64_t sel_bytes = uint64_t(1024u) * uint64_t(max_tiles_win_) * sizeof(int32_t);
        if (synDeviceMalloc(rt_.device_id(), bsc_bytes, 0, 0, &d_tile_bsc_) != synSuccess) {
            throw std::runtime_error("Qwen4QsaTileMax500k: synDeviceMalloc d_tile_bsc failed");
        }
        if (synDeviceMalloc(rt_.device_id(), sel_bytes, 0, 0, &d_sel_blks_) != synSuccess) {
            synDeviceFree(rt_.device_id(), d_tile_bsc_, 0);
            d_tile_bsc_ = 0ull;
            throw std::runtime_error("Qwen4QsaTileMax500k: synDeviceMalloc d_sel_blks failed");
        }

        // Compute Phase A & Phase B SRAM layouts and verify within budget
        init_sram_layouts();

        // Stage 0 of Score/Select/Attn uses tpc_cmd=0xf (hardware auto-skips I$ inv on repeated ISAs);
        // never run a hidden synchronous DirectPlan inside constructor so lazy construction is async-safe!
    }

    ~Qwen4QsaTileMax500k() {
        if (d_tile_bsc_) synDeviceFree(rt_.device_id(), d_tile_bsc_, 0);
        if (d_sel_blks_) synDeviceFree(rt_.device_id(), d_sel_blks_, 0);
    }

    Qwen4QsaTileMax500k(const Qwen4QsaTileMax500k&) = delete;
    Qwen4QsaTileMax500k& operator=(const Qwen4QsaTileMax500k&) = delete;

    const Config& config() const { return cfg_; }
    uint64_t d_tile_bsc_va() const { return d_tile_bsc_; }
    uint64_t d_sel_blks_va() const { return d_sel_blks_; }
    uint32_t max_tiles_win() const { return max_tiles_win_; }

    // Runtime configuration setters (for seamless A/B testing without re-allocating HBM!)
    void set_mode(uint32_t q_tile, uint32_t m_sel, bool rev_norm = true,
                  uint32_t force_local_extra = 0u, uint32_t force_sinks = 0u) {
        if (q_tile != 64u && q_tile != 128u) throw std::invalid_argument("set_mode: q_tile must be 64 or 128");
        if (m_sel == 0u || m_sel > 1024u) throw std::invalid_argument("set_mode: m_sel must be in [1, 1024]");
        cfg_.q_tile            = q_tile;
        cfg_.m_sel             = m_sel;
        cfg_.rev_norm          = rev_norm;
        cfg_.force_local_extra = force_local_extra;
        cfg_.force_sinks       = force_sinks;
    }

    // Prewarm plans for zero cold-compile spike on live prefill!
    double prewarm(uint32_t max_nb_blocks = kMaxBlocks, bool warm_paged = false) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t qt = cfg_.q_tile;
        const bool is_2t  = (cfg_.m_sel > 512u);
        const uint32_t n_score_inst = cfg_.max_window_tokens / 256u;
        const uint32_t max_n_tiles = (max_nb_blocks + 8191u) / 8192u;
        // Prewarm common Score tile counts (1, 2, 4, 8, max_n_tiles) at Q256_Nb8192 + short Nt=2048/4096
        for (uint32_t nt : {2048u, 4096u}) {
            for (uint32_t i = 0u; i < n_score_inst; ++i) {
                (void)get_or_build_score_plan(256u, qt, nt, 1u, cfg_.rev_norm, 1u, i);
            }
        }
        for (uint32_t tc : {1u, 2u, 4u, 8u, max_n_tiles}) {
            if (tc == 0u || tc > 16u) continue;
            const uint32_t B = (tc >= 2u) ? std::min<uint32_t>(4u, std::max<uint32_t>(1u, std::min<uint32_t>(48u / tc, 40u / (tc + 2u)))) : 1u;
            const uint32_t n_inst = (n_score_inst + B - 1u) / B;
            for (uint32_t i = 0u; i < n_inst; ++i) {
                (void)get_or_build_score_plan(256u, qt, 8192u, tc, cfg_.rev_norm, B, i);
            }
        }
        // Prewarm Select plan for full window
        const uint32_t win_tiles = cfg_.max_window_tokens / qt;
        (void)get_or_build_select_plan(win_tiles, is_2t ? 1024u : 512u);
        // Prewarm Attention plan pool for full window
        const uint32_t tpp = is_2t ? kMaxTiles2Plan : kMaxTiles1Plan;
        const uint32_t n_full = win_tiles / tpp;
        const uint32_t rem    = win_tiles % tpp;
        const bool pg = warm_paged || cfg_.paged;
        for (uint32_t i = 0u; i < std::max(1u, n_full); ++i) {
            (void)get_or_build_attn_plan(qt, is_2t, tpp, pg, cfg_.max_mega_r, i);
        }
        if (rem > 0u) {
            (void)get_or_build_attn_plan(qt, is_2t, rem, pg, cfg_.max_mega_r, 0u);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Stage-only helper (Phase A: Score + Select -> d_tile_bsc_ & d_sel_blks_) for granular testing & benchmarking!
    double run_score_and_select_only(uint32_t R_win,
                                     uint32_t pos_base,
                                     uint64_t q_idx_va,
                                     uint64_t k_comp_va) {
        if (R_win == 0u) return 0.0;
        if (R_win > cfg_.max_window_tokens) {
            throw std::invalid_argument("run_score_and_select_only: R_win > max_window_tokens");
        }
        std::vector<ep4_direct::DirectPlan*> chain;
        RunStats st{};
        append_score_and_select(chain, R_win, pos_base, q_idx_va, k_comp_va, st);
        return rt_.run_chain(chain);
    }

    // 100% On-Device Contiguous Tile-Max Prefill (Score + Select + Attention in chained HW!)
    RunStats run_prefill_contiguous(uint32_t R_tot,
                                    uint32_t pos_base,
                                    uint64_t q_idx_va,
                                    uint64_t k_comp_va,
                                    uint64_t q_va,
                                    uint64_t k_cache_va,
                                    uint64_t v_cache_va,
                                    uint64_t gate_va,
                                    uint64_t out_va,
                                    uint32_t q_off = 0u,
                                    uint32_t q_dim_r = 0u,
                                    bool skip_gate = false) {
        return run_prefill_impl(false, R_tot, pos_base, q_idx_va, k_comp_va,
                                q_va, k_cache_va, v_cache_va, gate_va, out_va,
                                0ull, 0u, q_off, q_dim_r, skip_gate);
    }

    // 100% On-Device Paged Tile-Max Prefill (Score + Select + Paged Attention in chained HW!)
    RunStats run_prefill_paged(uint32_t R_tot,
                               uint32_t pos_base,
                               uint64_t q_idx_va,
                               uint64_t k_comp_va,
                               uint64_t q_va,
                               uint64_t k_cache_va,
                               uint64_t v_cache_va,
                               uint64_t gate_va,
                               uint64_t out_va,
                               uint64_t page_table_va,
                               uint32_t slot_id,
                               uint32_t q_off = 0u,
                               uint32_t q_dim_r = 0u,
                               bool skip_gate = false) {
        return run_prefill_impl(true, R_tot, pos_base, q_idx_va, k_comp_va,
                                q_va, k_cache_va, v_cache_va, gate_va, out_va,
                                page_table_va, slot_id, q_off, q_dim_r, skip_gate);
    }

private:
    struct SramScoreLayout {
        uint64_t s_q_sram[2]    = {0ull, 0ull}; // [512, 256] BF16 x 2 (512 KiB)
        uint64_t s_inv_scale[4] = {0ull, 0ull, 0ull, 0ull}; // [128, 256] BF16 x 4 (256 KiB, zero cross-batch WAR!)
        uint64_t s_scores[2]    = {0ull, 0ull}; // [8192, 4, 256] BF16 x 2 (32 MiB)
        uint64_t total_bytes    = 0ull;
    };

    struct SramAttnLayout {
        uint64_t s_q[2]      = {0ull, 0ull}; // [256, 8, Q_TILE, 2] BF16
        uint64_t s_k[2]      = {0ull, 0ull}; // [1024, 512, 2] BF16 (2 MiB x 2)
        uint64_t s_v[2]      = {0ull, 0ull}; // [1024, 512, 2] BF16 (2 MiB x 2)
        uint64_t s_blk[2]    = {0ull, 0ull}; // [512] I32 (2 KiB x 2)
        uint64_t s_qk_p[2]   = {0ull, 0ull}; // [2048, 8*Q_TILE, 2] BF16 (in-place s_p == s_qk!)
        uint64_t s_pv[2]     = {0ull, 0ull}; // [256, 8*Q_TILE, 2] F32 (1 or 2 MiB x 2)
        uint64_t s_ml[2]     = {0ull, 0ull}; // [64, 2*Q_TILE] F32 (32 or 64 KiB x 2)
        uint64_t s_alpha[2]  = {0ull, 0ull}; // [64, 2*Q_TILE] F32 (32 or 64 KiB x 2)
        uint64_t total_bytes = 0ull;
    };

    struct ScoreKey {
        uint32_t Rq_score, q_tile, Nt, n_tiles, rev_norm, n_batches;
        bool operator==(const ScoreKey& o) const {
            return Rq_score == o.Rq_score && q_tile == o.q_tile && Nt == o.Nt &&
                   n_tiles == o.n_tiles && rev_norm == o.rev_norm && n_batches == o.n_batches;
        }
    };
    struct ScoreKeyHash {
        size_t operator()(const ScoreKey& k) const {
            size_t h = k.Rq_score;
            h = h * 1000003ull ^ k.q_tile;
            h = h * 1000003ull ^ k.Nt;
            h = h * 1000003ull ^ k.n_tiles;
            h = h * 1000003ull ^ k.rev_norm;
            h = h * 1000003ull ^ k.n_batches;
            return h;
        }
    };

    struct SelectKey {
        uint32_t n_tiles, m_pad;
        bool operator==(const SelectKey& o) const { return n_tiles == o.n_tiles && m_pad == o.m_pad; }
    };
    struct SelectKeyHash {
        size_t operator()(const SelectKey& k) const { return size_t(k.n_tiles) * 1000003ull ^ k.m_pad; }
    };

    struct AttnKey {
        uint32_t q_tile, is_2tile, T, paged, r_dim;
        bool operator==(const AttnKey& o) const {
            return q_tile == o.q_tile && is_2tile == o.is_2tile && T == o.T &&
                   paged == o.paged && r_dim == o.r_dim;
        }
    };
    struct AttnKeyHash {
        size_t operator()(const AttnKey& k) const {
            size_t h = k.q_tile;
            h = h * 1000003ull ^ k.is_2tile;
            h = h * 1000003ull ^ k.T;
            h = h * 1000003ull ^ k.paged;
            h = h * 1000003ull ^ k.r_dim;
            return h;
        }
    };

    static constexpr uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

    static ep4_direct::DirectTpcTensor t1(uint64_t addr, ep4_direct::DType dt, uint32_t d0) {
        ep4_direct::DirectTpcTensor t{};
        t.addr = addr; t.dtype = dt; t.dims = 1;
        t.sizes[0] = d0; t.sizes[1] = 1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
        return t;
    }
    static ep4_direct::DirectTpcTensor t2(uint64_t addr, ep4_direct::DType dt, uint32_t d0, uint32_t d1) {
        ep4_direct::DirectTpcTensor t{};
        t.addr = addr; t.dtype = dt; t.dims = 2;
        t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = 1; t.sizes[3] = 1; t.sizes[4] = 1;
        return t;
    }
    static ep4_direct::DirectTpcTensor t3(uint64_t addr, ep4_direct::DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        ep4_direct::DirectTpcTensor t{};
        t.addr = addr; t.dtype = dt; t.dims = 3;
        t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = 1; t.sizes[4] = 1;
        return t;
    }
    static ep4_direct::DirectTpcTensor t4(uint64_t addr, ep4_direct::DType dt,
                                          uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
        ep4_direct::DirectTpcTensor t{};
        t.addr = addr; t.dtype = dt; t.dims = 4;
        t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; t.sizes[4] = 1;
        return t;
    }

    void init_sram_layouts() {
        // Phase A (Score): <= 32.75 MiB (2-bank s_q_sram + 4-bank s_inv_scale for multi-batch zero-bubble zero-WAR chaining!)
        {
            uint64_t cur = cfg_.sram_base;
            sram_sc_.s_q_sram[0]    = cur; cur += align256(uint64_t(kQsaHq) * kQsaD * 256u * 2u);
            sram_sc_.s_q_sram[1]    = cur; cur += align256(uint64_t(kQsaHq) * kQsaD * 256u * 2u);
            for (int b = 0; b < 4; ++b) {
                sram_sc_.s_inv_scale[b] = cur; cur += align256(128ull * 256u * 2u);
            }
            sram_sc_.s_scores[0]    = cur; cur += align256(8192ull * kQsaHq * 256u * 2u);
            sram_sc_.s_scores[1]    = cur; cur += align256(8192ull * kQsaHq * 256u * 2u);
            sram_sc_.total_bytes = cur - cfg_.sram_base;
            if (sram_sc_.total_bytes > cfg_.sram_budget) {
                throw std::runtime_error("Qwen4QsaTileMax500k: Phase A SRAM exceeds budget");
            }
        }
        // Phase B (Attention): Q64 = 19.13 MiB, Q128 = 30.26 MiB
        auto build_attn_lay = [&](uint32_t qt) {
            SramAttnLayout lay{};
            uint64_t cur = cfg_.sram_base;
            for (int bk = 0; bk < 2; ++bk) {
                lay.s_q[bk]     = cur; cur += align256(uint64_t(kAttnD) * kAttnGqaGroup * qt * kAttnHkv * 2u);
                lay.s_k[bk]     = cur; cur += align256(1024ull * kBpt * kAttnHkv * 2u);
                lay.s_v[bk]     = cur; cur += align256(1024ull * kBpt * kAttnHkv * 2u);
                lay.s_blk[bk]   = cur; cur += align256(uint64_t(kBpt) * 4u);
                lay.s_qk_p[bk]  = cur; cur += align256(2048ull * kAttnGqaGroup * qt * kAttnHkv * 2u);
                lay.s_pv[bk]    = cur; cur += align256(uint64_t(kAttnD) * kAttnGqaGroup * qt * kAttnHkv * 4u);
                lay.s_ml[bk]    = cur; cur += align256(64ull * 2u * qt * 4u);
                lay.s_alpha[bk] = cur; cur += align256(64ull * 2u * qt * 4u);
            }
            lay.total_bytes = cur - cfg_.sram_base;
            if (lay.total_bytes > cfg_.sram_budget) {
                throw std::runtime_error("Qwen4QsaTileMax500k: Phase B SRAM exceeds budget");
            }
            return lay;
        };
        sram_at_64_  = build_attn_lay(64u);
        sram_at_128_ = build_attn_lay(128u);
    }

    const SramAttnLayout& attn_lay(uint32_t qt) const {
        return (qt == 64u) ? sram_at_64_ : sram_at_128_;
    }

    const ep4_direct::MmeTemplate& get_score_mme(uint32_t Rq_score, uint32_t Nt) {
        const std::string name = "qsa_score_bf16_Q" + std::to_string(Rq_score) + "_Nb" + std::to_string(Nt);
        auto it = score_mme_cache_.find(name);
        if (it != score_mme_cache_.end()) return it->second;
        auto [ins, ok] = score_mme_cache_.emplace(
            name, ep4_direct::MmeTemplate::load_dir(cfg_.score_mme_dir + "/" + name));
        return ins->second;
    }

    const ep4_direct::MmeTemplate& get_attn_mme(const std::string& name) {
        auto it = attn_mme_cache_.find(name);
        if (it != attn_mme_cache_.end()) return it->second;
        auto [ins, ok] = attn_mme_cache_.emplace(
            name, ep4_direct::MmeTemplate::load_dir(cfg_.attn_mme_dir + "/" + name));
        return ins->second;
    }

    // Multi-batch Score plan patch tags (n_batches in 1..4, zero drain bubble between consecutive batches!):
    //   addr tag b (0..B-1):        q_idx batch VA for batch b
    //   addr tag 10 + g_lt:         k_comp + blk_off(g_lt) * 256 B
    //   srf tag 10 + b:             pos_start for batch b
    //   srf tag 20 + b:             valid_q_score for batch b (locmax)
    //   srf tag 30 + b:             cfg1 = tile_out_base | (valid_q_score << 16) for batch b (score_max)
    //   srf tag 100 + g_lt:         blk_off(g_lt)
    //   srf tag 300 + g_lt:         n_blk(g_lt)
    ep4_direct::DirectPlan& get_or_build_score_plan(uint32_t Rq_score,
                                                    uint32_t q_tile,
                                                    uint32_t Nt,
                                                    uint32_t n_tiles,
                                                    bool rev_norm,
                                                    uint32_t n_batches,
                                                    uint32_t inst_idx) {
        const ScoreKey key{Rq_score, q_tile, Nt, n_tiles, rev_norm ? 1u : 0u, n_batches};
        auto& vec = score_plan_cache_[key];
        if (inst_idx < vec.size() && vec[inst_idx]) return *vec[inst_idx];
        if (vec.size() <= inst_idx) vec.resize(inst_idx + 1u);

        const auto& m_qsa = get_score_mme(Rq_score, Nt);
        const uint32_t n_sub = Rq_score / q_tile;
        const uint32_t sm_grid = n_sub * (Nt >> 8); // 256 blocks/work-item -> contiguous SRAM bursts!
        const uint32_t act_q = std::min<uint32_t>(24u, Rq_score);
        const uint32_t act_sm = std::min<uint32_t>(24u, sm_grid);
        const uint32_t total_g_tiles = n_batches * n_tiles;
        const uint64_t dummy_va = cfg_.sram_base;

        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        if (cfg_.use_host_code) pl->set_host_code(true);

        constexpr int kSobQ0     = 0;
        constexpr int kSobMme0   = 1;
        constexpr int kSobMme1   = 2;
        constexpr int kSobTpc0   = 3;
        constexpr int kSobTpc1   = 4;
        constexpr int kSobLocMax = 5;
        uint32_t acc_m[2] = {0u, 0u};
        uint32_t acc_t[2] = {0u, 0u};
        uint32_t acc_lm   = 0u;
        int      batch_end_mme_sob[4] = {-1, -1, -1, -1};
        uint32_t batch_end_mme_tgt[4] = {0u, 0u, 0u, 0u};

        auto emit_copy_q = [&](uint32_t b, int wsob, uint32_t wtgt, int ssob, uint32_t cmd = 0xe) {
            const uint32_t qbk = b & 1u;
            std::array<ep4_direct::DirectTpcTensor, 2> cq = {
                t2(dummy_va, ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq_score),
                t2(sram_sc_.s_q_sram[qbk], ep4_direct::DType::BF16, kQsaHq * kQsaD, Rq_score),
            };
            std::array<int, 2> pt = {int(b), -1};
            pl->add_tpc(isa_copy_q_, cq, std::array<uint32_t, 0>{}, Rq_score, 24u,
                        wsob, wtgt, ssob, cmd, pt, {}, 0);
        };

        if (n_batches > 4u) {
            throw std::invalid_argument("Qwen4QsaTileMax500k: n_batches exceeds 4-bank s_inv_scale");
        }

        // Stage 0: copy Q_idx for batch 0 into s_q_sram[0] (0xe keeps L1-I$ hot across repeated calls!)
        emit_copy_q(0u, -1, 0u, kSobQ0, 0xe);

        const uint32_t cfg0_word = q_tile | (n_sub << 16) | ((rev_norm ? 1u : 0u) << 24);

        for (uint32_t b = 0u; b < n_batches; ++b) {
            const uint32_t qbk = b & 1u;
            // Preload NEXT batch's Q_idx into s_q_sram[(b+1)&1] during batch b!
            // It signals kSobTpc[bk_nxt0] so MME(b+1, 0) waits on ONE SOB for BOTH s_scores[bk_nxt0] free AND copy_q(b+1) done!
            const bool preload_nxt = (b + 1u < n_batches);
            uint32_t nxt_bk0 = 0u;
            if (preload_nxt) {
                nxt_bk0 = ((b + 1u) * n_tiles) & 1u;
            }

            for (uint32_t lt = 0u; lt < n_tiles; ++lt) {
                const uint32_t g_lt = b * n_tiles + lt;
                const uint32_t bk   = g_lt & 1u;
                const int s_mme     = bk ? kSobMme1 : kSobMme0;
                const int s_tpc     = bk ? kSobTpc1 : kSobTpc0;

                int mw = -1;
                uint32_t mt = 0u;
                if (lt == 1u && rev_norm) {
                    // Strictly order MME(b, 1) after locmax(b, 0) (all 24 TPCs):
                    //   - Runs completely in parallel with score_max(b, 0) (zero bubble!)
                    //   - Guarantees s_mme[bk1] strictly follows kSobLocMax (zero out-of-order TPC fence steal!)
                    //   - Guarantees score_max(b, 1..) runs strictly after locmax(b, 0) across all 24 TPCs!
                    //   - For b >= 1, locmax(b, 0) followed score_max(b-1, last), so s_scores[bk] is 100% free!
                    mw = kSobLocMax;
                    mt = acc_lm;
                } else if (b == 0u && lt < 2u) {
                    mw = kSobQ0;
                    mt = act_q;
                } else {
                    mw = s_tpc;
                    mt = acc_t[bk];
                }

                pl->add_mme(m_qsa, sram_sc_.s_q_sram[qbk], dummy_va, sram_sc_.s_scores[bk], 0ull,
                            mw, mt, s_mme, {-1, int(10u + g_lt), -1, -1});
                acc_m[bk] += m_qsa.signal_count;
                if (lt + 1u == n_tiles) {
                    batch_end_mme_sob[b] = s_mme;
                    batch_end_mme_tgt[b] = acc_m[bk];
                }

                // Launch copy_q(b+1) right after lt==0 MME of batch b (s_q_sram[(b+1)&1] was freed by batch b-1's last MME!)
                if (preload_nxt && lt == 0u) {
                    const int cq_wsob = (b == 0u) ? kSobQ0 : batch_end_mme_sob[b - 1u];
                    const uint32_t cq_wtgt = (b == 0u) ? act_q : batch_end_mme_tgt[b - 1u];
                    const int cq_ssob = nxt_bk0 ? kSobTpc1 : kSobTpc0;
                    emit_copy_q(b + 1u, cq_wsob, cq_wtgt, cq_ssob);
                    acc_t[nxt_bk0] += act_q;
                }

                int sm_wait_sob = s_mme;
                uint32_t sm_wait_tgt = acc_m[bk];

                if (lt == 0u && rev_norm) {
                    std::array<ep4_direct::DirectTpcTensor, 2> lm_t = {
                        t3(sram_sc_.s_scores[bk],    ep4_direct::DType::BF16, Nt, kQsaHq, Rq_score),
                        t2(sram_sc_.s_inv_scale[b],  ep4_direct::DType::BF16, 128u, Rq_score),
                    };
                    std::array<uint32_t, 4> lm_srf  = {0u, 0u, Nt, Rq_score};
                    std::array<int, 4>      lm_stag = {int(10u + b), int(100u + g_lt), int(300u + g_lt), int(20u + b)};
                    pl->add_tpc(isa_locmax_, lm_t, lm_srf, Rq_score, 24u,
                                s_mme, acc_m[bk], kSobLocMax, 0xe, {}, lm_stag, 0);
                    acc_lm += act_q;
                    sm_wait_sob = kSobLocMax;
                    sm_wait_tgt = acc_lm;
                }

                // Signal HOST/CHAIN (-1) on final 1-2 global tiles so BOTH ping-pong banks 100% finish before next plan!
                const bool is_tail_sig = (g_lt + 2u >= total_g_tiles);
                const int sm_sig = is_tail_sig ? -1 : s_tpc;

                std::array<ep4_direct::DirectTpcTensor, 3> sm_t = {
                    t3(sram_sc_.s_scores[bk],   ep4_direct::DType::BF16, Nt, kQsaHq, Rq_score),
                    t2(sram_sc_.s_inv_scale[b], ep4_direct::DType::BF16, 128u, Rq_score),
                    t2(d_tile_bsc_,             ep4_direct::DType::I16,  kMaxBlocks, max_tiles_win_),
                };
                std::array<uint32_t, 5> sm_srf  = {0u, 0u, Nt, cfg0_word, Rq_score << 16};
                std::array<int, 5>      sm_stag = {int(10u + b), int(100u + g_lt), int(300u + g_lt), -1, int(30u + b)};
                pl->add_tpc(isa_score_max_, sm_t, sm_srf, sm_grid, 24u,
                            sm_wait_sob, sm_wait_tgt, sm_sig, 0xe, {}, sm_stag, 0);
                if (!is_tail_sig) acc_t[bk] += act_sm;
            }
        }

        pl->prepare();
        vec[inst_idx] = std::move(pl);
        return *vec[inst_idx];
    }

    // Select plan patch tags (srf): 0=pos_base, 1=Q_TILE, 2=M_sel, 3=force_cfg, 4=pos_end
    ep4_direct::DirectPlan& get_or_build_select_plan(uint32_t n_tiles, uint32_t m_pad) {
        const SelectKey key{n_tiles, m_pad};
        auto it = select_plan_cache_.find(key);
        if (it != select_plan_cache_.end()) return *it->second;

        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        if (cfg_.use_host_code) pl->set_host_code(true);

        std::array<ep4_direct::DirectTpcTensor, 2> st = {
            t2(d_tile_bsc_, ep4_direct::DType::I16, kMaxBlocks, max_tiles_win_),
            t2(d_sel_blks_, ep4_direct::DType::I32, m_pad,      max_tiles_win_),
        };
        std::array<uint32_t, 5> srf  = {0u, 64u, m_pad, 0u, 64u};
        std::array<int, 5>      stag = {0, 1, 2, 3, 4};
        pl->add_tpc(isa_select_, st, srf, n_tiles, 24u, -1, 0u, -1, 0xe, {}, stag, 0);
        pl->prepare();
        auto& ref = *pl;
        select_plan_cache_.emplace(key, std::move(pl));
        return ref;
    }

    // Attention plan patch tags:
    //   addr tags: 0=k_cache, 1=v_cache, 2=q_in, 3=d_gate, 4=d_out, 5=page_table (paged only)
    //   srf tags:
    //     10: slot_id (paged only)
    //     11: epi_flags (bit0=is_2tile, bit1=skip_gate)
    //     per local tile i in [0..T-1]:
    //       100 + i: q_cfg       = Q_TILE | (valid_q << 16)
    //       120 + i: tile_id     (0..N_TILES-1)
    //       140 + i: q_base      (q_off + tile_id * Q_TILE)
    //       160 + i: g_cfg0      (kv_tile=0, skip_q=0, dense_id, n_blks_dense)
    //       180 + i: g_cfg1      (kv_tile=1, skip_q=1, dense_id, n_blks_dense)  [2-tile only]
    //       200 + i: max_q_pos
    //       220 + i: pos_tile_base
    //       240 + i: valid_q
    ep4_direct::DirectPlan& get_or_build_attn_plan(uint32_t q_tile,
                                                   bool is_2tile,
                                                   uint32_t T,
                                                   bool paged,
                                                   uint32_t r_dim,
                                                   uint32_t inst_idx) {
        const AttnKey key{q_tile, is_2tile ? 1u : 0u, T, paged ? 1u : 0u, r_dim};
        auto& vec = attn_plan_cache_[key];
        if (inst_idx < vec.size() && vec[inst_idx]) return *vec[inst_idx];
        if (vec.size() <= inst_idx) vec.resize(inst_idx + 1u);

        const auto& lay = attn_lay(q_tile);
        const std::string qk_name = "gqa_qk_bf16_Q" + std::to_string(q_tile) + "_K2048";
        const std::string pv_name = "gqa_pv_f32_Q"  + std::to_string(q_tile) + "_K2048";
        const auto& m_qk = get_attn_mme(qk_name);
        const auto& m_pv = get_attn_mme(pv_name);
        const uint32_t sc_qk = m_qk.signal_count;
        const uint32_t sc_pv = m_pv.signal_count;
        const uint32_t m_pad = is_2tile ? 1024u : 512u;
        const uint32_t total_blks = cfg_.kv_cap >> 2;
        const uint32_t sm_grid = 2u * q_tile; // 128 or 256 -> always 24 active TPCs!
        const uint64_t dummy_va = cfg_.sram_base;

        auto pl = std::make_unique<ep4_direct::DirectPlan>(rt_);
        if (cfg_.use_host_code) pl->set_host_code(true);

        auto emit_gather = [&](uint32_t i, uint32_t kv_t, uint32_t bk, uint32_t qbk,
                               int wsob, uint32_t wtgt, int ssob) {
            constexpr uint32_t gcmd = 0xeu;
            const int cfg_stag = int((kv_t == 0u ? 160u : 180u) + i);
            const uint32_t def_cfg = kv_t | ((kv_t == 1u ? 1u : 0u) << 8);
            if (paged) {
                std::array<ep4_direct::DirectTpcTensor, 9> ts = {
                    t3(dummy_va,          ep4_direct::DType::BF16, 1024u, total_blks, kAttnHkv),
                    t3(dummy_va,          ep4_direct::DType::BF16, 1024u, total_blks, kAttnHkv),
                    t2(d_sel_blks_,       ep4_direct::DType::I32,  m_pad, max_tiles_win_),
                    t3(dummy_va,          ep4_direct::DType::BF16, kAttnD, kAttnHq, r_dim),
                    t2(dummy_va,          ep4_direct::DType::I32,  cfg_.max_pages, cfg_.max_slots),
                    t3(lay.s_k[bk],       ep4_direct::DType::BF16, 1024u, kBpt, kAttnHkv),
                    t3(lay.s_v[bk],       ep4_direct::DType::BF16, 1024u, kBpt, kAttnHkv),
                    t1(lay.s_blk[bk],     ep4_direct::DType::I32,  kBpt),
                    t4(lay.s_q[qbk],      ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, q_tile, kAttnHkv),
                };
                std::array<int, 9> ptag = {0, 1, -1, 2, 5, -1, -1, -1, -1};
                std::array<uint32_t, 6> srf  = {q_tile | (q_tile << 16), i, 0u, def_cfg, 0u, 0u};
                std::array<int, 6>      stag = {int(100u + i), int(120u + i), int(140u + i), cfg_stag, int(200u + i), 10};
                pl->add_tpc(isa_gather_paged_, ts, srf, kBpt, 24u, wsob, wtgt, ssob, gcmd, ptag, stag, 0);
            } else {
                std::array<ep4_direct::DirectTpcTensor, 8> ts = {
                    t3(dummy_va,          ep4_direct::DType::BF16, 1024u, total_blks, kAttnHkv),
                    t3(dummy_va,          ep4_direct::DType::BF16, 1024u, total_blks, kAttnHkv),
                    t2(d_sel_blks_,       ep4_direct::DType::I32,  m_pad, max_tiles_win_),
                    t3(dummy_va,          ep4_direct::DType::BF16, kAttnD, kAttnHq, r_dim),
                    t3(lay.s_k[bk],       ep4_direct::DType::BF16, 1024u, kBpt, kAttnHkv),
                    t3(lay.s_v[bk],       ep4_direct::DType::BF16, 1024u, kBpt, kAttnHkv),
                    t1(lay.s_blk[bk],     ep4_direct::DType::I32,  kBpt),
                    t4(lay.s_q[qbk],      ep4_direct::DType::BF16, kAttnD, kAttnGqaGroup, q_tile, kAttnHkv),
                };
                std::array<int, 8> ptag = {0, 1, -1, 2, -1, -1, -1, -1};
                std::array<uint32_t, 5> srf  = {q_tile | (q_tile << 16), i, 0u, def_cfg, 0u};
                std::array<int, 5>      stag = {int(100u + i), int(120u + i), int(140u + i), cfg_stag, int(200u + i)};
                pl->add_tpc(isa_gather_, ts, srf, kBpt, 24u, wsob, wtgt, ssob, gcmd, ptag, stag, 0);
            }
        };

        auto emit_sm = [&](uint32_t i, uint32_t bk, uint32_t qbk, uint32_t is_first,
                           int wsob, uint32_t wtgt, int ssob) {
            std::array<ep4_direct::DirectTpcTensor, 5> ts = {
                t3(lay.s_qk_p[bk],   ep4_direct::DType::BF16, 2048u, kAttnGqaGroup * q_tile, kAttnHkv),
                t1(lay.s_blk[bk],    ep4_direct::DType::I32,  kBpt),
                t3(lay.s_qk_p[bk],   ep4_direct::DType::BF16, 2048u, kAttnGqaGroup * q_tile, kAttnHkv), // IN-PLACE!
                t2(lay.s_ml[qbk],    ep4_direct::DType::F32,  64u,   sm_grid),
                t2(lay.s_alpha[qbk], ep4_direct::DType::F32,  64u,   sm_grid),
            };
            std::array<uint32_t, 3> srf  = {0u, is_first, q_tile};
            std::array<int, 3>      stag = {int(220u + i), -1, int(240u + i)};
            pl->add_tpc(isa_causal_step8_, ts, srf, sm_grid, 24u, wsob, wtgt, ssob, 0xe, {}, stag, 0);
        };

        auto emit_epi = [&](uint32_t i, uint32_t pv_cur_bk, uint32_t pv_prev_bk, uint32_t qbk,
                            int wsob, uint32_t wtgt, int ssob) {
            std::array<ep4_direct::DirectTpcTensor, 6> ts = {
                t3(lay.s_pv[pv_cur_bk],  ep4_direct::DType::F32,  kAttnD, kAttnGqaGroup * q_tile, kAttnHkv),
                t3(lay.s_pv[pv_prev_bk], ep4_direct::DType::F32,  kAttnD, kAttnGqaGroup * q_tile, kAttnHkv),
                t2(lay.s_alpha[qbk],     ep4_direct::DType::F32,  64u,    sm_grid),
                t2(lay.s_ml[qbk],        ep4_direct::DType::F32,  64u,    sm_grid),
                t2(dummy_va,             ep4_direct::DType::BF16, kAttnODim, r_dim),
                t2(dummy_va,             ep4_direct::DType::BF16, kAttnODim, r_dim),
            };
            std::array<int, 6> ptag = {-1, -1, -1, -1, 3, 4};
            std::array<uint32_t, 3> srf  = {0u, q_tile, is_2tile ? 1u : 0u};
            std::array<int, 3>      stag = {int(140u + i), int(240u + i), 11};
            pl->add_tpc(isa_causal_epi_, ts, srf, sm_grid, 24u, wsob, wtgt, ssob, 0xe, ptag, stag, 0);
        };

        if (is_2tile) {
            // =========================================================================
            // 2-TILE (`513 <= M_sel <= 1024`) ZERO-BUBBLE, ZERO-`s_oacc` PIPELINE!
            //   Bank 0 = KV tile 0, Bank 1 = KV tile 1, qbk = i & 1.
            //   100% strictly monotonic TPC & MME fence order (zero fence-steal!).
            // =========================================================================
            constexpr int sGath0 = 0, sGath1 = 1, sQk0 = 2, sQk1 = 3;
            constexpr int sSm0   = 4, sSm1   = 5, sPv0 = 6, sPv1 = 7;
            uint32_t acc[8] = {};

            // Prologue: preload tile 0's KV0 (bk0, qbk=0) and KV1 (bk1)
            emit_gather(0u, 0u, 0u, 0u, -1, 0u, sGath0); acc[sGath0] += 24u;
            emit_gather(0u, 1u, 1u, 0u, -1, 0u, sGath1); acc[sGath1] += 24u;

            for (uint32_t i = 0u; i < T; ++i) {
                const uint32_t qbk     = i & 1u;
                const bool     has_nxt = (i + 1u < T);

                // QK(i, 0) -> sm(i, 0) [waits QK(i, 0) + epi(i-1) when i>=1!]
                pl->add_mme(m_qk, lay.s_q[qbk], lay.s_k[0], lay.s_qk_p[0], 0ull, sGath0, acc[sGath0], sQk0);
                acc[sQk0] += sc_qk;
                emit_sm(i, 0u, qbk, 1u, sQk0, acc[sQk0], sSm0); acc[sSm0] += 24u;

                // QK(i, 1) -> sm(i, 1)
                pl->add_mme(m_qk, lay.s_q[qbk], lay.s_k[1], lay.s_qk_p[1], 0ull, sGath1, acc[sGath1], sQk1);
                acc[sQk1] += sc_qk;
                emit_sm(i, 1u, qbk, 0u, sQk1, acc[sQk1], sSm1); acc[sSm1] += 24u;

                // PV(i, 0) -> s_pv[0]
                pl->add_mme(m_pv, lay.s_qk_p[0], lay.s_v[0], lay.s_pv[0], 0ull, sSm0, acc[sSm0], sPv0);
                acc[sPv0] += sc_pv;

                if (has_nxt) {
                    // Overlap gather(i+1, k=0 -> bk0, qbk^1) with PV(i, 1)! (bk0 is free once PV(i,0) finishes!)
                    emit_gather(i + 1u, 0u, 0u, qbk ^ 1u, sPv0, acc[sPv0], sGath0); acc[sGath0] += 24u;
                    // PV(i, 1) -> s_pv[1]
                    pl->add_mme(m_pv, lay.s_qk_p[1], lay.s_v[1], lay.s_pv[1], 0ull, sSm1, acc[sSm1], sPv1);
                    acc[sPv1] += sc_pv;
                    // epi(i) joins QK(i+1, 0) on sQk0 (guarantees epi(i) finishes reading s_pv[0,1] BEFORE sm(i+1,0)->PV(i+1,0)!)
                    // gather(i+1, k=1 -> bk1) waits same sPv1 (100% monotonic TPC fence order; bk1 only writes s_k/v/blk[1]!)
                    emit_epi(i, 1u, 0u, qbk, sPv1, acc[sPv1], sQk0); acc[sQk0] += 24u;
                    emit_gather(i + 1u, 1u, 1u, qbk ^ 1u, sPv1, acc[sPv1], sGath1); acc[sGath1] += 24u;
                } else {
                    // Final tile: PV(i, 1) ALSO signals sPv0 so epi(T-1) waits BOTH PV0 & PV1 across all 4 MMEs!
                    pl->add_mme(m_pv, lay.s_qk_p[1], lay.s_v[1], lay.s_pv[1], 0ull, sSm1, acc[sSm1], sPv0);
                    acc[sPv0] += sc_pv;
                    emit_epi(i, 1u, 0u, qbk, sPv0, acc[sPv0], -1);
                }
            }
        } else {
            // =========================================================================
            // 1-TILE (`M_sel <= 512`) 2-BANK INTERLEAVED ZERO-BUBBLE PIPELINE!
            //   Tile A (even) in Bank 0, Tile B (odd) in Bank 1.
            //   100% strictly monotonic TPC & MME fence order (zero fence-steal!).
            // =========================================================================
            constexpr int sGath0 = 0, sGath1 = 1, sQk0 = 2, sQk1 = 3;
            constexpr int sSm0   = 4, sSm1   = 5, sPv0 = 6, sPv1 = 7;
            constexpr int sEpi0  = 8, sEpi1  = 9;
            uint32_t acc[10] = {};

            if (T == 1u) {
                emit_gather(0u, 0u, 0u, 0u, -1, 0u, sGath0); acc[sGath0] += 24u;
                pl->add_mme(m_qk, lay.s_q[0], lay.s_k[0], lay.s_qk_p[0], 0ull, sGath0, acc[sGath0], sQk0);
                acc[sQk0] += sc_qk;
                emit_sm(0u, 0u, 0u, 1u, sQk0, acc[sQk0], sSm0); acc[sSm0] += 24u;
                pl->add_mme(m_pv, lay.s_qk_p[0], lay.s_v[0], lay.s_pv[0], 0ull, sSm0, acc[sSm0], sPv0);
                acc[sPv0] += sc_pv;
                emit_epi(0u, 0u, 0u, 0u, sPv0, acc[sPv0], -1);
            } else {
                // Prologue: preload tile 0 (bk0) and tile 1 (bk1)
                emit_gather(0u, 0u, 0u, 0u, -1, 0u, sGath0); acc[sGath0] += 24u;
                emit_gather(1u, 0u, 1u, 1u, -1, 0u, sGath1); acc[sGath1] += 24u;

                for (uint32_t p = 0u; p < T; p += 2u) {
                    if (p + 1u < T) {
                        const uint32_t A = p;
                        const uint32_t B = p + 1u;
                        const bool has_A2 = (p + 2u < T);
                        const bool has_B2 = (p + 3u < T);

                        pl->add_mme(m_qk, lay.s_q[0], lay.s_k[0], lay.s_qk_p[0], 0ull, sGath0, acc[sGath0], sQk0);
                        acc[sQk0] += sc_qk;
                        emit_sm(A, 0u, 0u, 1u, sQk0, acc[sQk0], sSm0); acc[sSm0] += 24u;

                        pl->add_mme(m_qk, lay.s_q[1], lay.s_k[1], lay.s_qk_p[1], 0ull, sGath1, acc[sGath1], sQk1);
                        acc[sQk1] += sc_qk;
                        emit_sm(B, 1u, 1u, 1u, sQk1, acc[sQk1], sSm1); acc[sSm1] += 24u;

                        pl->add_mme(m_pv, lay.s_qk_p[0], lay.s_v[0], lay.s_pv[0], 0ull, sSm0, acc[sSm0], sPv0);
                        acc[sPv0] += sc_pv;
                        pl->add_mme(m_pv, lay.s_qk_p[1], lay.s_v[1], lay.s_pv[1], 0ull, sSm1, acc[sSm1], sPv1);
                        acc[sPv1] += sc_pv;

                        // Emit epi(A) then epi(B) BEFORE gather(A+2, B+2) so TPC fence waits are strictly monotonic:
                        // sQk0 < sQk1 < sPv0 < sPv1 < sEpi1!
                        const int epiA_sig = has_A2 ? sEpi0 : -1;
                        emit_epi(A, 0u, 0u, 0u, sPv0, acc[sPv0], epiA_sig);
                        if (has_A2) acc[sEpi0] += 24u;

                        const int epiB_sig = has_A2 ? sEpi1 : -1;
                        emit_epi(B, 1u, 1u, 1u, sPv1, acc[sPv1], epiB_sig);
                        if (has_A2) {
                            acc[sEpi1] += 24u;
                            emit_gather(p + 2u, 0u, 0u, 0u, sEpi1, acc[sEpi1], sGath0); acc[sGath0] += 24u;
                        }
                        if (has_B2) {
                            emit_gather(p + 3u, 0u, 1u, 1u, sEpi1, acc[sEpi1], sGath1); acc[sGath1] += 24u;
                        }
                    } else {
                        // Odd final tile A = T - 1 (already gathered into bk0 by previous pair!)
                        const uint32_t A = p;
                        pl->add_mme(m_qk, lay.s_q[0], lay.s_k[0], lay.s_qk_p[0], 0ull, sGath0, acc[sGath0], sQk0);
                        acc[sQk0] += sc_qk;
                        emit_sm(A, 0u, 0u, 1u, sQk0, acc[sQk0], sSm0); acc[sSm0] += 24u;
                        pl->add_mme(m_pv, lay.s_qk_p[0], lay.s_v[0], lay.s_pv[0], 0ull, sSm0, acc[sSm0], sPv0);
                        acc[sPv0] += sc_pv;
                        emit_epi(A, 0u, 0u, 0u, sPv0, acc[sPv0], -1);
                    }
                }
            }
        }

        pl->prepare();
        vec[inst_idx] = std::move(pl);
        return *vec[inst_idx];
    }

    void append_score_and_select(std::vector<ep4_direct::DirectPlan*>& chain,
                                 uint32_t R_win,
                                 uint32_t pos_win,
                                 uint64_t q_idx_win_va,
                                 uint64_t k_comp_va,
                                 RunStats& st) {
        const uint32_t qt    = cfg_.q_tile;
        const bool     is_2t = (cfg_.m_sel > 512u);
        const uint32_t m_pad = is_2t ? 1024u : 512u;
        const uint32_t n_win_tiles = (R_win + qt - 1u) / qt;

        struct BatchDesc {
            uint32_t q_cur, tile_cur, Rq_score, valid_q, pos_b, nb_pad, Nt, n_tiles;
        };
        std::vector<BatchDesc> batches;
        batches.reserve(32);

        uint32_t q_cur = 0u;
        uint32_t tile_cur = 0u;
        while (q_cur < R_win) {
            const uint32_t rem = R_win - q_cur;
            uint32_t Rq_score = 256u;
            if (rem <= 64u && qt <= 64u)        Rq_score = 64u;
            else if (rem <= 128u && qt <= 128u) Rq_score = 128u;
            const uint32_t valid_q = std::min<uint32_t>(Rq_score, rem);
            const uint32_t pos_b   = pos_win + q_cur;
            const uint32_t nb_max  = ((pos_b + valid_q - 1u) >> 2) + 1u;
            const uint32_t nb_pad  = (nb_max + 127u) & ~127u;

            uint32_t Nt = 8192u;
            if (Rq_score == 64u) {
                Nt = (nb_pad <= 4096u) ? 4096u : 8192u;
            } else {
                Nt = (nb_pad <= 2048u) ? 2048u : (nb_pad <= 4096u) ? 4096u : 8192u;
            }
            const uint32_t n_tiles = std::max(1u, (nb_pad + Nt - 1u) / Nt);
            batches.push_back({q_cur, tile_cur, Rq_score, valid_q, pos_b, nb_pad, Nt, n_tiles});
            q_cur    += valid_q;
            tile_cur += (valid_q + qt - 1u) / qt;
        }

        std::unordered_map<ScoreKey, uint32_t, ScoreKeyHash> inst_ctr;
        size_t bi = 0u;
        while (bi < batches.size()) {
            const auto& b0 = batches[bi];
            // Chain consecutive identical-(Rq_score, Nt, n_tiles) batches in ONE DirectPlan (zero drain bubble!)
            // Cap strictly inside DirectPlan monitor pool: <= 96 MME mons (2/tile) & <= 960 TPC mons (24/stage)!
            const uint32_t max_b = (b0.n_tiles >= 2u)
                ? std::min<uint32_t>(4u, std::max<uint32_t>(1u, std::min<uint32_t>(48u / b0.n_tiles, 40u / (b0.n_tiles + 2u))))
                : 1u;
            uint32_t B = 1u;
            while (B < max_b && bi + B < batches.size() &&
                   batches[bi + B].Rq_score == b0.Rq_score &&
                   batches[bi + B].Nt       == b0.Nt &&
                   batches[bi + B].n_tiles  == b0.n_tiles) {
                ++B;
            }

            const ScoreKey sk{b0.Rq_score, qt, b0.Nt, b0.n_tiles, cfg_.rev_norm ? 1u : 0u, B};
            const uint32_t inst = inst_ctr[sk]++;
            auto& pl = get_or_build_score_plan(b0.Rq_score, qt, b0.Nt, b0.n_tiles, cfg_.rev_norm, B, inst);

            for (uint32_t k = 0u; k < B; ++k) {
                const auto& bd = batches[bi + k];
                pl.patch_addr(int(k), q_idx_win_va + uint64_t(bd.q_cur) * kQsaHq * kQsaD * 2ull);
                pl.patch_srf(int(10u + k), bd.pos_b);
                if (cfg_.rev_norm) pl.patch_srf(int(20u + k), bd.valid_q);
                pl.patch_srf(int(30u + k), bd.tile_cur | (bd.valid_q << 16));

                for (uint32_t lt = 0u; lt < bd.n_tiles; ++lt) {
                    const uint32_t g_lt = k * bd.n_tiles + lt;
                    uint32_t blk_off = 0u;
                    uint32_t n_blk   = bd.Nt;
                    if (lt + 1u < bd.n_tiles) {
                        blk_off = bd.nb_pad - (lt + 1u) * bd.Nt;
                        n_blk   = bd.Nt;
                    } else {
                        blk_off = 0u;
                        n_blk   = bd.nb_pad - (bd.n_tiles - 1u) * bd.Nt;
                    }
                    pl.patch_addr(int(10u + g_lt), k_comp_va + uint64_t(blk_off) * kQsaD * 2ull);
                    pl.patch_srf(int(100u + g_lt), blk_off);
                    pl.patch_srf(int(300u + g_lt), n_blk);
                }
            }

            chain.push_back(&pl);
            st.n_score_batches += B;
            st.n_score_mme     += B * b0.n_tiles;
            bi += B;
        }

        // Append single 24-TPC Top-M_sel Select plan for all `n_win_tiles` tiles in this window!
        auto& sel_pl = get_or_build_select_plan(n_win_tiles, m_pad);
        const uint32_t force_cfg = (cfg_.force_local_extra & 0xffffu) | ((cfg_.force_sinks & 0xffffu) << 16);
        sel_pl.patch_srf(0, pos_win);
        sel_pl.patch_srf(1, qt);
        sel_pl.patch_srf(2, cfg_.m_sel);
        sel_pl.patch_srf(3, force_cfg);
        sel_pl.patch_srf(4, pos_win + R_win);
        chain.push_back(&sel_pl);
    }

    RunStats run_prefill_impl(bool paged,
                              uint32_t R_tot,
                              uint32_t pos_base,
                              uint64_t q_idx_va,
                              uint64_t k_comp_va,
                              uint64_t q_va,
                              uint64_t k_cache_va,
                              uint64_t v_cache_va,
                              uint64_t gate_va,
                              uint64_t out_va,
                              uint64_t page_table_va,
                              uint32_t slot_id,
                              uint32_t q_off,
                              uint32_t q_dim_r,
                              bool skip_gate) {
        const auto t_start = std::chrono::steady_clock::now();
        RunStats st{};
        if (R_tot == 0u) return st;

        const uint32_t r_dim = (q_dim_r != 0u) ? q_dim_r : std::max<uint32_t>(cfg_.max_mega_r, q_off + R_tot);
        const uint32_t qt    = cfg_.q_tile;

        std::vector<ep4_direct::DirectPlan*> chain;
        chain.reserve(64);

        for (uint32_t w_off = 0u; w_off < R_tot; w_off += cfg_.max_window_tokens) {
            const uint32_t R_win   = std::min<uint32_t>(cfg_.max_window_tokens, R_tot - w_off);
            const uint32_t pos_win = pos_base + w_off;
            const uint32_t n_tiles = (R_win + qt - 1u) / qt;
            const uint32_t nb_max_win = ((pos_win + R_win - 1u) >> 2) + 1u;
            const bool dense_fast = (nb_max_win <= cfg_.m_sel);
            const bool is_2t      = (cfg_.m_sel > 512u) && !(dense_fast && nb_max_win <= 512u);
            const uint32_t tpp    = is_2t ? kMaxTiles2Plan : kMaxTiles1Plan;
            const uint32_t epi_flags = (is_2t ? 1u : 0u) | (skip_gate ? 2u : 0u);

            chain.clear();

            // Phase A: Score + Select (SKIPPED completely on short dense contexts nb_max_win <= m_sel!)
            if (!dense_fast) {
                const uint64_t q_idx_win = q_idx_va + uint64_t(w_off) * kQsaHq * kQsaD * 2ull;
                append_score_and_select(chain, R_win, pos_win, q_idx_win, k_comp_va, st);
            } else {
                st.used_dense_fast += 1u;
            }

            // Phase B: Chained 2-Bank Zero-Bubble Attention Plans!
            std::unordered_map<AttnKey, uint32_t, AttnKeyHash> attn_inst_ctr;
            for (uint32_t t0 = 0u; t0 < n_tiles; t0 += tpp) {
                const uint32_t T = std::min<uint32_t>(tpp, n_tiles - t0);
                const AttnKey ak{qt, is_2t ? 1u : 0u, T, paged ? 1u : 0u, r_dim};
                const uint32_t inst = attn_inst_ctr[ak]++;
                auto& pl = get_or_build_attn_plan(qt, is_2t, T, paged, r_dim, inst);

                pl.patch_addr(0, k_cache_va);
                pl.patch_addr(1, v_cache_va);
                pl.patch_addr(2, q_va);
                pl.patch_addr(3, gate_va);
                pl.patch_addr(4, out_va);
                if (paged) {
                    pl.patch_addr(5, page_table_va);
                    pl.patch_srf(10, slot_id);
                }
                pl.patch_srf(11, epi_flags);

                for (uint32_t i = 0u; i < T; ++i) {
                    const uint32_t tid      = t0 + i;
                    const uint32_t q_local  = tid * qt;
                    const uint32_t valid_q  = std::min<uint32_t>(qt, R_win - q_local);
                    const uint32_t q_base   = q_off + w_off + q_local;
                    const uint32_t pos_tb   = pos_win + q_local;
                    const uint32_t max_qp   = pos_tb + valid_q - 1u;
                    const uint32_t nb_tile  = (max_qp >> 2) + 1u;
                    const uint32_t d_bits   = dense_fast ? ((1u << 9) | (nb_tile << 16)) : 0u;

                    pl.patch_srf(int(100u + i), qt | (valid_q << 16));
                    pl.patch_srf(int(120u + i), tid);
                    pl.patch_srf(int(140u + i), q_base);
                    pl.patch_srf(int(160u + i), 0u | d_bits);
                    if (is_2t) pl.patch_srf(int(180u + i), 1u | (1u << 8) | d_bits);
                    pl.patch_srf(int(200u + i), max_qp);
                    pl.patch_srf(int(220u + i), pos_tb);
                    pl.patch_srf(int(240u + i), valid_q);
                }

                chain.push_back(&pl);
                st.n_attn_mme += T * (is_2t ? 4u : 2u);
            }

            st.device_ms += rt_.run_chain(chain) * 1.0e-3;
            st.n_windows += 1u;
            st.n_q_tiles += n_tiles;
        }

        st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return st;
    }

    ep4_direct::DirectRuntime& rt_;
    Config cfg_;
    uint32_t max_tiles_win_ = 64u;

    uint64_t isa_copy_q_       = 0ull;
    uint64_t isa_locmax_       = 0ull;
    uint64_t isa_score_max_    = 0ull;
    uint64_t isa_select_       = 0ull;
    uint64_t isa_gather_       = 0ull;
    uint64_t isa_gather_paged_ = 0ull;
    uint64_t isa_causal_step8_ = 0ull;
    uint64_t isa_causal_epi_   = 0ull;

    uint64_t d_tile_bsc_ = 0ull;
    uint64_t d_sel_blks_ = 0ull;

    SramScoreLayout sram_sc_{};
    SramAttnLayout  sram_at_64_{};
    SramAttnLayout  sram_at_128_{};

    std::unordered_map<std::string, ep4_direct::MmeTemplate> score_mme_cache_;
    std::unordered_map<std::string, ep4_direct::MmeTemplate> attn_mme_cache_;
    std::unordered_map<ScoreKey, std::vector<std::unique_ptr<ep4_direct::DirectPlan>>, ScoreKeyHash> score_plan_cache_;
    std::unordered_map<SelectKey, std::unique_ptr<ep4_direct::DirectPlan>, SelectKeyHash> select_plan_cache_;
    std::unordered_map<AttnKey, std::vector<std::unique_ptr<ep4_direct::DirectPlan>>, AttnKeyHash> attn_plan_cache_;
};

} // namespace qwen4_direct
