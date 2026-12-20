// SPDX-License-Identifier: Apache-2.0
// Complete 1-GPU Direct-SCAL Qwen4-35B-A3B-FP8 Engine — Core Init, Decode/Verify (T=1..8),
// Exact Speculative Rollback/Commit, MTP (grouped=1, FP8 lm_head), DFlash2, and Generate Loop.

#include "qwen4_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <synapse_api.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace qwen4_direct {

using namespace ep4_direct;

namespace {

constexpr float kEps       = 1.0e-6f;
constexpr float kQsaScale  = 1.0f / 16.0f;           // 1 / sqrt(256)
constexpr float kIdxScale  = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr double kRopeTheta = 10000000.0;

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline double now_us() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

inline DirectTpcTensor t1d(uint64_t addr, DType dt, uint32_t d0) {
    return {addr, dt, 1, {d0, 1, 1, 1, 1}};
}
inline DirectTpcTensor t2d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    return {addr, dt, 2, {d0, d1, 1, 1, 1}};
}
inline DirectTpcTensor t3d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    return {addr, dt, 3, {d0, d1, d2, 1, 1}};
}
inline DirectTpcTensor t4d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    return {addr, dt, 4, {d0, d1, d2, d3, 1}};
}

// DFlash2 canonical target taps: attn_in of layers {20, 24, 28, 32, 36} -> indices 0..4
inline int dflash_tap_index(int lid) noexcept {
    if (lid >= 20 && lid <= 36 && ((lid - 20) % 4) == 0) {
        return (lid - 20) / 4;
    }
    return -1;
}

const std::unordered_map<uint64_t, uint64_t>* g_sram_pin_map_ptr = nullptr;
const DirectRuntime* g_cur_rt_ptr = nullptr;

struct SobBook {
    static constexpr int kRing = 120;  // SOBs 0..119 (well below sob_count - 2 = 126; zero wrap in 4L/5L-Superblock!)
    std::array<uint32_t, kRing> cnt{};
    std::array<uint64_t, 24> ic_win{};
    std::array<uint64_t, 24> ic_end{};
    int cur = 0;

    int alloc() noexcept {
        int s = cur;
        cur = (cur + 1) % kRing;
        return s;
    }
    void add(int id, uint32_t n) noexcept {
        if (id >= 0) cnt[size_t(id)] += n;
    }
    uint32_t get(int id) const noexcept {
        return (id >= 0) ? cnt[size_t(id)] : 0u;
    }
    uint32_t choose_tpc_cmd(uint64_t isa, uint32_t active, bool has_patch) noexcept {
        static const bool smart_icache = []() {
            const char* ev = std::getenv("QWEN4_DEC_V7_SMART_ICACHE");
            return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
        }();
        static const bool icache_prefetch_en = []() {
            const char* e = std::getenv("EP4_DIRECT_TPC_ICACHE_PREFETCH");
            return !(e && *e && std::strcmp(e, "0") == 0);
        }();
        if (!smart_icache) return (active < 24u) ? 0x10fu : 0xfu;
        const DirectRuntime* rt = g_cur_rt_ptr;
        if (!icache_prefetch_en || rt == nullptr || !rt->has_icache_flush_isa()) {
            return 0xfu;
        }
        const size_t isa_sz = rt->isa_text_bytes(isa);
        const uint32_t n = std::min(active, 24u);
        if (has_patch && n > 1u) {
            const bool cov0 = (ic_win[0] != 0ull && isa >= ic_win[0] && (isa + isa_sz) <= ic_end[0]);
            for (uint32_t i = 1u; i < n; ++i) {
                const bool cov = (ic_win[i] != 0ull && isa >= ic_win[i] && (isa + isa_sz) <= ic_end[i]);
                if (cov != cov0) {
                    // Cores 0..n-1 disagree on do_prefetch: use 0x10fu so progs[0..n-1] patch offsets stay identical!
                    // DirectPlan::add_tpc_grid does NOT update last_icache_win when tpc_cmd == 0x10fu.
                    return 0x10fu;
                }
            }
        }
        const uint64_t aligned_win = isa & ~0x1fffull;
        const bool fits_32k = (isa_sz <= 32768u && (isa + isa_sz) <= (aligned_win + 32768ull));
        const uint64_t new_end = aligned_win + (fits_32k ? 32768ull : 65536ull);
        for (uint32_t i = 0u; i < n; ++i) {
            const bool cov = (ic_win[i] != 0ull && isa >= ic_win[i] && (isa + isa_sz) <= ic_end[i]);
            if (!cov) {
                ic_win[i] = aligned_win;
                ic_end[i] = new_end;
            }
        }
        return 0xfu;
    }
};

inline void add_tpc_tr(DirectPlan& pl, SobBook& sb, uint64_t isa,
                       std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
                       uint32_t work, uint32_t max_tpcs, int wait_sob, int sig_sob,
                       std::span<const int> t_tags = {}) {
    const uint32_t active = std::min(work, max_tpcs);
    bool has_patch = false;
    for (int tg : t_tags) { if (tg >= 0) { has_patch = true; break; } }
    const uint32_t tpc_cmd = sb.choose_tpc_cmd(isa, active, has_patch);
    if (g_sram_pin_map_ptr != nullptr && !g_sram_pin_map_ptr->empty() && ts.size() <= 16u) {
        std::array<DirectTpcTensor, 16> remapped;
        bool changed = false;
        for (size_t i = 0; i < ts.size(); ++i) {
            remapped[i] = ts[i];
            const bool tagged = (i < t_tags.size() && t_tags[i] >= 0);
            if (!tagged && ts[i].addr != 0ull) {
                auto it = g_sram_pin_map_ptr->find(ts[i].addr);
                if (it != g_sram_pin_map_ptr->end()) {
                    remapped[i].addr = it->second;
                    changed = true;
                }
            }
        }
        if (changed) {
            pl.add_tpc(isa, std::span<const DirectTpcTensor>(remapped.data(), ts.size()),
                       srfs, work, max_tpcs, wait_sob, sb.get(wait_sob), sig_sob, tpc_cmd, t_tags);
            sb.add(sig_sob, active);
            return;
        }
    }
    pl.add_tpc(isa, ts, srfs, work, max_tpcs, wait_sob, sb.get(wait_sob), sig_sob, tpc_cmd, t_tags);
    sb.add(sig_sob, active);
}

inline void add_mme_tr(DirectPlan& pl, SobBook& sb, const MmeTemplate& tmpl,
                       uint64_t a, uint64_t b, uint64_t c, int wait_sob, int sig_sob,
                       std::array<int, 4> p_tags = {-1, -1, -1, -1}) {
    pl.add_mme(tmpl, a, b, c, 0, wait_sob, sb.get(wait_sob), sig_sob, p_tags);
    sb.add(sig_sob, tmpl.signal_count);
}

inline void add_mme_pair_tr(DirectPlan& pl, SobBook& sb, const MmeTemplate& tmpl,
                            uint64_t a0, uint64_t b0, uint64_t c0,
                            uint64_t a1, uint64_t b1, uint64_t c1,
                            int wait_sob, int sig_sob,
                            std::array<int, 4> p0 = {-1, -1, -1, -1},
                            std::array<int, 4> p1 = {-1, -1, -1, -1}) {
    pl.add_mme_pair(tmpl, a0, b0, c0, a1, b1, c1, wait_sob, sb.get(wait_sob), sig_sob, p0, p1);
    sb.add(sig_sob, tmpl.signal_count * 2u);
}

using SlotPatchKind  = Qwen4ModelEngine::SlotPatchKind;
using SlotPatchEntry = Qwen4ModelEngine::SlotPatchEntry;

constexpr int stag_ple_conv() noexcept            { return 1; }
constexpr int stag_gdn_conv(int gi) noexcept      { return 100 + gi; }
constexpr int stag_gdn_rec(int gi) noexcept       { return 200 + gi; }
constexpr int stag_qsa_k(int qi) noexcept         { return 300 + qi; }
constexpr int stag_qsa_v(int qi) noexcept         { return 400 + qi; }
constexpr int stag_qsa_raw_k(int qi) noexcept     { return 500 + qi; }
constexpr int stag_qsa_comp_k(int qi) noexcept    { return 600 + qi; }
constexpr int stag_qsa_comp_kt(int qi, uint32_t tl) noexcept { return 1000 + qi * 32 + int(tl); }

inline void record_slot_patch(std::vector<SlotPatchEntry>* log, uint16_t plan_idx, int tag,
                              SlotPatchKind kind, int layer_idx, uint64_t byte_off = 0ull) {
    if (!log || tag < 0) return;
    log->push_back(SlotPatchEntry{plan_idx, tag, kind, uint8_t(layer_idx), byte_off});
}

inline uint32_t argmax_nparts_for_T(uint32_t T) noexcept {
    if (T <= 1u) return 24u;
    if (T <= 2u) return 12u;
    if (T <= 3u) return 8u;
    if (T <= 4u) return 6u;
    if (T <= 6u) return 4u;
    return 3u;
}

DeviceMem build_rope_table_hbm(synDeviceId dev_id, DirectRuntime& rt, uint32_t max_pos) {
    std::vector<float> tab(size_t(max_pos) * QSA_ROPE_DIM, 0.0f);
    constexpr uint32_t half = QSA_ROPE_DIM / 2u;  // 32
    std::array<double, half> inv_freq{};
    for (uint32_t j = 0; j < half; ++j) {
        inv_freq[j] = 1.0 / std::pow(kRopeTheta, double(2u * j) / double(QSA_ROPE_DIM));
    }
    for (uint32_t p = 0; p < max_pos; ++p) {
        for (uint32_t j = 0; j < half; ++j) {
            const double ang = double(p) * inv_freq[j];
            tab[size_t(p) * QSA_ROPE_DIM + j]        = float(std::cos(ang));
            tab[size_t(p) * QSA_ROPE_DIM + half + j] = float(std::sin(ang));
        }
    }
    DeviceMem d(dev_id, tab.size() * sizeof(float));
    rt.upload_sync(tab.data(), d.addr(), d.size());
    return d;
}

// =============================================================================
// Phase 6D Long-Context Decode QSA Indexer (`opt_idx_bf16`, lazy-loaded in .cpp!)
// =============================================================================
struct OptIdxDecBank {
    uint64_t single_topk     = 0;  // opt_idx_single_topk.o  (1-pass BF16 <= 64K ctx)
    uint64_t reduce_u16      = 0;  // opt_idx_reduce_u16.o   (multi-tile 64K..128K ctx)
    uint64_t topk_u16        = 0;  // opt_idx_topk_u16.o     (64 KiB VLM = full 128K ctx!)
    uint64_t tile_top512     = 0;  // opt_idx_tile_top512.o  (streaming per-tile top-512 > 128K..1M!)
    uint64_t merge_top512    = 0;  // opt_idx_merge_top512.o (streaming merge top-512 > 128K..1M!)
    uint64_t v4_tile_top512  = 0;  // opt_dec_v4_idx_tile_top512.o  (24-TPC split-tile dual-sqz!)
    uint64_t v4_merge_top512 = 0;  // opt_dec_v4_idx_merge_top512.o (fast I32-ord Radix-2 merge!)
    bool     use_v4_idx      = false;
    uint32_t v4_min_n_cap    = 32768u;  // Use V4 split-tile+merge for N_cap >= v4_min_n_cap (64K..1M!)
    MmeCache mme_idx;
    bool     available       = false;
};

std::mutex g_opt_idx_mu;
std::unordered_map<const DirectRuntime*, std::unique_ptr<OptIdxDecBank>> g_opt_idx_banks;

OptIdxDecBank* init_opt_idx_decode(DirectRuntime& rt, const Qwen4EngineConfig& cfg) {
    auto bank = std::make_unique<OptIdxDecBank>();
    const char* dis = std::getenv("QWEN4_DISABLE_OPT_IDX_DEC");
    const bool disabled = (dis != nullptr && dis[0] != '\0' && std::atoi(dis) != 0);

    if (!disabled) {
        namespace fs = std::filesystem;
        auto pick_dir = [](const std::vector<std::string>& cands, const char* probe) -> std::string {
            for (const auto& d : cands) {
                if (d.empty()) continue;
                std::error_code ec;
                if (fs::exists(fs::path(d) / probe, ec)) return d;
            }
            return {};
        };

        std::vector<std::string> tpc_cands;
        if (!cfg.opt_tpc_dir.empty()) tpc_cands.push_back(cfg.opt_tpc_dir);
        if (!cfg.tpc_dir.empty()) {
            fs::path p(cfg.tpc_dir);
            if (!p.has_filename() || p.filename().empty()) p = p.parent_path();
            tpc_cands.push_back((p.parent_path() / "build_opt").string());
        }
        tpc_cands.push_back(fp8_path("kernels/build_opt"));

        std::vector<std::string> mme_cands;
        if (!cfg.mme_desc_dir.empty()) {
            fs::path p(cfg.mme_desc_dir);
            if (!p.has_filename() || p.filename().empty()) p = p.parent_path();
            mme_cands.push_back((p.parent_path() / "mme_descs_idx").string());
        }
        mme_cands.push_back(fp8_path("direct/mme_descs_idx"));

        const std::string opt_dir = pick_dir(tpc_cands, "opt_idx_single_topk.o");
        const std::string idx_mme = pick_dir(mme_cands, "idx_score_bf16_R1_W4096");
        std::error_code ec1, ec2;
        if (!opt_dir.empty() && !idx_mme.empty() &&
            fs::exists(fs::path(opt_dir) / "opt_idx_reduce_u16.o", ec1) &&
            fs::exists(fs::path(opt_dir) / "opt_idx_topk_u16.o", ec2)) {
            bank->single_topk = rt.load_tpc_elf(opt_dir + "/opt_idx_single_topk.o");
            bank->reduce_u16  = rt.load_tpc_elf(opt_dir + "/opt_idx_reduce_u16.o");
            bank->topk_u16    = rt.load_tpc_elf(opt_dir + "/opt_idx_topk_u16.o");
            std::error_code ec3, ec4, ec5, ec6;
            if (fs::exists(fs::path(opt_dir) / "opt_idx_tile_top512.o", ec3)) {
                bank->tile_top512 = rt.load_tpc_elf(opt_dir + "/opt_idx_tile_top512.o");
            }
            if (fs::exists(fs::path(opt_dir) / "opt_idx_merge_top512.o", ec4)) {
                bank->merge_top512 = rt.load_tpc_elf(opt_dir + "/opt_idx_merge_top512.o");
            }
            if (fs::exists(fs::path(opt_dir) / "opt_dec_v4_idx_tile_top512.o", ec5)) {
                bank->v4_tile_top512 = rt.load_tpc_elf(opt_dir + "/opt_dec_v4_idx_tile_top512.o");
            }
            if (fs::exists(fs::path(opt_dir) / "opt_dec_v4_idx_merge_top512.o", ec6)) {
                bank->v4_merge_top512 = rt.load_tpc_elf(opt_dir + "/opt_dec_v4_idx_merge_top512.o");
            }
            const char* v4_ev = std::getenv("QWEN4_DEC_V4_IDX");
            const bool v4_en = (!v4_ev || !v4_ev[0] || std::atoi(v4_ev) != 0);
            bank->use_v4_idx = v4_en && (bank->v4_tile_top512 != 0ull) && (bank->v4_merge_top512 != 0ull);
            if (const char* mv_ev = std::getenv("QWEN4_DEC_V4_IDX_MIN_CAP"); mv_ev && mv_ev[0]) {
                const int v = std::atoi(mv_ev);
                if (v >= 16384 && v <= 65536) bank->v4_min_n_cap = uint32_t(v);
            }
            bank->mme_idx     = MmeCache(idx_mme);
            bank->available   = true;
        }
    }

    std::lock_guard<std::mutex> lk(g_opt_idx_mu);
    auto* raw = bank.get();
    g_opt_idx_banks[&rt] = std::move(bank);
    return raw;
}

OptIdxDecBank* get_opt_idx_decode(const DirectRuntime* rt) {
    if (!rt) return nullptr;
    std::lock_guard<std::mutex> lk(g_opt_idx_mu);
    auto it = g_opt_idx_banks.find(rt);
    return (it != g_opt_idx_banks.end()) ? it->second.get() : nullptr;
}

// =============================================================================
// Stage 2 Decode V2 Kernel Bank (lazy-loaded in .cpp -> zero header/ABI churn!)
// Controlled by `QWEN4_DEC_V2` (default 1; set 0 for clean baseline A/B).
// =============================================================================
struct DecodeV2Bank {
    // Load 4 compact HC norm+mix+quant kernels CONSECUTIVELY (29.8 KiB < 32 KiB -> 1x L1I window!)
    uint64_t hc_comb_norm_par     = 0;  // opt_dec_v2_hc_comb_norm_par.o     (10.0 KiB, 4*T-TPC unrolled norm+f8)
    uint64_t moe_comb_norm_par    = 0;  // opt_dec_v2_moe_comb_norm_par.o    ( 9.3 KiB, 4*T-TPC moe+hc+norm+f8)
    uint64_t hc_mix_t8            = 0;  // opt_dec_v2_hc_mix_t8.o            ( 7.4 KiB, 16*T-TPC MME FP8 hc_up mix)
    uint64_t quant_u_f8           = 0;  // opt_dec_v2_quant_u_f8.o           ( 3.8 KiB, 8*T-TPC overlapped quant)
    uint64_t moe_route_lpt        = 0;  // opt_dec_v2_moe_route_lpt.o        (26.2 KiB, pure-SIMD LPT + fused sh_w13 descale)
    uint64_t moe_w2_n3_t1         = 0;  // opt_dec_v2_moe_w2_n3_t1.o         ( 7.7 KiB, 24-TPC 3-way N-split T=1 w2)
    uint64_t moe_w13_c8           = 0;  // opt_dec_v2_moe_w13_c8.o           (24-TPC 0-spill Pair-Mode c=1..3 w13, bit-exact!)
    uint64_t moe_w2_c8            = 0;  // opt_dec_v2_moe_w2_c8.o            (24-TPC 0-spill Pair-Mode c=1..3 w2, bit-exact!)
    uint64_t qsa_merge            = 0;  // opt_dec_v2_qsa_merge.o            ( 4.9 KiB, 16x head-par Split-K merge)
    uint64_t qsa_union            = 0;  // opt_dec_v2_qsa_union.o            (14.0 KiB, 1-TPC Bitonic union)
    uint64_t qsa_kv_gather        = 0;  // opt_dec_v2_qsa_kv_gather.o        ( 2.7 KiB, 24-TPC W=2048 KV gather)
    uint64_t qsa_masked_sm        = 0;  // opt_dec_v2_qsa_masked_sm.o        (11.6 KiB, 24-TPC masked online softmax)
    uint64_t qsa_union_finalize   = 0;  // opt_dec_v2_qsa_union_finalize.o   (13.9 KiB, 24-TPC overflow+tail+gate)
    uint64_t gdn_conv_scan_bf16   = 0;  // opt_dec_v2_gdn_conv_scan_bf16.o   (31.7 KiB, 16-TPC fused conv+scan+f8)
    uint64_t gdn_conv_commit_bf16 = 0;  // opt_dec_v2_gdn_conv_commit_bf16.o (27.5 KiB, 24-TPC rot conv+commit)
    uint64_t topk64_bf16          = 0;  // opt_topk64_bf16.o                 (24-TPC GPU Top-64 + 31 KB bitset penalties!)
    uint64_t moe_lpt_b64          = 0;  // opt_dec_v2_moe_lpt_b64.o          (T=1..64 LPT c=1..3 router + sh_act!)

    // Track 2 Decode V3 Batched 24-TPC kernels & contiguous slot-pool HBM base pointers
    uint64_t v3_gdn_batch_bf16        = 0;  // opt_dec_v3_gdn_batch_bf16.o        (24-TPC B*16 dual-acc GDN)
    uint64_t v3_gdn_commit_batch_bf16 = 0;  // opt_dec_v3_gdn_commit_batch_bf16.o (24-TPC 1-plan B*16 full+partial commit)
    uint64_t v3_ple_batch             = 0;  // opt_dec_v3_ple_batch.o             (24-TPC B*12 fwd+commit + B*9 copy)
    uint64_t v3_qsa_attn_b4_f8kv      = 0;  // opt_dec_v3_qsa_attn_b4_f8kv.o      (24-TPC 4-lane QSA FP8 KV, 0 merge!)
    uint64_t v3_qsa_attn_b4           = 0;  // opt_dec_v3_qsa_attn_b4.o           (24-TPC 4-lane QSA BF16 KV, 0 merge!)
    uint64_t v3_qsa_split_b4_f8kv     = 0;  // opt_dec_v3_qsa_split_b4_f8kv.o     (24-TPC 4-lane Split-K FP8 KV!)
    uint64_t v3_moe_route_sh          = 0;  // opt_dec_v3_moe_route_sh.o          (24-TPC route PCIe + sh_act!)
    uint64_t v3_moe_hot_gather        = 0;  // opt_dec_v3_moe_hot_gather.o        (24-TPC hot MME gather!)
    uint64_t v3_moe_hot_post          = 0;  // opt_dec_v3_moe_hot_post.o          (24-TPC hot SwiGLU + descale scatter!)
    uint64_t v3_topk64_batch          = 0;  // opt_dec_v3_topk64_batch.o          (24-TPC zero-patch batched Top-64!)
    uint64_t v3_df_tap_gather         = 0;  // opt_dec_v3_df_tap_gather.o         (24-TPC batched DFlash2 tap gather!)
    uint64_t v4_moe_route_pcie        = 0;  // opt_dec_v4_moe_route_pcie.o        (decoupled epoch-tagged PCIe route + sh_swiglu!)
    uint64_t v4_topk64_batch          = 0;  // opt_dec_v4_topk64_batch.o          (24-TPC 128-colmax + SW_CNT_ONLY Top-64!)
    uint64_t v4_gdn_commit_batch_bf16 = 0;  // opt_dec_v4_gdn_commit_batch_bf16.o (24-TPC interleaved dual-head GDN commit!)
    uint64_t v5_gdn_batch_wy          = 0;  // opt_dec_v5_gdn_batch_wy.o          (24-TPC zero-update dual-head WY-Rank-T GDN!)
    uint64_t v5_gdn_commit_batch_wy   = 0;  // opt_dec_v5_gdn_commit_batch_wy.o   (24-TPC 1-pass dual-head WY-Rank-a commit!)
    uint64_t v4_qsa_pre_batch_f8kv    = 0;  // opt_dec_v4_qsa_pre_batch_f8kv.o    (24-TPC 1-launch batched QSA pre FP8 KV!)
    uint64_t v7_gdn_batch_zwrite_bf16 = 0;  // opt_dec_v7_gdn_batch_zwrite_bf16.o (24-TPC 0-write exact-BF16 GDN!)
    uint64_t v7_moe_hot_post_f32      = 0;  // opt_dec_v7_moe_hot_post_f32.o      (24-TPC exact FP32 + B256 hot post!)
    uint64_t v7_qsa_union_batch       = 0;  // opt_dec_v7_qsa_union_batch.o       (24-TPC B-lane Bitonic-4096 union!)
    uint64_t v7_qsa_kv_gather_f8kv_batch = 0; // opt_dec_v7_qsa_kv_gather_f8kv_batch.o (24-TPC 0-patch SW_L0CS gather!)
    uint64_t v7_qsa_union_finalize_batch_f8kv = 0; // opt_dec_v7_qsa_union_finalize_batch_f8kv.o (24-TPC 1-launch fin!)
    uint64_t v7_moe_comb_norm_tok     = 0;  // opt_dec_v7_moe_comb_norm_tok.o     (24-TPC token-par 1x-sum combine!)
    uint64_t v7_hc_down_silu_f8       = 0;  // opt_dec_v7_hc_down_silu_f8.o       (24-TPC fused FP8 hc_down+SiLU/4!)
    uint64_t v7_hc_up_mix_f8          = 0;  // opt_dec_v7_hc_up_mix_f8.o          (24-TPC fused FP8 hc_up+mix+amax!)
    uint64_t v8_moe_gather            = 0;  // opt_dec_v8_moe_gather.o            (24-TPC PCIe bin_meta FP8 gather!)
    uint64_t v8_moe_swiglu_f8         = 0;  // opt_dec_v8_moe_swiglu_f8.o         (24-TPC 6-op Q4_BF16_SIG6_4 SwiGLU!)
    uint64_t v8_moe_comb_norm_tok     = 0;  // opt_dec_v8_moe_comb_norm_tok.o     (24-TPC fused zero-scatter W2 descale+comb!)
    uint64_t v8_hyb_comb_norm_tok     = 0;  // opt_dec_v8_hyb_comb_norm_tok.o     (14.2 KiB, fused zero-scatter hot+cold comb!)
    uint64_t v8_topk64_batch          = 0;  // opt_dec_v8_topk64_batch.o          (30.8 KiB, 4-tile full-SRAM exact Top-64!)
    uint64_t v8_hc_mix_t8             = 0;  // opt_dec_v8_hc_mix_t8.o             (6.3 KiB, 8-op Q4_BF16_Q25SIG_INIT HC mix!)
    uint64_t v8_hc_silu_div4          = 0;  // opt_dec_v8_hc_silu_div4.o          (7.6 KiB, 8-op Q4_BF16_SIG_INIT HC SiLU!)
    uint64_t v8_hc_mix_quant_f8       = 0;  // opt_dec_v8_hc_mix_quant_f8.o       (9.2 KiB, 1-launch row-par HC mix+FP8 quant!)
    uint64_t v8_gdn_batch_wy_lazy     = 0;  // opt_dec_v8_gdn_batch_wy_lazy.o     (31.6 KiB, fused lazy rank-a + WY GDN!)
    uint64_t v8_gdn_pre_batch         = 0;  // opt_dec_v8_gdn_pre_batch.o         (18.6 KiB, 96-item 4-way LUT GDN pre-pass!)
    uint64_t v8_gdn_core_lazy         = 0;  // opt_dec_v8_gdn_core_lazy.o         (29.3 KiB, 8-row in-VRF unrolled lazy GDN core!)
    uint64_t v8_gdn_conv_commit       = 0;  // opt_dec_v8_gdn_conv_commit.o       (5.5 KiB, zero-recurrence conv-only commit!)
    uint64_t v8_gdn_flush_lazy        = 0;  // opt_dec_v8_gdn_flush_lazy.o        (6.8 KiB, standalone rank-a state flush!)
    uint64_t v8_qsa_pre_batch_f8kv    = 0;  // opt_dec_v8_qsa_pre_batch_f8kv.o    (25.8 KiB, core-per-head hoisted QSA pre!)
    uint64_t v8_qsa_attn_mt_f8kv      = 0;  // opt_dec_v8_qsa_attn_mt_f8kv.o      (23.6 KiB, multi-token KV-sharing dense QSA!)
    uint64_t v8_qsa_mme_gather        = 0;  // opt_dec_v8_qsa_mme_gather.o        ( 5.0 KiB, batched dense FP8-KV->SRAM gather!)
    uint64_t v8_qsa_mme_sm            = 0;  // opt_dec_v8_qsa_mme_sm.o            ( 6.8 KiB, pure-SRAM 100%-VRF P=256 softmax!)
    uint64_t v8_qsa_mme_fin           = 0;  // opt_dec_v8_qsa_mme_fin.o           ( 9.2 KiB, online merge + gate + FP8 out!)
    uint64_t v8_moe_w13_c8            = 0;  // opt_dec_v8_moe_w13_c8.o            (26.1 KiB, 6-op Q4_BF16_SIG6_INIT w13_c8!)
    uint64_t v8_mtp_batch_ops         = 0;  // opt_dec_v8_mtp_batch_ops.o         ( 7.6 KiB, batched MTP embed + last-row gather!)
    int      mtp_vocab_slices         = 2;  // QWEN4_MTP_VOCAB_SLICES: 0=full 248K, 1=62K, 2=86.9K (default), 3=124K
    struct CachedBatchMtpPlan {
        std::unique_ptr<DirectPlan> plan;
        bool                        bound_valid = false;
        std::array<int, 16>         bound_sids{};
    };
    std::unordered_map<uint64_t, CachedBatchMtpPlan> batch_mtp_plans;
    std::unique_ptr<MmeCache> mme_opt;      // <fp8_root>/direct/mme_descs_opt (_1eng FP8 MoE!)
    uint64_t kv_buddy_arena_addr      = 0;  // contiguous dynamic binary-buddy QSA KV arena base (0 if disabled)
    uint32_t kv_buddy_arena_rows      = 0;  // buddy_bytes / 256 (exact 256B row count <= 168M)
    uint64_t v7_kv_arena_addr         = 0;  // contiguous QSA KV arena (buddy if dynamic else slots_hbm_arena!)
    uint32_t v7_kv_arena_rows         = 0;  // v7_kv_arena bytes / 256
    uint64_t all_gdn_conv             = 0;  // BF16 [8192, 90, max_slots]
    uint64_t all_gdn_rec_bf16         = 0;  // BF16 [128, 128, 960, max_slots]
    uint64_t gdn_log_pool             = 0;  // F32  [64, 41, 16, 60*max_slots] (Decode V8 ping-pong lazy GDN log!)
    uint64_t lazy_meta_sram           = 0;  // SRAM A.mtp_pos_slots + 1408 (16 x I32 lazy_meta)
    uint64_t all_ple_conv             = 0;  // BF16 [8192, 9, max_slots]
    uint64_t all_topk64_pen_bitset    = 0;  // I32  [8192, max_slots] (32 KiB/slot stride)
    uint64_t batch_topk64_out         = 0;  // HBM  64 KiB contiguous batched Top-64 output bundle
    uint32_t max_slots                = 0;
    bool     use_v3_gdn_batch         = false;
    bool     use_v3_ple_batch         = false;
    bool     use_v3_qsa_b4            = false;
    bool     use_v3_hybrid_moe        = false;
    bool     use_v8_all_mme_moe       = false;
    bool     v8_all_mme_auto          = false;  // auto-dispatch: V8 All-MME on B=16 K=0, Hybrid V8.2 elsewhere!
    bool     v8_all_host_code         = false;
    uint32_t v8_min_T                 = 4u;
    uint32_t v8_starter_k             = 0u;
    bool     v8_c1_enable             = false;
    int      v8_moe_mode              = 0;  // 0=1eng pair, 1=1eng W13 + 2eng W2, 2=2eng both
    bool     v8_hyb_pair              = false;
    bool     use_v8_hyb_zero_scatter  = false;
    bool     use_v8_hyb_2bank         = false;
    bool     use_v8_early_route       = false;
    bool     use_v8_tiled_lm_head     = false;
    bool     use_v8_l0_hybrid         = false;
    bool     use_v8_hc_lut            = false;
    bool     use_v8_hc_mix_quant      = false;
    uint32_t v8_hc_mix_min_T          = 16u;
    bool     use_v8_lazy_gdn          = false;
    bool     use_v8_gdn_split         = false;
    bool     use_v8_qsa_pre           = false;
    bool     use_v8_qsa_mt            = false;
    bool     use_v8_qsa_mme           = false;
    bool     use_v8_lazy_sram_qkvz    = false;
    bool     use_v8_c1_lazy_gdn       = false;
    bool     use_v8_c1_hyb            = false;
    uint32_t v8_c1_hyb_min_T          = 8u;
    bool     use_v8_moe_w13_lut       = false;
    bool     use_v8_hyb_pcie_ctrl     = false;
    bool     v8_hyb_host_code         = false;
    bool     use_v8_hyb_sw_first      = false;
    bool     use_v8_hyb_starter       = false;
    uint32_t v8_hyb_starter_n         = 16u;
    bool     use_v8_pcie_arg_out      = false;
    bool     v4_hyb_mme_us_set        = false;
    std::array<uint32_t, 64> lazy_pending_a{};
    std::array<uint8_t,  64> lazy_log_cur{};
    std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> lazy_flush_plans;
    bool     use_v4_async_hybrid      = false;
    bool     use_v4_hyb_cost          = true;
    bool     v3_hybrid_mme_ratio_set  = false;
    uint32_t v3_hybrid_min_T          = 16u;
    double   v3_hybrid_mme_ratio      = 0.28;
    double   v4_hyb_mme_us            = 3.5;
    uint32_t v4_step_epoch            = 0u;
    uint64_t lru_clock                = 0u;
    bool     use_v3_topk64_batch      = false;
    bool     use_v4_topk64_batch      = false;
    bool     use_v4_gdn_commit        = false;
    bool     use_v5_gdn_wy            = false;
    bool     use_v6_gdn_wy_c1         = false;
    bool     use_v6_gdn_zwrite_c1     = false;
    bool     use_v7_gdn_zwrite        = false;
    bool     use_v7_gdn_zwrite_c1     = false;
    bool     use_v7_exact_hybrid_moe  = false;
    bool     use_v6_qsa_pre_batch     = false;
    bool     use_v6_sram_pin          = false;
    bool     use_v6_overlap_commit    = false;
    bool     last_verify_captured_dflash_taps = false;
    bool     last_c1_used_v8_lazy             = false;
    bool     use_v3_df_tap_gather     = false;

    // Decode V6 D4a: Permanent Decode SRAM Weight Pinning ([31.87..46.75 MiB] = ~14.7 MiB free SRAM!)
    uint64_t sram_pin_base            = 0;
    uint64_t sram_pin_bytes           = 0;
    DeviceMem sram_pin_hbm_mirror;
    std::unique_ptr<DirectPlan> sram_pin_restore_plan;
    bool     sram_pin_valid           = false;
    std::array<uint32_t, 64> last_decode_slot_pos{};
    std::unordered_map<uint64_t, uint64_t> sram_pin_map;

    // PCIe zero-copy host-mapped slab for Hybrid / V8 All-MME MoE (`topk_ids` + starter `bin_meta`, 256 KiB)
    static constexpr size_t   kPcieSlabBytes       = 262144u;
    static constexpr uint64_t kV8PcieBankBase[2]   = {8192ull, 118784ull};
    static constexpr uint64_t kV8PcieBm2Off        = 0ull;       // cap=32: 256 * 34 * 4 = 34,816 B
    static constexpr uint64_t kV8PcieBm3Off        = 36864ull;   // cap=64: 256 * 66 * 4 = 67,584 B
    static constexpr uint64_t kV8PcieStarterOff    = 104448ull;  // peeled starter (<=24 x 18 x 4 = 1,728 B <= 4 KiB)
    static constexpr uint64_t kPcieArgFiOff        = 245760ull;  // 64 x I32 = 256 B (Zero-DMA argmax IDs!)
    static constexpr uint64_t kPcieArgFvOff        = 246016ull;  // 64 x F32 = 256 B (Zero-DMA argmax vals!)
    // V8 SRAM control block offsets inside A.rec_mid + 896 KiB + bk * 26 KiB (holds ALL 4 buckets bi=0..3!)
    static constexpr uint64_t kV8SramCtrlBaseOff   = 896ull * 1024ull;
    static constexpr uint64_t kV8SramCtrlStride    = 26624ull;   // 26 KiB x 2 banks = 52 KiB <= 1152 KiB free!
    static constexpr uint64_t kV8CtrlTslotsOff     = 0ull;       // 512 * 4 = 2,048 B
    static constexpr uint64_t kV8CtrlBm0Off        = 2048ull;    // cap=8:  256 * 10 * 4 = 10,240 B (ends 12,288)
    static constexpr uint64_t kV8CtrlBm1Off        = 12288ull;   // cap=16:  64 * 18 * 4 =  4,608 B (ends 16,896)
    static constexpr uint64_t kV8CtrlBm2Off        = 17152ull;   // cap=32:  32 * 34 * 4 =  4,352 B (ends 21,504)
    static constexpr uint64_t kV8CtrlBm3Off        = 21504ull;   // cap=64:  16 * 66 * 4 =  4,224 B (ends 25,728)
    static constexpr uint32_t kV8MaxDnRows         = 2208u;      // fits in [A.sample_bf16 .. A.x_norm_f8] (9.07 MiB = 2230 rows)
    const DirectRuntime* rt_owner = nullptr;
    void*    pcie_raw = nullptr;
    uint64_t pcie_va  = 0;

    // Per-slot dirty bitset shadow for single-call batched upload in decode_batch_step
    struct SlotBitsetShadow {
        std::vector<uint32_t> dirty_words;
        bool full_dirty = true;
    };
    std::vector<SlotBitsetShadow> pen_shadows;

    // Cached 24-TPC DFlash2 tap gather plans keyed by `(B << 8) | ctx_stride`
    std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> df_tap_plans;

    // Hybrid MME+TPC Batched MoE chain cache (stored here to keep Qwen4ModelEngine ABI unchanged!)
    static constexpr uint32_t kMaxHybHot = 128u;
    static constexpr uint32_t kHybBuckets = (kMaxHybHot / 4u) + 1u;  // 33 buckets: 0, 4, 8, ..., 128
    struct HybridMoeTemplate {
        std::unique_ptr<DirectPlan> plan_start;  // Wave 7 tiny host_code starter wave (0 us flush!)
        std::unique_ptr<DirectPlan> plan;        // Main/rest HBM-ECB plan (0 us QMAN PCIe stall!)
        uint32_t n_hot        = 0;
        uint32_t starter_na   = 0;
        uint32_t total_rows   = 0;
        bool     exact_f32    = false;
        bool     zero_scatter = false;
        std::array<uint16_t, kMaxHybHot> slot_cap{};
        std::array<uint16_t, kMaxHybHot> slot_row_off{};
    };
    struct HybridCoreGroup {
        std::unique_ptr<DirectPlan> plan_l0;
        std::unique_ptr<DirectPlan> plan_l0_v8_pre;
        std::unique_ptr<DirectPlan> plan_l0_v8_fin;
        std::unique_ptr<DirectPlan> plan_l0_hyb_pre;
        std::unique_ptr<DirectPlan> plan_l0_hyb_ple;
        std::array<std::unique_ptr<DirectPlan>, 40> gdn_pre_plans;  // [l] for !is_full_attn_layer(l), l=1..38
        std::array<std::unique_ptr<DirectPlan>, 10> qsa_p2_plans;   // [qi] shared V7 Phase-2 (O_proj+HC2+MoE)
        uint64_t last_use = 0;
    };
    struct BatchSparseCore {
        std::unique_ptr<DirectPlan> plan_l0;
        std::vector<std::unique_ptr<DirectPlan>> gdn_plans;  // 19 GDN plans (L1..2, L4..5, L6, ..., L36..37, L38)
        std::array<std::unique_ptr<DirectPlan>, 10> qsa_p2_plans;  // [qi] shared V7 Phase-2 (O_proj+HC2+MoE)
    };
    struct V8AllMmePool {
        static constexpr uint32_t kNumBkt = 4u;
        static constexpr uint32_t kMaxStarter = 24u;
        static constexpr std::array<uint32_t, kNumBkt> kCaps    = {8u, 16u, 32u, 64u};
        static constexpr std::array<uint32_t, kNumBkt> kWaveMax = {128u, 64u, 32u, 16u};
        static constexpr std::array<uint32_t, kNumBkt> kMaxFull = {4u, 4u, 4u, 4u};
        // Shared across ALL (B, T_slot, R_mme) since A.u_f8/A.u_s always have max_R=64 rows!
        std::array<std::array<std::array<std::unique_ptr<DirectPlan>, 4>, kNumBkt>, 2> full_waves;
        std::array<std::array<std::vector<std::unique_ptr<DirectPlan>>, kNumBkt>, 2> rem_waves;
        // Dedicated zero-PDMA host_code peeled starter waves `[bk][bi=0..1][cnt=1..kMaxStarter]` (reads PCIe bm_starter!)
        std::array<std::array<std::array<std::unique_ptr<DirectPlan>, kMaxStarter + 1u>, 2>, 2> starter_waves;
        // Double-buffered steady finalize plans keyed by `(T_total << 8) | R_mme`
        std::unordered_map<uint32_t, std::array<std::unique_ptr<DirectPlan>, 2>> fin_steady;
        bool warmed = false;
        void clear() {
            for (auto& b : full_waves) for (auto& bi : b) for (auto& p : bi) p.reset();
            for (auto& b : rem_waves) for (auto& bi : b) bi.clear();
            for (auto& b : starter_waves) for (auto& bi : b) for (auto& p : bi) p.reset();
            fin_steady.clear();
            warmed = false;
        }
    };
    V8AllMmePool v8_pool;
    struct BatchHybridQsaWay {
        std::array<std::unique_ptr<DirectPlan>, 10> qsa_pre_plans;  // [qi], qi=0..9 (owns btag_qsa_comp_k)
        std::array<std::vector<std::unique_ptr<DirectPlan>>, 10> qsa_v7_tail_plans; // owns V7 union chunk plans
        std::array<std::vector<DirectPlan*>, 10> qsa_v7_tail_ptrs;  // [union_chunks..., shared core qsa_p2_plan]
        // Legacy fallback only when !v3_gdn_on || !v3_ple_on (unused on V3/V4!)
        std::unique_ptr<DirectPlan> legacy_plan_l0;
        std::array<std::unique_ptr<DirectPlan>, 40> legacy_gdn_plans;
        bool bound_valid = false;
        uint64_t bound_arena = 0;
        uint64_t last_use = 0;
        std::array<int, 16> bound_sids{};
        std::array<int, 16> bound_buddy{};
        std::array<uint32_t, 16> bound_kv_caps{};
    };
    // Factored Hybrid chain caches (~10x fewer DirectPlans -> zero SCAL host_shared exhaustion!):
    //   - `hybrid_core_groups`: (plan_l0 + 29 GDN pre_plans + 10 QSA Phase-2), keyed ONLY by (B, T_slot, R_mme, is_spec)
    //   - `hybrid_head_plans`:  (1 head_plan), keyed ONLY by (B, T_slot, R_mme, use_topk64)
    //   - `hybrid_qsa_ways`:    (10 QSA pre_plans + union chunks), 1-way LRU
    //   - `batch_sparse_cores`: shared non-QSA backbone for non-hybrid sparse `batch_decode_chains_`
    std::unordered_map<uint64_t, std::unique_ptr<HybridCoreGroup>> hybrid_core_groups;
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>> hybrid_head_plans;
    std::unordered_map<uint64_t, std::vector<std::unique_ptr<BatchHybridQsaWay>>> hybrid_qsa_ways;
    std::unordered_map<uint64_t, std::unique_ptr<BatchSparseCore>> batch_sparse_cores;
    // Zero-patch V7 QSA Union Chunk plans shared across ALL (sparse_w, kv_cap, is_spec, hybrid vs bdec),
    // keyed ONLY by (B, T_slot, k_tiles)!
    using V7UnionChunkSet = std::array<std::vector<std::unique_ptr<DirectPlan>>, 10>;
    std::unordered_map<uint32_t, std::unique_ptr<V7UnionChunkSet>> v7_qsa_union_chunks;
    // Double-buffered (`parity = l & 1`) Hybrid MoE templates keyed by `(parity << 16) | (T_total << 8) | R_mme`!
    std::unordered_map<uint32_t, std::array<HybridMoeTemplate, kHybBuckets>> hybrid_moe_pool;
    std::unordered_map<uint32_t, uint64_t> hybrid_moe_last_use;

    ~DecodeV2Bank() {
        if (g_sram_pin_map_ptr == &sram_pin_map) g_sram_pin_map_ptr = nullptr;
        sram_pin_restore_plan.reset();
        lazy_flush_plans.clear();
        v8_pool.clear();
        hybrid_moe_pool.clear();
        hybrid_moe_last_use.clear();
        hybrid_qsa_ways.clear();
        batch_sparse_cores.clear();
        v7_qsa_union_chunks.clear();
        hybrid_head_plans.clear();
        hybrid_core_groups.clear();
        df_tap_plans.clear();
        batch_mtp_plans.clear();
        if (pcie_va != 0ull && rt_owner != nullptr) {
            rt_owner->unmap_host_pcie(pcie_va);
            pcie_va = 0ull;
        }
        if (pcie_raw != nullptr) {
            std::free(pcie_raw);
            pcie_raw = nullptr;
        }
    }

    struct HcFp8T {
        uint64_t up_mme    = 0;  // F8  [256, 8192] (MME layout for hc_up_f8 + Prefill!)
        uint64_t up_sint   = 0;  // F32 [8192]      (even64/odd64 interleaved col scales for opt_dec_v2_hc_mix_t8)
        uint64_t up_tpc    = 0;  // F8  [8192, 256] (Decode V7 transposed 4-branch-interleaved layout for 24-TPC!)
        uint64_t up_s_tpc  = 0;  // F32 [8192]      (Decode V7 [tile*512 + sub*256 + g*64 + j] scales for 24-TPC!)
    };
    // 0..39 = L0..L39.attn_hc, 40..79 = L0..L39.mlp_hc, 80 = final_hc
    std::array<HcFp8T, 81> hc{};
    uint64_t final_down_mme  = 0;  // F8  [8192, 256] MME layout for final_hc.down
    uint64_t final_down_sint = 0;  // F32 [256] interleaved scales for final_hc.down
    uint64_t final_down_s    = 0;  // F32 [256] linear scales for final_hc.down (inside same 4 KiB block!)

    bool active           = false;
    bool use_fp8_lm_head  = false;
    bool use_splitk_all   = false;
    bool use_v2_moe       = false;
    bool use_v2_moe_w2_n3 = false; // 24-TPC 3-way N-split T=1 w2 (100% bit-exact to w2_b256!)
    bool use_v2_moe_c8    = false; // Stage 2B: Pair-Mode c=1..3 w13/w2 + T=1 24-TPC k3+swiglu_w2 (100% bit-exact!)
    int  v2_moe_max_chunk = 0;     // 0=auto (Pure: 3 for T<=32, 4 for T>32; Hybrid: 4), or explicit 2..4 override!
    bool use_v2_hc_t8     = false; // T=1..8 MME FP8 hc_down_f8 + hc_up_f8 + 16*T-TPC hc_mix_t8 (100% bit-exact T1==T8!)
    bool use_v7_hc_tpc    = false; // Decode V7 Fused 24-TPC FP8 hc_down_silu_f8 + hc_up_mix_f8 (zero MME kicks!)
    uint32_t v7_hc_max_T  = 1u;    // Max T_total using v7_hc_tpc (default 1 -> C=1 T=1 only; MME beats TPC for T>=2!)
    bool use_v7_route_sh_t1 = false; // Decode V7 C=1 T=1 fused route+sh_act (zero serial 1-TPC barrier!)
    bool use_v2_par_norm  = false; // 4*T-TPC single-launch fixed-scale FP8 hc_comb_norm_par + moe_comb_norm_par
    float v2_hcd_inv_s    = 4.0f;  // fixed inv scale for x_norm -> x_norm_f8 (4.0 -> range +-60.0, scale 0.25)
    bool use_v2_qsa_union = false; // T=2..8 Exact Union-Block Batched MME QSA Attention
    int  v2_qsa_union_mode = 2;    // 0=dense only, 1=dense+sparse(T<=4,k3), 2=dense+sparse(T<=8, Block-4 SIMD overflow!)
    int  v2_qsa_union_kt8  = 3;    // k_tiles for sparse T=5..8 union (2, 3, or 4; 3=6144 toks + exact remainder!)
    bool use_v7_qsa_union_batch = false; // Decode V7 2-Bank Pipelined Batched Union-Gather MME FlashGQA (B>=2, T=4/8)!
    bool use_v7_idx_batch       = false; // Decode V7 Batched Single-Wave W=1024..8192 Indexer (1x 24-TPC single_topk)!
    bool use_v2_gdn_fused = false; // Fused 16-TPC GDN Conv+Scan (sequential BF16 bit-exact) + Fast Commit
    int  v2_fp8_out_mode  = 2;     // 0=BF16 out, 1=gdn_out_f8, 2=gdn_out_f8 + qsa_o_f8 (inv_s=8.0, 100% Test 1/2/3 PASS!)
    bool want_v2_hc       = false;
    bool use_v2_topk64    = false; // Stage 2B Target 4: 24-TPC GPU Top-64 + 31 KB bitset penalties (4 KB D2H!)
};

constexpr uint64_t kV2HcDownMBytes    = 8192ull * 256ull;          // 2.00 MiB
constexpr uint64_t kV2HcDownSBytes    = 4096ull;                   // 256*4B sint + 256*4B linear s aligned 4K
constexpr uint64_t kV2HcUpMmeBytes    = 8192ull * 256ull;          // 2.00 MiB
constexpr uint64_t kV2HcUpSiBytes     = 8192ull * 4ull;            // 32 KiB
constexpr uint64_t kV2HcBlockMmeBytes = kV2HcUpMmeBytes + kV2HcUpSiBytes;        // 2.03125 MiB (up_mme + up_sint)
constexpr uint64_t kV2HcBlockAllBytes = 2ull * kV2HcBlockMmeBytes;               // 4.0625 MiB  (MME + opt-in V7 TPC)
constexpr uint64_t kV2HcFinalExtra    = kV2HcDownMBytes + kV2HcDownSBytes;
inline uint64_t v2_hc_total_bytes(bool want_tpc) noexcept {
    return 81ull * (want_tpc ? kV2HcBlockAllBytes : kV2HcBlockMmeBytes) + kV2HcFinalExtra;
}

// Upload all 81 FP8 HC MME `up_mme`/`up_sint` (+ optional opt-in V7 TPC `up_tpc`/`up_s_tpc`) + `final_hc.down`
// into `hbm_base` (allocated at tail of `slots_hbm_arena_` -> destroyed before `sess_`, zero header churn!).
bool populate_decode_v2_hc_weights(DecodeV2Bank& bank,
                                   const Ep4wLoader& loader,
                                   DirectRuntime& rt,
                                   uint64_t hbm_base,
                                   bool verbose) {
    if (!bank.want_v2_hc) return false;
    const double t0 = now_us();
    const bool want_tpc = bank.use_v7_hc_tpc;
    const uint64_t blk_bytes = want_tpc ? kV2HcBlockAllBytes : kV2HcBlockMmeBytes;
    const uint64_t tot_bytes = v2_hc_total_bytes(want_tpc);
    std::array<std::string, 81> prefixes;
    for (int l = 0; l < int(NUM_LAYERS); ++l) {
        prefixes[size_t(l)]      = "L" + std::to_string(l) + ".attn_hc.";
        prefixes[size_t(40 + l)] = "L" + std::to_string(l) + ".mlp_hc.";
    }
    prefixes[80] = "final_hc.";

    for (size_t i = 0; i < 81; ++i) {
        if (!loader.has(prefixes[i] + "up.w") || !loader.has(prefixes[i] + "up.s")) return false;
    }
    if (!loader.has("final_hc.down.w") || !loader.has("final_hc.down.s")) return false;

    std::vector<uint8_t> staging(size_t(tot_bytes), 0);
    const int n_threads = 8;
    std::vector<std::thread> workers;
    workers.reserve(size_t(n_threads));
    for (int th = 0; th < n_threads; ++th) {
        workers.emplace_back([&, th]() {
            std::vector<float> raw_us(8192ull);
            std::vector<float> raw_ds(256ull);
            for (size_t i = size_t(th); i < 81; i += size_t(n_threads)) {
                uint8_t* blk        = staging.data() + i * size_t(blk_bytes);
                uint8_t* dst_up_mme = blk;
                float*   dst_up_si  = reinterpret_cast<float*>(blk + kV2HcUpMmeBytes);

                const auto* e_uw = loader.find_entry(prefixes[i] + "up.w");
                const auto* e_us = loader.find_entry(prefixes[i] + "up.s");
                loader.pread_entry(*e_uw, dst_up_mme);
                loader.pread_entry(*e_us, raw_us.data());

                for (size_t blk128 = 0; blk128 < 64; ++blk128) {
                    const float* sr = raw_us.data() + blk128 * 128ull;
                    float*       dr = dst_up_si + blk128 * 128ull;
                    for (size_t j = 0; j < 64; ++j) {
                        dr[j]      = sr[2 * j];
                        dr[64 + j] = sr[2 * j + 1];
                    }
                }
                if (want_tpc) {
                    uint8_t* dst_up_tpc   = blk + kV2HcBlockMmeBytes;
                    float*   dst_up_s_tpc = reinterpret_cast<float*>(dst_up_tpc + kV2HcUpMmeBytes);
                    // Pre-transpose & 4-branch-interleave `up_w` for opt-in V7 24-TPC `opt_dec_v7_hc_up_mix_f8`
                    for (size_t tile = 0; tile < 16; ++tile) {
                        for (size_t sub = 0; sub < 2; ++sub) {
                            const size_t w_off  = tile * 512ull + sub * 256ull;
                            const size_t c_base = tile * 128ull + sub * 64ull;
                            for (size_t g = 0; g < 4; ++g) {
                                const uint8_t* src_g = dst_up_mme + (g * 2048ull + c_base) * 256ull;
                                std::memcpy(dst_up_s_tpc + w_off + g * 64ull,
                                            raw_us.data() + g * 2048ull + c_base,
                                            64ull * sizeof(float));
                                for (size_t j = 0; j < 64; ++j) {
                                    const uint8_t* sr = src_g + j * 256ull;
                                    uint8_t*       dr = dst_up_tpc + w_off + 4ull * j + g;
                                    for (size_t k = 0; k < 256; ++k) {
                                        dr[k * 8192ull] = sr[k];
                                    }
                                }
                            }
                        }
                    }
                }
                if (i == 80) {
                    uint8_t* dst_fdn = staging.data() + 81ull * size_t(blk_bytes);
                    float*   dst_fsi = reinterpret_cast<float*>(dst_fdn + kV2HcDownMBytes);
                    loader.pread_entry(*loader.find_entry("final_hc.down.w"), dst_fdn);
                    loader.pread_entry(*loader.find_entry("final_hc.down.s"), raw_ds.data());
                    for (size_t blk128 = 0; blk128 < 2; ++blk128) {
                        const float* sr = raw_ds.data() + blk128 * 128ull;
                        float*       dr = dst_fsi + blk128 * 128ull;
                        for (size_t j = 0; j < 64; ++j) {
                            dr[j]      = sr[2 * j];
                            dr[64 + j] = sr[2 * j + 1];
                        }
                    }
                    std::memcpy(dst_fsi + 256ull, raw_ds.data(), 256ull * sizeof(float));
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    rt.upload_sync(staging.data(), hbm_base, size_t(tot_bytes));
    for (size_t i = 0; i < 81; ++i) {
        const uint64_t b = hbm_base + uint64_t(i) * blk_bytes;
        bank.hc[i].up_mme   = b;
        bank.hc[i].up_sint  = b + kV2HcUpMmeBytes;
        bank.hc[i].up_tpc   = want_tpc ? (b + kV2HcBlockMmeBytes) : 0ull;
        bank.hc[i].up_s_tpc = want_tpc ? (b + kV2HcBlockMmeBytes + kV2HcUpMmeBytes) : 0ull;
    }
    bank.final_down_mme  = hbm_base + 81ull * blk_bytes;
    bank.final_down_sint = bank.final_down_mme + kV2HcDownMBytes;
    bank.final_down_s    = bank.final_down_sint + 1024ull;
    bank.use_v2_hc_t8    = (bank.hc_mix_t8 != 0ull) && (bank.quant_u_f8 != 0ull);
    if (verbose) {
        std::printf("[qwen4_engine] Decode V2 FP8 HC weights uploaded: 81 blocks%s (%.2f MiB) in %.1f ms\n",
                    want_tpc ? " MME+TPC" : "",
                    double(tot_bytes) / double(1ull << 20), (now_us() - t0) * 1e-3);
    }
    return true;
}

void emit_v7_hc_tpc(DirectPlan& pl, SobBook& sb, const DecodeV2Bank& dec_v2,
                    uint64_t x_norm_f8, uint64_t x_norm_s, uint64_t x_norm,
                    uint64_t down_w, uint64_t down_s,
                    uint64_t up_w_tpc, uint64_t up_s_tpc,
                    uint64_t z_low_f32, uint64_t u_bf16, uint64_t tile_amax,
                    uint32_t T, uint32_t R_mme, int wait_sob, int sig_sob) {
    const uint32_t n_tb = (T + 7u) >> 3;
    const int s_dn = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> ts = {
            t2d(x_norm_f8, DType::F8,  HC_DIM,     R_mme),
            t2d(down_w,    DType::F8,  HC_DIM,     HC_LOWRANK),
            t2d(x_norm_s,  DType::F32, 64u,        R_mme),
            t1d(down_s,    DType::F32, HC_LOWRANK),
            t2d(z_low_f32, DType::F32, HC_LOWRANK, R_mme),
        };
        const std::array<uint32_t, 1> srfs = {T};
        add_tpc_tr(pl, sb, dec_v2.v7_hc_down_silu_f8, ts, srfs, 64u * n_tb, 24u, wait_sob, s_dn);
    }
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(z_low_f32, DType::F32,  HC_LOWRANK, R_mme),
            t2d(up_w_tpc,  DType::F8,   HC_DIM,     HC_LOWRANK),
            t1d(up_s_tpc,  DType::F32,  HC_DIM),
            t2d(x_norm,    DType::BF16, HC_DIM,     R_mme),
            t2d(u_bf16,    DType::BF16, H,          R_mme),
            t3d(tile_amax, DType::F32,  64u, 16u,   R_mme),
        };
        const std::array<uint32_t, 1> srfs = {T};
        add_tpc_tr(pl, sb, dec_v2.v7_hc_up_mix_f8, ts, srfs, 16u * n_tb, 24u, s_dn, sig_sob);
    }
}

std::mutex g_dec_v2_mu;
std::unordered_map<const DirectRuntime*, std::unique_ptr<DecodeV2Bank>> g_dec_v2_banks;

DecodeV2Bank* init_decode_v2(DirectRuntime& rt, const Qwen4EngineConfig& cfg) {
    g_cur_rt_ptr = &rt;
    auto bank = std::make_unique<DecodeV2Bank>();
    auto env_flag = [](const char* name, bool def_val) -> bool {
        const char* ev = std::getenv(name);
        if (!ev || !ev[0]) return def_val;
        return std::atoi(ev) != 0;
    };

    const bool enabled = env_flag("QWEN4_DEC_V2", true);
    if (enabled) {
        namespace fs = std::filesystem;
        std::vector<std::string> cands;
        if (!cfg.opt_tpc_dir.empty()) cands.push_back(cfg.opt_tpc_dir);
        if (!cfg.tpc_dir.empty()) {
            fs::path p(cfg.tpc_dir);
            if (!p.has_filename() || p.filename().empty()) p = p.parent_path();
            cands.push_back((p.parent_path() / "build_opt").string());
        }
        cands.push_back(fp8_path("kernels/build_opt"));

        std::string opt_dir;
        for (const auto& d : cands) {
            if (d.empty()) continue;
            std::error_code ec;
            if (fs::exists(fs::path(d) / "opt_dec_v2_qsa_merge.o", ec)) {
                opt_dir = d;
                break;
            }
        }
        auto try_load = [&](const char* fname) -> uint64_t {
            if (opt_dir.empty()) return 0ull;
            std::error_code ec;
            const fs::path fp = fs::path(opt_dir) / fname;
            if (!fs::exists(fp, ec)) return 0ull;
            return rt.load_tpc_elf(fp.string());
        };

        // Load 4 compact HC norm+mix+quant kernels CONSECUTIVELY (29.8 KiB < 32 KiB -> 1x L1I window!)
        bank->hc_comb_norm_par     = try_load("opt_dec_v2_hc_comb_norm_par.o");
        bank->moe_comb_norm_par    = try_load("opt_dec_v2_moe_comb_norm_par.o");
        bank->hc_mix_t8            = try_load("opt_dec_v2_hc_mix_t8.o");
        bank->quant_u_f8           = try_load("opt_dec_v2_quant_u_f8.o");
        bank->moe_route_lpt        = try_load("opt_dec_v2_moe_route_lpt.o");
        bank->moe_w2_n3_t1         = try_load("opt_dec_v2_moe_w2_n3_t1.o");
        bank->moe_w13_c8           = try_load("opt_dec_v2_moe_w13_c8.o");
        bank->moe_w2_c8            = try_load("opt_dec_v2_moe_w2_c8.o");
        bank->qsa_merge            = try_load("opt_dec_v2_qsa_merge.o");
        bank->qsa_union            = try_load("opt_dec_v2_qsa_union.o");
        bank->qsa_kv_gather        = try_load("opt_dec_v2_qsa_kv_gather.o");
        bank->qsa_masked_sm        = try_load("opt_dec_v2_qsa_masked_sm.o");
        bank->qsa_union_finalize   = try_load("opt_dec_v2_qsa_union_finalize.o");
        bank->gdn_conv_scan_bf16   = try_load("opt_dec_v2_gdn_conv_scan_bf16.o");
        bank->gdn_conv_commit_bf16 = try_load("opt_dec_v2_gdn_conv_commit_bf16.o");
        bank->topk64_bf16          = try_load("opt_topk64_bf16.o");
        bank->moe_lpt_b64          = try_load("opt_dec_v2_moe_lpt_b64.o");
        bank->v3_gdn_batch_bf16        = try_load("opt_dec_v3_gdn_batch_bf16.o");
        bank->v3_gdn_commit_batch_bf16 = try_load("opt_dec_v3_gdn_commit_batch_bf16.o");
        bank->v3_ple_batch             = try_load("opt_dec_v3_ple_batch.o");
        bank->v3_qsa_attn_b4_f8kv      = try_load("opt_dec_v3_qsa_attn_b4_f8kv.o");
        bank->v3_qsa_attn_b4           = try_load("opt_dec_v3_qsa_attn_b4.o");
        bank->v3_qsa_split_b4_f8kv     = try_load("opt_dec_v3_qsa_split_b4_f8kv.o");
        bank->v3_moe_route_sh          = try_load("opt_dec_v3_moe_route_sh.o");
        bank->v3_moe_hot_gather        = try_load("opt_dec_v3_moe_hot_gather.o");
        bank->v3_moe_hot_post          = try_load("opt_dec_v3_moe_hot_post.o");
        bank->v3_topk64_batch          = try_load("opt_dec_v3_topk64_batch.o");
        bank->v3_df_tap_gather         = try_load("opt_dec_v3_df_tap_gather.o");
        bank->v4_moe_route_pcie        = try_load("opt_dec_v4_moe_route_pcie.o");
        bank->v4_topk64_batch          = try_load("opt_dec_v4_topk64_batch.o");
        bank->v4_gdn_commit_batch_bf16 = try_load("opt_dec_v4_gdn_commit_batch_bf16.o");
        bank->v5_gdn_batch_wy          = try_load("opt_dec_v5_gdn_batch_wy.o");
        bank->v5_gdn_commit_batch_wy   = try_load("opt_dec_v5_gdn_commit_batch_wy.o");
        bank->v4_qsa_pre_batch_f8kv    = try_load("opt_dec_v4_qsa_pre_batch_f8kv.o");
        bank->v7_gdn_batch_zwrite_bf16 = try_load("opt_dec_v7_gdn_batch_zwrite_bf16.o");
        bank->v7_moe_hot_post_f32      = try_load("opt_dec_v7_moe_hot_post_f32.o");
        bank->v7_qsa_union_batch       = try_load("opt_dec_v7_qsa_union_batch.o");
        bank->v7_qsa_kv_gather_f8kv_batch = try_load("opt_dec_v7_qsa_kv_gather_f8kv_batch.o");
        bank->v7_qsa_union_finalize_batch_f8kv = try_load("opt_dec_v7_qsa_union_finalize_batch_f8kv.o");
        bank->v7_moe_comb_norm_tok     = try_load("opt_dec_v7_moe_comb_norm_tok.o");
        bank->v7_hc_down_silu_f8       = try_load("opt_dec_v7_hc_down_silu_f8.o");
        bank->v7_hc_up_mix_f8          = try_load("opt_dec_v7_hc_up_mix_f8.o");
        bank->v8_moe_gather            = try_load("opt_dec_v8_moe_gather.o");
        bank->v8_moe_swiglu_f8         = try_load("opt_dec_v8_moe_swiglu_f8.o");
        bank->v8_moe_comb_norm_tok     = try_load("opt_dec_v8_moe_comb_norm_tok.o");
        bank->v8_hyb_comb_norm_tok     = try_load("opt_dec_v8_hyb_comb_norm_tok.o");
        bank->v8_topk64_batch          = try_load("opt_dec_v8_topk64_batch.o");
        bank->v8_hc_mix_t8             = try_load("opt_dec_v8_hc_mix_t8.o");
        bank->v8_hc_silu_div4          = try_load("opt_dec_v8_hc_silu_div4.o");
        bank->v8_hc_mix_quant_f8       = try_load("opt_dec_v8_hc_mix_quant_f8.o");
        bank->v8_gdn_batch_wy_lazy     = try_load("opt_dec_v8_gdn_batch_wy_lazy.o");
        bank->v8_gdn_pre_batch         = try_load("opt_dec_v8_gdn_pre_batch.o");
        bank->v8_gdn_core_lazy         = try_load("opt_dec_v8_gdn_core_lazy.o");
        bank->v8_gdn_conv_commit       = try_load("opt_dec_v8_gdn_conv_commit.o");
        bank->v8_gdn_flush_lazy        = try_load("opt_dec_v8_gdn_flush_lazy.o");
        bank->v8_qsa_pre_batch_f8kv    = try_load("opt_dec_v8_qsa_pre_batch_f8kv.o");
        bank->v8_qsa_attn_mt_f8kv      = try_load("opt_dec_v8_qsa_attn_mt_f8kv.o");
        bank->v8_qsa_mme_gather        = try_load("opt_dec_v8_qsa_mme_gather.o");
        bank->v8_qsa_mme_sm            = try_load("opt_dec_v8_qsa_mme_sm.o");
        bank->v8_qsa_mme_fin           = try_load("opt_dec_v8_qsa_mme_fin.o");
        bank->v8_moe_w13_c8            = try_load("opt_dec_v8_moe_w13_c8.o");
        bank->v8_mtp_batch_ops         = try_load("opt_dec_v8_mtp_batch_ops.o");
        if (const char* mvs_ev = std::getenv("QWEN4_MTP_VOCAB_SLICES"); mvs_ev && mvs_ev[0]) {
            const int v = std::atoi(mvs_ev);
            if (v >= 0 && v <= 4) bank->mtp_vocab_slices = v;
        }
        {
            std::vector<std::string> opt_mme_cands;
            if (!cfg.mme_desc_dir.empty()) {
                fs::path p(cfg.mme_desc_dir);
                if (!p.has_filename() || p.filename().empty()) p = p.parent_path();
                opt_mme_cands.push_back((p.parent_path() / "mme_descs_opt").string());
            }
            opt_mme_cands.push_back(fp8_path("direct/mme_descs_opt"));
            for (const auto& d : opt_mme_cands) {
                std::error_code ec;
                if (fs::is_directory(fs::path(d) / "moe_w13_f8_m2_1eng", ec)) {
                    bank->mme_opt = std::make_unique<MmeCache>(d);
                    break;
                }
            }
        }

        bank->rt_owner         = &rt;
        bank->active           = true;
        bank->use_v3_gdn_batch = env_flag("QWEN4_DEC_V3_GDN_BATCH", true) && (bank->v3_gdn_batch_bf16 != 0ull);
        bank->use_v3_ple_batch = env_flag("QWEN4_DEC_V3_PLE_BATCH", true) && (bank->v3_ple_batch != 0ull);
        bank->use_v3_qsa_b4    = env_flag("QWEN4_DEC_V3_QSA_B4", true) &&
                                 (bank->v3_qsa_attn_b4_f8kv != 0ull) && (bank->v3_qsa_attn_b4 != 0ull);
        bank->use_v3_topk64_batch = env_flag("QWEN4_DEC_V3_TOPK64_BATCH", true) && (bank->v3_topk64_batch != 0ull);
        bank->use_v4_topk64_batch = bank->use_v3_topk64_batch &&
                                    env_flag("QWEN4_DEC_V4_TOPK64_BATCH", true) && (bank->v4_topk64_batch != 0ull);
        bank->use_v4_gdn_commit   = env_flag("QWEN4_DEC_V4_GDN_COMMIT", true) && (bank->v4_gdn_commit_batch_bf16 != 0ull);
        bank->use_v5_gdn_wy       = bank->use_v3_gdn_batch &&
                                    env_flag("QWEN4_DEC_V5_GDN_WY", false) &&
                                    (bank->v5_gdn_batch_wy != 0ull) &&
                                    (bank->v5_gdn_commit_batch_wy != 0ull);
        bank->use_v6_gdn_wy_c1    = bank->use_v5_gdn_wy &&
                                    env_flag("QWEN4_DEC_V6_GDN_WY_C1", false);
        bank->use_v6_gdn_zwrite_c1 = env_flag("QWEN4_DEC_V6_GDN_ZWRITE_C1", false) &&
                                     (bank->gdn_conv_commit_bf16 != 0ull);
        bank->use_v7_gdn_zwrite   = bank->use_v3_gdn_batch && !bank->use_v5_gdn_wy &&
                                    env_flag("QWEN4_DEC_V7_GDN_ZWRITE", true) &&
                                    (bank->v7_gdn_batch_zwrite_bf16 != 0ull) &&
                                    (bank->v4_gdn_commit_batch_bf16 != 0ull);
        bank->use_v7_gdn_zwrite_c1 = bank->use_v3_gdn_batch && !bank->use_v6_gdn_wy_c1 && !bank->use_v6_gdn_zwrite_c1 &&
                                     (bank->v7_gdn_batch_zwrite_bf16 != 0ull) &&
                                     (bank->v4_gdn_commit_batch_bf16 != 0ull) &&
                                     env_flag("QWEN4_DEC_V7_GDN_ZWRITE_C1", true);
        bank->use_v7_exact_hybrid_moe = env_flag("QWEN4_DEC_V7_EXACT_HYBRID_MOE", true) &&
                                        (bank->v7_moe_hot_post_f32 != 0ull);
        bank->use_v6_qsa_pre_batch = env_flag("QWEN4_DEC_V6_QSA_PRE_BATCH", true) &&
                                     (bank->v4_qsa_pre_batch_f8kv != 0ull);
        bank->use_v6_sram_pin      = env_flag("QWEN4_DEC_V6_SRAM_PIN", true);
        bank->use_v6_overlap_commit = env_flag("QWEN4_DEC_V6_OVERLAP_COMMIT", true);
        bank->use_v3_df_tap_gather = env_flag("QWEN4_DEC_V3_DF_TAP_GATHER", true) && (bank->v3_df_tap_gather != 0ull);
        // Default false for 100% bit-exact parity vs single-slot TPC MoE (MME vs TPC F32 tree order differs ~1e-6 -> router flips).
        // Set QWEN4_DEC_V3_HYBRID_MOE=1 to opt into Hybrid MME+TPC MoE (exact FP32+B256 via QWEN4_DEC_V7_EXACT_HYBRID_MOE=1).
        bank->use_v3_hybrid_moe = env_flag("QWEN4_DEC_V3_HYBRID_MOE", false) &&
                                  (bank->v3_moe_route_sh != 0ull) &&
                                  (bank->v3_moe_hot_gather != 0ull) &&
                                  (bank->v3_moe_hot_post != 0ull);
        bank->use_v4_async_hybrid = bank->use_v3_hybrid_moe &&
                                    env_flag("QWEN4_DEC_V4_ASYNC_HYBRID", true) &&
                                    (bank->v4_moe_route_pcie != 0ull);
        bank->use_v4_hyb_cost = env_flag("QWEN4_DEC_V4_HYB_COST", true);
        if (const char* hm_ev = std::getenv("QWEN4_DEC_V3_HYBRID_MOE_MIN_T"); hm_ev && hm_ev[0]) {
            const int v = std::atoi(hm_ev);
            if (v >= 8 && v <= 64) bank->v3_hybrid_min_T = uint32_t(v);
        }
        if (const char* hr_ev = std::getenv("QWEN4_DEC_V3_HYBRID_MME_RATIO"); hr_ev && hr_ev[0]) {
            const double v = std::strtod(hr_ev, nullptr);
            if (v >= -1.0 && v <= 0.90) {
                bank->v3_hybrid_mme_ratio = v;
                bank->v3_hybrid_mme_ratio_set = true;
            }
        }
        if (const char* mu_ev = std::getenv("QWEN4_DEC_V4_HYB_MME_US"); mu_ev && mu_ev[0]) {
            const double v = std::strtod(mu_ev, nullptr);
            if (v >= 0.3 && v <= 20.0) {
                bank->v4_hyb_mme_us = v;
                bank->v4_hyb_mme_us_set = true;
            }
        }
        {
            // Always map 256 KiB host PCIe slab (used by Zero-DMA argmax output, Hybrid ctrl/topk, and V8 All-MME)
            void* raw = nullptr;
            if (::posix_memalign(&raw, 4096u, DecodeV2Bank::kPcieSlabBytes) == 0 && raw != nullptr) {
                std::memset(raw, 0, DecodeV2Bank::kPcieSlabBytes);
                const uint64_t va = rt.map_host_pcie(raw, DecodeV2Bank::kPcieSlabBytes);
                if (va != 0ull) {
                    bank->pcie_raw = raw;
                    bank->pcie_va  = va;
                } else {
                    std::free(raw);
                    bank->use_v3_hybrid_moe = false;
                }
            } else {
                bank->use_v3_hybrid_moe = false;
            }
        }
        bank->use_v8_pcie_arg_out = (bank->pcie_va != 0ull) && env_flag("QWEN4_DEC_V8_PCIE_ARG_OUT", true);
        bank->v8_all_host_code = env_flag("QWEN4_DEC_V8_ALL_HOST_CODE", false);
        bank->v8_c1_enable     = env_flag("QWEN4_DEC_V8_C1", false);
        if (const char* mm_ev = std::getenv("QWEN4_DEC_V8_MOE_MODE"); mm_ev && mm_ev[0]) {
            bank->v8_moe_mode = std::atoi(mm_ev);
        }
        if (const char* mv_ev = std::getenv("QWEN4_DEC_V8_MIN_T"); mv_ev && mv_ev[0]) {
            const int v = std::atoi(mv_ev);
            if (v >= 1 && v <= 64) bank->v8_min_T = uint32_t(v);
        }
        if (const char* sk_ev = std::getenv("QWEN4_DEC_V8_STARTER_K"); sk_ev && sk_ev[0]) {
            const int v = std::atoi(sk_ev);
            if (v >= 0 && v <= int(DecodeV2Bank::V8AllMmePool::kMaxStarter)) bank->v8_starter_k = uint32_t(v);
        }
        bank->v8_hyb_pair = bank->use_v3_hybrid_moe &&
                            !bank->use_v7_exact_hybrid_moe &&
                            env_flag("QWEN4_DEC_V8_HYB_PAIR", true) &&
                            (bank->mme_opt != nullptr) &&
                            bank->mme_opt->has("moe_w13_f8_m4_1eng") &&
                            bank->mme_opt->has("moe_w2_f8_m4_1eng") &&
                            bank->mme_opt->has("moe_w13_f8_m32_1eng") &&
                            bank->mme_opt->has("moe_w2_f8_m32_1eng");
        if (bank->v8_hyb_pair && !bank->v4_hyb_mme_us_set) {
            bank->v4_hyb_mme_us = 0.95;
        }
        bank->use_v8_hyb_zero_scatter = bank->v8_hyb_pair &&
                                        env_flag("QWEN4_DEC_V8_HYB_ZERO_SCATTER", true) &&
                                        (bank->v8_hyb_comb_norm_tok != 0ull);
        bank->use_v8_hyb_2bank        = bank->v8_hyb_pair &&
                                        env_flag("QWEN4_DEC_V8_HYB_2BANK", true);
        bank->use_v8_hyb_pcie_ctrl    = bank->use_v3_hybrid_moe && (bank->pcie_va != 0ull) &&
                                        env_flag("QWEN4_DEC_V8_HYB_PCIE_CTRL", true);
        bank->v8_hyb_host_code        = bank->use_v3_hybrid_moe &&
                                        env_flag("QWEN4_DEC_V8_HYB_HOST_CODE", true);
        bank->use_v8_hyb_sw_first     = bank->use_v8_hyb_2bank &&
                                        env_flag("QWEN4_DEC_V8_HYB_SW_FIRST", false);
        bank->use_v8_hyb_starter      = bank->use_v8_hyb_2bank && (bank->pcie_va != 0ull) &&
                                        bank->use_v4_async_hybrid &&
                                        env_flag("QWEN4_DEC_V8_HYB_STARTER", false);
        if (bank->use_v8_hyb_starter) {
            bank->v8_hyb_host_code = false;
        }
        bank->v8_hyb_starter_n        = 0u;  // 0 = auto balanced mid (n_hot/2)
        if (const char* sn = std::getenv("QWEN4_DEC_V8_HYB_STARTER_N"); sn && sn[0]) {
            const int v = std::atoi(sn);
            if (v >= 4 && v <= 64) bank->v8_hyb_starter_n = uint32_t((v + 1) & ~1);
        }
        bank->use_v8_early_route      = bank->use_v4_async_hybrid &&
                                        env_flag("QWEN4_DEC_V8_EARLY_ROUTE", true);
        bank->use_v8_tiled_lm_head    = env_flag("QWEN4_DEC_V8_TILED_LM_HEAD", true);
        bank->use_v8_l0_hybrid        = bank->v8_hyb_pair &&
                                        bank->use_v4_async_hybrid &&
                                        env_flag("QWEN4_DEC_V8_L0_HYBRID", true);
        bank->use_v8_hc_mix_quant     = env_flag("QWEN4_DEC_V8_HC_MIX_QUANT", true) &&
                                        (bank->v8_hc_mix_quant_f8 != 0ull);
        if (const char* hmt = std::getenv("QWEN4_DEC_V8_HC_MIX_MIN_T"); hmt && hmt[0]) {
            const int v = std::atoi(hmt);
            if (v >= 1 && v <= 64) bank->v8_hc_mix_min_T = uint32_t(v);
        }
        bank->use_v8_hc_lut = !bank->use_v7_exact_hybrid_moe &&
                              (bank->use_v3_hybrid_moe || bank->use_v5_gdn_wy) &&
                              env_flag("QWEN4_DEC_V8_HC_LUT", false) &&
                              (bank->v8_hc_mix_t8 != 0ull) &&
                              (bank->v8_hc_silu_div4 != 0ull);
        if (bank->use_v8_hc_lut) {
            bank->hc_mix_t8 = bank->v8_hc_mix_t8;
        }
        bank->use_v8_moe_w13_lut = !bank->use_v7_exact_hybrid_moe &&
                                   (bank->use_v3_hybrid_moe || bank->use_v5_gdn_wy) &&
                                   env_flag("QWEN4_DEC_V8_MOE_W13_LUT", false) &&
                                   (bank->v8_moe_w13_c8 != 0ull);
        if (bank->use_v8_moe_w13_lut) {
            bank->moe_w13_c8 = bank->v8_moe_w13_c8;
        }
        bank->use_v8_lazy_gdn = bank->use_v5_gdn_wy &&
                                bank->use_v3_gdn_batch &&
                                env_flag("QWEN4_DEC_V8_LAZY_GDN", true) &&
                                (bank->v8_gdn_batch_wy_lazy != 0ull) &&
                                (bank->v8_gdn_conv_commit != 0ull) &&
                                (bank->v8_gdn_flush_lazy != 0ull);
        bank->use_v8_lazy_sram_qkvz = bank->use_v8_lazy_gdn &&
                                      env_flag("QWEN4_DEC_V8_LAZY_SRAM_QKVZ", true);
        bank->use_v8_gdn_split = bank->use_v8_lazy_gdn && bank->use_v8_lazy_sram_qkvz &&
                                 env_flag("QWEN4_DEC_V8_GDN_SPLIT", true) &&
                                 (bank->v8_gdn_pre_batch != 0ull) &&
                                 (bank->v8_gdn_core_lazy != 0ull);
        bank->use_v8_c1_lazy_gdn = bank->use_v8_gdn_split &&
                                   env_flag("QWEN4_DEC_V8_C1_LAZY_GDN", false);
        bank->use_v8_qsa_pre   = bank->use_v6_qsa_pre_batch &&
                                 env_flag("QWEN4_DEC_V8_QSA_PRE", true) &&
                                 (bank->v8_qsa_pre_batch_f8kv != 0ull);
        bank->use_v8_qsa_mt    = bank->use_v3_qsa_b4 &&
                                 env_flag("QWEN4_DEC_V8_QSA_MT", false) &&
                                 (bank->v8_qsa_attn_mt_f8kv != 0ull);
        const bool def_qsa_mme = bank->use_v3_hybrid_moe && !bank->use_v7_exact_hybrid_moe;
        bank->use_v8_qsa_mme   = env_flag("QWEN4_DEC_V8_QSA_MME", def_qsa_mme) &&
                                 bank->use_v6_qsa_pre_batch &&
                                 (bank->mme_opt != nullptr) &&
                                 (bank->v8_qsa_mme_gather != 0ull) &&
                                 (bank->v8_qsa_mme_sm != 0ull) &&
                                 (bank->v8_qsa_mme_fin != 0ull) &&
                                 bank->mme_opt->has("qsa_dense_qk_b16_M32_P256") &&
                                 bank->mme_opt->has("qsa_dense_pv_b16_M32_P256");
        bank->use_v8_c1_hyb = bank->v8_hyb_pair &&
                              bank->use_v4_async_hybrid &&
                              env_flag("QWEN4_DEC_V8_C1_HYB", false);
        if (const char* c1mt = std::getenv("QWEN4_DEC_V8_C1_HYB_MIN_T"); c1mt && c1mt[0]) {
            const int v = std::atoi(c1mt);
            if (v >= 4 && v <= 8) bank->v8_c1_hyb_min_T = uint32_t(v);
        }
        const bool v8_all_ready = bank->use_v3_hybrid_moe &&
                                  bank->use_v4_async_hybrid &&
                                  !bank->use_v7_exact_hybrid_moe &&
                                  (bank->pcie_va != 0ull) &&
                                  (bank->v8_moe_gather != 0ull) &&
                                  (bank->v8_moe_swiglu_f8 != 0ull) &&
                                  (bank->v8_moe_comb_norm_tok != 0ull) &&
                                  (bank->mme_opt != nullptr) &&
                                  bank->mme_opt->has("moe_w13_f8_m2_1eng") &&
                                  bank->mme_opt->has("moe_w2_f8_m2_1eng") &&
                                  bank->mme_opt->has("moe_w13_f8_m64_1eng") &&
                                  bank->mme_opt->has("moe_w2_f8_m64_1eng");
        const char* v8_all_ev = std::getenv("QWEN4_DEC_V8_ALL_MME_MOE");
        if (v8_all_ev && v8_all_ev[0]) {
            bank->use_v8_all_mme_moe = v8_all_ready && (std::atoi(v8_all_ev) != 0);
            bank->v8_all_mme_auto    = false;
        } else {
            // Auto-dispatch: V8 All-MME on B=16 K=0 (T=16 non-spec, -1.47 ms win!), Hybrid V8.2 elsewhere!
            bank->use_v8_all_mme_moe = false;
            bank->v8_all_mme_auto    = v8_all_ready;
        }
        bank->use_fp8_lm_head  = env_flag("QWEN4_DEC_V2_FP8_LM_HEAD", true);
        bank->use_splitk_all   = env_flag("QWEN4_DEC_V2_SPLITK_ALL", true) && (bank->qsa_merge != 0ull);
        bank->use_v2_qsa_union = env_flag("QWEN4_DEC_V2_QSA_UNION", true) &&
                                 (bank->qsa_union != 0ull) &&
                                 (bank->qsa_kv_gather != 0ull) &&
                                 (bank->qsa_masked_sm != 0ull) &&
                                 (bank->qsa_union_finalize != 0ull);
        bank->use_v7_qsa_union_batch = env_flag("QWEN4_DEC_V7_QSA_UNION_BATCH", true) &&
                                       (bank->v7_qsa_union_batch != 0ull) &&
                                       (bank->v7_qsa_kv_gather_f8kv_batch != 0ull) &&
                                       (bank->qsa_masked_sm != 0ull) &&
                                       (bank->v7_qsa_union_finalize_batch_f8kv != 0ull);
        bank->use_v7_idx_batch       = env_flag("QWEN4_DEC_V7_IDX_BATCH", true);
        if (const char* um_ev = std::getenv("QWEN4_DEC_V2_QSA_UNION_MODE"); um_ev && um_ev[0]) {
            bank->v2_qsa_union_mode = std::atoi(um_ev);
        }
        if (const char* kt_ev = std::getenv("QWEN4_DEC_V2_QSA_UNION_KT8"); kt_ev && kt_ev[0]) {
            const int v = std::atoi(kt_ev);
            if (v >= 2 && v <= 4) bank->v2_qsa_union_kt8 = v;
        }
        bank->use_v2_gdn_fused = env_flag("QWEN4_DEC_V2_GDN_FUSED", true) &&
                                 (bank->gdn_conv_scan_bf16 != 0ull);
        if (const char* fo_ev = std::getenv("QWEN4_DEC_V2_FP8_OUT"); fo_ev && fo_ev[0]) {
            bank->v2_fp8_out_mode = std::atoi(fo_ev);
        }
        bank->use_v2_moe       = env_flag("QWEN4_DEC_V2_MOE", true) && (bank->moe_route_lpt != 0ull);
        bank->use_v2_moe_w2_n3 = env_flag("QWEN4_DEC_V2_MOE_W2_N3", true) && (bank->moe_w2_n3_t1 != 0ull);
        bank->use_v2_moe_c8    = env_flag("QWEN4_DEC_V2_MOE_C8", true) &&
                                 (bank->moe_w13_c8 != 0ull) &&
                                 (bank->moe_w2_c8 != 0ull);
        if (const char* mc_ev = std::getenv("QWEN4_DEC_V2_MOE_MAX_CHUNK"); mc_ev && mc_ev[0]) {
            const int v = std::atoi(mc_ev);
            if (v >= 2 && v <= 4) bank->v2_moe_max_chunk = v;
        }
        bank->want_v2_hc       = env_flag("QWEN4_DEC_V2_HC", true) &&
                                 (bank->hc_mix_t8 != 0ull) &&
                                 (bank->quant_u_f8 != 0ull);
        bank->use_v7_hc_tpc    = bank->want_v2_hc && env_flag("QWEN4_DEC_V7_HC_TPC", false) &&
                                 (bank->v7_hc_down_silu_f8 != 0ull) &&
                                 (bank->v7_hc_up_mix_f8 != 0ull);
        if (const char* mt_ev = std::getenv("QWEN4_DEC_V7_HC_MAX_T"); mt_ev && mt_ev[0]) {
            const int v = std::atoi(mt_ev);
            if (v >= 1 && v <= 64) bank->v7_hc_max_T = uint32_t(v);
        }
        bank->use_v7_route_sh_t1 = env_flag("QWEN4_DEC_V7_ROUTE_SH_T1", true);
        bank->use_v2_par_norm  = env_flag("QWEN4_DEC_V2_PAR_NORM", true) &&
                                 (bank->hc_comb_norm_par != 0ull) &&
                                 (bank->moe_comb_norm_par != 0ull);
        if (const char* hs_ev = std::getenv("QWEN4_DEC_V2_HCD_INV_S"); hs_ev && hs_ev[0]) {
            const float v = std::strtof(hs_ev, nullptr);
            if (v > 0.0f) bank->v2_hcd_inv_s = v;
        }
        bank->use_v2_topk64    = env_flag("QWEN4_DEC_V2_TOPK64", true) && (bank->topk64_bf16 != 0ull);
    }

    std::lock_guard<std::mutex> lk(g_dec_v2_mu);
    auto* raw = bank.get();
    g_dec_v2_banks[&rt] = std::move(bank);
    return raw;
}

DecodeV2Bank* get_decode_v2(const DirectRuntime* rt) {
    if (!rt) return nullptr;
    std::lock_guard<std::mutex> lk(g_dec_v2_mu);
    auto it = g_dec_v2_banks.find(rt);
    return (it != g_dec_v2_banks.end()) ? it->second.get() : nullptr;
}

void init_decode_v6_sram_pins(DecodeV2Bank& dv2,
                              synDeviceId dev_id,
                              DirectRuntime& rt,
                              const Qwen4ModelWeights& W,
                              const DecodeSramLayout& A,
                              uint64_t copy_kernel_isa,
                              bool verbose) {
    if (!dv2.use_v6_sram_pin || copy_kernel_isa == 0ull) {
        dv2.use_v6_sram_pin = false;
        return;
    }
    const uint64_t pin_base = align_up(A.mtp_draft_toks + 6ull * 256ull, 4096ull);
    const uint64_t pin_end  = A.tap_u[0];
    if (pin_end <= pin_base + 16384ull) {
        dv2.use_v6_sram_pin = false;
        return;
    }
    // Round budget down to exact 16 KiB (8192 BF16) row boundary for 24-TPC burst copy!
    const uint64_t budget = (pin_end - pin_base) & ~16383ull;

    struct PinSpan { uint64_t hbm_src; uint64_t off; uint64_t bytes; };
    std::vector<PinSpan> spans;
    spans.reserve(512);
    uint64_t off = 0ull;

    auto add_pin = [&](uint64_t hbm_addr, uint64_t bytes) -> bool {
        if (hbm_addr == 0ull || bytes == 0ull) return false;
        if (dv2.sram_pin_map.count(hbm_addr)) return true;
        const uint64_t al = align_up(bytes, 256ull);
        if (off + al > budget) return false;
        dv2.sram_pin_map[hbm_addr] = pin_base + off;
        spans.push_back({hbm_addr, off, bytes});
        off += al;
        return true;
    };

    // Priority 1: HC up scales, HC norms, GDN/QSA/MoE scales, norms, decays, GDN conv1d, PLE weights (~9.7 MiB)
    for (size_t i = 0; i < 81; ++i) {
        add_pin(dv2.hc[i].up_sint, 8192ull * 4ull);
    }
    for (int l = 0; l < int(NUM_LAYERS); ++l) {
        const auto& lw = W.layers[size_t(l)];
        add_pin(lw.attn_hc.norm.addr, 8192ull * 4ull);
        add_pin(lw.mlp_hc.norm.addr,  8192ull * 4ull);
        if (lw.attn_hc.down.has_fp8()) add_pin(lw.attn_hc.down.s_int.addr, 256ull * 4ull);
        if (lw.mlp_hc.down.has_fp8())  add_pin(lw.mlp_hc.down.s_int.addr,  256ull * 4ull);
        add_pin(lw.moe.sh_gate.addr,  2048ull * 4ull);
        if (lw.moe.sh_w13.has_fp8()) add_pin(lw.moe.sh_w13.s_int.addr, 1024ull * 4ull);
        if (!is_full_attn_layer(l)) {
            add_pin(lw.gdn.norm.addr,      128ull * 4ull);
            add_pin(lw.gdn.neg_exp_A.addr, 32ull * 4ull);
            add_pin(lw.gdn.dt_bias.addr,   32ull * 4ull);
            if (lw.gdn.out.has_fp8())  add_pin(lw.gdn.out.s.addr,      2048ull * 4ull);
            if (lw.gdn.qkvz.has_fp8()) add_pin(lw.gdn.qkvz.s_int.addr, 12288ull * 4ull);
            add_pin(lw.gdn.conv1d.addr,    4ull * 8192ull * 2ull);
        } else {
            add_pin(lw.qsa.q_norm.addr,     256ull * 4ull);
            add_pin(lw.qsa.k_norm.addr,     256ull * 4ull);
            add_pin(lw.qsa.idx_q_norm.addr, 128ull * 4ull);
            add_pin(lw.qsa.idx_k_norm.addr, 128ull * 4ull);
            if (lw.qsa.o.has_fp8())   add_pin(lw.qsa.o.s.addr,   2048ull * 4ull);
            if (lw.qsa.qkv.has_fp8()) add_pin(lw.qsa.qkv.s.addr, 9216ull * 4ull);
        }
    }
    add_pin(W.final_hc.norm.addr, 8192ull * 4ull);
    add_pin(dv2.final_down_sint,  256ull * 4ull);
    if (W.mtp.loaded) {
        add_pin(W.mtp.pre_fc_norm_emb.addr, 2048ull * 4ull);
        add_pin(W.mtp.pre_fc_norm_hid.addr, 8192ull * 4ull);
        add_pin(W.mtp.final_hc.norm.addr,   8192ull * 4ull);
        const auto& mlw = W.mtp.layer;
        add_pin(mlw.attn_hc.norm.addr,      8192ull * 4ull);
        add_pin(mlw.mlp_hc.norm.addr,       8192ull * 4ull);
        if (mlw.attn_hc.down.has_fp8()) add_pin(mlw.attn_hc.down.s_int.addr, 256ull * 4ull);
        if (mlw.mlp_hc.down.has_fp8())  add_pin(mlw.mlp_hc.down.s_int.addr,  256ull * 4ull);
        add_pin(mlw.qsa.q_norm.addr,        256ull * 4ull);
        add_pin(mlw.qsa.k_norm.addr,        256ull * 4ull);
        add_pin(mlw.qsa.idx_q_norm.addr,    128ull * 4ull);
        add_pin(mlw.qsa.idx_k_norm.addr,    128ull * 4ull);
        if (mlw.qsa.qkv.has_fp8())      add_pin(mlw.qsa.qkv.s.addr, 9216ull * 4ull);
        if (mlw.qsa.o.has_fp8())        add_pin(mlw.qsa.o.s.addr,   2048ull * 4ull);
        add_pin(mlw.moe.sh_gate.addr,       2048ull * 4ull);
        if (mlw.moe.sh_w13.has_fp8())   add_pin(mlw.moe.sh_w13.s_int.addr, 1024ull * 4ull);
        add_pin(mlw.attn_hc.inj.addr,       4ull * 8192ull * 2ull);
        add_pin(mlw.mlp_hc.inj.addr,        4ull * 8192ull * 2ull);
    }
    {
        const auto& pw = W.layers[PLE_LAYER].ple;
        add_pin(pw.norm_key.addr,   8192ull * 4ull);
        add_pin(pw.norm_query.addr, 8192ull * 4ull);
        add_pin(pw.norm_conv.addr,  8192ull * 4ull);
        add_pin(pw.conv1d.addr,     4ull * 8192ull * 2ull);
    }

    // Priority 2: 80 x hc.inj (64 KiB each = 5.00 MiB) — fills remaining SRAM window up to tap_u[0]!
    for (int l = 0; l < int(NUM_LAYERS); ++l) {
        const auto& lw = W.layers[size_t(l)];
        add_pin(lw.attn_hc.inj.addr, 4ull * 8192ull * 2ull);
        add_pin(lw.mlp_hc.inj.addr,  4ull * 8192ull * 2ull);
    }

    const uint64_t total_bytes = align_up(off, 16384ull);
    if (total_bytes == 0ull || total_bytes > budget) {
        dv2.sram_pin_map.clear();
        dv2.use_v6_sram_pin = false;
        return;
    }

    const double t0 = now_us();
    dv2.sram_pin_hbm_mirror = DeviceMem(dev_id, static_cast<size_t>(total_bytes));
    dv2.sram_pin_base  = pin_base;
    dv2.sram_pin_bytes = total_bytes;

    std::vector<DirectRuntime::CopySpan> ops;
    ops.reserve(spans.size());
    for (const auto& sp : spans) {
        ops.push_back({sp.hbm_src, dv2.sram_pin_hbm_mirror.addr() + sp.off, sp.bytes});
    }
    rt.copy_batch_sync(ops);

    // Build reusable 24-TPC burst restore plan (`opt_dec_gdn_commit_bf16` mode=1: ~8 us for 14.7 MiB!)
    const uint32_t n_rows = uint32_t(total_bytes / 16384ull);
    auto pl = std::make_unique<DirectPlan>(rt);
    const std::array<DirectTpcTensor, 3> ts = {
        t2d(dv2.sram_pin_hbm_mirror.addr(), DType::BF16, 8192u, n_rows),
        t2d(pin_base,                       DType::BF16, 8192u, n_rows),
        t2d(A.dummy_s,                      DType::F32,  64u,   1u),
    };
    const std::array<uint32_t, 2> srf = {0u, 1u};
    pl->add_tpc(copy_kernel_isa, ts, srf, n_rows, 24u, -1, 0u, -1, 0xfu);
    pl->prepare();
    const double r_us = pl->run();
    dv2.sram_pin_restore_plan = std::move(pl);
    dv2.sram_pin_valid = true;
    dv2.last_decode_slot_pos.fill(0u);
    g_sram_pin_map_ptr = &dv2.sram_pin_map;

    if (verbose) {
        std::printf("[qwen4_engine] Decode V6 SRAM Pinning: %zu tensors (%.2f / %.2f MiB @ SRAM [%.2f..%.2f MiB]) init=%.1f ms restore=%.1f us\n",
                    spans.size(),
                    double(total_bytes) / double(1ull << 20),
                    double(budget) / double(1ull << 20),
                    double(pin_base - rt.sram_base()) / double(1ull << 20),
                    double(pin_base + total_bytes - rt.sram_base()) / double(1ull << 20),
                    (now_us() - t0) * 1e-3, r_us);
    }
}

inline void ensure_sram_pins_valid(DecodeV2Bank* dv2,
                                   const std::vector<Qwen4SlotState>& slots,
                                   bool gdn_bf16_active) {
    if (!dv2 || !dv2->use_v6_sram_pin || !dv2->sram_pin_restore_plan) return;
    bool dirty = !dv2->sram_pin_valid;
    const size_t n = std::min<size_t>(slots.size(), dv2->last_decode_slot_pos.size());
    for (size_t i = 0; i < n; ++i) {
        if (slots[i].pos != dv2->last_decode_slot_pos[i]) dirty = true;
        if (gdn_bf16_active && slots[i].pos > 0u && slots[i].gdn_bf16_synced_pos != slots[i].pos) dirty = true;
    }
    if (dirty) {
        (void)dv2->sram_pin_restore_plan->run();
        dv2->sram_pin_valid = true;
        for (size_t i = 0; i < n; ++i) dv2->last_decode_slot_pos[i] = slots[i].pos;
    }
}

inline void record_decode_slot_pos(DecodeV2Bank* dv2, int slot_id, uint32_t pos) noexcept {
    if (dv2 && slot_id >= 0 && size_t(slot_id) < dv2->last_decode_slot_pos.size()) {
        dv2->last_decode_slot_pos[size_t(slot_id)] = pos;
    }
}

// Unified decode/MTP sparse QSA indexer emitter:
//   - Fast Path (`opt_idx_bf16`): BF16->BF16 MME + fused 1-pass `opt_idx_single_topk` (`<= 64K ctx`)
//     or ping-pong 2-tile `opt_idx_reduce_u16` + 64 KiB VLM-resident `opt_idx_topk_u16` (`64K..128K ctx`)!
//   - Graceful Fallback (`QWEN4_DISABLE_OPT_IDX_DEC=1` or unsupported `R_mme` bucket): legacy F32 indexer.
int emit_decode_sparse_indexer(
    DirectPlan& pl, SobBook& sb, int s_pre,
    const Qwen4KernelBank& kb, MmeCache& mme, OptIdxDecBank* opt_idx,
    const DecodeSramLayout& A, uint64_t comp_k_addr, uint32_t comp_cap_alloc,
    uint64_t pos_addr, uint32_t T, uint32_t R_mme, uint32_t idx_tiles_raw,
    std::vector<SlotPatchEntry>* patch_log = nullptr, uint16_t plan_idx = 0u, int qi = 0)
{
    const uint32_t idx_tiles = idx_tiles_raw & 0x7FFFu;  // bit 15 = dense Split-K sentinel (0x8000u)
    if (idx_tiles == 0u) return s_pre;

    const uint32_t n_blks_need = idx_tiles * 4096u;
    if (opt_idx != nullptr && opt_idx->available && T <= 8u && R_mme <= 8u) {
        // Case V4: 24-TPC Split-Tile Dual-Squeeze Streaming Indexer (`opt_dec_v4_idx_tile_top512` + `merge_top512`)!
        // Covers >= v4_min_n_cap (default 32,768 = 64K..1M ctx, or 16,384 = 32K..1M ctx) with 3x24-TPC tile parallelism!
        if (opt_idx->use_v4_idx) {
            constexpr uint32_t W_st = 16384u;
            const std::string mn_st = "idx_score_bf16_R" + std::to_string(R_mme) + "_W16384";
            const uint32_t n_wtiles_st = std::max<uint32_t>(1u, (n_blks_need + W_st - 1u) / W_st);
            const uint32_t N_cap_st    = n_wtiles_st * W_st;
            if (N_cap_st >= opt_idx->v4_min_n_cap && opt_idx->mme_idx.has(mn_st) &&
                N_cap_st <= comp_cap_alloc && n_wtiles_st <= 16u) {
                const uint32_t n_splits = (n_wtiles_st <= 5u && T <= 8u) ? 3u
                                        : ((n_wtiles_st <= 8u && T <= 12u) ? 2u : 1u);
                const auto& m_idx = opt_idx->mme_idx.get(mn_st);
                const uint64_t dots_buf[2] = { A.idx_dots, A.idx_dots + 1024ull * 1024ull };
                const uint32_t n_cand      = n_wtiles_st * n_splits * QSA_IDX_BLOCKS;
                const uint64_t cand_ord    = A.idx_scores;
                const uint64_t cand_ids    = A.idx_scores + align_up(uint64_t(R_mme) * n_cand * 4ull, 4096ull);
                int buf_free[2] = { s_pre, s_pre };
                int s_last_rd   = s_pre;
                for (uint32_t tl = 0u; tl < n_wtiles_st; ++tl) {
                    const int b = int(tl & 1u);
                    const uint32_t b0 = tl * W_st;
                    const uint64_t boff = uint64_t(b0) * QSA_IDX_D * 2ull;
                    const int s_md = sb.alloc();
                    const int s_rd = sb.alloc();
                    const int btag = patch_log ? stag_qsa_comp_kt(qi, tl) : -1;
                    add_mme_tr(pl, sb, m_idx, A.idx_q,
                               comp_k_addr + boff,
                               dots_buf[b], buf_free[b], s_md, {-1, btag, -1, -1});
                    record_slot_patch(patch_log, plan_idx, btag, SlotPatchKind::QsaCompK, qi, boff);
                    const std::array<DirectTpcTensor, 4> tts = {
                        t3d(dots_buf[b], DType::BF16, W_st, QSA_IDX_HQ, R_mme),
                        t1d(pos_addr,    DType::I32,  R_mme),
                        t2d(cand_ord,    DType::I32,  n_cand, R_mme),
                        t2d(cand_ids,    DType::I32,  n_cand, R_mme),
                    };
                    const std::array<uint32_t, 5> tsr = {
                        f32_bits(kIdxScale), b0, tl * n_splits * QSA_IDX_BLOCKS, T, n_splits
                    };
                    add_tpc_tr(pl, sb, opt_idx->v4_tile_top512, tts, tsr, T * n_splits, 24u, s_md, s_rd);
                    buf_free[b] = s_rd;
                    s_last_rd   = s_rd;
                }
                const int s_sel = sb.alloc();
                const std::array<DirectTpcTensor, 6> mts = {
                    t2d(cand_ord,   DType::I32, n_cand, R_mme),
                    t2d(cand_ids,   DType::I32, n_cand, R_mme),
                    t1d(pos_addr,   DType::I32, R_mme),
                    t2d(A.blk_ids,  DType::I32, QSA_IDX_BLOCKS, R_mme),
                    t1d(A.sel_lens, DType::I32, R_mme),
                    t2d(A.blk_mask, DType::I32, 1u, R_mme),
                };
                const std::array<uint32_t, 1> msr = {2u /*write_ids only*/};
                add_tpc_tr(pl, sb, opt_idx->v4_merge_top512, mts, msr, T, 24u, s_last_rd, s_sel);
                return s_sel;
            }
        }

        // Case A: Single-tile (`<= 64K ctx`, i.e., `n_blks_need <= 16384`) -> 1 MME + 1 fused TPC!
        uint32_t W_single = 0u;
        if (n_blks_need <= 4096u)       W_single = 4096u;
        else if (n_blks_need <= 8192u)  W_single = 8192u;
        else if (n_blks_need <= 16384u) W_single = 16384u;

        if (W_single != 0u && W_single <= comp_cap_alloc) {
            const std::string mn = "idx_score_bf16_R" + std::to_string(R_mme) + "_W" + std::to_string(W_single);
            if (opt_idx->mme_idx.has(mn)) {
                const auto& m_idx = opt_idx->mme_idx.get(mn);
                const int s_md  = sb.alloc();
                const int s_sel = sb.alloc();
                const int btag = patch_log ? stag_qsa_comp_kt(qi, 0u) : -1;
                add_mme_tr(pl, sb, m_idx, A.idx_q, comp_k_addr, A.idx_dots, s_pre, s_md, {-1, btag, -1, -1});
                record_slot_patch(patch_log, plan_idx, btag, SlotPatchKind::QsaCompK, qi, 0ull);
                const std::array<DirectTpcTensor, 8> ts = {
                    t3d(A.idx_dots,  DType::BF16, W_single, QSA_IDX_HQ, R_mme),
                    t1d(pos_addr,    DType::I32,  R_mme),
                    t2d(A.dummy_s,   DType::F32,  QSA_IDX_HQ, R_mme),
                    t1d(A.dummy_s,   DType::F32,  W_single),
                    t2d(A.blk_ids,   DType::I32,  QSA_IDX_BLOCKS, R_mme),
                    t1d(A.sel_lens,  DType::I32,  R_mme),
                    t2d(A.blk_mask,  DType::I32,  1u, R_mme),
                    t1d(A.dummy_s,   DType::I32,  64u),
                };
                const std::array<uint32_t, 2> srfs = {f32_bits(kIdxScale), 2u /*write_ids only, BF16 mode*/};
                add_tpc_tr(pl, sb, opt_idx->single_topk, ts, srfs, T, 24u, s_md, s_sel);
                return s_sel;
            }
        }

        // Case B: Multi-tile (`64K..128K ctx`) -> ping-pong `W=16384/8192/4096` + `opt_idx_reduce_u16` + 64 KiB VLM `opt_idx_topk_u16`!
        uint32_t W_mt = 4096u;
        if ((comp_cap_alloc % 16384u) == 0u && opt_idx->mme_idx.has("idx_score_bf16_R" + std::to_string(R_mme) + "_W16384")) {
            W_mt = 16384u;
        } else if ((comp_cap_alloc % 8192u) == 0u && opt_idx->mme_idx.has("idx_score_bf16_R" + std::to_string(R_mme) + "_W8192")) {
            W_mt = 8192u;
        }
        const std::string mn = "idx_score_bf16_R" + std::to_string(R_mme) + "_W" + std::to_string(W_mt);
        const uint32_t n_wtiles = std::max<uint32_t>(1u, (n_blks_need + W_mt - 1u) / W_mt);
        const uint32_t N_cap    = n_wtiles * W_mt;
        if (opt_idx->mme_idx.has(mn) && N_cap <= comp_cap_alloc && N_cap <= 32768u) {
            const auto& m_idx = opt_idx->mme_idx.get(mn);
            const uint64_t dots_buf[2] = { A.idx_dots, A.idx_dots + 1024ull * 1024ull };
            int buf_free[2] = { s_pre, s_pre };
            const uint32_t m_ch = W_mt / 256u;
            const uint32_t red_ch = (m_ch >= 32u) ? 32u : ((m_ch >= 16u) ? 16u : ((m_ch >= 8u) ? 8u : 4u));
            int s_last_rd = s_pre;
            for (uint32_t tl = 0; tl < n_wtiles; ++tl) {
                const int b = int(tl & 1u);
                const uint32_t b0 = tl * W_mt;
                const uint64_t boff = uint64_t(b0) * QSA_IDX_D * 2ull;
                const int s_md = sb.alloc();
                const int s_rd = sb.alloc();
                const int btag = patch_log ? stag_qsa_comp_kt(qi, tl) : -1;
                add_mme_tr(pl, sb, m_idx, A.idx_q,
                           comp_k_addr + boff,
                           dots_buf[b], buf_free[b], s_md, {-1, btag, -1, -1});
                record_slot_patch(patch_log, plan_idx, btag, SlotPatchKind::QsaCompK, qi, boff);
                const std::array<DirectTpcTensor, 5> rts = {
                    t3d(dots_buf[b],  DType::BF16, W_mt, QSA_IDX_HQ, R_mme),
                    t1d(pos_addr,     DType::I32,  R_mme),
                    t2d(A.dummy_s,    DType::F32,  QSA_IDX_HQ, R_mme),
                    t1d(A.dummy_s,    DType::F32,  W_mt),
                    t2d(A.idx_scores, DType::BF16, N_cap, R_mme),
                };
                const std::array<uint32_t, 3> rsr = {f32_bits(kIdxScale), b0, 0u /*BF16 mode*/};
                add_tpc_tr(pl, sb, opt_idx->reduce_u16, rts, rsr, R_mme * red_ch, 24u, s_md, s_rd);
                buf_free[b] = s_rd;
                s_last_rd   = s_rd;
            }
            const int s_sel = sb.alloc();
            const std::array<DirectTpcTensor, 5> tts = {
                t2d(A.idx_scores, DType::BF16, N_cap, R_mme),
                t1d(pos_addr,     DType::I32,  R_mme),
                t2d(A.blk_ids,    DType::I32,  QSA_IDX_BLOCKS, R_mme),
                t1d(A.sel_lens,   DType::I32,  R_mme),
                t2d(A.blk_mask,   DType::I32,  1u, R_mme),
            };
            const std::array<uint32_t, 1> tsr = {2u /*write_ids only*/};
            add_tpc_tr(pl, sb, opt_idx->topk_u16, tts, tsr, T, 24u, s_last_rd, s_sel);
            return s_sel;
        }

        // Case C: Streaming Multi-Tile (`> 128K .. 1M ctx`, up to 16 tiles x W=16384 = 262,144 blocks = 1,048,576 tokens!)
        //   Ping-pong `dots_buf[0/1]` inside 2 MiB `A.idx_dots`, compact `(cand_ord[U16], cand_ids[I32])` <= 384 KiB inside 1 MiB `A.idx_scores`!
        if (N_cap > 32768u && opt_idx->tile_top512 != 0ull && opt_idx->merge_top512 != 0ull) {
            constexpr uint32_t W_st = 16384u;
            const std::string mn_st = "idx_score_bf16_R" + std::to_string(R_mme) + "_W16384";
            const uint32_t n_wtiles_st = std::max<uint32_t>(1u, (n_blks_need + W_st - 1u) / W_st);
            const uint32_t N_cap_st    = n_wtiles_st * W_st;
            if (opt_idx->mme_idx.has(mn_st) && N_cap_st <= comp_cap_alloc && n_wtiles_st <= 16u) {
                const auto& m_idx = opt_idx->mme_idx.get(mn_st);
                const uint64_t dots_buf[2] = { A.idx_dots, A.idx_dots + 1024ull * 1024ull };
                const uint32_t n_cand      = n_wtiles_st * QSA_IDX_BLOCKS;
                const uint64_t cand_ord    = A.idx_scores;
                const uint64_t cand_ids    = A.idx_scores + align_up(uint64_t(R_mme) * n_cand * 2ull, 4096ull);
                int buf_free[2] = { s_pre, s_pre };
                int s_last_rd   = s_pre;
                for (uint32_t tl = 0u; tl < n_wtiles_st; ++tl) {
                    const int b = int(tl & 1u);
                    const uint32_t b0 = tl * W_st;
                    const uint64_t boff = uint64_t(b0) * QSA_IDX_D * 2ull;
                    const int s_md = sb.alloc();
                    const int s_rd = sb.alloc();
                    const int btag = patch_log ? stag_qsa_comp_kt(qi, tl) : -1;
                    add_mme_tr(pl, sb, m_idx, A.idx_q,
                               comp_k_addr + boff,
                               dots_buf[b], buf_free[b], s_md, {-1, btag, -1, -1});
                    record_slot_patch(patch_log, plan_idx, btag, SlotPatchKind::QsaCompK, qi, boff);
                    const std::array<DirectTpcTensor, 4> tts = {
                        t3d(dots_buf[b], DType::BF16, W_st, QSA_IDX_HQ, R_mme),
                        t1d(pos_addr,    DType::I32,  R_mme),
                        t2d(cand_ord,    DType::BF16, n_cand, R_mme),
                        t2d(cand_ids,    DType::I32,  n_cand, R_mme),
                    };
                    const std::array<uint32_t, 3> tsr = {f32_bits(kIdxScale), b0, tl * QSA_IDX_BLOCKS};
                    add_tpc_tr(pl, sb, opt_idx->tile_top512, tts, tsr, T, 24u, s_md, s_rd);
                    buf_free[b] = s_rd;
                    s_last_rd   = s_rd;
                }
                const int s_sel = sb.alloc();
                const std::array<DirectTpcTensor, 6> mts = {
                    t2d(cand_ord,   DType::BF16, n_cand, R_mme),
                    t2d(cand_ids,   DType::I32,  n_cand, R_mme),
                    t1d(pos_addr,   DType::I32,  R_mme),
                    t2d(A.blk_ids,  DType::I32,  QSA_IDX_BLOCKS, R_mme),
                    t1d(A.sel_lens, DType::I32,  R_mme),
                    t2d(A.blk_mask, DType::I32,  1u, R_mme),
                };
                const std::array<uint32_t, 1> msr = {2u /*write_ids only*/};
                add_tpc_tr(pl, sb, opt_idx->merge_top512, mts, msr, T, 24u, s_last_rd, s_sel);
                return s_sel;
            }
        }
    }

    // Legacy Fallback: F32 MME (`W=4096`) + `qsa_idx_reduce` + `qsa_indexer` (exact 32-bit FP32 Radix-4)
    constexpr uint32_t W_blk = 4096u;
    const uint32_t N_cap = idx_tiles * W_blk;
    if (N_cap > 32768u || (uint64_t(N_cap) * uint64_t(R_mme) * 4ull) > (1024ull * 1024ull)) {
        throw std::runtime_error("Decode sparse indexer legacy fallback exceeds 1 MiB idx_scores SRAM (N_cap=" +
                                 std::to_string(N_cap) + ", R_mme=" + std::to_string(R_mme) +
                                 "); use opt_idx with T<=8, R_mme in {1,4,5,8}");
    }
    const auto& m_idx = mme.get("qsa_idx_score_R" + std::to_string(R_mme) + "_W4096");
    int ps = s_pre;
    for (uint32_t tl = 0; tl < idx_tiles; ++tl) {
        const uint32_t b0 = tl * W_blk;
        const uint64_t boff = uint64_t(b0) * QSA_IDX_D * 2ull;
        const int s_md = sb.alloc();
        const int s_rd = sb.alloc();
        const int btag = patch_log ? stag_qsa_comp_kt(qi, tl) : -1;
        add_mme_tr(pl, sb, m_idx, A.idx_q,
                   comp_k_addr + boff,
                   A.idx_dots, ps, s_md, {-1, btag, -1, -1});
        record_slot_patch(patch_log, plan_idx, btag, SlotPatchKind::QsaCompK, qi, boff);
        const std::array<DirectTpcTensor, 3> rts = {
            t3d(A.idx_dots,   DType::F32, W_blk, QSA_IDX_HQ, R_mme),
            t1d(pos_addr,     DType::I32, R_mme),
            t2d(A.idx_scores, DType::F32, N_cap, R_mme),
        };
        const std::array<uint32_t, 2> rsr = {f32_bits(kIdxScale), b0};
        add_tpc_tr(pl, sb, kb.qsa_idx_reduce, rts, rsr, R_mme * 64u, 24u, s_md, s_rd);
        ps = s_rd;
    }
    const int s_sel = sb.alloc();
    const std::array<DirectTpcTensor, 6> its = {
        t2d(A.idx_scores, DType::F32, N_cap, R_mme),
        t1d(pos_addr,     DType::I32, R_mme),
        t2d(A.blk_ids,    DType::I32, QSA_IDX_BLOCKS, R_mme),
        t2d(A.tok_ids,    DType::I32, QSA_MAX_SEL, R_mme),
        t1d(A.sel_lens,   DType::I32, R_mme),
        t2d(A.blk_mask,   DType::I32, 1u, R_mme),
    };
    const std::array<uint32_t, 1> isr = {2u /*skip_tok_ids*/};
    add_tpc_tr(pl, sb, kb.qsa_indexer, its, isr, T, 24u, ps, s_sel);
    return s_sel;
}

// 24-TPC Split-K FlashGQA Decode Attention helper for sparse long-context (`idx_tiles > 0`, 2048 selected tokens!).
// Reuses `A.idx_dots` (2 MiB, free once indexer finishes) for `part_o / part_m / part_l` (<= 384 KiB)!
// Keeps ALL 24 TPCs busy across T = 1..8 (`T=1 -> 12 splits`, `T=4 -> 3 splits`, `T=8 -> 3 splits` = 2 full waves!).
inline uint32_t splitk_qsa_splits_for_T(uint32_t T) noexcept {
    if (T <= 1u) return 12u;
    if (T == 2u) return 6u;
    if (T == 3u) return 4u;
    if (T == 4u) return 3u;
    if (T <= 6u) return 2u;
    return 3u;  // T=7,8: 42/48 items -> 2 full 24-TPC waves (1366 toks/core vs 2048 = 1.5x!)
}

void emit_decode_qsa_attn_bf16_or_q8(
    DirectPlan& pl, SobBook& sb, int s_pre_attn, int s_att,
    const Qwen4KernelBank& kb, const DecodeSramLayout& A,
    uint64_t k_cache, uint64_t v_cache, uint32_t kv_cap,
    uint64_t pos_addr, uint32_t T, uint32_t R_mme,
    uint32_t idx_tiles_raw, bool use_fast_q8, bool qsa_o_f8,
    const DecodeV2Bank* dec_v2 = nullptr,
    MmeCache* mme = nullptr,
    float out_inv_s = 16.0f,
    int tag_k = -1, int tag_v = -1,
    DType kv_dt = DType::BF16)
{
    static const bool disable_splitk = []() {
        const char* ev = std::getenv("QWEN4_DISABLE_SPLITK_QSA");
        return (ev != nullptr && ev[0] != '\0' && std::atoi(ev) != 0);
    }();
    const uint32_t idx_tiles = idx_tiles_raw & 0x7FFFu;
    const bool dense_splitk  = (idx_tiles_raw == 0x8000u);

    // P2-T8: Exact W=2048 Union-Block Batched Sparse & Dense QSA Attention on MME!
    // Reuses A.idx_dots (2M K), A.rec_mid (2M V), A.logits_raw (3.79M S/P/O/M/L/union)!
    const std::string qk_key = "qsa_qk_b2_f32_R" + std::to_string(R_mme) + "_W2048";
    const std::string pv_key = "qsa_pv_b2_f32_R" + std::to_string(R_mme) + "_W2048";
    const int umode = (dec_v2 != nullptr) ? dec_v2->v2_qsa_union_mode : 0;
    const bool union_regime_ok = dense_splitk ||
                                 (idx_tiles > 0u && ((umode == 1 && T <= 4u) || (umode >= 2)));
    const bool use_union_qsa = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_qsa_union &&
                                mme != nullptr && T >= 2u && T <= 8u &&
                                union_regime_ok &&
                                mme->has(qk_key) && mme->has(pv_key));
    if (use_union_qsa) {
        // Dense <= 2051 fits in 1 tile (512 blocks = 2048 tokens);
        // Sparse uses 3 tiles (T<=4 -> 1536 blocks = 6144 toks) or 4 tiles (T=5..8 -> 2048 blocks = 8192 toks)
        // + 100% exact remainder loop in union_finalize for any extreme U!
        const uint32_t k_tiles  = (idx_tiles > 0u) ? ((T <= 4u) ? 3u : uint32_t(dec_v2->v2_qsa_union_kt8)) : 1u;
        const uint32_t pad_blks = k_tiles * 512u;
        const uint32_t rows_h   = 8u * R_mme;
        const uint64_t k_sram   = A.idx_dots;                       // 2.00 MiB [256, 2048, 2] BF16
        const uint64_t v_sram   = A.rec_mid;                        // 2.00 MiB [256, 2048, 2] BF16
        const uint64_t s_f32    = A.logits_raw;                     // 1.00 MiB [2048, 64, 2] F32
        const uint64_t p_bf16   = A.logits_raw + 1024ull * 1024u;   //  512 KiB [2048, 64, 2] BF16
        const uint64_t o_acc    = A.logits_raw + 1536ull * 1024u;   //  128 KiB [256, 64, 2] F32
        const uint64_t o_tmp    = A.logits_raw + 1664ull * 1024u;   //  128 KiB [256, 64, 2] F32
        const uint64_t m_cur    = A.logits_raw + 1792ull * 1024u;   //   32 KiB [64, 128] F32
        const uint64_t l_cur    = A.logits_raw + 1824ull * 1024u;   //   32 KiB [64, 128] F32
        const uint64_t u_blks   = A.logits_raw + 1856ull * 1024u;   //   16 KiB [4096] I32
        const uint64_t u_mask   = A.logits_raw + 1872ull * 1024u;   //   16 KiB [4096] I32
        const uint64_t u_meta   = A.logits_raw + 1888ull * 1024u;   //  256 B   [64] I32

        // 1. 100% Pure-SIMD Bitonic Union Builder (monotonically sorted union_blks[0..U-1] + T-bit mask!)
        const int s_u = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> ts = {
                t1d(pos_addr,   DType::I32, R_mme),
                t2d(A.blk_ids,  DType::I32, QSA_IDX_BLOCKS, R_mme),
                t1d(u_blks,     DType::I32, 4096u),
                t1d(u_mask,     DType::I32, 4096u),
                t1d(u_meta,     DType::I32, 64u),
            };
            const std::array<uint32_t, 3> srfs = {T, (idx_tiles > 0u) ? 1u : 0u, pad_blks};
            add_tpc_tr(pl, sb, dec_v2->qsa_union, ts, srfs, 1u, 1u, s_pre_attn, s_u);
        }

        const auto& m_qk = mme->get(qk_key);
        const auto& m_pv = mme->get(pv_key);

        int prev_s = s_u;
        for (uint32_t tk = 0u; tk < k_tiles; ++tk) {
            const int s_g = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t3d(k_cache, kv_dt,       QSA_D, kv_cap, 2u),
                    t3d(v_cache, kv_dt,       QSA_D, kv_cap, 2u),
                    t1d(u_blks,  DType::I32,  4096u),
                    t1d(u_meta,  DType::I32,  64u),
                    t3d(k_sram,  DType::BF16, QSA_D, 2048u, 2u),
                    t3d(v_sram,  DType::BF16, QSA_D, 2048u, 2u),
                };
                const std::array<int, 6> gtags = {tag_k, tag_v, -1, -1, -1, -1};
                const std::array<uint32_t, 1> srfs = {tk};
                add_tpc_tr(pl, sb, dec_v2->qsa_kv_gather, ts, srfs, 24u, 24u, prev_s, s_g,
                           (tag_k >= 0 || tag_v >= 0) ? std::span<const int>(gtags) : std::span<const int>{});
            }

            const int s_qk = sb.alloc();
            add_mme_tr(pl, sb, m_qk, A.q_grp, k_sram, s_f32, s_g, s_qk);

            const int s_sm = sb.alloc();
            {
                const std::array<DirectTpcTensor, 8> ts = {
                    t3d(s_f32,  DType::F32,  2048u, rows_h, 2u),
                    t1d(u_mask, DType::I32,  4096u),
                    t1d(u_meta, DType::I32,  64u),
                    t2d(m_cur,  DType::F32,  64u,   2u * rows_h),
                    t2d(l_cur,  DType::F32,  64u,   2u * rows_h),
                    t3d(o_acc,  DType::F32,  QSA_D, rows_h, 2u),
                    t3d(o_tmp,  DType::F32,  QSA_D, rows_h, 2u),
                    t3d(p_bf16, DType::BF16, 2048u, rows_h, 2u),
                };
                const std::array<uint32_t, 4> srfs = {f32_bits(kQsaScale), tk, T, R_mme};
                add_tpc_tr(pl, sb, dec_v2->qsa_masked_sm, ts, srfs, 2u * rows_h, 24u, s_qk, s_sm);
            }

            const int s_pv = sb.alloc();
            const uint64_t pv_dst = (tk == 0u) ? o_acc : o_tmp;
            add_mme_tr(pl, sb, m_pv, p_bf16, v_sram, pv_dst, s_sm, s_pv);
            prev_s = s_pv;
        }

        // 3. Finalize: fold O_tmp (if k_tiles>=2) + exact overflow (U > 1024) + exact causal tail + sigmoid gate!
        {
            const std::array<DirectTpcTensor, 14> ts = {
                t4d(A.q_grp,         DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
                t3d(k_cache,         kv_dt,       QSA_D, kv_cap,  QSA_HKV),
                t3d(v_cache,         kv_dt,       QSA_D, kv_cap,  QSA_HKV),
                t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, R_mme),
                t1d(pos_addr,        DType::I32,  R_mme),
                t1d(u_blks,          DType::I32,  4096u),
                t1d(u_mask,          DType::I32,  4096u),
                t1d(u_meta,          DType::I32,  64u),
                t2d(m_cur,           DType::F32,  64u,   2u * rows_h),
                t2d(l_cur,           DType::F32,  64u,   2u * rows_h),
                t3d(o_acc,           DType::F32,  QSA_D, rows_h, 2u),
                t3d(o_tmp,           DType::F32,  QSA_D, rows_h, 2u),
                t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, R_mme),
                t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, R_mme),
            };
            const std::array<int, 14> ftags = {-1, tag_k, tag_v, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 5> srfs = {
                f32_bits(kQsaScale), k_tiles, T, R_mme, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)
            };
            add_tpc_tr(pl, sb, dec_v2->qsa_union_finalize, ts, srfs, 2u * T, 24u, prev_s, s_att,
                       (tag_k >= 0 || tag_v >= 0) ? std::span<const int>(ftags) : std::span<const int>{});
        }
        return;
    }
    const bool v2_splitk = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_splitk_all &&
                            dec_v2->qsa_merge != 0ull && (idx_tiles > 0u || dense_splitk));
    const bool use_splitk = !disable_splitk && (T <= 8u) &&
                            (kb.qsa_attn_dec_split != 0ull) &&
                            (v2_splitk || ((idx_tiles > 0u) && !qsa_o_f8 && (kb.qsa_attn_dec_merge != 0ull)));
    if (use_splitk) {
        // Optimal wave count per T: T=1 -> 12 splits (24 items = 1 full wave), T=4 -> 3 splits (24 items = 1 wave),
        // T=8 -> 3 splits (48 items = 2 full waves vs 8 waves at n_splits=12 -> 2.5x fewer launches/merge overhead!).
        const uint32_t n_splits = splitk_qsa_splits_for_T(T);
        const uint64_t part_o = A.idx_dots;
        const uint64_t part_m = A.idx_dots + (v2_splitk ? (1536ull * 1024ull) : (512ull * 1024ull));
        const uint64_t part_l = part_m + (v2_splitk ? (32ull * 1024ull) : (16ull * 1024ull));
        const int s_sp = sb.alloc();
        const std::array<DirectTpcTensor, 8> ts_sp = {
            t4d(A.q_grp,    DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
            t3d(k_cache,    kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t3d(v_cache,    kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t1d(pos_addr,   DType::I32,  R_mme),
            t2d(A.blk_ids,  DType::I32,  QSA_IDX_BLOCKS, R_mme),
            t4d(part_o,     DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * R_mme),
            t3d(part_m,     DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
            t3d(part_l,     DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
        };
        const std::array<int, 8> sptags = {-1, tag_k, tag_v, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 3> srf_sp = {
            f32_bits(kQsaScale), n_splits, (idx_tiles > 0u) ? 1u : 0u /*allow_sparse*/
        };
        add_tpc_tr(pl, sb, kb.qsa_attn_dec_split, ts_sp, srf_sp, 2u * T * n_splits, 24u, s_pre_attn, s_sp,
                   (tag_k >= 0 || tag_v >= 0) ? std::span<const int>(sptags) : std::span<const int>{});

        if (v2_splitk) {
            const std::array<DirectTpcTensor, 6> ts_mg = {
                t4d(part_o,          DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * R_mme),
                t3d(part_m,          DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
                t3d(part_l,          DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
                t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, R_mme),
                t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, R_mme),
                t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, R_mme),
            };
            const std::array<uint32_t, 3> srf_mg = {
                n_splits, 1u /*apply_gate*/, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)
            };
            add_tpc_tr(pl, sb, dec_v2->qsa_merge, ts_mg, srf_mg, 16u * T, 24u, s_sp, s_att);
            return;
        }

        const std::array<DirectTpcTensor, 7> ts_mg = {
            t4d(part_o,           DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * R_mme),
            t3d(part_m,           DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
            t3d(part_l,           DType::F32,  QSA_GRP, n_splits, 2u * R_mme),
            t2d(A.qkvg,           DType::BF16, QSA_QKV_G_DIM, R_mme),
            t2d(A.attn_gated,     DType::BF16, Qwen4Dims::QSA_Q_DIM, R_mme),
            t2d(A.attn_gated_f8,  DType::F8,   Qwen4Dims::QSA_Q_DIM, R_mme),
            t2d(A.dummy_s,        DType::F32,  1u, R_mme),
        };
        const std::array<uint32_t, 2> srf_mg = {n_splits, 1u /*apply_gate=1, do_fp8=0*/};
        add_tpc_tr(pl, sb, kb.qsa_attn_dec_merge, ts_mg, srf_mg, 2u * T, 24u, s_sp, s_att);
        return;
    }

    if (use_fast_q8) {
        const std::array<DirectTpcTensor, 8> ts_att = {
            t4d(A.q_grp,         DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
            t3d(k_cache,         kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t3d(v_cache,         kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, R_mme),
            t1d(pos_addr,        DType::I32,  R_mme),
            t2d(A.blk_ids,       DType::I32,  QSA_IDX_BLOCKS, R_mme),
            t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, R_mme),
            t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, R_mme),
        };
        const std::array<int, 8> atags = {-1, tag_k, tag_v, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 3> srf_att = {
            f32_bits(kQsaScale), (idx_tiles > 0u ? 1u : 0u) | 2u, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)
        };
        add_tpc_tr(pl, sb, kb.opt_dec_qsa_attn_q8, ts_att, srf_att, 2u * T, 24u, s_pre_attn, s_att,
                   (tag_k >= 0 || tag_v >= 0) ? std::span<const int>(atags) : std::span<const int>{});
    } else {
        const std::array<DirectTpcTensor, 7> ts_att = {
            t4d(A.q_grp,      DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
            t3d(k_cache,      kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t3d(v_cache,      kv_dt,       QSA_D, kv_cap,  QSA_HKV),
            t2d(A.qkvg,       DType::BF16, QSA_QKV_G_DIM, R_mme),
            t1d(pos_addr,     DType::I32,  R_mme),
            t2d(A.blk_ids,    DType::I32,  QSA_IDX_BLOCKS, R_mme),
            t2d(A.attn_gated, DType::BF16, Qwen4Dims::QSA_Q_DIM, R_mme),
        };
        const std::array<int, 7> atags = {-1, tag_k, tag_v, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srf_att = {f32_bits(kQsaScale), (idx_tiles > 0u ? 1u : 0u) | 2u};
        add_tpc_tr(pl, sb, kb.qsa_attn_dec_direct, ts_att, srf_att, 2u * T, 24u, s_pre_attn, s_att,
                   (tag_k >= 0 || tag_v >= 0) ? std::span<const int>(atags) : std::span<const int>{});
    }
}

}  // namespace

void qwen4_invalidate_decode_sram_pins(DirectRuntime* rt) noexcept {
    if (auto* dv2 = get_decode_v2(rt); dv2) {
        dv2->sram_pin_valid = false;
    }
}

void flush_pending_lazy_gdn_slot(DecodeV2Bank* dv2, int slot_id) {
    if (!dv2 || !dv2->rt_owner || !dv2->use_v8_lazy_gdn ||
        dv2->gdn_log_pool == 0ull || dv2->v8_gdn_flush_lazy == 0ull || dv2->lazy_meta_sram == 0ull) {
        return;
    }
    if (slot_id < 0 || size_t(slot_id) >= dv2->lazy_pending_a.size()) return;
    const uint32_t pa = dv2->lazy_pending_a[size_t(slot_id)];
    if (pa == 0u) return;
    auto& rt = *const_cast<DirectRuntime*>(dv2->rt_owner);
    const int32_t meta0 = (int32_t(dv2->lazy_log_cur[size_t(slot_id)] & 1u) << 8) | int32_t(pa);
    rt.upload_sync(&meta0, dv2->lazy_meta_sram, sizeof(meta0));
    auto& pl = dv2->lazy_flush_plans[uint32_t(slot_id)];
    if (!pl) {
        pl = std::make_unique<DirectPlan>(rt);
        SobBook sb;
        const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
        const uint32_t log_banks = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * dv2->max_slots * 2u;
        const std::array<DirectTpcTensor, 3> ts = {
            t4d(dv2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dv2->max_slots),
            t4d(dv2->gdn_log_pool,     DType::F32,  64u,   41u,   16u,       log_banks),
            t1d(dv2->lazy_meta_sram,   DType::I32,  16u),
        };
        const std::array<uint32_t, 3> srfs = {uint32_t(slot_id), uint32_t(-1), dv2->max_slots};
        add_tpc_tr(*pl, sb, dv2->v8_gdn_flush_lazy, ts, srfs, uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 16u, 24u, -1, -1);
        pl->prepare();
    }
    (void)pl->run();
    dv2->lazy_pending_a[size_t(slot_id)] = 0u;
}

void flush_all_pending_lazy_gdn(DecodeV2Bank* dv2) {
    if (!dv2 || !dv2->use_v8_lazy_gdn) return;
    for (uint32_t s = 0u; s < dv2->max_slots && s < dv2->lazy_pending_a.size(); ++s) {
        if (dv2->lazy_pending_a[s] > 0u) flush_pending_lazy_gdn_slot(dv2, int(s));
    }
}

void qwen4_ensure_decode_sram_pins(DirectRuntime* rt,
                                   const std::vector<Qwen4SlotState>& slots,
                                   bool gdn_bf16_active) {
    auto* dv2 = get_decode_v2(rt);
    flush_all_pending_lazy_gdn(dv2);
    ensure_sram_pins_valid(dv2, slots, gdn_bf16_active);
}

void qwen4_record_decode_slot_pos(DirectRuntime* rt, int slot_id, uint32_t pos) noexcept {
    record_decode_slot_pos(get_decode_v2(rt), slot_id, pos);
}

// =============================================================================
// Workspace Allocations (`DecodeSramLayout`, `SpecRollbackBuffers`, `PrefillHbmWorkspace`)
// =============================================================================

DecodeSramLayout DecodeSramLayout::build(uint64_t sram_base, uint64_t sram_size, uint32_t max_R) {
    DecodeSramLayout A;
    A.max_R = max_R;
    uint64_t cur = sram_base + Qwen4Dims::SRAM_RESERVED_BOTTOM;
    // Place the 5 zero-cost DFlash2 tap buffers (`5 x max_R x 2048 x 2B = 1.25 MiB` @ max_R=64)
    // at the TOP of usable SRAM so running DFlash2 (`[64 KiB .. ~22.3 MiB]`) on lane 0
    // NEVER clobbers lanes 1..B-1's captured target taps during batched multi-slot decode!
    const uint64_t tap_slot_bytes  = align_up(uint64_t(max_R) * H * 2ull, 256ull);
    const uint64_t tap_total_bytes = 5ull * tap_slot_bytes;
    const uint64_t tap_base        = (sram_base + sram_size - tap_total_bytes) & ~255ull;
    const uint64_t lim             = tap_base;
    for (size_t k = 0; k < 5; ++k) {
        A.tap_u[k] = tap_base + uint64_t(k) * tap_slot_bytes;
    }
    auto al = [&](uint64_t n) -> uint64_t {
        const uint64_t p = align_up(cur, 256ull);
        cur = align_up(p + std::max<uint64_t>(n, 256ull), 256ull);
        if (cur > lim) {
            throw std::runtime_error("DecodeSramLayout overflow! need=" + std::to_string(cur - sram_base));
        }
        return p;
    };

    const uint32_t max_S = max_R * MOE_TOPK;

    A.x_res_a       = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.x_res_b       = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.x_norm        = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.z_low         = al(uint64_t(max_R) * HC_LOWRANK * 2ull);
    A.hc_up         = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.alpha         = al(uint64_t(max_R) * 64ull * 4ull);
    A.u_bf16        = al(uint64_t(max_R) * H * 2ull);
    A.u_f8          = al(uint64_t(max_R) * H);
    A.u_s           = al(uint64_t(max_R) * 64ull * 4ull);
    A.block_out     = al(uint64_t(max_R) * H * 2ull);
    A.dummy_f8      = al(uint64_t(max_R) * HC_DIM);
    A.dummy_s       = al(uint64_t(max_R) * 64ull * 4ull);

    A.e_ple         = al(uint64_t(max_R) * H * 2ull);
    A.ple_k         = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.ple_v         = al(uint64_t(max_R) * H * 2ull);

    A.qkvz          = al(uint64_t(max_R) * GDN_QKVZ_DIM * 2ull);
    A.ab            = al(uint64_t(max_R) * Qwen4Dims::GDN_AB_DIM * 2ull);
    A.qkvgb         = al(8ull * 65ull * GDN_D * 4ull);
    A.gdn_normed    = al(uint64_t(max_R) * GDN_Z_DIM * 2ull);
    A.conv_mid      = al(3ull * GDN_QKV_DIM * 2ull);
    A.rec_mid       = al(uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull);  // 2 MiB

    A.qkvg          = al(uint64_t(max_R) * QSA_QKV_G_DIM * 2ull);
    A.idx_qk        = al(uint64_t(Qwen4Dims::QSA_IDX_QK_DIM) * max_R * 2ull);
    A.q_grp         = al(uint64_t(QSA_HQ) * QSA_D * max_R * 2ull);
    A.idx_q         = al(uint64_t(QSA_IDX_HQ) * QSA_IDX_D * max_R * 2ull);
    A.attn_gated    = al(uint64_t(Qwen4Dims::QSA_Q_DIM) * max_R * 2ull);
    A.blk_ids       = al(uint64_t(QSA_IDX_BLOCKS) * max_R * 4ull);
    A.tok_ids       = al(uint64_t(QSA_MAX_SEL) * max_R * 4ull);
    A.sel_lens      = al(uint64_t(max_R) * 4ull);
    A.blk_mask      = al(uint64_t(max_R) * 4ull);
    A.idx_dots      = al(2ull * 1024ull * 1024ull);                 // 2 MiB (ping-pong 2x [16384,4,8] BF16!)
    A.idx_scores    = al(uint64_t(8u) * 32768ull * 4ull);           // 1 MiB (up to 128K ctx in BF16 or F32!)
    A.positions     = al(64ull * 4ull);
    A.tok_ids_in    = al(64ull * 4ull);

    A.router_logits = al(uint64_t(MOE_E) * max_R * 4ull);
    A.sh_gu_raw     = al(uint64_t(Qwen4Dims::MOE_SH_2I) * max_R * 2ull);
    A.sh_gu         = al(uint64_t(Qwen4Dims::MOE_SH_2I) * max_R * 2ull);
    A.sh_act        = al(uint64_t(MOE_SH_I) * max_R * 2ull);
    A.sh_out        = al(uint64_t(H) * max_R * 2ull);
    A.topk_ids      = al(uint64_t(max_S) * 4ull);
    A.topk_wts      = al(uint64_t(max_S) * 4ull);
    A.slot_rank     = al(uint64_t(max_S) * 4ull);
    A.src_rows      = al(uint64_t(max_S) * 4ull);
    A.chunks        = al(uint64_t(max_S + 1u) * 4ull);
    A.h_f8          = al(uint64_t(max_S) * MOE_I);
    A.h_s           = al(uint64_t(2u * max_S) * 64ull * 4ull);      // 2*S rows (256B/row) for block-256 scales!
    A.y_f32         = al(uint64_t(max_S) * H * 4ull);

    A.sample_bf16   = al(uint64_t(max_R) * H * 2ull);
    A.sample_f8     = al(uint64_t(max_R) * H);
    A.sample_s      = al(uint64_t(max_R) * 64ull * 4ull);
    A.logits_raw    = al(8ull * uint64_t(V) * 2ull);                // 3.79 MiB (fits 8 rows in SRAM!)
    A.arg_pv        = al(64ull * uint64_t(max_R) * 4ull);
    A.arg_pi        = al(64ull * uint64_t(max_R) * 4ull);
    A.arg_fv        = al(64ull * uint64_t(max_R) * 4ull);
    A.arg_fi        = al(64ull * uint64_t(max_R) * 4ull);

    A.mtp_e_init    = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.mtp_h_in      = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.mtp_e_norm    = al(uint64_t(max_R) * H * 2ull);
    A.mtp_h_norm    = al(uint64_t(max_R) * HC_DIM * 2ull);
    A.mtp_e_proj    = al(uint64_t(max_R) * H * 2ull);
    A.mtp_h_proj    = al(uint64_t(max_R) * HC_DIM * 2ull);

    A.x_norm_f8     = al(uint64_t(max_R) * HC_DIM);
    A.x_norm_s      = al(uint64_t(max_R) * 64ull * 4ull);
    A.gdn_normed_f8 = al(uint64_t(max_R) * GDN_Z_DIM);
    A.attn_gated_f8 = al(uint64_t(max_R) * Qwen4Dims::QSA_Q_DIM);
    A.mtp_pos_slots = al(8ull * 256ull);  // 0..5: MTP step pos; 6: ovl_cmt sids; 7: ovl_cmt accs
    A.mtp_draft_toks = al(6ull * 256ull);

    A.total_bytes   = (cur - sram_base) + tap_total_bytes;
    return A;
}

void SpecRollbackBuffers::allocate(synDeviceId dev_id) {
    uint64_t off = 0;
    auto plan = [&](uint64_t n) -> uint64_t {
        const uint64_t p = align_up(off, 4096ull);
        off = align_up(p + std::max<uint64_t>(n, 256ull), 4096ull);
        return p;
    };

    // Allocate conv / rec / rec_bf contiguously across all 30 GDN layers so full-acceptance commit
    // copies all 30 states in ONE single 24-TPC HBM burst (~35 us BF16 / ~65 us FP32 vs 560-1060 us PDMA!).
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> o_conv{}, o_rec{}, o_rec_bf{}, o_qkvz{}, o_ab{}, o_as{};
    for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) o_conv[g]   = plan(3ull * GDN_QKV_DIM * 2ull);
    for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) o_rec[g]    = plan(uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull);
    for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) o_rec_bf[g] = plan(uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull);
    for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) {
        o_qkvz[g]   = plan(uint64_t(kMaxSpecT) * GDN_QKVZ_DIM * 2ull);
        o_ab[g]     = plan(uint64_t(kMaxSpecT) * Qwen4Dims::GDN_AB_DIM * 2ull);
        o_as[g]     = plan(uint64_t(kMaxSpecT) * 64ull * 4ull);
    }
    const uint64_t o_ple_conv = plan(9ull * HC_DIM * 2ull);
    const uint64_t o_ple_xin  = plan(uint64_t(kMaxSpecT) * HC_DIM * 2ull);
    const uint64_t o_ple_k    = plan(uint64_t(kMaxSpecT) * HC_DIM * 2ull);
    const uint64_t o_ple_v    = plan(uint64_t(kMaxSpecT) * H * 2ull);
    const uint64_t o_ple_out  = plan(uint64_t(kMaxSpecT) * HC_DIM * 2ull);
    const uint64_t o_gdn_out  = plan(uint64_t(kMaxSpecT) * GDN_Z_DIM * 2ull);
    const uint64_t o_fin_mh   = plan(uint64_t(kMaxSpecT) * HC_DIM * 2ull);

    // Batched multi-slot shadow rollback buffers + HBM logits / QSA split-K scratch (~550 MiB total!)
    const uint64_t one_lane_conv = align_up(uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * align_up(3ull * GDN_QKV_DIM * 2ull, 4096ull), 4096ull);
    const uint64_t one_lane_rec  = align_up(uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * align_up(uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull, 4096ull), 4096ull);
    const uint64_t one_lane_ple  = align_up(9ull * HC_DIM * 2ull, 4096ull);
    const uint64_t o_b_conv      = plan(uint64_t(kMaxBatchLanes) * one_lane_conv);
    const uint64_t o_b_rec       = plan(uint64_t(kMaxBatchLanes) * one_lane_rec);
    const uint64_t o_b_ple       = plan(uint64_t(kMaxBatchLanes) * one_lane_ple);
    const uint64_t o_b_logits    = plan(uint64_t(kMaxSpecT) * uint64_t(V) * 2ull);
    const uint64_t o_b_qsa_po    = plan(16ull * 1024ull * 1024ull);
    const uint64_t o_b_qsa_pml   = plan(1ull * 1024ull * 1024ull);

    arena = DeviceMem(dev_id, static_cast<size_t>(off));
    total_bytes = off;
    const uint64_t base = arena.addr();

    for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) {
        tmp_gdn_conv[g]     = base + o_conv[g];
        tmp_gdn_rec[g]      = base + o_rec[g];
        tmp_gdn_rec_bf16[g] = base + o_rec_bf[g];
        ver_qkvz[g]         = base + o_qkvz[g];
        ver_ab[g]           = base + o_ab[g];
        ver_attn_s[g]       = base + o_as[g];
    }
    tmp_ple_conv = base + o_ple_conv;
    ver_ple_xin  = base + o_ple_xin;
    ver_ple_k    = base + o_ple_k;
    ver_ple_v    = base + o_ple_v;
    ver_ple_out  = base + o_ple_out;
    ver_gdn_out  = base + o_gdn_out;
    ver_final_mh = base + o_fin_mh;
    batch_tmp_gdn_conv     = base + o_b_conv;
    batch_tmp_gdn_rec_bf16 = base + o_b_rec;
    batch_tmp_ple_conv     = base + o_b_ple;
    batch_logits_hbm       = base + o_b_logits;
    batch_qsa_part_o       = base + o_b_qsa_po;
    batch_qsa_part_ml      = base + o_b_qsa_pml;
    batch_gdn_conv_stride  = one_lane_conv;
    batch_gdn_rec_stride   = one_lane_rec;
    batch_ple_conv_stride  = one_lane_ple;
}

void PrefillHbmWorkspace::allocate(synDeviceId dev_id, uint32_t kv_cap) {
    constexpr uint64_t T = kMaxChunk;
    uint64_t off = 0;
    auto plan = [&](uint64_t n) -> uint64_t {
        const uint64_t p = align_up(off, 4096ull);
        off = align_up(p + std::max<uint64_t>(n, 256ull), 4096ull);
        return p;
    };

    const uint64_t o_tok   = plan(T * 4ull);
    const uint64_t o_pos   = plan(T * 4ull);
    const uint64_t o_xa    = plan(T * HC_DIM * 2ull);
    const uint64_t o_xb    = plan(T * HC_DIM * 2ull);
    const uint64_t o_xn    = plan(T * HC_DIM * 2ull);
    const uint64_t o_zl    = plan(T * HC_LOWRANK * 2ull);
    const uint64_t o_hcu   = plan(T * HC_DIM * 2ull);
    const uint64_t o_a1    = plan(T * 4ull * 4ull);
    const uint64_t o_a2    = plan(T * 4ull * 4ull);
    const uint64_t o_df8   = plan(T * HC_DIM);
    const uint64_t o_ds    = plan(T * 4ull);
    const uint64_t o_ai    = plan(T * H * 2ull);
    const uint64_t o_af8   = plan(T * H);
    const uint64_t o_as    = plan(T * 4ull);
    const uint64_t o_mi    = plan(T * H * 2ull);
    const uint64_t o_mf8   = plan(T * H);
    const uint64_t o_ms    = plan(T * 4ull);

    const uint64_t o_pe    = plan(T * H * 2ull);
    const uint64_t o_pk    = plan(T * HC_DIM * 2ull);
    const uint64_t o_pv    = plan(T * H * 2ull);

    const uint64_t o_qkvz  = plan(T * GDN_QKVZ_DIM * 2ull);
    const uint64_t o_ab    = plan(T * Qwen4Dims::GDN_AB_DIM * 2ull);
    const uint64_t o_gn    = plan(T * GDN_Z_DIM * 2ull);
    const uint64_t o_bo    = plan(T * H * 2ull);
    const uint64_t o_cm0   = plan(3ull * GDN_QKV_DIM * 2ull);
    const uint64_t o_cm1   = plan(3ull * GDN_QKV_DIM * 2ull);
    const uint64_t o_rbf   = plan(uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull);

    const uint64_t o_qkvg  = plan(T * QSA_QKV_G_DIM * 2ull);
    const uint64_t o_iqk   = plan(T * Qwen4Dims::QSA_IDX_QK_DIM * 2ull);
    const uint64_t o_qg    = plan(T * QSA_HQ * QSA_D * 2ull);
    const uint64_t o_iq    = plan(T * QSA_IDX_HQ * QSA_IDX_D * 2ull);
    const uint64_t o_ag    = plan(T * Qwen4Dims::QSA_Q_DIM * 2ull);
    const uint64_t o_blks  = plan(T * QSA_IDX_BLOCKS * 4ull);
    const uint64_t o_tsel  = plan(T * QSA_MAX_SEL * 4ull);
    const uint64_t o_slen  = plan(T * 4ull);
    const uint64_t bmsk_w  = align_up(std::max<uint32_t>(kv_cap / 128u, 1024u), 64ull);
    const uint64_t o_bmsk  = plan(T * bmsk_w * 4ull);

    const uint64_t o_rl    = plan(T * MOE_E * 4ull);
    const uint64_t o_sgr   = plan(T * Qwen4Dims::MOE_SH_2I * 2ull);
    const uint64_t o_sg    = plan(T * Qwen4Dims::MOE_SH_2I * 2ull);
    const uint64_t o_sa    = plan(T * MOE_SH_I * 2ull);
    const uint64_t o_so    = plan(T * H * 2ull);
    const uint64_t o_tki   = plan(T * MOE_TOPK * 4ull);
    const uint64_t o_tkw   = plan(T * MOE_TOPK * 4ull);
    const uint64_t o_mo    = plan(T * H * 2ull);

    std::array<uint64_t, kMaxWaves> o_wm{}, o_ww{};
    for (uint32_t w = 0; w < kMaxWaves; ++w) {
        o_wm[w] = plan(280ull * 130ull * 4ull);
        o_ww[w] = plan(280ull * 128ull * 4ull);
    }

    std::array<uint64_t, 5> o_tl{};
    for (size_t k = 0; k < 5; ++k) o_tl[k] = plan(T * H * 2ull);
    const uint64_t o_tc = plan(T * DFlash2Dims::kTapDim * 2ull);

    arena = DeviceMem(dev_id, static_cast<size_t>(off));
    total_bytes = off;
    const uint64_t base = arena.addr();

    tok_ids = base + o_tok; positions = base + o_pos;
    x_a = base + o_xa; x_b = base + o_xb; x_norm = base + o_xn;
    z_low = base + o_zl; hc_up = base + o_hcu;
    alpha1 = base + o_a1; alpha2 = base + o_a2;
    dummy_f8 = base + o_df8; dummy_s = base + o_ds;
    attn_in = base + o_ai; attn_f8 = base + o_af8; attn_s = base + o_as;
    mlp_in = base + o_mi; mlp_f8 = base + o_mf8; mlp_s = base + o_ms;
    ple_e = base + o_pe; ple_k = base + o_pk; ple_v = base + o_pv;
    qkvz = base + o_qkvz; ab = base + o_ab; gdn_normed = base + o_gn;
    block_out = base + o_bo; cs_m0 = base + o_cm0; cs_m1 = base + o_cm1; rec_bf_tmp = base + o_rbf;
    qkvg = base + o_qkvg; idx_qk = base + o_iqk; q_grp = base + o_qg; idx_q = base + o_iq;
    attn_gated = base + o_ag; blk_ids = base + o_blks; tok_ids_sel = base + o_tsel;
    sel_lens = base + o_slen; blk_mask = base + o_bmsk;
    router_logits = base + o_rl; sh_gu_raw = base + o_sgr; sh_gu = base + o_sg;
    sh_act = base + o_sa; sh_out = base + o_so;
    topk_ids = base + o_tki; topk_wts = base + o_tkw; moe_out = base + o_mo;
    for (uint32_t w = 0; w < kMaxWaves; ++w) {
        wave_meta[w] = base + o_wm[w];
        wave_wt[w]   = base + o_ww[w];
    }
    for (size_t k = 0; k < 5; ++k) tap_layers[k] = base + o_tl[k];
    tap_concat = base + o_tc;
}

// =============================================================================
// Engine Initialization & Multi-Slot State Pool
// =============================================================================

void Qwen4ModelEngine::init(const Qwen4EngineConfig& cfg) {
    cfg_ = cfg;
    cfg_.kv_cap = static_cast<uint32_t>(align_up(std::max<uint32_t>(cfg_.kv_cap, 4096u), 1024ull));

    // Optional environment overrides for card pinning & A/B testing without recompiling callers
    if (const char* ev = std::getenv("QWEN4_MODULE_ID"); ev && ev[0])       cfg_.module_id = std::atoi(ev);
    if (const char* ev = std::getenv("QWEN4_FAST_DECODE_6C"); ev && ev[0])  cfg_.use_fast_decode_6c = (std::atoi(ev) != 0);
    if (const char* ev = std::getenv("QWEN4_GDN_BF16_STATE"); ev && ev[0])  cfg_.use_gdn_bf16_state = (std::atoi(ev) != 0);
    if (const char* ev = std::getenv("QWEN4_FP8_OUT_FUSED"); ev && ev[0])   cfg_.use_fp8_out_fused  = (std::atoi(ev) != 0);
    if (const char* ev = std::getenv("QWEN4_FP8_HC_DOWN"); ev && ev[0])     cfg_.use_fp8_hc_down    = (std::atoi(ev) != 0);
    if (const char* ev = std::getenv("QWEN4_FP8_KV"); ev && ev[0])          cfg_.use_fp8_kv         = (std::atoi(ev) != 0);

    // 1. STRICT GAUDI2 CARD GUARD BEFORE SYNAPSE INIT
    card_guard_ = acquire_safe_gaudi_card(cfg_.module_id);
    if (cfg_.verbose) {
        std::printf("[qwen4_engine] Acquired Gaudi2 module_id=%d (idle mem=%lld MiB, lock=%s)\n",
                    card_guard_.module_id(), static_cast<long long>(card_guard_.mem_used_mib()),
                    card_guard_.lock_path().c_str());
    }

    sess_ = std::make_unique<DeviceSession>(cfg_.scal_cfg_path, cfg_.module_id, /*enable_hccl=*/false);
    rt_   = std::make_unique<DirectRuntime>(sess_->id());
    mme_  = MmeCache(cfg_.mme_desc_dir);

    // 2. Load 40-layer Qwen4 weights into HBM
    full_loader_ = std::make_unique<Ep4wLoader>(cfg_.full_ep4w_path, /*sequential_hint=*/true);
    resident_    = load_qwen4_weights_to_hbm(sess_->id(), *full_loader_, cfg_.weight_mode);
    const auto& mw = resident_.weights;
    if (!mw.embed_tokens.valid() || !mw.lm_head.has_bf16() || !mw.final_hc.valid() || !mw.mtp.valid()) {
        throw std::runtime_error("Qwen4ModelEngine::init: missing top-level or MTP weights!");
    }
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        if (!mw.layers[l].valid()) {
            throw std::runtime_error("Qwen4ModelEngine::init: layer " + std::to_string(l) + " weights invalid!");
        }
    }
    use_fp8_core_ = (!mw.layers[0].gdn.qkvz.has_bf16() && mw.layers[0].gdn.qkvz.has_fp8()) ||
                    (cfg_.weight_mode.dense_fp8_core && !cfg_.weight_mode.dense_bf16_all &&
                     mw.layers[0].gdn.qkvz.has_fp8());

    // 3. Load Phase 6D `opt_idx_bf16` + Stage 2 `opt_dec_v2_*` decode kernels BEFORE L1I flush + TPC Kernel Bank
    auto* opt_idx_dec = init_opt_idx_decode(*rt_, cfg_);
    auto* dec_v2      = init_decode_v2(*rt_, cfg_);
    kb_ = Qwen4KernelBank::load(*rt_, cfg_.tpc_dir, cfg_.flush_elf_path,
                                /*run_icache_flush=*/true, cfg_.opt_tpc_dir);
    fast_decode_6c_active_ = cfg_.use_fast_decode_6c && kb_.has_fast_decode_6c();
    gdn_bf16_active_       = fast_decode_6c_active_ && cfg_.use_gdn_bf16_state &&
                             (kb_.gdn_wy_post != 0ull) && (kb_.opt_dec_gdn_scan_bf16_q8 != 0ull);

    // Full Direct Zero-Scale FP8 QSA KV Cache: swap all 7 decode/canon QSA KV kernels if all 10 ELFs are present!
    fp8_kv_active_ = false;
    if (cfg_.use_fp8_kv && !cfg_.opt_tpc_dir.empty()) {
        namespace fs = std::filesystem;
        const fs::path odir(cfg_.opt_tpc_dir);
        static constexpr const char* kF8KvElfs[10] = {
            "opt_qsa_pre_canon_f8kv.o",
            "opt_dec_qsa_pre_f8kv.o",
            "opt_dec_v2_qsa_kv_gather_f8kv.o",
            "opt_dec_v2_qsa_union_finalize_f8kv.o",
            "opt_dec_qsa_attn_q8_f8kv.o",
            "opt_qsa_attn_dec_split_f8kv.o",
            "opt_qsa_attn_dec_direct_f8kv.o",
            "opt_pf_v4_qsa_pre_f8kv.o",
            "opt_pf_v4_qsa_ug_gather_f8kv.o",
            "opt_pf_v4_qsa_quant_f8.o",
        };
        bool all_f8kv = true;
        std::error_code ec;
        for (const char* fn : kF8KvElfs) {
            if (!fs::exists(odir / fn, ec)) {
                all_f8kv = false;
                break;
            }
        }
        if (all_f8kv) {
            const uint64_t isa_pre_canon  = rt_->load_tpc_elf((odir / "opt_qsa_pre_canon_f8kv.o").string());
            const uint64_t isa_dec_pre    = rt_->load_tpc_elf((odir / "opt_dec_qsa_pre_f8kv.o").string());
            const uint64_t isa_dec_q8     = rt_->load_tpc_elf((odir / "opt_dec_qsa_attn_q8_f8kv.o").string());
            const uint64_t isa_dec_split  = rt_->load_tpc_elf((odir / "opt_qsa_attn_dec_split_f8kv.o").string());
            const uint64_t isa_dec_direct = rt_->load_tpc_elf((odir / "opt_qsa_attn_dec_direct_f8kv.o").string());
            const uint64_t isa_v2_gather  = dec_v2 ? rt_->load_tpc_elf((odir / "opt_dec_v2_qsa_kv_gather_f8kv.o").string()) : 0ull;
            const uint64_t isa_v2_fin     = dec_v2 ? rt_->load_tpc_elf((odir / "opt_dec_v2_qsa_union_finalize_f8kv.o").string()) : 0ull;
            if (isa_pre_canon && isa_dec_pre && isa_dec_q8 && isa_dec_split && isa_dec_direct &&
                (!dec_v2 || (isa_v2_gather && isa_v2_fin))) {
                kb_.qsa_pre              = isa_pre_canon;
                kb_.opt_dec_qsa_pre      = isa_dec_pre;
                kb_.opt_dec_qsa_attn_q8  = isa_dec_q8;
                kb_.qsa_attn_dec_split   = isa_dec_split;
                kb_.qsa_attn_dec_direct  = isa_dec_direct;
                if (dec_v2) {
                    dec_v2->qsa_kv_gather      = isa_v2_gather;
                    dec_v2->qsa_union_finalize = isa_v2_fin;
                }
                rt_->flush_icache_if_dirty();
                fp8_kv_active_ = true;
                if (cfg_.kv_pool_tokens == 2097152u) {
                    // FP8 KV halves QSA K/V HBM (840 MiB/unit vs 1,480 MiB/unit): bump default pool to 3M tokens (39.38 GiB)!
                    cfg_.kv_pool_tokens = 3145728u;
                }
            }
        }
    }
    if (cfg_.verbose && dec_v2 && dec_v2->active) {
        std::printf("[qwen4_engine] Decode V2 active: fp8_lm_head=%d splitk_all=%d v2_moe=%d\n",
                    int(dec_v2->use_fp8_lm_head), int(dec_v2->use_splitk_all), int(dec_v2->use_v2_moe));
    }

    // 4. Load Host-RAM PLE Table (19.07 GiB mmap, AVX-512VBMI LUT) + non-blocking MADV_WILLNEED pre-fault
    ple_host_ = std::make_unique<Qwen4PleHost>(cfg_.ple_meta_path, cfg_.ple_bin_path, cfg_.ple_threads, false);
    {
        const char* dis_pf = std::getenv("QWEN4_DISABLE_PLE_PREFAULT");
        const bool want_pf = !(dis_pf && dis_pf[0] && std::atoi(dis_pf) != 0);
        const uint8_t* ple_ptr = ple_host_->table_data();
        const uint64_t ple_bytes = ple_host_->total_bytes();
        if (want_pf && ple_ptr != nullptr && ple_bytes > 0ull) {
            ple_prefault_stop_.store(false, std::memory_order_relaxed);
            const std::string ple_path = cfg_.ple_bin_path;
            ple_prefault_thread_ = std::thread([this, ple_ptr, ple_bytes, ple_path]() {
                // 4-thread sequential page-cache warm (`pread` 2 MiB chunks) + 4 KiB PTE touch:
                // populates BOTH Linux page cache AND process PTEs at full NVMe/RAM bandwidth
                // (~1.4 s warm / ~12 s cold vs slow 1-thread MADV_WILLNEED leaving 70% uncached!).
                constexpr int kThreads = 4;
                auto worker = [this, ple_ptr, ple_bytes, &ple_path](int tid) {
                    constexpr uint64_t kChunk = 2ull << 20;  // 2 MiB chunks for instant cancellation
                    const uint64_t s = ((ple_bytes * uint64_t(tid)) / uint64_t(kThreads)) & ~4095ull;
                    const uint64_t e = (tid + 1 < kThreads)
                        ? (((ple_bytes * uint64_t(tid + 1)) / uint64_t(kThreads)) & ~4095ull)
                        : ple_bytes;
                    int fd = ple_path.empty() ? -1 : ::open(ple_path.c_str(), O_RDONLY);
                    std::vector<uint8_t> buf;
                    if (fd >= 0) {
                        (void)::posix_fadvise(fd, off_t(s), off_t(e - s), POSIX_FADV_SEQUENTIAL);
                        buf.resize(kChunk);
                    }
                    uint64_t acc = 0ull;
                    for (uint64_t off = s; off < e; off += kChunk) {
                        if (ple_prefault_stop_.load(std::memory_order_acquire)) break;
                        const size_t len = static_cast<size_t>(std::min<uint64_t>(kChunk, e - off));
                        if (fd >= 0) {
                            const ssize_t rd = ::pread(fd, buf.data(), len, off_t(off));
                            (void)rd;
                        } else {
                            (void)::madvise(const_cast<uint8_t*>(ple_ptr + off), len, MADV_WILLNEED);
                        }
                        // Touch 1 byte per 4 KiB page so process PTEs are mapped with zero minor faults!
                        const volatile uint8_t* vp = ple_ptr + off;
                        for (size_t p = 0u; p < len; p += 4096u) {
                            acc += vp[p];
                        }
                    }
                    if (fd >= 0) ::close(fd);
                    (void)acc;
                };
                std::array<std::thread, kThreads> ws;
                for (int t = 0; t < kThreads; ++t) ws[size_t(t)] = std::thread(worker, t);
                for (auto& th : ws) if (th.joinable()) th.join();
            });
        }
    }

    // 5. Optional DFlash2 5-layer Speculative Drafter (`qwen4_dflash2.ep4w`, ~324 MiB HBM)
    uint64_t df_hbm_bytes = 0;
    if (cfg_.enable_dflash2 && !cfg_.dflash2_ep4w_path.empty()) {
        df_loader_ = std::make_unique<Ep4wLoader>(cfg_.dflash2_ep4w_path, /*sequential_hint=*/true);
        DFlash2Config df_cfg;
        df_cfg.tpc_dir                    = cfg_.tpc_dir;
        df_cfg.desc_dir                   = cfg_.df_mme_desc_dir;
        df_cfg.use_fp8_layers             = cfg_.dflash2_fp8_layers;
        df_cfg.use_fp8_lm_head            = cfg_.dflash2_fp8_lm_head && mw.lm_head.has_fp8();
        df_cfg.max_rope_seq               = std::max<uint32_t>(cfg_.kv_cap + 256u, 65536u);
        df_cfg.max_slots                  = uint32_t(std::max(1, cfg_.max_slots));
        df_cfg.external_embed_tokens_bf16 = mw.embed_tokens.addr;
        df_cfg.external_lm_head_bf16      = mw.lm_head.bf16.addr;
        df_cfg.external_lm_head_f8_w      = mw.lm_head.w.addr;
        df_cfg.external_lm_head_f8_s_int  = mw.lm_head.s_int.addr;
        dflash2_ = std::make_unique<Qwen4DFlash2Engine>(*rt_, *df_loader_, df_cfg);
        df_hbm_bytes = dflash2_->hbm_used_bytes();
    }

    // 6. Precompute RoPE table (`F32 [64, kv_cap]`)
    d_rope_ = build_rope_table_hbm(sess_->id(), *rt_, cfg_.kv_cap);

    // 7. Allocate Multi-Slot Persistent HBM State Pool (`cfg_.max_slots`)
    //    Auto-activate Dynamic Binary-Buddy QSA KV Pool when `max_slots * kv_cap > kv_pool_tokens` (e.g., 16 slots @ 1M
    //    sharing a 2,097,152-token = 46.25 GiB Buddy Arena -> 16x64K + 1x1M free, or 8x256K, or 2x1M dynamically!).
    const uint32_t kv_cap         = cfg_.kv_cap;
    const uint32_t comp_cap       = kv_cap / QSA_IDX_RATIO;
    const uint64_t comp_align     = (comp_cap > 8192u) ? 16384ull : ((comp_cap > 4096u) ? 8192ull : 4096ull);
    const uint32_t comp_cap_alloc = static_cast<uint32_t>(align_up(comp_cap, comp_align));

    dynamic_kv_pool_ = (cfg_.kv_pool_tokens >= kBuddyUnitTokens) &&
                       (cfg_.kv_cap >= 2u * kBuddyUnitTokens) &&
                       (uint64_t(cfg_.max_slots) * uint64_t(cfg_.kv_cap) > uint64_t(cfg_.kv_pool_tokens));

    const uint64_t qsa_kv_bytes   = uint64_t(QSA_HKV) * kv_cap * QSA_D * kv_elem_bytes();
    const uint64_t qsa_raw_bytes  = uint64_t(kv_cap) * QSA_IDX_D * 2ull;
    const uint64_t qsa_comp_bytes    = uint64_t(comp_cap_alloc) * QSA_IDX_D * 2ull;
    const uint64_t qsa_comp_f8_bytes = uint64_t(comp_cap_alloc) * QSA_IDX_D;
    const uint64_t gdn_cs_bytes   = 3ull * GDN_QKV_DIM * 2ull;
    const uint64_t gdn_rs_bytes   = uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull;
    const uint64_t gdn_rs_bf_bytes = uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull;
    const uint64_t ple_cs_bytes   = 9ull * HC_DIM * 2ull;
    const uint64_t mtp_mh_bytes   = uint64_t(HC_DIM) * 2ull;
    const uint64_t saved_mh_bytes = cfg_.allocate_mtp_kv ? (2048ull * HC_DIM * 2ull) : 4096ull;

    uint64_t slot_stride = 0;
    auto splan = [&](uint64_t n) -> uint64_t {
        const uint64_t p = align_up(slot_stride, 4096ull);
        slot_stride = align_up(p + n, 4096ull);
        return p;
    };

    std::array<uint64_t, Qwen4Dims::NUM_FULL_LAYERS> off_qk{}, off_qv{}, off_qr{}, off_qc{}, off_qcf8{};
    if (!dynamic_kv_pool_) {
        for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
            off_qk[i]   = splan(qsa_kv_bytes);
            off_qv[i]   = splan(qsa_kv_bytes);
            off_qr[i]   = splan(qsa_raw_bytes);
            off_qc[i]   = splan(qsa_comp_bytes);
            off_qcf8[i] = splan(qsa_comp_f8_bytes);
        }
    }
    std::array<uint64_t, Qwen4Dims::NUM_GDN_LAYERS> off_gr{};
    for (size_t i = 0; i < Qwen4Dims::NUM_GDN_LAYERS; ++i) off_gr[i] = splan(gdn_rs_bytes);
    const uint64_t off_mtp_k   = splan(cfg_.allocate_mtp_kv ? qsa_kv_bytes   : 4096ull);
    const uint64_t off_mtp_v   = splan(cfg_.allocate_mtp_kv ? qsa_kv_bytes   : 4096ull);
    const uint64_t off_mtp_r   = splan(cfg_.allocate_mtp_kv ? qsa_raw_bytes  : 4096ull);
    const uint64_t off_mtp_c   = splan(cfg_.allocate_mtp_kv ? qsa_comp_bytes : 4096ull);
    const uint64_t off_mtp_mh  = splan(mtp_mh_bytes);
    const uint64_t off_sav_mh  = splan(saved_mh_bytes);
    const uint64_t off_tk_out  = splan(kGpuTopK64BundleBytes);

    // Contiguous multi-slot pools for zero-patch 24-TPC Batched Decode V3 (each slot's 30L slice stays contiguous!)
    const uint64_t slot_gdn_conv_bytes = uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * gdn_cs_bytes;       // 30 * 48 KiB
    const uint64_t slot_gdn_rec_bytes  = uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * gdn_rs_bf_bytes;    // 30 * 1 MiB
    const uint64_t slot_ple_conv_bytes = ple_cs_bytes;                                             // 144 KiB
    const uint64_t slot_tk_pen_stride  = 32768ull;                                                 // 8192 I32 words
    const uint64_t ns = uint64_t(cfg_.max_slots);

    uint64_t arena_off = slot_stride * ns;
    auto aplan = [&](uint64_t n) -> uint64_t {
        const uint64_t p = align_up(arena_off, 4096ull);
        arena_off = align_up(p + n, 4096ull);
        return p;
    };
    const uint64_t pool_off_gdn_conv = aplan(ns * slot_gdn_conv_bytes);
    const uint64_t pool_off_gdn_rec  = aplan(ns * slot_gdn_rec_bytes);
    const uint64_t pool_off_ple_conv = aplan(ns * slot_ple_conv_bytes);
    const uint64_t pool_off_tk_pen   = aplan(ns * slot_tk_pen_stride);
    const uint64_t pool_off_tk_batch = aplan(65536ull);
    const uint64_t gdn_log_bytes     = (dec_v2 && dec_v2->use_v8_lazy_gdn)
                                       ? (uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * ns * 2ull * 16ull * 41ull * 64ull * 4ull)
                                       : 0ull;
    const uint64_t pool_off_gdn_log  = gdn_log_bytes ? aplan(gdn_log_bytes) : 0ull;
    const uint64_t all_slots_bytes   = arena_off;
    const uint64_t v2_hc_extra       = (dec_v2 && dec_v2->want_v2_hc)
                                       ? align_up(v2_hc_total_bytes(dec_v2->use_v7_hc_tpc), 4096ull) : 0ull;
    slots_hbm_arena_ = DeviceMem(sess_->id(), static_cast<size_t>(all_slots_bytes + v2_hc_extra));
    const uint64_t all_gdn_conv_base = slots_hbm_arena_.addr() + pool_off_gdn_conv;
    const uint64_t all_gdn_rec_base  = slots_hbm_arena_.addr() + pool_off_gdn_rec;
    const uint64_t all_ple_conv_base = slots_hbm_arena_.addr() + pool_off_ple_conv;
    const uint64_t all_tk_pen_base   = slots_hbm_arena_.addr() + pool_off_tk_pen;
    if (dec_v2) {
        dec_v2->all_gdn_conv          = all_gdn_conv_base;
        dec_v2->all_gdn_rec_bf16      = all_gdn_rec_base;
        dec_v2->gdn_log_pool          = gdn_log_bytes ? (slots_hbm_arena_.addr() + pool_off_gdn_log) : 0ull;
        dec_v2->all_ple_conv          = all_ple_conv_base;
        dec_v2->all_topk64_pen_bitset = all_tk_pen_base;
        dec_v2->batch_topk64_out      = slots_hbm_arena_.addr() + pool_off_tk_batch;
        dec_v2->max_slots             = uint32_t(cfg_.max_slots);
        dec_v2->pen_shadows.assign(size_t(cfg_.max_slots), DecodeV2Bank::SlotBitsetShadow{});
    }
    uint64_t buddy_bytes = 0ull;
    if (dynamic_kv_pool_) {
        buddy_total_units_ = std::max<uint32_t>(16u, cfg_.kv_pool_tokens / kBuddyUnitTokens);
        buddy_total_units_ = (buddy_total_units_ / 16u) * 16u;
        buddy_bytes = uint64_t(buddy_total_units_) * buddy_unit_bytes();
        kv_buddy_arena_ = DeviceMem(sess_->id(), static_cast<size_t>(buddy_bytes));
        if (dec_v2) {
            dec_v2->kv_buddy_arena_addr = kv_buddy_arena_.addr();
            dec_v2->kv_buddy_arena_rows = uint32_t(buddy_bytes / 256ull);
            dec_v2->v7_kv_arena_addr    = kv_buddy_arena_.addr();
            dec_v2->v7_kv_arena_rows    = uint32_t(buddy_bytes / 256ull);
        }
        for (auto& fl : buddy_free_) fl.clear();
        for (uint32_t u = 0; u < buddy_total_units_; u += 16u) {
            buddy_free_[kMaxBuddyOrder].push_back(int(u));
        }
    } else if (dec_v2) {
        dec_v2->v7_kv_arena_addr = slots_hbm_arena_.addr();
        dec_v2->v7_kv_arena_rows = uint32_t(all_slots_bytes / 256ull);
    }
    if (v2_hc_extra > 0ull) {
        if (populate_decode_v2_hc_weights(*dec_v2, *full_loader_, *rt_,
                                          slots_hbm_arena_.addr() + all_slots_bytes, cfg_.verbose)) {
            for (size_t i = 0; i < 80; ++i) {
                hc_up_f8_[i] = {dec_v2->hc[i].up_mme, dec_v2->hc[i].up_sint};
            }
            has_hc_up_f8_ = true;
        }
        if (cfg_.verbose) {
            std::printf("[qwen4_engine] Decode V2 status: fp8_lm_head=%d splitk_all=%d v2_moe=%d(c8=%d,mc=%d,b64=%d) v2_hc_mme=%d(par=%d,inv=%.1f) gdn_fused=%d fp8_out=%d qsa_union=%d(m%d,kt8=%d) topk64=%d\n",
                        int(dec_v2->use_fp8_lm_head), int(dec_v2->use_splitk_all),
                        int(dec_v2->use_v2_moe), int(dec_v2->use_v2_moe_c8), dec_v2->v2_moe_max_chunk,
                        int(dec_v2->moe_lpt_b64 != 0ull),
                        int(dec_v2->use_v2_hc_t8), int(dec_v2->use_v2_par_norm), dec_v2->v2_hcd_inv_s,
                        int(dec_v2->use_v2_gdn_fused), dec_v2->v2_fp8_out_mode,
                        int(dec_v2->use_v2_qsa_union), dec_v2->v2_qsa_union_mode, dec_v2->v2_qsa_union_kt8,
                        int(dec_v2->use_v2_topk64));
        }
    }
    slots_.resize(size_t(cfg_.max_slots));
    for (int s = 0; s < cfg_.max_slots; ++s) {
        auto& st = slots_[size_t(s)];
        const uint64_t base = slots_hbm_arena_.addr() + uint64_t(s) * slot_stride;
        st.slot_id        = s;
        if (!dynamic_kv_pool_) {
            st.kv_cap         = kv_cap;
            st.comp_cap       = comp_cap;
            st.comp_cap_alloc = comp_cap_alloc;
            st.buddy_unit     = -1;
            st.buddy_order    = -1;
            for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
                st.qsa_k[i]         = base + off_qk[i];
                st.qsa_v[i]         = base + off_qv[i];
                st.qsa_raw_k[i]     = base + off_qr[i];
                st.qsa_comp_k[i]    = base + off_qc[i];
                st.qsa_comp_k_f8[i] = base + off_qcf8[i];
            }
        } else {
            st.kv_cap         = 0u;
            st.comp_cap       = 0u;
            st.comp_cap_alloc = 0u;
            st.buddy_unit     = -1;
            st.buddy_order    = -1;
            // Pre-assign 1x 64K buddy block per slot (units 0..max_slots-1), keeping units 16..31 free as a 1M block!
            const int u = buddy_alloc_locked(0);
            if (u >= 0) {
                assign_slot_buddy_ptrs(st, u, 0);
            }
        }
        for (size_t i = 0; i < Qwen4Dims::NUM_GDN_LAYERS; ++i) {
            st.gdn_conv[i]     = all_gdn_conv_base + uint64_t(s) * slot_gdn_conv_bytes + uint64_t(i) * gdn_cs_bytes;
            st.gdn_rec[i]      = base + off_gr[i];
            st.gdn_rec_bf16[i] = all_gdn_rec_base  + uint64_t(s) * slot_gdn_rec_bytes  + uint64_t(i) * gdn_rs_bf_bytes;
        }
        st.ple_conv          = all_ple_conv_base + uint64_t(s) * slot_ple_conv_bytes;
        st.mtp_k             = base + off_mtp_k;
        st.mtp_v             = base + off_mtp_v;
        st.mtp_raw_k         = base + off_mtp_r;
        st.mtp_comp_k        = base + off_mtp_c;
        st.mtp_cur_mh        = base + off_mtp_mh;
        st.saved_mh_buf      = base + off_sav_mh;
        st.topk64_pen_bitset = all_tk_pen_base + uint64_t(s) * slot_tk_pen_stride;
        st.topk64_out_bundle = base + off_tk_out;
        st.gdn_bf16_synced_pos = 0xFFFFFFFFu;
        st.ple_ctx.reset(ple_host_->eos_token_id());
    }

    // 8. Allocate SRAM & HBM Workspaces (`max_R = 64` -> ~29 MiB / 48 MiB SRAM, enables B=2..16 batched decode!)
    dec_sram_ = DecodeSramLayout::build(rt_->sram_base(), rt_->sram_size(), /*max_R=*/64u);
    if (dec_v2) {
        dec_v2->lazy_meta_sram = dec_sram_.mtp_pos_slots + 1408ull;
    }
    if (dec_v2 && dec_v2->active && dec_v2->use_v6_sram_pin) {
        init_decode_v6_sram_pins(*dec_v2, sess_->id(), *rt_, resident_.weights, dec_sram_,
                                 kb_.opt_dec_gdn_commit_bf16, cfg_.verbose);
    }
    spec_buf_.allocate(sess_->id());
    pf_hbm_.allocate(sess_->id(), cfg_.kv_cap);
    h_ple_scratch_.resize(size_t(PrefillHbmWorkspace::kMaxChunk) * H);
    h_mtp_emb_scratch_.resize(size_t(16u) * H);

    // Zero DecodeSram FP8/scale scratch once so padded rows (T < R_mme) never hold NaN/garbage
    {
        std::vector<uint8_t> z_sram(64ull * HC_DIM * 2ull, 0);
        const std::array<DirectRuntime::UploadSpan, 6> z_ops = {{
            {z_sram.data(), dec_sram_.x_norm_f8,     64ull * HC_DIM},
            {z_sram.data(), dec_sram_.x_norm_s,      64ull * 64ull * 4ull},
            {z_sram.data(), dec_sram_.gdn_normed_f8, 64ull * GDN_Z_DIM},
            {z_sram.data(), dec_sram_.attn_gated_f8, 64ull * Qwen4Dims::QSA_Q_DIM},
            {z_sram.data(), dec_sram_.u_f8,          64ull * H},
            {z_sram.data(), dec_sram_.u_s,           64ull * 64ull * 4ull},
        }};
        rt_->upload_batch_sync(z_ops);
    }

    // Zero full QSA KV arena once at startup (~16 ms @ 2.45 TB/s) so virgin slots never inherit stale
    // HBM bytes (e.g. `0x80` = Gaudi2 FP8 E4M3-143 NaN from prior runs) in unwritten 4-token/tile tails!
    if (dynamic_kv_pool_ && buddy_bytes > 0ull) {
        zero_hbm_range(kv_buddy_arena_.addr(), buddy_bytes);
    } else if (all_slots_bytes > 0ull) {
        zero_hbm_range(slots_hbm_arena_.addr(), all_slots_bytes);
    }

    // Zero all slots initially via fast on-device synMemsetD32Async!
    for (int s = 0; s < cfg_.max_slots; ++s) {
        reset_slot(s);
    }

    const uint64_t tot_hbm = resident_.stats.total_bytes + df_hbm_bytes + d_rope_.size() +
                             all_slots_bytes + v2_hc_extra + buddy_bytes + spec_buf_.total_bytes + pf_hbm_.total_bytes;
    total_hbm_gib_ = double(tot_hbm) / double(1ull << 30);
    initialized_   = true;

    if (cfg_.verbose) {
        std::printf("[qwen4_engine] Ready! mode=%s | fast6c=%d(gdn_bf16=%d,fp8_kv=%d,fp8_out=%d,fp8_hcd=%d,opt_idx_dec=%d,idx1m=%d,mtp_kv=%d,buddy=%d) "
                    "| 40L=%.2f GiB | DFlash2=%.2f GiB (%ux10MiB) | %d slots @ max_kv=%u (fixed=%.2f + buddy=%.2f GiB, %u units) "
                    "| scratch=%.2f GiB | TOTAL HBM=%.2f / 96 GiB | DecodeSRAM=%.2f / 48 MiB\n",
                    use_fp8_core_ ? "DenseFp8Core" : "DenseBf16All",
                    fast_decode_6c_active_ ? 1 : 0,
                    gdn_bf16_active_ ? 1 : 0,
                    fp8_kv_active_ ? 1 : 0,
                    cfg_.use_fp8_out_fused ? 1 : 0,
                    cfg_.use_fp8_hc_down ? 1 : 0,
                    (opt_idx_dec && opt_idx_dec->available) ? 1 : 0,
                    (opt_idx_dec && opt_idx_dec->tile_top512 != 0ull && opt_idx_dec->merge_top512 != 0ull) ? 1 : 0,
                    cfg_.allocate_mtp_kv ? 1 : 0,
                    dynamic_kv_pool_ ? 1 : 0,
                    resident_.stats.total_gib,
                    double(df_hbm_bytes) / double(1ull << 30),
                    dflash2_ ? dflash2_->max_slots() : 0u,
                    cfg_.max_slots, kv_cap,
                    double(all_slots_bytes) / double(1ull << 30),
                    double(buddy_bytes) / double(1ull << 30),
                    buddy_total_units_,
                    double(spec_buf_.total_bytes + pf_hbm_.total_bytes) / double(1ull << 30),
                    total_hbm_gib_,
                    double(dec_sram_.total_bytes) / double(1ull << 20));
        std::fflush(stdout);
    }
}

void Qwen4ModelEngine::validate_slot(int slot_id) const {
    if (!initialized_) throw std::runtime_error("Qwen4ModelEngine not initialized");
    if (slot_id < 0 || size_t(slot_id) >= slots_.size()) {
        throw std::out_of_range("Invalid slot_id=" + std::to_string(slot_id));
    }
}

uint32_t Qwen4ModelEngine::decode_mme_bucket(uint32_t T) {
    if (T <= 1u) return 1u;
    if (T <= 4u) return 4u;
    if (T == 5u) return 5u;
    if (T == 6u) return 6u;
    if (T <= 8u) return 8u;
    if (T <= 16u) return 16u;
    throw std::invalid_argument("decode_mme_bucket: unsupported T=" + std::to_string(T));
}

uint32_t Qwen4ModelEngine::idx_tiles_for_pos(uint32_t max_pos, uint32_t W_blk) {
    const uint32_t n_vis = (max_pos + 1u) / QSA_IDX_RATIO;
    if (n_vis <= QSA_IDX_BLOCKS) return 0u;  // Dense regime (pos <= 2050!)
    const uint32_t raw_tiles = (n_vis + W_blk - 1u) / W_blk;
    // Quantize W_blk=4096 tiers cleanly ({1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64}) so at most 9 buckets
    // cover 0..512K (11 up to 1M), cutting decode_chains_ & mtp_fast_plans_ SCAL metadata nearly in half
    // while staying <= comp_cap_alloc for every power-of-2 kv_cap (32K..1M)!
    if (W_blk == 4096u) {
        if (raw_tiles <= 2u)  return raw_tiles;
        if (raw_tiles <= 4u)  return 4u;
        if (raw_tiles <= 6u)  return 6u;
        if (raw_tiles <= 8u)  return 8u;
        if (raw_tiles <= 12u) return 12u;
        if (raw_tiles <= 16u) return 16u;
        if (raw_tiles <= 24u) return 24u;
        if (raw_tiles <= 32u) return 32u;
        return ((raw_tiles + 15u) / 16u) * 16u;
    }
    return raw_tiles;
}

// `reset_slot()` is defined below `KvFastDmaRing` so it can use fast on-device `synMemsetD32Async` (< 1 ms @ 1M ctx!).

// =============================================================================
// Decode/Verify Layer Plan Builders (`T = 1..16`, `R_mme in {1, 4, 5, 6, 8, 16}`)
// =============================================================================

void Qwen4ModelEngine::patch_chain_for_slot(CachedDecodeChain& ch, const Qwen4SlotState& slot) {
    std::vector<DirectPlan*> flush_ptrs;
    bool any_host = false;

    auto resolve_base = [&](const SlotPatchEntry& e) noexcept -> uint64_t {
        switch (e.kind) {
            case SlotPatchKind::PleConv:    return slot.ple_conv;
            case SlotPatchKind::GdnConv:    return slot.gdn_conv[e.layer_idx];
            case SlotPatchKind::GdnRecF32:  return slot.gdn_rec[e.layer_idx];
            case SlotPatchKind::GdnRecBf16: return slot.gdn_rec_bf16[e.layer_idx];
            case SlotPatchKind::QsaK:       return slot.qsa_k[e.layer_idx];
            case SlotPatchKind::QsaV:       return slot.qsa_v[e.layer_idx];
            case SlotPatchKind::QsaRawK:    return slot.qsa_raw_k[e.layer_idx];
            case SlotPatchKind::QsaCompK:   return slot.qsa_comp_k[e.layer_idx];
        }
        return 0ull;
    };

    if (ch.shared_core != nullptr && !ch.shared_core->slot_patches.empty() &&
        ch.shared_core->patched_slot != slot.slot_id) {
        auto& sc = *ch.shared_core;
        std::array<uint8_t, 12> sc_touched{};
        auto sc_plan = [&](size_t idx) noexcept -> DirectPlan* {
            if (idx == 0u) return sc.plan_l0.get();
            if (idx <= 10u) return sc.gdn_blocks[idx - 1u].get();
            return sc.plan_head.get();
        };
        for (const auto& e : sc.slot_patches) {
            DirectPlan* p = sc_plan(e.plan_idx);
            if (p != nullptr) {
                p->patch_addr(e.tag, resolve_base(e) + e.byte_off);
                sc_touched[e.plan_idx] = 1u;
            }
        }
        for (size_t i = 0u; i < sc_touched.size(); ++i) {
            if (!sc_touched[i]) continue;
            DirectPlan* p = sc_plan(i);
            if (!p) continue;
            if (p->is_host_code()) any_host = true;
            else                   flush_ptrs.push_back(p);
        }
        sc.patched_slot       = slot.slot_id;
        sc.patched_buddy_unit = slot.buddy_unit;
        sc.patched_kv_cap     = slot.kv_cap;
    }

    if (!ch.slot_patches.empty() &&
        (ch.patched_slot != slot.slot_id ||
         ch.patched_buddy_unit != slot.buddy_unit ||
         ch.patched_kv_cap != slot.kv_cap)) {
        std::vector<uint8_t> touched(ch.plans.size(), 0u);
        for (const auto& e : ch.slot_patches) {
            ch.plans[e.plan_idx]->patch_addr(e.tag, resolve_base(e) + e.byte_off);
            touched[e.plan_idx] = 1u;
        }
        for (size_t i = 0; i < ch.plans.size(); ++i) {
            if (!touched[i]) continue;
            if (ch.plans[i]->is_host_code()) any_host = true;
            else                             flush_ptrs.push_back(ch.plans[i].get());
        }
        ch.patched_slot       = slot.slot_id;
        ch.patched_buddy_unit = slot.buddy_unit;
        ch.patched_kv_cap     = slot.kv_cap;
    }

    if (any_host) __sync_synchronize();
    if (!flush_ptrs.empty()) rt_->flush_patches(flush_ptrs);
}

std::unique_ptr<DirectPlan> Qwen4ModelEngine::build_decode_ple_plan(
    const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
    bool is_spec, uint64_t x_in_addr, uint64_t x_out_addr,
    std::vector<SlotPatchEntry>* patch_log, uint16_t plan_idx, bool use_host_code)
{
    const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint64_t k_dst = is_spec ? spec_buf_.ver_ple_k : dec_sram_.ple_k;
    const uint64_t v_dst = is_spec ? spec_buf_.ver_ple_v : dec_sram_.ple_v;

    auto pl = std::make_unique<DirectPlan>(*rt_);
    if (use_host_code) pl->set_host_code(true);
    SobBook sb;
    const int s_proj = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("ple_k_bf16" + rtag), dec_sram_.e_ple, pw.key_proj.bf16.addr,   k_dst, -1, s_proj);
    add_mme_tr(*pl, sb, mme_.get("ple_v_bf16" + rtag), dec_sram_.e_ple, pw.value_proj.bf16.addr, v_dst, -1, s_proj);

    const std::array<DirectTpcTensor, 10> ts_ple = {
        t2d(x_in_addr,              DType::BF16, HC_DIM, R_mme),
        t2d(k_dst,                  DType::BF16, HC_DIM, R_mme),
        t2d(v_dst,                  DType::BF16, H,      R_mme),
        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
        t1d(pw.norm_key.addr,       DType::F32,  HC_DIM),
        t1d(pw.norm_query.addr,     DType::F32,  HC_DIM),
        t1d(pw.norm_conv.addr,      DType::F32,  HC_DIM),
        t2d(pw.conv1d.addr,         DType::BF16, HC_DIM, 4u),
        t2d(x_out_addr,             DType::BF16, HC_DIM, R_mme),
        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
    };
    const int ptag = patch_log ? stag_ple_conv() : -1;
    const std::array<int, 10> ple_tags = {-1, -1, -1, ptag, -1, -1, -1, -1, -1, -1};
    const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), T};
    add_tpc_tr(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u, s_proj, -1,
               patch_log ? std::span<const int>(ple_tags) : std::span<const int>{});
    record_slot_patch(patch_log, plan_idx, ptag, SlotPatchKind::PleConv, 0);
    pl->prepare();
    return pl;
}

std::unique_ptr<DirectPlan> Qwen4ModelEngine::build_decode_gdn_layer_plan(
    int lid, const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
    bool is_spec, uint64_t x_in_addr, uint64_t x_out_addr,
    std::vector<SlotPatchEntry>* patch_log, uint16_t plan_idx, bool use_host_code)
{
    const auto& lw = resident_.weights.layers[size_t(lid)];
    const auto& gw = lw.gdn;
    const auto& mw = lw.moe;
    const int gdn_i = gdn_layer_idx(lid);
    const int tap_i = dflash_tap_index(lid);

    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
    const bool sh13_fp8 = use_fp8_core_ && mw.sh_w13.has_fp8();
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint32_t S = R_mme * MOE_TOPK;

    // Zero-cost DFlash2 tap capture: tap layers {20,24,28,32,36} write attn_in straight to dec_sram_.tap_u[tap_i]!
    const uint64_t attn_in_addr = (tap_i >= 0) ? dec_sram_.tap_u[size_t(tap_i)] : dec_sram_.u_bf16;

    // In speculative mode (commit_all==false), save qkvz/ab/attn_s & write states to shadow buffers!
    const uint64_t qkvz_dst  = is_spec ? spec_buf_.ver_qkvz[size_t(gdn_i)]   : dec_sram_.qkvz;
    const uint64_t ab_dst    = is_spec ? spec_buf_.ver_ab[size_t(gdn_i)]     : dec_sram_.ab;
    const uint64_t attn_s_a  = is_spec ? spec_buf_.ver_attn_s[size_t(gdn_i)] : dec_sram_.u_s;
    const uint64_t conv_in   = slot.gdn_conv[size_t(gdn_i)];
    const uint64_t conv_out  = is_spec ? spec_buf_.tmp_gdn_conv[size_t(gdn_i)] : conv_in;
    const uint64_t rec_in    = slot.gdn_rec[size_t(gdn_i)];
    const uint64_t rec_out   = is_spec ? spec_buf_.tmp_gdn_rec[size_t(gdn_i)]  : rec_in;

    auto pl = std::make_unique<DirectPlan>(*rt_);
    if (use_host_code) pl->set_host_code(true);
    SobBook sb;

    // 1. attn_hc: x_in -> x_norm, alpha, attn_in (+ u_f8, attn_s_a if qkvz_fp8)
    const int s_hc1_n = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_in_addr,              DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,    DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,        DType::F32,  4u,     R_mme),
            t1d(lw.attn_hc.norm.addr,   DType::F32,  HC_DIM),
            t2d(lw.attn_hc.inj.addr,    DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,             DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,       DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,     DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,      DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,        DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0au /*norm|inj*/};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, -1, s_hc1_n);
    }
    const int s_hc1_dn = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.attn_hc.down.bf16.addr,
               dec_sram_.z_low, s_hc1_n, s_hc1_dn);
    const int s_hc1_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
        add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc1_dn, s_hc1_si);
    }
    const int s_hc1_up = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.attn_hc.up.bf16.addr,
               dec_sram_.hc_up, s_hc1_si, s_hc1_up);
    const int s_hc1_mx = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,     R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_DIM),
            t2d(attn_in_addr,       DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,     DType::F8,   H,      R_mme),
            t2d(attn_s_a,           DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 1> srfs = {qkvz_fp8 ? 2u : 0u};
        add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc1_up, s_hc1_mx);
    }

    // 2. GDN projections (qkvz + ab) -> conv_dec + scan_dec (1 chunk for T<=8, 2x8 for T=16) -> gdn_out
    const int s_gproj = sb.alloc();
    if (qkvz_fp8) {
        add_mme_tr(*pl, sb, mme_.get("gdn_qkvz_f8" + rtag), dec_sram_.u_f8, gw.qkvz.w.addr, qkvz_dst, s_hc1_mx, s_gproj);
    } else {
        add_mme_tr(*pl, sb, mme_.get("gdn_qkvz_bf16" + rtag), attn_in_addr, gw.qkvz.bf16.addr, qkvz_dst, s_hc1_mx, s_gproj);
    }
    add_mme_tr(*pl, sb, mme_.get("gdn_ab_bf16" + rtag), attn_in_addr, gw.ab.addr, ab_dst, -1, s_gproj);

    const uint32_t apply_scale = qkvz_fp8 ? 1u : 0u;
    const uint32_t n_chunks = (T > 8u) ? 2u : 1u;
    const uint32_t c_len0   = (T > 8u) ? 8u : T;
    int prev_sob = s_gproj;
    for (uint32_t ci = 0; ci < n_chunks; ++ci) {
        const uint32_t t_off = ci * 8u;
        const uint32_t c_len = (ci == 0u) ? c_len0 : (T - 8u);
        const uint64_t qkvz_c = qkvz_dst             + uint64_t(t_off) * GDN_QKVZ_DIM * 2ull;
        const uint64_t ab_c   = ab_dst               + uint64_t(t_off) * Qwen4Dims::GDN_AB_DIM * 2ull;
        const uint64_t xs_c   = attn_s_a             + uint64_t(t_off) * 64ull * 4ull;
        const uint64_t out_c  = dec_sram_.gdn_normed + uint64_t(t_off) * GDN_Z_DIM * 2ull;
        const uint64_t cs_i   = (ci == 0u) ? conv_in  : dec_sram_.conv_mid;
        const uint64_t cs_o   = (ci + 1u == n_chunks) ? conv_out : dec_sram_.conv_mid;
        const uint64_t rs_i   = (ci == 0u) ? rec_in   : dec_sram_.rec_mid;
        const uint64_t rs_o   = (ci + 1u == n_chunks) ? rec_out  : dec_sram_.rec_mid;

        const int s_cv = sb.alloc();
        const int s_sc = sb.alloc();
        const std::array<DirectTpcTensor, 10> conv_ts = {
            t2d(qkvz_c,           DType::BF16, GDN_QKVZ_DIM, c_len),
            t2d(ab_c,             DType::BF16, Qwen4Dims::GDN_AB_DIM, c_len),
            t2d(cs_i,             DType::BF16, GDN_QKV_DIM,  3u),
            t2d(cs_o,             DType::BF16, GDN_QKV_DIM,  3u),
            t2d(gw.conv1d.addr,   DType::BF16, GDN_QKV_DIM,  4u),
            t1d(gw.neg_exp_A.addr,DType::F32,  GDN_HV),
            t1d(gw.dt_bias.addr,  DType::F32,  GDN_HV),
            t2d(xs_c,             DType::F32,  64u, c_len),
            t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
            t3d(dec_sram_.qkvgb,  DType::F32,  GDN_D, 65u, c_len),
        };
        const int ctag_i = (patch_log && ci == 0u) ? stag_gdn_conv(gdn_i) : -1;
        const int ctag_o = (patch_log && ci + 1u == n_chunks && !is_spec) ? stag_gdn_conv(gdn_i) : -1;
        const std::array<int, 10> conv_tags = {-1, -1, ctag_i, ctag_o, -1, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 3> conv_srfs = {c_len, apply_scale, 1u};
        add_tpc_tr(*pl, sb, kb_.gdn_conv_dec, conv_ts, conv_srfs, 65u, 24u, prev_sob, s_cv,
                   (ctag_i >= 0 || ctag_o >= 0) ? std::span<const int>(conv_tags) : std::span<const int>{});

        const std::array<DirectTpcTensor, 8> scan_ts = {
            t3d(rs_i,             DType::F32,  GDN_D, GDN_D, GDN_HV),
            t3d(rs_o,             DType::F32,  GDN_D, GDN_D, GDN_HV),
            t3d(dec_sram_.qkvgb,  DType::F32,  GDN_D, 65u, c_len),
            t2d(qkvz_c,           DType::BF16, GDN_QKVZ_DIM, c_len),
            t1d(gw.norm.addr,     DType::F32,  GDN_D),
            t2d(xs_c,             DType::F32,  64u, c_len),
            t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
            t2d(out_c,            DType::BF16, GDN_Z_DIM, c_len),
        };
        const int rtag_i = (patch_log && ci == 0u) ? stag_gdn_rec(gdn_i) : -1;
        const int rtag_o = (patch_log && ci + 1u == n_chunks && !is_spec) ? stag_gdn_rec(gdn_i) : -1;
        const std::array<int, 8> scan_tags = {rtag_i, rtag_o, -1, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 4> scan_srfs = {f32_bits(kEps), c_len, apply_scale, 1u};
        add_tpc_tr(*pl, sb, kb_.gdn_scan_dec, scan_ts, scan_srfs, GDN_HV, 24u, s_cv, s_sc,
                   (rtag_i >= 0 || rtag_o >= 0) ? std::span<const int>(scan_tags) : std::span<const int>{});
        prev_sob = s_sc;
    }
    if (patch_log) {
        record_slot_patch(patch_log, plan_idx, stag_gdn_conv(gdn_i), SlotPatchKind::GdnConv,   gdn_i);
        record_slot_patch(patch_log, plan_idx, stag_gdn_rec(gdn_i),  SlotPatchKind::GdnRecF32, gdn_i);
    }

    const int s_gout = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("gdn_out_bf16" + rtag), dec_sram_.gdn_normed, gw.out.bf16.addr,
               dec_sram_.block_out, prev_sob, s_gout);

    // 3. Fused Attn HC Combine + mlp_hc (writes x_after_attn -> x_out_addr, outputs mlp_in + u_f8 + u_s)
    const int s_hc2_n = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
            t2d(lw.mlp_hc.inj.addr,   DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0bu /*combine|norm|inj*/};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_gout, s_hc2_n);
    }
    const int s_hc2_dn = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.mlp_hc.down.bf16.addr,
               dec_sram_.z_low, s_hc2_n, s_hc2_dn);
    const int s_hc2_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
        add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc2_dn, s_hc2_si);
    }
    const int s_hc2_up = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.mlp_hc.up.bf16.addr,
               dec_sram_.hc_up, s_hc2_si, s_hc2_up);
    const int s_hc2_mx = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,     R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_DIM),
            t2d(dec_sram_.u_bf16,   DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,     DType::F8,   H,      R_mme),
            t2d(dec_sram_.u_s,      DType::F32,  1u,     R_mme),
        };
        const std::array<uint32_t, 1> srfs = {2u /*do_quant*/};
        add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc2_up, s_hc2_mx);
    }

    // 4. MoE Block: Router + Shared (BF16 or FP8 sh_w13) + 24-TPC FP8 GEMV + Combine
    const int s_rt_mme = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mw.router.addr,
               dec_sram_.router_logits, s_hc2_mx, s_rt_mme);
    if (sh13_fp8) {
        add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mw.sh_w13.w.addr,
                   dec_sram_.sh_gu_raw, -1, s_rt_mme);
    } else {
        add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mw.sh_w13.bf16.addr,
                   dec_sram_.sh_gu, -1, s_rt_mme);
    }

    int s_pre_rt = s_rt_mme;
    if (sh13_fp8) {
        const int s_ds = sb.alloc();
        const std::array<DirectTpcTensor, 6> ts_ds = {
            t2d(dec_sram_.sh_gu_raw,  DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.u_s,        DType::F32,  1u, R_mme),
            t1d(mw.sh_w13.s_int.addr, DType::F32,  Qwen4Dims::MOE_SH_2I),
            t2d(dec_sram_.sh_gu,      DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u, R_mme),
        };
        const std::array<uint32_t, 1> srf_ds = {3u /*do_descale|write_bf16*/};
        add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_ds, srf_ds, R_mme, 24u, s_rt_mme, s_ds);
        s_pre_rt = s_ds;
    }

    const int s_rt = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts_r = {
            t2d(dec_sram_.router_logits, DType::F32,  MOE_E, R_mme),
            t2d(dec_sram_.u_bf16,        DType::BF16, H,     R_mme),
            t1d(mw.sh_gate.addr,         DType::F32,  H),
            t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.slot_rank,     DType::I32,  MOE_TOPK, R_mme),
            t1d(dec_sram_.src_rows,      DType::I32,  S),
            t1d(dec_sram_.chunks,        DType::I32,  S + 1u),
            t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, R_mme),
        };
        const std::array<uint32_t, 2> srf_r = {1u, 24u};
        add_tpc_tr(*pl, sb, kb_.moe_route, ts_r, srf_r, 24u, 24u, s_pre_rt, s_rt);
    }

    // Overlap sh_w2 MME with 24-TPC FP8 GEMV (w13_swiglu -> w2)
    const int s_g1   = sb.alloc();
    const int s_mrd  = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mw.sh_w2.bf16.addr,
               dec_sram_.sh_out, s_rt, s_mrd);
    {
        const std::array<DirectTpcTensor, 8> t_s1 = {
            t2d(dec_sram_.u_f8,     DType::F8,  H, R_mme),
            t1d(dec_sram_.chunks,   DType::I32, S + 1u),
            t1d(dec_sram_.src_rows, DType::I32, S),
            t3d(mw.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
            t2d(mw.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
            t2d(dec_sram_.u_s,      DType::F32, 1u, R_mme),
            t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
            t2d(dec_sram_.h_s,      DType::F32, 64u, S),
        };
        const std::array<uint32_t, 1> srf_s1 = {24u};
        add_tpc_tr(*pl, sb, kb_.moe_gemv_w13_swiglu, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
    }
    {
        const std::array<DirectTpcTensor, 7> t_s2 = {
            t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
            t1d(dec_sram_.chunks,   DType::I32, S + 1u),
            t1d(dec_sram_.src_rows, DType::I32, S),
            t3d(mw.w2_w.addr,       DType::F8,  H, MOE_I, MOE_E),
            t2d(mw.w2_s.addr,       DType::F32, H, MOE_E),
            t2d(dec_sram_.h_s,      DType::F32, 64u, S),
            t2d(dec_sram_.y_f32,    DType::F32, H, S),
        };
        const std::array<uint32_t, 3> srf_s2 = {24u, 2u, 1u};
        add_tpc_tr(*pl, sb, kb_.moe_gemv_fp8, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
    }

    const int s_cb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t_s3 = {
            t2d(dec_sram_.y_f32,     DType::F32,  H, S),
            t2d(dec_sram_.slot_rank, DType::I32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.topk_wts,  DType::F32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.sh_out,    DType::BF16, H, R_mme),
            t2d(dec_sram_.block_out, DType::BF16, H, R_mme),
        };
        const std::array<uint32_t, 2> srf_s3 = {1u, 24u};
        add_tpc_tr(*pl, sb, kb_.moe_combine, t_s3, srf_s3, 24u, 24u, s_mrd, s_cb);
    }

    // 5. Final MLP HC Combine in-place on x_out_addr
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
            t2d(lw.mlp_hc.inj.addr,   DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 1u /*combine only*/};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_cb, -1);
    }

    pl->prepare();
    return pl;
}

std::unique_ptr<DirectPlan> Qwen4ModelEngine::build_decode_qsa_layer_plan(
    int lid, const Qwen4SlotState& slot, uint32_t T, uint32_t R_mme,
    uint32_t idx_tiles, uint64_t x_in_addr, uint64_t x_out_addr,
    std::vector<SlotPatchEntry>* patch_log, uint16_t plan_idx, bool use_host_code)
{
    const auto& lw = resident_.weights.layers[size_t(lid)];
    const auto& qw = lw.qsa;
    const auto& mw = lw.moe;
    const int qi   = full_attn_idx(lid);

    const bool qkv_fp8  = use_fp8_core_ && qw.qkv.has_fp8();
    const bool sh13_fp8 = use_fp8_core_ && mw.sh_w13.has_fp8();
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint32_t S = R_mme * MOE_TOPK;

    auto pl = std::make_unique<DirectPlan>(*rt_);
    if (use_host_code || (idx_tiles & 0x7FFFu) > 8u) {
        pl->set_host_code(true);
    }
    SobBook sb;

    // 1. attn_hc
    const int s_hc1_n = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
            t2d(lw.attn_hc.inj.addr,  DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0au};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, -1, s_hc1_n);
    }
    const int s_hc1_dn = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.attn_hc.down.bf16.addr,
               dec_sram_.z_low, s_hc1_n, s_hc1_dn);
    const int s_hc1_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
        add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc1_dn, s_hc1_si);
    }
    const int s_hc1_up = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.attn_hc.up.bf16.addr,
               dec_sram_.hc_up, s_hc1_si, s_hc1_up);
    const int s_hc1_mx = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,     R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_DIM),
            t2d(dec_sram_.u_bf16,   DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,     DType::F8,   H,      R_mme),
            t2d(dec_sram_.u_s,      DType::F32,  1u,     R_mme),
        };
        const std::array<uint32_t, 1> srfs = {qkv_fp8 ? 2u : 0u};
        add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc1_up, s_hc1_mx);
    }

    // 2. QSA: qkvg + idx_qk -> qsa_pre -> [optional sparse indexer] -> FlashGQA + Gate -> qsa_o
    const int s_qkv = sb.alloc();
    if (qkv_fp8) {
        add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_f8" + rtag), dec_sram_.u_f8, qw.qkv.w.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
    } else {
        add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_bf16" + rtag), dec_sram_.u_bf16, qw.qkv.bf16.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
    }
    add_mme_tr(*pl, sb, mme_.get("qsa_idx_qk_bf16" + rtag), dec_sram_.u_bf16, qw.idx_qk.addr, dec_sram_.idx_qk, -1, s_qkv);

    const int s_pre = sb.alloc();
    {
        const std::array<DirectTpcTensor, 16> ts_pre = {
            t2d(dec_sram_.qkvg,          DType::BF16, QSA_QKV_G_DIM, R_mme),
            t1d(qw.q_norm.addr,          DType::F32,  QSA_D),
            t1d(qw.k_norm.addr,          DType::F32,  QSA_D),
            t2d(d_rope_.addr(),          DType::F32,  QSA_ROPE_DIM,  cfg_.kv_cap),
            t1d(dec_sram_.positions,     DType::I32,  R_mme),
            t4d(dec_sram_.q_grp,         DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
            t3d(slot.qsa_k[size_t(qi)],  kv_dtype(),  QSA_D, slot.kv_cap, QSA_HKV),
            t3d(slot.qsa_v[size_t(qi)],  kv_dtype(),  QSA_D, slot.kv_cap, QSA_HKV),
            t2d(dec_sram_.idx_qk,        DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, R_mme),
            t1d(qw.idx_q_norm.addr,      DType::F32,  QSA_IDX_D),
            t1d(qw.idx_k_norm.addr,      DType::F32,  QSA_IDX_D),
            t3d(dec_sram_.idx_q,         DType::BF16, QSA_IDX_D, QSA_IDX_HQ, R_mme),
            t2d(slot.qsa_raw_k[size_t(qi)],  DType::BF16, QSA_IDX_D, slot.kv_cap),
            t2d(slot.qsa_comp_k[size_t(qi)], DType::BF16, QSA_IDX_D, slot.comp_cap),
            t2d(dec_sram_.u_s,           DType::F32,  1u, R_mme),
            t1d(qkv_fp8 ? qw.qkv.s.addr : dec_sram_.dummy_s, DType::F32, QSA_QKV_G_DIM),
        };
        const int tk = patch_log ? stag_qsa_k(qi) : -1;
        const int tv = patch_log ? stag_qsa_v(qi) : -1;
        const int tr = patch_log ? stag_qsa_raw_k(qi) : -1;
        const int tc = patch_log ? stag_qsa_comp_k(qi) : -1;
        const std::array<int, 16> pre_tags = {-1, -1, -1, -1, -1, -1, tk, tv, -1, -1, -1, -1, tr, tc, -1, -1};
        const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
        add_tpc_tr(*pl, sb, kb_.qsa_pre, ts_pre, srf_pre, R_mme, 24u, s_qkv, s_pre,
                   patch_log ? std::span<const int>(pre_tags) : std::span<const int>{});
        if (patch_log) {
            record_slot_patch(patch_log, plan_idx, tk, SlotPatchKind::QsaK,     qi);
            record_slot_patch(patch_log, plan_idx, tv, SlotPatchKind::QsaV,     qi);
            record_slot_patch(patch_log, plan_idx, tr, SlotPatchKind::QsaRawK,  qi);
            record_slot_patch(patch_log, plan_idx, tc, SlotPatchKind::QsaCompK, qi);
        }
    }

    const int s_pre_attn = emit_decode_sparse_indexer(
        *pl, sb, s_pre, kb_, mme_, get_opt_idx_decode(rt_.get()),
        dec_sram_, slot.qsa_comp_k[size_t(qi)], slot.comp_cap_alloc,
        dec_sram_.positions, T, R_mme, idx_tiles, patch_log, plan_idx, qi);

    const int s_att = sb.alloc();
    emit_decode_qsa_attn_bf16_or_q8(
        *pl, sb, s_pre_attn, s_att, kb_, dec_sram_,
        slot.qsa_k[size_t(qi)], slot.qsa_v[size_t(qi)], slot.kv_cap,
        dec_sram_.positions, T, R_mme, idx_tiles, /*use_fast_q8=*/false, /*qsa_o_f8=*/false,
        nullptr, nullptr, 16.0f,
        patch_log ? stag_qsa_k(qi) : -1,
        patch_log ? stag_qsa_v(qi) : -1,
        kv_dtype());

    const int s_qo = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("qsa_o_bf16" + rtag), dec_sram_.attn_gated, qw.o.bf16.addr,
               dec_sram_.block_out, s_att, s_qo);

    // 3. Fused Attn HC Combine + mlp_hc
    const int s_hc2_n = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
            t2d(lw.mlp_hc.inj.addr,   DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0bu};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_qo, s_hc2_n);
    }
    const int s_hc2_dn = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.mlp_hc.down.bf16.addr,
               dec_sram_.z_low, s_hc2_n, s_hc2_dn);
    const int s_hc2_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
        add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc2_dn, s_hc2_si);
    }
    const int s_hc2_up = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.mlp_hc.up.bf16.addr,
               dec_sram_.hc_up, s_hc2_si, s_hc2_up);
    const int s_hc2_mx = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  1u,     R_mme),
            t1d(dec_sram_.dummy_s,  DType::F32,  HC_DIM),
            t2d(dec_sram_.u_bf16,   DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,     DType::F8,   H,      R_mme),
            t2d(dec_sram_.u_s,      DType::F32,  1u,     R_mme),
        };
        const std::array<uint32_t, 1> srfs = {2u};
        add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc2_up, s_hc2_mx);
    }

    // 4. MoE Block (identical to GDN layer)
    const int s_rt_mme = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mw.router.addr,
               dec_sram_.router_logits, s_hc2_mx, s_rt_mme);
    if (sh13_fp8) {
        add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mw.sh_w13.w.addr,
                   dec_sram_.sh_gu_raw, -1, s_rt_mme);
    } else {
        add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mw.sh_w13.bf16.addr,
                   dec_sram_.sh_gu, -1, s_rt_mme);
    }

    int s_pre_rt = s_rt_mme;
    if (sh13_fp8) {
        const int s_ds = sb.alloc();
        const std::array<DirectTpcTensor, 6> ts_ds = {
            t2d(dec_sram_.sh_gu_raw,  DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.u_s,        DType::F32,  1u, R_mme),
            t1d(mw.sh_w13.s_int.addr, DType::F32,  Qwen4Dims::MOE_SH_2I),
            t2d(dec_sram_.sh_gu,      DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u, R_mme),
        };
        const std::array<uint32_t, 1> srf_ds = {3u};
        add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_ds, srf_ds, R_mme, 24u, s_rt_mme, s_ds);
        s_pre_rt = s_ds;
    }

    const int s_rt = sb.alloc();
    {
        const std::array<DirectTpcTensor, 10> ts_r = {
            t2d(dec_sram_.router_logits, DType::F32,  MOE_E, R_mme),
            t2d(dec_sram_.u_bf16,        DType::BF16, H,     R_mme),
            t1d(mw.sh_gate.addr,         DType::F32,  H),
            t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.slot_rank,     DType::I32,  MOE_TOPK, R_mme),
            t1d(dec_sram_.src_rows,      DType::I32,  S),
            t1d(dec_sram_.chunks,        DType::I32,  S + 1u),
            t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, R_mme),
        };
        const std::array<uint32_t, 2> srf_r = {1u, 24u};
        add_tpc_tr(*pl, sb, kb_.moe_route, ts_r, srf_r, 24u, 24u, s_pre_rt, s_rt);
    }

    const int s_g1  = sb.alloc();
    const int s_mrd = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mw.sh_w2.bf16.addr,
               dec_sram_.sh_out, s_rt, s_mrd);
    {
        const std::array<DirectTpcTensor, 8> t_s1 = {
            t2d(dec_sram_.u_f8,     DType::F8,  H, R_mme),
            t1d(dec_sram_.chunks,   DType::I32, S + 1u),
            t1d(dec_sram_.src_rows, DType::I32, S),
            t3d(mw.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
            t2d(mw.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
            t2d(dec_sram_.u_s,      DType::F32, 1u, R_mme),
            t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
            t2d(dec_sram_.h_s,      DType::F32, 64u, S),
        };
        const std::array<uint32_t, 1> srf_s1 = {24u};
        add_tpc_tr(*pl, sb, kb_.moe_gemv_w13_swiglu, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
    }
    {
        const std::array<DirectTpcTensor, 7> t_s2 = {
            t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
            t1d(dec_sram_.chunks,   DType::I32, S + 1u),
            t1d(dec_sram_.src_rows, DType::I32, S),
            t3d(mw.w2_w.addr,       DType::F8,  H, MOE_I, MOE_E),
            t2d(mw.w2_s.addr,       DType::F32, H, MOE_E),
            t2d(dec_sram_.h_s,      DType::F32, 64u, S),
            t2d(dec_sram_.y_f32,    DType::F32, H, S),
        };
        const std::array<uint32_t, 3> srf_s2 = {24u, 2u, 1u};
        add_tpc_tr(*pl, sb, kb_.moe_gemv_fp8, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
    }

    const int s_cb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t_s3 = {
            t2d(dec_sram_.y_f32,     DType::F32,  H, S),
            t2d(dec_sram_.slot_rank, DType::I32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.topk_wts,  DType::F32,  MOE_TOPK, R_mme),
            t2d(dec_sram_.sh_out,    DType::BF16, H, R_mme),
            t2d(dec_sram_.block_out, DType::BF16, H, R_mme),
        };
        const std::array<uint32_t, 2> srf_s3 = {1u, 24u};
        add_tpc_tr(*pl, sb, kb_.moe_combine, t_s3, srf_s3, 24u, 24u, s_mrd, s_cb);
    }

    // 5. Final MLP HC Combine in-place on x_out_addr
    {
        const std::array<DirectTpcTensor, 10> ts = {
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
            t2d(lw.mlp_hc.inj.addr,   DType::BF16, HC_DIM, 4u),
            t2d(x_out_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 1u};
        add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_cb, -1);
    }

    pl->prepare();
    return pl;
}

std::unique_ptr<DirectPlan> Qwen4ModelEngine::build_decode_head_plan(
    uint32_t T, uint32_t R_mme, uint64_t x_in_addr, uint64_t /*save_mh_dst*/)
{
    const auto& mw = resident_.weights;
    const auto& fhc = mw.final_hc;
    const std::string rtag = "_R" + std::to_string(R_mme);

    auto pl = std::make_unique<DirectPlan>(*rt_);
    SobBook sb;

    // 1. final_hc (norm only, no combine, no inj) -> sample_bf16
    const auto* dec_v2 = get_decode_v2(rt_.get());
    const bool use_fp8_lm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_fp8_lm_head &&
                             fast_decode_6c_active_ && mw.lm_head.has_fp8() &&
                             mme_.has("lm_head_full_f8" + rtag));
    const bool use_v2_hc_t8_head = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_hc_t8 &&
                                    fast_decode_6c_active_ && T >= 1u && T <= 8u &&
                                    mme_.has("hc_down_f8" + rtag) && mme_.has("hc_up_f8" + rtag));

    const int s_mx = sb.alloc();
    if (use_v2_hc_t8_head) {
        const uint64_t tile_amax = dec_sram_.rec_mid + 256ull * 1024ull;
        const uint64_t z_low_f8  = dec_sram_.rec_mid + 512ull * 1024ull;
        const uint64_t z_low_s   = dec_sram_.rec_mid + 576ull * 1024ull;
        const auto& hc80 = dec_v2->hc[80];
        const bool fdn_f8 = dec_v2->use_v2_par_norm && (dec_v2->final_down_mme != 0ull);
        const bool use_v7_hc_head = fdn_f8 && dec_v2->use_v7_hc_tpc && T <= dec_v2->v7_hc_max_T &&
                                    (dec_v2->final_down_s != 0ull) && (hc80.up_tpc != 0ull);
        const float hcd_inv_s = dec_v2->v2_hcd_inv_s;
        const float hcd_q_sc  = 1.0f / hcd_inv_s;
        const int s_n = sb.alloc();
        {
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.block_out, DType::BF16, H,      R_mme),
                t2d(dec_sram_.alpha,     DType::F32,  64u,    R_mme),
                t1d(fhc.norm.addr,       DType::F32,  HC_DIM),
                t1d(dec_sram_.dummy_s,   DType::F32,  H),
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,    DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm_f8, DType::F8,   HC_DIM, R_mme),
                t2d(dec_sram_.x_norm_s,  DType::F32,  64u,    R_mme),
            };
            if (fdn_f8) {
                const std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(1.0f), 4u /*do_q8*/,
                                                      f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
                add_tpc_tr(*pl, sb, dec_v2->hc_comb_norm_par, ts, srfs, 4u * T, 24u, -1, s_n);
            } else {
                const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), 2u | 16u};
                add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, 4u * T, 24u, -1, s_n);
            }
        }
        const int s_hm = use_fp8_lm ? sb.alloc() : s_mx;
        if (use_v7_hc_head) {
            emit_v7_hc_tpc(*pl, sb, *dec_v2,
                           dec_sram_.x_norm_f8, dec_sram_.x_norm_s, dec_sram_.x_norm,
                           dec_v2->final_down_mme, dec_v2->final_down_s,
                           hc80.up_tpc, hc80.up_s_tpc,
                           dec_sram_.hc_up, dec_sram_.sample_bf16, tile_amax,
                           T, R_mme, s_n, s_hm);
        } else {
        const int s_dn = sb.alloc();
        if (fdn_f8) {
            add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), dec_sram_.x_norm_f8, dec_v2->final_down_mme,
                       dec_sram_.z_low, s_n, s_dn);
        } else {
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                       dec_sram_.z_low, s_n, s_dn);
        }
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(fdn_f8 ? dec_sram_.x_norm_s : dec_sram_.dummy_s, DType::F32, 64u, R_mme),
                t1d(fdn_f8 ? dec_v2->final_down_sint : dec_sram_.dummy_s, DType::F32, HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(z_low_f8,           DType::F8,   HC_LOWRANK, R_mme),
                t2d(z_low_s,            DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (fdn_f8 ? 1u : 0u) | 2u | 4u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, T, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_f8" + rtag), z_low_f8, hc80.up_mme,
                   dec_sram_.hc_up, s_si, s_up);
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s,               DType::F32,  64u,    R_mme),
                t1d(hc80.up_sint,          DType::F32,  HC_DIM),
                t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                t3d(tile_amax,             DType::F32,  64u, 16u, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            add_tpc_tr(*pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T, 24u, s_up, s_hm);
        }
        }
        if (use_fp8_lm) {
            const std::array<DirectTpcTensor, 4> ts = {
                t2d(dec_sram_.sample_bf16, DType::BF16, H,   T),
                t3d(tile_amax,             DType::F32,  64u, 16u, T),
                t2d(dec_sram_.sample_f8,   DType::F8,   H,   T),
                t2d(dec_sram_.sample_s,    DType::F32,  64u, T),
            };
            add_tpc_tr(*pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T, 24u, s_hm, s_mx);
        }
    } else {
        const int s_n = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> ts = {
                t2d(x_in_addr,          DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.block_out,DType::BF16, H,      R_mme),
                t2d(dec_sram_.alpha,    DType::F32,  4u,     R_mme),
                t1d(fhc.norm.addr,      DType::F32,  HC_DIM),
                t2d(x_in_addr,          DType::BF16, HC_DIM, 4u),
                t2d(x_in_addr,          DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,     R_mme),
                t2d(dec_sram_.alpha,    DType::F32,  4u,     R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 2u /*norm only*/};
            add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, -1, s_n);
        }
        const int s_dn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                   dec_sram_.z_low, s_n, s_dn);
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
                t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, fhc.up.bf16.addr,
                   dec_sram_.hc_up, s_si, s_up);
        {
            const uint32_t s_dim0 = use_fp8_lm ? 64u : 1u;
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,     DType::F32,  s_dim0, R_mme),
                t1d(dec_sram_.dummy_s,     DType::F32,  HC_DIM),
                t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                t2d(dec_sram_.sample_f8,   DType::F8,   H,      R_mme),
                t2d(dec_sram_.sample_s,    DType::F32,  s_dim0, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {use_fp8_lm ? 2u : 0u};
            add_tpc_tr(*pl, sb, use_fp8_lm ? kb_.opt_dec_hc_mix_quant : kb_.hc_mix_quant,
                       ts, srfs, use_fp8_lm ? T : R_mme, 24u, s_up, s_mx);
        }
    }

    // 2. Target LM Head (FP8 V2 or BF16) -> SRAM logits_raw [V, R_mme] + 2-stage scaled_argmax on T real rows
    const int s_lm = sb.alloc();
    if (use_fp8_lm) {
        add_mme_tr(*pl, sb, mme_.get("lm_head_full_f8" + rtag),
                   dec_sram_.sample_f8, mw.lm_head.w.addr, dec_sram_.logits_raw, s_mx, s_lm);
    } else {
        add_mme_tr(*pl, sb, mme_.get("lm_head_full_bf16" + rtag),
                   dec_sram_.sample_bf16, mw.lm_head.bf16.addr, dec_sram_.logits_raw, s_mx, s_lm);
    }

    const uint32_t n_parts = argmax_nparts_for_T(T);
    const int s_a1 = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts_a1 = {
            t2d(dec_sram_.logits_raw, DType::BF16, V, T),
            t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
            t2d(use_fp8_lm ? dec_sram_.sample_s : dec_sram_.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T),
            t1d(use_fp8_lm ? mw.lm_head.s_int.addr : dec_sram_.dummy_s, DType::F32, V),
            t2d(dec_sram_.arg_pv,     DType::F32,  n_parts, T),
            t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
            t2d(dec_sram_.arg_fv,     DType::F32,  1u, T),
        };
        const std::array<uint32_t, 4> srf_a1 = {0u, use_fp8_lm ? 4u : 0u, n_parts, 0u};
        add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a1, srf_a1, T * n_parts, 24u, s_lm, s_a1);
    }
    {
        const std::array<DirectTpcTensor, 7> ts_a2 = {
            t2d(dec_sram_.arg_pv,  DType::F32, n_parts, T),
            t2d(dec_sram_.arg_pi,  DType::I32, n_parts, T),
            t2d(dec_sram_.dummy_s, DType::F32, 1u, T),
            t1d(dec_sram_.dummy_s, DType::F32, n_parts),
            t2d(dec_sram_.arg_fv,  DType::F32, 1u, T),
            t2d(dec_sram_.arg_fi,  DType::I32, 1u, T),
            t2d(dec_sram_.arg_fv,  DType::F32, 1u, T),
        };
        const std::array<uint32_t, 4> srf_a2 = {0u, 2u /*reduce_partials*/, 1u, 0u};
        add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a2, srf_a2, T, 24u, s_a1, -1);
    }

    pl->prepare();
    return pl;
}

// =============================================================================
// Phase 6C Wave-2 Fast Decode / Verify Helpers (4L-Superblock + 11 opt_dec_* Kernels)
// =============================================================================

void Qwen4ModelEngine::sync_gdn_f32_to_bf16(Qwen4SlotState& slot) {
    auto it = gdn_f32_to_bf16_plans_.find(slot.slot_id);
    if (it == gdn_f32_to_bf16_plans_.end()) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        const std::array<uint32_t, 4> srfs = {1u /*mode=1*/, uint32_t(-1) /*ci=-1*/, 1u /*write_bf16*/, f32_bits(kEps)};
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            const DirectTpcTensor rs_f32 = t3d(slot.gdn_rec[gi],      DType::F32,  GDN_D, GDN_D, GDN_HV);
            const DirectTpcTensor rs_bf  = t3d(slot.gdn_rec_bf16[gi], DType::BF16, GDN_D, GDN_D, GDN_HV);
            const DirectTpcTensor dm     = t1d(dec_sram_.dummy_s,     DType::F32,  64u);
            const std::array<DirectTpcTensor, 9> ts = {rs_f32, rs_f32, rs_f32, rs_bf, dm, dm, dm, dm, dm};
            pl->add_tpc(kb_.gdn_wy_post, ts, srfs, 128u, 24u, -1, 0u, -1);
        }
        pl->prepare();
        it = gdn_f32_to_bf16_plans_.emplace(slot.slot_id, std::move(pl)).first;
    }
    (void)it->second->run();
    slot.gdn_bf16_synced_pos = slot.pos;
}

namespace {

// Emit ONE full Phase 6C Wave-2 transformer layer (GDN or QSA) into `pl`.
// Returns the SOB ID signaled by this layer's final stage (or -1 if `sig_final_sob == -1`).
int append_fast6c_layer(
    DirectPlan& pl, SobBook& sb, int wait_in,
    const Qwen4ModelWeights& mw, const Qwen4KernelBank& kb, MmeCache& mme, OptIdxDecBank* opt_idx,
    const DecodeV2Bank* dec_v2,
    const Qwen4SlotState& slot, const DecodeSramLayout& A, const SpecRollbackBuffers& SB,
    uint64_t rope_addr, uint32_t kv_cap,
    int lid, uint32_t T, uint32_t R_mme, bool is_spec, uint32_t idx_tiles,
    bool use_fp8_core, bool gdn_bf16, bool fp8_out_fused, bool fp8_hc_down,
    bool steady_state,
    uint64_t x_in_addr, uint64_t x_mid_sram, uint64_t x_out_addr,
    uint64_t next_hc1_norm_addr, bool next_hc1_fp8,
    int sig_final_sob,
    bool overlap_ple_kv, int s_ple_kv,
    std::vector<SlotPatchEntry>* patch_log = nullptr, uint16_t plan_idx = 0u,
    DType kv_dt = DType::BF16,
    bool allow_v8_lazy_c1 = false)
{
    const auto& lw = mw.layers[size_t(lid)];
    const auto& mo = lw.moe;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint32_t S = T * MOE_TOPK;

    const bool hc1_dn_fp8 = fp8_hc_down && use_fp8_core && lw.attn_hc.down.has_fp8();
    const bool hc2_dn_fp8 = fp8_hc_down && use_fp8_core && lw.mlp_hc.down.has_fp8();
    const bool qkv_fp8    = use_fp8_core && (lw.is_qsa ? lw.qsa.qkv.has_fp8() : lw.gdn.qkvz.has_fp8());
    const bool sh13_bf16  = mo.sh_w13.has_bf16();
    const bool sh13_fp8   = !sh13_bf16 && mo.sh_w13.has_fp8();

    const int tap_i = dflash_tap_index(lid);
    const uint64_t attn_in_addr = (tap_i >= 0) ? A.tap_u[size_t(tap_i)] : A.u_bf16;
    const bool use_v2_hc_t8 = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_hc_t8 &&
                               T >= 1u && T <= 8u &&
                               lw.attn_hc.down.has_fp8() && lw.mlp_hc.down.has_fp8() &&
                               mme.has("hc_down_f8" + rtag) && mme.has("hc_up_f8" + rtag));
    const bool use_par_norm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_par_norm);
    const bool hc1_dn_eff   = hc1_dn_fp8 || (use_v2_hc_t8 && use_par_norm);
    const bool hc2_dn_eff   = hc2_dn_fp8 || (use_v2_hc_t8 && use_par_norm);
    const bool use_v7_hc1   = use_v2_hc_t8 && hc1_dn_eff && dec_v2->use_v7_hc_tpc &&
                              T <= dec_v2->v7_hc_max_T && (dec_v2->hc[size_t(lid)].up_tpc != 0ull);
    const bool use_v7_hc2   = use_v2_hc_t8 && hc2_dn_eff && dec_v2->use_v7_hc_tpc &&
                              T <= dec_v2->v7_hc_max_T && (dec_v2->hc[size_t(40 + lid)].up_tpc != 0ull);
    const float hcd_inv_s   = (dec_v2 != nullptr) ? dec_v2->v2_hcd_inv_s : 4.0f;
    const float hcd_q_sc    = 1.0f / hcd_inv_s;
    const uint64_t tile_amax_sram = A.rec_mid + 256ull * 1024ull;  // up to 256 KiB [64, 16, T<=64] race-free!
    const uint64_t z_low_f8_sram  = A.rec_mid + 512ull * 1024ull;  // 16 KiB [256, T<=64]
    const uint64_t z_low_s_sram   = A.rec_mid + 576ull * 1024ull;  // 16 KiB [64, T<=64]

    int prev_s = wait_in;
    const int gdn_i = lw.is_qsa ? -1 : gdn_layer_idx(lid);
    const int  v2_fo_mode_pre  = (!fp8_out_fused && dec_v2 != nullptr && dec_v2->active) ? dec_v2->v2_fp8_out_mode : 0;
    const bool eff_gdn_fp8_pre = fp8_out_fused || (v2_fo_mode_pre >= 1);
    const bool use_v8_lazy_c1  = allow_v8_lazy_c1 && !lw.is_qsa && is_spec && gdn_bf16 && (T >= 4u && T <= 8u) &&
                                 dec_v2 != nullptr && dec_v2->active &&
                                 dec_v2->use_v8_lazy_gdn && dec_v2->use_v8_gdn_split &&
                                 dec_v2->gdn_log_pool != 0ull &&
                                 dec_v2->v8_gdn_pre_batch != 0ull &&
                                 dec_v2->v8_gdn_core_lazy != 0ull &&
                                 dec_v2->v8_gdn_conv_commit != 0ull &&
                                 dec_v2->all_gdn_conv != 0ull &&
                                 dec_v2->all_gdn_rec_bf16 != 0ull &&
                                 qkv_fp8 && eff_gdn_fp8_pre && use_fp8_core && lw.gdn.out.has_fp8();
    const uint64_t attn_s_a = (!lw.is_qsa && is_spec && !use_v8_lazy_c1) ? SB.ver_attn_s[size_t(gdn_i)] : A.u_s;

    // 1. Attention HC: 4*T-TPC fixed-scale norm+f8 + MME FP8 hc_down/hc_up + 16*T-TPC hc_mix_t8 + overlapped quant_u_f8!
    const bool overlap_q1_u_f8 = use_v2_hc_t8 && qkv_fp8;
    int s_hc1_mx = -1;
    {
    if (!steady_state) {
        if (hc1_dn_eff && use_par_norm) {
            const int s_np = sb.alloc();
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,          DType::BF16, H,      R_mme),
                t2d(A.alpha,              DType::F32,  64u,    R_mme),
                t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(A.dummy_s,            DType::F32,  H),
                t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,             DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,          DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,           DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(1.0f), 4u /*do_q8*/,
                                                  f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
            add_tpc_tr(pl, sb, dec_v2->hc_comb_norm_par, ts, srfs, 4u * T, 24u, prev_s, s_np);
            prev_s = s_np;
        } else {
            const int s_n = sb.alloc();
            const bool bp = !hc1_dn_eff;
            const uint32_t fl = 2u | (hc1_dn_eff ? 4u : 0u) | (bp ? 16u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,         DType::BF16, H,      R_mme),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
                t1d(lw.attn_hc.norm.addr,DType::F32,  HC_DIM),
                t1d(A.dummy_s,           DType::F32,  H),
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), fl};
            add_tpc_tr(pl, sb, kb.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T) : T, 24u, prev_s, s_n);
            prev_s = s_n;
        }
    }

    s_hc1_mx = sb.alloc();
    if (use_v7_hc1) {
        emit_v7_hc_tpc(pl, sb, *dec_v2,
                       A.x_norm_f8, A.x_norm_s, A.x_norm,
                       lw.attn_hc.down.w.addr, lw.attn_hc.down.s.addr,
                       dec_v2->hc[size_t(lid)].up_tpc, dec_v2->hc[size_t(lid)].up_s_tpc,
                       A.hc_up, attn_in_addr, tile_amax_sram,
                       T, R_mme, prev_s, s_hc1_mx);
    } else {
    const int s_hc1_dn = sb.alloc();
    if (hc1_dn_eff) {
        add_mme_tr(pl, sb, mme.get("hc_down_f8" + rtag), A.x_norm_f8, lw.attn_hc.down.w.addr, A.z_low, prev_s, s_hc1_dn);
    } else {
        add_mme_tr(pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, lw.attn_hc.down.bf16.addr, A.z_low, prev_s, s_hc1_dn);
    }

    const int s_hc1_si = sb.alloc();
    if (use_v2_hc_t8) {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(A.z_low,                                                    DType::BF16, HC_LOWRANK, R_mme),
            t2d(hc1_dn_eff ? A.x_norm_s : A.dummy_s,                        DType::F32,  64u,        R_mme),
            t1d(hc1_dn_eff ? lw.attn_hc.down.s_int.addr : A.dummy_s,        DType::F32,  HC_LOWRANK),
            t2d(A.z_low,                                                    DType::BF16, HC_LOWRANK, R_mme),
            t2d(z_low_f8_sram,                                              DType::F8,   HC_LOWRANK, R_mme),
            t2d(z_low_s_sram,                                               DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (hc1_dn_eff ? 1u : 0u) | 2u | 4u};
        add_tpc_tr(pl, sb, kb.hc_silu_div4, ts, srfs, T, 24u, s_hc1_dn, s_hc1_si);
    } else {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
            t1d(hc1_dn_fp8 ? lw.attn_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
            t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc1_dn_fp8 ? 1u : 0u};
        add_tpc_tr(pl, sb, kb.hc_silu_div4, ts, srfs, T, 24u, s_hc1_dn, s_hc1_si);
    }

    const int s_hc1_up = sb.alloc();
    if (use_v2_hc_t8) {
        add_mme_tr(pl, sb, mme.get("hc_up_f8" + rtag), z_low_f8_sram, dec_v2->hc[size_t(lid)].up_mme, A.hc_up, s_hc1_si, s_hc1_up);
    } else {
        add_mme_tr(pl, sb, mme.get("hc_up_bf16" + rtag), A.z_low, lw.attn_hc.up.bf16.addr, A.hc_up, s_hc1_si, s_hc1_up);
    }

    if (use_v2_hc_t8) {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(A.hc_up,                     DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,                    DType::BF16, HC_DIM, R_mme),
            t2d(z_low_s_sram,                DType::F32,  64u,    R_mme),
            t1d(dec_v2->hc[size_t(lid)].up_sint, DType::F32, HC_DIM),
            t2d(attn_in_addr,                DType::BF16, H,      R_mme),
            t3d(tile_amax_sram,              DType::F32,  64u, 16u, R_mme),
        };
        const std::array<uint32_t, 1> srfs = {1u};
        add_tpc_tr(pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T, 24u, s_hc1_up, s_hc1_mx);
    } else {
        const bool tp = !qkv_fp8;
        const uint32_t fl = (qkv_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(A.hc_up,    DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(A.dummy_s,  DType::F32,  64u,    R_mme),
            t1d(A.dummy_s,  DType::F32,  HC_DIM),
            t2d(attn_in_addr, DType::BF16, H,    R_mme),
            t2d(A.u_f8,     DType::F8,   H,      R_mme),
            t2d(attn_s_a,   DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 1> srfs = {fl};
        add_tpc_tr(pl, sb, kb.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * T) : T, 24u, s_hc1_up, s_hc1_mx);
    }
    }
    }

    const int  v2_fo_mode     = (!fp8_out_fused && dec_v2 != nullptr && dec_v2->active) ? dec_v2->v2_fp8_out_mode : 0;
    const bool eff_gdn_fp8    = fp8_out_fused || (v2_fo_mode >= 1);
    const bool eff_qsa_fp8    = fp8_out_fused || (v2_fo_mode >= 2);
    const float out_inv_s     = (v2_fo_mode > 0) ? 8.0f : 16.0f;
    const float out_blk_s     = (v2_fo_mode > 0) ? 0.125f : 0.0625f;

    // 2. Attention Block (GDN or QSA) + Overlapped `hc1_inj_alpha` behind QKV MME!
    uint64_t attn_out_col_s = A.dummy_s;
    bool     attn_out_fp8   = false;
    int      s_attn_out     = -1;

    if (!lw.is_qsa) {
        const auto& gw = lw.gdn;
        const uint64_t qkvz_dst = (is_spec && !use_v8_lazy_c1) ? SB.ver_qkvz[size_t(gdn_i)] : A.qkvz;
        const uint64_t ab_dst   = (is_spec && !use_v8_lazy_c1) ? SB.ver_ab[size_t(gdn_i)]   : A.ab;
        const uint64_t conv_in  = slot.gdn_conv[size_t(gdn_i)];
        const uint64_t conv_out = is_spec ? SB.tmp_gdn_conv[size_t(gdn_i)] : conv_in;
        const bool use_bf_scan  = gdn_bf16;
        const uint64_t rec_in   = use_bf_scan ? slot.gdn_rec_bf16[size_t(gdn_i)] : slot.gdn_rec[size_t(gdn_i)];
        const uint64_t rec_out  = is_spec
            ? (use_bf_scan ? SB.tmp_gdn_rec_bf16[size_t(gdn_i)] : SB.tmp_gdn_rec[size_t(gdn_i)])
            : rec_in;
        const bool gdn_out_f8   = use_bf_scan && eff_gdn_fp8 && use_fp8_core && gw.out.has_fp8();

        const int s_gproj = sb.alloc();
        if (overlap_q1_u_f8) {
            // Overlap quant_u_f8 (TPC) behind gdn_ab_bf16 (MME) -> 0.0 us wall-clock quant overhead!
            const int s_q1 = sb.alloc();
            add_mme_tr(pl, sb, mme.get("gdn_ab_bf16" + rtag), attn_in_addr, gw.ab.addr, ab_dst, s_hc1_mx, s_gproj);
            {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(attn_in_addr,   DType::BF16, H,   T),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                    t2d(A.u_f8,         DType::F8,   H,   T),
                    t2d(attn_s_a,       DType::F32,  64u, T),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T, 24u, s_hc1_mx, s_q1);
            }
            add_mme_tr(pl, sb, mme.get("gdn_qkvz_f8" + rtag), A.u_f8, gw.qkvz.w.addr, qkvz_dst, s_q1, s_gproj);
        } else {
            if (qkv_fp8) {
                add_mme_tr(pl, sb, mme.get("gdn_qkvz_f8" + rtag), A.u_f8, gw.qkvz.w.addr, qkvz_dst, s_hc1_mx, s_gproj);
            } else {
                add_mme_tr(pl, sb, mme.get("gdn_qkvz_bf16" + rtag), attn_in_addr, gw.qkvz.bf16.addr, qkvz_dst, s_hc1_mx, s_gproj);
            }
            add_mme_tr(pl, sb, mme.get("gdn_ab_bf16" + rtag), attn_in_addr, gw.ab.addr, ab_dst, -1, s_gproj);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.attn_hc.inj.addr,DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T, 24u, -1, s_gproj);
        }

        const uint32_t apply_sc = qkv_fp8 ? 1u : 0u;
        const int s_sc = sb.alloc();
        const bool use_v7_zw_c1 = !use_v8_lazy_c1 && is_spec && use_bf_scan && T >= 2u && T <= 8u &&
                                  dec_v2 != nullptr && dec_v2->active && dec_v2->use_v7_gdn_zwrite_c1 &&
                                  dec_v2->v7_gdn_batch_zwrite_bf16 != 0ull && dec_v2->all_gdn_conv != 0ull &&
                                  dec_v2->all_gdn_rec_bf16 != 0ull;
        const bool use_v6_wy_c1 = !use_v8_lazy_c1 && is_spec && use_bf_scan && T >= 4u && T <= 8u && !use_v7_zw_c1 &&
                                  dec_v2 != nullptr && dec_v2->active && dec_v2->use_v6_gdn_wy_c1 &&
                                  dec_v2->v5_gdn_batch_wy != 0ull && dec_v2->all_gdn_conv != 0ull &&
                                  dec_v2->all_gdn_rec_bf16 != 0ull;
        const bool use_v2_gdn = use_bf_scan && (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_gdn_fused &&
                                                dec_v2->gdn_conv_scan_bf16 != 0ull && T <= 8u);
        if (use_v8_lazy_c1) {
            // Decode V8 C=1 Lazy Rank-a Split GDN (96-item 24-TPC pre_batch + Wave-8 4-row VRF core_lazy):
            //   100% SRAM qkvz/ab, ZERO HBM rec_state writes in commit (25 us conv-only commit!), 0 host sync!
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const uint32_t log_banks = 2u * uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * dec_v2->max_slots;
            const uint64_t gb_pre_sram = A.rec_mid;
            const int s_gpre = sb.alloc();
            const std::array<DirectTpcTensor, 13> gp_ts = {
                t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T),
                t2d(ab_dst,                   DType::BF16, Qwen4Dims::GDN_AB_DIM, T),
                t3d(dec_v2->all_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                t2d(gw.conv1d.addr,           DType::BF16, GDN_QKV_DIM, 4u),
                t1d(gw.neg_exp_A.addr,        DType::F32,  GDN_HV),
                t1d(gw.dt_bias.addr,          DType::F32,  GDN_HV),
                t2d(attn_s_a,                 DType::F32,  64u, T),
                t1d(gw.qkvz.s_int.addr,       DType::F32,  GDN_QKVZ_DIM),
                t2d(SB.ver_qkvz[size_t(gdn_i)], DType::BF16, GDN_QKV_DIM, T),
                t2d(gb_pre_sram,              DType::F32,  64u, T),
                t1d(A.mtp_pos_slots,          DType::I32,  16u),
                t1d(A.mtp_pos_slots + 1408ull,DType::I32,  16u),
                t4d(dec_v2->gdn_log_pool,     DType::F32,  64u, 41u, 16u, log_banks),
            };
            const std::array<uint32_t, 5> gp_srfs = {T, uint32_t(gdn_i), 1u, dec_v2->max_slots, 0u};
            add_tpc_tr(pl, sb, dec_v2->v8_gdn_pre_batch, gp_ts, gp_srfs, 96u, 24u, s_gproj, s_gpre);

            const std::array<DirectTpcTensor, 8> gc_ts = {
                t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T),
                t2d(gb_pre_sram,              DType::F32,  64u, T),
                t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                t1d(gw.norm.addr,             DType::F32,  GDN_D),
                t2d(A.gdn_normed_f8,          DType::F8,   GDN_Z_DIM, T),
                t1d(A.mtp_pos_slots,          DType::I32,  16u),
                t1d(A.mtp_pos_slots + 1408ull,DType::I32,  16u),
                t4d(dec_v2->gdn_log_pool,     DType::F32,  64u, 41u, 16u, log_banks),
            };
            const std::array<uint32_t, 7> gc_srfs = {
                f32_bits(kEps), T, 1u, f32_bits(out_inv_s), uint32_t(gdn_i), 1u, dec_v2->max_slots
            };
            add_tpc_tr(pl, sb, dec_v2->v8_gdn_core_lazy, gc_ts, gc_srfs, 16u, 24u, s_gpre, s_sc);
        } else if (use_v7_zw_c1 || use_v6_wy_c1) {
            // Decode V7 Zero-Write Exact-BF16 GDN Verify (or opt-in V5 WY) at C=1 (T=2..8) -> drops 30 MiB/round HBM writes!
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const uint32_t v3_flags  = apply_sc | 4u; // write_state=0 (zero shadow HBM writes!)
            const std::array<DirectTpcTensor, 15> gcs_ts = {
                t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T),
                t2d(ab_dst,                   DType::BF16, Qwen4Dims::GDN_AB_DIM, T),
                t3d(dec_v2->all_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                t3d(dec_v2->all_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                t2d(gw.conv1d.addr,           DType::BF16, GDN_QKV_DIM, 4u),
                t1d(gw.neg_exp_A.addr,        DType::F32,  GDN_HV),
                t1d(gw.dt_bias.addr,          DType::F32,  GDN_HV),
                t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                t1d(gw.norm.addr,             DType::F32,  GDN_D),
                t2d(attn_s_a,                 DType::F32,  64u, T),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t2d(A.gdn_normed,             DType::BF16, GDN_Z_DIM, T),
                t2d(A.gdn_normed_f8,          DType::F8,   GDN_Z_DIM, T),
                t1d(A.mtp_pos_slots,          DType::I32,  16u),
            };
            const std::array<uint32_t, 6> gcs_srfs = {
                f32_bits(kEps), T, v3_flags, f32_bits(gdn_out_f8 ? out_inv_s : 0.0f), uint32_t(gdn_i), 1u
            };
            const uint64_t c1_gdn_isa = use_v7_zw_c1 ? dec_v2->v7_gdn_batch_zwrite_bf16 : dec_v2->v5_gdn_batch_wy;
            add_tpc_tr(pl, sb, c1_gdn_isa, gcs_ts, gcs_srfs, 16u, 24u, s_gproj, s_sc);
        } else if (use_v2_gdn) {
            // Stage 2 P6a: 16-TPC Fused Conv1d + SiLU + L2-Norm + (g,b) + Sequential BF16 Scan + Safe-Scale FP8 Out!
            // Eliminates gdn_conv_dec (30 launches + 72 monitors/4L + all A.qkvgb traffic) & guarantees 100% bit-exact T=1..8!
            const std::array<DirectTpcTensor, 14> gcs_ts = {
                t2d(qkvz_dst,          DType::BF16, GDN_QKVZ_DIM, T),
                t2d(ab_dst,            DType::BF16, Qwen4Dims::GDN_AB_DIM, T),
                t2d(conv_in,           DType::BF16, GDN_QKV_DIM,  3u),
                t2d(conv_out,          DType::BF16, GDN_QKV_DIM,  3u),
                t2d(gw.conv1d.addr,    DType::BF16, GDN_QKV_DIM,  4u),
                t1d(gw.neg_exp_A.addr, DType::F32,  GDN_HV),
                t1d(gw.dt_bias.addr,   DType::F32,  GDN_HV),
                t3d(rec_in,            DType::BF16, GDN_D, GDN_D, GDN_HV),
                t3d(rec_out,           DType::BF16, GDN_D, GDN_D, GDN_HV),
                t1d(gw.norm.addr,      DType::F32,  GDN_D),
                t2d(attn_s_a,          DType::F32,  64u, T),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t2d(A.gdn_normed,      DType::BF16, GDN_Z_DIM, T),
                t2d(A.gdn_normed_f8,   DType::F8,   GDN_Z_DIM, T),
            };
            const int ctag = patch_log ? stag_gdn_conv(gdn_i) : -1;
            const int rtag_s = patch_log ? stag_gdn_rec(gdn_i) : -1;
            const std::array<int, 14> gcs_tags = {
                -1, -1, ctag, is_spec ? -1 : ctag, -1, -1, -1,
                rtag_s, is_spec ? -1 : rtag_s, -1, -1, -1, -1, -1
            };
            const uint32_t gcs_write_st = (is_spec && dec_v2->use_v6_gdn_zwrite_c1) ? 0u : 1u;
            const std::array<uint32_t, 5> gcs_srfs = {
                f32_bits(kEps), T, apply_sc, gcs_write_st, f32_bits(gdn_out_f8 ? out_inv_s : 0.0f)
            };
            add_tpc_tr(pl, sb, dec_v2->gdn_conv_scan_bf16, gcs_ts, gcs_srfs, 16u, 24u, s_gproj, s_sc,
                       patch_log ? std::span<const int>(gcs_tags) : std::span<const int>{});
            if (patch_log) {
                record_slot_patch(patch_log, plan_idx, ctag,   SlotPatchKind::GdnConv,    gdn_i);
                record_slot_patch(patch_log, plan_idx, rtag_s, SlotPatchKind::GdnRecBf16, gdn_i);
            }
        } else {
        const int s_cv = sb.alloc();
        const int ctag = patch_log ? stag_gdn_conv(gdn_i) : -1;
        const int rtag_s = patch_log ? stag_gdn_rec(gdn_i) : -1;
        {
            const std::array<DirectTpcTensor, 10> conv_ts = {
                t2d(qkvz_dst,          DType::BF16, GDN_QKVZ_DIM, T),
                t2d(ab_dst,            DType::BF16, Qwen4Dims::GDN_AB_DIM, T),
                t2d(conv_in,           DType::BF16, GDN_QKV_DIM,  3u),
                t2d(conv_out,          DType::BF16, GDN_QKV_DIM,  3u),
                t2d(gw.conv1d.addr,    DType::BF16, GDN_QKV_DIM,  4u),
                t1d(gw.neg_exp_A.addr, DType::F32,  GDN_HV),
                t1d(gw.dt_bias.addr,   DType::F32,  GDN_HV),
                t2d(attn_s_a,          DType::F32,  64u, T),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t3d(A.qkvgb,           DType::F32,  GDN_D, 65u, T),
            };
            const std::array<int, 10> conv_tags = {-1, -1, ctag, is_spec ? -1 : ctag, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 3> conv_srfs = {T, apply_sc, 1u};
            add_tpc_tr(pl, sb, kb.gdn_conv_dec, conv_ts, conv_srfs, 65u, 24u, s_gproj, s_cv,
                       patch_log ? std::span<const int>(conv_tags) : std::span<const int>{});
        }

        if (use_bf_scan) {
            const std::array<DirectTpcTensor, 9> scan_ts = {
                t3d(rec_in,            DType::BF16, GDN_D, GDN_D, GDN_HV),
                t3d(rec_out,           DType::BF16, GDN_D, GDN_D, GDN_HV),
                t3d(A.qkvgb,           DType::F32,  GDN_D, 65u, T),
                t2d(qkvz_dst,          DType::BF16, GDN_QKVZ_DIM, T),
                t1d(gw.norm.addr,      DType::F32,  GDN_D),
                t2d(attn_s_a,          DType::F32,  64u, T),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t2d(A.gdn_normed,      DType::BF16, GDN_Z_DIM, T),
                t2d(A.gdn_normed_f8,   DType::F8,   GDN_Z_DIM, T),
            };
            const std::array<int, 9> scan_tags = {rtag_s, is_spec ? -1 : rtag_s, -1, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 5> scan_srfs = {
                f32_bits(kEps), T, apply_sc, gdn_out_f8 ? 1u : 3u, f32_bits(gdn_out_f8 ? out_inv_s : 0.0f)
            };
            add_tpc_tr(pl, sb, kb.opt_dec_gdn_scan_bf16_q8, scan_ts, scan_srfs, gdn_out_f8 ? 16u : 32u, 24u, s_cv, s_sc,
                       patch_log ? std::span<const int>(scan_tags) : std::span<const int>{});
        } else {
            const std::array<DirectTpcTensor, 8> scan_ts = {
                t3d(rec_in,            DType::F32,  GDN_D, GDN_D, GDN_HV),
                t3d(rec_out,           DType::F32,  GDN_D, GDN_D, GDN_HV),
                t3d(A.qkvgb,           DType::F32,  GDN_D, 65u, T),
                t2d(qkvz_dst,          DType::BF16, GDN_QKVZ_DIM, T),
                t1d(gw.norm.addr,      DType::F32,  GDN_D),
                t2d(attn_s_a,          DType::F32,  64u, T),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t2d(A.gdn_normed,      DType::BF16, GDN_Z_DIM, T),
            };
            const std::array<int, 8> scan_tags = {rtag_s, is_spec ? -1 : rtag_s, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 4> scan_srfs = {f32_bits(kEps), T, apply_sc, 1u};
            add_tpc_tr(pl, sb, kb.gdn_scan_dec, scan_ts, scan_srfs, GDN_HV, 24u, s_cv, s_sc,
                       patch_log ? std::span<const int>(scan_tags) : std::span<const int>{});
        }
        if (patch_log) {
            record_slot_patch(patch_log, plan_idx, ctag,   SlotPatchKind::GdnConv, gdn_i);
            record_slot_patch(patch_log, plan_idx, rtag_s, use_bf_scan ? SlotPatchKind::GdnRecBf16 : SlotPatchKind::GdnRecF32, gdn_i);
        }
        }

        s_attn_out = sb.alloc();
        if (gdn_out_f8) {
            add_mme_tr(pl, sb, mme.get("gdn_out_f8" + rtag), A.gdn_normed_f8, gw.out.w.addr, A.block_out, s_sc, s_attn_out);
            attn_out_col_s = gw.out.s.addr;
            attn_out_fp8   = true;
        } else {
            add_mme_tr(pl, sb, mme.get("gdn_out_bf16" + rtag), A.gdn_normed, gw.out.bf16.addr, A.block_out, s_sc, s_attn_out);
        }
    } else {
        const auto& qw = lw.qsa;
        const int qi = full_attn_idx(lid);
        const bool qsa_o_f8 = eff_qsa_fp8 && use_fp8_core && qw.o.has_fp8();

        const int s_qkv = sb.alloc();
        if (overlap_q1_u_f8) {
            // Overlap quant_u_f8 (TPC) behind qsa_idx_qk_bf16 (MME) -> 0.0 us wall-clock quant overhead!
            const int s_q1 = sb.alloc();
            add_mme_tr(pl, sb, mme.get("qsa_idx_qk_bf16" + rtag), attn_in_addr, qw.idx_qk.addr, A.idx_qk, s_hc1_mx, s_qkv);
            {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(attn_in_addr,   DType::BF16, H,   T),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                    t2d(A.u_f8,         DType::F8,   H,   T),
                    t2d(A.u_s,          DType::F32,  64u, T),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T, 24u, s_hc1_mx, s_q1);
            }
            add_mme_tr(pl, sb, mme.get("qsa_qkvg_f8" + rtag), A.u_f8, qw.qkv.w.addr, A.qkvg, s_q1, s_qkv);
        } else {
            if (qkv_fp8) {
                add_mme_tr(pl, sb, mme.get("qsa_qkvg_f8" + rtag), A.u_f8, qw.qkv.w.addr, A.qkvg, s_hc1_mx, s_qkv);
            } else {
                add_mme_tr(pl, sb, mme.get("qsa_qkvg_bf16" + rtag), attn_in_addr, qw.qkv.bf16.addr, A.qkvg, s_hc1_mx, s_qkv);
            }
            add_mme_tr(pl, sb, mme.get("qsa_idx_qk_bf16" + rtag), attn_in_addr, qw.idx_qk.addr, A.idx_qk, -1, s_qkv);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.attn_hc.inj.addr,DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T, 24u, -1, s_qkv);
        }

        const int s_pre = sb.alloc();
        {
            const std::array<DirectTpcTensor, 16> ts_pre = {
                t2d(A.qkvg,                    DType::BF16, QSA_QKV_G_DIM, R_mme),
                t1d(qw.q_norm.addr,            DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,            DType::F32,  QSA_D),
                t2d(rope_addr,                 DType::F32,  QSA_ROPE_DIM,  kv_cap),
                t1d(A.positions,               DType::I32,  R_mme),
                t4d(A.q_grp,                   DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
                t3d(slot.qsa_k[size_t(qi)],    kv_dt,       QSA_D, slot.kv_cap, QSA_HKV),
                t3d(slot.qsa_v[size_t(qi)],    kv_dt,       QSA_D, slot.kv_cap, QSA_HKV),
                t2d(A.idx_qk,                  DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, R_mme),
                t1d(qw.idx_q_norm.addr,        DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr,        DType::F32,  QSA_IDX_D),
                t3d(A.idx_q,                   DType::BF16, QSA_IDX_D, QSA_IDX_HQ, R_mme),
                t2d(slot.qsa_raw_k[size_t(qi)],DType::BF16, QSA_IDX_D, slot.kv_cap),
                t2d(slot.qsa_comp_k[size_t(qi)],DType::BF16, QSA_IDX_D, slot.comp_cap),
                t2d(A.u_s,                     DType::F32,  64u, R_mme),
                t1d(qkv_fp8 ? qw.qkv.s.addr : A.dummy_s, DType::F32, QSA_QKV_G_DIM),
            };
            const int tk = patch_log ? stag_qsa_k(qi) : -1;
            const int tv = patch_log ? stag_qsa_v(qi) : -1;
            const int tr = patch_log ? stag_qsa_raw_k(qi) : -1;
            const int tc = patch_log ? stag_qsa_comp_k(qi) : -1;
            const std::array<int, 16> pre_tags = {-1, -1, -1, -1, -1, -1, tk, tv, -1, -1, -1, -1, tr, tc, -1, -1};
            const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
            add_tpc_tr(pl, sb, kb.opt_dec_qsa_pre, ts_pre, srf_pre, 24u * T, 24u, s_qkv, s_pre,
                       patch_log ? std::span<const int>(pre_tags) : std::span<const int>{});
            if (patch_log) {
                record_slot_patch(patch_log, plan_idx, tk, SlotPatchKind::QsaK,     qi);
                record_slot_patch(patch_log, plan_idx, tv, SlotPatchKind::QsaV,     qi);
                record_slot_patch(patch_log, plan_idx, tr, SlotPatchKind::QsaRawK,  qi);
                record_slot_patch(patch_log, plan_idx, tc, SlotPatchKind::QsaCompK, qi);
            }
        }

        const int s_pre_attn = emit_decode_sparse_indexer(
            pl, sb, s_pre, kb, mme, opt_idx,
            A, slot.qsa_comp_k[size_t(qi)], slot.comp_cap_alloc,
            A.positions, T, R_mme, idx_tiles, patch_log, plan_idx, qi);

        const int s_att = sb.alloc();
        emit_decode_qsa_attn_bf16_or_q8(
            pl, sb, s_pre_attn, s_att, kb, A,
            slot.qsa_k[size_t(qi)], slot.qsa_v[size_t(qi)], slot.kv_cap,
            A.positions, T, R_mme, idx_tiles, /*use_fast_q8=*/true, qsa_o_f8, dec_v2, &mme, out_inv_s,
            patch_log ? stag_qsa_k(qi) : -1,
            patch_log ? stag_qsa_v(qi) : -1,
            kv_dt);

        s_attn_out = sb.alloc();
        if (qsa_o_f8) {
            add_mme_tr(pl, sb, mme.get("qsa_o_f8" + rtag), A.attn_gated_f8, qw.o.w.addr, A.block_out, s_att, s_attn_out);
            attn_out_col_s = qw.o.s.addr;
            attn_out_fp8   = true;
        } else {
            add_mme_tr(pl, sb, mme.get("qsa_o_bf16" + rtag), A.attn_gated, qw.o.bf16.addr, A.block_out, s_att, s_attn_out);
        }
    }

    // 3. Fused Attn HC Combine + mlp_hc (4*T-TPC fixed-scale norm+f8 + MME FP8 hc_down/hc_up + 16*T-TPC hc_mix_t8!)
    const bool use_v2_moe = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_moe && T <= 8u);
    const bool overlap_q_u_f8 = use_v2_hc_t8 && use_v2_moe && !sh13_fp8;
    int s_hc2_mx = -1;
    {
    const int s_hc2_n = sb.alloc();
    if (hc2_dn_eff && use_par_norm) {
        const uint32_t fl = 1u | 4u /*do_q8*/ | (attn_out_fp8 ? 8u : 0u);
        const std::array<DirectTpcTensor, 9> ts = {
            t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(A.block_out,         DType::BF16, H,      R_mme),
            t2d(A.alpha,             DType::F32,  64u,    R_mme),
            t1d(lw.mlp_hc.norm.addr, DType::F32,  HC_DIM),
            t1d(attn_out_col_s,      DType::F32,  H),
            t2d(x_mid_sram,          DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
            t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(attn_out_fp8 ? out_blk_s : 1.0f), fl,
                                              f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
        add_tpc_tr(pl, sb, dec_v2->hc_comb_norm_par, ts, srfs, 4u * T, 24u, s_attn_out, s_hc2_n);
    } else {
        const bool bp = !hc2_dn_eff;
        const uint32_t fl = 1u | 2u | (hc2_dn_eff ? 4u : 0u) | (attn_out_fp8 ? 8u : 0u) | (bp ? 16u : 0u);
        const std::array<DirectTpcTensor, 9> ts = {
            t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
            t2d(A.block_out,         DType::BF16, H,      R_mme),
            t2d(A.alpha,             DType::F32,  64u,    R_mme),
            t1d(lw.mlp_hc.norm.addr, DType::F32,  HC_DIM),
            t1d(attn_out_col_s,      DType::F32,  H),
            t2d(x_mid_sram,          DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
            t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(attn_out_fp8 ? out_blk_s : 1.0f), fl};
        add_tpc_tr(pl, sb, kb.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T) : T, 24u, s_attn_out, s_hc2_n);
    }

    if (use_v7_hc2) {
        const int s_hc2_hm = sb.alloc();
        emit_v7_hc_tpc(pl, sb, *dec_v2,
                       A.x_norm_f8, A.x_norm_s, A.x_norm,
                       lw.mlp_hc.down.w.addr, lw.mlp_hc.down.s.addr,
                       dec_v2->hc[size_t(40 + lid)].up_tpc, dec_v2->hc[size_t(40 + lid)].up_s_tpc,
                       A.hc_up, A.u_bf16, tile_amax_sram,
                       T, R_mme, s_hc2_n, s_hc2_hm);
        if (overlap_q_u_f8) {
            s_hc2_mx = s_hc2_hm;
        } else {
            s_hc2_mx = sb.alloc();
            const std::array<DirectTpcTensor, 4> ts = {
                t2d(A.u_bf16,       DType::BF16, H,   T),
                t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                t2d(A.u_f8,         DType::F8,   H,   T),
                t2d(A.u_s,          DType::F32,  64u, T),
            };
            add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T, 24u, s_hc2_hm, s_hc2_mx);
        }
    } else {
    const int s_hc2_dn = sb.alloc();
    if (hc2_dn_eff) {
        add_mme_tr(pl, sb, mme.get("hc_down_f8" + rtag), A.x_norm_f8, lw.mlp_hc.down.w.addr, A.z_low, s_hc2_n, s_hc2_dn);
    } else {
        add_mme_tr(pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, lw.mlp_hc.down.bf16.addr, A.z_low, s_hc2_n, s_hc2_dn);
    }

    const int s_hc2_si = sb.alloc();
    if (use_v2_hc_t8) {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(A.z_low,                                                   DType::BF16, HC_LOWRANK, R_mme),
            t2d(hc2_dn_eff ? A.x_norm_s : A.dummy_s,                       DType::F32,  64u,        R_mme),
            t1d(hc2_dn_eff ? lw.mlp_hc.down.s_int.addr : A.dummy_s,        DType::F32,  HC_LOWRANK),
            t2d(A.z_low,                                                   DType::BF16, HC_LOWRANK, R_mme),
            t2d(z_low_f8_sram,                                             DType::F8,   HC_LOWRANK, R_mme),
            t2d(z_low_s_sram,                                              DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (hc2_dn_eff ? 1u : 0u) | 2u | 4u};
        add_tpc_tr(pl, sb, kb.hc_silu_div4, ts, srfs, T, 24u, s_hc2_dn, s_hc2_si);
    } else {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
            t1d(hc2_dn_fp8 ? lw.mlp_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
            t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc2_dn_fp8 ? 1u : 0u};
        add_tpc_tr(pl, sb, kb.hc_silu_div4, ts, srfs, T, 24u, s_hc2_dn, s_hc2_si);
    }

    const int s_hc2_up = sb.alloc();
    if (use_v2_hc_t8) {
        add_mme_tr(pl, sb, mme.get("hc_up_f8" + rtag), z_low_f8_sram, dec_v2->hc[size_t(40 + lid)].up_mme, A.hc_up, s_hc2_si, s_hc2_up);
    } else {
        add_mme_tr(pl, sb, mme.get("hc_up_bf16" + rtag), A.z_low, lw.mlp_hc.up.bf16.addr, A.hc_up, s_hc2_si, s_hc2_up);
    }

    if (use_v2_hc_t8) {
        const int s_hc2_hm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.hc_up,                          DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,                         DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s_sram,                     DType::F32,  64u,    R_mme),
                t1d(dec_v2->hc[size_t(40 + lid)].up_sint, DType::F32, HC_DIM),
                t2d(A.u_bf16,                         DType::BF16, H,      R_mme),
                t3d(tile_amax_sram,                   DType::F32,  64u, 16u, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            add_tpc_tr(pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T, 24u, s_hc2_up, s_hc2_hm);
        }
        if (overlap_q_u_f8) {
            s_hc2_mx = s_hc2_hm;
        } else {
            s_hc2_mx = sb.alloc();
            const std::array<DirectTpcTensor, 4> ts = {
                t2d(A.u_bf16,       DType::BF16, H,   T),
                t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                t2d(A.u_f8,         DType::F8,   H,   T),
                t2d(A.u_s,          DType::F32,  64u, T),
            };
            add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T, 24u, s_hc2_hm, s_hc2_mx);
        }
    } else {
        s_hc2_mx = sb.alloc();
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(A.hc_up,   DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,  DType::BF16, HC_DIM, R_mme),
            t2d(A.dummy_s, DType::F32,  64u,    R_mme),
            t1d(A.dummy_s, DType::F32,  HC_DIM),
            t2d(A.u_bf16,  DType::BF16, H,      R_mme),
            t2d(A.u_f8,    DType::F8,   H,      R_mme),
            t2d(A.u_s,     DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 1> srfs = {2u};
        add_tpc_tr(pl, sb, kb.opt_dec_hc_mix_quant, ts, srfs, T, 24u, s_hc2_up, s_hc2_mx);
    }
    }
    }

    // 4. MoE Block: Router + sh_w13 (overlapped!) + hc2_inj_alpha -> Uncapped V2 LPT + w13/k3 + w2 || sh_w2
    const int s_g1  = sb.alloc();
    const int s_mrd = sb.alloc();

    auto emit_ple_kv_overlap = [&]() {
        if (!overlap_ple_kv) return;
        const auto& pw = mw.layers[PLE_LAYER].ple;
        const uint64_t k_dst = is_spec ? SB.ver_ple_k : A.ple_k;
        const uint64_t v_dst = is_spec ? SB.ver_ple_v : A.ple_v;
        add_mme_tr(pl, sb, mme.get("ple_k_bf16" + rtag), A.e_ple, pw.key_proj.bf16.addr,   k_dst, -1, s_ple_kv);
        add_mme_tr(pl, sb, mme.get("ple_v_bf16" + rtag), A.e_ple, pw.value_proj.bf16.addr, v_dst, -1, s_ple_kv);
    };

    if (use_v2_moe) {
        // Stage 2B MoE Turbo:
        //   - Fused sh_w13 FP8 descale inside `moe_route_lpt` (eliminates 40 `norm_quant_f8` launches + barriers!).
        //   - T=1: overlap `sh_w13` behind `route + 24-TPC w13_k3_t1` -> 1-core `sh_act` -> `sh_w2 || swiglu_w2_t1`!
        //   - T=2..8: uncapped (`max_chunk=8`) `w13_q8 + swiglu_q_b256 + w2_c8` (exact `(p0+p1)+p2` bit-exact to T=1!).
        const bool use_c8 = dec_v2->use_v2_moe_c8;
        const int s_router = sb.alloc();
        add_mme_tr(pl, sb, mme.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_router);
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T, 24u, -1, s_mrd);
        }

        if (T == 1u && !sh13_fp8 && dec_v2->use_v7_route_sh_t1) {
            // Decode V7 C=1 T=1 Zero-Barrier MoE:
            //   router_bf16 + sh_w13_bf16 (MME) || quant_u_f8 (TPC) -> 2-TPC opt_dec_moe_route(do_shared=1)
            //   -> sh_w2_bf16 (MME) || (24-TPC w13_half -> BACK-TO-BACK 24-TPC w2_n3_t1) with ZERO serial sh_act barrier!
            add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_router);
            if (overlap_q_u_f8) {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(A.u_bf16,       DType::BF16, H,   T),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                    t2d(A.u_f8,         DType::F8,   H,   T),
                    t2d(A.u_s,          DType::F32,  64u, T),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T, 24u, s_hc2_mx, s_router);
            }
            const int s_rt = sb.alloc();
            {
                const std::array<DirectTpcTensor, 10> ts_r = {
                    t2d(A.router_logits, DType::F32,  MOE_E, T),
                    t2d(A.u_bf16,        DType::BF16, H,     T),
                    t1d(mo.sh_gate.addr, DType::F32,  H),
                    t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T),
                    t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T),
                    t2d(A.slot_rank,     DType::I32,  MOE_TOPK, T),
                    t1d(A.src_rows,      DType::I32,  S),
                    t1d(A.chunks,        DType::I32,  S + 1u),
                    t2d(A.sh_act,        DType::BF16, MOE_SH_I, T),
                };
                const std::array<uint32_t, 2> srf_r = {1u /*do_shared=1 (TPC 0 route || TPC 1 sh_act!)*/, 2u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_route, ts_r, srf_r, 2u, 2u, s_router, s_rt);
            }
            add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_rt, s_mrd);
            emit_ple_kv_overlap();
            {
                const std::array<DirectTpcTensor, 8> t_s1 = {
                    t2d(A.u_f8,        DType::F8,  H, T),
                    t1d(A.chunks,      DType::I32, S + 1u),
                    t1d(A.src_rows,    DType::I32, S),
                    t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                    t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                    t2d(A.u_s,         DType::F32, 64u, T),
                    t2d(A.h_f8,        DType::F8,  MOE_I, S),
                    t2d(A.h_s,         DType::F32, 64u, 2u * S),
                };
                const std::array<uint32_t, 1> srf_s1 = {24u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
            }
            if (dec_v2->use_v2_moe_w2_n3) {
                const std::array<DirectTpcTensor, 6> t_s2 = {
                    t2d(A.h_f8,       DType::F8,  MOE_I, S),
                    t1d(A.chunks,     DType::I32, S + 1u),
                    t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                    t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                    t2d(A.h_s,        DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,      DType::F32, H, S),
                };
                add_tpc_tr(pl, sb, dec_v2->moe_w2_n3_t1, t_s2, {}, 24u, 24u, s_g1, s_mrd);
            } else {
                const std::array<DirectTpcTensor, 6> t_s2 = {
                    t2d(A.h_f8,       DType::F8,  MOE_I, S),
                    t1d(A.chunks,     DType::I32, S + 1u),
                    t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                    t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                    t2d(A.h_s,        DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,      DType::F32, H, S),
                };
                const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
            }
        } else if (T == 1u) {
            // Strictly causal monotonic SOB chain on every TPC core (Gaudi2 fence(3) is a single counter per core):
            //   s_hc2_mx < s_router < s_rt < s_g1 (w13_half + sh_w13) < s_sh_act (sh_act) < s_mrd (sh_w2 + w2_n3_t1)
            // Hides `sh_w13` MME 100% behind `opt_dec_moe_route(1c) + w13_half(24c)` AND hides `sh_w2` behind `w2_n3_t1`!
            const int s_rt = sb.alloc();
            if (sh13_fp8) {
                add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_g1);
            } else {
                add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_g1);
            }
            if (overlap_q_u_f8) {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(A.u_bf16,       DType::BF16, H,   T),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                    t2d(A.u_f8,         DType::F8,   H,   T),
                    t2d(A.u_s,          DType::F32,  64u, T),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T, 24u, s_hc2_mx, s_rt);
            }
            {
                const std::array<DirectTpcTensor, 10> ts_r = {
                    t2d(A.router_logits, DType::F32,  MOE_E, T),
                    t2d(A.u_bf16,        DType::BF16, H,     T),
                    t1d(mo.sh_gate.addr, DType::F32,  H),
                    t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T),
                    t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T),
                    t2d(A.slot_rank,     DType::I32,  MOE_TOPK, T),
                    t1d(A.src_rows,      DType::I32,  S),
                    t1d(A.chunks,        DType::I32,  S + 1u),
                    t2d(A.sh_act,        DType::BF16, MOE_SH_I, T),
                };
                const std::array<uint32_t, 2> srf_r = {0u /*do_shared=0*/, 1u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_route, ts_r, srf_r, 1u, 1u, s_router, s_rt);
            }
            {
                const std::array<DirectTpcTensor, 8> t_s1 = {
                    t2d(A.u_f8,        DType::F8,  H, T),
                    t1d(A.chunks,      DType::I32, S + 1u),
                    t1d(A.src_rows,    DType::I32, S),
                    t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                    t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                    t2d(A.u_s,         DType::F32, 64u, T),
                    t2d(A.h_f8,        DType::F8,  MOE_I, S),
                    t2d(A.h_s,         DType::F32, 64u, 2u * S),
                };
                const std::array<uint32_t, 1> srf_s1 = {24u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
            }
            const int s_sh_act = sb.alloc();
            {
                const std::array<DirectTpcTensor, 10> ts_sh = {
                    t1d(A.topk_ids,                                         DType::I32,  S),
                    t2d(A.u_bf16,                                           DType::BF16, H, T),
                    t1d(mo.sh_gate.addr,                                    DType::F32,  H),
                    t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,                   DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(sh13_fp8 ? A.u_s : A.dummy_s,                       DType::F32,  64u, T),
                    t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s,        DType::F32,  Qwen4Dims::MOE_SH_2I),
                    t1d(A.slot_rank,                                        DType::I32,  S),
                    t1d(A.src_rows,                                         DType::I32,  S),
                    t1d(A.chunks,                                           DType::I32,  S + 1u),
                    t2d(A.sh_act,                                           DType::BF16, MOE_SH_I, T),
                };
                const std::array<uint32_t, 3> srf_sh = {T, 1u | (sh13_fp8 ? 2u : 0u) | 4u, 2u};
                add_tpc_tr(pl, sb, dec_v2->moe_route_lpt, ts_sh, srf_sh, 1u, 1u, s_g1, s_sh_act);
            }
            add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_sh_act, s_mrd);
            emit_ple_kv_overlap();
            if (dec_v2->use_v2_moe_w2_n3) {
                const std::array<DirectTpcTensor, 6> t_s2 = {
                    t2d(A.h_f8,       DType::F8,  MOE_I, S),
                    t1d(A.chunks,     DType::I32, S + 1u),
                    t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                    t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                    t2d(A.h_s,        DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,      DType::F32, H, S),
                };
                add_tpc_tr(pl, sb, dec_v2->moe_w2_n3_t1, t_s2, {}, 24u, 24u, s_sh_act, s_mrd);
            } else {
                const std::array<DirectTpcTensor, 6> t_s2 = {
                    t2d(A.h_f8,       DType::F8,  MOE_I, S),
                    t1d(A.chunks,     DType::I32, S + 1u),
                    t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                    t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                    t2d(A.h_s,        DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,      DType::F32, H, S),
                };
                const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_sh_act, s_mrd);
            }
        } else {
            const int s_rt_sh = sb.alloc();
            if (sh13_fp8) {
                add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_rt_sh);
            } else {
                add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_rt_sh);
            }
            if (overlap_q_u_f8) {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(A.u_bf16,       DType::BF16, H,   T),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T),
                    t2d(A.u_f8,         DType::F8,   H,   T),
                    t2d(A.u_s,          DType::F32,  64u, T),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T, 24u, s_hc2_mx, s_rt_sh);
            }
            {
                const std::array<DirectTpcTensor, 7> ts_p1 = {
                    t2d(A.router_logits, DType::F32,  MOE_E, T),
                    t2d(A.u_bf16,        DType::BF16, H,     T),
                    t1d(mo.sh_gate.addr, DType::F32,  H),
                    t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T),
                    t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T),
                    t2d(A.sh_act,        DType::BF16, MOE_SH_I, T),
                };
                const std::array<uint32_t, 1> srf_p1 = {0u /*do_shared=0*/};
                add_tpc_tr(pl, sb, kb.opt_dec_moe_route_p1, ts_p1, srf_p1, T, 24u, s_router, s_rt_sh);
            }
            const int s_lpt = sb.alloc();
            {
                const std::array<DirectTpcTensor, 10> ts_lpt = {
                    t1d(A.topk_ids,                                         DType::I32,  S),
                    t2d(A.u_bf16,                                           DType::BF16, H, T),
                    t1d(mo.sh_gate.addr,                                    DType::F32,  H),
                    t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,                   DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(sh13_fp8 ? A.u_s : A.dummy_s,                       DType::F32,  64u, T),
                    t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s,        DType::F32,  Qwen4Dims::MOE_SH_2I),
                    t1d(A.slot_rank,                                        DType::I32,  S),
                    t1d(A.src_rows,                                         DType::I32,  S),
                    t1d(A.chunks,                                           DType::I32,  S + 1u),
                    t2d(A.sh_act,                                           DType::BF16, MOE_SH_I, T),
                };
                const uint32_t mc_auto = 3u;
                const uint32_t mc_val  = use_c8 ? ((dec_v2->v2_moe_max_chunk > 0) ? uint32_t(dec_v2->v2_moe_max_chunk) : mc_auto) : 2u;
                const std::array<uint32_t, 3> srf_lpt = {T, 1u | (sh13_fp8 ? 2u : 0u), mc_val};
                add_tpc_tr(pl, sb, dec_v2->moe_route_lpt, ts_lpt, srf_lpt, 1u + T, 24u, s_rt_sh, s_lpt);
            }
            add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_lpt, s_mrd);
            emit_ple_kv_overlap();

            if (use_c8) {
                {
                    const std::array<DirectTpcTensor, 8> t_c8 = {
                        t2d(A.u_f8,        DType::F8,  H, T),
                        t1d(A.chunks,      DType::I32, S + 1u),
                        t1d(A.src_rows,    DType::I32, S),
                        t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                        t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                        t2d(A.u_s,         DType::F32, 64u, T),
                        t2d(A.h_f8,        DType::F8,  MOE_I, S),
                        t2d(A.h_s,         DType::F32, 64u, 2u * S),
                    };
                    const std::array<uint32_t, 1> srf_c8 = {24u};
                    add_tpc_tr(pl, sb, dec_v2->moe_w13_c8, t_c8, srf_c8, 24u, 24u, s_lpt, s_g1);
                }
                {
                    const std::array<DirectTpcTensor, 6> t_w2 = {
                        t2d(A.h_f8,       DType::F8,  MOE_I, S),
                        t1d(A.chunks,     DType::I32, S + 1u),
                        t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                        t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                        t2d(A.h_s,        DType::F32, 64u, 2u * S),
                        t2d(A.y_f32,      DType::F32, H, S),
                    };
                    const std::array<uint32_t, 1> srf_w2 = {24u};
                    add_tpc_tr(pl, sb, dec_v2->moe_w2_c8, t_w2, srf_w2, 24u, 24u, s_g1, s_mrd);
                }
            } else {
                {
                    const std::array<DirectTpcTensor, 8> t_s1 = {
                        t2d(A.u_f8,        DType::F8,  H, T),
                        t1d(A.chunks,      DType::I32, S + 1u),
                        t1d(A.src_rows,    DType::I32, S),
                        t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                        t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                        t2d(A.u_s,         DType::F32, 64u, T),
                        t2d(A.h_f8,        DType::F8,  MOE_I, S),
                        t2d(A.h_s,         DType::F32, 64u, 2u * S),
                    };
                    const std::array<uint32_t, 1> srf_s1 = {24u};
                    add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_lpt, s_g1);
                }
                {
                    const std::array<DirectTpcTensor, 6> t_s2 = {
                        t2d(A.h_f8,       DType::F8,  MOE_I, S),
                        t1d(A.chunks,     DType::I32, S + 1u),
                        t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                        t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                        t2d(A.h_s,        DType::F32, 64u, 2u * S),
                        t2d(A.y_f32,      DType::F32, H, S),
                    };
                    const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
                    add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
                }
            }
        }
    } else {
    const int s_rt_mme = sb.alloc();
    add_mme_tr(pl, sb, mme.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_rt_mme);
    if (sh13_fp8) {
        add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_rt_mme);
    } else {
        add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_rt_mme);
    }
    {
        const std::array<DirectTpcTensor, 3> ts_inj = {
            t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
            t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
            t2d(A.alpha,            DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
        add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T, 24u, -1, s_rt_mme);
    }

    int s_pre_rt = s_rt_mme;
    if (sh13_fp8) {
        const int s_ds = sb.alloc();
        const std::array<DirectTpcTensor, 6> ts_ds = {
            t2d(A.sh_gu_raw,          DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(A.u_s,                DType::F32,  64u, R_mme),
            t1d(mo.sh_w13.s_int.addr, DType::F32,  Qwen4Dims::MOE_SH_2I),
            t2d(A.sh_gu,              DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(A.dummy_f8,           DType::F8,   Qwen4Dims::MOE_SH_2I, R_mme),
            t2d(A.dummy_s,            DType::F32,  64u, R_mme),
        };
        const std::array<uint32_t, 1> srf_ds = {3u};
        add_tpc_tr(pl, sb, kb.norm_quant_f8, ts_ds, srf_ds, T, 24u, s_rt_mme, s_ds);
        s_pre_rt = s_ds;
    }

    int s_w13_wait = -1;

    if (T == 1u) {
        const int s_rt = sb.alloc();
        const std::array<DirectTpcTensor, 10> ts_r = {
            t2d(A.router_logits, DType::F32,  MOE_E, T),
            t2d(A.u_bf16,        DType::BF16, H,     T),
            t1d(mo.sh_gate.addr, DType::F32,  H),
            t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
            t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T),
            t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T),
            t2d(A.slot_rank,     DType::I32,  MOE_TOPK, T),
            t1d(A.src_rows,      DType::I32,  S),
            t1d(A.chunks,        DType::I32,  S + 1u),
            t2d(A.sh_act,        DType::BF16, MOE_SH_I, T),
        };
        const std::array<uint32_t, 2> srf_r = {1u, 24u};
        add_tpc_tr(pl, sb, kb.opt_dec_moe_route, ts_r, srf_r, 24u, 24u, s_pre_rt, s_rt);
        add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_rt, s_mrd);
        emit_ple_kv_overlap();
        s_w13_wait = s_rt;
    } else {
        const int s_rp1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts_p1 = {
                t2d(A.router_logits, DType::F32,  MOE_E, T),
                t2d(A.u_bf16,        DType::BF16, H,     T),
                t1d(mo.sh_gate.addr, DType::F32,  H),
                t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T),
                t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T),
                t2d(A.sh_act,        DType::BF16, MOE_SH_I, T),
            };
            const std::array<uint32_t, 1> srf_p1 = {1u};
            add_tpc_tr(pl, sb, kb.opt_dec_moe_route_p1, ts_p1, srf_p1, 2u * T, 24u, s_pre_rt, s_rp1);
        }
        const int s_lpt = sb.alloc();
        add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_rp1, s_mrd);
        emit_ple_kv_overlap();
        {
            const std::array<DirectTpcTensor, 4> ts_lpt = {
                t2d(A.topk_ids,  DType::I32, MOE_TOPK, T),
                t2d(A.slot_rank, DType::I32, MOE_TOPK, T),
                t1d(A.src_rows,  DType::I32, S),
                t1d(A.chunks,    DType::I32, S + 1u),
            };
            add_tpc_tr(pl, sb, kb.opt_dec_moe_route_lpt, ts_lpt, {}, 1u, 24u, s_rp1, s_lpt);
        }
        s_w13_wait = s_lpt;
    }

    {
        const std::array<DirectTpcTensor, 8> t_s1 = {
            t2d(A.u_f8,     DType::F8,  H, T),
            t1d(A.chunks,   DType::I32, S + 1u),
            t1d(A.src_rows, DType::I32, S),
            t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
            t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
            t2d(A.u_s,      DType::F32, 64u, T),
            t2d(A.h_f8,     DType::F8,  MOE_I, S),
            t2d(A.h_s,      DType::F32, 64u, 2u * S),
        };
        const std::array<uint32_t, 1> srf_s1 = {24u};
        add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_w13_wait, s_g1);
    }
    {
        const std::array<DirectTpcTensor, 6> t_s2 = {
            t2d(A.h_f8,     DType::F8,  MOE_I, S),
            t1d(A.chunks,   DType::I32, S + 1u),
            t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
            t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
            t2d(A.h_s,      DType::F32, 64u, 2u * S),
            t2d(A.y_f32,    DType::F32, H, S),
        };
        const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
        add_tpc_tr(pl, sb, kb.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
    }
    }

    // 5. Mega-Fused Boundary: moe_combine + hc_fin (+ next layer's hc1_norm + fixed-scale FP8 quant on T=1..8!)
    {
        const bool do_next = (next_hc1_norm_addr != 0ull);
        const bool do_q    = do_next && next_hc1_fp8;
        if (do_q && use_par_norm) {
            const std::array<DirectTpcTensor, 11> ts = {
                t2d(A.y_f32,          DType::F32,  H, S),
                t2d(A.slot_rank,      DType::I32,  MOE_TOPK, T),
                t2d(A.topk_wts,       DType::F32,  MOE_TOPK, T),
                t2d(A.sh_out,         DType::BF16, H, R_mme),
                t2d(x_mid_sram,       DType::BF16, HC_DIM, R_mme),
                t2d(A.alpha,          DType::F32,  64u,    R_mme),
                t1d(next_hc1_norm_addr, DType::F32, HC_DIM),
                t2d(x_out_addr,       DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,         DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,      DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,       DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u | 2u | 4u /*has_sh|do_next|do_q8*/,
                                                  f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
            add_tpc_tr(pl, sb, dec_v2->moe_comb_norm_par, ts, srfs, 4u * T, 24u, s_mrd, sig_final_sob);
        } else {
            const bool bp      = !do_q;
            const uint32_t fl  = 1u | (do_next ? 2u : 0u) | (do_q ? 4u : 0u) | (bp ? 8u : 0u);
            const std::array<DirectTpcTensor, 11> ts = {
                t2d(A.y_f32,      DType::F32,  H, S),
                t2d(A.slot_rank,  DType::I32,  MOE_TOPK, T),
                t2d(A.topk_wts,   DType::F32,  MOE_TOPK, T),
                t2d(A.sh_out,     DType::BF16, H, T),
                t2d(x_mid_sram,   DType::BF16, HC_DIM, T),
                t2d(A.alpha,      DType::F32,  64u,    T),
                t1d(do_next ? next_hc1_norm_addr : A.dummy_s, DType::F32, HC_DIM),
                t2d(x_out_addr,   DType::BF16, HC_DIM, T),
                t2d(A.x_norm,     DType::BF16, HC_DIM, T),
                t2d(A.x_norm_f8,  DType::F8,   HC_DIM, T),
                t2d(A.x_norm_s,   DType::F32,  64u,    T),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), fl};
            add_tpc_tr(pl, sb, kb.opt_dec_moe_comb_hc_norm, ts, srfs, bp ? (4u * T) : T, 24u, s_mrd, sig_final_sob);
        }
    }
    return sig_final_sob;
}

}  // namespace

Qwen4ModelEngine::CachedDecodeChain Qwen4ModelEngine::build_fast6c_decode_chain(
    const DecodeChainKey& key, const Qwen4SlotState& init_slot) {
    const auto& mw   = resident_.weights;
    const auto& slot = init_slot;
    const uint32_t T     = key.T;
    const uint32_t R_mme = key.R_mme;
    const bool is_spec   = key.is_spec;
    const bool allow_v8_lazy_c1 = (key.slot_id == -3);
    const std::string rtag = "_R" + std::to_string(R_mme);

    const std::string rtag_h = "_R" + std::to_string(R_mme);
    const auto* dec_v2_chain = get_decode_v2(rt_.get());
    const bool chain_v2_hc_t8 = (dec_v2_chain != nullptr && dec_v2_chain->active && dec_v2_chain->use_v2_hc_t8 &&
                                 T >= 1u && T <= 8u && mme_.has("hc_down_f8" + rtag_h) && mme_.has("hc_up_f8" + rtag_h));
    const bool chain_par_f8   = chain_v2_hc_t8 && (dec_v2_chain != nullptr && dec_v2_chain->use_v2_par_norm);
    auto layer_hc1_fp8 = [&](int l) -> bool {
        return ((cfg_.use_fp8_hc_down && use_fp8_core_) || chain_par_f8) && mw.layers[size_t(l)].attn_hc.down.has_fp8();
    };

    CachedDecodeChain ch;
    ch.plans.reserve(16);
    ch.ptrs.reserve(24);
    ch.patched_slot       = slot.slot_id;
    ch.patched_buddy_unit = slot.buddy_unit;
    ch.patched_kv_cap     = slot.kv_cap;

    const bool long_1m_qsa   = ((key.idx_tiles & 0x7FFFu) > 8u);
    const bool host_1m_qsa   = ((key.idx_tiles & 0x7FFFu) > 32u);  // Keep 128K..512K in fast HBM ECB!
    auto* opt_idx_chk = get_opt_idx_decode(rt_.get());
    const bool union_k4_split = (dec_v2_chain != nullptr && dec_v2_chain->active && dec_v2_chain->use_v2_qsa_union &&
                                 dec_v2_chain->v2_qsa_union_mode >= 2 && T >= 5u && ((key.idx_tiles & 0x7FFFu) > 0u));
    const bool split_qsa = long_1m_qsa || union_k4_split ||
                           (allow_v8_lazy_c1 && ((key.idx_tiles & 0x7FFFu) > 0u)) ||
                           (!(opt_idx_chk && opt_idx_chk->available && R_mme <= 8u && T <= 8u) &&
                            ((key.idx_tiles & 0x7FFFu) > 5u));

    auto build_plan_l0 = [&](std::vector<SlotPatchEntry>& patch_vec, uint16_t p0_idx) -> std::unique_ptr<DirectPlan> {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;

        const int s_emb = sb.alloc();
        {
            const uint32_t n_parts = (R_mme == 1u) ? 16u : ((R_mme <= 6u) ? 4u : 2u);
            const std::array<DirectTpcTensor, 3> ts_emb = {
                t1d(dec_sram_.tok_ids_in,  DType::I32,  R_mme),
                t2d(mw.embed_tokens.addr,  DType::BF16, H, V),
                t2d(dec_sram_.x_res_a,     DType::BF16, HC_DIM, R_mme),
            };
            const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
            add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, R_mme * n_parts, 24u, -1, s_emb);
        }

        const int s_ple_kv = sb.alloc();
        const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
        auto* opt_idx_dec = get_opt_idx_decode(rt_.get());
        auto* dec_v2      = get_decode_v2(rt_.get());
        (void)append_fast6c_layer(
            *pl, sb, s_emb, mw, kb_, mme_, opt_idx_dec, dec_v2, slot, dec_sram_, spec_buf_,
            d_rope_.addr(), cfg_.kv_cap,
            /*lid=*/0, T, R_mme, is_spec, key.idx_tiles,
            use_fp8_core_, gdn_bf16_active_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
            /*steady_state=*/false,
            /*x_in=*/dec_sram_.x_res_a, /*x_mid_sram=*/dec_sram_.x_res_b, /*x_out=*/l0_out,
            /*next_hc1_norm=*/0ull, /*next_hc1_fp8=*/false,
            /*sig_final=*/s_ple_kv, /*overlap_ple_kv=*/true, s_ple_kv,
            &patch_vec, p0_idx, kv_dtype(), allow_v8_lazy_c1);

        // PLE decode (waits on BOTH L0 output AND overlapped ple_k/v MMEs!) -> writes dec_sram_.x_res_a
        const auto& pw = mw.layers[PLE_LAYER].ple;
        const uint64_t k_src = is_spec ? spec_buf_.ver_ple_k : dec_sram_.ple_k;
        const uint64_t v_src = is_spec ? spec_buf_.ver_ple_v : dec_sram_.ple_v;
        const int s_ple_done = is_spec ? -1 : sb.alloc();
        const int ptag = stag_ple_conv();
        {
            const std::array<DirectTpcTensor, 10> ts_ple = {
                t2d(l0_out,                 DType::BF16, HC_DIM, R_mme),
                t2d(k_src,                  DType::BF16, HC_DIM, R_mme),
                t2d(v_src,                  DType::BF16, H,      R_mme),
                t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                t1d(pw.norm_key.addr,       DType::F32,  HC_DIM),
                t1d(pw.norm_query.addr,     DType::F32,  HC_DIM),
                t1d(pw.norm_conv.addr,      DType::F32,  HC_DIM),
                t2d(pw.conv1d.addr,         DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,      DType::BF16, HC_DIM, R_mme),
                t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
            };
            const std::array<int, 10> ple_tags = {-1, -1, -1, ptag, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), T};
            add_tpc_tr(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u, s_ple_kv, s_ple_done, ple_tags);
        }
        // On commit_all (!is_spec), commit ple_conv on-device inside Plan 0A (zero host copy_batch_sync!)
        if (!is_spec) {
            if (kb_.opt_dec_gdn_commit_bf16 != 0ull) {
                const std::array<DirectTpcTensor, 3> ts_cp = {
                    t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                    t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                    t2d(dec_sram_.dummy_s,      DType::F32,  64u,    1u),
                };
                const std::array<int, 3> cp_tags = {-1, ptag, -1};
                const std::array<uint32_t, 2> srf_cp = {0u, 1u /*pure 24-TPC bit-exact HBM copy*/};
                add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp, 9u, 24u, s_ple_done, -1, cp_tags);
            } else {
                const std::array<DirectTpcTensor, 6> ts_cp = {
                    t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                    t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                    t1d(dec_sram_.dummy_s,      DType::F32,  HC_DIM),
                    t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                    t2d(dec_sram_.dummy_f8,     DType::F8,   HC_DIM, 9u),
                    t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                };
                const std::array<int, 6> cp_tags = {-1, -1, -1, ptag, -1, -1};
                const std::array<uint32_t, 1> srf_cp = {2u /*write_bf16 bit-exact copy*/};
                add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_cp, srf_cp, 9u, 24u, s_ple_done, -1, cp_tags);
            }
        }
        record_slot_patch(&patch_vec, p0_idx, ptag, SlotPatchKind::PleConv, 0);
        pl->prepare();
        return pl;
    };

    // Helper to pack a contiguous range of layers [l_beg .. l_end) into ONE DirectPlan!
    auto build_superblock_plan = [&](int l_beg, int l_end, bool first_steady,
                                     std::vector<SlotPatchEntry>& patch_vec, uint16_t pi_idx,
                                     bool force_host) -> std::unique_ptr<DirectPlan> {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (force_host) {
            pl->set_host_code(true);
        }
        SobBook sb;
        int prev_s = -1;
        for (int l = l_beg; l < l_end; ++l) {
            const bool is_last_in_plan = (l + 1 == l_end);
            const bool is_last_layer   = (l == int(NUM_LAYERS) - 1);
            // Ping-pong invariant:
            //   After PLE -> x_res_a. L1: a->b, L2: b->a, L3: a->b, L4: b->a, ..., L39: a->b (or ver_final_mh)!
            const uint64_t xin  = (l & 1) ? dec_sram_.x_res_a : dec_sram_.x_res_b;
            const uint64_t xmid = (l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
            const uint64_t xout = (is_last_layer && is_spec) ? spec_buf_.ver_final_mh : xmid;

            const uint64_t next_norm = is_last_layer
                ? mw.final_hc.norm.addr
                : mw.layers[size_t(l + 1)].attn_hc.norm.addr;
            const bool next_fp8 = is_last_layer
                ? (chain_par_f8 && dec_v2_chain->final_down_mme != 0ull)
                : layer_hc1_fp8(l + 1);
            const int sig_s = is_last_in_plan ? -1 : sb.alloc();

            prev_s = append_fast6c_layer(
                *pl, sb, prev_s, mw, kb_, mme_, get_opt_idx_decode(rt_.get()), get_decode_v2(rt_.get()),
                slot, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap,
                l, T, R_mme, is_spec, key.idx_tiles,
                use_fp8_core_, gdn_bf16_active_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                /*steady_state=*/(l == l_beg) ? first_steady : true,
                xin, xmid, xout, next_norm, next_fp8, sig_s,
                /*overlap_ple_kv=*/false, -1,
                &patch_vec, pi_idx, kv_dtype(), allow_v8_lazy_c1);
        }
        pl->prepare();
        return pl;
    };

    auto build_head_plan = [&]() -> std::unique_ptr<DirectPlan> {
        const auto& fhc = mw.final_hc;
        auto pl = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;

        const auto* dec_v2 = get_decode_v2(rt_.get());
        const bool use_fp8_lm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_fp8_lm_head &&
                                 mw.lm_head.has_fp8() && mme_.has("lm_head_full_f8" + rtag));
        const bool use_v2_hc_t8_head = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_hc_t8 &&
                                        T >= 1u && T <= 8u && mme_.has("hc_down_f8" + rtag) && mme_.has("hc_up_f8" + rtag));

        int s_mx = -1;
        if (use_v2_hc_t8_head) {
            const uint64_t tile_amax = dec_sram_.rec_mid + 256ull * 1024ull;
            const uint64_t z_low_f8  = dec_sram_.rec_mid + 512ull * 1024ull;
            const uint64_t z_low_s   = dec_sram_.rec_mid + 576ull * 1024ull;
            const auto& hc80 = dec_v2->hc[80];
            const bool fdn_f8 = dec_v2->use_v2_par_norm && (dec_v2->final_down_mme != 0ull);
            const bool use_v7_hc_head = fdn_f8 && dec_v2->use_v7_hc_tpc && T <= dec_v2->v7_hc_max_T &&
                                        (dec_v2->final_down_s != 0ull) && (hc80.up_tpc != 0ull);
            int s_hm = -1;
            if (use_v7_hc_head) {
                s_hm = sb.alloc();
                emit_v7_hc_tpc(*pl, sb, *dec_v2,
                               dec_sram_.x_norm_f8, dec_sram_.x_norm_s, dec_sram_.x_norm,
                               dec_v2->final_down_mme, dec_v2->final_down_s,
                               hc80.up_tpc, hc80.up_s_tpc,
                               dec_sram_.hc_up, dec_sram_.sample_bf16, tile_amax,
                               T, R_mme, -1, s_hm);
            } else {
            const int s_dn = sb.alloc();
            if (fdn_f8) {
                add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), dec_sram_.x_norm_f8, dec_v2->final_down_mme,
                           dec_sram_.z_low, -1, s_dn);
            } else {
                add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                           dec_sram_.z_low, -1, s_dn);
            }
            const int s_si = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(dec_sram_.z_low,   DType::BF16, HC_LOWRANK, R_mme),
                    t2d(fdn_f8 ? dec_sram_.x_norm_s : dec_sram_.dummy_s, DType::F32, 64u, R_mme),
                    t1d(fdn_f8 ? dec_v2->final_down_sint : dec_sram_.dummy_s, DType::F32, HC_LOWRANK),
                    t2d(dec_sram_.z_low,   DType::BF16, HC_LOWRANK, R_mme),
                    t2d(z_low_f8,          DType::F8,   HC_LOWRANK, R_mme),
                    t2d(z_low_s,           DType::F32,  64u,        R_mme),
                };
                const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (fdn_f8 ? 1u : 0u) | 2u | 4u};
                add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, T, 24u, s_dn, s_si);
            }
            const int s_up = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("hc_up_f8" + rtag), z_low_f8, hc80.up_mme,
                       dec_sram_.hc_up, s_si, s_up);
            s_hm = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                    t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                    t2d(z_low_s,               DType::F32,  64u,    R_mme),
                    t1d(hc80.up_sint,          DType::F32,  HC_DIM),
                    t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                    t3d(tile_amax,             DType::F32,  64u, 16u, R_mme),
                };
                const std::array<uint32_t, 1> srfs = {1u};
                add_tpc_tr(*pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T, 24u, s_up, s_hm);
            }
            }
            if (use_fp8_lm) {
                s_mx = sb.alloc();
                const std::array<DirectTpcTensor, 4> ts = {
                    t2d(dec_sram_.sample_bf16, DType::BF16, H,   T),
                    t3d(tile_amax,             DType::F32,  64u, 16u, T),
                    t2d(dec_sram_.sample_f8,   DType::F8,   H,   T),
                    t2d(dec_sram_.sample_s,    DType::F32,  64u, T),
                };
                add_tpc_tr(*pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T, 24u, s_hm, s_mx);
            } else {
                s_mx = s_hm;
            }
        } else {
            const int s_dn = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                       dec_sram_.z_low, -1, s_dn);
            const int s_si = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                    t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
                    t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                    t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                    t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                    t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
                };
                const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
                add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, T, 24u, s_dn, s_si);
            }
            const int s_up = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, fhc.up.bf16.addr,
                       dec_sram_.hc_up, s_si, s_up);
            s_mx = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> ts = {
                    t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                    t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                    t2d(dec_sram_.dummy_s,     DType::F32,  64u,    R_mme),
                    t1d(dec_sram_.dummy_s,     DType::F32,  HC_DIM),
                    t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                    t2d(dec_sram_.sample_f8,   DType::F8,   H,      R_mme),
                    t2d(dec_sram_.sample_s,    DType::F32,  64u,    R_mme),
                };
                const std::array<uint32_t, 1> srfs = {use_fp8_lm ? 2u : 8u};
                add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, use_fp8_lm ? T : (16u * T), 24u, s_up, s_mx);
            }
        }

        const bool use_c1_tiled_lm = use_fp8_lm && (key.slot_id == -1 || key.slot_id == -3) &&
                                     (dec_v2 != nullptr) && dec_v2->use_v8_tiled_lm_head &&
                                     (R_mme <= 8u) && mme_.has("lm_head_t62080_f8" + rtag);
        if (use_c1_tiled_lm) {
            constexpr uint32_t kLmTileV = 62080u;
            const uint64_t lm_tile_bytes = align_up(uint64_t(R_mme) * kLmTileV * 2ull, 256ull);
            const uint64_t tile_buf[2] = {dec_sram_.logits_raw, dec_sram_.logits_raw + lm_tile_bytes};
            const auto& lm_desc = mme_.get("lm_head_t62080_f8" + rtag);
            const uint32_t kTileParts  = (T <= 1u) ? 16u : ((T <= 4u) ? 12u : 6u);
            const uint32_t kTotalParts = 4u * kTileParts;
            const int s_mme0 = sb.alloc();
            const int s_mme1 = sb.alloc();
            const int s_tpc0 = sb.alloc();
            const int s_tpc1 = sb.alloc();
            const int s_mme2 = sb.alloc();
            const int s_mme3 = sb.alloc();
            const int s_tpc_last = sb.alloc();
            const int s_mme[4] = {s_mme0, s_mme1, s_mme2, s_mme3};
            const int s_tpc[4] = {s_tpc0, s_tpc1, s_tpc_last, s_tpc_last};
            auto emit_lm_mme = [&](uint32_t ti, int wait_sob) {
                const uint64_t w_addr = mw.lm_head.w.addr + uint64_t(ti) * kLmTileV * H;
                add_mme_tr(*pl, sb, lm_desc, dec_sram_.sample_f8, w_addr, tile_buf[ti & 1u], wait_sob, s_mme[ti]);
            };
            auto emit_arg_tile = [&](uint32_t ti) {
                const uint64_t s_addr = mw.lm_head.s_int.addr + uint64_t(ti) * kLmTileV * 4ull;
                const std::array<DirectTpcTensor, 7> ts_a1 = {
                    t2d(tile_buf[ti & 1u], DType::BF16, kLmTileV, T),
                    t2d(dec_sram_.arg_pi,  DType::I32,  kTotalParts, T),
                    t2d(dec_sram_.sample_s,DType::F32,  64u, T),
                    t1d(s_addr,            DType::F32,  kLmTileV),
                    t2d(dec_sram_.arg_pv,  DType::F32,  kTotalParts, T),
                    t2d(dec_sram_.arg_pi,  DType::I32,  kTotalParts, T),
                    t2d(dec_sram_.arg_fv,  DType::F32,  1u, T),
                };
                const std::array<uint32_t, 4> srf_a1 = {ti * kLmTileV, 4u, kTileParts, ti * kTileParts};
                add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a1, srf_a1, T * kTileParts, 24u, s_mme[ti], s_tpc[ti]);
            };
            emit_lm_mme(0u, s_mx);
            emit_lm_mme(1u, -1);
            emit_arg_tile(0u);
            emit_lm_mme(2u, s_tpc0);
            emit_arg_tile(1u);
            emit_lm_mme(3u, s_tpc1);
            emit_arg_tile(2u);
            emit_arg_tile(3u);
            {
                const uint64_t arg_fi_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                    ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFiOff) : dec_sram_.arg_fi;
                const uint64_t arg_fv_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                    ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFvOff) : dec_sram_.arg_fv;
                const std::array<DirectTpcTensor, 7> ts_a2 = {
                    t2d(dec_sram_.arg_pv,  DType::F32, kTotalParts, T),
                    t2d(dec_sram_.arg_pi,  DType::I32, kTotalParts, T),
                    t2d(dec_sram_.dummy_s, DType::F32, 1u, T),
                    t1d(dec_sram_.dummy_s, DType::F32, kTotalParts),
                    t2d(arg_fv_dst,        DType::F32, 1u, T),
                    t2d(arg_fi_dst,        DType::I32, 1u, T),
                    t2d(arg_fv_dst,        DType::F32, 1u, T),
                };
                const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
                add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a2, srf_a2, T, 24u, s_tpc_last, -1);
            }
        } else {
        const int s_lm = sb.alloc();
        if (use_fp8_lm) {
            add_mme_tr(*pl, sb, mme_.get("lm_head_full_f8" + rtag),
                       dec_sram_.sample_f8, mw.lm_head.w.addr, dec_sram_.logits_raw, s_mx, s_lm);
        } else {
            add_mme_tr(*pl, sb, mme_.get("lm_head_full_bf16" + rtag),
                       dec_sram_.sample_bf16, mw.lm_head.bf16.addr, dec_sram_.logits_raw, s_mx, s_lm);
        }

        const uint32_t n_parts = argmax_nparts_for_T(T);
        const int s_a1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts_a1 = {
                t2d(dec_sram_.logits_raw, DType::BF16, V, T),
                t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
                t2d(use_fp8_lm ? dec_sram_.sample_s : dec_sram_.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T),
                t1d(use_fp8_lm ? mw.lm_head.s_int.addr : dec_sram_.dummy_s, DType::F32, V),
                t2d(dec_sram_.arg_pv,     DType::F32,  n_parts, T),
                t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
                t2d(dec_sram_.arg_fv,     DType::F32,  1u, T),
            };
            const std::array<uint32_t, 4> srf_a1 = {0u, use_fp8_lm ? 4u : 0u, n_parts, 0u};
            add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a1, srf_a1, T * n_parts, 24u, s_lm, s_a1);
        }
        {
            const uint64_t arg_fi_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFiOff) : dec_sram_.arg_fi;
            const uint64_t arg_fv_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFvOff) : dec_sram_.arg_fv;
            const std::array<DirectTpcTensor, 7> ts_a2 = {
                t2d(dec_sram_.arg_pv,  DType::F32, n_parts, T),
                t2d(dec_sram_.arg_pi,  DType::I32, n_parts, T),
                t2d(dec_sram_.dummy_s, DType::F32, 1u, T),
                t1d(dec_sram_.dummy_s, DType::F32, n_parts),
                t2d(arg_fv_dst,        DType::F32, 1u, T),
                t2d(arg_fi_dst,        DType::I32, 1u, T),
                t2d(arg_fv_dst,        DType::F32, 1u, T),
            };
            const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
            add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a2, srf_a2, T, 24u, s_a1, -1);
        }
        }

        pl->prepare();
        return pl;
    };

    // Share L0 + 10 GDN superblocks + Head (12 plans!) across ALL sparse `(idx_tiles, kv_cap)` tiers!
    const bool use_shared_core = split_qsa && !host_1m_qsa && (key.slot_id < 0);
    if (use_shared_core) {
        const uint64_t core_key = (uint64_t(uint32_t(key.slot_id) & 0xFFu) << 24) |
                                  (uint64_t(T & 0xFFu) << 16) |
                                  (uint64_t(R_mme & 0xFFu) << 8) |
                                  (is_spec ? 1ull : 0ull);
        auto& sc_ptr = fast6c_shared_nonqsa_[core_key];
        if (!sc_ptr) {
            auto sc = std::make_unique<Fast6cNonQsaCore>();
            sc->patched_slot       = slot.slot_id;
            sc->patched_buddy_unit = slot.buddy_unit;
            sc->patched_kv_cap     = slot.kv_cap;
            sc->plan_l0            = build_plan_l0(sc->slot_patches, 0u);
            sc->gdn_blocks[0]      = build_superblock_plan(1, 3, /*first_steady=*/false, sc->slot_patches, 1u, false);
            for (int blk = 1; blk < 10; ++blk) {
                const int lb = blk * 4;
                sc->gdn_blocks[size_t(blk)] = build_superblock_plan(
                    lb, lb + 3, /*first_steady=*/true, sc->slot_patches, uint16_t(blk + 1), false);
            }
            sc->plan_head = build_head_plan();
            sc_ptr = std::move(sc);
        }
        Fast6cNonQsaCore* sc = sc_ptr.get();
        ch.shared_core = sc;
        ch.ptrs.push_back(sc->plan_l0.get());
        for (int blk = 0; blk < 10; ++blk) {
            ch.ptrs.push_back(sc->gdn_blocks[size_t(blk)].get());
            const int l_qsa = blk * 4 + 3;
            auto pq = build_superblock_plan(l_qsa, l_qsa + 1, /*first_steady=*/true,
                                            ch.slot_patches, uint16_t(ch.plans.size()), false);
            ch.ptrs.push_back(pq.get());
            ch.plans.push_back(std::move(pq));
        }
        ch.ptrs.push_back(sc->plan_head.get());
    } else {
        auto p0 = build_plan_l0(ch.slot_patches, uint16_t(ch.plans.size()));
        ch.ptrs.push_back(p0.get());
        ch.plans.push_back(std::move(p0));

        auto emit_superblock = [&](int l_beg, int l_end, bool first_steady) {
            auto pl = build_superblock_plan(l_beg, l_end, first_steady,
                                            ch.slot_patches, uint16_t(ch.plans.size()), host_1m_qsa);
            ch.ptrs.push_back(pl.get());
            ch.plans.push_back(std::move(pl));
        };
        if (split_qsa) {
            emit_superblock(1, 3, /*first_steady=*/false);
            emit_superblock(3, 4, /*first_steady=*/true);
        } else {
            emit_superblock(1, 4, /*first_steady=*/false);
        }
        for (int blk = 1; blk < 10; ++blk) {
            const int lb = blk * 4;
            if (split_qsa) {
                emit_superblock(lb, lb + 3, /*first_steady=*/true);
                emit_superblock(lb + 3, lb + 4, /*first_steady=*/true);
            } else {
                emit_superblock(lb, lb + 4, /*first_steady=*/true);
            }
        }
        auto ph = build_head_plan();
        ch.ptrs.push_back(ph.get());
        ch.plans.push_back(std::move(ph));
    }

    return ch;
}

void Qwen4ModelEngine::run_fast6c_decode_with_hooks(Qwen4SlotState& slot,
                                                    const int32_t* tokens,
                                                    uint32_t T,
                                                    uint32_t R_mme,
                                                    bool commit_all,
                                                    bool /*capture_dflash_taps*/,
                                                    StepResult* out,
                                                    bool return_logits,
                                                    LayerCaptureHooks& hooks) {
    const double t0 = now_us();
    const bool is_spec = !commit_all;
    if (is_spec) {
        slot.ple_ctx.snapshot();
        slot.pending_tokens.assign(tokens, tokens + T);
        slot.pending_T        = T;
        slot.has_pending_spec = true;
    }
    if (gdn_bf16_active_ && slot.gdn_bf16_synced_pos != slot.pos) {
        sync_gdn_f32_to_bf16(slot);
    }

    const double t_ple0 = now_us();
    ple_host_->gather_slot_bf16(slot.ple_ctx, tokens, int(T), h_ple_scratch_.data(), 1);
    if (R_mme > T) std::memset(h_ple_scratch_.data() + size_t(T) * H, 0, size_t(R_mme - T) * H * 2ull);
    const double ple_us = now_us() - t_ple0;

    std::array<int32_t, 16> pad_toks{}, pad_pos{};
    for (uint32_t i = 0; i < R_mme; ++i) {
        pad_toks[i] = (i < T) ? tokens[i] : tokens[T - 1u];
        pad_pos[i]  = (i < T) ? int32_t(slot.pos + i) : -1;
    }
    const int32_t sid_u = int32_t(slot.slot_id);
    const std::array<DirectRuntime::UploadSpan, 4> ups = {{
        {pad_toks.data(),       dec_sram_.tok_ids_in,    uint64_t(R_mme) * 4ull},
        {pad_pos.data(),        dec_sram_.positions,     uint64_t(R_mme) * 4ull},
        {&sid_u,                dec_sram_.mtp_pos_slots, 4ull},
        {h_ple_scratch_.data(), dec_sram_.e_ple,         uint64_t(R_mme) * H * 2ull},
    }};
    rt_->upload_batch_sync(ups);

    const auto& mw = resident_.weights;
    const uint32_t max_pos_h = slot.pos + T - 1u;
    uint32_t idx_tiles = idx_tiles_for_pos(max_pos_h, 4096u);
    if (idx_tiles == 0u && max_pos_h >= 256u) idx_tiles = 0x8000u;
    auto cap_bf16 = [&](const std::string& name, uint64_t addr, size_t elems) {
        std::vector<uint16_t> v(elems);
        rt_->download_sync(addr, v.data(), elems * 2ull);
        hooks.bf16[name] = std::move(v);
    };

    // Run embed_init -> L0 -> PLE -> L1..L39 (per-layer plans using exact Phase 6C kernels!) -> Head
    {
        auto p_emb = std::make_unique<DirectPlan>(*rt_);
        const uint32_t n_parts = (R_mme == 1u) ? 16u : ((R_mme <= 6u) ? 4u : 2u);
        const std::array<DirectTpcTensor, 3> ts_emb = {
            t1d(dec_sram_.tok_ids_in, DType::I32, R_mme),
            t2d(mw.embed_tokens.addr, DType::BF16, H, V),
            t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
        };
        const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
        p_emb->add_tpc(kb_.hc_embed_init, ts_emb, srf_emb, R_mme * n_parts, 24u);
        p_emb->prepare();
        (void)p_emb->run();
    }

    const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
    auto* dec_v2_hooks = get_decode_v2(rt_.get());
    {
        auto p0 = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;
        (void)append_fast6c_layer(
            *p0, sb, -1, mw, kb_, mme_, get_opt_idx_decode(rt_.get()), dec_v2_hooks, slot, dec_sram_, spec_buf_,
            d_rope_.addr(), cfg_.kv_cap, 0, T, R_mme, is_spec, idx_tiles,
            use_fp8_core_, gdn_bf16_active_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
            false, dec_sram_.x_res_a, dec_sram_.x_res_b, l0_out, 0ull, false, -1, false, -1,
            nullptr, 0u, kv_dtype());
        p0->prepare();
        (void)p0->run();
        if (hooks.capture_golden_layers) cap_bf16("L0.layer_out", l0_out, size_t(T) * HC_DIM);
    }

    {
        auto p_ple = build_decode_ple_plan(slot, T, R_mme, is_spec, l0_out, dec_sram_.x_res_a);
        (void)p_ple->run();
        if (hooks.capture_golden_layers) cap_bf16("L1.ple_out", dec_sram_.x_res_a, size_t(T) * HC_DIM);
    }

    const std::string rtag_h = "_R" + std::to_string(R_mme);
    const auto* dec_v2_chain = get_decode_v2(rt_.get());
    const bool chain_v2_hc_t8 = (dec_v2_chain != nullptr && dec_v2_chain->active && dec_v2_chain->use_v2_hc_t8 &&
                                 T >= 1u && T <= 8u && mme_.has("hc_down_f8" + rtag_h) && mme_.has("hc_up_f8" + rtag_h));
    const bool chain_par_f8   = chain_v2_hc_t8 && (dec_v2_chain != nullptr && dec_v2_chain->use_v2_par_norm);
    auto layer_hc1_fp8 = [&](int l) -> bool {
        return ((cfg_.use_fp8_hc_down && use_fp8_core_) || chain_par_f8) && mw.layers[size_t(l)].attn_hc.down.has_fp8();
    };
    for (int l = 1; l < int(NUM_LAYERS); ++l) {
        const uint64_t xin  = (l & 1) ? dec_sram_.x_res_a : dec_sram_.x_res_b;
        const uint64_t xmid = (l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
        const bool is_last  = (l == int(NUM_LAYERS) - 1);
        const uint64_t next_norm = is_last ? mw.final_hc.norm.addr : mw.layers[size_t(l + 1)].attn_hc.norm.addr;
        const bool next_fp8 = is_last
            ? (chain_par_f8 && dec_v2_chain->final_down_mme != 0ull)
            : layer_hc1_fp8(l + 1);
        auto pl = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;
        (void)append_fast6c_layer(
            *pl, sb, -1, mw, kb_, mme_, get_opt_idx_decode(rt_.get()), dec_v2_hooks, slot, dec_sram_, spec_buf_,
            d_rope_.addr(), cfg_.kv_cap, l, T, R_mme, is_spec, idx_tiles,
            use_fp8_core_, gdn_bf16_active_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
            /*steady_state=*/(l > 1), xin, xmid, xmid, next_norm, next_fp8, -1, false, -1,
            nullptr, 0u, kv_dtype());
        pl->prepare();
        (void)pl->run();
        if (hooks.capture_golden_layers) {
            cap_bf16("L" + std::to_string(l) + ".layer_out", xmid, size_t(T) * HC_DIM);
            if (is_last) cap_bf16("final_multi_hidden", xmid, size_t(T) * HC_DIM);
        }
    }

    {
        auto p_head = build_decode_head_plan(T, R_mme, dec_sram_.x_res_b, spec_buf_.ver_final_mh);
        (void)p_head->run();
        const std::string rtag = "_R" + std::to_string(R_mme);
        const bool fp8_lm_used = (dec_v2_hooks != nullptr && dec_v2_hooks->active && dec_v2_hooks->use_fp8_lm_head &&
                                  mw.lm_head.has_fp8() && mme_.has("lm_head_full_f8" + rtag));
        if (fp8_lm_used && (hooks.capture_golden_layers || return_logits)) {
            const uint32_t n_parts = argmax_nparts_for_T(T);
            auto p_ds = std::make_unique<DirectPlan>(*rt_);
            const std::array<DirectTpcTensor, 7> ts_ds = {
                t2d(dec_sram_.logits_raw, DType::BF16, V, T),
                t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
                t2d(dec_sram_.sample_s,   DType::F32,  64u, T),
                t1d(mw.lm_head.s_int.addr,DType::F32,  V),
                t2d(dec_sram_.arg_pv,     DType::F32,  n_parts, T),
                t2d(dec_sram_.arg_pi,     DType::I32,  n_parts, T),
                t2d(dec_sram_.logits_raw, DType::BF16, V, T),
            };
            const std::array<uint32_t, 4> srf_ds = {0u, 20u /*do_descale | write_bf16*/, n_parts, 0u};
            p_ds->add_tpc(kb_.norm_scaled_argmax, ts_ds, srf_ds, T * n_parts, 24u);
            p_ds->prepare();
            (void)p_ds->run();
        }
        if (hooks.capture_golden_layers) {
            cap_bf16("final_sample_hidden", dec_sram_.sample_bf16, size_t(T) * H);
            cap_bf16("last_logits", dec_sram_.logits_raw + uint64_t(T - 1u) * V * 2ull, size_t(V));
        }
    }

    std::vector<DirectRuntime::CopySpan> post_copies;
    post_copies.push_back({dec_sram_.x_res_b, spec_buf_.ver_final_mh, uint64_t(T) * HC_DIM * 2ull});
    if (commit_all) post_copies.push_back({spec_buf_.tmp_ple_conv, slot.ple_conv, 9ull * HC_DIM * 2ull});
    rt_->copy_batch_sync(post_copies);

    if (commit_all) {
        slot.pos += T;
        if (gdn_bf16_active_) slot.gdn_bf16_synced_pos = slot.pos;
        record_decode_slot_pos(get_decode_v2(rt_.get()), slot.slot_id, slot.pos);
        slot.ple_ctx.commit();
    }

    if (out != nullptr) {
        out->T = int(T);
        out->topk64_valid = false;
        out->argmax_ids.resize(T);
        out->max_logits.resize(T);
        rt_->download_sync(dec_sram_.arg_fi, out->argmax_ids.data(), uint64_t(T) * 4ull);
        rt_->download_sync(dec_sram_.arg_fv, out->max_logits.data(), uint64_t(T) * 4ull);
        if (return_logits) {
            out->logits_bf16.resize(size_t(T) * V);
            rt_->download_sync(dec_sram_.logits_raw, out->logits_bf16.data(), uint64_t(T) * V * 2ull);
        }
        out->ple_cpu_us = ple_us;
        out->elapsed_us = now_us() - t0;
    }
}

Qwen4ModelEngine::CachedDecodeChain& Qwen4ModelEngine::get_or_build_decode_chain(
    const DecodeChainKey& key, const Qwen4SlotState& init_slot) {
    if (auto it = decode_chains_.find(key); it != decode_chains_.end()) {
        return it->second;
    }

    // Bounded cache eviction (kMaxCachedDecodeChains=256 -> slot-agnostic fast6c never evicts/leaks!)
    while (decode_chains_.size() >= kMaxCachedDecodeChains && !decode_chain_lru_.empty()) {
        const DecodeChainKey victim = decode_chain_lru_.front();
        decode_chain_lru_.pop_front();
        decode_chains_.erase(victim);
    }

    if (fast_decode_6c_active_) {
        CachedDecodeChain ch = build_fast6c_decode_chain(key, init_slot);
        auto [ins, ok] = decode_chains_.emplace(key, std::move(ch));
        decode_chain_lru_.push_back(key);
        return ins->second;
    }

    const auto& slot = init_slot;
    const uint32_t T     = key.T;
    const uint32_t R_mme = key.R_mme;
    const bool is_spec   = key.is_spec;

    CachedDecodeChain ch;
    ch.plans.reserve(43);
    ch.ptrs.reserve(43);

    // Plan 0: embed_init -> x_res_a
    {
        auto p_emb = std::make_unique<DirectPlan>(*rt_);
        const uint32_t n_parts = (R_mme == 1u) ? 16u : ((R_mme <= 6u) ? 4u : 2u);
        const std::array<DirectTpcTensor, 3> ts_emb = {
            t1d(dec_sram_.tok_ids_in,                DType::I32,  R_mme),
            t2d(resident_.weights.embed_tokens.addr, DType::BF16, H, V),
            t2d(dec_sram_.x_res_a,                   DType::BF16, HC_DIM, R_mme),
        };
        const std::array<uint32_t, 2> srf_emb = {1u /*clamp_oob*/, n_parts};
        p_emb->add_tpc(kb_.hc_embed_init, ts_emb, srf_emb, R_mme * n_parts, 24u);
        p_emb->prepare();
        ch.ptrs.push_back(p_emb.get());
        ch.plans.push_back(std::move(p_emb));
    }

    // Plans 1..41: L0 -> PLE -> L1..L39 (ping-pong x_res_a <-> x_res_b; L0 writes ver_ple_xin if is_spec!)
    uint64_t x_cur = dec_sram_.x_res_a;
    uint64_t x_nxt = dec_sram_.x_res_b;
    for (int l = 0; l < int(NUM_LAYERS); ++l) {
        if (l == int(PLE_LAYER)) {
            auto p_ple = build_decode_ple_plan(slot, T, R_mme, is_spec, x_cur, x_nxt);
            ch.ptrs.push_back(p_ple.get());
            ch.plans.push_back(std::move(p_ple));
            // After PLE, x_cur becomes x_nxt (and for L1 we ping-pong back to dec_sram_.x_res_a!)
            x_cur = x_nxt;
            x_nxt = (x_cur == dec_sram_.x_res_a) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
        }

        // On Layer 0 in speculative mode, write L0 output directly to spec_buf_.ver_ple_xin (128 KiB)
        // so rollback-commit has exact PLE x_in with ZERO extra copy!
        const uint64_t dst_addr = (l == 0 && is_spec) ? spec_buf_.ver_ple_xin : x_nxt;
        std::unique_ptr<DirectPlan> p_l;
        if (is_full_attn_layer(l)) {
            p_l = build_decode_qsa_layer_plan(l, slot, T, R_mme, key.idx_tiles, x_cur, dst_addr);
        } else {
            p_l = build_decode_gdn_layer_plan(l, slot, T, R_mme, is_spec, x_cur, dst_addr);
        }
        ch.ptrs.push_back(p_l.get());
        ch.plans.push_back(std::move(p_l));

        x_cur = dst_addr;
        x_nxt = (x_cur == dec_sram_.x_res_a) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
    }

    // Final Plan: final_hc + BF16 lm_head + 2-stage scaled_argmax!
    // Note: x_cur holds final_multi_hidden [8192, R_mme] in SRAM (and we copy T rows to spec_buf_.ver_final_mh
    // right after run_chain in decode_verify_step — 128 KiB = < 1 us!).
    {
        auto p_head = build_decode_head_plan(T, R_mme, x_cur, spec_buf_.ver_final_mh);
        ch.ptrs.push_back(p_head.get());
        ch.plans.push_back(std::move(p_head));
    }

    auto [ins, ok] = decode_chains_.emplace(key, std::move(ch));
    decode_chain_lru_.push_back(key);
    return ins->second;
}

// =============================================================================
// Public `decode_verify_step` & Diagnostic Hook Path
// =============================================================================

void Qwen4ModelEngine::decode_verify_step(int slot_id,
                                          const int32_t* tokens,
                                          int T_in,
                                          bool commit_all,
                                          bool capture_dflash_taps,
                                          StepResult* out,
                                          bool return_logits,
                                          LayerCaptureHooks* hooks) {
    validate_slot(slot_id);
    if (T_in < 1 || T_in > 8) {
        throw std::invalid_argument("decode_verify_step: T must be in [1..8], got " + std::to_string(T_in));
    }
    auto& slot = slots_[size_t(slot_id)];
    if (slot.has_pending_spec) {
        throw std::logic_error("decode_verify_step called while previous speculative step is uncommitted!");
    }
    if (slot.pos + uint32_t(T_in) > slot.kv_cap) {
        throw std::runtime_error("KV cache capacity exceeded on slot " + std::to_string(slot_id));
    }

    const uint32_t T         = uint32_t(T_in);
    const uint32_t max_pos_d = slot.pos + T - 1u;
    uint32_t idx_tiles       = idx_tiles_for_pos(max_pos_d, 4096u);
    uint32_t R_mme           = decode_mme_bucket(T);
    if (R_mme == 6u && idx_tiles > 8u) {
        auto* oi_r6 = get_opt_idx_decode(rt_.get());
        if (!(oi_r6 && oi_r6->available && oi_r6->mme_idx.has("idx_score_bf16_R6_W16384"))) R_mme = 8u;
    }

    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();

    // Decode V8: route C=1 speculative verify (DFlash2 T=8 & MTP T=6) through Paired 1-Engine Hybrid V8.3 / All-MME + Lazy GDN!
    // Check BEFORE flush_pending_lazy_gdn_slot so back-to-back C=1 lazy rounds keep 0 HBM state flush!
    if (hooks == nullptr && !return_logits && (T == 4u || T == 6u || T == 8u) &&
        fast_decode_6c_active_ && gdn_bf16_active_ && use_fp8_core_) {
        const auto* dv2 = get_decode_v2(rt_.get());
        const bool want_c1_all = (dv2 != nullptr && dv2->active && dv2->use_v8_all_mme_moe && dv2->v8_c1_enable &&
                                  T >= dv2->v8_min_T);
        const bool want_c1_hyb = (dv2 != nullptr && dv2->active && dv2->use_v8_c1_hyb &&
                                  !commit_all && T >= dv2->v8_c1_hyb_min_T);
        if ((want_c1_all || want_c1_hyb) && dv2->use_v3_gdn_batch && dv2->use_v3_ple_batch &&
            dv2->all_gdn_conv != 0ull && dv2->all_gdn_rec_bf16 != 0ull && dv2->all_ple_conv != 0ull) {
            if (commit_all && dv2->use_v5_gdn_wy) {
                decode_verify_step(slot_id, tokens, T_in, /*commit_all=*/false, capture_dflash_taps, out, false, nullptr);
                (void)commit_speculative(slot_id, T_in, T_in);
                return;
            }
            BatchDecodeSlotReq req{};
            req.slot_id             = slot_id;
            req.tokens              = tokens;
            req.T                   = T_in;
            req.commit_all          = commit_all;
            req.capture_dflash_taps = capture_dflash_taps;
            req.use_topk64          = false;
            std::vector<StepResult> b_outs;
            decode_batch_step(std::span<const BatchDecodeSlotReq>(&req, 1u), b_outs);
            if (out != nullptr && !b_outs.empty()) *out = std::move(b_outs[0]);
            return;
        }
    }

    auto* dv2_fl = get_decode_v2(rt_.get());
    const bool want_v8_lazy_c1 = fast_decode_6c_active_ && gdn_bf16_active_ && use_fp8_core_ &&
                                 !commit_all && (T >= 4u && T <= 8u) &&
                                 !return_logits && hooks == nullptr &&
                                 dv2_fl != nullptr && dv2_fl->active &&
                                 dv2_fl->use_v8_c1_lazy_gdn &&
                                 dv2_fl->use_v8_lazy_gdn && dv2_fl->use_v8_gdn_split &&
                                 dv2_fl->gdn_log_pool != 0ull &&
                                 dv2_fl->v8_gdn_pre_batch != 0ull &&
                                 dv2_fl->v8_gdn_core_lazy != 0ull &&
                                 dv2_fl->v8_gdn_conv_commit != 0ull &&
                                 dv2_fl->all_gdn_conv != 0ull &&
                                 dv2_fl->all_gdn_rec_bf16 != 0ull &&
                                 (dv2_fl->v2_fp8_out_mode >= 1);
    if (dv2_fl) {
        if (!want_v8_lazy_c1) {
            dv2_fl->last_c1_used_v8_lazy = false;
            flush_pending_lazy_gdn_slot(dv2_fl, slot_id);
        }
        ensure_sram_pins_valid(dv2_fl, slots_, gdn_bf16_active_);
    }

    if (hooks != nullptr) {
        if (fast_decode_6c_active_) {
            run_fast6c_decode_with_hooks(slot, tokens, T, R_mme, commit_all, capture_dflash_taps, out, return_logits, *hooks);
        } else {
            run_decode_with_hooks(slot, tokens, T, R_mme, commit_all, capture_dflash_taps, out, return_logits, *hooks);
        }
        return;
    }

    // Decode V6 D3a: keep commit_all=true bit-exact with commit_all=false + commit_speculative(T, T) under C=1 WY!
    if (commit_all && T >= 4u && T <= 8u && fast_decode_6c_active_ && gdn_bf16_active_) {
        const auto* dv2 = get_decode_v2(rt_.get());
        if (dv2 != nullptr && dv2->active && dv2->use_v6_gdn_wy_c1 &&
            dv2->v5_gdn_batch_wy != 0ull && dv2->v5_gdn_commit_batch_wy != 0ull &&
            dv2->all_gdn_conv != 0ull && dv2->all_gdn_rec_bf16 != 0ull &&
            dv2->all_ple_conv != 0ull && dv2->v3_ple_batch != 0ull) {
            decode_verify_step(slot_id, tokens, T_in, /*commit_all=*/false, capture_dflash_taps, out, return_logits, nullptr);
            (void)commit_speculative(slot_id, T_in, T_in);
            return;
        }
    }

    const double t0 = now_us();

    // Ensure BF16 GDN recurrent state mirror is synced from F32 prefill state (runs ONCE after prefill, ~70 us!)
    if (gdn_bf16_active_ && slot.gdn_bf16_synced_pos != slot.pos) {
        sync_gdn_f32_to_bf16(slot);
    }

    // 1. Host-RAM PLE gather (single-threaded AVX-512VBMI, ~4-8 us for T <= 8!)
    if (!commit_all) {
        slot.ple_ctx.snapshot();
        slot.pending_tokens.assign(tokens, tokens + T);
        slot.pending_T        = T;
        slot.has_pending_spec = true;
        if (auto* dv2_t = get_decode_v2(rt_.get()); dv2_t) {
            dv2_t->last_verify_captured_dflash_taps = capture_dflash_taps;
        }
    }
    const double t_ple0 = now_us();
    ple_host_->gather_slot_bf16(slot.ple_ctx, tokens, int(T), h_ple_scratch_.data(), /*num_threads=*/1);
    if (R_mme > T) {
        std::memset(h_ple_scratch_.data() + size_t(T) * H, 0, size_t(R_mme - T) * H * 2ull);
    }
    const double ple_us = now_us() - t_ple0;

    // 2. Prepare padded token IDs & positions (-1 for padded slots so QSA skips scattering them!)
    std::array<int32_t, 16> pad_toks{};
    std::array<int32_t, 16> pad_pos{};
    for (uint32_t i = 0; i < R_mme; ++i) {
        pad_toks[i] = (i < T) ? tokens[i] : tokens[T - 1u];
        pad_pos[i]  = (i < T) ? int32_t(slot.pos + i) : -1;
    }

    // Batch upload tok_ids, positions, slot_id, lazy_meta (if C=1 V8 lazy), and e_ple into SRAM in ONE call!
    const int32_t sid_u = int32_t(slot_id);
    const int32_t lazy_meta_u = want_v8_lazy_c1
        ? ((int32_t(dv2_fl->lazy_log_cur[size_t(slot_id)] & 1u) << 8) | int32_t(dv2_fl->lazy_pending_a[size_t(slot_id)]))
        : 0;
    if (want_v8_lazy_c1) {
        const std::array<DirectRuntime::UploadSpan, 5> ups = {{
            {pad_toks.data(),       dec_sram_.tok_ids_in,            uint64_t(R_mme) * 4ull},
            {pad_pos.data(),        dec_sram_.positions,             uint64_t(R_mme) * 4ull},
            {&sid_u,                dec_sram_.mtp_pos_slots,         4ull},
            {&lazy_meta_u,          dec_sram_.mtp_pos_slots + 1408ull, 4ull},
            {h_ple_scratch_.data(), dec_sram_.e_ple,                 uint64_t(R_mme) * H * 2ull},
        }};
        rt_->upload_batch_sync(ups);
    } else {
        const std::array<DirectRuntime::UploadSpan, 4> ups = {{
            {pad_toks.data(),       dec_sram_.tok_ids_in,    uint64_t(R_mme) * 4ull},
            {pad_pos.data(),        dec_sram_.positions,     uint64_t(R_mme) * 4ull},
            {&sid_u,                dec_sram_.mtp_pos_slots, 4ull},
            {h_ple_scratch_.data(), dec_sram_.e_ple,         uint64_t(R_mme) * H * 2ull},
        }};
        rt_->upload_batch_sync(ups);
    }

    // 3. Execute ONE unbroken hardware-chained 40-layer + PLE + FinalHC + LMHead + Argmax submission!
    //    Use dense 1-wave QSA for pos < 256 (0x0), dense Split-K for 256..2051 (0x8000u), sparse for > 2051!
    if (idx_tiles == 0u && max_pos_d >= 256u && fast_decode_6c_active_) idx_tiles = 0x8000u;
    const int fast6c_sid_key = want_v8_lazy_c1 ? -3 : (return_logits ? -2 : -1);
    const DecodeChainKey key{
        fast_decode_6c_active_ ? fast6c_sid_key : slot_id, T, R_mme, /*is_spec=*/!commit_all, idx_tiles, slot.kv_cap,
        fast_decode_6c_active_ ? -1 : slot.buddy_unit
    };
    auto& ch = get_or_build_decode_chain(key, slot);
    patch_chain_for_slot(ch, slot);
    (void)rt_->run_chain(ch.ptrs);
    if (want_v8_lazy_c1) {
        dv2_fl->lazy_pending_a[size_t(slot_id)] = 0u;
        dv2_fl->last_c1_used_v8_lazy            = true;
    }

    // On fast_decode_6c_active_:
    //   - commit_all==true  -> Plan 0A ALREADY committed slot.ple_conv on-device! Zero copy_batch_sync!
    //   - commit_all==false -> L39 ALREADY wrote final_multi_hidden straight to spec_buf_.ver_final_mh! Zero copy_batch_sync!
    if (!fast_decode_6c_active_) {
        const uint64_t final_mh_sram = dec_sram_.x_res_b;
        std::vector<DirectRuntime::CopySpan> post_copies;
        post_copies.push_back({final_mh_sram, spec_buf_.ver_final_mh, uint64_t(T) * HC_DIM * 2ull});
        if (commit_all) {
            post_copies.push_back({spec_buf_.tmp_ple_conv, slot.ple_conv, 9ull * HC_DIM * 2ull});
        }
        rt_->copy_batch_sync(post_copies);
    }

    if (commit_all) {
        slot.pos += T;
        if (gdn_bf16_active_) slot.gdn_bf16_synced_pos = slot.pos;
        record_decode_slot_pos(get_decode_v2(rt_.get()), slot_id, slot.pos);
        slot.ple_ctx.commit();
        (void)capture_dflash_taps;
    }

    // 4. Download argmax_ids, max_logits (and optional full BF16 logits)
    if (out != nullptr) {
        out->T = int(T);
        out->topk64_valid = false;
        out->argmax_ids.resize(T);
        out->max_logits.resize(T);
        if (return_logits) {
            const auto* dec_v2 = get_decode_v2(rt_.get());
            const std::string rtag = "_R" + std::to_string(R_mme);
            const bool fp8_lm_used = (fast_decode_6c_active_ && dec_v2 != nullptr && dec_v2->active &&
                                      dec_v2->use_fp8_lm_head && resident_.weights.lm_head.has_fp8() &&
                                      mme_.has("lm_head_full_f8" + rtag));
            if (fp8_lm_used) {
                const uint64_t ds_key = (1ull << 62) | uint64_t(T);
                auto it_ds = rollback_chains_.find(ds_key);
                if (it_ds == rollback_chains_.end()) {
                    CachedDecodeChain rc;
                    auto p_ds = std::make_unique<DirectPlan>(*rt_);
                    const uint32_t n_parts = argmax_nparts_for_T(T);
                    const std::array<DirectTpcTensor, 7> ts_ds = {
                        t2d(dec_sram_.logits_raw,              DType::BF16, V, T),
                        t2d(dec_sram_.arg_pi,                  DType::I32,  n_parts, T),
                        t2d(dec_sram_.sample_s,                DType::F32,  64u, T),
                        t1d(resident_.weights.lm_head.s_int.addr, DType::F32, V),
                        t2d(dec_sram_.arg_pv,                  DType::F32,  n_parts, T),
                        t2d(dec_sram_.arg_pi,                  DType::I32,  n_parts, T),
                        t2d(dec_sram_.logits_raw,              DType::BF16, V, T),
                    };
                    const std::array<uint32_t, 4> srf_ds = {0u, 20u /*do_descale | write_bf16*/, n_parts, 0u};
                    p_ds->add_tpc(kb_.norm_scaled_argmax, ts_ds, srf_ds, T * n_parts, 24u);
                    p_ds->prepare();
                    rc.ptrs.push_back(p_ds.get());
                    rc.plans.push_back(std::move(p_ds));
                    it_ds = rollback_chains_.emplace(ds_key, std::move(rc)).first;
                }
                (void)it_ds->second.plans[0]->run();
            }
            out->logits_bf16.resize(size_t(T) * V);
            const auto* dv2_rd = get_decode_v2(rt_.get());
            if (fast_decode_6c_active_ && dv2_rd != nullptr && dv2_rd->use_v8_pcie_arg_out && dv2_rd->pcie_raw != nullptr) {
                std::memcpy(out->argmax_ids.data(),
                            static_cast<const uint8_t*>(dv2_rd->pcie_raw) + DecodeV2Bank::kPcieArgFiOff,
                            uint64_t(T) * 4ull);
                std::memcpy(out->max_logits.data(),
                            static_cast<const uint8_t*>(dv2_rd->pcie_raw) + DecodeV2Bank::kPcieArgFvOff,
                            uint64_t(T) * 4ull);
                rt_->download_sync(dec_sram_.logits_raw, out->logits_bf16.data(), uint64_t(T) * V * 2ull);
            } else {
                const std::array<DirectRuntime::DownloadSpan, 3> dls = {{
                    {dec_sram_.arg_fi,     out->argmax_ids.data(),  uint64_t(T) * 4ull},
                    {dec_sram_.arg_fv,     out->max_logits.data(),  uint64_t(T) * 4ull},
                    {dec_sram_.logits_raw, out->logits_bf16.data(), uint64_t(T) * V * 2ull},
                }};
                rt_->download_batch_sync(dls);
            }
        } else {
            const auto* dv2_rd = get_decode_v2(rt_.get());
            if (fast_decode_6c_active_ && dv2_rd != nullptr && dv2_rd->use_v8_pcie_arg_out && dv2_rd->pcie_raw != nullptr) {
                std::memcpy(out->argmax_ids.data(),
                            static_cast<const uint8_t*>(dv2_rd->pcie_raw) + DecodeV2Bank::kPcieArgFiOff,
                            uint64_t(T) * 4ull);
                std::memcpy(out->max_logits.data(),
                            static_cast<const uint8_t*>(dv2_rd->pcie_raw) + DecodeV2Bank::kPcieArgFvOff,
                            uint64_t(T) * 4ull);
            } else {
                const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                    {dec_sram_.arg_fi, out->argmax_ids.data(), uint64_t(T) * 4ull},
                    {dec_sram_.arg_fv, out->max_logits.data(), uint64_t(T) * 4ull},
                }};
                rt_->download_batch_sync(dls);
            }
        }
        out->ple_cpu_us = ple_us;
        out->elapsed_us = now_us() - t0;
    }
}

namespace {
constexpr int kTagTkFl1      = 10;
constexpr int kTagTkPres     = 11;
constexpr int kTagTkRep      = 12;
constexpr int kTagTkIRep     = 13;
constexpr int kTagTkFl2      = 14;
constexpr int kTagTkPenBits  = 20;
constexpr int kTagTkOutVals  = 21;
constexpr int kTagTkOutIds   = 22;
constexpr int kTagTkOutStats = 23;
}  // namespace

bool Qwen4ModelEngine::has_gpu_topk64() const noexcept {
    if (!initialized_ || !fast_decode_6c_active_) return false;
    const auto* dec_v2 = get_decode_v2(rt_.get());
    return (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_topk64 && dec_v2->topk64_bf16 != 0ull);
}

void Qwen4ModelEngine::topk64_reset_presence(int slot_id) {
    validate_slot(slot_id);
    slots_[size_t(slot_id)].topk64_presence.reset();
    if (auto* dv2 = get_decode_v2(rt_.get()); dv2 && size_t(slot_id) < dv2->pen_shadows.size()) {
        auto& sh = dv2->pen_shadows[size_t(slot_id)];
        sh.dirty_words.clear();
        sh.full_dirty = true;
    }
}

void Qwen4ModelEngine::topk64_add_presence(int slot_id, std::span<const int32_t> tokens) {
    validate_slot(slot_id);
    auto& st = slots_[size_t(slot_id)];
    if (auto* dv2 = get_decode_v2(rt_.get()); dv2 && size_t(slot_id) < dv2->pen_shadows.size()) {
        auto& sh = dv2->pen_shadows[size_t(slot_id)];
        if (!sh.full_dirty) {
            const uint32_t* words = st.topk64_presence.data();
            for (int32_t tok : tokens) {
                if (tok >= 0 && uint32_t(tok) < kGpuTopK64Vocab) {
                    const uint32_t w = uint32_t(tok) >> 5;
                    const uint32_t bit = 1u << (uint32_t(tok) & 31u);
                    if ((words[w] & bit) == 0u) sh.dirty_words.push_back(w);
                }
            }
        }
    }
    st.topk64_presence.add_span(tokens);
}

DirectPlan* Qwen4ModelEngine::get_or_build_head_topk64_plan(const Qwen4SlotState& slot,
                                                            uint32_t T,
                                                            uint32_t R_mme) {
    const uint64_t pkey = (uint64_t(T) << 8) | uint64_t(R_mme);
    auto it = head_topk64_plans_.find(pkey);
    if (it != head_topk64_plans_.end()) {
        if (it->second.patched_slot != slot.slot_id) {
            DirectPlan& p = *it->second.plan;
            p.patch_addr(kTagTkPenBits,  slot.topk64_pen_bitset);
            p.patch_addr(kTagTkOutVals,  slot.topk64_out_bundle + kGpuTopK64ValsOff);
            p.patch_addr(kTagTkOutIds,   slot.topk64_out_bundle + kGpuTopK64IdsOff);
            p.patch_addr(kTagTkOutStats, slot.topk64_out_bundle + kGpuTopK64StatsOff);
            it->second.patched_slot = slot.slot_id;
        }
        return it->second.plan.get();
    }

    const auto& mw  = resident_.weights;
    const auto& fhc = mw.final_hc;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const auto* dec_v2 = get_decode_v2(rt_.get());
    const bool use_fp8_lm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_fp8_lm_head &&
                             mw.lm_head.has_fp8() && mme_.has("lm_head_full_f8" + rtag));
    const bool use_v2_hc_t8_head = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_hc_t8 &&
                                    T >= 1u && T <= 8u && mme_.has("hc_down_f8" + rtag) && mme_.has("hc_up_f8" + rtag));

    auto pl = std::make_unique<DirectPlan>(*rt_);
    SobBook sb;

    // 1. Final HC (identical to build_fast6c_decode_chain Head Plan, consumes L39's pre-normed x_norm/x_norm_f8!)
    const int s_mx = sb.alloc();
    if (use_v2_hc_t8_head) {
        const uint64_t tile_amax = dec_sram_.rec_mid + 256ull * 1024ull;
        const uint64_t z_low_f8  = dec_sram_.rec_mid + 512ull * 1024ull;
        const uint64_t z_low_s   = dec_sram_.rec_mid + 576ull * 1024ull;
        const auto& hc80 = dec_v2->hc[80];
        const bool fdn_f8 = dec_v2->use_v2_par_norm && (dec_v2->final_down_mme != 0ull);
        const bool use_v7_hc_head = fdn_f8 && dec_v2->use_v7_hc_tpc && T <= dec_v2->v7_hc_max_T &&
                                    (dec_v2->final_down_s != 0ull) && (hc80.up_tpc != 0ull);
        const int s_hm = use_fp8_lm ? sb.alloc() : s_mx;
        if (use_v7_hc_head) {
            emit_v7_hc_tpc(*pl, sb, *dec_v2,
                           dec_sram_.x_norm_f8, dec_sram_.x_norm_s, dec_sram_.x_norm,
                           dec_v2->final_down_mme, dec_v2->final_down_s,
                           hc80.up_tpc, hc80.up_s_tpc,
                           dec_sram_.hc_up, dec_sram_.sample_bf16, tile_amax,
                           T, R_mme, -1, s_hm);
        } else {
        const int s_dn = sb.alloc();
        if (fdn_f8) {
            add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), dec_sram_.x_norm_f8, dec_v2->final_down_mme,
                       dec_sram_.z_low, -1, s_dn);
        } else {
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                       dec_sram_.z_low, -1, s_dn);
        }
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,   DType::BF16, HC_LOWRANK, R_mme),
                t2d(fdn_f8 ? dec_sram_.x_norm_s : dec_sram_.dummy_s, DType::F32, 64u, R_mme),
                t1d(fdn_f8 ? dec_v2->final_down_sint : dec_sram_.dummy_s, DType::F32, HC_LOWRANK),
                t2d(dec_sram_.z_low,   DType::BF16, HC_LOWRANK, R_mme),
                t2d(z_low_f8,          DType::F8,   HC_LOWRANK, R_mme),
                t2d(z_low_s,           DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (fdn_f8 ? 1u : 0u) | 2u | 4u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, T, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_f8" + rtag), z_low_f8, hc80.up_mme,
                   dec_sram_.hc_up, s_si, s_up);
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s,               DType::F32,  64u,    R_mme),
                t1d(hc80.up_sint,          DType::F32,  HC_DIM),
                t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                t3d(tile_amax,             DType::F32,  64u, 16u, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            add_tpc_tr(*pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T, 24u, s_up, s_hm);
        }
        }
        if (use_fp8_lm) {
            const std::array<DirectTpcTensor, 4> ts = {
                t2d(dec_sram_.sample_bf16, DType::BF16, H,   T),
                t3d(tile_amax,             DType::F32,  64u, 16u, T),
                t2d(dec_sram_.sample_f8,   DType::F8,   H,   T),
                t2d(dec_sram_.sample_s,    DType::F32,  64u, T),
            };
            add_tpc_tr(*pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T, 24u, s_hm, s_mx);
        }
    } else {
        const int s_dn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, fhc.down.bf16.addr,
                   dec_sram_.z_low, -1, s_dn);
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
                t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, T, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, fhc.up.bf16.addr,
                   dec_sram_.hc_up, s_si, s_up);
        {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,     DType::F32,  64u,    R_mme),
                t1d(dec_sram_.dummy_s,     DType::F32,  HC_DIM),
                t2d(dec_sram_.sample_bf16, DType::BF16, H,      R_mme),
                t2d(dec_sram_.sample_f8,   DType::F8,   H,      R_mme),
                t2d(dec_sram_.sample_s,    DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {use_fp8_lm ? 2u : 8u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, use_fp8_lm ? T : (16u * T), 24u, s_up, s_mx);
        }
    }

    // 2. LM Head (FP8 or BF16) -> dec_sram_.logits_raw [V, R_mme]
    const int s_lm = sb.alloc();
    if (use_fp8_lm) {
        add_mme_tr(*pl, sb, mme_.get("lm_head_full_f8" + rtag),
                   dec_sram_.sample_f8, mw.lm_head.w.addr, dec_sram_.logits_raw, s_mx, s_lm);
    } else {
        add_mme_tr(*pl, sb, mme_.get("lm_head_full_bf16" + rtag),
                   dec_sram_.sample_bf16, mw.lm_head.bf16.addr, dec_sram_.logits_raw, s_mx, s_lm);
    }

    // 3. 24-TPC 2-Stage GPU Top-64 + Optional 31 KB Bitset Penalties -> 4,160 B HBM bundle!
    //    Stage 1..2 intermediates (~100 KiB) live safely inside free 2 MiB `dec_sram_.idx_dots`!
    GpuTopK64Buffers buf{};
    buf.s_part_vals  = dec_sram_.idx_dots;
    buf.s_part_ids   = align_up(buf.s_part_vals + kGpuTopK64PartValsBytes, 256ull);
    buf.s_part_stats = align_up(buf.s_part_ids  + kGpuTopK64PartIdsBytes,  256ull);
    buf.d_pen_bitset = slot.topk64_pen_bitset;
    buf.d_out_bundle = slot.topk64_out_bundle;
    buf.d_dummy      = dec_sram_.dummy_s;

    GpuTopK64Params prm{};
    prm.T_rows        = T;
    prm.V_tile        = V;
    prm.vocab_off     = 0u;
    prm.n_parts_tile  = kGpuTopK64Parts;
    prm.part_out_base = 0u;
    prm.sx_row_off    = 0u;
    prm.sx_total_rows = T;
    prm.fold_dq       = use_fp8_lm;
    prm.pen_enable    = false;
    prm.compute_lse   = false;

    const int s_tk1 = sb.alloc();
    {
        // Note: `dec_sram_.sample_s` has dim0=64u (256 B stride/row written by `quant_u_f8`)!
        const std::array<DirectTpcTensor, 8> t1 = {
            t2d(dec_sram_.logits_raw, DType::BF16, V, T),
            t2d(use_fp8_lm ? dec_sram_.sample_s : dec_sram_.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T),
            t1d(use_fp8_lm ? mw.lm_head.s_int.addr : dec_sram_.dummy_s, DType::F32, V),
            t1d(buf.d_pen_bitset, DType::I32, kGpuTopK64BitsetWords),
            t3d(buf.s_part_vals,  DType::I32, kGpuTopK64K, kGpuTopK64Parts, T),
            t3d(buf.s_part_ids,   DType::I32, kGpuTopK64K, kGpuTopK64Parts, T),
            t3d(buf.s_part_stats, DType::F32, 2u, kGpuTopK64Parts, T),
            t1d(buf.d_dummy,      DType::F32, 64u),
        };
        const uint32_t fl1 = kGpuTopK64Stage1 | (use_fp8_lm ? kGpuTopK64FoldDq : 0u);
        const std::array<uint32_t, 6> srfs = {
            0u,
            (kGpuTopK64Parts << 16),
            fl1,
            f32_bits(0.0f),
            f32_bits(1.0f),
            f32_bits(1.0f),
        };
        const std::array<int, 8> t1_tags = {-1, -1, -1, kTagTkPenBits, -1, -1, -1, -1};
        const std::array<int, 6> srf_tags = {-1, -1, kTagTkFl1, kTagTkPres, kTagTkRep, kTagTkIRep};
        const uint32_t work = T * kGpuTopK64Parts;
        const uint32_t tpcs = std::min(24u, work);
        const uint32_t tk1_cmd = sb.choose_tpc_cmd(dec_v2->topk64_bf16, tpcs, true);
        pl->add_tpc(dec_v2->topk64_bf16, t1, srfs, work, tpcs, s_lm, sb.get(s_lm), s_tk1,
                    tk1_cmd, t1_tags, srf_tags);
        sb.add(s_tk1, tpcs);
    }
    (void)append_gpu_topk64_stage2(*pl, dec_v2->topk64_bf16, buf, prm,
                                   s_tk1, sb.get(s_tk1), /*sig_sob=*/-1, kTagTkFl2,
                                   kTagTkOutVals, kTagTkOutIds, kTagTkOutStats);

    pl->prepare();
    auto* raw = pl.get();
    head_topk64_plans_.emplace(pkey, HeadTopK64CacheEntry{std::move(pl), slot.slot_id});
    return raw;
}

void Qwen4ModelEngine::decode_verify_step_topk64(int slot_id,
                                                 const int32_t* tokens,
                                                 int T_in,
                                                 bool commit_all,
                                                 bool capture_dflash_taps,
                                                 const SamplingParams& sp,
                                                 StepResult* out) {
    if (!has_gpu_topk64()) {
        decode_verify_step(slot_id, tokens, T_in, commit_all, capture_dflash_taps, out,
                           /*return_logits=*/true, nullptr);
        return;
    }
    validate_slot(slot_id);
    if (T_in < 1 || T_in > 8) {
        throw std::invalid_argument("decode_verify_step_topk64: T must be in [1..8], got " + std::to_string(T_in));
    }
    auto& slot = slots_[size_t(slot_id)];
    if (slot.has_pending_spec) {
        throw std::logic_error("decode_verify_step_topk64 called while previous speculative step is uncommitted!");
    }
    if (slot.pos + uint32_t(T_in) > slot.kv_cap) {
        throw std::runtime_error("KV cache capacity exceeded on slot " + std::to_string(slot_id));
    }

    const uint32_t T         = uint32_t(T_in);
    const uint32_t max_pos_d = slot.pos + T - 1u;
    uint32_t idx_tiles       = idx_tiles_for_pos(max_pos_d, 4096u);
    uint32_t R_mme           = decode_mme_bucket(T);
    if (R_mme == 6u && idx_tiles > 8u) {
        auto* oi_r6 = get_opt_idx_decode(rt_.get());
        if (!(oi_r6 && oi_r6->available && oi_r6->mme_idx.has("idx_score_bf16_R6_W16384"))) R_mme = 8u;
    }
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    // Decode V8: route C=1 Top-64 (DFlash2 & MTP stochastic) through Paired 1-Engine Hybrid V8.3 / All-MME + Lazy GDN!
    // Check BEFORE flush_pending_lazy_gdn_slot so back-to-back C=1 lazy rounds keep 0 HBM state flush!
    if ((T == 4u || T == 6u || T == 8u) && fast_decode_6c_active_ && gdn_bf16_active_ && use_fp8_core_) {
        const auto* dv2 = get_decode_v2(rt_.get());
        const bool want_c1_all = (dv2 != nullptr && dv2->active && dv2->use_v8_all_mme_moe && dv2->v8_c1_enable &&
                                  T >= dv2->v8_min_T);
        const bool want_c1_hyb = (dv2 != nullptr && dv2->active && dv2->use_v8_c1_hyb &&
                                  !commit_all && T >= dv2->v8_c1_hyb_min_T);
        if ((want_c1_all || want_c1_hyb) && dv2->use_v3_gdn_batch && dv2->use_v3_ple_batch &&
            dv2->all_gdn_conv != 0ull && dv2->all_gdn_rec_bf16 != 0ull && dv2->all_ple_conv != 0ull) {
            if (commit_all && dv2->use_v5_gdn_wy) {
                decode_verify_step_topk64(slot_id, tokens, T_in, /*commit_all=*/false, capture_dflash_taps, sp, out);
                (void)commit_speculative(slot_id, T_in, T_in);
                return;
            }
            BatchDecodeSlotReq req{};
            req.slot_id             = slot_id;
            req.tokens              = tokens;
            req.T                   = T_in;
            req.commit_all          = commit_all;
            req.capture_dflash_taps = capture_dflash_taps;
            req.use_topk64          = true;
            req.sp                  = sp;
            std::vector<StepResult> b_outs;
            decode_batch_step(std::span<const BatchDecodeSlotReq>(&req, 1u), b_outs);
            if (out != nullptr && !b_outs.empty()) *out = std::move(b_outs[0]);
            return;
        }
    }
    auto* dv2_fl = get_decode_v2(rt_.get());
    const bool want_v8_lazy_c1 = fast_decode_6c_active_ && gdn_bf16_active_ && use_fp8_core_ &&
                                 !commit_all && (T >= 4u && T <= 8u) &&
                                 dv2_fl != nullptr && dv2_fl->active &&
                                 dv2_fl->use_v8_c1_lazy_gdn &&
                                 dv2_fl->use_v8_lazy_gdn && dv2_fl->use_v8_gdn_split &&
                                 dv2_fl->gdn_log_pool != 0ull &&
                                 dv2_fl->v8_gdn_pre_batch != 0ull &&
                                 dv2_fl->v8_gdn_core_lazy != 0ull &&
                                 dv2_fl->v8_gdn_conv_commit != 0ull &&
                                 dv2_fl->all_gdn_conv != 0ull &&
                                 dv2_fl->all_gdn_rec_bf16 != 0ull &&
                                 (dv2_fl->v2_fp8_out_mode >= 1);
    if (dv2_fl && !want_v8_lazy_c1) {
        dv2_fl->last_c1_used_v8_lazy = false;
        flush_pending_lazy_gdn_slot(dv2_fl, slot_id);
    }
    // Decode V6 D3a: keep commit_all=true bit-exact with commit_all=false + commit_speculative(T, T) under C=1 WY!
    if (commit_all && T >= 4u && T <= 8u && fast_decode_6c_active_ && gdn_bf16_active_) {
        const auto* dv2 = get_decode_v2(rt_.get());
        if (dv2 != nullptr && dv2->active && dv2->use_v6_gdn_wy_c1 &&
            dv2->v5_gdn_batch_wy != 0ull && dv2->v5_gdn_commit_batch_wy != 0ull &&
            dv2->all_gdn_conv != 0ull && dv2->all_gdn_rec_bf16 != 0ull &&
            dv2->all_ple_conv != 0ull && dv2->v3_ple_batch != 0ull) {
            decode_verify_step_topk64(slot_id, tokens, T_in, /*commit_all=*/false, capture_dflash_taps, sp, out);
            (void)commit_speculative(slot_id, T_in, T_in);
            return;
        }
    }

    const double t0          = now_us();

    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    if (!want_v8_lazy_c1) flush_pending_lazy_gdn_slot(dv2_fl, slot_id);
    ensure_sram_pins_valid(dv2_fl, slots_, gdn_bf16_active_);

    if (gdn_bf16_active_ && slot.gdn_bf16_synced_pos != slot.pos) {
        sync_gdn_f32_to_bf16(slot);
    }

    if (!commit_all) {
        slot.ple_ctx.snapshot();
        slot.pending_tokens.assign(tokens, tokens + T);
        slot.pending_T        = T;
        slot.has_pending_spec = true;
        if (auto* dv2_t = get_decode_v2(rt_.get()); dv2_t) {
            dv2_t->last_verify_captured_dflash_taps = capture_dflash_taps;
        }
    }
    const double t_ple0 = now_us();
    ple_host_->gather_slot_bf16(slot.ple_ctx, tokens, int(T), h_ple_scratch_.data(), /*num_threads=*/1);
    if (R_mme > T) {
        std::memset(h_ple_scratch_.data() + size_t(T) * H, 0, size_t(R_mme - T) * H * 2ull);
    }
    const double ple_us = now_us() - t_ple0;

    std::array<int32_t, 16> pad_toks{};
    std::array<int32_t, 16> pad_pos{};
    for (uint32_t i = 0; i < R_mme; ++i) {
        pad_toks[i] = (i < T) ? tokens[i] : tokens[T - 1u];
        pad_pos[i]  = (i < T) ? int32_t(slot.pos + i) : -1;
    }

    const bool has_pen = (sp.presence_penalty != 0.0f) || (sp.repetition_penalty != 1.0f);
    const int32_t sid_u = int32_t(slot_id);
    const int32_t lazy_meta_u = want_v8_lazy_c1
        ? ((int32_t(dv2_fl->lazy_log_cur[size_t(slot_id)] & 1u) << 8) | int32_t(dv2_fl->lazy_pending_a[size_t(slot_id)]))
        : 0;
    {
        std::vector<DirectRuntime::UploadSpan> ups;
        ups.reserve(24u);
        ups.push_back({pad_toks.data(),       dec_sram_.tok_ids_in,    uint64_t(R_mme) * 4ull});
        ups.push_back({pad_pos.data(),        dec_sram_.positions,     uint64_t(R_mme) * 4ull});
        ups.push_back({&sid_u,                dec_sram_.mtp_pos_slots, 4ull});
        if (want_v8_lazy_c1) {
            ups.push_back({&lazy_meta_u,      dec_sram_.mtp_pos_slots + 1408ull, 4ull});
        }
        ups.push_back({h_ple_scratch_.data(), dec_sram_.e_ple,         uint64_t(R_mme) * H * 2ull});
        if (has_pen) {
            if (auto* dv2 = get_decode_v2(rt_.get()); dv2 && size_t(slot_id) < dv2->pen_shadows.size()) {
                auto& sh = dv2->pen_shadows[size_t(slot_id)];
                if (sh.full_dirty || sh.dirty_words.size() > 16u) {
                    ups.push_back({slot.topk64_presence.data(), slot.topk64_pen_bitset, kGpuTopK64BitsetBytes});
                    sh.dirty_words.clear();
                    sh.full_dirty = false;
                } else if (!sh.dirty_words.empty()) {
                    const uint32_t* wptr = slot.topk64_presence.data();
                    for (uint32_t w : sh.dirty_words) {
                        ups.push_back({&wptr[w], slot.topk64_pen_bitset + uint64_t(w) * 4ull, 4ull});
                    }
                    sh.dirty_words.clear();
                }
            } else {
                ups.push_back({slot.topk64_presence.data(), slot.topk64_pen_bitset, kGpuTopK64BitsetBytes});
            }
        }
        rt_->upload_batch_sync(ups);
    }

    if (idx_tiles == 0u && max_pos_d >= 256u && fast_decode_6c_active_) idx_tiles = 0x8000u;
    const DecodeChainKey key{
        fast_decode_6c_active_ ? (want_v8_lazy_c1 ? -3 : -1) : slot_id, T, R_mme, /*is_spec=*/!commit_all, idx_tiles, slot.kv_cap,
        fast_decode_6c_active_ ? -1 : slot.buddy_unit
    };
    auto& ch = get_or_build_decode_chain(key, slot);
    patch_chain_for_slot(ch, slot);

    auto* p_head_tk = get_or_build_head_topk64_plan(slot, T, R_mme);
    const auto* dec_v2 = get_decode_v2(rt_.get());
    const std::string rtag = "_R" + std::to_string(R_mme);
    const bool use_fp8_lm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_fp8_lm_head &&
                             resident_.weights.lm_head.has_fp8() && mme_.has("lm_head_full_f8" + rtag));
    struct HeadTkCache {
        const DirectRuntime* rt_ptr = nullptr;
        bool valid = false, fp8_lm = false, has_pen = false;
        uint32_t pres_bits = 0u, rep_bits = 0u;
    };
    static std::unordered_map<const DirectPlan*, HeadTkCache> s_head_tk_cache;
    auto& hc = s_head_tk_cache[p_head_tk];
    const uint32_t pres_b = f32_bits(sp.presence_penalty);
    const uint32_t rep_b  = f32_bits(sp.repetition_penalty);
    if (!hc.valid || hc.rt_ptr != rt_.get() || hc.fp8_lm != use_fp8_lm ||
        hc.has_pen != has_pen || hc.pres_bits != pres_b || hc.rep_bits != rep_b) {
        patch_gpu_topk64_penalties(*p_head_tk, use_fp8_lm, has_pen, /*compute_lse=*/false,
                                   sp.presence_penalty, sp.repetition_penalty,
                                   kTagTkFl1, kTagTkPres, kTagTkRep, kTagTkIRep, kTagTkFl2);
        if (!p_head_tk->is_host_code()) {
            rt_->flush_patches(std::span<DirectPlan* const>(&p_head_tk, 1));
        } else {
            __sync_synchronize();
        }
        hc = {rt_.get(), true, use_fp8_lm, has_pen, pres_b, rep_b};
    }

    // Swap ONLY the final Head Plan in-place -> ONE unbroken hardware chain, ZERO 40L duplication!
    std::vector<DirectPlan*> ptrs = ch.ptrs;
    ptrs.back() = p_head_tk;
    (void)rt_->run_chain(ptrs);
    if (want_v8_lazy_c1) {
        dv2_fl->lazy_pending_a[size_t(slot_id)] = 0u;
        dv2_fl->last_c1_used_v8_lazy            = true;
    }

    if (commit_all) {
        slot.pos += T;
        if (gdn_bf16_active_) slot.gdn_bf16_synced_pos = slot.pos;
        record_decode_slot_pos(get_decode_v2(rt_.get()), slot_id, slot.pos);
        slot.ple_ctx.commit();
        (void)capture_dflash_taps;
    }

    if (out != nullptr) {
        const auto tk = GpuTopK64Result::download(*rt_, slot.topk64_out_bundle, T);
        out->T = int(T);
        out->topk64_valid = true;
        out->topk64 = tk;
        out->argmax_ids.resize(T);
        out->max_logits.resize(T);
        out->logits_bf16.clear();
        for (uint32_t r = 0; r < T; ++r) {
            out->argmax_ids[r] = tk.ids[r][0];
            out->max_logits[r] = tk.vals[r][0];
        }
        out->ple_cpu_us = ple_us;
        out->elapsed_us = now_us() - t0;
    }
}

void Qwen4ModelEngine::run_decode_with_hooks(Qwen4SlotState& slot,
                                             const int32_t* tokens,
                                             uint32_t T,
                                             uint32_t R_mme,
                                             bool commit_all,
                                             bool /*capture_dflash_taps*/,
                                             StepResult* out,
                                             bool return_logits,
                                             LayerCaptureHooks& hooks) {
    const double t0 = now_us();
    const bool is_spec = !commit_all;
    if (is_spec) {
        slot.ple_ctx.snapshot();
        slot.pending_tokens.assign(tokens, tokens + T);
        slot.pending_T        = T;
        slot.has_pending_spec = true;
    }
    const double t_ple0 = now_us();
    ple_host_->gather_slot_bf16(slot.ple_ctx, tokens, int(T), h_ple_scratch_.data(), 1);
    if (R_mme > T) std::memset(h_ple_scratch_.data() + size_t(T) * H, 0, size_t(R_mme - T) * H * 2ull);
    const double ple_us = now_us() - t_ple0;

    std::array<int32_t, 16> pad_toks{}, pad_pos{};
    for (uint32_t i = 0; i < R_mme; ++i) {
        pad_toks[i] = (i < T) ? tokens[i] : tokens[T - 1u];
        pad_pos[i]  = (i < T) ? int32_t(slot.pos + i) : -1;
    }
    const int32_t sid_u = int32_t(slot.slot_id);
    const std::array<DirectRuntime::UploadSpan, 4> ups = {{
        {pad_toks.data(),       dec_sram_.tok_ids_in,    uint64_t(R_mme) * 4ull},
        {pad_pos.data(),        dec_sram_.positions,     uint64_t(R_mme) * 4ull},
        {&sid_u,                dec_sram_.mtp_pos_slots, 4ull},
        {h_ple_scratch_.data(), dec_sram_.e_ple,         uint64_t(R_mme) * H * 2ull},
    }};
    rt_->upload_batch_sync(ups);

    const uint32_t idx_tiles = idx_tiles_for_pos(slot.pos + T - 1u, 4096u);
    const DecodeChainKey key{
        fast_decode_6c_active_ ? -1 : slot.slot_id, T, R_mme, is_spec, idx_tiles, slot.kv_cap,
        fast_decode_6c_active_ ? -1 : slot.buddy_unit
    };
    auto& ch = get_or_build_decode_chain(key, slot);
    patch_chain_for_slot(ch, slot);

    auto cap_bf16 = [&](const std::string& name, uint64_t addr, size_t elems) {
        std::vector<uint16_t> v(elems);
        rt_->download_sync(addr, v.data(), elems * 2ull);
        hooks.bf16[name] = std::move(v);
    };

    // Execute plan-by-plan so we can snapshot golden layers (L0, L1, L3, L39, final_mh, final_sh, last_logits)!
    // Plan layout in `ch.plans`:
    //   [0]      embed_init -> x_res_a
    //   [1]      L0         -> (is_spec ? ver_ple_xin : x_res_b)
    //   [2]      PLE        -> x_res_a
    //   [3..41]  L1..L39    -> (L1->x_res_b, L2->x_res_a, L3->x_res_b, ..., L39->x_res_b)
    //   [42]     Head       -> sample_bf16 + logits_raw + arg_fi/arg_fv
    for (size_t pi = 0; pi < ch.plans.size(); ++pi) {
        (void)ch.plans[pi]->run();
        if (!hooks.capture_golden_layers) continue;

        if (pi == 1) {
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            cap_bf16("L0.moe_out",   dec_sram_.block_out, size_t(T) * H);
            cap_bf16("L0.layer_out", l0_out,              size_t(T) * HC_DIM);
        } else if (pi == 2) {
            cap_bf16("L1.ple_out",   dec_sram_.x_res_a,   size_t(T) * HC_DIM);
        } else if (pi >= 3 && pi <= 41) {
            const int lid = int(pi) - 2;
            const uint64_t l_out = (lid & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
            cap_bf16("L" + std::to_string(lid) + ".layer_out", l_out, size_t(T) * HC_DIM);
            if (lid == 1 || lid == 3 || lid == 39) {
                cap_bf16("L" + std::to_string(lid) + ".moe_out", dec_sram_.block_out, size_t(T) * H);
            }
            if (lid == 39) {
                cap_bf16("final_multi_hidden", dec_sram_.x_res_b, size_t(T) * HC_DIM);
            }
        } else if (pi == 42) {  // Head
            cap_bf16("final_sample_hidden", dec_sram_.sample_bf16, size_t(T) * H);
            cap_bf16("last_logits", dec_sram_.logits_raw + uint64_t(T - 1u) * V * 2ull, size_t(V));
        }
    }

    std::vector<DirectRuntime::CopySpan> post_copies;
    post_copies.push_back({dec_sram_.x_res_b, spec_buf_.ver_final_mh, uint64_t(T) * HC_DIM * 2ull});
    if (commit_all) {
        post_copies.push_back({spec_buf_.tmp_ple_conv, slot.ple_conv, 9ull * HC_DIM * 2ull});
    }
    rt_->copy_batch_sync(post_copies);

    if (commit_all) {
        slot.pos += T;
        record_decode_slot_pos(get_decode_v2(rt_.get()), slot.slot_id, slot.pos);
        slot.ple_ctx.commit();
    }

    if (out != nullptr) {
        out->T = int(T);
        out->topk64_valid = false;
        out->argmax_ids.resize(T);
        out->max_logits.resize(T);
        rt_->download_sync(dec_sram_.arg_fi, out->argmax_ids.data(), uint64_t(T) * 4ull);
        rt_->download_sync(dec_sram_.arg_fv, out->max_logits.data(), uint64_t(T) * 4ull);
        if (return_logits) {
            out->logits_bf16.resize(size_t(T) * V);
            rt_->download_sync(dec_sram_.logits_raw, out->logits_bf16.data(), uint64_t(T) * V * 2ull);
        }
        out->ple_cpu_us = ple_us;
        out->elapsed_us = now_us() - t0;
    }
}

// =============================================================================
// Exact Speculative Commit & Rollback (100% Bit-Exact GDN + PLE + QSA State!)
// =============================================================================

void Qwen4ModelEngine::flush_pending_mtp_commit() {
    if (!pending_mtp_commit_.active) return;
    auto fn = std::move(pending_mtp_commit_.flush_fn);
    pending_mtp_commit_ = PendingMtpCommit{};
    if (fn) fn();
}

double Qwen4ModelEngine::commit_speculative(int slot_id, int accepted_count, int T_verified) {
    validate_slot(slot_id);
    auto& slot = slots_[size_t(slot_id)];
    if (!slot.has_pending_spec) {
        throw std::logic_error("commit_speculative called with no pending speculative step!");
    }
    if (accepted_count < 1 || accepted_count > T_verified || uint32_t(T_verified) != slot.pending_T) {
        throw std::invalid_argument("commit_speculative: invalid accepted_count=" + std::to_string(accepted_count) +
                                    " T_verified=" + std::to_string(T_verified));
    }

    const double t0 = now_us();

    auto* dec_v2_c1 = get_decode_v2(rt_.get());
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    ensure_sram_pins_valid(dec_v2_c1, slots_, gdn_bf16_active_);
    const bool use_v8_lazy_c1 = fast_decode_6c_active_ && gdn_bf16_active_ &&
                                T_verified >= 2 && T_verified <= 8 &&
                                dec_v2_c1 != nullptr && dec_v2_c1->active &&
                                dec_v2_c1->last_c1_used_v8_lazy &&
                                dec_v2_c1->use_v8_lazy_gdn &&
                                dec_v2_c1->gdn_log_pool != 0ull &&
                                dec_v2_c1->v8_gdn_conv_commit != 0ull &&
                                dec_v2_c1->all_gdn_conv != 0ull &&
                                dec_v2_c1->all_ple_conv != 0ull &&
                                dec_v2_c1->v3_ple_batch != 0ull &&
                                use_fp8_core_ && (dec_v2_c1->v2_fp8_out_mode >= 1);
    const bool had_taps_c1 = (dec_v2_c1 != nullptr && dec_v2_c1->last_verify_captured_dflash_taps);
    if (dec_v2_c1) dec_v2_c1->last_c1_used_v8_lazy = false;
    const bool use_v7_zw_c1 = !use_v8_lazy_c1 && fast_decode_6c_active_ && gdn_bf16_active_ &&
                              T_verified >= 2 && T_verified <= 8 &&
                              dec_v2_c1 != nullptr && dec_v2_c1->active &&
                              dec_v2_c1->use_v7_gdn_zwrite_c1 &&
                              dec_v2_c1->v4_gdn_commit_batch_bf16 != 0ull &&
                              dec_v2_c1->all_gdn_conv != 0ull &&
                              dec_v2_c1->all_gdn_rec_bf16 != 0ull &&
                              dec_v2_c1->all_ple_conv != 0ull &&
                              dec_v2_c1->v3_ple_batch != 0ull;
    const bool use_v6_wy_c1 = !use_v8_lazy_c1 && fast_decode_6c_active_ && gdn_bf16_active_ && !use_v7_zw_c1 &&
                              T_verified >= 4 && T_verified <= 8 &&
                              dec_v2_c1 != nullptr && dec_v2_c1->active &&
                              dec_v2_c1->use_v6_gdn_wy_c1 &&
                              dec_v2_c1->v5_gdn_commit_batch_wy != 0ull &&
                              dec_v2_c1->all_gdn_conv != 0ull &&
                              dec_v2_c1->all_gdn_rec_bf16 != 0ull &&
                              dec_v2_c1->all_ple_conv != 0ull &&
                              dec_v2_c1->v3_ple_batch != 0ull;
    const bool use_v6_zwrite_c1 = !use_v8_lazy_c1 && fast_decode_6c_active_ && gdn_bf16_active_ && !use_v7_zw_c1 &&
                                  T_verified <= 8 &&
                                  dec_v2_c1 != nullptr && dec_v2_c1->active &&
                                  dec_v2_c1->use_v2_gdn_fused &&
                                  dec_v2_c1->use_v6_gdn_zwrite_c1 &&
                                  dec_v2_c1->gdn_conv_commit_bf16 != 0ull;
    const bool can_overlap_c1 = !use_v8_lazy_c1 && dflash2_ != nullptr &&
                                fast_decode_6c_active_ && gdn_bf16_active_ &&
                                T_verified >= 2 && T_verified <= 8 &&
                                dec_v2_c1 != nullptr && dec_v2_c1->active &&
                                dec_v2_c1->use_v6_overlap_commit &&
                                had_taps_c1 &&
                                !use_v6_zwrite_c1 &&
                                dec_v2_c1->all_gdn_conv != 0ull &&
                                dec_v2_c1->all_gdn_rec_bf16 != 0ull &&
                                dec_v2_c1->all_ple_conv != 0ull &&
                                dec_v2_c1->v3_ple_batch != 0ull &&
                                (use_v6_wy_c1 ? (dec_v2_c1->v5_gdn_commit_batch_wy != 0ull)
                                              : (dec_v2_c1->v4_gdn_commit_batch_bf16 != 0ull));
    static const bool mtp_ovl_en = []() {
        const char* ev = std::getenv("QWEN4_MTP_OVL_COMMIT");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();
    const bool can_overlap_mtp_c1 = !use_v8_lazy_c1 && !can_overlap_c1 && !had_taps_c1 &&
                                    cfg_.allocate_mtp_kv && use_v7_zw_c1 &&
                                    dec_v2_c1->use_v6_overlap_commit &&
                                    mtp_ovl_en;
    if (dec_v2_c1) dec_v2_c1->last_verify_captured_dflash_taps = false;

    if (use_v8_lazy_c1) {
        // Decode V8 C=1 Lazy Rank-a Commit: PLE + conv-state ONLY (~25 us total, overlapped behind DFlash2 LM-head!)
        std::array<int32_t, 16> sids_u{}, accs_u{};
        sids_u[0] = int32_t(slot_id);
        accs_u[0] = int32_t(accepted_count);
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {sids_u.data(), dec_sram_.mtp_pos_slots,          64ull},
            {accs_u.data(), dec_sram_.mtp_pos_slots + 256ull, 64ull},
        }};
        rt_->upload_batch_sync(ups);

        auto emit_c1_lazy = [this, dec_v2_c1, T_verified](DirectPlan& pl, int free_sob) {
            SobBook sb;
            sb.cur = free_sob;
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
            const int s_ple = sb.alloc();
            {
                const std::array<DirectTpcTensor, 12> ts_ple = {
                    t2d(spec_buf_.ver_ple_xin,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_k,              DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_v,              DType::BF16, H,      uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_ple_conv,          DType::BF16, HC_DIM, 9u, dec_v2_c1->max_slots),
                    t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                    t2d(spec_buf_.ver_ple_out,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t3d(spec_buf_.batch_tmp_ple_conv,     DType::BF16, HC_DIM, 9u, 1u),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(T_verified), 2u};
                add_tpc_tr(pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_rep, 12u, 24u, -1, s_ple);
                const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(T_verified), 1u};
                add_tpc_tr(pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_cp,  9u,  24u, s_ple, -1);
            }
            const bool sram_qkvz_on = dec_v2_c1->use_v8_lazy_sram_qkvz;
            for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                const int lid = (gi / 3) * 4 + (gi % 3);
                const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                const bool do_sc = qkvz_fp8 && !sram_qkvz_on;
                const std::array<DirectTpcTensor, 6> ts_cc = {
                    t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, sram_qkvz_on ? GDN_QKV_DIM : GDN_QKVZ_DIM, uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                    t2d(do_sc ? spec_buf_.ver_attn_s[size_t(gi)] : dec_sram_.dummy_s, DType::F32, 64u, uint32_t(T_verified)),
                    t1d(do_sc ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const std::array<uint32_t, 4> srfs_cc = {
                    uint32_t(T_verified), do_sc ? 1u : 0u, uint32_t(gi), 1u
                };
                add_tpc_tr(pl, sb, dec_v2_c1->v8_gdn_conv_commit, ts_cc, srfs_cc, 16u, 24u, -1, -1);
            }
        };
        const uint64_t c1_cmt_key  = (6ull << 32) | uint64_t(T_verified);
        const uint64_t c1_sync_key = (3ull << 60) | c1_cmt_key;
        auto flush_c1_lazy = [this, c1_sync_key, emit_c1_lazy]() {
            auto it = rollback_chains_.find(c1_sync_key);
            if (it == rollback_chains_.end()) {
                CachedDecodeChain rc;
                auto pl = std::make_unique<DirectPlan>(*rt_);
                emit_c1_lazy(*pl, 0);
                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
                it = rollback_chains_.emplace(c1_sync_key, std::move(rc)).first;
            }
            (void)it->second.plans[0]->run();
        };
        if (dflash2_ != nullptr && dec_v2_c1->use_v6_overlap_commit && had_taps_c1) {
            dflash2_->attach_deferred_commit(c1_cmt_key, /*commit_B=*/1u, std::move(emit_c1_lazy), std::move(flush_c1_lazy));
        } else {
            flush_c1_lazy();
        }
        dec_v2_c1->lazy_log_cur[size_t(slot_id)]   ^= 1u;
        dec_v2_c1->lazy_pending_a[size_t(slot_id)]  = uint32_t(accepted_count);
        if (accepted_count == T_verified) {
            slot.ple_ctx.commit();
        } else {
            slot.ple_ctx.rollback();
            std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
            ple_host_->compute_ngram_ids(slot.pending_tokens.data(), accepted_count,
                                         slot.ple_ctx.ctx.data(), dummy_ids.data(), slot.ple_ctx.ctx.data());
            slot.ple_ctx.commit();
        }
    } else if (can_overlap_c1) {
        // Decode V6/V7: Overlap C=1 TPC-only Commit (`v3_ple_batch` + 30x `v4_gdn_commit_batch_bf16` / `v5_wy`, B=1)
        // behind DFlash2's 4-tile MME LM-head (~210 us commit 100% hidden behind ~280 us MME)!
        std::array<int32_t, 16> sids_u{}, accs_u{};
        sids_u[0] = int32_t(slot_id);
        accs_u[0] = int32_t(accepted_count);
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {sids_u.data(), dec_sram_.mtp_pos_slots,          64ull},
            {accs_u.data(), dec_sram_.mtp_pos_slots + 256ull, 64ull},
        }};
        rt_->upload_batch_sync(ups);

        const uint64_t gdn_cmt_isa = use_v6_wy_c1
            ? dec_v2_c1->v5_gdn_commit_batch_wy
            : dec_v2_c1->v4_gdn_commit_batch_bf16;
        const bool zwrite_c1 = use_v7_zw_c1 || use_v6_wy_c1;
        const uint64_t tmp_conv_addr = zwrite_c1 ? dec_v2_c1->all_gdn_conv : spec_buf_.tmp_gdn_conv[0];
        const uint64_t tmp_rec_addr  = zwrite_c1 ? dec_v2_c1->all_gdn_rec_bf16 : spec_buf_.tmp_gdn_rec_bf16[0];
        const uint32_t tmp_d3        = zwrite_c1 ? dec_v2_c1->max_slots : 1u;
        const uint32_t force_rep_bit = use_v7_zw_c1 ? 2u : 0u;

        auto emit_c1 = [this, dec_v2_c1, T_verified, gdn_cmt_isa, tmp_conv_addr, tmp_rec_addr, tmp_d3, force_rep_bit](
                           DirectPlan& pl, int free_sob) {
            SobBook sb;
            sb.cur = free_sob;
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const auto& pw = resident_.weights.layers[PLE_LAYER].ple;

            const int s_ple = sb.alloc();
            {
                const std::array<DirectTpcTensor, 12> ts_ple = {
                    t2d(spec_buf_.ver_ple_xin,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_k,              DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_v,              DType::BF16, H,      uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_ple_conv,          DType::BF16, HC_DIM, 9u, dec_v2_c1->max_slots),
                    t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                    t2d(spec_buf_.ver_ple_out,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t3d(spec_buf_.tmp_ple_conv,           DType::BF16, HC_DIM, 9u, 1u),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(T_verified), 2u};
                add_tpc_tr(pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_rep, 12u, 24u, -1, s_ple);
                const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(T_verified), 1u};
                add_tpc_tr(pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_cp,  9u,  24u, s_ple, -1);
            }
            for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                const int lid = (gi / 3) * 4 + (gi % 3);
                const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                const std::array<DirectTpcTensor, 13> ts_gc = {
                    t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                    t3d(tmp_conv_addr,                    DType::BF16, GDN_QKV_DIM, conv_rows, tmp_d3),
                    t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM, 4u),
                    t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                    t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                    t4d(dec_v2_c1->all_gdn_rec_bf16,      DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2_c1->max_slots),
                    t4d(tmp_rec_addr,                     DType::BF16, GDN_D, GDN_D, rec_heads, tmp_d3),
                    t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, uint32_t(T_verified)),
                    t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const uint32_t rot_off = uint32_t((gi % 3) * 8);
                const std::array<uint32_t, 5> srfs_gc = {
                    uint32_t(T_verified), (qkvz_fp8 ? 1u : 0u) | force_rep_bit, uint32_t(gi), rot_off, 1u
                };
                add_tpc_tr(pl, sb, gdn_cmt_isa, ts_gc, srfs_gc, 24u, 24u, -1, -1);
            }
        };

        const uint64_t c1_mode_tag = use_v7_zw_c1 ? 5ull : (use_v6_wy_c1 ? 2ull : 1ull);
        const uint64_t c1_cmt_key = (c1_mode_tag << 32) | uint64_t(T_verified);
        const uint64_t c1_sync_key = (3ull << 60) | c1_cmt_key;
        auto flush_c1 = [this, c1_sync_key, emit_c1]() {
            auto it = rollback_chains_.find(c1_sync_key);
            if (it == rollback_chains_.end()) {
                CachedDecodeChain rc;
                auto pl = std::make_unique<DirectPlan>(*rt_);
                emit_c1(*pl, 0);
                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
                it = rollback_chains_.emplace(c1_sync_key, std::move(rc)).first;
            }
            (void)it->second.plans[0]->run();
        };
        dflash2_->attach_deferred_commit(c1_cmt_key, /*commit_B=*/1u, std::move(emit_c1), std::move(flush_c1));

        if (accepted_count == T_verified) {
            slot.ple_ctx.commit();
        } else {
            slot.ple_ctx.rollback();
            std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
            ple_host_->compute_ngram_ids(slot.pending_tokens.data(), accepted_count,
                                         slot.ple_ctx.ctx.data(), dummy_ids.data(), slot.ple_ctx.ctx.data());
            slot.ple_ctx.commit();
        }
    } else if (can_overlap_mtp_c1) {
        // Bit-Exact C=1 Deferred Commit for MTP: ZERO GPU/PCIe work here!
        // `mtp_prefill_and_draft()` packs (slot_id, accepted_count) into its single upload_batch_sync
        // and overlaps PLE + 30x bit-exact `v4_gdn_commit_batch_bf16` (6 layers/step) behind MTP's 5 FP8 LM-head MMEs!
        const uint64_t c1_sync_key = (3ull << 60) | (7ull << 32) | uint64_t(T_verified);
        auto flush_mtp_c1 = [this, dec_v2_c1, slot_id, accepted_count, T_verified, c1_sync_key]() {
            std::array<int32_t, 16> sids_u{}, accs_u{};
            sids_u[0] = int32_t(slot_id);
            accs_u[0] = int32_t(accepted_count);
            const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                {sids_u.data(), dec_sram_.mtp_pos_slots + 1536ull, 64ull},
                {accs_u.data(), dec_sram_.mtp_pos_slots + 1792ull, 64ull},
            }};
            rt_->upload_batch_sync(ups);
            auto it = rollback_chains_.find(c1_sync_key);
            if (it == rollback_chains_.end()) {
                CachedDecodeChain rc;
                auto pl = std::make_unique<DirectPlan>(*rt_);
                SobBook sb;
                const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
                const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
                const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
                const int s_ple = sb.alloc();
                {
                    const std::array<DirectTpcTensor, 12> ts_ple = {
                        t2d(spec_buf_.ver_ple_xin,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ple_k,              DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ple_v,              DType::BF16, H,      uint32_t(T_verified)),
                        t3d(dec_v2_c1->all_ple_conv,          DType::BF16, HC_DIM, 9u, dec_v2_c1->max_slots),
                        t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                        t2d(spec_buf_.ver_ple_out,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t3d(spec_buf_.tmp_ple_conv,           DType::BF16, HC_DIM, 9u, 1u),
                        t1d(dec_sram_.mtp_pos_slots + 1536ull, DType::I32, 16u),
                        t1d(dec_sram_.mtp_pos_slots + 1792ull, DType::I32, 16u),
                    };
                    const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(T_verified), 2u};
                    add_tpc_tr(*pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_rep, 12u, 24u, -1, s_ple);
                    const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(T_verified), 1u};
                    add_tpc_tr(*pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_cp,  9u,  24u, s_ple, -1);
                }
                for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                    const int lid = (gi / 3) * 4 + (gi % 3);
                    const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                    const std::array<DirectTpcTensor, 13> ts_gc = {
                        t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, uint32_t(T_verified)),
                        t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                        t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                        t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM, 4u),
                        t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                        t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                        t4d(dec_v2_c1->all_gdn_rec_bf16,      DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2_c1->max_slots),
                        t4d(dec_v2_c1->all_gdn_rec_bf16,      DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2_c1->max_slots),
                        t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, uint32_t(T_verified)),
                        t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                        t1d(dec_sram_.mtp_pos_slots + 1536ull, DType::I32, 16u),
                        t1d(dec_sram_.mtp_pos_slots + 1792ull, DType::I32, 16u),
                    };
                    const uint32_t rot_off = uint32_t((gi % 3) * 8);
                    const std::array<uint32_t, 5> srfs_gc = {
                        uint32_t(T_verified), (qkvz_fp8 ? 1u : 0u) | 2u, uint32_t(gi), rot_off, 1u
                    };
                    add_tpc_tr(*pl, sb, dec_v2_c1->v4_gdn_commit_batch_bf16, ts_gc, srfs_gc, 24u, 24u, -1, -1);
                }
                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
                it = rollback_chains_.emplace(c1_sync_key, std::move(rc)).first;
            }
            (void)it->second.plans[0]->run();
        };
        pending_mtp_commit_.active         = true;
        pending_mtp_commit_.slot_id        = slot_id;
        pending_mtp_commit_.accepted_count = accepted_count;
        pending_mtp_commit_.T_verified     = T_verified;
        pending_mtp_commit_.flush_fn       = std::move(flush_mtp_c1);

        if (accepted_count == T_verified) {
            slot.ple_ctx.commit();
        } else {
            slot.ple_ctx.rollback();
            std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
            ple_host_->compute_ngram_ids(slot.pending_tokens.data(), accepted_count,
                                         slot.ple_ctx.ctx.data(), dummy_ids.data(), slot.ple_ctx.ctx.data());
            slot.ple_ctx.commit();
        }
    } else if (use_v7_zw_c1 || use_v6_wy_c1) {
        // Decode V7 / V6: Unified 1-Plan 24-TPC Rotating-Core Commit (handles BOTH a == T_verified AND 1 <= a < T_verified!)
        std::array<int32_t, 16> sids_u{}, accs_u{};
        sids_u[0] = int32_t(slot_id);
        accs_u[0] = int32_t(accepted_count);
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {sids_u.data(), dec_sram_.mtp_pos_slots,          64ull},
            {accs_u.data(), dec_sram_.mtp_pos_slots + 256ull, 64ull},
        }};
        rt_->upload_batch_sync(ups);

        const uint64_t wy_key = ((use_v7_zw_c1 ? 5ull : 1ull) << 60) | uint64_t(T_verified);
        auto it = rollback_chains_.find(wy_key);
        if (it == rollback_chains_.end()) {
            CachedDecodeChain rc;
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const auto& pw = resident_.weights.layers[PLE_LAYER].ple;

            const int s_ple = sb.alloc();
            {
                const std::array<DirectTpcTensor, 12> ts_ple = {
                    t2d(spec_buf_.ver_ple_xin,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_k,              DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ple_v,              DType::BF16, H,      uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_ple_conv,          DType::BF16, HC_DIM, 9u, dec_v2_c1->max_slots),
                    t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                    t2d(spec_buf_.ver_ple_out,            DType::BF16, HC_DIM, uint32_t(T_verified)),
                    t3d(spec_buf_.tmp_ple_conv,           DType::BF16, HC_DIM, 9u, 1u),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(T_verified), 2u};
                add_tpc_tr(*pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_rep, 12u, 24u, -1, s_ple);
                const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(T_verified), 1u};
                add_tpc_tr(*pl, sb, dec_v2_c1->v3_ple_batch, ts_ple, srfs_cp,  9u,  24u, s_ple, -1);
            }
            const uint64_t c1_cmt_isa = use_v7_zw_c1
                ? dec_v2_c1->v4_gdn_commit_batch_bf16
                : dec_v2_c1->v5_gdn_commit_batch_wy;
            const uint32_t force_rep_bit = use_v7_zw_c1 ? 2u : 0u;
            for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                const int lid = (gi / 3) * 4 + (gi % 3);
                const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                const std::array<DirectTpcTensor, 13> ts_gc = {
                    t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, uint32_t(T_verified)),
                    t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, uint32_t(T_verified)),
                    t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                    t3d(dec_v2_c1->all_gdn_conv,          DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2_c1->max_slots),
                    t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM, 4u),
                    t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                    t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                    t4d(dec_v2_c1->all_gdn_rec_bf16,      DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2_c1->max_slots),
                    t4d(dec_v2_c1->all_gdn_rec_bf16,      DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2_c1->max_slots),
                    t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, uint32_t(T_verified)),
                    t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const uint32_t rot_off = uint32_t((gi % 3) * 8);
                const std::array<uint32_t, 5> srfs_gc = {
                    uint32_t(T_verified), (qkvz_fp8 ? 1u : 0u) | force_rep_bit, uint32_t(gi), rot_off, 1u /*B=1*/
                };
                add_tpc_tr(*pl, sb, c1_cmt_isa, ts_gc, srfs_gc, 24u, 24u, -1, -1);
            }
            pl->prepare();
            rc.ptrs.push_back(pl.get());
            rc.plans.push_back(std::move(pl));
            it = rollback_chains_.emplace(wy_key, std::move(rc)).first;
        }
        (void)it->second.plans[0]->run();
        if (accepted_count == T_verified) {
            slot.ple_ctx.commit();
        } else {
            slot.ple_ctx.rollback();
            std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
            ple_host_->compute_ngram_ids(slot.pending_tokens.data(), accepted_count,
                                         slot.ple_ctx.ctx.data(), dummy_ids.data(), slot.ple_ctx.ctx.data());
            slot.ple_ctx.commit();
        }
    } else if (accepted_count == T_verified && !use_v6_zwrite_c1) {
        // FAST PATH (100% acceptance): copy verified shadow GDN/PLE states -> slot committed buffers!
        // With Phase 6C contiguous GDN buffers + 24-TPC pure HBM copy (`opt_dec_gdn_commit_bf16` mode=1),
        // all 30 GDN states + 30 conv states + PLE conv copy at ~2.0+ TB/s in ~35-65 us (vs 560-1060 us PDMA!).
        if (fast_decode_6c_active_ && kb_.opt_dec_gdn_commit_bf16 != 0ull) {
            const uint64_t cp_key = 2ull | (gdn_bf16_active_ ? 1ull : 0ull);
            auto it = rollback_chains_.find(cp_key);
            if (it == rollback_chains_.end()) {
                CachedDecodeChain rc;
                rc.patched_slot = slot.slot_id;
                rc.patched_buddy_unit = slot.buddy_unit;
                rc.patched_kv_cap = slot.kv_cap;
                auto pl = std::make_unique<DirectPlan>(*rt_);
                SobBook sb;
                const std::array<uint32_t, 2> srf_cp = {0u, 1u /*pure 24-TPC HBM copy*/};
                // 1. All 30 contiguous GDN recurrent states (30 MiB BF16 = 1920x8192 BF16, or 60 MiB FP32 = 3840x8192 BF16)
                {
                    const uint32_t rec_rows = gdn_bf16_active_ ? 1920u : 3840u;
                    const uint64_t src_rec  = gdn_bf16_active_ ? spec_buf_.tmp_gdn_rec_bf16[0] : spec_buf_.tmp_gdn_rec[0];
                    const uint64_t dst_rec  = gdn_bf16_active_ ? slot.gdn_rec_bf16[0]          : slot.gdn_rec[0];
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(src_rec,           DType::BF16, 8192u, rec_rows),
                        t2d(dst_rec,           DType::BF16, 8192u, rec_rows),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,   1u),
                    };
                    const std::array<int, 3> tags = {-1, stag_gdn_rec(0), -1};
                    add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, rec_rows, 24u, -1, -1, tags);
                    record_slot_patch(&rc.slot_patches, 0u, stag_gdn_rec(0),
                                      gdn_bf16_active_ ? SlotPatchKind::GdnRecBf16 : SlotPatchKind::GdnRecF32, 0);
                }
                // 2. All 30 contiguous GDN conv states (30 * 3 * 8192 * 2B = 1,474,560B = 90x8192 BF16 exact!)
                {
                    const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;  // 90 rows x 8192 BF16
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(spec_buf_.tmp_gdn_conv[0], DType::BF16, GDN_QKV_DIM, conv_rows),
                        t2d(slot.gdn_conv[0],          DType::BF16, GDN_QKV_DIM, conv_rows),
                        t2d(dec_sram_.dummy_s,         DType::F32,  64u,         1u),
                    };
                    const std::array<int, 3> tags = {-1, stag_gdn_conv(0), -1};
                    add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, conv_rows, 24u, -1, -1, tags);
                    record_slot_patch(&rc.slot_patches, 0u, stag_gdn_conv(0), SlotPatchKind::GdnConv, 0);
                }
                // 3. PLE conv state (9 x 8192 BF16 = 144 KiB)
                {
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s,      DType::F32,  64u,    1u),
                    };
                    const std::array<int, 3> tags = {-1, stag_ple_conv(), -1};
                    add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, 9u, 24u, -1, -1, tags);
                    record_slot_patch(&rc.slot_patches, 0u, stag_ple_conv(), SlotPatchKind::PleConv, 0);
                }
                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
                it = rollback_chains_.emplace(cp_key, std::move(rc)).first;
            }
            patch_chain_for_slot(it->second, slot);
            (void)it->second.plans[0]->run();
        } else {
            std::vector<DirectRuntime::CopySpan> ops;
            ops.reserve(Qwen4Dims::NUM_GDN_LAYERS * 2 + 1);
            for (size_t g = 0; g < Qwen4Dims::NUM_GDN_LAYERS; ++g) {
                ops.push_back({spec_buf_.tmp_gdn_conv[g], slot.gdn_conv[g], 3ull * GDN_QKV_DIM * 2ull});
                if (gdn_bf16_active_) {
                    ops.push_back({spec_buf_.tmp_gdn_rec_bf16[g], slot.gdn_rec_bf16[g], uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull});
                } else {
                    ops.push_back({spec_buf_.tmp_gdn_rec[g], slot.gdn_rec[g], uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull});
                }
            }
            ops.push_back({spec_buf_.tmp_ple_conv, slot.ple_conv, 9ull * HC_DIM * 2ull});
            rt_->copy_batch_sync(ops);
        }
        slot.ple_ctx.commit();
    } else {
        // EXACT PARTIAL-ACCEPTANCE ROLLBACK+COMMIT (`1 <= a < T_verified`):
        //   - Phase 6C Ultra-Fast 1-Plan Kernel-Batched State-Only Commit:
        //       * Packs PLE + on-device ple_conv copy + ALL 30 GDN layers into ONE SINGLE DirectPlan!
        //       * With `opt_dec_gdn_commit_bf16` (mode=0), skips ALL q/o/z/norm/sigmoid/gated_out work and
        //         dispatches all 32 value heads across all 24 TPCs (2x faster scan, ZERO gout SRAM needed ->
        //         1 single batch of 30 for a <= 3, or 2 batches of 15 for a = 4..7)!
        const uint32_t a = uint32_t(accepted_count);
        const auto* dec_v2_rb = get_decode_v2(rt_.get());
        const bool use_v2_conv_commit = fast_decode_6c_active_ && gdn_bf16_active_ &&
                                        dec_v2_rb != nullptr && dec_v2_rb->active &&
                                        dec_v2_rb->use_v2_gdn_fused &&
                                        dec_v2_rb->gdn_conv_commit_bf16 != 0ull && a <= 8u;
        const uint64_t rb_key = (use_v2_conv_commit ? 0ull : (uint64_t(slot_id) << 10)) | (uint64_t(a) << 3) |
                                (use_v2_conv_commit ? 4ull : 0ull) |
                                (fast_decode_6c_active_ ? 2ull : 0ull) | (gdn_bf16_active_ ? 1ull : 0ull);
        auto it = rollback_chains_.find(rb_key);
        if (it == rollback_chains_.end()) {
            CachedDecodeChain rc;
            rc.patched_slot = slot.slot_id;
            rc.patched_buddy_unit = slot.buddy_unit;
            rc.patched_kv_cap = slot.kv_cap;
            if (use_v2_conv_commit) {
                // Stage 2 P6b: Single unbarriered 1-Plan 24-TPC Rotating-Core Fused Conv+Commit (ALL 30 layers + PLE)!
                // ZERO qkvgb SRAM, ZERO barriers between GDN layers, 40.0 heads/core exact balance, BIT-EXACT to scan!
                auto pl = std::make_unique<DirectPlan>(*rt_);
                SobBook sb;

                const int s_ple = sb.alloc();
                const int ptag = stag_ple_conv();
                {
                    const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
                    const std::array<DirectTpcTensor, 10> ts_ple = {
                        t2d(spec_buf_.ver_ple_xin,  DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.ver_ple_k,    DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.ver_ple_v,    DType::BF16, H,      a),
                        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                        t1d(pw.norm_key.addr,       DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,     DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,      DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,         DType::BF16, HC_DIM, 4u),
                        t2d(spec_buf_.ver_ple_out,  DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                    };
                    const std::array<int, 10> ple_tags = {-1, -1, -1, ptag, -1, -1, -1, -1, -1, -1};
                    const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), a};
                    add_tpc_tr(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u, -1, s_ple, ple_tags);
                }
                if (kb_.opt_dec_gdn_commit_bf16 != 0ull) {
                    const std::array<DirectTpcTensor, 3> ts_cp = {
                        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s,      DType::F32,  64u,    1u),
                    };
                    const std::array<int, 3> cp_tags = {-1, ptag, -1};
                    const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                    add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp, 9u, 24u, s_ple, -1, cp_tags);
                } else {
                    const std::array<DirectTpcTensor, 6> ts_cp = {
                        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                        t1d(dec_sram_.dummy_s,      DType::F32,  HC_DIM),
                        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_f8,     DType::F8,   HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                    };
                    const std::array<int, 6> cp_tags = {-1, -1, -1, ptag, -1, -1};
                    const std::array<uint32_t, 1> srf_cp = {2u};
                    add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_cp, srf_cp, 9u, 24u, s_ple, -1, cp_tags);
                }
                record_slot_patch(&rc.slot_patches, 0u, ptag, SlotPatchKind::PleConv, 0);

                for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                    const int lid = (gi / 3) * 4 + (gi % 3);
                    const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                    const int ctag = stag_gdn_conv(gi);
                    const int rtag_g = stag_gdn_rec(gi);
                    const std::array<DirectTpcTensor, 11> ts_gc = {
                        t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                        t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, a),
                        t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                        t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                        t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM,  4u),
                        t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                        t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                        t3d(slot.gdn_rec_bf16[size_t(gi)],    DType::BF16, GDN_D, GDN_D, GDN_HV),
                        t3d(slot.gdn_rec_bf16[size_t(gi)],    DType::BF16, GDN_D, GDN_D, GDN_HV),
                        t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                        t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    };
                    const std::array<int, 11> gc_tags = {-1, -1, ctag, ctag, -1, -1, -1, rtag_g, rtag_g, -1, -1};
                    const std::array<uint32_t, 3> srfs_gc = {a, qkvz_fp8 ? 1u : 0u, uint32_t((gi % 3) * 8)};
                    add_tpc_tr(*pl, sb, dec_v2_rb->gdn_conv_commit_bf16, ts_gc, srfs_gc, 24u, 24u, -1, -1, gc_tags);
                    record_slot_patch(&rc.slot_patches, 0u, ctag,   SlotPatchKind::GdnConv,    gi);
                    record_slot_patch(&rc.slot_patches, 0u, rtag_g, SlotPatchKind::GdnRecBf16, gi);
                }

                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
            } else if (fast_decode_6c_active_) {
                auto pl = std::make_unique<DirectPlan>(*rt_);
                SobBook sb;

                const bool use_state_only = gdn_bf16_active_ && (kb_.opt_dec_gdn_commit_bf16 != 0ull);
                const int kBatch = use_state_only ? ((a <= 3u) ? 30 : 15) : 10;
                const uint64_t qkvgb_stride = align_up(uint64_t(a) * 65ull * GDN_D * 4ull, 256ull);
                const uint64_t gout_stride  = align_up(uint64_t(a) * GDN_Z_DIM * 2ull, 256ull);
                const uint64_t qkvgb_base   = dec_sram_.logits_raw;
                const uint64_t gout_base    = qkvgb_base + uint64_t(kBatch) * qkvgb_stride;

                int prev_batch_s = -1;
                for (int g_beg = 0; g_beg < int(Qwen4Dims::NUM_GDN_LAYERS); g_beg += kBatch) {
                    const int g_end = std::min<int>(g_beg + kBatch, int(Qwen4Dims::NUM_GDN_LAYERS));
                    const bool is_first_batch = (g_beg == 0);
                    const bool is_last_batch  = (g_end == int(Qwen4Dims::NUM_GDN_LAYERS));
                    const int s_cv_b = sb.alloc();
                    const int s_sc_b = is_last_batch ? -1 : sb.alloc();

                    // Sub-batch A: kBatch x gdn_conv_dec (+ PLE decode in Batch 0, zero extra barrier!)
                    for (int gi = g_beg; gi < g_end; ++gi) {
                        const int bi  = gi - g_beg;
                        const int lid = (gi / 3) * 4 + (gi % 3);
                        const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                        const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                        const uint64_t qkvgb_i = qkvgb_base + uint64_t(bi) * qkvgb_stride;
                        const std::array<DirectTpcTensor, 10> conv_ts = {
                            t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                            t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, a),
                            t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                            t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                            t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM,  4u),
                            t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                            t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                            t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                            t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                            t3d(qkvgb_i,                          DType::F32,  GDN_D, 65u, a),
                        };
                        const std::array<uint32_t, 3> conv_srfs = {a, qkvz_fp8 ? 1u : 0u, 1u};
                        add_tpc_tr(*pl, sb, kb_.gdn_conv_dec, conv_ts, conv_srfs, 65u, 24u,
                                   (bi == 0) ? prev_batch_s : -1, s_cv_b);
                    }
                    if (is_first_batch) {
                        const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
                        const std::array<DirectTpcTensor, 10> ts_ple = {
                            t2d(spec_buf_.ver_ple_xin,  DType::BF16, HC_DIM, a),
                            t2d(spec_buf_.ver_ple_k,    DType::BF16, HC_DIM, a),
                            t2d(spec_buf_.ver_ple_v,    DType::BF16, H,      a),
                            t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                            t1d(pw.norm_key.addr,       DType::F32,  HC_DIM),
                            t1d(pw.norm_query.addr,     DType::F32,  HC_DIM),
                            t1d(pw.norm_conv.addr,      DType::F32,  HC_DIM),
                            t2d(pw.conv1d.addr,         DType::BF16, HC_DIM, 4u),
                            t2d(spec_buf_.ver_ple_out,  DType::BF16, HC_DIM, a),
                            t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                        };
                        const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), a};
                        add_tpc_tr(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u, -1, s_cv_b);
                    }

                    // Sub-batch B: kBatch x state-only GDN commit (+ PLE conv copy in Batch 0!)
                    for (int gi = g_beg; gi < g_end; ++gi) {
                        const int bi  = gi - g_beg;
                        const int lid = (gi / 3) * 4 + (gi % 3);
                        const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                        const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                        const uint64_t qkvgb_i = qkvgb_base + uint64_t(bi) * qkvgb_stride;
                        const int wait_s = (bi == 0) ? s_cv_b : -1;
                        if (use_state_only) {
                            const std::array<DirectTpcTensor, 3> c_ts = {
                                t3d(slot.gdn_rec_bf16[size_t(gi)], DType::BF16, GDN_D, GDN_D, GDN_HV),
                                t3d(slot.gdn_rec_bf16[size_t(gi)], DType::BF16, GDN_D, GDN_D, GDN_HV),
                                t3d(qkvgb_i,                       DType::F32,  GDN_D, 65u, a),
                            };
                            const std::array<uint32_t, 2> c_srfs = {a, 0u /*state-only commit*/};
                            add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, c_ts, c_srfs, GDN_HV, 24u, wait_s, s_sc_b);
                        } else if (gdn_bf16_active_) {
                            const uint64_t gout_i = gout_base + uint64_t(bi) * gout_stride;
                            const std::array<DirectTpcTensor, 9> scan_ts = {
                                t3d(slot.gdn_rec_bf16[size_t(gi)],    DType::BF16, GDN_D, GDN_D, GDN_HV),
                                t3d(slot.gdn_rec_bf16[size_t(gi)],    DType::BF16, GDN_D, GDN_D, GDN_HV),
                                t3d(qkvgb_i,                          DType::F32,  GDN_D, 65u, a),
                                t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                                t1d(gw.norm.addr,                     DType::F32,  GDN_D),
                                t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                                t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                                t2d(gout_i,                           DType::BF16, GDN_Z_DIM, a),
                                t2d(dec_sram_.gdn_normed_f8,          DType::F8,   GDN_Z_DIM, a),
                            };
                            const std::array<uint32_t, 5> scan_srfs = {f32_bits(kEps), a, qkvz_fp8 ? 1u : 0u, 3u, f32_bits(0.0f)};
                            add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_scan_bf16_q8, scan_ts, scan_srfs, 32u, 24u, wait_s, s_sc_b);
                        } else {
                            const uint64_t gout_i = gout_base + uint64_t(bi) * gout_stride;
                            const std::array<DirectTpcTensor, 8> scan_ts = {
                                t3d(slot.gdn_rec[size_t(gi)],         DType::F32,  GDN_D, GDN_D, GDN_HV),
                                t3d(slot.gdn_rec[size_t(gi)],         DType::F32,  GDN_D, GDN_D, GDN_HV),
                                t3d(qkvgb_i,                          DType::F32,  GDN_D, 65u, a),
                                t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                                t1d(gw.norm.addr,                     DType::F32,  GDN_D),
                                t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                                t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                                t2d(gout_i,                           DType::BF16, GDN_Z_DIM, a),
                            };
                            const std::array<uint32_t, 4> scan_srfs = {f32_bits(kEps), a, qkvz_fp8 ? 1u : 0u, 1u};
                            add_tpc_tr(*pl, sb, kb_.gdn_scan_dec, scan_ts, scan_srfs, GDN_HV, 24u, wait_s, s_sc_b);
                        }
                    }
                    if (is_first_batch) {
                        if (kb_.opt_dec_gdn_commit_bf16 != 0ull) {
                            const std::array<DirectTpcTensor, 3> ts_cp = {
                                t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                                t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                                t2d(dec_sram_.dummy_s,      DType::F32,  64u,    1u),
                            };
                            const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                            add_tpc_tr(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp, 9u, 24u, -1, s_sc_b);
                        } else {
                            const std::array<DirectTpcTensor, 6> ts_cp = {
                                t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                                t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                                t1d(dec_sram_.dummy_s,      DType::F32,  HC_DIM),
                                t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                                t2d(dec_sram_.dummy_f8,     DType::F8,   HC_DIM, 9u),
                                t2d(dec_sram_.dummy_s,      DType::F32,  1u,     9u),
                            };
                            const std::array<uint32_t, 1> srf_cp = {2u};
                            add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_cp, srf_cp, 9u, 24u, -1, s_sc_b);
                        }
                    }
                    prev_batch_s = s_sc_b;
                }

                pl->prepare();
                rc.ptrs.push_back(pl.get());
                rc.plans.push_back(std::move(pl));
            } else {
                // Legacy fallback path when fast_decode_6c_active_ == false
                rc.plans.reserve(7);
                rc.ptrs.reserve(7);
                {
                    const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
                    auto p_ple = std::make_unique<DirectPlan>(*rt_);
                    const std::array<DirectTpcTensor, 10> ts_ple = {
                        t2d(spec_buf_.ver_ple_xin,  DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.ver_ple_k,    DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.ver_ple_v,    DType::BF16, H,      a),
                        t2d(slot.ple_conv,          DType::BF16, HC_DIM, 9u),
                        t1d(pw.norm_key.addr,       DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,     DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,      DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,         DType::BF16, HC_DIM, 4u),
                        t2d(spec_buf_.ver_ple_out,  DType::BF16, HC_DIM, a),
                        t2d(spec_buf_.tmp_ple_conv, DType::BF16, HC_DIM, 9u),
                    };
                    const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), a};
                    p_ple->add_tpc(kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u);
                    p_ple->prepare();
                    rc.ptrs.push_back(p_ple.get());
                    rc.plans.push_back(std::move(p_ple));
                }
                constexpr int kLayersPerPlan = 5;
                for (int g_start = 0; g_start < int(Qwen4Dims::NUM_GDN_LAYERS); g_start += kLayersPerPlan) {
                    auto p_g = std::make_unique<DirectPlan>(*rt_);
                    SobBook sb;
                    int prev_s = -1;
                    const int g_end = std::min<int>(g_start + kLayersPerPlan, int(Qwen4Dims::NUM_GDN_LAYERS));
                    for (int gi = g_start; gi < g_end; ++gi) {
                        const int lid = (gi / 3) * 4 + (gi % 3);
                        const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                        const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                        const uint32_t apply_scale = qkvz_fp8 ? 1u : 0u;
                        const int s_cv = sb.alloc();
                        const int s_sc = (gi + 1 == g_end) ? -1 : sb.alloc();
                        const std::array<DirectTpcTensor, 10> conv_ts = {
                            t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                            t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, a),
                            t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                            t2d(slot.gdn_conv[size_t(gi)],        DType::BF16, GDN_QKV_DIM,  3u),
                            t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM,  4u),
                            t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                            t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                            t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                            t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                            t3d(dec_sram_.qkvgb,                  DType::F32,  GDN_D, 65u, a),
                        };
                        const std::array<uint32_t, 3> conv_srfs = {a, apply_scale, 1u};
                        add_tpc_tr(*p_g, sb, kb_.gdn_conv_dec, conv_ts, conv_srfs, 65u, 24u, prev_s, s_cv);
                        const std::array<DirectTpcTensor, 8> scan_ts = {
                            t3d(slot.gdn_rec[size_t(gi)],         DType::F32,  GDN_D, GDN_D, GDN_HV),
                            t3d(slot.gdn_rec[size_t(gi)],         DType::F32,  GDN_D, GDN_D, GDN_HV),
                            t3d(dec_sram_.qkvgb,                  DType::F32,  GDN_D, 65u, a),
                            t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, a),
                            t1d(gw.norm.addr,                     DType::F32,  GDN_D),
                            t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, a),
                            t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                            t2d(spec_buf_.ver_gdn_out,            DType::BF16, GDN_Z_DIM, a),
                        };
                        const std::array<uint32_t, 4> scan_srfs = {f32_bits(kEps), a, apply_scale, 1u};
                        add_tpc_tr(*p_g, sb, kb_.gdn_scan_dec, scan_ts, scan_srfs, GDN_HV, 24u, s_cv, s_sc);
                        prev_s = s_sc;
                    }
                    p_g->prepare();
                    rc.ptrs.push_back(p_g.get());
                    rc.plans.push_back(std::move(p_g));
                }
            }
            it = rollback_chains_.emplace(rb_key, std::move(rc)).first;
        }

        if (fast_decode_6c_active_) {
            patch_chain_for_slot(it->second, slot);
            (void)it->second.plans[0]->run();
        } else {
            (void)rt_->run_chain(it->second.ptrs);
            rt_->copy_sync(spec_buf_.tmp_ple_conv, slot.ple_conv, 9ull * HC_DIM * 2ull);
        }

        // Exact Host PLE 2-token context rollback + advance on the `a` accepted tokens!
        slot.ple_ctx.rollback();
        std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
        ple_host_->compute_ngram_ids(slot.pending_tokens.data(), accepted_count,
                                     slot.ple_ctx.ctx.data(), dummy_ids.data(), slot.ple_ctx.ctx.data());
        slot.ple_ctx.commit();
    }

    // QSA KV rollback is O(1): simply advance `slot.pos += accepted_count`!
    slot.pos += uint32_t(accepted_count);
    if (gdn_bf16_active_) slot.gdn_bf16_synced_pos = slot.pos;
    record_decode_slot_pos(dec_v2_c1, slot_id, slot.pos);
    slot.has_pending_spec = false;
    slot.pending_T        = 0;
    slot.pending_tokens.clear();
    return now_us() - t0;
}


// =============================================================================
// MTP (`mtp.layers.0`, grouped = 1, FP8 or BF16 lm_head)
// =============================================================================

void Qwen4ModelEngine::run_mtp_chunk(Qwen4SlotState& slot,
                                     const int32_t* shifted_tokens,
                                     uint32_t T,
                                     uint32_t pos0,
                                     uint64_t d_hid_addr,
                                     bool gpu_embed_t1,
                                     bool run_lm_head_last,
                                     int32_t* out_last_tok,
                                     float* out_last_logit) {
    const auto& mw  = resident_.weights;
    const auto& mtp = mw.mtp;
    const auto& lw  = mtp.layer;
    const auto& qw  = lw.qsa;
    const auto& mo  = lw.moe;

    const uint32_t idx_tiles = idx_tiles_for_pos(pos0 + T - 1u, 4096u);
    uint32_t R_mme = decode_mme_bucket(T);
    if (R_mme == 6u && (idx_tiles & 0x7FFFu) > 8u) {
        auto* oi_r6 = get_opt_idx_decode(rt_.get());
        if (!(oi_r6 && oi_r6->available && oi_r6->mme_idx.has("idx_score_bf16_R6_W16384"))) R_mme = 8u;
    }
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint32_t S = R_mme * MOE_TOPK;

    const bool qkv_fp8  = use_fp8_core_ && qw.qkv.has_fp8();
    const bool sh13_fp8 = use_fp8_core_ && mo.sh_w13.has_fp8();
    const bool lm_fp8   = cfg_.mtp_fp8_lm_head && mw.lm_head.has_fp8();

    // Upload positions (and tokens / host-gathered embeddings if not gpu_embed_t1)
    std::array<int32_t, 16> pad_pos{};
    for (uint32_t i = 0; i < R_mme; ++i) {
        pad_pos[i] = (i < T) ? int32_t(pos0 + i) : -1;
    }

    if (gpu_embed_t1) {
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {shifted_tokens, dec_sram_.tok_ids_in, 4ull},
            {pad_pos.data(), dec_sram_.positions,  4ull},
        }};
        rt_->upload_batch_sync(ups);
        if (d_hid_addr != dec_sram_.mtp_h_in) {
            rt_->copy_sync(d_hid_addr, dec_sram_.mtp_h_in, uint64_t(HC_DIM) * 2ull);
        }
    } else {
        const auto* emb_base = static_cast<const uint16_t*>(full_loader_->host_ptr("embed_tokens.bf16"));
        std::vector<uint16_t> h_emb(size_t(R_mme) * H, 0u);
        for (uint32_t i = 0; i < R_mme; ++i) {
            const int32_t tid = (i < T) ? shifted_tokens[i] : shifted_tokens[T - 1u];
            std::memcpy(h_emb.data() + size_t(i) * H, emb_base + size_t(tid) * H, H * sizeof(uint16_t));
        }
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {h_emb.data(),   dec_sram_.mtp_e_init, uint64_t(R_mme) * H * 2ull},
            {pad_pos.data(), dec_sram_.positions,  uint64_t(R_mme) * 4ull},
        }};
        rt_->upload_batch_sync(ups);
        rt_->copy_sync(d_hid_addr, dec_sram_.mtp_h_in, uint64_t(T) * HC_DIM * 2ull);
    }

    // Fast cached path for T=1 autoregressive MTP step (zero plan rebuild overhead!)
    const bool use_cache = gpu_embed_t1 && T == 1u && run_lm_head_last;
    const uint64_t cache_key = (uint64_t(slot.slot_id) << 16) | (uint64_t(idx_tiles) << 1) | (lm_fp8 ? 1ull : 0ull);
    DirectPlan* pl_ptr = nullptr;
    std::unique_ptr<DirectPlan> transient_pl;

    if (use_cache) {
        if (auto it = mtp_t1_plans_.find(cache_key); it != mtp_t1_plans_.end()) {
            pl_ptr = it->second.get();
        }
    }

    if (pl_ptr == nullptr) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;
        int prev_s = -1;

        if (gpu_embed_t1) {
            const int s_emb = sb.alloc();
            const std::array<DirectTpcTensor, 3> ts_emb = {
                t1d(dec_sram_.tok_ids_in,  DType::I32,  1u),
                t2d(mw.embed_tokens.addr,  DType::BF16, H, V),
                t2d(dec_sram_.mtp_e_init,  DType::BF16, HC_DIM, 1u),
            };
            const std::array<uint32_t, 2> srf_emb = {1u, 16u};
            add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, 16u, 24u, -1, s_emb);
            prev_s = s_emb;
        }

        // 1. MTP pre_norm (grouped = 1) -> fc_emb + fc_hid -> add_bcast -> x_res_a
        const int s_pn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts_pn = {
                t2d(dec_sram_.mtp_e_init,     DType::BF16, H,      R_mme),
                t2d(dec_sram_.mtp_h_in,       DType::BF16, HC_DIM, R_mme),
                t1d(mtp.pre_fc_norm_emb.addr, DType::F32,  H),
                t1d(mtp.pre_fc_norm_hid.addr, DType::F32,  HC_DIM),
                t2d(dec_sram_.mtp_e_norm,     DType::BF16, H,      R_mme),
                t2d(dec_sram_.mtp_h_norm,     DType::BF16, HC_DIM, R_mme),
            };
            const std::array<uint32_t, 3> srf_pn = {1u /*grouped=1*/, f32_bits(kEps), 24u};
            add_tpc_tr(*pl, sb, kb_.mtp_pre_norm, ts_pn, srf_pn, 24u, 24u, prev_s, s_pn);
        }
        const int s_fc = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_bf16" + rtag),    dec_sram_.mtp_e_norm, mtp.fc_emb.addr, dec_sram_.mtp_e_proj, s_pn, s_fc);
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_4x_bf16" + rtag), dec_sram_.mtp_h_norm, mtp.fc_hid.addr, dec_sram_.mtp_h_proj, -1,   s_fc);
        const int s_ab = sb.alloc();
        {
            const std::array<DirectTpcTensor, 3> ts_ab = {
                t2d(dec_sram_.mtp_e_proj, DType::BF16, H,      R_mme),
                t2d(dec_sram_.mtp_h_proj, DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
            };
            const std::array<uint32_t, 1> srf_ab = {24u};
            add_tpc_tr(*pl, sb, kb_.mtp_add_bcast, ts_ab, srf_ab, 24u, 24u, s_fc, s_ab);
        }

        // 2. mtp.L0 attn_hc
        const int s_hc1_n = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> ts = {
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
                t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
                t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
                t2d(lw.attn_hc.inj.addr,  DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
                t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0au};
            add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_ab, s_hc1_n);
        }
        const int s_hc1_dn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.attn_hc.down.bf16.addr,
                   dec_sram_.z_low, s_hc1_n, s_hc1_dn);
        const int s_hc1_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
                t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc1_dn, s_hc1_si);
        }
        const int s_hc1_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.attn_hc.up.bf16.addr,
                   dec_sram_.hc_up, s_hc1_si, s_hc1_up);
        const int s_hc1_mx = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(dec_sram_.hc_up,   DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,  DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s, DType::F32,  1u,     R_mme),
                t1d(dec_sram_.dummy_s, DType::F32,  HC_DIM),
                t2d(dec_sram_.u_bf16,  DType::BF16, H,      R_mme),
                t2d(dec_sram_.u_f8,    DType::F8,   H,      R_mme),
                t2d(dec_sram_.u_s,     DType::F32,  1u,     R_mme),
            };
            const std::array<uint32_t, 1> srfs = {qkv_fp8 ? 2u : 0u};
            add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc1_up, s_hc1_mx);
        }

        // 3. mtp.L0 QSA (with optional sparse indexer if pos > 2050!)
        const int s_qkv = sb.alloc();
        if (qkv_fp8) {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_f8" + rtag), dec_sram_.u_f8, qw.qkv.w.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
        } else {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_bf16" + rtag), dec_sram_.u_bf16, qw.qkv.bf16.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
        }
        add_mme_tr(*pl, sb, mme_.get("qsa_idx_qk_bf16" + rtag), dec_sram_.u_bf16, qw.idx_qk.addr, dec_sram_.idx_qk, -1, s_qkv);

        const uint32_t mtp_kv_cap = cfg_.kv_cap;
        const uint32_t mtp_comp_cap = mtp_kv_cap / QSA_IDX_RATIO;
        const uint64_t mtp_comp_align = (mtp_comp_cap > 8192u) ? 16384ull : ((mtp_comp_cap > 4096u) ? 8192ull : 4096ull);
        const uint32_t mtp_comp_cap_alloc = static_cast<uint32_t>(align_up(mtp_comp_cap, mtp_comp_align));

        const int s_pre = sb.alloc();
        {
            const std::array<DirectTpcTensor, 16> ts_pre = {
                t2d(dec_sram_.qkvg,      DType::BF16, QSA_QKV_G_DIM, R_mme),
                t1d(qw.q_norm.addr,      DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,      DType::F32,  QSA_D),
                t2d(d_rope_.addr(),      DType::F32,  QSA_ROPE_DIM,  cfg_.kv_cap),
                t1d(dec_sram_.positions, DType::I32,  R_mme),
                t4d(dec_sram_.q_grp,     DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
                t3d(slot.mtp_k,          kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t3d(slot.mtp_v,          kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t2d(dec_sram_.idx_qk,    DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, R_mme),
                t1d(qw.idx_q_norm.addr,  DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr,  DType::F32,  QSA_IDX_D),
                t3d(dec_sram_.idx_q,     DType::BF16, QSA_IDX_D, QSA_IDX_HQ, R_mme),
                t2d(slot.mtp_raw_k,      DType::BF16, QSA_IDX_D, mtp_kv_cap),
                t2d(slot.mtp_comp_k,     DType::BF16, QSA_IDX_D, mtp_comp_cap),
                t2d(dec_sram_.u_s,       DType::F32,  1u, R_mme),
                t1d(qkv_fp8 ? qw.qkv.s.addr : dec_sram_.dummy_s, DType::F32, QSA_QKV_G_DIM),
            };
            const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
            add_tpc_tr(*pl, sb, kb_.qsa_pre, ts_pre, srf_pre, R_mme, 24u, s_qkv, s_pre);
        }

        const int s_pre_att = emit_decode_sparse_indexer(
            *pl, sb, s_pre, kb_, mme_, get_opt_idx_decode(rt_.get()),
            dec_sram_, slot.mtp_comp_k, mtp_comp_cap_alloc,
            dec_sram_.positions, T, R_mme, idx_tiles);

        const int s_att = sb.alloc();
        emit_decode_qsa_attn_bf16_or_q8(
            *pl, sb, s_pre_att, s_att, kb_, dec_sram_,
            slot.mtp_k, slot.mtp_v, mtp_kv_cap,
            dec_sram_.positions, T, R_mme, idx_tiles, /*use_fast_q8=*/false, /*qsa_o_f8=*/false,
            nullptr, nullptr, 16.0f, -1, -1, kv_dtype());
        const int s_qo = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("qsa_o_bf16" + rtag), dec_sram_.attn_gated, qw.o.bf16.addr,
                   dec_sram_.block_out, s_att, s_qo);

        // 4. mtp.L0 mlp_hc + MoE
        const int s_hc2_n = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> ts = {
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
                t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
                t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
                t2d(lw.mlp_hc.inj.addr,   DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_f8,   DType::F8,   HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,    DType::F32,  1u,     R_mme),
                t2d(dec_sram_.alpha,      DType::F32,  4u,     R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), 0x0bu};
            add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_qo, s_hc2_n);
        }
        const int s_hc2_dn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.mlp_hc.down.bf16.addr,
                   dec_sram_.z_low, s_hc2_n, s_hc2_dn);
        const int s_hc2_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
                t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(dec_sram_.dummy_s,  DType::F32,  1u,         R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R_mme, 24u, s_hc2_dn, s_hc2_si);
        }
        const int s_hc2_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.mlp_hc.up.bf16.addr,
                   dec_sram_.hc_up, s_hc2_si, s_hc2_up);
        const int s_hc2_mx = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(dec_sram_.hc_up,   DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,  DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s, DType::F32,  1u,     R_mme),
                t1d(dec_sram_.dummy_s, DType::F32,  HC_DIM),
                t2d(dec_sram_.u_bf16,  DType::BF16, H,      R_mme),
                t2d(dec_sram_.u_f8,    DType::F8,   H,      R_mme),
                t2d(dec_sram_.u_s,     DType::F32,  1u,     R_mme),
            };
            const std::array<uint32_t, 1> srfs = {2u};
            add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, R_mme, 24u, s_hc2_up, s_hc2_mx);
        }

        const int s_rt_mme = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mo.router.addr,
                   dec_sram_.router_logits, s_hc2_mx, s_rt_mme);
        if (sh13_fp8) {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mo.sh_w13.w.addr,
                       dec_sram_.sh_gu_raw, -1, s_rt_mme);
        } else {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mo.sh_w13.bf16.addr,
                       dec_sram_.sh_gu, -1, s_rt_mme);
        }
        int s_pre_rt = s_rt_mme;
        if (sh13_fp8) {
            const int s_ds = sb.alloc();
            const std::array<DirectTpcTensor, 6> ts_ds = {
                t2d(dec_sram_.sh_gu_raw,  DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.u_s,        DType::F32,  1u, R_mme),
                t1d(mo.sh_w13.s_int.addr, DType::F32,  Qwen4Dims::MOE_SH_2I),
                t2d(dec_sram_.sh_gu,      DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.dummy_f8,   DType::F8,   Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.dummy_s,    DType::F32,  1u, R_mme),
            };
            const std::array<uint32_t, 1> srf_ds = {3u};
            add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_ds, srf_ds, R_mme, 24u, s_rt_mme, s_ds);
            s_pre_rt = s_ds;
        }
        const int s_rt = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> ts_r = {
                t2d(dec_sram_.router_logits, DType::F32,  MOE_E, R_mme),
                t2d(dec_sram_.u_bf16,        DType::BF16, H,     R_mme),
                t1d(mo.sh_gate.addr,         DType::F32,  H),
                t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, R_mme),
                t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, R_mme),
                t2d(dec_sram_.slot_rank,     DType::I32,  MOE_TOPK, R_mme),
                t1d(dec_sram_.src_rows,      DType::I32,  S),
                t1d(dec_sram_.chunks,        DType::I32,  S + 1u),
                t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, R_mme),
            };
            const std::array<uint32_t, 2> srf_r = {1u, 24u};
            add_tpc_tr(*pl, sb, kb_.moe_route, ts_r, srf_r, 24u, 24u, s_pre_rt, s_rt);
        }
        const int s_g1  = sb.alloc();
        const int s_mrd = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mo.sh_w2.bf16.addr,
                   dec_sram_.sh_out, s_rt, s_mrd);
        {
            const std::array<DirectTpcTensor, 8> t_s1 = {
                t2d(dec_sram_.u_f8,     DType::F8,  H, R_mme),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t1d(dec_sram_.src_rows, DType::I32, S),
                t3d(mo.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(mo.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(dec_sram_.u_s,      DType::F32, 1u, R_mme),
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t2d(dec_sram_.h_s,      DType::F32, 64u, S),
            };
            const std::array<uint32_t, 1> srf_s1 = {24u};
            add_tpc_tr(*pl, sb, kb_.moe_gemv_w13_swiglu, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 7> t_s2 = {
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t1d(dec_sram_.src_rows, DType::I32, S),
                t3d(mo.w2_w.addr,       DType::F8,  H, MOE_I, MOE_E),
                t2d(mo.w2_s.addr,       DType::F32, H, MOE_E),
                t2d(dec_sram_.h_s,      DType::F32, 64u, S),
                t2d(dec_sram_.y_f32,    DType::F32, H, S),
            };
            const std::array<uint32_t, 3> srf_s2 = {24u, 2u, 1u};
            add_tpc_tr(*pl, sb, kb_.moe_gemv_fp8, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
        }
        const int s_cb = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t_s3 = {
                t2d(dec_sram_.y_f32,     DType::F32,  H, S),
                t2d(dec_sram_.slot_rank, DType::I32,  MOE_TOPK, R_mme),
                t2d(dec_sram_.topk_wts,  DType::F32,  MOE_TOPK, R_mme),
                t2d(dec_sram_.sh_out,    DType::BF16, H, R_mme),
                t2d(dec_sram_.block_out, DType::BF16, H, R_mme),
            };
            const std::array<uint32_t, 2> srf_s3 = {1u, 24u};
            add_tpc_tr(*pl, sb, kb_.moe_combine, t_s3, srf_s3, 24u, 24u, s_mrd, s_cb);
        }

        // 5. Fused mtp.L0 final combine + mtp.final_hc (writes mtp_multi_hidden straight into dec_sram_.mtp_h_in!)
        const uint64_t mh_out_addr = use_cache ? dec_sram_.mtp_h_in : dec_sram_.x_res_b;
        const int s_fn = run_lm_head_last ? sb.alloc() : -1;
        {
            const std::array<DirectTpcTensor, 10> ts = {
                t2d(dec_sram_.x_res_a,      DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.block_out,    DType::BF16, H,      R_mme),
                t2d(dec_sram_.alpha,        DType::F32,  4u,     R_mme),
                t1d(mtp.final_hc.norm.addr, DType::F32,  HC_DIM),
                t2d(dec_sram_.x_res_a,      DType::BF16, HC_DIM, 4u),
                t2d(mh_out_addr,            DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.x_norm,       DType::BF16, HC_DIM, R_mme),
                t2d(dec_sram_.dummy_f8,     DType::F8,   HC_DIM, R_mme),
                t2d(dec_sram_.dummy_s,      DType::F32,  1u,     R_mme),
                t2d(dec_sram_.alpha,        DType::F32,  4u,     R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), run_lm_head_last ? 3u : 1u};
            add_tpc_tr(*pl, sb, kb_.hc_combine_norm, ts, srfs, R_mme, 24u, s_cb, s_fn);
        }

        if (run_lm_head_last) {
            // Only need final_hc + lm_head on the LAST real row `T - 1` (save compute on chunk rows 0..T-2!)
            const uint64_t last_xnorm = dec_sram_.x_norm + uint64_t(T - 1u) * HC_DIM * 2ull;
            const int s_fdn = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16_R1"), last_xnorm, mtp.final_hc.down.bf16.addr,
                       dec_sram_.z_low, s_fn, s_fdn);
            const int s_fsi = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, 1u),
                    t2d(dec_sram_.dummy_s,  DType::F32,  1u,         1u),
                    t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                    t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, 1u),
                    t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, 1u),
                    t2d(dec_sram_.dummy_s,  DType::F32,  1u,         1u),
                };
                const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
                add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, 1u, 24u, s_fdn, s_fsi);
            }
            const int s_fup = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("hc_up_bf16_R1"), dec_sram_.z_low, mtp.final_hc.up.bf16.addr,
                       dec_sram_.hc_up, s_fsi, s_fup);
            const int s_fmx = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> ts = {
                    t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, 1u),
                    t2d(last_xnorm,            DType::BF16, HC_DIM, 1u),
                    t2d(dec_sram_.dummy_s,     DType::F32,  1u,     1u),
                    t1d(dec_sram_.dummy_s,     DType::F32,  HC_DIM),
                    t2d(dec_sram_.sample_bf16, DType::BF16, H,      1u),
                    t2d(dec_sram_.sample_f8,   DType::F8,   H,      1u),
                    t2d(dec_sram_.sample_s,    DType::F32,  1u,     1u),
                };
                const std::array<uint32_t, 1> srfs = {lm_fp8 ? 2u : 0u};
                add_tpc_tr(*pl, sb, kb_.hc_mix_quant, ts, srfs, 1u, 24u, s_fup, s_fmx);
            }

            const int s_lm = sb.alloc();
            if (lm_fp8) {
                add_mme_tr(*pl, sb, mme_.get("lm_head_full_f8_R1"), dec_sram_.sample_f8,
                           mw.lm_head.w.addr, dec_sram_.logits_raw, s_fmx, s_lm);
            } else {
                add_mme_tr(*pl, sb, mme_.get("lm_head_full_bf16_R1"), dec_sram_.sample_bf16,
                           mw.lm_head.bf16.addr, dec_sram_.logits_raw, s_fmx, s_lm);
            }

            const int s_a1 = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> ts_a1 = {
                    t2d(dec_sram_.logits_raw, DType::BF16, V, 1u),
                    t2d(dec_sram_.arg_pi,     DType::I32,  24u, 1u),
                    t2d(dec_sram_.sample_s,   DType::F32,  1u, 1u),
                    t1d(lm_fp8 ? mw.lm_head.s_int.addr : dec_sram_.dummy_s, DType::F32, V),
                    t2d(dec_sram_.arg_pv,     DType::F32,  24u, 1u),
                    t2d(dec_sram_.arg_pi,     DType::I32,  24u, 1u),
                    t2d(dec_sram_.arg_fv,     DType::F32,  1u, 1u),
                };
                const std::array<uint32_t, 4> srf_a1 = {0u, lm_fp8 ? 4u : 0u, 24u, 0u};
                add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a1, srf_a1, 24u, 24u, s_lm, s_a1);
            }
            {
                const std::array<DirectTpcTensor, 7> ts_a2 = {
                    t2d(dec_sram_.arg_pv,  DType::F32, 24u, 1u),
                    t2d(dec_sram_.arg_pi,  DType::I32, 24u, 1u),
                    t2d(dec_sram_.dummy_s, DType::F32, 1u, 1u),
                    t1d(dec_sram_.dummy_s, DType::F32, 24u),
                    t2d(dec_sram_.arg_fv,  DType::F32, 1u, 1u),
                    t2d(dec_sram_.arg_fi,  DType::I32, 1u, 1u),
                    t2d(dec_sram_.arg_fv,  DType::F32, 1u, 1u),
                };
                const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
                add_tpc_tr(*pl, sb, kb_.norm_scaled_argmax, ts_a2, srf_a2, 1u, 24u, s_a1, -1);
            }
        }

        pl->prepare();
        if (use_cache) {
            pl_ptr = pl.get();
            mtp_t1_plans_.emplace(cache_key, std::move(pl));
        } else {
            pl_ptr = pl.get();
            transient_pl = std::move(pl);
        }
    }

    (void)pl_ptr->run();

    if (run_lm_head_last) {
        int32_t tok = -1;
        float val = 0.0f;
        const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
            {dec_sram_.arg_fi, &tok, 4ull},
            {dec_sram_.arg_fv, &val, 4ull},
        }};
        rt_->download_batch_sync(dls);
        if (out_last_tok)   *out_last_tok   = tok;
        if (out_last_logit) *out_last_logit = val;
        if (!use_cache) {
            // Keep last row's mtp_multi_hidden ready in dec_sram_.mtp_h_in for autoregressive step 1..K-1!
            rt_->copy_sync(dec_sram_.x_res_b + uint64_t(T - 1u) * HC_DIM * 2ull,
                           dec_sram_.mtp_h_in, uint64_t(HC_DIM) * 2ull);
        }
    }
}

// Pipelined Vocab-Sliced FP8/BF16 LM-Head + Argmax for Fast C=1 and Batched MTP (`T_out <= 16`).
//   vocab_slices: 1 = 62,080 (127 MB FP8), 2 = 86,912 (62,080+24,832, 178 MB FP8, DEFAULT),
//                 3 = 124,160 (2x62,080, 254 MB FP8), 0 or >=4 = full 248,320 (4x62,080 ping-pong in SRAM!).
//   Fits 100% inside `dec_sram_.logits_raw` (3.789 MiB == 2 * 16 * 62080 * 2B) for ALL R_out <= 16!
static void emit_mtp_lm_head_argmax(
    DirectPlan& pl, SobBook& sb,
    const Qwen4ModelWeights& mw, const Qwen4KernelBank& kb, MmeCache& mme,
    const DecodeSramLayout& A,
    uint32_t T_out, uint32_t R_out, bool lm_fp8, int vocab_slices,
    uint64_t tok_out_addr, int wait_sob, int sig_final_sob,
    uint64_t aux_copy_src = 0ull, uint64_t aux_copy_dst = 0ull,
    const std::function<void(DirectPlan&, SobBook&, int, int)>& on_mme_overlap = {},
    uint64_t topk64_isa = 0ull, uint64_t topk64_out_bundle = 0ull,
    int tag_tk_out_v = -1, int tag_tk_out_i = -1, int tag_tk_out_s = -1)
{
    const std::string rtag     = "_R" + std::to_string(R_out);
    const std::string d62_name = (lm_fp8 ? "lm_head_t62080_f8" : "lm_head_t62080_bf16") + rtag;
    const std::string d24_name = (lm_fp8 ? "lm_head_t24832_f8" : "lm_head_t24832_bf16") + rtag;
    const uint64_t in_addr     = lm_fp8 ? A.sample_f8 : A.sample_bf16;
    const uint64_t w_base      = lm_fp8 ? mw.lm_head.w.addr : mw.lm_head.bf16.addr;
    const uint64_t w_eb        = lm_fp8 ? 1ull : 2ull;
    const uint32_t arg_fl      = lm_fp8 ? 4u : 0u;

    const bool can_tile = (R_out <= 16u) && mme.has(d62_name) && (vocab_slices != 2 || mme.has(d24_name));
    if (!can_tile) {
        const int s_lm = sb.alloc();
        if (lm_fp8) {
            add_mme_tr(pl, sb, mme.get("lm_head_full_f8" + rtag), A.sample_f8, mw.lm_head.w.addr, A.logits_raw, wait_sob, s_lm);
        } else {
            add_mme_tr(pl, sb, mme.get("lm_head_full_bf16" + rtag), A.sample_bf16, mw.lm_head.bf16.addr, A.logits_raw, wait_sob, s_lm);
        }
        if (aux_copy_src != 0ull && aux_copy_dst != 0ull) {
            const std::array<DirectTpcTensor, 6> ts_cp = {
                t2d(aux_copy_src, DType::BF16, HC_DIM, 1u),
                t2d(A.dummy_s,    DType::F32,  1u,     1u),
                t1d(A.dummy_s,    DType::F32,  HC_DIM),
                t2d(aux_copy_dst, DType::BF16, HC_DIM, 1u),
                t2d(A.dummy_f8,   DType::F8,   HC_DIM, 1u),
                t2d(A.dummy_s,    DType::F32,  1u,     1u),
            };
            const std::array<uint32_t, 1> srf_cp = {2u};
            add_tpc_tr(pl, sb, kb.norm_quant_f8, ts_cp, srf_cp, 1u, 24u, wait_sob, s_lm);
        }
        const uint32_t np = (T_out <= 8u) ? argmax_nparts_for_T(T_out) : 3u;
        const int s_a1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts_a1 = {
                t2d(A.logits_raw, DType::BF16, V, T_out),
                t2d(A.arg_pi,     DType::I32,  np, T_out),
                t2d(lm_fp8 ? A.sample_s : A.dummy_s, DType::F32, 64u, T_out),
                t1d(lm_fp8 ? mw.lm_head.s_int.addr : A.dummy_s, DType::F32, V),
                t2d(A.arg_pv,     DType::F32,  np, T_out),
                t2d(A.arg_pi,     DType::I32,  np, T_out),
                t2d(A.arg_fv,     DType::F32,  1u, T_out),
            };
            const std::array<uint32_t, 4> srf_a1 = {0u, arg_fl, np, 0u};
            add_tpc_tr(pl, sb, kb.norm_scaled_argmax, ts_a1, srf_a1, T_out * np, 24u, s_lm, s_a1);
            if (on_mme_overlap) on_mme_overlap(pl, sb, wait_sob, s_a1);
        }
        {
            const std::array<DirectTpcTensor, 7> ts_a2 = {
                t2d(A.arg_pv,     DType::F32, np, T_out),
                t2d(A.arg_pi,     DType::I32, np, T_out),
                t2d(A.dummy_s,    DType::F32, 1u, T_out),
                t1d(A.dummy_s,    DType::F32, np),
                t2d(A.arg_fv,     DType::F32, 1u, T_out),
                t2d(tok_out_addr, DType::I32, 1u, T_out),
                t2d(A.arg_fv,     DType::F32, 1u, T_out),
            };
            const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
            add_tpc_tr(pl, sb, kb.norm_scaled_argmax, ts_a2, srf_a2, T_out, 24u, s_a1, sig_final_sob);
        }
        return;
    }

    struct LmSliceSpec {
        uint32_t           v_off;
        uint32_t           v_len;
        const MmeTemplate* tmpl;
        uint32_t           n_parts;
        uint32_t           part_off;
    };
    const bool use_tk64 = (topk64_isa != 0ull && topk64_out_bundle != 0ull && T_out == 1u && R_out == 1u);
    const uint32_t p62 = use_tk64
                       ? ((vocab_slices == 1) ? 24u
                        : (vocab_slices == 2) ? 16u
                        : (vocab_slices == 3) ? 12u : 6u)
                       : ((T_out == 1u) ? 16u
                        : (T_out == 2u) ? 12u
                        : (T_out == 3u) ? 8u
                        : (T_out == 4u) ? 6u
                        : (T_out <= 6u) ? 4u
                        : (T_out <= 8u) ? 3u : 2u);
    const uint32_t p24 = use_tk64 ? 8u
                       : ((T_out == 1u) ? 8u
                        : (T_out == 2u) ? 6u
                        : (T_out == 3u) ? 4u
                        : (T_out == 4u) ? 3u
                        : (T_out <= 8u) ? 2u : 1u);

    const MmeTemplate& t62 = mme.get(d62_name);
    std::array<LmSliceSpec, 4> slices{};
    uint32_t n_slices = 0u;
    if (vocab_slices == 1) {
        const uint32_t p1 = (T_out == 1u) ? 24u : p62;
        slices[0] = {0u, 62080u, &t62, p1, 0u};
        n_slices = 1u;
    } else if (vocab_slices == 2) {
        const MmeTemplate& t24 = mme.get(d24_name);
        slices[0] = {0u,     62080u, &t62, p62, 0u};
        slices[1] = {62080u, 24832u, &t24, p24, p62};
        n_slices = 2u;
    } else if (vocab_slices == 3) {
        slices[0] = {0u,     62080u, &t62, p62, 0u};
        slices[1] = {62080u, 62080u, &t62, p62, p62};
        n_slices = 2u;
    } else {
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            slices[ti] = {ti * 62080u, 62080u, &t62, p62, ti * p62};
        }
        n_slices = 4u;
    }
    uint32_t total_parts = 0u;
    for (uint32_t ti = 0u; ti < n_slices; ++ti) total_parts += slices[ti].n_parts;

    const uint64_t tile_bytes = align_up(uint64_t(R_out) * 62080ull * 2ull, 256ull);
    const uint64_t buf[2]     = {A.logits_raw, A.logits_raw + tile_bytes};

    auto emit_aux_copy = [&](int sig_sob) {
        if (aux_copy_src == 0ull || aux_copy_dst == 0ull) return;
        const std::array<DirectTpcTensor, 6> ts_cp = {
            t2d(aux_copy_src, DType::BF16, HC_DIM, 1u),
            t2d(A.dummy_s,    DType::F32,  1u,     1u),
            t1d(A.dummy_s,    DType::F32,  HC_DIM),
            t2d(aux_copy_dst, DType::BF16, HC_DIM, 1u),
            t2d(A.dummy_f8,   DType::F8,   HC_DIM, 1u),
            t2d(A.dummy_s,    DType::F32,  1u,     1u),
        };
        const std::array<uint32_t, 1> srf_cp = {2u};
        add_tpc_tr(pl, sb, kb.norm_quant_f8, ts_cp, srf_cp, 1u, 24u, wait_sob, sig_sob);
    };

    GpuTopK64Buffers tk_buf{};
    if (use_tk64) {
        tk_buf.s_part_vals  = A.logits_raw + 512ull * 1024ull;
        tk_buf.s_part_ids   = A.logits_raw + 528ull * 1024ull;
        tk_buf.s_part_stats = A.logits_raw + 544ull * 1024ull;
        tk_buf.d_pen_bitset = 0ull;
        tk_buf.d_out_bundle = topk64_out_bundle;
        tk_buf.d_dummy      = A.dummy_s;
    }

    auto emit_mme_sl = [&](uint32_t ti, int w_sob, int s_sob) {
        const auto& sl = slices[ti];
        const uint64_t w_addr = w_base + uint64_t(sl.v_off) * H * w_eb;
        add_mme_tr(pl, sb, *sl.tmpl, in_addr, w_addr, buf[ti & 1u], w_sob, s_sob);
    };
    auto emit_arg_sl = [&](uint32_t ti, int w_sob, int s_sob) {
        const auto& sl = slices[ti];
        const uint64_t s_addr = lm_fp8 ? (mw.lm_head.s_int.addr + uint64_t(sl.v_off) * 4ull) : A.dummy_s;
        if (use_tk64) {
            GpuTopK64Params prm{};
            prm.T_rows        = 1u;
            prm.sx_total_rows = 1u;
            prm.V_tile        = sl.v_len;
            prm.vocab_off     = sl.v_off;
            prm.n_parts_tile  = sl.n_parts;
            prm.part_out_base = sl.part_off;
            prm.sx_row_off    = 0u;
            prm.fold_dq       = lm_fp8;
            prm.pen_enable    = false;
            prm.compute_lse   = false;
            const uint32_t s1_sig = append_gpu_topk64_stage1(
                pl, topk64_isa, buf[ti & 1u], lm_fp8 ? A.sample_s : A.dummy_s, s_addr,
                tk_buf, prm, w_sob, sb.get(w_sob), s_sob);
            sb.add(s_sob, s1_sig);
            return;
        }
        const std::array<DirectTpcTensor, 7> ts_a1 = {
            t2d(buf[ti & 1u], DType::BF16, sl.v_len, T_out),
            t2d(A.arg_pi,     DType::I32,  total_parts, T_out),
            t2d(lm_fp8 ? A.sample_s : A.dummy_s, DType::F32, 64u, T_out),
            t1d(s_addr,       DType::F32,  sl.v_len),
            t2d(A.arg_pv,     DType::F32,  total_parts, T_out),
            t2d(A.arg_pi,     DType::I32,  total_parts, T_out),
            t2d(A.arg_fv,     DType::F32,  1u, T_out),
        };
        const std::array<uint32_t, 4> srf_a1 = {sl.v_off, arg_fl, sl.n_parts, sl.part_off};
        add_tpc_tr(pl, sb, kb.norm_scaled_argmax, ts_a1, srf_a1, T_out * sl.n_parts, 24u, w_sob, s_sob);
    };

    int s_stage2_wait = -1;
    if (n_slices == 1u) {
        const int s_mme0 = sb.alloc();
        const int s_tpc0 = sb.alloc();
        emit_mme_sl(0u, wait_sob, s_mme0);
        emit_aux_copy(s_mme0);
        if (on_mme_overlap) on_mme_overlap(pl, sb, wait_sob, s_tpc0);
        emit_arg_sl(0u, s_mme0, s_tpc0);
        s_stage2_wait = s_tpc0;
    } else if (n_slices == 2u) {
        // Overlap Slice 0 argmax + optional deferred C=1 GDN/PLE commit 100% behind Slice 0/1 MME!
        const int s_mme0    = sb.alloc();
        const int s_mme1    = sb.alloc();
        const int s_tpc_all = sb.alloc();
        emit_mme_sl(0u, wait_sob, s_mme0);
        emit_mme_sl(1u, -1,       s_mme1);
        emit_aux_copy(s_mme0);
        if (on_mme_overlap) on_mme_overlap(pl, sb, wait_sob, s_tpc_all);
        emit_arg_sl(0u, s_mme0, s_tpc_all);
        emit_arg_sl(1u, s_mme1, s_tpc_all);
        s_stage2_wait = s_tpc_all;
    } else {
        // 4-slice 248,320 full-vocab ping-pong (100% SRAM-resident for all R_out <= 16!)
        const int s_mme0     = sb.alloc();
        const int s_mme1     = sb.alloc();
        const int s_tpc0     = sb.alloc();
        const int s_tpc1     = sb.alloc();
        const int s_mme2     = sb.alloc();
        const int s_mme3     = sb.alloc();
        const int s_tpc_last = sb.alloc();
        emit_mme_sl(0u, wait_sob, s_mme0);
        emit_mme_sl(1u, -1,       s_mme1);
        emit_aux_copy(s_mme0);
        if (on_mme_overlap) on_mme_overlap(pl, sb, wait_sob, s_tpc_last);
        emit_arg_sl(0u, s_mme0, s_tpc0);
        emit_mme_sl(2u, s_tpc0, s_mme2);
        emit_arg_sl(1u, s_mme1, s_tpc1);
        emit_mme_sl(3u, s_tpc1, s_mme3);
        emit_arg_sl(2u, s_mme2, s_tpc_last);
        emit_arg_sl(3u, s_mme3, s_tpc_last);
        s_stage2_wait = s_tpc_last;
    }

    // Stage 2 merge: reduce `total_parts` partials -> Top-64 bundle (stochastic T>0) or contiguous `tok_out_addr`
    if (use_tk64) {
        GpuTopK64Params prm2{};
        prm2.T_rows      = 1u;
        prm2.compute_lse = false;
        const uint32_t s2_sig = append_gpu_topk64_stage2(
            pl, topk64_isa, tk_buf, prm2, s_stage2_wait, sb.get(s_stage2_wait), sig_final_sob,
            /*tag_flags=*/-1, tag_tk_out_v, tag_tk_out_i, tag_tk_out_s);
        sb.add(sig_final_sob, s2_sig);
    } else {
        const std::array<DirectTpcTensor, 7> ts_a2 = {
            t2d(A.arg_pv,     DType::F32, total_parts, T_out),
            t2d(A.arg_pi,     DType::I32, total_parts, T_out),
            t2d(A.dummy_s,    DType::F32, 1u, T_out),
            t1d(A.dummy_s,    DType::F32, total_parts),
            t2d(A.arg_fv,     DType::F32, 1u, T_out),
            t2d(tok_out_addr, DType::I32, 1u, T_out),
            t2d(A.arg_fv,     DType::F32, 1u, T_out),
        };
        const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
        add_tpc_tr(pl, sb, kb.norm_scaled_argmax, ts_a2, srf_a2, T_out, 24u, s_stage2_wait, sig_final_sob);
    }
}

DirectPlan* Qwen4ModelEngine::get_or_build_fast_mtp_plan(const Qwen4SlotState& slot,
                                                         uint32_t T,
                                                         uint32_t idx_tiles,
                                                         bool gpu_embed_t1,
                                                         bool run_lm_head_last,
                                                         bool mh_from_ver_hbm,
                                                         int chain_step_idx,
                                                         int ovl_cmt_T_ver,
                                                         int ovl_gi_beg,
                                                         int ovl_gi_end,
                                                         bool ovl_do_ple,
                                                         bool emit_topk64) {
    const auto& mw  = resident_.weights;
    const auto& mtp = mw.mtp;
    const auto& lw  = mtp.layer;
    const auto& qw  = lw.qsa;
    const auto& mo  = lw.moe;
    const auto* dec_v2 = get_decode_v2(rt_.get());

    const bool lm_fp8 = cfg_.mtp_fp8_lm_head && mw.lm_head.has_fp8();
    const int mtp_slices = dec_v2 ? dec_v2->mtp_vocab_slices : 2;
    const bool use_tk64_plan = emit_topk64 && (dec_v2 != nullptr && dec_v2->topk64_bf16 != 0ull && slot.topk64_out_bundle != 0ull);
    const uint32_t idx_key = (idx_tiles == 0x8000u) ? 0xFFu : (idx_tiles & 0x7Fu);
    const uint64_t ovl_bits = (ovl_cmt_T_ver > 0)
        ? ((uint64_t(ovl_cmt_T_ver & 0xFu) << 44) |
           (uint64_t(ovl_gi_beg & 0x1Fu) << 48) |
           (uint64_t(ovl_gi_end & 0x1Fu) << 53) |
           (ovl_do_ple ? (1ull << 58) : 0ull))
        : 0ull;
    // Slot-agnostic `mtp_fast_plans_` key (NO `slot.slot_id` -> 8x fewer SCAL plans + 0 cold compile on slots 1..7!)
    const uint64_t key = (use_tk64_plan ? (1ull << 59) : 0ull) |
                         ovl_bits |
                         (uint64_t(mtp_slices & 0x7) << 32) |
                         (uint64_t(T) << 24) |
                         (uint64_t(idx_key) << 16) |
                         (uint64_t(chain_step_idx & 0xf) << 8) |
                         (gpu_embed_t1 ? 8ull : 0ull) |
                         (run_lm_head_last ? 4ull : 0ull) |
                         (mh_from_ver_hbm ? 2ull : 0ull) |
                         (lm_fp8 ? 1ull : 0ull);
    if (auto it = mtp_fast_plans_.find(key); it != mtp_fast_plans_.end()) {
        auto& entry = it->second;
        if (entry.patched_slot != slot.slot_id) {
            DirectPlan& p = *entry.plan;
            p.patch_addr(stag_qsa_k(0),      slot.mtp_k);
            p.patch_addr(stag_qsa_v(0),      slot.mtp_v);
            p.patch_addr(stag_qsa_raw_k(0),  slot.mtp_raw_k);
            p.patch_addr(stag_qsa_comp_k(0), slot.mtp_comp_k);
            for (const auto& pe : entry.comp_k_patches) {
                p.patch_addr(pe.tag, slot.mtp_comp_k + pe.byte_off);
            }
            if (use_tk64_plan) {
                p.patch_addr(kTagTkOutVals,  slot.topk64_out_bundle + kGpuTopK64ValsOff);
                p.patch_addr(kTagTkOutIds,   slot.topk64_out_bundle + kGpuTopK64IdsOff);
                p.patch_addr(kTagTkOutStats, slot.topk64_out_bundle + kGpuTopK64StatsOff);
            }
            if (p.is_host_code()) {
                __sync_synchronize();
            } else {
                DirectPlan* pp = &p;
                rt_->flush_patches(std::span<DirectPlan* const>(&pp, 1));
            }
            entry.patched_slot = slot.slot_id;
        }
        return entry.plan.get();
    }

    uint32_t R_mme = decode_mme_bucket(T);
    if (R_mme == 6u && (idx_tiles & 0x7FFFu) > 8u) {
        auto* oi_r6 = get_opt_idx_decode(rt_.get());
        if (!(oi_r6 && oi_r6->available && oi_r6->mme_idx.has("idx_score_bf16_R6_W16384"))) R_mme = 8u;
    }
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint32_t S = T * MOE_TOPK;

    // MTP KV buffers are allocated with fixed `cfg_.kv_cap` stride (independent of dynamic buddy `slot.kv_cap`!)
    const uint32_t mtp_kv_cap         = cfg_.kv_cap;
    const uint32_t mtp_comp_cap       = mtp_kv_cap / QSA_IDX_RATIO;
    const uint64_t mtp_comp_align     = (mtp_comp_cap > 8192u) ? 16384ull : ((mtp_comp_cap > 4096u) ? 8192ull : 4096ull);
    const uint32_t mtp_comp_cap_alloc = static_cast<uint32_t>(align_up(mtp_comp_cap, mtp_comp_align));

    const bool hc1_dn_fp8 = cfg_.use_fp8_hc_down && use_fp8_core_ && lw.attn_hc.down.has_fp8();
    const bool hc2_dn_fp8 = cfg_.use_fp8_hc_down && use_fp8_core_ && lw.mlp_hc.down.has_fp8();
    const bool qkv_fp8    = use_fp8_core_ && qw.qkv.has_fp8();
    const bool qsa_o_f8   = cfg_.use_fp8_out_fused && use_fp8_core_ && qw.o.has_fp8();
    const bool sh13_bf16  = mo.sh_w13.has_bf16();
    const bool sh13_fp8   = !sh13_bf16 && mo.sh_w13.has_fp8();
    const uint64_t hcs_isa = (dec_v2 && dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
        ? dec_v2->v8_hc_silu_div4 : kb_.hc_silu_div4;

    const uint64_t pos_addr = dec_sram_.mtp_pos_slots + uint64_t(chain_step_idx) * 256ull;
    const uint64_t tok_in_addr = (chain_step_idx == 0)
        ? dec_sram_.tok_ids_in
        : (dec_sram_.mtp_draft_toks + uint64_t(chain_step_idx - 1) * 256ull);
    const uint64_t tok_out_addr = dec_sram_.mtp_draft_toks + uint64_t(chain_step_idx) * 256ull;
    const uint64_t h_in_addr = mh_from_ver_hbm ? spec_buf_.ver_final_mh : dec_sram_.mtp_h_in;

    auto pl = std::make_unique<DirectPlan>(*rt_);
    if ((idx_tiles & 0x7FFFu) > 32u) {
        pl->set_host_code(true);
    }
    SobBook sb;
    int prev_s = -1;

    // 0. GPU embed gather (works for ANY T >= 1 with `v8_mtp_batch_ops`, or T==1 with `hc_embed_init`!)
    if (gpu_embed_t1) {
        const int s_emb = sb.alloc();
        if (dec_v2 && dec_v2->v8_mtp_batch_ops != 0ull) {
            const uint32_t np = (T == 1u) ? 16u : ((T <= 2u) ? 8u : ((T <= 6u) ? 4u : ((T <= 12u) ? 2u : 1u)));
            const std::array<DirectTpcTensor, 7> ts_emb = {
                t1d(tok_in_addr,          DType::I32,  T),
                t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                t1d(pos_addr,             DType::I32,  T),
                t2d(dec_sram_.dummy_s,    DType::BF16, HC_DIM, 1u),
                t2d(dec_sram_.dummy_s,    DType::BF16, HC_DIM, 1u),
                t2d(dec_sram_.mtp_e_init, DType::BF16, H, T),
                t2d(dec_sram_.attn_gated, DType::BF16, Qwen4Dims::QSA_Q_DIM, T),
            };
            const std::array<uint32_t, 3> srf_emb = {0u /*op=embed*/, 1u /*clamp_oob*/, np};
            add_tpc_tr(*pl, sb, dec_v2->v8_mtp_batch_ops, ts_emb, srf_emb, T * np, 24u, -1, s_emb);
        } else {
            const std::array<DirectTpcTensor, 3> ts_emb = {
                t1d(tok_in_addr,          DType::I32,  1u),
                t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                t2d(dec_sram_.mtp_e_init, DType::BF16, HC_DIM, 1u),
            };
            const std::array<uint32_t, 2> srf_emb = {1u, 16u};
            add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, 16u, 24u, -1, s_emb);
        }
        prev_s = s_emb;
    }

    // 1. MTP pre_norm (grouped=1) -> fc_emb + fc_hid -> add_bcast -> x_res_a
    const int s_pn = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts_pn = {
            t2d(dec_sram_.mtp_e_init,     DType::BF16, H,      T),
            t2d(h_in_addr,                DType::BF16, HC_DIM, T),
            t1d(mtp.pre_fc_norm_emb.addr, DType::F32,  H),
            t1d(mtp.pre_fc_norm_hid.addr, DType::F32,  HC_DIM),
            t2d(dec_sram_.mtp_e_norm,     DType::BF16, H,      T),
            t2d(dec_sram_.mtp_h_norm,     DType::BF16, HC_DIM, T),
        };
        const std::array<uint32_t, 3> srf_pn = {1u, f32_bits(kEps), 24u};
        add_tpc_tr(*pl, sb, kb_.mtp_pre_norm, ts_pn, srf_pn, 24u, 24u, prev_s, s_pn);
    }
    const int s_fc = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("mtp_fc_bf16" + rtag),    dec_sram_.mtp_e_norm, mtp.fc_emb.addr, dec_sram_.mtp_e_proj, s_pn, s_fc);
    add_mme_tr(*pl, sb, mme_.get("mtp_fc_4x_bf16" + rtag), dec_sram_.mtp_h_norm, mtp.fc_hid.addr, dec_sram_.mtp_h_proj, -1,   s_fc);
    const int s_ab = sb.alloc();
    {
        const std::array<DirectTpcTensor, 3> ts_ab = {
            t2d(dec_sram_.mtp_e_proj, DType::BF16, H,      T),
            t2d(dec_sram_.mtp_h_proj, DType::BF16, HC_DIM, T),
            t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, T),
        };
        const std::array<uint32_t, 1> srf_ab = {24u};
        add_tpc_tr(*pl, sb, kb_.mtp_add_bcast, ts_ab, srf_ab, 24u, 24u, s_fc, s_ab);
    }

    // 2. mtp.L0 Phase 6C/V8 attn_hc
    const int s_hc1_n = sb.alloc();
    {
        const bool bp = !hc1_dn_fp8;
        const uint32_t fl = 2u | (hc1_dn_fp8 ? 4u : 0u) | (bp ? 16u : 0u);
        const std::array<DirectTpcTensor, 9> ts = {
            t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  64u,    R_mme),
            t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
            t1d(dec_sram_.dummy_s,    DType::F32,  H),
            t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm_f8,  DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.x_norm_s,   DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), fl};
        add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T) : T, 24u, s_ab, s_hc1_n);
    }
    const int s_hc1_dn = sb.alloc();
    if (hc1_dn_fp8) {
        add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), dec_sram_.x_norm_f8, lw.attn_hc.down.w.addr, dec_sram_.z_low, s_hc1_n, s_hc1_dn);
    } else {
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.attn_hc.down.bf16.addr, dec_sram_.z_low, s_hc1_n, s_hc1_dn);
    }
    const int s_hc1_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.x_norm_s, DType::F32,  64u,        R_mme),
            t1d(hc1_dn_fp8 ? lw.attn_hc.down.s_int.addr : dec_sram_.dummy_s, DType::F32, HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc1_dn_fp8 ? 1u : 0u};
        add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, T, 24u, s_hc1_dn, s_hc1_si);
    }
    const int s_hc1_up = sb.alloc();
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.attn_hc.up.bf16.addr, dec_sram_.hc_up, s_hc1_si, s_hc1_up);
    const int s_hc1_mx = sb.alloc();
    {
        const bool tp = !qkv_fp8;
        const uint32_t fl = (qkv_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,  DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s, DType::F32,  64u,    R_mme),
            t1d(dec_sram_.dummy_s, DType::F32,  HC_DIM),
            t2d(dec_sram_.u_bf16,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,    DType::F8,   H,      R_mme),
            t2d(dec_sram_.u_s,     DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 1> srfs = {fl};
        add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * T) : T, 24u, s_hc1_up, s_hc1_mx);
    }

    // 3. mtp.L0 Phase 6C QSA (fixed `mtp_kv_cap = cfg_.kv_cap` stride!)
    const int s_qkv = sb.alloc();
    if (qkv_fp8) {
        add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_f8" + rtag), dec_sram_.u_f8, qw.qkv.w.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
    } else {
        add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_bf16" + rtag), dec_sram_.u_bf16, qw.qkv.bf16.addr, dec_sram_.qkvg, s_hc1_mx, s_qkv);
    }
    add_mme_tr(*pl, sb, mme_.get("qsa_idx_qk_bf16" + rtag), dec_sram_.u_bf16, qw.idx_qk.addr, dec_sram_.idx_qk, -1, s_qkv);
    {
        const std::array<DirectTpcTensor, 3> ts_inj = {
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(lw.attn_hc.inj.addr,DType::BF16, HC_DIM, 4u),
            t2d(dec_sram_.alpha,    DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
        add_tpc_tr(*pl, sb, kb_.hc_inj_alpha, ts_inj, srf_inj, T, 24u, -1, s_qkv);
    }

    const int s_pre = sb.alloc();
    {
        const std::array<DirectTpcTensor, 16> ts_pre = {
            t2d(dec_sram_.qkvg,      DType::BF16, QSA_QKV_G_DIM, R_mme),
            t1d(qw.q_norm.addr,      DType::F32,  QSA_D),
            t1d(qw.k_norm.addr,      DType::F32,  QSA_D),
            t2d(d_rope_.addr(),      DType::F32,  QSA_ROPE_DIM,  cfg_.kv_cap),
            t1d(pos_addr,            DType::I32,  R_mme),
            t4d(dec_sram_.q_grp,     DType::BF16, QSA_D, QSA_GRP, R_mme, QSA_HKV),
            t3d(slot.mtp_k,          kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
            t3d(slot.mtp_v,          kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
            t2d(dec_sram_.idx_qk,    DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, R_mme),
            t1d(qw.idx_q_norm.addr,  DType::F32,  QSA_IDX_D),
            t1d(qw.idx_k_norm.addr,  DType::F32,  QSA_IDX_D),
            t3d(dec_sram_.idx_q,     DType::BF16, QSA_IDX_D, QSA_IDX_HQ, R_mme),
            t2d(slot.mtp_raw_k,      DType::BF16, QSA_IDX_D, mtp_kv_cap),
            t2d(slot.mtp_comp_k,     DType::BF16, QSA_IDX_D, mtp_comp_cap),
            t2d(dec_sram_.u_s,       DType::F32,  64u, R_mme),
            t1d(qkv_fp8 ? qw.qkv.s.addr : dec_sram_.dummy_s, DType::F32, QSA_QKV_G_DIM),
        };
        const std::array<int, 16> pre_tags = {
            -1, -1, -1, -1, -1, -1,
            stag_qsa_k(0), stag_qsa_v(0),
            -1, -1, -1, -1,
            stag_qsa_raw_k(0), stag_qsa_comp_k(0),
            -1, -1,
        };
        const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
        add_tpc_tr(*pl, sb, kb_.opt_dec_qsa_pre, ts_pre, srf_pre, 24u * T, 24u, s_qkv, s_pre, pre_tags);
    }

    std::vector<SlotPatchEntry> comp_k_patches;
    const int s_pre_att = emit_decode_sparse_indexer(
        *pl, sb, s_pre, kb_, mme_, get_opt_idx_decode(rt_.get()),
        dec_sram_, slot.mtp_comp_k, mtp_comp_cap_alloc,
        pos_addr, T, R_mme, idx_tiles, &comp_k_patches, 0u, 0);

    const int s_att = sb.alloc();
    emit_decode_qsa_attn_bf16_or_q8(
        *pl, sb, s_pre_att, s_att, kb_, dec_sram_,
        slot.mtp_k, slot.mtp_v, mtp_kv_cap,
        pos_addr, T, R_mme, idx_tiles, /*use_fast_q8=*/true, qsa_o_f8,
        dec_v2, &mme_, 16.0f, stag_qsa_k(0), stag_qsa_v(0), kv_dtype());

    const int s_qo = sb.alloc();
    if (qsa_o_f8) {
        add_mme_tr(*pl, sb, mme_.get("qsa_o_f8" + rtag), dec_sram_.attn_gated_f8, qw.o.w.addr, dec_sram_.block_out, s_att, s_qo);
    } else {
        add_mme_tr(*pl, sb, mme_.get("qsa_o_bf16" + rtag), dec_sram_.attn_gated, qw.o.bf16.addr, dec_sram_.block_out, s_att, s_qo);
    }

    // 4. mtp.L0 Decode-V2/V8 mlp_hc + MoE + Mega-Fused Boundary (fuses mtp.final_hc.norm!)
    const int s_hc2_n = sb.alloc();
    {
        const bool bp = !hc2_dn_fp8;
        const uint32_t fl = 1u | 2u | (hc2_dn_fp8 ? 4u : 0u) | (qsa_o_f8 ? 8u : 0u) | (bp ? 16u : 0u);
        const std::array<DirectTpcTensor, 9> ts = {
            t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.block_out,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.alpha,      DType::F32,  64u,    R_mme),
            t1d(lw.mlp_hc.norm.addr,  DType::F32,  HC_DIM),
            t1d(qsa_o_f8 ? qw.o.s.addr : dec_sram_.dummy_s, DType::F32, H),
            t2d(dec_sram_.x_res_b,    DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,     DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm_f8,  DType::F8,   HC_DIM, R_mme),
            t2d(dec_sram_.x_norm_s,   DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(qsa_o_f8 ? 0.0625f : 1.0f), fl};
        add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T) : T, 24u, s_qo, s_hc2_n);
    }
    const int s_hc2_dn = sb.alloc();
    const int s_hc2_up = sb.alloc();
    if (hc2_dn_fp8) {
        add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), dec_sram_.x_norm_f8, lw.mlp_hc.down.w.addr, dec_sram_.z_low, s_hc2_n, s_hc2_dn);
    } else {
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), dec_sram_.x_norm, lw.mlp_hc.down.bf16.addr, dec_sram_.z_low, s_hc2_n, s_hc2_dn);
    }
    // Overlap mlp_hc.inj behind hc_down MME (0 us critical path + strictly monotonic SOB order!)
    {
        const std::array<DirectTpcTensor, 3> ts_inj = {
            t2d(dec_sram_.x_norm,   DType::BF16, HC_DIM, R_mme),
            t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
            t2d(dec_sram_.alpha,    DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
        add_tpc_tr(*pl, sb, kb_.hc_inj_alpha, ts_inj, srf_inj, T, 24u, s_hc2_n, s_hc2_up);
    }
    const int s_hc2_si = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> ts = {
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.x_norm_s, DType::F32,  64u,        R_mme),
            t1d(hc2_dn_fp8 ? lw.mlp_hc.down.s_int.addr : dec_sram_.dummy_s, DType::F32, HC_LOWRANK),
            t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
            t2d(dec_sram_.dummy_s,  DType::F32,  64u,        R_mme),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc2_dn_fp8 ? 1u : 0u};
        add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, T, 24u, s_hc2_dn, s_hc2_si);
    }
    add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), dec_sram_.z_low, lw.mlp_hc.up.bf16.addr, dec_sram_.hc_up, s_hc2_si, s_hc2_up);
    const int s_hc2_mx = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> ts = {
            t2d(dec_sram_.hc_up,   DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.x_norm,  DType::BF16, HC_DIM, R_mme),
            t2d(dec_sram_.dummy_s, DType::F32,  64u,    R_mme),
            t1d(dec_sram_.dummy_s, DType::F32,  HC_DIM),
            t2d(dec_sram_.u_bf16,  DType::BF16, H,      R_mme),
            t2d(dec_sram_.u_f8,    DType::F8,   H,      R_mme),
            t2d(dec_sram_.u_s,     DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 1> srfs = {2u};
        add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, T, 24u, s_hc2_up, s_hc2_mx);
    }

    const int s_g1  = sb.alloc();
    const int s_mrd = sb.alloc();
    const bool use_v2_mtp_moe = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_moe &&
                                 dec_v2->use_v2_moe_c8 &&
                                 (T <= 8u ? (dec_v2->moe_route_lpt != 0ull) : (dec_v2->moe_lpt_b64 != 0ull)));
    if (use_v2_mtp_moe && T == 1u) {
        // Decode V2/V7 T=1 Overlapped MoE: hide sh_w13 behind w13_half + 3-way N-split 24-TPC moe_w2_n3_t1!
        const int s_router = sb.alloc();
        const int s_rt     = sb.alloc();
        const int s_sh_act = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mo.router.addr, dec_sram_.router_logits, s_hc2_mx, s_router);
        if (sh13_fp8) {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mo.sh_w13.w.addr, dec_sram_.sh_gu_raw, -1, s_g1);
        } else {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mo.sh_w13.bf16.addr, dec_sram_.sh_gu, -1, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 10> ts_r = {
                t2d(dec_sram_.router_logits, DType::F32,  MOE_E, T),
                t2d(dec_sram_.u_bf16,        DType::BF16, H,     T),
                t1d(mo.sh_gate.addr,         DType::F32,  H),
                t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, T),
                t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, T),
                t2d(dec_sram_.slot_rank,     DType::I32,  MOE_TOPK, T),
                t1d(dec_sram_.src_rows,      DType::I32,  S),
                t1d(dec_sram_.chunks,        DType::I32,  S + 1u),
                t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, T),
            };
            const std::array<uint32_t, 2> srf_r = {0u /*do_shared=0*/, 1u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route, ts_r, srf_r, 1u, 1u, s_router, s_rt);
        }
        {
            const std::array<DirectTpcTensor, 8> t_s1 = {
                t2d(dec_sram_.u_f8,     DType::F8,  H, T),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t1d(dec_sram_.src_rows, DType::I32, S),
                t3d(mo.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(mo.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(dec_sram_.u_s,      DType::F32, 64u, T),
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t2d(dec_sram_.h_s,      DType::F32, 64u, 2u * S),
            };
            const std::array<uint32_t, 1> srf_s1 = {24u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_rt, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 10> ts_sh = {
                t1d(dec_sram_.topk_ids,                          DType::I32,  S),
                t2d(dec_sram_.u_bf16,                            DType::BF16, H, T),
                t1d(mo.sh_gate.addr,                             DType::F32,  H),
                t2d(sh13_fp8 ? dec_sram_.sh_gu_raw : dec_sram_.sh_gu, DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(sh13_fp8 ? dec_sram_.u_s : dec_sram_.dummy_s, DType::F32, 64u, T),
                t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : dec_sram_.dummy_s, DType::F32, Qwen4Dims::MOE_SH_2I),
                t1d(dec_sram_.slot_rank,                         DType::I32,  S),
                t1d(dec_sram_.src_rows,                          DType::I32,  S),
                t1d(dec_sram_.chunks,                            DType::I32,  S + 1u),
                t2d(dec_sram_.sh_act,                            DType::BF16, MOE_SH_I, T),
            };
            const std::array<uint32_t, 3> srf_sh = {T, 1u | (sh13_fp8 ? 2u : 0u) | 4u, 2u};
            add_tpc_tr(*pl, sb, dec_v2->moe_route_lpt, ts_sh, srf_sh, 1u, 1u, s_g1, s_sh_act);
        }
        add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mo.sh_w2.bf16.addr, dec_sram_.sh_out, s_sh_act, s_mrd);
        {
            const std::array<DirectTpcTensor, 6> t_s2 = {
                t2d(dec_sram_.h_f8,   DType::F8,  MOE_I, S),
                t1d(dec_sram_.chunks, DType::I32, S + 1u),
                t3d(mo.w2_w.addr,     DType::F8,  H, MOE_I, MOE_E),
                t2d(mo.w2_s.addr,     DType::F32, H, MOE_E),
                t2d(dec_sram_.h_s,    DType::F32, 64u, 2u * S),
                t2d(dec_sram_.y_f32,  DType::F32, H, S),
            };
            if (dec_v2->use_v2_moe_w2_n3) {
                add_tpc_tr(*pl, sb, dec_v2->moe_w2_n3_t1, t_s2, {}, 24u, 24u, s_sh_act, s_mrd);
            } else {
                const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
                add_tpc_tr(*pl, sb, kb_.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_sh_act, s_mrd);
            }
        }
    } else if (use_v2_mtp_moe) {
        // Decode V2/V8 T > 1 MoE: fused sh_w13 descale + LPT c=1..3 + V8 LUT `moe_w13_c8` + `moe_w2_c8`!
        const int s_router = sb.alloc();
        const int s_rt_sh  = sb.alloc();
        const int s_lpt    = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mo.router.addr, dec_sram_.router_logits, s_hc2_mx, s_router);
        if (sh13_fp8) {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mo.sh_w13.w.addr, dec_sram_.sh_gu_raw, -1, s_rt_sh);
        } else {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mo.sh_w13.bf16.addr, dec_sram_.sh_gu, -1, s_rt_sh);
        }
        {
            const std::array<DirectTpcTensor, 7> ts_p1 = {
                t2d(dec_sram_.router_logits, DType::F32,  MOE_E, T),
                t2d(dec_sram_.u_bf16,        DType::BF16, H,     T),
                t1d(mo.sh_gate.addr,         DType::F32,  H),
                t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, T),
                t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, T),
                t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, T),
            };
            const std::array<uint32_t, 1> srf_p1 = {0u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route_p1, ts_p1, srf_p1, T, 24u, s_router, s_rt_sh);
        }
        {
            const uint64_t lpt_isa = (T <= 8u && dec_v2->moe_route_lpt != 0ull)
                                         ? dec_v2->moe_route_lpt
                                         : dec_v2->moe_lpt_b64;
            const std::array<DirectTpcTensor, 10> ts_lpt = {
                t1d(dec_sram_.topk_ids,                          DType::I32,  S),
                t2d(dec_sram_.u_bf16,                            DType::BF16, H, T),
                t1d(mo.sh_gate.addr,                             DType::F32,  H),
                t2d(sh13_fp8 ? dec_sram_.sh_gu_raw : dec_sram_.sh_gu, DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(sh13_fp8 ? dec_sram_.u_s : dec_sram_.dummy_s, DType::F32, 64u, T),
                t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : dec_sram_.dummy_s, DType::F32, Qwen4Dims::MOE_SH_2I),
                t1d(dec_sram_.slot_rank,                         DType::I32,  S),
                t1d(dec_sram_.src_rows,                          DType::I32,  S),
                t1d(dec_sram_.chunks,                            DType::I32,  S + 1u),
                t2d(dec_sram_.sh_act,                            DType::BF16, MOE_SH_I, T),
            };
            const uint32_t mc_eff = (dec_v2->v2_moe_max_chunk > 0) ? uint32_t(dec_v2->v2_moe_max_chunk) : 3u;
            const std::array<uint32_t, 3> srf_lpt = {T, 1u | (sh13_fp8 ? 2u : 0u), mc_eff};
            add_tpc_tr(*pl, sb, lpt_isa, ts_lpt, srf_lpt, 1u + T, 24u, s_rt_sh, s_lpt);
        }
        add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mo.sh_w2.bf16.addr, dec_sram_.sh_out, s_lpt, s_mrd);
        {
            const std::array<DirectTpcTensor, 8> t_c8 = {
                t2d(dec_sram_.u_f8,     DType::F8,  H, T),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t1d(dec_sram_.src_rows, DType::I32, S),
                t3d(mo.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(mo.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(dec_sram_.u_s,      DType::F32, 64u, T),
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t2d(dec_sram_.h_s,      DType::F32, 64u, 2u * S),
            };
            const std::array<uint32_t, 1> srf_c8 = {24u};
            add_tpc_tr(*pl, sb, dec_v2->moe_w13_c8, t_c8, srf_c8, 24u, 24u, s_lpt, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 6> t_w2 = {
                t2d(dec_sram_.h_f8,   DType::F8,  MOE_I, S),
                t1d(dec_sram_.chunks, DType::I32, S + 1u),
                t3d(mo.w2_w.addr,     DType::F8,  H, MOE_I, MOE_E),
                t2d(mo.w2_s.addr,     DType::F32, H, MOE_E),
                t2d(dec_sram_.h_s,    DType::F32, 64u, 2u * S),
                t2d(dec_sram_.y_f32,  DType::F32, H, S),
            };
            const std::array<uint32_t, 1> srf_w2 = {24u};
            add_tpc_tr(*pl, sb, dec_v2->moe_w2_c8, t_w2, srf_w2, 24u, 24u, s_g1, s_mrd);
        }
    } else {
        const int s_rt_mme = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), dec_sram_.u_bf16, mo.router.addr, dec_sram_.router_logits, s_hc2_mx, s_rt_mme);
        if (sh13_fp8) {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), dec_sram_.u_f8, mo.sh_w13.w.addr, dec_sram_.sh_gu_raw, -1, s_rt_mme);
        } else {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), dec_sram_.u_bf16, mo.sh_w13.bf16.addr, dec_sram_.sh_gu, -1, s_rt_mme);
        }
        int s_pre_rt = s_rt_mme;
        if (sh13_fp8) {
            const int s_ds = sb.alloc();
            const std::array<DirectTpcTensor, 6> ts_ds = {
                t2d(dec_sram_.sh_gu_raw,  DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.u_s,        DType::F32,  64u, R_mme),
                t1d(mo.sh_w13.s_int.addr, DType::F32,  Qwen4Dims::MOE_SH_2I),
                t2d(dec_sram_.sh_gu,      DType::BF16, Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.dummy_f8,   DType::F8,   Qwen4Dims::MOE_SH_2I, R_mme),
                t2d(dec_sram_.dummy_s,    DType::F32,  64u, R_mme),
            };
            const std::array<uint32_t, 1> srf_ds = {3u};
            add_tpc_tr(*pl, sb, kb_.norm_quant_f8, ts_ds, srf_ds, T, 24u, s_rt_mme, s_ds);
            s_pre_rt = s_ds;
        }
        int s_w13_wait = -1;
        if (T == 1u) {
            const int s_rt = sb.alloc();
            const std::array<DirectTpcTensor, 10> ts_r = {
                t2d(dec_sram_.router_logits, DType::F32,  MOE_E, T),
                t2d(dec_sram_.u_bf16,        DType::BF16, H,     T),
                t1d(mo.sh_gate.addr,         DType::F32,  H),
                t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, T),
                t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, T),
                t2d(dec_sram_.slot_rank,     DType::I32,  MOE_TOPK, T),
                t1d(dec_sram_.src_rows,      DType::I32,  S),
                t1d(dec_sram_.chunks,        DType::I32,  S + 1u),
                t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, T),
            };
            const std::array<uint32_t, 2> srf_r = {1u, 24u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route, ts_r, srf_r, 24u, 24u, s_pre_rt, s_rt);
            add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mo.sh_w2.bf16.addr, dec_sram_.sh_out, s_rt, s_mrd);
            s_w13_wait = s_rt;
        } else {
            const int s_rp1 = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> ts_p1 = {
                    t2d(dec_sram_.router_logits, DType::F32,  MOE_E, T),
                    t2d(dec_sram_.u_bf16,        DType::BF16, H,     T),
                    t1d(mo.sh_gate.addr,         DType::F32,  H),
                    t2d(dec_sram_.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T),
                    t2d(dec_sram_.topk_ids,      DType::I32,  MOE_TOPK, T),
                    t2d(dec_sram_.topk_wts,      DType::F32,  MOE_TOPK, T),
                    t2d(dec_sram_.sh_act,        DType::BF16, MOE_SH_I, T),
                };
                const std::array<uint32_t, 1> srf_p1 = {1u};
                add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route_p1, ts_p1, srf_p1, 2u * T, 24u, s_pre_rt, s_rp1);
            }
            const int s_lpt = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), dec_sram_.sh_act, mo.sh_w2.bf16.addr, dec_sram_.sh_out, s_rp1, s_mrd);
            {
                const std::array<DirectTpcTensor, 4> ts_lpt = {
                    t2d(dec_sram_.topk_ids,  DType::I32, MOE_TOPK, T),
                    t2d(dec_sram_.slot_rank, DType::I32, MOE_TOPK, T),
                    t1d(dec_sram_.src_rows,  DType::I32, S),
                    t1d(dec_sram_.chunks,    DType::I32, S + 1u),
                };
                add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route_lpt, ts_lpt, {}, 1u, 24u, s_rp1, s_lpt);
            }
            s_w13_wait = s_lpt;
        }
        {
            const std::array<DirectTpcTensor, 8> t_s1 = {
                t2d(dec_sram_.u_f8,     DType::F8,  H, T),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t1d(dec_sram_.src_rows, DType::I32, S),
                t3d(mo.w13_w.addr,      DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(mo.w13_s.addr,      DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(dec_sram_.u_s,      DType::F32, 64u, T),
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t2d(dec_sram_.h_s,      DType::F32, 64u, 2u * S),
            };
            const std::array<uint32_t, 1> srf_s1 = {24u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_gemv_w13_half, t_s1, srf_s1, 24u, 24u, s_w13_wait, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 6> t_s2 = {
                t2d(dec_sram_.h_f8,     DType::F8,  MOE_I, S),
                t1d(dec_sram_.chunks,   DType::I32, S + 1u),
                t3d(mo.w2_w.addr,       DType::F8,  H, MOE_I, MOE_E),
                t2d(mo.w2_s.addr,       DType::F32, H, MOE_E),
                t2d(dec_sram_.h_s,      DType::F32, 64u, 2u * S),
                t2d(dec_sram_.y_f32,    DType::F32, H, S),
            };
            const std::array<uint32_t, 2> srf_s2 = {24u, 2u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_gemv_w2_b256, t_s2, srf_s2, 24u, 24u, s_g1, s_mrd);
        }
    }

    // 5. Mega-Fused Boundary: moe_combine + hc_fin (+ mtp.final_hc.norm when run_lm_head_last!)
    const uint64_t mh_out_addr = (T == 1u) ? dec_sram_.mtp_h_in : dec_sram_.x_res_b;
    const int s_fn = run_lm_head_last ? sb.alloc() : -1;
    {
        const uint32_t fl = 1u | (run_lm_head_last ? 2u : 0u) | 8u /*4x branch-parallel*/;
        const std::array<DirectTpcTensor, 11> ts = {
            t2d(dec_sram_.y_f32,     DType::F32,  H, S),
            t2d(dec_sram_.slot_rank, DType::I32,  MOE_TOPK, T),
            t2d(dec_sram_.topk_wts,  DType::F32,  MOE_TOPK, T),
            t2d(dec_sram_.sh_out,    DType::BF16, H, T),
            t2d(dec_sram_.x_res_b,   DType::BF16, HC_DIM, T),
            t2d(dec_sram_.alpha,     DType::F32,  64u,    T),
            t1d(run_lm_head_last ? mtp.final_hc.norm.addr : dec_sram_.dummy_s, DType::F32, HC_DIM),
            t2d(mh_out_addr,         DType::BF16, HC_DIM, T),
            t2d(dec_sram_.x_norm,    DType::BF16, HC_DIM, T),
            t2d(dec_sram_.x_norm_f8, DType::F8,   HC_DIM, T),
            t2d(dec_sram_.x_norm_s,  DType::F32,  64u,    T),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(kEps), fl};
        add_tpc_tr(*pl, sb, kb_.opt_dec_moe_comb_hc_norm, ts, srfs, 4u * T, 24u, s_mrd, s_fn);
    }

    if (run_lm_head_last) {
        const uint64_t last_xnorm = dec_sram_.x_norm + uint64_t(T - 1u) * HC_DIM * 2ull;
        const int s_fdn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16_R1"), last_xnorm, mtp.final_hc.down.bf16.addr, dec_sram_.z_low, s_fn, s_fdn);
        const int s_fsi = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, 1u),
                t2d(dec_sram_.dummy_s,  DType::F32,  64u,        1u),
                t1d(dec_sram_.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(dec_sram_.z_low,    DType::BF16, HC_LOWRANK, 1u),
                t2d(dec_sram_.dummy_f8, DType::F8,   HC_LOWRANK, 1u),
                t2d(dec_sram_.dummy_s,  DType::F32,  64u,        1u),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, 1u, 24u, s_fdn, s_fsi);
        }
        const int s_fup = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16_R1"), dec_sram_.z_low, mtp.final_hc.up.bf16.addr, dec_sram_.hc_up, s_fsi, s_fup);
        const int s_fmx = sb.alloc();
        {
            const bool tp = !lm_fp8;
            const uint32_t fl = (lm_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(dec_sram_.hc_up,       DType::BF16, HC_DIM, 1u),
                t2d(last_xnorm,            DType::BF16, HC_DIM, 1u),
                t2d(dec_sram_.dummy_s,     DType::F32,  64u,    1u),
                t1d(dec_sram_.dummy_s,     DType::F32,  HC_DIM),
                t2d(dec_sram_.sample_bf16, DType::BF16, H,      1u),
                t2d(dec_sram_.sample_f8,   DType::F8,   H,      1u),
                t2d(dec_sram_.sample_s,    DType::F32,  64u,    1u),
            };
            const std::array<uint32_t, 1> srfs = {fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, tp ? 16u : 1u, 24u, s_fup, s_fmx);
        }

        // Pipelined Vocab-Sliced FP8/BF16 LM-Head + Argmax (+ overlapped `last_mh -> mtp_h_in` copy + overlapped C=1 bit-exact commit!)
        const uint64_t aux_src = (T > 1u) ? (dec_sram_.x_res_b + uint64_t(T - 1u) * HC_DIM * 2ull) : 0ull;
        const uint64_t aux_dst = (T > 1u) ? dec_sram_.mtp_h_in : 0ull;
        std::function<void(DirectPlan&, SobBook&, int, int)> ovl_fn;
        if (ovl_cmt_T_ver > 0 && (ovl_do_ple || ovl_gi_end > ovl_gi_beg) &&
            dec_v2 != nullptr && dec_v2->v4_gdn_commit_batch_bf16 != 0ull) {
            ovl_fn = [this, dec_v2, ovl_cmt_T_ver, ovl_gi_beg, ovl_gi_end, ovl_do_ple](
                         DirectPlan& opl, SobBook& osb, int w_sob, int sig_sob) {
                const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
                const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
                // Run GDN commit FIRST: `v4_gdn_commit_batch_bf16` executes `cache_invalidate(SW_D)` on all 24 cores,
                // guaranteeing `v3_ple_batch` (which lacks SW_D invalidate) NEVER reads stale `acc_counts` from L1D!
                // Also chain `gi = ovl_gi_beg+1 .. ovl_gi_end-1` with wait=-1 so only ONE monitor is armed on `w_sob`!
                bool waited_w = false;
                for (int gi = ovl_gi_beg; gi < ovl_gi_end; ++gi) {
                    const int lid = (gi / 3) * 4 + (gi % 3);
                    const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                    const std::array<DirectTpcTensor, 13> ts_gc = {
                        t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, uint32_t(ovl_cmt_T_ver)),
                        t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, uint32_t(ovl_cmt_T_ver)),
                        t3d(dec_v2->all_gdn_conv,             DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                        t3d(dec_v2->all_gdn_conv,             DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                        t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM, 4u),
                        t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                        t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                        t4d(dec_v2->all_gdn_rec_bf16,         DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                        t4d(dec_v2->all_gdn_rec_bf16,         DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                        t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, uint32_t(ovl_cmt_T_ver)),
                        t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                        t1d(dec_sram_.mtp_pos_slots + 1536ull, DType::I32, 16u),
                        t1d(dec_sram_.mtp_pos_slots + 1792ull, DType::I32, 16u),
                    };
                    const uint32_t rot_off = uint32_t((gi % 3) * 8);
                    const std::array<uint32_t, 5> srfs_gc = {
                        uint32_t(ovl_cmt_T_ver), (qkvz_fp8 ? 1u : 0u) | 2u, uint32_t(gi), rot_off, 1u
                    };
                    const int g_wait = waited_w ? -1 : w_sob;
                    const int g_sig  = (gi + 1 == ovl_gi_end) ? sig_sob : -1;
                    add_tpc_tr(opl, osb, dec_v2->v4_gdn_commit_batch_bf16, ts_gc, srfs_gc, 24u, 24u, g_wait, g_sig);
                    waited_w = true;
                }
                if (ovl_do_ple) {
                    const auto& pw = resident_.weights.layers[PLE_LAYER].ple;
                    const int s_ple = osb.alloc();
                    const std::array<DirectTpcTensor, 12> ts_ple = {
                        t2d(spec_buf_.ver_ple_xin,            DType::BF16, HC_DIM, uint32_t(ovl_cmt_T_ver)),
                        t2d(spec_buf_.ver_ple_k,              DType::BF16, HC_DIM, uint32_t(ovl_cmt_T_ver)),
                        t2d(spec_buf_.ver_ple_v,              DType::BF16, H,      uint32_t(ovl_cmt_T_ver)),
                        t3d(dec_v2->all_ple_conv,             DType::BF16, HC_DIM, 9u, dec_v2->max_slots),
                        t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                        t2d(spec_buf_.ver_ple_out,            DType::BF16, HC_DIM, uint32_t(ovl_cmt_T_ver)),
                        t3d(spec_buf_.tmp_ple_conv,           DType::BF16, HC_DIM, 9u, 1u),
                        t1d(dec_sram_.mtp_pos_slots + 1536ull, DType::I32, 16u),
                        t1d(dec_sram_.mtp_pos_slots + 1792ull, DType::I32, 16u),
                    };
                    const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(ovl_cmt_T_ver), 2u};
                    add_tpc_tr(opl, osb, dec_v2->v3_ple_batch, ts_ple, srfs_rep, 12u, 24u, waited_w ? -1 : w_sob, s_ple);
                    const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(ovl_cmt_T_ver), 1u};
                    add_tpc_tr(opl, osb, dec_v2->v3_ple_batch, ts_ple, srfs_cp,  9u,  24u, s_ple, sig_sob);
                }
            };
        }
        emit_mtp_lm_head_argmax(
            *pl, sb, mw, kb_, mme_, dec_sram_,
            /*T_out=*/1u, /*R_out=*/1u, lm_fp8, mtp_slices,
            tok_out_addr, s_fmx, -1, aux_src, aux_dst, ovl_fn,
            use_tk64_plan ? dec_v2->topk64_bf16 : 0ull,
            use_tk64_plan ? slot.topk64_out_bundle : 0ull,
            use_tk64_plan ? kTagTkOutVals : -1,
            use_tk64_plan ? kTagTkOutIds : -1,
            use_tk64_plan ? kTagTkOutStats : -1);
    }

    pl->prepare();
    if (!pl->is_host_code()) pl->pin_shadow();
    DirectPlan* raw = pl.get();
    mtp_fast_plans_.emplace(key, FastMtpPlanEntry{std::move(pl), std::move(comp_k_patches), slot.slot_id});
    return raw;
}

double Qwen4ModelEngine::mtp_prefill_and_draft(int slot_id,
                                               const int32_t* shifted_tokens,
                                               int T_new,
                                               int K_draft,
                                               int32_t* out_draft_ids,
                                               uint64_t d_target_mh_addr,
                                               const SamplingParams* sp,
                                               SparseProbDist* out_draft_dists,
                                               std::span<const int32_t> history_tokens) {
    validate_slot(slot_id);
    if (!cfg_.allocate_mtp_kv) {
        throw std::logic_error("mtp_prefill_and_draft: MTP KV cache not allocated (cfg.allocate_mtp_kv == false)");
    }
    if (T_new < 1 || K_draft < 1 || K_draft > 5) {
        throw std::invalid_argument("mtp_prefill_and_draft: invalid T_new=" + std::to_string(T_new) +
                                    " K_draft=" + std::to_string(K_draft));
    }
    auto& slot = slots_[size_t(slot_id)];
    const double t0 = now_us();
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    // MTP only touches `slot.mtp_*` (QSA+MoE), never GDN state — do NOT flush lazy GDN!
    auto* dec_v2 = get_decode_v2(rt_.get());
    ensure_sram_pins_valid(dec_v2, slots_, gdn_bf16_active_);

    const bool consume_ovl_cmt = fast_decode_6c_active_ && pending_mtp_commit_.active &&
                                 pending_mtp_commit_.slot_id == slot_id && T_new <= 8 && K_draft >= 2 &&
                                 dec_v2 != nullptr && dec_v2->v4_gdn_commit_batch_bf16 != 0ull;
    int ovl_cmt_T_ver = 0;
    int ovl_cmt_acc   = 0;
    if (consume_ovl_cmt) {
        ovl_cmt_T_ver = pending_mtp_commit_.T_verified;
        ovl_cmt_acc   = pending_mtp_commit_.accepted_count;
        pending_mtp_commit_ = PendingMtpCommit{};
    } else if (pending_mtp_commit_.active) {
        flush_pending_mtp_commit();
    }

    const uint64_t mh_base = (d_target_mh_addr != 0ull) ? d_target_mh_addr : spec_buf_.ver_final_mh;

    if (fast_decode_6c_active_) {
        const auto* emb_base = static_cast<const uint16_t*>(full_loader_->host_ptr("embed_tokens.bf16"));
        const bool gpu_emb_multi = (dec_v2 != nullptr && dec_v2->v8_mtp_batch_ops != 0ull);

        // 1. If T_new > 8 (initial prompt prefill), advance prefix chunks of 16/8 until remaining `<= 8`!
        int done = 0;
        while (T_new - done > 8) {
            const int rem = T_new - done;
            const bool over_128k = (slot.mtp_kv_pos + uint32_t(rem) > 131072u);
            const int c = (!over_128k && rem > 16) ? 16 : 8;
            const uint32_t uc = uint32_t(c);
            const uint32_t R_mme = decode_mme_bucket(uc);
            std::array<int32_t, 16> pad_pos{};
            for (uint32_t i = 0; i < R_mme; ++i) {
                pad_pos[i] = (i < uc) ? int32_t(slot.mtp_kv_pos + i) : -1;
            }
            if (gpu_emb_multi) {
                const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                    {shifted_tokens + done, dec_sram_.tok_ids_in,    uint64_t(uc) * 4ull},
                    {pad_pos.data(),        dec_sram_.mtp_pos_slots, uint64_t(R_mme) * 4ull},
                }};
                rt_->upload_batch_sync(ups);
            } else {
                for (uint32_t i = 0; i < R_mme; ++i) {
                    const int32_t tid = (i < uc) ? shifted_tokens[done + int(i)] : shifted_tokens[done + c - 1];
                    std::memcpy(h_mtp_emb_scratch_.data() + size_t(i) * H, emb_base + size_t(tid) * H, H * sizeof(uint16_t));
                }
                const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                    {h_mtp_emb_scratch_.data(), dec_sram_.mtp_e_init,    uint64_t(R_mme) * H * 2ull},
                    {pad_pos.data(),            dec_sram_.mtp_pos_slots, uint64_t(R_mme) * 4ull},
                }};
                rt_->upload_batch_sync(ups);
            }
            rt_->copy_sync(mh_base + uint64_t(done) * HC_DIM * 2ull, dec_sram_.mtp_h_in, uint64_t(uc) * HC_DIM * 2ull);
            const uint32_t idx_t = idx_tiles_for_pos(slot.mtp_kv_pos + uc - 1u, 4096u);
            DirectPlan* pl = get_or_build_fast_mtp_plan(slot, uc, idx_t, /*gpu_emb=*/gpu_emb_multi,
                                                        /*run_lm=*/false, /*mh_ver=*/false, /*step=*/0);
            (void)pl->run();
            slot.mtp_kv_pos += uc;
            done += c;
        }

        // 2. Final chunk (`1 <= c <= 8`) + ALL `K_draft - 1` autoregressive steps in ONE `rt_->run_chain()`!
        //    - ZERO inter-step host roundtrips!
        //    - ZERO `copy_sync` on decode rounds (`mh_base == spec_buf_.ver_final_mh && done == 0`)!
        //    - ZERO host embed memcpy when `v8_mtp_batch_ops` is loaded!
        //    - Step k reads draft[k-1] directly from SRAM `mtp_draft_toks[k-1]`!
        const uint32_t c = uint32_t(T_new - done);
        const uint32_t max_pos0 = slot.mtp_kv_pos + c - 1u;
        uint32_t idx0 = idx_tiles_for_pos(max_pos0, 4096u);
        if (idx0 == 0u && max_pos0 >= 256u) idx0 = 0x8000u;
        uint32_t R_mme = decode_mme_bucket(c);
        if (R_mme == 6u && (idx0 & 0x7FFFu) > 8u) {
            auto* oi_r6 = get_opt_idx_decode(rt_.get());
            if (!(oi_r6 && oi_r6->available && oi_r6->mme_idx.has("idx_score_bf16_R6_W16384"))) R_mme = 8u;
        }
        const bool mh_ver_direct = (done == 0 && mh_base == spec_buf_.ver_final_mh);
        const bool use_gpu_emb0  = (c == 1u) || gpu_emb_multi;

        // Prepare ALL K_draft position slots + Step 0 token/embedding in ONE upload_batch_sync!
        std::array<std::array<int32_t, 16>, 6> pos_bufs{};
        for (uint32_t i = 0; i < R_mme; ++i) {
            pos_bufs[0][i] = (i < c) ? int32_t(slot.mtp_kv_pos + i) : -1;
        }
        for (int k = 1; k < K_draft; ++k) {
            pos_bufs[size_t(k)][0] = int32_t(slot.mtp_kv_pos + c + uint32_t(k - 1));
        }

        std::array<int32_t, 16> ovl_sids_u{}, ovl_accs_u{};
        std::vector<DirectRuntime::UploadSpan> ups;
        ups.reserve(size_t(K_draft) + 3u);
        if (use_gpu_emb0) {
            ups.push_back({shifted_tokens + done, dec_sram_.tok_ids_in, uint64_t(c) * 4ull});
        } else {
            for (uint32_t i = 0; i < R_mme; ++i) {
                const int32_t tid = (i < c) ? shifted_tokens[done + int(i)] : shifted_tokens[done + int(c) - 1];
                std::memcpy(h_mtp_emb_scratch_.data() + size_t(i) * H, emb_base + size_t(tid) * H, H * sizeof(uint16_t));
            }
            ups.push_back({h_mtp_emb_scratch_.data(), dec_sram_.mtp_e_init, uint64_t(R_mme) * H * 2ull});
        }
        ups.push_back({pos_bufs[0].data(), dec_sram_.mtp_pos_slots, uint64_t(R_mme) * 4ull});
        for (int k = 1; k < K_draft; ++k) {
            ups.push_back({pos_bufs[size_t(k)].data(), dec_sram_.mtp_pos_slots + uint64_t(k) * 256ull, 4ull});
        }
        if (ovl_cmt_T_ver > 0) {
            ovl_sids_u[0] = int32_t(slot_id);
            ovl_accs_u[0] = int32_t(ovl_cmt_acc);
            ups.push_back({ovl_sids_u.data(), dec_sram_.mtp_pos_slots + 1536ull, 64ull});
            ups.push_back({ovl_accs_u.data(), dec_sram_.mtp_pos_slots + 1792ull, 64ull});
        }
        rt_->upload_batch_sync(ups);

        if (!mh_ver_direct) {
            rt_->copy_sync(mh_base + uint64_t(done) * HC_DIM * 2ull, dec_sram_.mtp_h_in, uint64_t(c) * HC_DIM * 2ull);
        }

        // Step 0 overlaps PLE commit only (~25 us), Steps 1..K_draft-1 split the 30 GDN layers evenly
        // (~65 us/step at K=5), keeping PLE and GDN cleanly separated in disjoint plans (100% bit-exact!).
        const bool do_stoch_q = (sp != nullptr && sp->temperature > 0.0f && out_draft_dists != nullptr &&
                                 dec_v2 != nullptr && dec_v2->topk64_bf16 != 0ull && slot.topk64_out_bundle != 0ull);
        const int n_gdn   = int(Qwen4Dims::NUM_GDN_LAYERS);
        const int g_steps = std::max(1, K_draft - 1);

        if (do_stoch_q) {
            // BF16 Drop 3 Port: Stochastic Top-64 MTP `q_draft` sampling (exact `min(1, p/q)` rejection sampling!).
            // Keeps greedy (`temp==0`) on the zero-roundtrip 1-chain path; at `T>0`, downloads 512 B Top-64 per step,
            // samples `d_k ~ q_k`, and feeds `d_k` into step k+1 while STILL overlapping PLE + 30x GDN commit!
            const bool has_pen = (sp->presence_penalty != 0.0f || sp->repetition_penalty != 1.0f);
            std::vector<int32_t> roll_hist;
            if (has_pen) {
                roll_hist.assign(history_tokens.begin(), history_tokens.end());
                roll_hist.reserve(roll_hist.size() + size_t(K_draft));
            }
            auto splitmix64_u01 = [](uint64_t x) noexcept -> double {
                x += 0x9e3779b97f4a7c15ull;
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
                x = x ^ (x >> 31);
                return double(x >> 11) * (1.0 / 9007199254740992.0);
            };
            std::array<float, 64>   tk_vals{};
            std::array<int32_t, 64> tk_ids{};
            const std::array<DirectRuntime::DownloadSpan, 2> dls_tk = {{
                {slot.topk64_out_bundle + kGpuTopK64ValsOff, tk_vals.data(), 64ull * 4ull},
                {slot.topk64_out_bundle + kGpuTopK64IdsOff,  tk_ids.data(),  64ull * 4ull},
            }};

            for (int k = 0; k < K_draft; ++k) {
                DirectPlan* pl = nullptr;
                if (k == 0) {
                    pl = get_or_build_fast_mtp_plan(slot, c, idx0, /*gpu_emb=*/use_gpu_emb0,
                                                    /*run_lm=*/true, mh_ver_direct, /*step=*/0,
                                                    ovl_cmt_T_ver, 0, 0, ovl_cmt_T_ver > 0, /*emit_topk64=*/true);
                } else {
                    const uint32_t max_posk = slot.mtp_kv_pos + c + uint32_t(k - 1);
                    uint32_t idxk = idx_tiles_for_pos(max_posk, 4096u);
                    if (idxk == 0u && max_posk >= 256u) idxk = 0x8000u;
                    const int gb = (ovl_cmt_T_ver > 0) ? (((k - 1) * n_gdn) / g_steps) : 0;
                    const int ge = (ovl_cmt_T_ver > 0) ? ((k * n_gdn) / g_steps) : 0;
                    const int32_t prev_d = out_draft_ids[k - 1];
                    const std::array<DirectRuntime::UploadSpan, 1> up_d = {{
                        {&prev_d, dec_sram_.mtp_draft_toks + uint64_t(k - 1) * 256ull, 4ull},
                    }};
                    rt_->upload_batch_sync(up_d);
                    pl = get_or_build_fast_mtp_plan(slot, 1u, idxk, /*gpu_emb=*/true,
                                                    /*run_lm=*/true, /*mh_ver=*/false, /*step=*/k,
                                                    (ge > gb) ? ovl_cmt_T_ver : 0, gb, ge, false, /*emit_topk64=*/true);
                }
                (void)pl->run();
                rt_->download_batch_sync(dls_tk);
                SparseProbDist q = build_filtered_dist_topk(
                    tk_ids.data(), tk_vals.data(), int(kGpuTopK64K), *sp,
                    has_pen ? std::span<const int32_t>(roll_hist) : std::span<const int32_t>{},
                    /*penalties_already_applied=*/false);
                q.sort_by_id();
                const uint64_t rng_key = sp->seed ^ 0x517cc1b727220a95ull ^
                                         (uint64_t(slot.mtp_kv_pos + c + uint32_t(k)) * 0x9e3779b97f4a7c15ull);
                const int32_t d_k = q.sample(splitmix64_u01(rng_key));
                out_draft_ids[k]   = d_k;
                out_draft_dists[k] = std::move(q);
                if (has_pen) roll_hist.push_back(d_k);
            }
            slot.mtp_kv_pos += c;
            return now_us() - t0;
        }

        std::vector<DirectPlan*> chain;
        chain.reserve(size_t(K_draft));
        chain.push_back(get_or_build_fast_mtp_plan(slot, c, idx0, /*gpu_emb=*/use_gpu_emb0,
                                                   /*run_lm=*/true, mh_ver_direct, /*step=*/0,
                                                   ovl_cmt_T_ver, 0, 0, ovl_cmt_T_ver > 0));
        for (int k = 1; k < K_draft; ++k) {
            const uint32_t max_posk = slot.mtp_kv_pos + c + uint32_t(k - 1);
            uint32_t idxk = idx_tiles_for_pos(max_posk, 4096u);
            if (idxk == 0u && max_posk >= 256u) idxk = 0x8000u;
            const int gb = (ovl_cmt_T_ver > 0) ? (((k - 1) * n_gdn) / g_steps) : 0;
            const int ge = (ovl_cmt_T_ver > 0) ? ((k * n_gdn) / g_steps) : 0;
            chain.push_back(get_or_build_fast_mtp_plan(slot, 1u, idxk, /*gpu_emb=*/true,
                                                       /*run_lm=*/true, /*mh_ver=*/false, /*step=*/k,
                                                       (ge > gb) ? ovl_cmt_T_ver : 0, gb, ge, false));
        }

        if (chain.size() == 1u) {
            (void)chain[0]->run();
        } else {
            (void)rt_->run_chain(chain);
        }
        slot.mtp_kv_pos += c;

        // Download ALL K_draft predicted token IDs in ONE batch!
        std::vector<DirectRuntime::DownloadSpan> dls;
        dls.reserve(size_t(K_draft));
        for (int k = 0; k < K_draft; ++k) {
            dls.push_back({dec_sram_.mtp_draft_toks + uint64_t(k) * 256ull, &out_draft_ids[k], 4ull});
        }
        rt_->download_batch_sync(dls);
        return now_us() - t0;
    }

    // Legacy fallback when fast_decode_6c_active_ == false
    // 1. Advance MTP KV cache on all `T_new` newly committed (shifted_token, target_multi_hidden) pairs
    int done = 0;
    int32_t draft0 = -1;
    static constexpr std::array<int, 6> kMtpChunks = {16, 8, 6, 5, 4, 1};
    while (done < T_new) {
        const int rem = T_new - done;
        int c = 1;
        for (int b : kMtpChunks) {
            if (b <= rem) { c = b; break; }
        }
        const bool is_last = (done + c == T_new);
        const bool gpu_emb = (c == 1);
        run_mtp_chunk(slot,
                      shifted_tokens + done,
                      uint32_t(c),
                      slot.mtp_kv_pos,
                      mh_base + uint64_t(done) * HC_DIM * 2ull,
                      gpu_emb,
                      is_last,
                      is_last ? &draft0 : nullptr,
                      nullptr);
        slot.mtp_kv_pos += uint32_t(c);
        done += c;
    }
    out_draft_ids[0] = draft0;

    // 2. Autoregressively draft steps 1 .. K_draft - 1 (without advancing committed `slot.mtp_kv_pos`,
    //    so speculative MTP KV slots are automatically overwritten on the next round!)
    int32_t prev_tok = draft0;
    for (int k = 1; k < K_draft; ++k) {
        int32_t next_tok = -1;
        run_mtp_chunk(slot,
                      &prev_tok,
                      1u,
                      slot.mtp_kv_pos + uint32_t(k - 1),
                      dec_sram_.mtp_h_in,  // ALREADY in SRAM from previous step!
                      /*gpu_embed_t1=*/true,
                      /*run_lm_head_last=*/true,
                      &next_tok,
                      nullptr);
        out_draft_ids[k] = next_tok;
        prev_tok = next_tok;
    }

    return now_us() - t0;
}

bool Qwen4ModelEngine::has_fast_mtp_kv_prefill() const noexcept {
    if (!cfg_.allocate_mtp_kv || !fast_decode_6c_active_) return false;
    const auto* dv2 = get_decode_v2(rt_.get());
    return (dv2 != nullptr && dv2->v8_mtp_batch_ops != 0ull &&
            mme_.has("mtp_fc_bf16_R2048") && mme_.has("mtp_fc_4x_bf16_R2048"));
}

void Qwen4ModelEngine::run_prefill_mtp_kv_only(Qwen4SlotState& slot,
                                               const int32_t* shifted_tokens,
                                               uint64_t h_in_base,
                                               uint32_t pos_start,
                                               uint32_t n_real) {
    if (n_real == 0u) return;
    const auto* dec_v2 = get_decode_v2(rt_.get());
    if (!dec_v2 || dec_v2->v8_mtp_batch_ops == 0ull) {
        throw std::runtime_error("run_prefill_mtp_kv_only: v8_mtp_batch_ops not loaded");
    }

    const auto& mw  = resident_.weights;
    const auto& mtp = mw.mtp;
    const auto& lw  = mtp.layer;
    const auto& qw  = lw.qsa;

    const uint32_t mtp_kv_cap   = cfg_.kv_cap;
    const uint32_t mtp_comp_cap = mtp_kv_cap / QSA_IDX_RATIO;
    const bool hc1_dn_fp8       = cfg_.use_fp8_hc_down && use_fp8_core_ && lw.attn_hc.down.has_fp8();
    const bool qkv_fp8          = use_fp8_core_ && qw.qkv.has_fp8();

    // Disjoint scratch buffers inside PrefillHbmWorkspace (sized for T <= 2048!)
    const uint64_t x_norm_s_buf = pf_hbm_.router_logits;                    // 2 MiB >= 64 * 2048 * 4 (512 KiB)
    const uint64_t u_s_buf      = pf_hbm_.router_logits + 1024ull * 1024ull; // 1 MiB >= 64 * 2048 * 4 (512 KiB)
    const uint64_t dummy_hbm    = slot.mtp_k;

    auto get_or_build_kv_plan = [&](uint32_t R) -> DirectPlan& {
        auto it = mtp_kv_pf_plans_.find(R);
        if (it != mtp_kv_pf_plans_.end()) return *it->second;

        // CRITICAL: Prefill overwrites Decode SRAM (`sram_pins_dirty_ = true`), so NEVER remap HBM weights
        // into Decode SRAM pins inside prefill-time MTP KV plans! Read all MTP weights directly from HBM!
        struct SramPinDisableGuard {
            const std::unordered_map<uint64_t, uint64_t>* prev;
            SramPinDisableGuard() noexcept : prev(g_sram_pin_map_ptr) { g_sram_pin_map_ptr = nullptr; }
            ~SramPinDisableGuard() noexcept { g_sram_pin_map_ptr = prev; }
        } no_sram_pins;

        const std::string rtag = "_R" + std::to_string(R);
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_host_code(true);
        SobBook sb;

        // Patch tags: 0=h_in, 1=x_mtp_buf, 2=mtp_k, 3=mtp_v, 4=mtp_raw_k, 5=mtp_comp_k
        const int s_emb = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts_emb = {
                t1d(pf_hbm_.tok_ids,      DType::I32,  R),
                t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                t1d(pf_hbm_.positions,    DType::I32,  R),
                t2d(pf_hbm_.dummy_s,      DType::BF16, HC_DIM, 1u),
                t2d(pf_hbm_.dummy_s,      DType::BF16, HC_DIM, 1u),
                t2d(pf_hbm_.ple_e,        DType::BF16, H, R),
                t2d(pf_hbm_.attn_gated,   DType::BF16, Qwen4Dims::QSA_Q_DIM, R),
            };
            const std::array<uint32_t, 3> srf_emb = {0u /*op=embed*/, 1u /*clamp_oob*/, 1u /*n_parts*/};
            add_tpc_tr(*pl, sb, dec_v2->v8_mtp_batch_ops, ts_emb, srf_emb, R, 24u, -1, s_emb);
        }

        const int s_pn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts_pn = {
                t2d(pf_hbm_.ple_e,            DType::BF16, H,      R),
                t2d(pf_hbm_.x_a,              DType::BF16, HC_DIM, R),
                t1d(mtp.pre_fc_norm_emb.addr, DType::F32,  H),
                t1d(mtp.pre_fc_norm_hid.addr, DType::F32,  HC_DIM),
                t2d(pf_hbm_.attn_in,          DType::BF16, H,      R),
                t2d(pf_hbm_.x_norm,           DType::BF16, HC_DIM, R),
            };
            const std::array<int, 6> pn_tags = {-1, 0, -1, -1, -1, -1};
            const std::array<uint32_t, 3> srf_pn = {1u, f32_bits(kEps), 24u};
            add_tpc_tr(*pl, sb, kb_.mtp_pre_norm, ts_pn, srf_pn, 24u, 24u, s_emb, s_pn, pn_tags);
        }

        const int s_fc = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_bf16" + rtag),    pf_hbm_.attn_in, mtp.fc_emb.addr, pf_hbm_.block_out, s_pn, s_fc);
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_4x_bf16" + rtag), pf_hbm_.x_norm,  mtp.fc_hid.addr, pf_hbm_.hc_up,     -1,   s_fc);

        const int s_ab = sb.alloc();
        {
            const std::array<DirectTpcTensor, 3> ts_ab = {
                t2d(pf_hbm_.block_out, DType::BF16, H,      R),
                t2d(pf_hbm_.hc_up,     DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.x_b,       DType::BF16, HC_DIM, R),
            };
            const std::array<int, 3> ab_tags = {-1, -1, 1};
            const std::array<uint32_t, 1> srf_ab = {24u};
            add_tpc_tr(*pl, sb, kb_.mtp_add_bcast, ts_ab, srf_ab, 24u, 24u, s_fc, s_ab, ab_tags);
        }

        const int s_hc1_n = sb.alloc();
        {
            const bool bp = !hc1_dn_fp8;
            const uint32_t fl = 2u | (hc1_dn_fp8 ? 4u : 0u) | (bp ? 16u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(pf_hbm_.x_b,          DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.block_out,    DType::BF16, H,      R),
                t2d(pf_hbm_.alpha1,       DType::F32,  64u,    R),
                t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(pf_hbm_.dummy_s,      DType::F32,  H),
                t2d(pf_hbm_.x_b,          DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.x_norm,       DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.dummy_f8,     DType::F8,   HC_DIM, R),
                t2d(x_norm_s_buf,         DType::F32,  64u,    R),
            };
            const std::array<int, 9> n_tags = {1, -1, -1, -1, -1, 1, -1, -1, -1};
            const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * R) : R, 24u, s_ab, s_hc1_n, n_tags);
        }

        const int s_hc1_dn = sb.alloc();
        if (hc1_dn_fp8) {
            add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), pf_hbm_.dummy_f8, lw.attn_hc.down.w.addr, pf_hbm_.z_low, s_hc1_n, s_hc1_dn);
        } else {
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), pf_hbm_.x_norm, lw.attn_hc.down.bf16.addr, pf_hbm_.z_low, s_hc1_n, s_hc1_dn);
        }

        const int s_hc1_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(pf_hbm_.z_low,    DType::BF16, HC_LOWRANK, R),
                t2d(x_norm_s_buf,     DType::F32,  64u,        R),
                t1d(hc1_dn_fp8 ? lw.attn_hc.down.s_int.addr : pf_hbm_.dummy_s, DType::F32, HC_LOWRANK),
                t2d(pf_hbm_.z_low,    DType::BF16, HC_LOWRANK, R),
                t2d(pf_hbm_.dummy_f8, DType::F8,   HC_LOWRANK, R),
                t2d(pf_hbm_.dummy_s,  DType::F32,  64u,        R),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc1_dn_fp8 ? 1u : 0u};
            add_tpc_tr(*pl, sb, kb_.hc_silu_div4, ts, srfs, R, 24u, s_hc1_dn, s_hc1_si);
        }

        const int s_hc1_up = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), pf_hbm_.z_low, lw.attn_hc.up.bf16.addr, pf_hbm_.hc_up, s_hc1_si, s_hc1_up);

        const int s_hc1_mx = sb.alloc();
        {
            const bool tp = !qkv_fp8;
            const uint32_t fl = (qkv_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(pf_hbm_.hc_up,    DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.x_norm,   DType::BF16, HC_DIM, R),
                t2d(pf_hbm_.dummy_s,  DType::F32,  64u,    R),
                t1d(pf_hbm_.dummy_s,  DType::F32,  HC_DIM),
                t2d(pf_hbm_.attn_in,  DType::BF16, H,      R),
                t2d(pf_hbm_.attn_f8,  DType::F8,   H,      R),
                t2d(u_s_buf,          DType::F32,  64u,    R),
            };
            const std::array<uint32_t, 1> srfs = {fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * R) : R, 24u, s_hc1_up, s_hc1_mx);
        }

        const int s_qkv = sb.alloc();
        if (qkv_fp8) {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_f8" + rtag), pf_hbm_.attn_f8, qw.qkv.w.addr, pf_hbm_.qkvg, s_hc1_mx, s_qkv);
        } else {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_bf16" + rtag), pf_hbm_.attn_in, qw.qkv.bf16.addr, pf_hbm_.qkvg, s_hc1_mx, s_qkv);
        }
        add_mme_tr(*pl, sb, mme_.get("qsa_idx_qk_bf16" + rtag), pf_hbm_.attn_in, qw.idx_qk.addr, pf_hbm_.idx_qk, -1, s_qkv);

        // Scatter exact RoPE K, V (zero-scale FP8), raw_k, and comp_k into slot.mtp_* (skips pos < 0)!
        {
            const std::array<DirectTpcTensor, 16> ts_pre = {
                t2d(pf_hbm_.qkvg,        DType::BF16, QSA_QKV_G_DIM, R),
                t1d(qw.q_norm.addr,      DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,      DType::F32,  QSA_D),
                t2d(d_rope_.addr(),      DType::F32,  QSA_ROPE_DIM,  cfg_.kv_cap),
                t1d(pf_hbm_.positions,   DType::I32,  R),
                t4d(pf_hbm_.q_grp,       DType::BF16, QSA_D, QSA_GRP, R, QSA_HKV),
                t3d(dummy_hbm,           kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t3d(dummy_hbm,           kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t2d(pf_hbm_.idx_qk,      DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, R),
                t1d(qw.idx_q_norm.addr,  DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr,  DType::F32,  QSA_IDX_D),
                t3d(pf_hbm_.idx_q,       DType::BF16, QSA_IDX_D, QSA_IDX_HQ, R),
                t2d(dummy_hbm,           DType::BF16, QSA_IDX_D, mtp_kv_cap),
                t2d(dummy_hbm,           DType::BF16, QSA_IDX_D, mtp_comp_cap),
                t2d(u_s_buf,             DType::F32,  64u, R),
                t1d(qkv_fp8 ? qw.qkv.s.addr : pf_hbm_.dummy_s, DType::F32, QSA_QKV_G_DIM),
            };
            const std::array<int, 16> pre_tags = {
                -1, -1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, 4, 5, -1, -1
            };
            const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_qsa_pre, ts_pre, srf_pre, 24u * R, 24u, s_qkv, -1, pre_tags);
        }

        pl->prepare();
        if (!pl->is_host_code()) pl->pin_shadow();
        auto* raw = pl.get();
        mtp_kv_pf_plans_.emplace(R, std::move(pl));
        return *raw;
    };

    const uint64_t x_mtp_buf = (h_in_base == pf_hbm_.x_a) ? pf_hbm_.x_b : pf_hbm_.x_a;
    std::vector<int32_t> tok_buf(2048u, 0);
    std::vector<int32_t> pos_buf(2048u, -1);

    uint32_t off = 0u;
    while (off < n_real) {
        const uint32_t rem = n_real - off;
        uint32_t R = 2048u;
        uint32_t sub_n = 2048u;
        if (rem >= 2048u) {
            R = 2048u;
            sub_n = 2048u;
        } else {
            sub_n = rem;
            for (uint32_t b : {128u, 256u, 512u, 1024u, 2048u}) {
                if (b >= rem) { R = b; break; }
            }
        }
        const int32_t pad_tok = shifted_tokens[off + sub_n - 1u];
        for (uint32_t i = 0u; i < R; ++i) {
            tok_buf[i] = (i < sub_n) ? shifted_tokens[off + i] : pad_tok;
            pos_buf[i] = (i < sub_n) ? int32_t(pos_start + off + i) : -1;
        }
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {tok_buf.data(), pf_hbm_.tok_ids,   uint64_t(R) * 4ull},
            {pos_buf.data(), pf_hbm_.positions, uint64_t(R) * 4ull},
        }};
        rt_->upload_batch_sync(ups);

        DirectPlan& pl = get_or_build_kv_plan(R);
        pl.patch_addr(0, h_in_base + uint64_t(off) * HC_DIM * 2ull);
        pl.patch_addr(1, x_mtp_buf);
        pl.patch_addr(2, slot.mtp_k);
        pl.patch_addr(3, slot.mtp_v);
        pl.patch_addr(4, slot.mtp_raw_k);
        pl.patch_addr(5, slot.mtp_comp_k);
        if (!pl.is_host_code()) {
            DirectPlan* ptr = &pl;
            rt_->flush_patches(std::span<DirectPlan* const>(&ptr, 1));
        } else {
            __sync_synchronize();
        }
        (void)pl.run();
        off += sub_n;
    }
    slot.mtp_kv_pos = pos_start + n_real;
}

// =============================================================================
// DFlash2 Context Update & Parallel Block-8 Drafting
// =============================================================================

double Qwen4ModelEngine::dflash2_update_and_draft_lane(int slot_id,
                                                       int lane_row_off,
                                                       int n_accepted,
                                                       int32_t anchor_token,
                                                       int32_t out_draft_ids[7],
                                                       uint32_t ctx_start_pos) {
    validate_slot(slot_id);
    if (!dflash2_) {
        throw std::runtime_error("dflash2_update_and_draft called with DFlash2 disabled!");
    }
    auto& slot = slots_[size_t(slot_id)];
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    dflash2_->select_slot(uint32_t(slot_id));
    const double t0 = now_us();

    std::array<int32_t, 7> draft{};
    if (n_accepted > 0) {
        if (n_accepted > 8) {
            throw std::invalid_argument("dflash2_update_and_draft: n_accepted must be <= 8");
        }
        const uint32_t start_p = (ctx_start_pos == UINT32_MAX) ? slot.dflash_ctx_len : ctx_start_pos;
        auto* dec_v2 = get_decode_v2(rt_.get());
        if (dec_v2 && dec_v2->use_v3_df_tap_gather && dec_v2->v3_df_tap_gather != 0ull) {
            // Decode V7: Fuse 24-TPC tap_gather + ctx_kv + 5L body + 4-tile SRAM head into ONE upload + ONE run_chain!
            std::array<int32_t, 32> tap_meta{};
            tap_meta[0] = lane_row_off;
            tap_meta[1] = n_accepted;
            const uint64_t meta_sram = dec_sram_.mtp_pos_slots + 768ull;
            const uint32_t pkey = (1u << 8) | uint32_t(n_accepted);
            auto it = dec_v2->df_tap_plans.find(pkey);
            if (it == dec_v2->df_tap_plans.end()) {
                auto pl = std::make_unique<DirectPlan>(*rt_);
                SobBook sb;
                const std::array<DirectTpcTensor, 7> ts = {
                    t2d(dec_sram_.tap_u[0],        DType::BF16, H, 64u),
                    t2d(dec_sram_.tap_u[1],        DType::BF16, H, 64u),
                    t2d(dec_sram_.tap_u[2],        DType::BF16, H, 64u),
                    t2d(dec_sram_.tap_u[3],        DType::BF16, H, 64u),
                    t2d(dec_sram_.tap_u[4],        DType::BF16, H, 64u),
                    t2d(meta_sram,                 DType::I32,  4u, 8u),
                    t2d(dflash2_->d_ctx_in_addr(), DType::BF16, DFlash2Dims::kTapDim, 64u),
                };
                const std::array<uint32_t, 2> srfs = {1u, uint32_t(n_accepted)};
                const uint32_t work = uint32_t(n_accepted);
                add_tpc_tr(*pl, sb, dec_v2->v3_df_tap_gather, ts, srfs, work, std::min(24u, work), -1, -1);
                pl->prepare();
                it = dec_v2->df_tap_plans.emplace(pkey, std::move(pl)).first;
            }
            dflash2_->set_next_pre_plan(it->second.get(), tap_meta.data(), meta_sram, 128ull);
            (void)dflash2_->update_and_draft_chained(dflash2_->d_ctx_in_addr(), uint32_t(n_accepted),
                                                     start_p, anchor_token, draft);
            slot.dflash_ctx_len = dflash2_->ctx_len(uint32_t(slot_id));
        } else {
            // Interleave `n_accepted` accepted rows from zero-cost SRAM tap slots `dec_sram_.tap_u[0..4]`
            // starting at `lane_row_off` straight into `dflash2_->d_ctx_in_addr()` (`[n_accepted, 10240]`)!
            std::vector<DirectRuntime::CopySpan> spans;
            spans.reserve(size_t(n_accepted) * 5u);
            const uint64_t dst_base = dflash2_->d_ctx_in_addr();
            for (int t = 0; t < n_accepted; ++t) {
                for (int k = 0; k < 5; ++k) {
                    spans.push_back({
                        dec_sram_.tap_u[size_t(k)] + uint64_t(lane_row_off + t) * H * 2ull,
                        dst_base + (uint64_t(t) * DFlash2Dims::kTapDim + uint64_t(k) * H) * 2ull,
                        uint64_t(H) * 2ull,
                    });
                }
            }
            rt_->copy_batch_sync(spans);
            (void)dflash2_->update_context_kv(dst_base, uint32_t(n_accepted), start_p);
            slot.dflash_ctx_len = dflash2_->ctx_len(uint32_t(slot_id));
            (void)dflash2_->draft_step(anchor_token, slot.dflash_ctx_len, draft);
        }
    } else {
        (void)dflash2_->draft_step(anchor_token, slot.dflash_ctx_len, draft);
    }

    for (int i = 0; i < 7; ++i) out_draft_ids[i] = draft[size_t(i)];
    return now_us() - t0;
}


double Qwen4ModelEngine::dflash2_update_and_draft(int slot_id,
                                                  int n_accepted,
                                                  int32_t anchor_token,
                                                  int32_t out_draft_ids[7],
                                                  uint32_t ctx_start_pos) {
    return dflash2_update_and_draft_lane(slot_id, /*lane_row_off=*/0, n_accepted, anchor_token,
                                         out_draft_ids, ctx_start_pos);
}

double Qwen4ModelEngine::dflash2_update_and_draft_batch(std::span<const BatchDFlash2LaneReq> reqs,
                                                        std::vector<DFlash2BatchLaneOut>& outs) {
    const size_t N = reqs.size();
    outs.assign(N, DFlash2BatchLaneOut{});
    if (N == 0u) return 0.0;
    if (!dflash2_) {
        throw std::runtime_error("dflash2_update_and_draft_batch called with DFlash2 disabled!");
    }

    const double t0 = now_us();
    auto run_serial_one = [&](size_t idx) {
        const auto& r = reqs[idx];
        validate_slot(r.slot_id);
        if (r.skip_draft) {
            if (r.n_accepted > 0) {
                std::array<int32_t, 7> dummy{};
                dflash2_->set_skip_next_draft_step(true);
                (void)dflash2_update_and_draft_lane(r.slot_id, r.lane_row_off, r.n_accepted,
                                                    r.anchor_token, dummy.data(), r.ctx_start_pos);
            }
            return;
        }
        if (r.sampling.enabled && r.sampling.temperature > 0.0f) {
            dflash2_->set_draft_sampling(r.sampling, r.history_tokens);
        } else {
            dflash2_->clear_draft_sampling();
        }
        (void)dflash2_update_and_draft_lane(r.slot_id, r.lane_row_off, r.n_accepted,
                                            r.anchor_token, outs[idx].draft_ids.data(), r.ctx_start_pos);
        if (const SparseProbDist* qd = dflash2_->last_draft_dists(); qd != nullptr) {
            for (size_t k = 0; k < 7; ++k) outs[idx].draft_dists[k] = qd[k];
            outs[idx].has_draft_dists = true;
        }
        if (const float* tp = dflash2_->last_top1_probs(); tp != nullptr) {
            for (size_t k = 0; k < 7; ++k) outs[idx].top1_prob[k] = tp[k];
            outs[idx].has_top1_prob = true;
        }
    };

    if (!dflash2_->batch_ready() || N == 1u) {
        for (size_t i = 0; i < N; ++i) run_serial_one(i);
        return now_us() - t0;
    }

    // Process in chunks of up to `max_lanes` (8 or 16) lanes in ONE batched DFlash2 chain per chunk!
    const size_t max_lanes = std::max<size_t>(1u, dflash2_->max_batch_lanes());
    for (size_t off = 0u; off < N; off += max_lanes) {
        const size_t cnt = std::min<size_t>(max_lanes, N - off);
        if (cnt == 1u) {
            run_serial_one(off);
            continue;
        }
        uint32_t max_acc = 0u;
        for (size_t bi = 0; bi < cnt; ++bi) {
            const auto& r = reqs[off + bi];
            validate_slot(r.slot_id);
            if (r.n_accepted > 8) {
                throw std::invalid_argument("dflash2_update_and_draft_batch: n_accepted > 8");
            }
            if (r.n_accepted > 0) max_acc = std::max(max_acc, uint32_t(r.n_accepted));
        }
        const uint32_t ctx_stride = (max_acc == 0u) ? 0u
                                  : ((max_acc <= 1u) ? 1u
                                  : ((max_acc <= 2u) ? 2u
                                  : ((max_acc <= 4u) ? 4u : 8u)));

        const double t_cp0 = now_us();
        if (ctx_stride > 0u) {
            auto* dec_v2 = get_decode_v2(rt_.get());
            if (dec_v2 && dec_v2->use_v3_df_tap_gather && dec_v2->v3_df_tap_gather != 0ull) {
                std::array<int32_t, 64> tap_meta{};
                for (size_t bi = 0; bi < cnt; ++bi) {
                    tap_meta[bi * 4u + 0u] = reqs[off + bi].lane_row_off;
                    tap_meta[bi * 4u + 1u] = reqs[off + bi].n_accepted;
                }
                const uint64_t meta_sram = dec_sram_.mtp_pos_slots + 768ull;
                const uint32_t pkey = (uint32_t(cnt) << 8) | ctx_stride;
                auto it = dec_v2->df_tap_plans.find(pkey);
                if (it == dec_v2->df_tap_plans.end()) {
                    auto pl = std::make_unique<DirectPlan>(*rt_);
                    SobBook sb;
                    const uint32_t meta_rows = (cnt > 8u) ? 16u : 8u;
                    const std::array<DirectTpcTensor, 7> ts = {
                        t2d(dec_sram_.tap_u[0],        DType::BF16, H, 64u),
                        t2d(dec_sram_.tap_u[1],        DType::BF16, H, 64u),
                        t2d(dec_sram_.tap_u[2],        DType::BF16, H, 64u),
                        t2d(dec_sram_.tap_u[3],        DType::BF16, H, 64u),
                        t2d(dec_sram_.tap_u[4],        DType::BF16, H, 64u),
                        t2d(meta_sram,                 DType::I32,  4u, meta_rows),
                        t2d(dflash2_->d_ctx_in_addr(), DType::BF16, DFlash2Dims::kTapDim, 128u),
                    };
                    const std::array<uint32_t, 2> srfs = {uint32_t(cnt), ctx_stride};
                    const uint32_t work = uint32_t(cnt) * ctx_stride;
                    add_tpc_tr(*pl, sb, dec_v2->v3_df_tap_gather, ts, srfs, work, std::min(24u, work), -1, -1);
                    pl->prepare();
                    it = dec_v2->df_tap_plans.emplace(pkey, std::move(pl)).first;
                }
                // Decode V7: Fuse tap_meta upload + tap_gather plan directly into batch_update_and_draft's run_chain!
                dflash2_->set_next_pre_plan(it->second.get(), tap_meta.data(), meta_sram, uint64_t(cnt) * 16ull);
            } else {
                std::vector<DirectRuntime::CopySpan> spans;
                spans.reserve(cnt * size_t(max_acc) * 5u);
                const uint64_t dst_base = dflash2_->d_ctx_in_addr();
                for (size_t bi = 0; bi < cnt; ++bi) {
                    const auto& r = reqs[off + bi];
                    for (int t = 0; t < r.n_accepted; ++t) {
                        const uint64_t dst_row = uint64_t(bi) * uint64_t(ctx_stride) + uint64_t(t);
                        for (int k = 0; k < 5; ++k) {
                            spans.push_back({
                                dec_sram_.tap_u[size_t(k)] + uint64_t(r.lane_row_off + t) * H * 2ull,
                                dst_base + (dst_row * DFlash2Dims::kTapDim + uint64_t(k) * H) * 2ull,
                                uint64_t(H) * 2ull,
                            });
                        }
                    }
                }
                rt_->copy_batch_sync(spans);
            }
        }
        const double t_cp1 = now_us();

        std::vector<DFlash2BatchLaneReq> df_reqs(cnt);
        for (size_t bi = 0; bi < cnt; ++bi) {
            const auto& r = reqs[off + bi];
            auto& slot = slots_[size_t(r.slot_id)];
            df_reqs[bi].slot_id         = uint32_t(r.slot_id);
            df_reqs[bi].n_accepted      = uint32_t(std::max(0, r.n_accepted));
            df_reqs[bi].ctx_start_pos   = (r.ctx_start_pos == UINT32_MAX) ? slot.dflash_ctx_len : r.ctx_start_pos;
            df_reqs[bi].anchor_token_id = r.anchor_token;
            df_reqs[bi].draft_k         = r.draft_k;
            df_reqs[bi].skip_draft      = r.skip_draft;
            df_reqs[bi].sampling        = r.sampling;
            df_reqs[bi].history_tokens  = r.history_tokens;
        }

        std::vector<DFlash2BatchLaneOut> sub_outs;
        (void)dflash2_->batch_update_and_draft(df_reqs, ctx_stride, sub_outs);
        const double t_df1 = now_us();
        if (const char* pe = std::getenv("QWEN4_BATCH_PROF"); pe && std::atoi(pe) >= 1) {
            std::printf("  [DF-PROF] copy_batch_sync=%.0f us | df_batch_engine=%.0f us | tot=%.0f us (cnt=%zu ctx_stride=%u)\n",
                        t_cp1 - t_cp0, t_df1 - t_cp1, t_df1 - t_cp0, cnt, ctx_stride);
        }

        for (size_t bi = 0; bi < cnt; ++bi) {
            const int sid = reqs[off + bi].slot_id;
            slots_[size_t(sid)].dflash_ctx_len = dflash2_->ctx_len(uint32_t(sid));
            outs[off + bi] = std::move(sub_outs[bi]);
        }
    }
    return now_us() - t0;
}


// =============================================================================
// High-Level Generation Loop (`None`, `Mtp`, `DFlash2`, Greedy & Stochastic!)
// =============================================================================

GenerateStats Qwen4ModelEngine::generate(int slot_id,
                                         const std::vector<int32_t>& prompt_ids,
                                         int max_new_tokens,
                                         const SamplingParams& sp,
                                         SpecMode spec_mode,
                                         int mtp_k,
                                         bool stop_on_eos) {
    validate_slot(slot_id);
    if (prompt_ids.empty() || max_new_tokens <= 0) return {};
    if (spec_mode == SpecMode::DFlash2 && !dflash2_) {
        throw std::runtime_error("generate: SpecMode::DFlash2 requested but DFlash2 is disabled!");
    }
    if (spec_mode == SpecMode::Mtp && (mtp_k < 1 || mtp_k > 5)) {
        throw std::invalid_argument("generate: mtp_k must be in [1..5]");
    }

    reset_slot(slot_id);
    auto& slot = slots_[size_t(slot_id)];
    const bool is_greedy = (sp.temperature <= 0.0f && sp.presence_penalty == 0.0f && sp.repetition_penalty == 1.0f);

    GenerateStats stats;
    stats.generated_tokens.reserve(size_t(max_new_tokens));

    std::vector<int32_t> history = prompt_ids;

    // 1. Prefill prompt
    PrefillResult pf{};
    const bool cap_df = (spec_mode == SpecMode::DFlash2);
    prefill(slot_id, prompt_ids.data(), int(prompt_ids.size()), cap_df, &pf, /*return_logits=*/!is_greedy);
    stats.prefill_ms = pf.elapsed_ms;

    int32_t anchor_tok = is_greedy
        ? pf.next_token_argmax
        : sample_token_bf16(pf.last_logits_bf16.data(), int(V), sp, uint64_t(slot.pos), history);

    stats.generated_tokens.push_back(anchor_tok);
    history.push_back(anchor_tok);
    if (max_new_tokens == 1 || (stop_on_eos && (anchor_tok == EOS_TOKEN_ID || anchor_tok == IM_END_TOKEN_ID))) {
        return stats;
    }

    const double t_dec0 = now_us();

    // -------------------------------------------------------------------------
    // Mode A: Non-Speculative T=1 Decode
    // -------------------------------------------------------------------------
    if (spec_mode == SpecMode::None) {
        StepResult sr{};
        while (int(stats.generated_tokens.size()) < max_new_tokens) {
            const double ts = now_us();
            decode_verify_step(slot_id, &anchor_tok, 1, /*commit_all=*/true, /*capture_dflash_taps=*/false,
                               &sr, /*return_logits=*/!is_greedy);
            stats.target_ms += (now_us() - ts) * 1e-3;
            stats.rounds += 1;

            anchor_tok = is_greedy
                ? sr.argmax_ids[0]
                : sample_token_bf16(sr.logits_bf16.data(), int(V), sp, uint64_t(slot.pos), history);
            stats.generated_tokens.push_back(anchor_tok);
            history.push_back(anchor_tok);
            if (stop_on_eos && (anchor_tok == EOS_TOKEN_ID || anchor_tok == IM_END_TOKEN_ID)) break;
        }
    }
    // -------------------------------------------------------------------------
    // Mode B: MTP Speculative Decoding (`K = mtp_k in 1..5`, `T_verify = K + 1`)
    // -------------------------------------------------------------------------
    else if (spec_mode == SpecMode::Mtp) {
        // Initial MTP prefill on `[prompt[1..end], anchor_tok]` paired with `slot.saved_mh_buf`!
        const int n_mh = int(slot.saved_mh_count);
        const int p_off = int(prompt_ids.size()) - n_mh;
        std::vector<int32_t> shifted0(static_cast<size_t>(n_mh), 0);
        for (int i = 0; i < n_mh - 1; ++i) shifted0[size_t(i)] = prompt_ids[size_t(p_off + i + 1)];
        shifted0[size_t(n_mh - 1)] = anchor_tok;

        std::array<int32_t, 5> drafts{};
        const double td0 = mtp_prefill_and_draft(slot_id, shifted0.data(), n_mh, mtp_k,
                                                 drafts.data(), slot.saved_mh_buf);
        stats.draft_ms += td0 * 1e-3;

        StepResult sr{};
        while (int(stats.generated_tokens.size()) < max_new_tokens) {
            // Always verify full native bucket `K = mtp_k` (`T_ver = K+1`, zero tail-plan rebuild!) and clip emitted tokens.
            const int K = mtp_k;
            std::array<int32_t, 8> ver_toks{};
            ver_toks[0] = anchor_tok;
            for (int i = 0; i < K; ++i) ver_toks[size_t(1 + i)] = drafts[size_t(i)];
            const int T_ver = K + 1;

            const uint64_t base_pos = slot.pos;
            const double tt0 = now_us();
            decode_verify_step(slot_id, ver_toks.data(), T_ver, /*commit_all=*/false,
                               /*capture_dflash_taps=*/false, &sr, /*return_logits=*/!is_greedy);
            stats.target_ms += (now_us() - tt0) * 1e-3;

            SpecVerifyOutput vo = is_greedy
                ? verify_speculative_greedy(drafts.data(), K, sr.argmax_ids.data())
                : verify_speculative_chain_bf16(drafts.data(), K, sr.logits_bf16.data(), int(V),
                                                sp, base_pos + 1ull, nullptr, history);

            const int acc_drafts = vo.accepted_count;  // 0..K
            const int commit_n   = acc_drafts + 1;     // anchor + acc_drafts (1..T_ver)
            stats.commit_ms += commit_speculative(slot_id, commit_n, T_ver) * 1e-3;

            stats.rounds += 1;
            stats.total_proposed_drafts += K;
            stats.total_accepted_drafts += acc_drafts;

            bool hit_eos = false;
            for (int32_t tok : vo.emitted) {
                if (int(stats.generated_tokens.size()) >= max_new_tokens) break;
                stats.generated_tokens.push_back(tok);
                history.push_back(tok);
                if (stop_on_eos && (tok == EOS_TOKEN_ID || tok == IM_END_TOKEN_ID)) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos || int(stats.generated_tokens.size()) >= max_new_tokens) break;

            anchor_tok = vo.bonus_token;

            // Advance MTP on the `commit_n` newly committed pairs:
            //   target_mh = spec_buf_.ver_final_mh[0..commit_n-1]
            //   shifted   = [drafts[0..acc_drafts-1], bonus_token] == vo.emitted[0..commit_n-1]!
            const double td = mtp_prefill_and_draft(slot_id, vo.emitted.data(), commit_n, mtp_k,
                                                    drafts.data(), spec_buf_.ver_final_mh);
            stats.draft_ms += td * 1e-3;
        }
        if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    }
    // -------------------------------------------------------------------------
    // Mode C: DFlash2 Parallel Block-8 Speculative Decoding (`K = 7`, `T_verify = 8`)
    // -------------------------------------------------------------------------
    else if (spec_mode == SpecMode::DFlash2) {
        std::array<int32_t, 7> drafts{};
        // Prefill already populated DFlash2 KV (`slot.dflash_ctx_len == slot.pos`); run initial draft_step!
        stats.draft_ms += dflash2_update_and_draft(slot_id, /*n_accepted=*/0, anchor_tok, drafts.data()) * 1e-3;

        StepResult sr{};
        while (int(stats.generated_tokens.size()) < max_new_tokens) {
            // Always verify full native block `K = 7` (`T_ver = 8`, zero tail-plan rebuild!) and clip emitted tokens.
            const int K = 7;
            std::array<int32_t, 8> ver_toks{};
            ver_toks[0] = anchor_tok;
            for (int i = 0; i < K; ++i) ver_toks[size_t(1 + i)] = drafts[size_t(i)];
            const int T_ver = K + 1;

            const uint32_t old_pos = slot.pos;
            const double tt0 = now_us();
            decode_verify_step(slot_id, ver_toks.data(), T_ver, /*commit_all=*/false,
                               /*capture_dflash_taps=*/true, &sr, /*return_logits=*/!is_greedy);
            stats.target_ms += (now_us() - tt0) * 1e-3;

            SpecVerifyOutput vo = is_greedy
                ? verify_speculative_greedy(drafts.data(), K, sr.argmax_ids.data())
                : verify_speculative_chain_bf16(drafts.data(), K, sr.logits_bf16.data(), int(V),
                                                sp, uint64_t(old_pos) + 1ull, nullptr, history);

            const int acc_drafts = vo.accepted_count;
            const int commit_n   = acc_drafts + 1;
            stats.commit_ms += commit_speculative(slot_id, commit_n, T_ver) * 1e-3;

            stats.rounds += 1;
            stats.total_proposed_drafts += K;
            stats.total_accepted_drafts += acc_drafts;

            bool hit_eos = false;
            for (int32_t tok : vo.emitted) {
                if (int(stats.generated_tokens.size()) >= max_new_tokens) break;
                stats.generated_tokens.push_back(tok);
                history.push_back(tok);
                if (stop_on_eos && (tok == EOS_TOKEN_ID || tok == IM_END_TOKEN_ID)) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos || int(stats.generated_tokens.size()) >= max_new_tokens) break;

            anchor_tok = vo.bonus_token;

            // Update DFlash2 KV with `commit_n` accepted target taps from zero-cost SRAM tap slots & draft next 7!
            stats.draft_ms += dflash2_update_and_draft(slot_id, commit_n, anchor_tok, drafts.data(), old_pos) * 1e-3;
        }
        if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
        if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    }

    stats.decode_ms = (now_us() - t_dec0) * 1e-3;
    const int gen_after_pf = std::max(0, int(stats.generated_tokens.size()) - 1);
    stats.mean_accept_len = (stats.rounds > 0) ? (double(gen_after_pf) / double(stats.rounds)) : 1.0;
    stats.decode_tok_per_s = (stats.decode_ms > 0.0) ? (double(gen_after_pf) * 1000.0 / stats.decode_ms) : 0.0;
    return stats;
}

// =============================================================================
// Destructor, Fast 2x32 MiB Pinned Ping-Pong DMA Ring & Slot Snapshot (Q4KV0001)
// =============================================================================

struct Qwen4ModelEngine::KvFastDmaRing {
    static constexpr size_t kSlotBytes = 32ull << 20;  // 32 MiB per ping-pong pinned slot
    static constexpr int    kWorkers   = 8;

    synDeviceId dev_id = 0;
    std::array<void*, 2> buf{nullptr, nullptr};
    std::array<synStreamHandle, 2> stream{nullptr, nullptr};

    // Reusable 8-thread parallel copy pool (< 3 us dispatch latency -> ~17-20 GiB/s DMA!)
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t gen = 0;
    int pending_workers = 0;

    // Active parallel copy job descriptor
    uint8_t*       job_dst = nullptr;
    const uint8_t* job_src = nullptr;
    size_t         job_bytes = 0;
    bool           job_nt = false;
    int            job_n = 0;

    explicit KvFastDmaRing(synDeviceId id) : dev_id(id) {
        for (int i = 0; i < 2; ++i) {
            if (synStreamCreateGeneric(&stream[i], dev_id, 0) != synSuccess) {
                throw std::runtime_error("KvFastDmaRing: synStreamCreateGeneric failed");
            }
            if (synHostMalloc(dev_id, kSlotBytes, 0, &buf[i]) != synSuccess) {
                throw std::runtime_error("KvFastDmaRing: synHostMalloc(32 MiB) failed");
            }
        }
        workers.reserve(kWorkers);
        for (int t = 0; t < kWorkers; ++t) {
            workers.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~KvFastDmaRing() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        for (int i = 0; i < 2; ++i) {
            if (stream[i]) {
                (void)synStreamSynchronize(stream[i]);
                (void)synStreamDestroy(stream[i]);
            }
            if (buf[i]) {
                (void)synHostFree(dev_id, buf[i], 0);
            }
        }
    }

    void worker_loop(int tid) noexcept {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu);
        while (true) {
            cv_work.wait(lk, [&]() { return stop || gen != seen; });
            if (stop) break;
            seen = gen;
            const int n = job_n;
            uint8_t* dst = job_dst;
            const uint8_t* src = job_src;
            const size_t bytes = job_bytes;
            const bool nt = job_nt;
            lk.unlock();

            if (tid < n) {
                const size_t step = ((bytes + size_t(n) - 1u) / size_t(n) + 63u) & ~size_t(63u);
                const size_t off  = size_t(tid) * step;
                if (off < bytes) {
                    const size_t len = std::min(step, bytes - off);
                    if (nt) q4_nt_stream_memcpy(dst + off, src + off, len);
                    else    std::memcpy(dst + off, src + off, len);
                }
            }

            lk.lock();
            if (--pending_workers == 0) {
                cv_done.notify_one();
            }
        }
    }

    void parallel_copy(void* dst, const void* src, size_t bytes, bool nt) noexcept {
        if (bytes == 0u) return;
        if (bytes < (1ull << 20)) {
            if (nt) q4_nt_stream_memcpy(dst, src, bytes);
            else    std::memcpy(dst, src, bytes);
            return;
        }
        const int n = std::min<int>(kWorkers, std::max<int>(2, int(bytes >> 20)));
        {
            std::lock_guard<std::mutex> lk(mu);
            job_dst = static_cast<uint8_t*>(dst);
            job_src = static_cast<const uint8_t*>(src);
            job_bytes = bytes;
            job_nt = nt;
            job_n = n;
            pending_workers = kWorkers;
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending_workers == 0; });
    }

    void upload_stream(std::span<const DirectRuntime::UploadSpan> ops) {
        std::array<bool, 2> in_flight{false, false};
        std::array<std::vector<uint64_t>, 2> srcs, sizes, dsts;
        int slot = 0;
        size_t cur_off = 0;

        auto flush_slot = [&]() {
            if (srcs[slot].empty()) return;
            if (srcs[slot].size() == 1u) {
                if (synMemCopyAsync(stream[slot], srcs[slot][0], sizes[slot][0], dsts[slot][0], HOST_TO_DRAM) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemCopyAsync H2D failed");
                }
            } else {
                if (synMemCopyAsyncMultiple(stream[slot], srcs[slot].data(), sizes[slot].data(),
                                            dsts[slot].data(), HOST_TO_DRAM,
                                            static_cast<uint64_t>(srcs[slot].size())) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemCopyAsyncMultiple H2D failed");
                }
            }
            in_flight[slot] = true;
            slot ^= 1;
            if (in_flight[slot]) {
                if (synStreamSynchronize(stream[slot]) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synStreamSynchronize H2D failed");
                }
                in_flight[slot] = false;
            }
            srcs[slot].clear();
            sizes[slot].clear();
            dsts[slot].clear();
            cur_off = 0;
        };

        for (const auto& op : ops) {
            if (!op.bytes || !op.host_src) continue;
            const auto* ptr = static_cast<const uint8_t*>(op.host_src);
            uint64_t dst = op.dev_dst;
            uint64_t rem = op.bytes;
            while (rem > 0) {
                if (cur_off >= kSlotBytes) flush_slot();
                const size_t avail = kSlotBytes - cur_off;
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, avail));
                parallel_copy(static_cast<uint8_t*>(buf[slot]) + cur_off, ptr, chunk, false);
                srcs[slot].push_back(reinterpret_cast<uintptr_t>(buf[slot]) + cur_off);
                sizes[slot].push_back(chunk);
                dsts[slot].push_back(dst);
                cur_off = (cur_off + chunk + 63u) & ~size_t(63u);
                ptr += chunk;
                dst += chunk;
                rem -= chunk;
                if (rem > 0) flush_slot();
            }
        }
        flush_slot();
        for (int i = 0; i < 2; ++i) {
            if (in_flight[i]) {
                if (synStreamSynchronize(stream[i]) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synStreamSynchronize H2D drain failed");
                }
                in_flight[i] = false;
            }
        }
    }

    bool download_stream(std::span<const DirectRuntime::DownloadSpan> ops,
                         bool non_temporal,
                         const std::atomic<bool>* abort_flag = nullptr) {
        struct PendingCopy {
            void*  host_dst = nullptr;
            size_t buf_off  = 0;
            size_t bytes    = 0;
        };
        std::array<bool, 2> in_flight{false, false};
        std::array<std::vector<uint64_t>, 2> srcs, sizes, dsts;
        std::array<std::vector<PendingCopy>, 2> pending;
        int slot = 0;
        size_t cur_off = 0;

        auto drain_slot = [&](int idx, bool skip_copy = false) {
            if (!in_flight[idx]) return;
            if (synStreamSynchronize(stream[idx]) != synSuccess) {
                throw std::runtime_error("KvFastDmaRing: synStreamSynchronize D2H failed");
            }
            in_flight[idx] = false;
            if (!skip_copy) {
                const auto* base = static_cast<const uint8_t*>(buf[idx]);
                for (const auto& pc : pending[idx]) {
                    parallel_copy(pc.host_dst, base + pc.buf_off, pc.bytes, non_temporal);
                }
            }
            pending[idx].clear();
        };

        auto flush_slot = [&]() {
            if (srcs[slot].empty()) return;
            if (srcs[slot].size() == 1u) {
                if (synMemCopyAsync(stream[slot], srcs[slot][0], sizes[slot][0], dsts[slot][0], DRAM_TO_HOST) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemCopyAsync D2H failed");
                }
            } else {
                if (synMemCopyAsyncMultiple(stream[slot], srcs[slot].data(), sizes[slot].data(),
                                            dsts[slot].data(), DRAM_TO_HOST,
                                            static_cast<uint64_t>(srcs[slot].size())) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemCopyAsyncMultiple D2H failed");
                }
            }
            in_flight[slot] = true;
            slot ^= 1;
            drain_slot(slot, false);
            srcs[slot].clear();
            sizes[slot].clear();
            dsts[slot].clear();
            pending[slot].clear();
            cur_off = 0;
        };

        for (const auto& op : ops) {
            if (!op.bytes || !op.host_dst) continue;
            auto* ptr = static_cast<uint8_t*>(op.host_dst);
            uint64_t src = op.dev_src;
            uint64_t rem = op.bytes;
            while (rem > 0) {
                if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                    drain_slot(0, true);
                    drain_slot(1, true);
                    return false;
                }
                if (cur_off >= kSlotBytes) flush_slot();
                const size_t avail = kSlotBytes - cur_off;
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, avail));
                srcs[slot].push_back(src);
                sizes[slot].push_back(chunk);
                dsts[slot].push_back(reinterpret_cast<uintptr_t>(buf[slot]) + cur_off);
                pending[slot].push_back({ptr, cur_off, chunk});
                cur_off = (cur_off + chunk + 63u) & ~size_t(63u);
                ptr += chunk;
                src += chunk;
                rem -= chunk;
                if (rem > 0) flush_slot();
            }
        }
        flush_slot();
        drain_slot(0, false);
        drain_slot(1, false);
        return true;
    }

    void memset_zero_spans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
        if (spans.empty()) return;
        // Sort & coalesce adjacent/overlapping spans so contiguous per-layer buffers execute as ONE synMemset!
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.reserve(spans.size());
        for (const auto& sp : spans) {
            if (sp.second == 0ull) continue;
            if ((sp.second & 3ull) != 0ull) {
                throw std::runtime_error("KvFastDmaRing::memset_zero_spans: unaligned byte count");
            }
            merged.push_back(sp);
        }
        if (merged.empty()) return;
        std::sort(merged.begin(), merged.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t w = 0u;
        for (size_t i = 0u; i < merged.size(); ++i) {
            if (w > 0u && merged[w - 1u].first + merged[w - 1u].second >= merged[i].first) {
                const uint64_t end_a = merged[w - 1u].first + merged[w - 1u].second;
                const uint64_t end_b = merged[i].first + merged[i].second;
                if (end_b > end_a) merged[w - 1u].second = end_b - merged[w - 1u].first;
            } else {
                merged[w++] = merged[i];
            }
        }
        merged.resize(w);

        constexpr uint64_t kMaxChunkBytes = 1ull << 30;  // 1 GiB per call (2^28 u32 elems, safe from 32-bit wrap)
        for (const auto& sp : merged) {
            uint64_t addr = sp.first;
            uint64_t rem  = sp.second;
            while (rem > 0ull) {
                const uint64_t chunk = std::min<uint64_t>(rem, kMaxChunkBytes);
                if (synMemsetD32Async(addr, 0u, static_cast<size_t>(chunk >> 2), stream[0]) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemsetD32Async failed");
                }
                addr += chunk;
                rem  -= chunk;
            }
        }
        if (synStreamSynchronize(stream[0]) != synSuccess) {
            throw std::runtime_error("KvFastDmaRing: synStreamSynchronize memset failed");
        }
    }

    void copy_d2d_and_zero(std::span<const std::tuple<uint64_t, uint64_t, uint64_t>> copies,
                           std::span<const std::pair<uint64_t, uint64_t>> zeros) {
        constexpr uint64_t kMaxChunkBytes = 1ull << 30;
        for (const auto& cp : copies) {
            const uint64_t src = std::get<0>(cp);
            const uint64_t dst = std::get<1>(cp);
            const uint64_t sz  = std::get<2>(cp);
            if (sz == 0ull) continue;
            if (synMemCopyAsync(stream[0], src, sz, dst, DRAM_TO_DRAM) != synSuccess) {
                throw std::runtime_error("KvFastDmaRing: synMemCopyAsync DRAM_TO_DRAM failed");
            }
        }
        for (const auto& sp : zeros) {
            if (sp.second == 0ull) continue;
            uint64_t addr = sp.first;
            uint64_t rem  = sp.second;
            while (rem > 0ull) {
                const uint64_t chunk = std::min<uint64_t>(rem, kMaxChunkBytes);
                if (synMemsetD32Async(addr, 0u, static_cast<size_t>(chunk >> 2), stream[0]) != synSuccess) {
                    throw std::runtime_error("KvFastDmaRing: synMemsetD32Async failed");
                }
                addr += chunk;
                rem  -= chunk;
            }
        }
        if (synStreamSynchronize(stream[0]) != synSuccess) {
            throw std::runtime_error("KvFastDmaRing: synStreamSynchronize d2d/zero failed");
        }
    }
};

void Qwen4ModelEngine::zero_hbm_range(uint64_t addr, uint64_t bytes) {
    if (addr == 0ull || bytes == 0ull) return;
    if (!kv_dma_ring_) kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
    const std::array<std::pair<uint64_t, uint64_t>, 1> sp = {{{addr, bytes}}};
    kv_dma_ring_->memset_zero_spans(sp);
}

// =============================================================================
// Dynamic Binary-Buddy 2M-Token HBM QSA KV Pool (`64K .. 1M` per slot!)
// =============================================================================

int Qwen4ModelEngine::buddy_alloc_locked(int order) {
    if (order < 0 || order > int(kMaxBuddyOrder)) return -1;
    int cur = order;
    while (cur <= int(kMaxBuddyOrder) && buddy_free_[size_t(cur)].empty()) {
        ++cur;
    }
    if (cur > int(kMaxBuddyOrder)) return -1;
    auto& fl = buddy_free_[size_t(cur)];
    auto best_it = std::min_element(fl.begin(), fl.end());
    int unit = *best_it;
    fl.erase(best_it);
    while (cur > order) {
        --cur;
        const int buddy = unit + (1 << cur);
        buddy_free_[size_t(cur)].push_back(buddy);
    }
    return unit;
}

void Qwen4ModelEngine::buddy_free_locked(int unit, int order) {
    if (unit < 0 || order < 0 || order > int(kMaxBuddyOrder)) return;
    while (order < int(kMaxBuddyOrder)) {
        const int buddy = unit ^ (1 << order);
        auto& fl = buddy_free_[size_t(order)];
        auto it = std::find(fl.begin(), fl.end(), buddy);
        if (it == fl.end()) break;
        fl.erase(it);
        unit = std::min(unit, buddy);
        ++order;
    }
    buddy_free_[size_t(order)].push_back(unit);
}

void Qwen4ModelEngine::assign_slot_buddy_ptrs(Qwen4SlotState& st, int unit, int order) noexcept {
    st.buddy_unit  = unit;
    st.buddy_order = order;
    if (unit < 0 || order < 0) {
        st.kv_cap         = 0u;
        st.comp_cap       = 0u;
        st.comp_cap_alloc = 0u;
        st.qsa_k.fill(0ull);
        st.qsa_v.fill(0ull);
        st.qsa_raw_k.fill(0ull);
        st.qsa_comp_k.fill(0ull);
        st.qsa_comp_k_f8.fill(0ull);
        st.qsa_comp_k_f8_blks.fill(0u);
        return;
    }
    const uint32_t cap = kBuddyUnitTokens << uint32_t(order);
    const uint32_t ccap = cap / QSA_IDX_RATIO;
    st.kv_cap         = cap;
    st.comp_cap       = ccap;
    st.comp_cap_alloc = ccap;

    uint64_t cur = kv_buddy_arena_.addr() + uint64_t(unit) * buddy_unit_bytes();
    const uint64_t qsa_kv_b      = uint64_t(QSA_HKV) * cap * QSA_D * kv_elem_bytes();
    const uint64_t qsa_raw_b     = uint64_t(cap) * QSA_IDX_D * 2ull;
    const uint64_t qsa_comp_b    = uint64_t(ccap) * QSA_IDX_D * 2ull;
    const uint64_t qsa_comp_f8_b = uint64_t(ccap) * QSA_IDX_D;
    for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
        st.qsa_k[i]         = cur; cur += qsa_kv_b;
        st.qsa_v[i]         = cur; cur += qsa_kv_b;
        st.qsa_raw_k[i]     = cur; cur += qsa_raw_b;
    }
    // Group all 20 comp_k + comp_k_f8 buffers contiguously so reset_slot zeroes them in 1 single synMemset!
    for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
        st.qsa_comp_k[i]    = cur; cur += qsa_comp_b;
        st.qsa_comp_k_f8[i] = cur; cur += qsa_comp_f8_b;
    }
}

uint64_t Qwen4ModelEngine::any_valid_qsa_base_addr() const noexcept {
    if (dynamic_kv_pool_ && kv_buddy_arena_.addr() != 0ull) {
        return kv_buddy_arena_.addr();
    }
    for (const auto& s : slots_) {
        if (s.qsa_k[0] != 0ull) return s.qsa_k[0];
    }
    return slots_hbm_arena_.addr();
}

uint32_t Qwen4ModelEngine::kv_pool_free_units() const noexcept {
    if (!dynamic_kv_pool_) return 0u;
    uint32_t free_u = 0u;
    for (size_t o = 0; o <= kMaxBuddyOrder; ++o) {
        free_u += uint32_t(buddy_free_[o].size()) * (1u << uint32_t(o));
    }
    return free_u;
}

bool Qwen4ModelEngine::has_slot_kv_block(int slot_id) const noexcept {
    if (slot_id < 0 || size_t(slot_id) >= slots_.size()) return false;
    return slots_[size_t(slot_id)].kv_cap > 0u;
}

void Qwen4ModelEngine::release_slot_kv_block(int slot_id) {
    validate_slot(slot_id);
    if (pending_df_pf_cnt_ > 0 && pending_df_pf_q_[0].slot_id == slot_id) {
        pending_df_pf_cnt_ = 0;
    }
    if (!dynamic_kv_pool_) return;
    auto& st = slots_[size_t(slot_id)];
    if (st.buddy_unit >= 0) {
        buddy_free_locked(st.buddy_unit, st.buddy_order);
        assign_slot_buddy_ptrs(st, -1, -1);
    }
    st.pos = 0u;
    st.dflash_ctx_len = 0u;
    st.pending_T = 0u;
    st.has_pending_spec = false;
    st.pending_tokens.clear();
    if (dflash2_) {
        dflash2_->reset_kv(uint32_t(slot_id));
    }
}

bool Qwen4ModelEngine::ensure_slot_kv_cap(int slot_id, uint32_t min_tokens) {
    validate_slot(slot_id);
    auto& st = slots_[size_t(slot_id)];
    if (!dynamic_kv_pool_) {
        return min_tokens <= st.kv_cap;
    }
    if (min_tokens > cfg_.kv_cap) return false;
    const uint32_t need = std::max<uint32_t>(min_tokens, 1u);
    if (st.kv_cap >= need) return true;

    int want_order = 0;
    while (want_order < int(kMaxBuddyOrder) && (kBuddyUnitTokens << uint32_t(want_order)) < need) {
        ++want_order;
    }
    if ((kBuddyUnitTokens << uint32_t(want_order)) < need) return false;

    if (st.pos == 0u) {
        const int old_u = st.buddy_unit;
        const int old_o = st.buddy_order;
        if (old_u >= 0) {
            buddy_free_locked(old_u, old_o);
            assign_slot_buddy_ptrs(st, -1, -1);
        }
        const int new_u = buddy_alloc_locked(want_order);
        if (new_u < 0) return false;
        assign_slot_buddy_ptrs(st, new_u, want_order);
        // Zero the ENTIRE newly allocated buddy block (`qsa_k`, `qsa_v`, `qsa_raw_k`, `qsa_comp_k`) in one
        // fast on-device DMA memset (~0.33 ms/unit @ 2.45 TB/s): when orders change (64K<->128K<->256K),
        // prior BF16 `qsa_raw_k`/`qsa_comp_k` bytes (where e.g. 1.0f = 0x3f80 has low byte 0x80 = Gaudi2 FP8 NaN!)
        // can otherwise overlap unwritten 4-token/tile tails of FP8 `qsa_k`/`qsa_v` and poison MME PV with 0*NaN=NaN!
        const uint64_t block_addr  = kv_buddy_arena_.addr() + uint64_t(new_u) * buddy_unit_bytes();
        const uint64_t block_bytes = (uint64_t(1u) << uint32_t(want_order)) * buddy_unit_bytes();
        const std::array<std::pair<uint64_t, uint64_t>, 1> zspans = {{{block_addr, block_bytes}}};
        if (!kv_dma_ring_) kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
        kv_dma_ring_->memset_zero_spans(zspans);
        return true;
    }

    // Live growth (`pos > 0`): allocate bigger block, copy active KV slices on-device at 2.45 TB/s (< 1 ms!), free old!
    const int new_u = buddy_alloc_locked(want_order);
    if (new_u < 0) return false;

    Qwen4SlotState dst_tmp{};
    assign_slot_buddy_ptrs(dst_tmp, new_u, want_order);

    const uint64_t old_head_stride = uint64_t(st.kv_cap) * QSA_D * kv_elem_bytes();
    const uint64_t new_head_stride = uint64_t(dst_tmp.kv_cap) * QSA_D * kv_elem_bytes();
    const uint64_t kv_slice        = uint64_t(st.pos) * QSA_D * kv_elem_bytes();
    const uint64_t raw_slice       = uint64_t(st.pos) * QSA_IDX_D * 2ull;
    const uint64_t n_comp          = uint64_t(st.pos / QSA_IDX_RATIO);
    const uint64_t comp_slice      = n_comp * QSA_IDX_D * 2ull;
    const uint64_t comp_f8_slice   = n_comp * QSA_IDX_D;
    const uint64_t new_comp_b      = uint64_t(dst_tmp.comp_cap_alloc) * QSA_IDX_D * 2ull;
    const uint64_t new_comp_f8_b   = uint64_t(dst_tmp.comp_cap_alloc) * QSA_IDX_D;

    std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> copies;
    std::vector<std::pair<uint64_t, uint64_t>> zeros;
    copies.reserve(Qwen4Dims::NUM_FULL_LAYERS * 7u);
    zeros.reserve(Qwen4Dims::NUM_FULL_LAYERS * 6u);
    for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
        copies.emplace_back(st.qsa_k[i],                   dst_tmp.qsa_k[i],                   kv_slice);
        copies.emplace_back(st.qsa_k[i] + old_head_stride, dst_tmp.qsa_k[i] + new_head_stride, kv_slice);
        copies.emplace_back(st.qsa_v[i],                   dst_tmp.qsa_v[i],                   kv_slice);
        copies.emplace_back(st.qsa_v[i] + old_head_stride, dst_tmp.qsa_v[i] + new_head_stride, kv_slice);
        copies.emplace_back(st.qsa_raw_k[i],               dst_tmp.qsa_raw_k[i],               raw_slice);
        if (comp_slice > 0ull) {
            copies.emplace_back(st.qsa_comp_k[i], dst_tmp.qsa_comp_k[i], comp_slice);
            copies.emplace_back(st.qsa_comp_k_f8[i], dst_tmp.qsa_comp_k_f8[i], comp_f8_slice);
        }
        if (new_head_stride > kv_slice) {
            const uint64_t kv_tail = new_head_stride - kv_slice;
            zeros.emplace_back(dst_tmp.qsa_k[i] + kv_slice,                   kv_tail);
            zeros.emplace_back(dst_tmp.qsa_k[i] + new_head_stride + kv_slice, kv_tail);
            zeros.emplace_back(dst_tmp.qsa_v[i] + kv_slice,                   kv_tail);
            zeros.emplace_back(dst_tmp.qsa_v[i] + new_head_stride + kv_slice, kv_tail);
        }
        if (new_comp_b > comp_slice) {
            zeros.emplace_back(dst_tmp.qsa_comp_k[i] + comp_slice, new_comp_b - comp_slice);
            zeros.emplace_back(dst_tmp.qsa_comp_k_f8[i] + comp_f8_slice, new_comp_f8_b - comp_f8_slice);
        }
    }
    if (!kv_dma_ring_) kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
    kv_dma_ring_->copy_d2d_and_zero(copies, zeros);

    const int old_u = st.buddy_unit;
    const int old_o = st.buddy_order;
    assign_slot_buddy_ptrs(st, new_u, want_order);
    if (old_u >= 0) buddy_free_locked(old_u, old_o);
    return true;
}

void Qwen4ModelEngine::reset_slot(int slot_id) {
    if (slot_id < 0 || size_t(slot_id) >= slots_.size()) {
        throw std::out_of_range("reset_slot: invalid slot_id");
    }
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    if (pending_df_pf_cnt_ > 0 && pending_df_pf_q_[0].slot_id == slot_id) {
        pending_df_pf_cnt_ = 0;
    }
    auto& st = slots_[size_t(slot_id)];
    st.pos              = 0;
    st.mtp_kv_pos       = 0;
    st.saved_mh_count   = 0;
    st.dflash_ctx_len   = 0;
    st.pending_T        = 0;
    st.has_pending_spec = false;
    st.pending_tokens.clear();
    st.gdn_bf16_synced_pos = 0u;
    st.qsa_comp_k_f8_blks.fill(0u);
    st.ple_ctx.reset(ple_host_->eos_token_id());
    st.topk64_presence.reset();
    if (auto* dv2 = get_decode_v2(rt_.get()); dv2) {
        dv2->sram_pin_valid = false;
        if (size_t(slot_id) < dv2->lazy_pending_a.size()) {
            dv2->lazy_pending_a[size_t(slot_id)] = 0u;
            dv2->lazy_log_cur[size_t(slot_id)]   = 0u;
        }
        record_decode_slot_pos(dv2, slot_id, 0u);
        if (size_t(slot_id) < dv2->pen_shadows.size()) {
            dv2->pen_shadows[size_t(slot_id)].dirty_words.clear();
            dv2->pen_shadows[size_t(slot_id)].full_dirty = true;
        }
    }

    // Fast on-device HBM zeroing via synMemsetD32Async (~0.05..0.5 ms vs ~180 ms PCIe upload @ 1M ctx!).
    const uint64_t gdn_cs_total    = uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * (3ull * GDN_QKV_DIM * 2ull);
    const uint64_t gdn_rs_total    = uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * (uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull);
    const uint64_t gdn_rs_bf_total = uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * (uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull);
    const uint64_t ple_cs_b        = 9ull * HC_DIM * 2ull;  // 144 KiB

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(Qwen4Dims::NUM_FULL_LAYERS * 2u + 8u);
    spans.push_back({st.gdn_conv[0],     gdn_cs_total});
    spans.push_back({st.gdn_rec[0],      gdn_rs_total});
    spans.push_back({st.gdn_rec_bf16[0], gdn_rs_bf_total});
    spans.push_back({st.ple_conv,        ple_cs_b});
    if (st.kv_cap > 0u) {
        const uint64_t comp_b    = uint64_t(st.comp_cap_alloc) * QSA_IDX_D * 2ull;
        const uint64_t comp_f8_b = uint64_t(st.comp_cap_alloc) * QSA_IDX_D;
        for (size_t i = 0; i < Qwen4Dims::NUM_FULL_LAYERS; ++i) {
            spans.push_back({st.qsa_comp_k[i], comp_b});
            spans.push_back({st.qsa_comp_k_f8[i], comp_f8_b});
        }
        if (cfg_.allocate_mtp_kv) {
            spans.push_back({st.mtp_comp_k, comp_b});
        }
    }
    if (!kv_dma_ring_) {
        kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
    }
    kv_dma_ring_->memset_zero_spans(spans);

    if (dflash2_) {
        dflash2_->reset_kv(uint32_t(slot_id));
    }
}

Qwen4ModelEngine::Qwen4ModelEngine() = default;

Qwen4ModelEngine::~Qwen4ModelEngine() {
    ple_prefault_stop_.store(true, std::memory_order_release);
    if (ple_prefault_thread_.joinable()) {
        ple_prefault_thread_.join();
    }
    if (rt_) {
        std::lock_guard<std::mutex> lk(g_dec_v2_mu);
        g_dec_v2_banks.erase(rt_.get());
    }
    kv_dma_ring_.reset();
}

namespace {

struct SlotBlobLayout {
    uint32_t pos            = 0;
    uint32_t n_comp         = 0;
    uint32_t raw_tail       = 0;
    bool     use_gdn_bf16   = false;
    bool     use_fp8_kv     = false;
    bool     has_dflash2    = false;
    uint32_t dflash_ctx_len = 0;
    bool     has_mtp        = false;
    uint32_t mtp_kv_pos     = 0;

    uint64_t off_qsa_k    = 0;
    uint64_t off_qsa_v    = 0;
    uint64_t off_qsa_comp = 0;
    uint64_t off_qsa_raw  = 0;
    uint64_t off_gdn_rec  = 0;
    uint64_t off_gdn_conv = 0;
    uint64_t off_ple_conv = 0;
    uint64_t dflash_off   = 0;
    uint64_t dflash_bytes = 0;
    uint64_t mtp_off      = 0;
    uint64_t mtp_bytes    = 0;
    uint64_t total_bytes  = 0;
};

SlotBlobLayout compute_slot_blob_layout(uint32_t pos,
                                        bool use_gdn_bf16,
                                        bool has_dflash2,
                                        uint32_t dflash_ctx_len,
                                        bool has_mtp,
                                        uint32_t mtp_kv_pos,
                                        bool use_fp8_kv = false) noexcept {
    SlotBlobLayout lay{};
    lay.pos            = pos;
    lay.n_comp         = pos / QSA_IDX_RATIO;
    lay.raw_tail       = pos & (QSA_IDX_RATIO - 1u);
    lay.use_gdn_bf16   = use_gdn_bf16;
    lay.use_fp8_kv     = use_fp8_kv;
    lay.has_dflash2    = has_dflash2 && (dflash_ctx_len > 0u);
    lay.dflash_ctx_len = lay.has_dflash2 ? dflash_ctx_len : 0u;
    lay.has_mtp        = has_mtp && (mtp_kv_pos > 0u);
    lay.mtp_kv_pos     = lay.has_mtp ? mtp_kv_pos : 0u;

    uint64_t cur = kQ4KvHeaderRegion;
    const uint64_t kv_eb              = use_fp8_kv ? 1ull : 2ull;
    const uint64_t qsa_kv_one_layer   = uint64_t(QSA_HKV) * pos * QSA_D * kv_eb;
    const uint64_t qsa_comp_one_layer = uint64_t(lay.n_comp) * QSA_IDX_D * 2ull;
    const uint64_t qsa_raw_one_layer  = uint64_t(lay.raw_tail) * QSA_IDX_D * 2ull;

    lay.off_qsa_k    = cur; cur += uint64_t(Qwen4Dims::NUM_FULL_LAYERS) * qsa_kv_one_layer;
    lay.off_qsa_v    = cur; cur += uint64_t(Qwen4Dims::NUM_FULL_LAYERS) * qsa_kv_one_layer;
    lay.off_qsa_comp = cur; cur += uint64_t(Qwen4Dims::NUM_FULL_LAYERS) * qsa_comp_one_layer;
    lay.off_qsa_raw  = cur; cur += uint64_t(Qwen4Dims::NUM_FULL_LAYERS) * qsa_raw_one_layer;

    cur = align_up(cur, 4096ull);
    const uint64_t gdn_rs_one = uint64_t(GDN_HV) * GDN_D * GDN_D * (use_gdn_bf16 ? 2ull : 4ull);
    const uint64_t gdn_cs_one = 3ull * GDN_QKV_DIM * 2ull;
    const uint64_t ple_cs_b   = 9ull * HC_DIM * 2ull;

    lay.off_gdn_rec  = cur; cur += uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * gdn_rs_one;
    lay.off_gdn_conv = cur; cur += uint64_t(Qwen4Dims::NUM_GDN_LAYERS) * gdn_cs_one;
    lay.off_ple_conv = cur; cur += ple_cs_b;

    if (lay.has_dflash2) {
        lay.dflash_off   = align_up(cur, 4096ull);
        lay.dflash_bytes = Qwen4DFlash2Engine::ctx_snapshot_bytes(lay.dflash_ctx_len);
        cur = lay.dflash_off + lay.dflash_bytes;
    }

    if (lay.has_mtp) {
        lay.mtp_off = align_up(cur, 4096ull);
        const uint64_t mkv   = uint64_t(QSA_HKV) * lay.mtp_kv_pos * QSA_D * kv_eb;
        const uint64_t mcomp = uint64_t(lay.mtp_kv_pos / QSA_IDX_RATIO) * QSA_IDX_D * 2ull;
        const uint64_t mraw  = uint64_t(lay.mtp_kv_pos & (QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
        const uint64_t mmh   = uint64_t(HC_DIM) * 2ull;
        lay.mtp_bytes = 2ull * mkv + mcomp + mraw + mmh;
        cur = lay.mtp_off + lay.mtp_bytes;
    }

    lay.total_bytes = cur;
    return lay;
}

}  // namespace

uint64_t Qwen4ModelEngine::slot_snapshot_bytes(int slot_id,
                                               bool include_dflash2,
                                               bool include_mtp) const {
    validate_slot(slot_id);
    const auto& slot = slots_[size_t(slot_id)];
    const bool use_gdn_bf16 = gdn_bf16_active_ && (slot.gdn_bf16_synced_pos == slot.pos);
    const bool want_df = include_dflash2 && (dflash2_ != nullptr) &&
                         (slot.dflash_ctx_len > 0u) && (dflash2_->ctx_len(uint32_t(slot_id)) == slot.dflash_ctx_len);
    const bool want_mtp = include_mtp && cfg_.allocate_mtp_kv && (slot.mtp_kv_pos > 0u);
    return compute_slot_blob_layout(slot.pos, use_gdn_bf16, want_df, slot.dflash_ctx_len,
                                    want_mtp, slot.mtp_kv_pos, fp8_kv_active_).total_bytes;
}

uint64_t Qwen4ModelEngine::export_slot_snapshot(int slot_id,
                                                std::span<const int32_t> tokens,
                                                void* dst_buf,
                                                uint64_t dst_cap,
                                                bool include_dflash2,
                                                bool include_mtp,
                                                int32_t mtp_expected_next_tok,
                                                bool non_temporal,
                                                const std::atomic<bool>* abort_flag) {
    validate_slot(slot_id);
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    flush_pending_lazy_gdn_slot(get_decode_v2(rt_.get()), slot_id);
    const auto& slot = slots_[size_t(slot_id)];
    if (tokens.size() != size_t(slot.pos)) {
        throw std::invalid_argument("export_slot_snapshot: tokens.size() != slot.pos");
    }
    if (slot.has_pending_spec) {
        throw std::runtime_error("export_slot_snapshot: cannot export slot with uncommitted speculative verify");
    }

    const bool use_gdn_bf16 = gdn_bf16_active_ && (slot.gdn_bf16_synced_pos == slot.pos);
    const bool want_df = include_dflash2 && (dflash2_ != nullptr) &&
                         (slot.dflash_ctx_len > 0u) && (dflash2_->ctx_len(uint32_t(slot_id)) == slot.dflash_ctx_len);
    const bool want_mtp = include_mtp && cfg_.allocate_mtp_kv && (slot.mtp_kv_pos > 0u);

    const SlotBlobLayout lay = compute_slot_blob_layout(slot.pos, use_gdn_bf16, want_df,
                                                        slot.dflash_ctx_len, want_mtp, slot.mtp_kv_pos,
                                                        fp8_kv_active_);
    if (!dst_buf || dst_cap < lay.total_bytes) {
        throw std::runtime_error("export_slot_snapshot: destination buffer too small");
    }

    auto* out = static_cast<uint8_t*>(dst_buf);

    // Zero header page + write Q4KV0001 header
    std::memset(out, 0, kQ4KvHeaderRegion);
    Q4KvBlobHeader hdr{};
    hdr.magic                 = kQ4KvMagic;
    hdr.version               = kQ4KvVersion;
    hdr.flags                 = (use_gdn_bf16 ? kQ4KvFlagGdnBf16 : 0u) |
                                (lay.has_dflash2 ? kQ4KvFlagDFlash2 : 0u) |
                                (lay.has_mtp ? kQ4KvFlagMtpKv : 0u) |
                                (fp8_kv_active_ ? kQ4KvFlagFp8Kv : 0u);
    hdr.pos                   = lay.pos;
    hdr.n_comp                = lay.n_comp;
    hdr.raw_tail              = lay.raw_tail;
    hdr.dflash_ctx_len        = lay.dflash_ctx_len;
    hdr.mtp_kv_pos            = lay.mtp_kv_pos;
    hdr.mtp_expected_next_tok = lay.has_mtp ? mtp_expected_next_tok : -1;
    hdr.ple_ctx0              = slot.ple_ctx.ctx[0];
    hdr.ple_ctx1              = slot.ple_ctx.ctx[1];
    hdr.payload_bytes         = lay.total_bytes - kQ4KvHeaderRegion;
    hdr.total_bytes           = lay.total_bytes;
    q4_hash_tokens_128(tokens.data(), tokens.size(), hdr.token_hash_lo, hdr.token_hash_hi);
    hdr.dflash_off            = lay.dflash_off;
    hdr.dflash_bytes          = lay.dflash_bytes;
    hdr.mtp_off               = lay.mtp_off;
    hdr.mtp_bytes             = lay.mtp_bytes;
    std::memcpy(out, &hdr, sizeof(hdr));

    // Build single batched ping-pong pinned streaming D2H DMA list (with optional MOVNTDQ!)
    const uint64_t kv_eb          = kv_elem_bytes();
    const uint64_t kv_head_stride = uint64_t(slot.kv_cap) * QSA_D * kv_eb;
    const uint64_t kv_head_slice  = uint64_t(lay.pos) * QSA_D * kv_eb;
    const uint64_t comp_slice     = uint64_t(lay.n_comp) * QSA_IDX_D * 2ull;
    const uint64_t raw_slice      = uint64_t(lay.raw_tail) * QSA_IDX_D * 2ull;
    const uint64_t raw_dev_off    = uint64_t(lay.pos & ~(QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
    const uint64_t gdn_rs_bytes   = uint64_t(GDN_HV) * GDN_D * GDN_D * (use_gdn_bf16 ? 2ull : 4ull);
    const uint64_t gdn_cs_bytes   = 3ull * GDN_QKV_DIM * 2ull;
    const uint64_t ple_cs_bytes   = 9ull * HC_DIM * 2ull;

    std::vector<DirectRuntime::DownloadSpan> ops;
    ops.reserve(140);

    // 1. 10x QSA K (head 0 + head 1)
    if (kv_head_slice > 0ull) {
        uint64_t off = lay.off_qsa_k;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({slot.qsa_k[qi],                  out + off, kv_head_slice}); off += kv_head_slice;
            ops.push_back({slot.qsa_k[qi] + kv_head_stride, out + off, kv_head_slice}); off += kv_head_slice;
        }
        // 2. 10x QSA V (head 0 + head 1)
        off = lay.off_qsa_v;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({slot.qsa_v[qi],                  out + off, kv_head_slice}); off += kv_head_slice;
            ops.push_back({slot.qsa_v[qi] + kv_head_stride, out + off, kv_head_slice}); off += kv_head_slice;
        }
    }
    // 3. 10x QSA comp_k
    if (comp_slice > 0ull) {
        uint64_t off = lay.off_qsa_comp;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({slot.qsa_comp_k[qi], out + off, comp_slice});
            off += comp_slice;
        }
    }
    // 4. 10x QSA raw_k tail [L&~3 .. L)
    if (raw_slice > 0ull) {
        uint64_t off = lay.off_qsa_raw;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({slot.qsa_raw_k[qi] + raw_dev_off, out + off, raw_slice});
            off += raw_slice;
        }
    }
    const uint64_t raw_end = lay.off_qsa_raw + uint64_t(Qwen4Dims::NUM_FULL_LAYERS) * raw_slice;
    if (lay.off_gdn_rec > raw_end) {
        std::memset(out + raw_end, 0, lay.off_gdn_rec - raw_end);
    }

    // 5. 30x GDN rec (BF16 30 MiB if post-decode, else F32 60 MiB)
    {
        uint64_t off = lay.off_gdn_rec;
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            const uint64_t src_addr = use_gdn_bf16 ? slot.gdn_rec_bf16[gi] : slot.gdn_rec[gi];
            ops.push_back({src_addr, out + off, gdn_rs_bytes});
            off += gdn_rs_bytes;
        }
    }
    // 6. 30x GDN conv
    {
        uint64_t off = lay.off_gdn_conv;
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            ops.push_back({slot.gdn_conv[gi], out + off, gdn_cs_bytes});
            off += gdn_cs_bytes;
        }
    }
    // 7. 1x PLE conv
    ops.push_back({slot.ple_conv, out + lay.off_ple_conv, ple_cs_bytes});

    // 8. Optional MTP KV section
    if (lay.has_mtp) {
        const uint64_t prev_end = lay.has_dflash2 ? (lay.dflash_off + lay.dflash_bytes)
                                                  : (lay.off_ple_conv + ple_cs_bytes);
        if (lay.mtp_off > prev_end) {
            std::memset(out + prev_end, 0, lay.mtp_off - prev_end);
        }
        uint64_t off = lay.mtp_off;
        const uint64_t mkv_slice  = uint64_t(lay.mtp_kv_pos) * QSA_D * kv_eb;
        const uint64_t mcomp_b    = uint64_t(lay.mtp_kv_pos / QSA_IDX_RATIO) * QSA_IDX_D * 2ull;
        const uint64_t mraw_b     = uint64_t(lay.mtp_kv_pos & (QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
        const uint64_t mraw_off   = uint64_t(lay.mtp_kv_pos & ~(QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
        ops.push_back({slot.mtp_k,                  out + off, mkv_slice}); off += mkv_slice;
        ops.push_back({slot.mtp_k + kv_head_stride, out + off, mkv_slice}); off += mkv_slice;
        ops.push_back({slot.mtp_v,                  out + off, mkv_slice}); off += mkv_slice;
        ops.push_back({slot.mtp_v + kv_head_stride, out + off, mkv_slice}); off += mkv_slice;
        if (mcomp_b > 0ull) { ops.push_back({slot.mtp_comp_k, out + off, mcomp_b}); off += mcomp_b; }
        if (mraw_b > 0ull)  { ops.push_back({slot.mtp_raw_k + mraw_off, out + off, mraw_b}); off += mraw_b; }
        ops.push_back({slot.mtp_cur_mh, out + off, uint64_t(HC_DIM) * 2ull});
    }

    if (!kv_dma_ring_) {
        kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
    }
    if (!kv_dma_ring_->download_stream(ops, non_temporal, abort_flag)) {
        return 0ull;  // Cleanly preempted by arriving request during opportunistic idle offload!
    }
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        return 0ull;
    }

    // 9. Optional DFlash2 SWA-2048 context KV section (flushes any deferred P3 ctx update first!)
    if (lay.has_dflash2) {
        const uint64_t ple_end = lay.off_ple_conv + ple_cs_bytes;
        if (lay.dflash_off > ple_end) {
            std::memset(out + ple_end, 0, lay.dflash_off - ple_end);
        }
        uint32_t df_len_out = 0u;
        dflash2_->select_slot(uint32_t(slot_id));
        const uint64_t df_written = dflash2_->export_ctx_snapshot(
            out + lay.dflash_off, lay.dflash_bytes, df_len_out, non_temporal);
        if (df_written != lay.dflash_bytes || df_len_out != lay.dflash_ctx_len) {
            throw std::runtime_error("export_slot_snapshot: DFlash2 export size mismatch");
        }
    }

    return lay.total_bytes;
}

void Qwen4ModelEngine::import_slot_snapshot(int slot_id,
                                            const void* src_buf,
                                            uint64_t src_bytes,
                                            bool restore_dflash2,
                                            bool restore_mtp,
                                            SlotRestoreInfo* out_info) {
    validate_slot(slot_id);
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    const double t0 = now_us();

    Q4KvBlobHeader hdr{};
    std::string herr;
    if (!verify_q4kv_blob_header(src_buf, src_bytes, hdr, herr)) {
        throw std::runtime_error("import_slot_snapshot: invalid blob header: " + herr);
    }
    if ((hdr.flags & kQ4KvFlagMockBlob) != 0u) {
        throw std::runtime_error("import_slot_snapshot: cannot import mock blob into real GPU engine");
    }

    auto& slot = slots_[size_t(slot_id)];
    if (hdr.pos > slot.kv_cap) {
        if (!dynamic_kv_pool_ || !ensure_slot_kv_cap(slot_id, hdr.pos + 1u)) {
            throw std::runtime_error("import_slot_snapshot: snapshot pos (" + std::to_string(hdr.pos) +
                                     ") exceeds slot kv_cap (" + std::to_string(slot.kv_cap) + ")");
        }
    }

    const bool use_gdn_bf16 = ((hdr.flags & kQ4KvFlagGdnBf16) != 0u);
    const bool has_df       = ((hdr.flags & kQ4KvFlagDFlash2) != 0u);
    const bool has_mtp      = ((hdr.flags & kQ4KvFlagMtpKv) != 0u);
    const bool blob_fp8_kv  = ((hdr.flags & kQ4KvFlagFp8Kv) != 0u);
    if (blob_fp8_kv != fp8_kv_active_) {
        throw std::runtime_error("import_slot_snapshot: KV dtype mismatch (blob fp8_kv=" +
                                 std::to_string(blob_fp8_kv ? 1 : 0) + " vs engine fp8_kv=" +
                                 std::to_string(fp8_kv_active_ ? 1 : 0) + ")");
    }
    const SlotBlobLayout lay = compute_slot_blob_layout(hdr.pos, use_gdn_bf16, has_df,
                                                        hdr.dflash_ctx_len, has_mtp, hdr.mtp_kv_pos,
                                                        blob_fp8_kv);
    if (lay.total_bytes != hdr.total_bytes ||
        lay.dflash_off != hdr.dflash_off || lay.dflash_bytes != hdr.dflash_bytes ||
        lay.mtp_off != hdr.mtp_off || lay.mtp_bytes != hdr.mtp_bytes) {
        throw std::runtime_error("import_slot_snapshot: snapshot layout does not match Q4KV0001 spec");
    }

    const auto* in = static_cast<const uint8_t*>(src_buf);
    const uint64_t kv_eb          = kv_elem_bytes();
    const uint64_t kv_head_stride = uint64_t(slot.kv_cap) * QSA_D * kv_eb;
    const uint64_t kv_head_slice  = uint64_t(lay.pos) * QSA_D * kv_eb;
    const uint64_t comp_slice     = uint64_t(lay.n_comp) * QSA_IDX_D * 2ull;
    const uint64_t raw_slice      = uint64_t(lay.raw_tail) * QSA_IDX_D * 2ull;
    const uint64_t raw_dev_off    = uint64_t(lay.pos & ~(QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
    const uint64_t gdn_rs_f32_b   = uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull;
    const uint64_t gdn_rs_bf16_b  = uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull;
    const uint64_t gdn_cs_bytes   = 3ull * GDN_QKV_DIM * 2ull;
    const uint64_t ple_cs_bytes   = 9ull * HC_DIM * 2ull;

    // Zero active indexer tile pad `[n_comp .. clear_end)` so MME never reads stale NaN/Inf past `n_comp`
    const uint32_t clear_end = std::min<uint32_t>(
        slot.comp_cap_alloc,
        static_cast<uint32_t>(align_up(std::max<uint32_t>(lay.n_comp, 1u), 16384ull)));
    const uint64_t comp_pad_bytes = (clear_end > lay.n_comp)
                                        ? (uint64_t(clear_end - lay.n_comp) * QSA_IDX_D * 2ull)
                                        : 0ull;
    std::vector<uint8_t> zero_pad(static_cast<size_t>(comp_pad_bytes), 0);

    // If snapshot stored post-decode BF16 GDN state, also synthesize F32 `slot.gdn_rec` on CPU (~2.5 ms)
    // so BOTH immediate decode (`gdn_rec_bf16`) AND multi-turn delta prefill (`gdn_rec`) are 100% exact!
    std::vector<uint32_t> gdn_f32_conv;
    if (use_gdn_bf16) {
        const size_t n_elems = size_t(Qwen4Dims::NUM_GDN_LAYERS) * size_t(GDN_HV) * size_t(GDN_D) * size_t(GDN_D);
        gdn_f32_conv.resize(n_elems);
        const auto* bf_src = reinterpret_cast<const uint16_t*>(in + lay.off_gdn_rec);
        for (size_t i = 0; i < n_elems; ++i) {
            gdn_f32_conv[i] = static_cast<uint32_t>(bf_src[i]) << 16;
        }
    }

    std::vector<DirectRuntime::UploadSpan> ops;
    ops.reserve(180);

    if (kv_head_slice > 0ull) {
        uint64_t off = lay.off_qsa_k;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({in + off, slot.qsa_k[qi],                  kv_head_slice}); off += kv_head_slice;
            ops.push_back({in + off, slot.qsa_k[qi] + kv_head_stride, kv_head_slice}); off += kv_head_slice;
        }
        off = lay.off_qsa_v;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({in + off, slot.qsa_v[qi],                  kv_head_slice}); off += kv_head_slice;
            ops.push_back({in + off, slot.qsa_v[qi] + kv_head_stride, kv_head_slice}); off += kv_head_slice;
        }
    }
    if (comp_slice > 0ull) {
        uint64_t off = lay.off_qsa_comp;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({in + off, slot.qsa_comp_k[qi], comp_slice});
            off += comp_slice;
        }
    }
    if (comp_pad_bytes > 0ull) {
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({zero_pad.data(), slot.qsa_comp_k[qi] + comp_slice, comp_pad_bytes});
        }
    }
    slot.qsa_comp_k_f8_blks.fill(0u);
    if (raw_slice > 0ull) {
        uint64_t off = lay.off_qsa_raw;
        for (size_t qi = 0; qi < Qwen4Dims::NUM_FULL_LAYERS; ++qi) {
            ops.push_back({in + off, slot.qsa_raw_k[qi] + raw_dev_off, raw_slice});
            off += raw_slice;
        }
    }

    if (use_gdn_bf16) {
        uint64_t off = lay.off_gdn_rec;
        const auto* f32_bytes = reinterpret_cast<const uint8_t*>(gdn_f32_conv.data());
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            ops.push_back({in + off, slot.gdn_rec_bf16[gi], gdn_rs_bf16_b});
            ops.push_back({f32_bytes + gi * gdn_rs_f32_b, slot.gdn_rec[gi], gdn_rs_f32_b});
            off += gdn_rs_bf16_b;
        }
    } else {
        uint64_t off = lay.off_gdn_rec;
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            ops.push_back({in + off, slot.gdn_rec[gi], gdn_rs_f32_b});
            off += gdn_rs_f32_b;
        }
    }

    {
        uint64_t off = lay.off_gdn_conv;
        for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
            ops.push_back({in + off, slot.gdn_conv[gi], gdn_cs_bytes});
            off += gdn_cs_bytes;
        }
    }
    ops.push_back({in + lay.off_ple_conv, slot.ple_conv, ple_cs_bytes});

    const bool do_mtp = restore_mtp && cfg_.allocate_mtp_kv && lay.has_mtp && (lay.mtp_kv_pos <= slot.kv_cap);
    if (do_mtp) {
        uint64_t off = lay.mtp_off;
        const uint64_t mkv_slice = uint64_t(lay.mtp_kv_pos) * QSA_D * kv_eb;
        const uint64_t mcomp_b   = uint64_t(lay.mtp_kv_pos / QSA_IDX_RATIO) * QSA_IDX_D * 2ull;
        const uint64_t mraw_b    = uint64_t(lay.mtp_kv_pos & (QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
        const uint64_t mraw_off  = uint64_t(lay.mtp_kv_pos & ~(QSA_IDX_RATIO - 1u)) * QSA_IDX_D * 2ull;
        ops.push_back({in + off, slot.mtp_k,                  mkv_slice}); off += mkv_slice;
        ops.push_back({in + off, slot.mtp_k + kv_head_stride, mkv_slice}); off += mkv_slice;
        ops.push_back({in + off, slot.mtp_v,                  mkv_slice}); off += mkv_slice;
        ops.push_back({in + off, slot.mtp_v + kv_head_stride, mkv_slice}); off += mkv_slice;
        if (mcomp_b > 0ull) { ops.push_back({in + off, slot.mtp_comp_k, mcomp_b}); off += mcomp_b; }
        if (mraw_b > 0ull)  { ops.push_back({in + off, slot.mtp_raw_k + mraw_off, mraw_b}); off += mraw_b; }
        ops.push_back({in + off, slot.mtp_cur_mh, uint64_t(HC_DIM) * 2ull});
    }

    if (!kv_dma_ring_) {
        kv_dma_ring_ = std::make_unique<KvFastDmaRing>(sess_->id());
    }
    kv_dma_ring_->upload_stream(ops);

    bool did_df = false;
    if (restore_dflash2 && dflash2_ != nullptr && lay.has_dflash2) {
        dflash2_->select_slot(uint32_t(slot_id));
        dflash2_->import_ctx_snapshot(in + lay.dflash_off, lay.dflash_bytes, lay.dflash_ctx_len);
        did_df = true;
    }

    // Update slot metadata atomically after HBM upload completes
    slot.pos                 = lay.pos;
    slot.mtp_kv_pos          = do_mtp ? lay.mtp_kv_pos : 0u;
    slot.saved_mh_count      = 0u;
    slot.dflash_ctx_len      = did_df ? lay.dflash_ctx_len : 0u;
    slot.pending_T           = 0u;
    slot.has_pending_spec    = false;
    slot.pending_tokens.clear();
    slot.gdn_bf16_synced_pos = use_gdn_bf16 ? lay.pos : 0xFFFFFFFFu;
    slot.ple_ctx.ctx[0]      = hdr.ple_ctx0;
    slot.ple_ctx.ctx[1]      = hdr.ple_ctx1;
    slot.ple_ctx.snapshot_ctx = slot.ple_ctx.ctx;
    slot.ple_ctx.has_snapshot = false;
    slot.topk64_presence.reset();
    if (auto* dv2 = get_decode_v2(rt_.get()); dv2) {
        dv2->sram_pin_valid = false;
        if (size_t(slot_id) < dv2->lazy_pending_a.size()) {
            dv2->lazy_pending_a[size_t(slot_id)] = 0u;
            dv2->lazy_log_cur[size_t(slot_id)]   = 0u;
        }
        record_decode_slot_pos(dv2, slot_id, 0u);
        if (size_t(slot_id) < dv2->pen_shadows.size()) {
            dv2->pen_shadows[size_t(slot_id)].dirty_words.clear();
            dv2->pen_shadows[size_t(slot_id)].full_dirty = true;
        }
    }

    if (out_info) {
        out_info->pos                   = lay.pos;
        out_info->restored_dflash2      = did_df;
        out_info->dflash_ctx_len        = slot.dflash_ctx_len;
        out_info->restored_mtp          = do_mtp;
        out_info->mtp_kv_pos            = slot.mtp_kv_pos;
        out_info->mtp_expected_next_tok = do_mtp ? hdr.mtp_expected_next_tok : -1;
        out_info->gdn_was_bf16          = use_gdn_bf16;
        out_info->bytes_transferred     = lay.total_bytes;
        out_info->elapsed_ms            = (now_us() - t0) * 1e-3;
    }
}

void Qwen4ModelEngine::sync_gdn_bf16_to_f32_if_needed(int slot_id) {
    validate_slot(slot_id);
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    flush_pending_lazy_gdn_slot(get_decode_v2(rt_.get()), slot_id);
    if (!gdn_bf16_active_) return;
    auto& slot = slots_[size_t(slot_id)];
    if (slot.pos == 0u || slot.gdn_bf16_synced_pos != slot.pos) return;

    const uint64_t gdn_rs_bf16_b = uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull;
    const uint64_t gdn_rs_f32_b  = uint64_t(GDN_HV) * GDN_D * GDN_D * 4ull;
    const size_t n_elems = size_t(Qwen4Dims::NUM_GDN_LAYERS) * size_t(GDN_HV) * size_t(GDN_D) * size_t(GDN_D);

    std::vector<uint16_t> bf_buf(n_elems);
    std::vector<DirectRuntime::DownloadSpan> dls;
    dls.reserve(Qwen4Dims::NUM_GDN_LAYERS);
    for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
        dls.push_back({slot.gdn_rec_bf16[gi],
                       reinterpret_cast<uint8_t*>(bf_buf.data()) + gi * gdn_rs_bf16_b,
                       gdn_rs_bf16_b});
    }
    rt_->download_batch_stream_sync(dls, /*non_temporal=*/false);

    std::vector<uint32_t> f32_buf(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        f32_buf[i] = static_cast<uint32_t>(bf_buf[i]) << 16;
    }

    std::vector<DirectRuntime::UploadSpan> ups;
    ups.reserve(Qwen4Dims::NUM_GDN_LAYERS);
    for (size_t gi = 0; gi < Qwen4Dims::NUM_GDN_LAYERS; ++gi) {
        ups.push_back({reinterpret_cast<const uint8_t*>(f32_buf.data()) + gi * gdn_rs_f32_b,
                       slot.gdn_rec[gi],
                       gdn_rs_f32_b});
    }
    rt_->upload_batch_stream_sync(ups);
    slot.gdn_bf16_synced_pos = 0xFFFFFFFFu;
}

// =============================================================================
// Batched Multi-Slot Target Decode Engine (`B = 2..16`, `T_slot in {1, 4, 8}`, `B * T_slot <= 64`)
//   - 100% slot-agnostic `host_shared` ECB patching (`< 15 us`/step, 0 PDMA upload, 0 plan explosion!)
//   - Shared dense MMEs (`R_mme in {4, 5, 6, 8, 16, 32, 64}`) + `opt_dec_v2_moe_lpt_b64` + `w13_c8/w2_c8`
//   - Per-lane unbarriered PLE, 30x GDN BF16 scan, 10x QSA pre + sparse indexer + Split-K FlashGQA + Top-64
//   - 100.000000% bit-exact parity with single-slot `B = 1` Decode V2!
// =============================================================================

namespace {

inline uint32_t batch_mme_bucket(uint32_t T_total) {
    if (T_total <= 4u)  return 4u;
    if (T_total == 5u)  return 5u;
    if (T_total == 6u)  return 6u;
    if (T_total <= 8u)  return 8u;
    if (T_total <= 16u) return 16u;
    if (T_total <= 32u) return 32u;
    if (T_total <= 64u) return 64u;
    throw std::invalid_argument("batch_mme_bucket: unsupported T_total=" + std::to_string(T_total));
}

inline uint32_t batch_argmax_nparts(uint32_t T_total) noexcept {
    if (T_total <= 8u) return argmax_nparts_for_T(T_total);
    return 3u;  // 16*3=48, 32*3=96, 64*3=192 -> exact multiples of 24 TPCs!
}

inline void add_tpc_tr_tagged(DirectPlan& pl, SobBook& sb, uint64_t isa,
                              std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
                              uint32_t work, uint32_t max_tpcs, int wait_sob, int sig_sob,
                              std::span<const int> t_tags, std::span<const int> s_tags) {
    const uint32_t active = std::min(work, max_tpcs);
    bool has_patch = false;
    for (int tg : t_tags) { if (tg >= 0) { has_patch = true; break; } }
    for (int tg : s_tags) { if (tg >= 0) { has_patch = true; break; } }
    const uint32_t tpc_cmd = sb.choose_tpc_cmd(isa, active, has_patch);
    pl.add_tpc(isa, ts, srfs, work, max_tpcs, wait_sob, sb.get(wait_sob), sig_sob,
               tpc_cmd, t_tags, s_tags);
    sb.add(sig_sob, active);
}

// Per-plan patch tag helpers (strictly disjoint across PLE, GDN, QSA, and Head Top-64)
constexpr int btag_ple_conv(uint32_t bi) noexcept { return 500 + int(bi); }
constexpr int btag_gdn_conv(int gi, uint32_t bi) noexcept { return 1000 + gi * 32 + int(bi) * 2 + 0; }
constexpr int btag_gdn_rec(int gi, uint32_t bi) noexcept { return 1000 + gi * 32 + int(bi) * 2 + 1; }
constexpr int btag_qsa_k(int qi, uint32_t bi) noexcept { return 3000 + qi * 64 + int(bi) * 4 + 0; }
constexpr int btag_qsa_v(int qi, uint32_t bi) noexcept { return 3000 + qi * 64 + int(bi) * 4 + 1; }
constexpr int btag_qsa_raw_k(int qi, uint32_t bi) noexcept { return 3000 + qi * 64 + int(bi) * 4 + 2; }
constexpr int btag_qsa_comp_k(int qi, uint32_t bi) noexcept { return 3000 + qi * 64 + int(bi) * 4 + 3; }
constexpr int btag_qsa_comp_k_t1(int qi, uint32_t bi) noexcept { return 5000 + qi * 32 + int(bi); }

constexpr int btag_tk_bitset(uint32_t bi) noexcept { return 6000 + int(bi) * 4 + 0; }
constexpr int btag_tk_out_v(uint32_t bi) noexcept  { return 6000 + int(bi) * 4 + 1; }
constexpr int btag_tk_out_i(uint32_t bi) noexcept  { return 6000 + int(bi) * 4 + 2; }
constexpr int btag_tk_out_s(uint32_t bi) noexcept  { return 6000 + int(bi) * 4 + 3; }

constexpr int btag_tk_fl1(uint32_t bi) noexcept  { return 7000 + int(bi) * 5 + 0; }
constexpr int btag_tk_pres(uint32_t bi) noexcept { return 7000 + int(bi) * 5 + 1; }
constexpr int btag_tk_rep(uint32_t bi) noexcept  { return 7000 + int(bi) * 5 + 2; }
constexpr int btag_tk_irep(uint32_t bi) noexcept { return 7000 + int(bi) * 5 + 3; }
constexpr int btag_tk_fl2(uint32_t bi) noexcept  { return 7000 + int(bi) * 5 + 4; }

// Patch tags for 1-lane batched speculative commit/full-copy plans
constexpr int ctag_ple_conv_in() noexcept  { return 10; }
constexpr int ctag_ple_conv_out() noexcept { return 11; }
constexpr int ctag_ple_srf_a() noexcept    { return 12; }
constexpr int ctag_gdn_conv(int gi) noexcept { return 100 + gi * 2 + 0; }
constexpr int ctag_gdn_rec(int gi) noexcept  { return 100 + gi * 2 + 1; }
constexpr int ctag_gdn_srf_a() noexcept      { return 20; }
constexpr int ctag_fc_rec_dst() noexcept     { return 30; }
constexpr int ctag_fc_conv_dst() noexcept    { return 31; }
constexpr int ctag_fc_ple_dst() noexcept     { return 32; }

constexpr uint64_t kBatchGdnConvLayerBytes = 3ull * GDN_QKV_DIM * 2ull;                  // 49,152 B (exact 4K)
constexpr uint64_t kBatchGdnRecLayerBytes  = uint64_t(GDN_HV) * GDN_D * GDN_D * 2ull;    // 1,048,576 B (exact 4K)

inline uint64_t encode_sparse_w_tier(uint32_t sparse_w) noexcept {
    switch (sparse_w) {
        case 0u:     return 0u;
        case 1024u:  return 1u;
        case 2048u:  return 2u;
        case 4096u:  return 3u;
        case 8192u:  return 4u;
        case 16384u: return 5u;
        case 32768u: return 6u;
        default:     return 7u + (sparse_w / 4096u);
    }
}

struct V7QsaUnionSram {
    uint64_t k_sram[2]{};
    uint64_t v_sram[2]{};
    uint64_t s_f32[2]{};
    uint64_t p_bf16[2]{};
    uint64_t o_acc{};
    uint64_t o_tmp{};
    uint64_t m_cur{};
    uint64_t l_cur{};
    uint64_t u_blks{};
    uint64_t u_mask{};
    uint64_t u_meta{};
    uint64_t o_lane_bytes{};
    uint64_t ml_lane_bytes{};
    uint32_t k_tiles{};
    uint32_t rows_h{};

    static V7QsaUnionSram make(const DecodeSramLayout& A, uint32_t B, uint32_t T_slot,
                               uint32_t sparse_w, const DecodeV2Bank& dec_v2) {
        V7QsaUnionSram s{};
        // At W=1024 (L<=4K), n_vis <= 1024 blocks so U <= 1024 ALWAYS -> k_tiles=2 covers 100% with ZERO overflow!
        s.k_tiles = (sparse_w <= 1024u) ? 2u : ((T_slot <= 4u) ? 3u : uint32_t(dec_v2.v2_qsa_union_kt8));
        s.rows_h  = 8u * T_slot;
        s.k_sram[0] = A.idx_dots;
        s.v_sram[0] = A.rec_mid;
        s.k_sram[1] = A.y_f32;
        s.v_sram[1] = A.y_f32 + 2ull * 1024ull * 1024ull;

        const uint64_t s_bank = uint64_t(2048u) * s.rows_h * 2ull * 4ull;   // 512K @ T4, 1024K @ T8
        const uint64_t p_bank = uint64_t(2048u) * s.rows_h * 2ull * 2ull;   // 256K @ T4,  512K @ T8
        s.o_lane_bytes  = uint64_t(QSA_D) * s.rows_h * 2ull * 4ull;         //  64K @ T4,  128K @ T8
        s.ml_lane_bytes = uint64_t(64u) * (2u * s.rows_h) * 4ull;           //  16K @ T4,   32K @ T8

        uint64_t cur = A.logits_raw;
        auto take = [&](uint64_t bytes) -> uint64_t {
            const uint64_t p = align_up(cur, 256ull);
            cur = align_up(p + bytes, 256ull);
            return p;
        };
        s.s_f32[0]  = take(s_bank);
        s.s_f32[1]  = take(s_bank);
        s.p_bf16[0] = take(p_bank);
        s.p_bf16[1] = take(p_bank);
        s.o_acc     = take(uint64_t(B) * s.o_lane_bytes);
        s.o_tmp     = take(uint64_t(B) * s.o_lane_bytes);
        s.m_cur     = take(uint64_t(B) * s.ml_lane_bytes);
        s.l_cur     = take(uint64_t(B) * s.ml_lane_bytes);
        s.u_blks    = take(uint64_t(B) * 4096ull * 4ull);
        s.u_mask    = take(uint64_t(B) * 4096ull * 4ull);
        s.u_meta    = take(uint64_t(B) * 64ull * 4ull);
        if (cur > A.x_norm_f8) {
            throw std::runtime_error("V7QsaUnionSram overflow beyond A.x_norm_f8!");
        }
        return s;
    }
};

inline bool can_use_v7_qsa_union_batch(const DecodeV2Bank* dec_v2, const MmeCache& mme,
                                       DType kv_dt, uint32_t B, uint32_t T_slot, uint32_t sparse_w) {
    if (!dec_v2 || !dec_v2->active || !dec_v2->use_v7_qsa_union_batch) return false;
    if (sparse_w == 0u || kv_dt != DType::F8) return false;
    if (B < 2u || (T_slot != 4u && T_slot != 6u && T_slot != 8u) || (B * T_slot > 64u)) return false;
    if (dec_v2->v7_kv_arena_addr == 0ull || dec_v2->v7_kv_arena_rows == 0u) return false;
    if (dec_v2->v7_qsa_union_batch == 0ull || dec_v2->v7_qsa_kv_gather_f8kv_batch == 0ull ||
        dec_v2->v7_qsa_union_finalize_batch_f8kv == 0ull || dec_v2->qsa_masked_sm == 0ull) return false;
    const std::string qk = "qsa_qk_b2_f32_R" + std::to_string(T_slot) + "_W2048";
    const std::string pv = "qsa_pv_b2_f32_R" + std::to_string(T_slot) + "_W2048";
    return mme.has(qk) && mme.has(pv);
}

void append_v7_qsa_union_chunk_plans(
    std::vector<std::unique_ptr<DirectPlan>>& out_plans,
    std::vector<DirectPlan*>* out_ptrs,
    DirectRuntime& rt,
    const Qwen4ModelWeights& mw, MmeCache& mme,
    const DecodeV2Bank& dec_v2, const DecodeSramLayout& A,
    int lid, uint32_t B, uint32_t T_slot, uint32_t sparse_w,
    bool use_fp8_core, bool fp8_out_fused, bool use_hbm_ecb)
{
    const auto& qw = mw.layers[size_t(lid)].qsa;
    const int qi = full_attn_idx(lid);
    const int v2_fo_mode   = (!fp8_out_fused && dec_v2.active) ? dec_v2.v2_fp8_out_mode : 0;
    const bool eff_qsa_fp8 = fp8_out_fused || (v2_fo_mode >= 2);
    const bool qsa_o_f8    = eff_qsa_fp8 && use_fp8_core && qw.o.has_fp8();
    const float out_inv_s  = (v2_fo_mode > 0) ? 8.0f : 16.0f;
    const uint32_t T_total = B * T_slot;
    const uint64_t q_grp_lane_bytes = uint64_t(T_slot) * QSA_HQ * QSA_D * 2ull;

    const V7QsaUnionSram us = V7QsaUnionSram::make(A, B, T_slot, sparse_w, dec_v2);
    const auto& m_qk = mme.get("qsa_qk_b2_f32_R" + std::to_string(T_slot) + "_W2048");
    const auto& m_pv = mme.get("qsa_pv_b2_f32_R" + std::to_string(T_slot) + "_W2048");

    const uint32_t total_seq = B * us.k_tiles;
    // Chunk <= 16 tiles/plan (<= 32 TPC waits / 920 mons, <= 32 MME waits / 100 mons!)
    constexpr uint32_t kMaxTilesPerPlan = 16u;
    for (uint32_t seq_beg = 0u; seq_beg < total_seq; seq_beg += kMaxTilesPerPlan) {
        const uint32_t seq_end = std::min(seq_beg + kMaxTilesPerPlan, total_seq);
        const bool emit_finalize = (seq_end == total_seq);

        auto pl = std::make_unique<DirectPlan>(rt);
        if (!use_hbm_ecb) pl->set_host_code(true);
        SobBook sb;

        // 8 monotonic SOBs cover ALL pairs in the chunk with ZERO SOB wrap!
        const int s_g[2]  = { sb.alloc(), sb.alloc() };
        const int s_qk[2] = { sb.alloc(), sb.alloc() };
        const int s_sm[2] = { sb.alloc(), sb.alloc() };
        const int s_pv[2] = { sb.alloc(), sb.alloc() };

        for (uint32_t seq = seq_beg; seq < seq_end; seq += 2u) {
            const bool has_o         = (seq + 1u < seq_end);
            const bool is_first_pair = (seq == seq_beg);
            const bool is_last_pair  = (seq + 2u >= seq_end);
            const uint32_t e = seq, o = seq + 1u;
            const uint32_t tk_e = e / B, bi_e = e % B;
            const uint32_t tk_o = has_o ? (o / B) : 0u;
            const uint32_t bi_o = has_o ? (o % B) : 0u;

            // 1. Gather(e -> bank 0) & Gather(o -> bank 1)
            {
                const std::array<DirectTpcTensor, 6> ts_g = {
                    t2d(dec_v2.v7_kv_arena_addr,    DType::F8,   QSA_D, dec_v2.v7_kv_arena_rows),
                    t2d(us.u_blks,                  DType::I32,  4096u, B),
                    t2d(us.u_meta,                  DType::I32,  64u,   B),
                    t3d(us.k_sram[0],               DType::BF16, QSA_D, 2048u, 2u),
                    t3d(us.v_sram[0],               DType::BF16, QSA_D, 2048u, 2u),
                    t2d(A.mtp_pos_slots + 1152ull,  DType::I32,  4u,    16u),
                };
                const std::array<uint32_t, 3> srf_g = {tk_e, bi_e, uint32_t(qi)};
                add_tpc_tr(*pl, sb, dec_v2.v7_qsa_kv_gather_f8kv_batch, ts_g, srf_g,
                           24u, 24u, is_first_pair ? -1 : s_pv[0], s_g[0]);
            }
            if (has_o) {
                const std::array<DirectTpcTensor, 6> ts_g = {
                    t2d(dec_v2.v7_kv_arena_addr,    DType::F8,   QSA_D, dec_v2.v7_kv_arena_rows),
                    t2d(us.u_blks,                  DType::I32,  4096u, B),
                    t2d(us.u_meta,                  DType::I32,  64u,   B),
                    t3d(us.k_sram[1],               DType::BF16, QSA_D, 2048u, 2u),
                    t3d(us.v_sram[1],               DType::BF16, QSA_D, 2048u, 2u),
                    t2d(A.mtp_pos_slots + 1152ull,  DType::I32,  4u,    16u),
                };
                const std::array<uint32_t, 3> srf_g = {tk_o, bi_o, uint32_t(qi)};
                add_tpc_tr(*pl, sb, dec_v2.v7_qsa_kv_gather_f8kv_batch, ts_g, srf_g,
                           24u, 24u, is_first_pair ? -1 : s_pv[1], s_g[1]);
            }

            // 2. MME QK(e, bank 0) & QK(o, bank 1)
            add_mme_tr(*pl, sb, m_qk, A.q_grp + uint64_t(bi_e) * q_grp_lane_bytes, us.k_sram[0], us.s_f32[0], s_g[0], s_qk[0]);
            if (has_o) {
                add_mme_tr(*pl, sb, m_qk, A.q_grp + uint64_t(bi_o) * q_grp_lane_bytes, us.k_sram[1], us.s_f32[1], s_g[1], s_qk[1]);
            }

            // 3. TPC Masked Softmax(e, bank 0) & Masked Softmax(o, bank 1)
            {
                const std::array<DirectTpcTensor, 8> ts_sm = {
                    t3d(us.s_f32[0],                               DType::F32,  2048u, us.rows_h, 2u),
                    t1d(us.u_mask + uint64_t(bi_e) * 4096ull * 4u, DType::I32,  4096u),
                    t1d(us.u_meta + uint64_t(bi_e) * 64ull * 4u,   DType::I32,  64u),
                    t2d(us.m_cur  + uint64_t(bi_e) * us.ml_lane_bytes, DType::F32, 64u, 2u * us.rows_h),
                    t2d(us.l_cur  + uint64_t(bi_e) * us.ml_lane_bytes, DType::F32, 64u, 2u * us.rows_h),
                    t3d(us.o_acc  + uint64_t(bi_e) * us.o_lane_bytes,  DType::F32, QSA_D, us.rows_h, 2u),
                    t3d(us.o_tmp  + uint64_t(bi_e) * us.o_lane_bytes,  DType::F32, QSA_D, us.rows_h, 2u),
                    t3d(us.p_bf16[0],                              DType::BF16, 2048u, us.rows_h, 2u),
                };
                const std::array<uint32_t, 4> srf_sm = {f32_bits(kQsaScale), tk_e, T_slot, T_slot};
                add_tpc_tr(*pl, sb, dec_v2.qsa_masked_sm, ts_sm, srf_sm, 2u * us.rows_h, 24u, s_qk[0], s_sm[0]);
            }
            if (has_o) {
                const std::array<DirectTpcTensor, 8> ts_sm = {
                    t3d(us.s_f32[1],                               DType::F32,  2048u, us.rows_h, 2u),
                    t1d(us.u_mask + uint64_t(bi_o) * 4096ull * 4u, DType::I32,  4096u),
                    t1d(us.u_meta + uint64_t(bi_o) * 64ull * 4u,   DType::I32,  64u),
                    t2d(us.m_cur  + uint64_t(bi_o) * us.ml_lane_bytes, DType::F32, 64u, 2u * us.rows_h),
                    t2d(us.l_cur  + uint64_t(bi_o) * us.ml_lane_bytes, DType::F32, 64u, 2u * us.rows_h),
                    t3d(us.o_acc  + uint64_t(bi_o) * us.o_lane_bytes,  DType::F32, QSA_D, us.rows_h, 2u),
                    t3d(us.o_tmp  + uint64_t(bi_o) * us.o_lane_bytes,  DType::F32, QSA_D, us.rows_h, 2u),
                    t3d(us.p_bf16[1],                              DType::BF16, 2048u, us.rows_h, 2u),
                };
                const std::array<uint32_t, 4> srf_sm = {f32_bits(kQsaScale), tk_o, T_slot, T_slot};
                add_tpc_tr(*pl, sb, dec_v2.qsa_masked_sm, ts_sm, srf_sm, 2u * us.rows_h, 24u, s_qk[1], s_sm[1]);
            }

            // 4. MME PV(e, bank 0) & PV(o, bank 1)
            const uint64_t pv_dst_e = (tk_e == 0u) ? (us.o_acc + uint64_t(bi_e) * us.o_lane_bytes)
                                                   : (us.o_tmp + uint64_t(bi_e) * us.o_lane_bytes);
            const int sig_pv_e = (is_last_pair && !has_o && !emit_finalize) ? -1 : s_pv[0];
            add_mme_tr(*pl, sb, m_pv, us.p_bf16[0], us.v_sram[0], pv_dst_e, s_sm[0], sig_pv_e);
            if (has_o) {
                const uint64_t pv_dst_o = (tk_o == 0u) ? (us.o_acc + uint64_t(bi_o) * us.o_lane_bytes)
                                                       : (us.o_tmp + uint64_t(bi_o) * us.o_lane_bytes);
                const int sig_pv_o = (is_last_pair && !emit_finalize) ? -1 : s_pv[1];
                add_mme_tr(*pl, sb, m_pv, us.p_bf16[1], us.v_sram[1], pv_dst_o, s_sm[1], sig_pv_o);
            }
        }

        // 5. Single-Launch 24-TPC Batched Finalize across ALL B lanes on final chunk!
        if (emit_finalize) {
            const int s_last_pv = ((seq_end - seq_beg) & 1u) ? s_pv[0] : s_pv[1];
            DirectTpcTensor t_qin{};
            t_qin.addr = A.q_grp; t_qin.dtype = DType::BF16; t_qin.dims = 5u;
            t_qin.sizes[0] = QSA_D; t_qin.sizes[1] = QSA_GRP; t_qin.sizes[2] = T_slot;
            t_qin.sizes[3] = QSA_HKV; t_qin.sizes[4] = B;
            const std::array<DirectTpcTensor, 14> ts_fin = {
                t_qin,
                t2d(dec_v2.v7_kv_arena_addr,    DType::F8,   QSA_D, dec_v2.v7_kv_arena_rows),
                t2d(A.qkvg,                     DType::BF16, QSA_QKV_G_DIM, T_total),
                t1d(A.positions,                DType::I32,  T_total),
                t2d(us.u_blks,                  DType::I32,  4096u, B),
                t2d(us.u_mask,                  DType::I32,  4096u, B),
                t2d(us.u_meta,                  DType::I32,  64u,   B),
                t3d(us.m_cur,                   DType::F32,  64u,   2u * us.rows_h, B),
                t3d(us.l_cur,                   DType::F32,  64u,   2u * us.rows_h, B),
                t4d(us.o_acc,                   DType::F32,  QSA_D, us.rows_h, 2u, B),
                t4d(us.o_tmp,                   DType::F32,  QSA_D, us.rows_h, 2u, B),
                t2d(A.attn_gated,               DType::BF16, Qwen4Dims::QSA_Q_DIM, T_total),
                t2d(A.attn_gated_f8,            DType::F8,   Qwen4Dims::QSA_Q_DIM, T_total),
                t2d(A.mtp_pos_slots + 1152ull,  DType::I32,  4u,    16u),
            };
            const std::array<uint32_t, 6> srf_fin = {
                f32_bits(kQsaScale), us.k_tiles, T_slot, B, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f), uint32_t(qi)
            };
            add_tpc_tr(*pl, sb, dec_v2.v7_qsa_union_finalize_batch_f8kv, ts_fin, srf_fin,
                       2u * T_total, 24u, s_last_pv, -1);
        }

        pl->prepare();
        if (out_ptrs != nullptr) out_ptrs->push_back(pl.get());
        out_plans.push_back(std::move(pl));
    }
}

int append_batch_layer(
    DirectPlan& pl, SobBook& sb, int wait_in,
    const Qwen4ModelWeights& mw, const Qwen4KernelBank& kb, MmeCache& mme, OptIdxDecBank* opt_idx,
    const DecodeV2Bank* dec_v2,
    const DecodeSramLayout& A, const SpecRollbackBuffers& SB,
    uint64_t rope_addr, uint32_t rope_cap, uint64_t dummy_hbm_addr,
    int lid, uint32_t B, uint32_t T_slot, uint32_t R_mme,
    bool is_spec, uint32_t slot_kv_cap, uint32_t sparse_w, bool dense_splitk,
    bool use_fp8_core, bool fp8_out_fused, bool fp8_hc_down,
    bool steady_state,
    uint64_t x_in_addr, uint64_t x_mid_sram, uint64_t x_out_addr,
    uint64_t next_hc1_norm_addr, bool next_hc1_fp8,
    int sig_final_sob,
    bool overlap_ple_kv, int s_ple_kv,
    DType kv_dt = DType::BF16,
    uint64_t hybrid_pcie_topk_va = 0ull,
    int qsa_split_phase = 0,
    uint32_t qsa_mme_tiles = 0u)
{
    const auto& lw = mw.layers[size_t(lid)];
    const auto& mo = lw.moe;
    const uint32_t T_total = B * T_slot;
    const uint32_t S       = T_total * MOE_TOPK;
    const std::string rtag = "_R" + std::to_string(R_mme);

    const bool qkv_fp8   = use_fp8_core && (lw.is_qsa ? lw.qsa.qkv.has_fp8() : lw.gdn.qkvz.has_fp8());
    const bool sh13_bf16 = mo.sh_w13.has_bf16();
    const bool sh13_fp8  = !sh13_bf16 && mo.sh_w13.has_fp8();

    const int tap_i = dflash_tap_index(lid);
    const uint64_t attn_in_addr = (tap_i >= 0) ? A.tap_u[size_t(tap_i)] : A.u_bf16;

    const bool use_v2_hc = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_hc_t8 &&
                            lw.attn_hc.down.has_fp8() && lw.mlp_hc.down.has_fp8() &&
                            mme.has("hc_down_f8" + rtag) && mme.has("hc_up_f8" + rtag));
    const bool use_par_norm = (dec_v2 != nullptr && dec_v2->active && dec_v2->use_v2_par_norm);
    const bool hc1_dn_eff   = (fp8_hc_down && use_fp8_core && lw.attn_hc.down.has_fp8()) || (use_v2_hc && use_par_norm);
    const bool hc2_dn_eff   = (fp8_hc_down && use_fp8_core && lw.mlp_hc.down.has_fp8()) || (use_v2_hc && use_par_norm);
    const bool use_v7_hc1   = use_v2_hc && hc1_dn_eff && dec_v2->use_v7_hc_tpc &&
                              T_total <= dec_v2->v7_hc_max_T && (dec_v2->hc[size_t(lid)].up_tpc != 0ull);
    const bool use_v7_hc2   = use_v2_hc && hc2_dn_eff && dec_v2->use_v7_hc_tpc &&
                              T_total <= dec_v2->v7_hc_max_T && (dec_v2->hc[size_t(40 + lid)].up_tpc != 0ull);
    const float hcd_inv_s   = (dec_v2 != nullptr) ? dec_v2->v2_hcd_inv_s : 4.0f;
    const float hcd_q_sc    = 1.0f / hcd_inv_s;
    const uint64_t tile_amax_sram = A.rec_mid + 256ull * 1024ull;  // up to 256 KiB [64, 16, T<=64]
    const uint64_t z_low_f8_sram  = A.rec_mid + 512ull * 1024ull;  // 16 KiB [256, T<=64]
    const uint64_t z_low_s_sram   = A.rec_mid + 576ull * 1024ull;  // 16 KiB [64, T<=64]

    int prev_s = wait_in;
    const int gdn_i = lw.is_qsa ? -1 : gdn_layer_idx(lid);
    const int  v2_fo_mode  = (!fp8_out_fused && dec_v2 != nullptr && dec_v2->active) ? dec_v2->v2_fp8_out_mode : 0;
    const bool eff_gdn_fp8 = fp8_out_fused || (v2_fo_mode >= 1);
    const bool eff_qsa_fp8 = fp8_out_fused || (v2_fo_mode >= 2);
    const bool use_lazy_gdn = !lw.is_qsa && is_spec && (B >= 1u) && (dec_v2 != nullptr) &&
                              dec_v2->use_v3_gdn_batch && (dec_v2->all_gdn_conv != 0ull) &&
                              (dec_v2->all_gdn_rec_bf16 != 0ull) &&
                              dec_v2->use_v5_gdn_wy && !dec_v2->use_v7_gdn_zwrite &&
                              dec_v2->use_v8_lazy_gdn && (dec_v2->gdn_log_pool != 0ull) &&
                              (dec_v2->v8_gdn_batch_wy_lazy != 0ull) &&
                              qkv_fp8 && eff_gdn_fp8 && use_fp8_core && lw.gdn.out.has_fp8();
    const bool use_lazy_sram_qkvz = use_lazy_gdn && dec_v2->use_v8_lazy_sram_qkvz;
    const uint64_t attn_s_a = (!lw.is_qsa && is_spec && !use_lazy_sram_qkvz) ? SB.ver_attn_s[size_t(gdn_i)] : A.u_s;

    // ---- 1. Attention HC (shared across all T_total rows, 0 patching!) ----
    const bool use_v8_hmq = use_v2_hc && (dec_v2 != nullptr) && dec_v2->use_v8_hc_mix_quant &&
                            (dec_v2->v8_hc_mix_quant_f8 != 0ull) && (T_total >= dec_v2->v8_hc_mix_min_T);
    const bool overlap_q1_u_f8 = use_v2_hc && qkv_fp8 && !use_v8_hmq;
    int s_hc1_mx = -1;
    if (qsa_split_phase != 2) {
        if (!steady_state) {
            if (hc1_dn_eff && use_par_norm) {
                const int s_np = sb.alloc();
                const std::array<DirectTpcTensor, 9> ts = {
                    t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
                    t2d(A.block_out,          DType::BF16, H,      R_mme),
                    t2d(A.alpha,              DType::F32,  64u,    R_mme),
                    t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
                    t1d(A.dummy_s,            DType::F32,  H),
                    t2d(x_in_addr,            DType::BF16, HC_DIM, R_mme),
                    t2d(A.x_norm,             DType::BF16, HC_DIM, R_mme),
                    t2d(A.x_norm_f8,          DType::F8,   HC_DIM, R_mme),
                    t2d(A.x_norm_s,           DType::F32,  64u,    R_mme),
                };
                const std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(1.0f), 4u,
                                                      f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
                add_tpc_tr(pl, sb, dec_v2->hc_comb_norm_par, ts, srfs, 4u * T_total, 24u, prev_s, s_np);
                prev_s = s_np;
            } else {
                const int s_n = sb.alloc();
                const bool bp = !hc1_dn_eff;
                const uint32_t fl = 2u | (hc1_dn_eff ? 4u : 0u) | (bp ? 16u : 0u);
                const std::array<DirectTpcTensor, 9> ts = {
                    t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                    t2d(A.block_out,         DType::BF16, H,      R_mme),
                    t2d(A.alpha,             DType::F32,  64u,    R_mme),
                    t1d(lw.attn_hc.norm.addr,DType::F32,  HC_DIM),
                    t1d(A.dummy_s,           DType::F32,  H),
                    t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                    t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                    t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
                    t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
                };
                const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), fl};
                add_tpc_tr(pl, sb, kb.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T_total) : T_total, 24u, prev_s, s_n);
                prev_s = s_n;
            }
        }

        if (use_v7_hc1) {
            s_hc1_mx = sb.alloc();
            emit_v7_hc_tpc(pl, sb, *dec_v2,
                           A.x_norm_f8, A.x_norm_s, A.x_norm,
                           lw.attn_hc.down.w.addr, lw.attn_hc.down.s.addr,
                           dec_v2->hc[size_t(lid)].up_tpc, dec_v2->hc[size_t(lid)].up_s_tpc,
                           A.hc_up, attn_in_addr, tile_amax_sram,
                           T_total, R_mme, prev_s, s_hc1_mx);
        } else {
        const int s_hc1_dn = sb.alloc();
        if (hc1_dn_eff) {
            add_mme_tr(pl, sb, mme.get("hc_down_f8" + rtag), A.x_norm_f8, lw.attn_hc.down.w.addr, A.z_low, prev_s, s_hc1_dn);
        } else {
            add_mme_tr(pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, lw.attn_hc.down.bf16.addr, A.z_low, prev_s, s_hc1_dn);
        }

        const int s_hc1_si = sb.alloc();
        if (use_v2_hc) {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,                                             DType::BF16, HC_LOWRANK, R_mme),
                t2d(hc1_dn_eff ? A.x_norm_s : A.dummy_s,                 DType::F32,  64u,        R_mme),
                t1d(hc1_dn_eff ? lw.attn_hc.down.s_int.addr : A.dummy_s, DType::F32,  HC_LOWRANK),
                t2d(A.z_low,                                             DType::BF16, HC_LOWRANK, R_mme),
                t2d(z_low_f8_sram,                                       DType::F8,   HC_LOWRANK, R_mme),
                t2d(z_low_s_sram,                                        DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (hc1_dn_eff ? 1u : 0u) | 2u | 4u};
            const uint64_t hcs_isa = (dec_v2 && dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
                ? dec_v2->v8_hc_silu_div4 : kb.hc_silu_div4;
            add_tpc_tr(pl, sb, hcs_isa, ts, srfs, T_total, 24u, s_hc1_dn, s_hc1_si);
        } else {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
                t1d(hc1_dn_eff ? lw.attn_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc1_dn_eff ? 1u : 0u};
            const uint64_t hcs_isa = (dec_v2 && dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
                ? dec_v2->v8_hc_silu_div4 : kb.hc_silu_div4;
            add_tpc_tr(pl, sb, hcs_isa, ts, srfs, T_total, 24u, s_hc1_dn, s_hc1_si);
        }

        const int s_hc1_up = sb.alloc();
        if (use_v2_hc) {
            add_mme_tr(pl, sb, mme.get("hc_up_f8" + rtag), z_low_f8_sram, dec_v2->hc[size_t(lid)].up_mme, A.hc_up, s_hc1_si, s_hc1_up);
        } else {
            add_mme_tr(pl, sb, mme.get("hc_up_bf16" + rtag), A.z_low, lw.attn_hc.up.bf16.addr, A.hc_up, s_hc1_si, s_hc1_up);
        }

        s_hc1_mx = sb.alloc();
        if (use_v8_hmq) {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,                         DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,                        DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s_sram,                    DType::F32,  64u,    R_mme),
                t1d(dec_v2->hc[size_t(lid)].up_sint, DType::F32,  HC_DIM),
                t2d(attn_in_addr,                    DType::BF16, H,      R_mme),
                t2d(A.u_f8,                          DType::F8,   H,      R_mme),
                t2d(attn_s_a,                        DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u | (qkv_fp8 ? 2u : 0u) | (dec_v2->use_v8_hc_lut ? 8u : 0u)};
            add_tpc_tr(pl, sb, dec_v2->v8_hc_mix_quant_f8, ts, srfs, T_total, 24u, s_hc1_up, s_hc1_mx);
        } else if (use_v2_hc) {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.hc_up,                         DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,                        DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s_sram,                    DType::F32,  64u,    R_mme),
                t1d(dec_v2->hc[size_t(lid)].up_sint, DType::F32,  HC_DIM),
                t2d(attn_in_addr,                    DType::BF16, H,      R_mme),
                t3d(tile_amax_sram,                  DType::F32,  64u, 16u, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            add_tpc_tr(pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T_total, 24u, s_hc1_up, s_hc1_mx);
        } else {
            const bool tp = !qkv_fp8;
            const uint32_t fl = (qkv_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,      DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,     DType::BF16, HC_DIM, R_mme),
                t2d(A.dummy_s,    DType::F32,  64u,    R_mme),
                t1d(A.dummy_s,    DType::F32,  HC_DIM),
                t2d(attn_in_addr, DType::BF16, H,      R_mme),
                t2d(A.u_f8,       DType::F8,   H,      R_mme),
                t2d(attn_s_a,     DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {fl};
            add_tpc_tr(pl, sb, kb.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * T_total) : T_total, 24u, s_hc1_up, s_hc1_mx);
        }
        }
    }

    const float out_inv_s  = (v2_fo_mode > 0) ? 8.0f : 16.0f;
    const float out_blk_s  = (v2_fo_mode > 0) ? 0.125f : 0.0625f;

    // ---- 2. Attention Block (Shared QKV/O MMEs + Per-Lane Patched GDN/QSA State!) ----
    uint64_t attn_out_col_s = A.dummy_s;
    bool     attn_out_fp8   = false;
    int      s_attn_out     = -1;

    if (!lw.is_qsa) {
        const auto& gw = lw.gdn;
        const uint64_t qkvz_dst = (is_spec && !use_lazy_sram_qkvz) ? SB.ver_qkvz[size_t(gdn_i)] : A.qkvz;
        const uint64_t ab_dst   = (is_spec && !use_lazy_sram_qkvz) ? SB.ver_ab[size_t(gdn_i)]   : A.ab;
        const bool gdn_out_f8   = eff_gdn_fp8 && use_fp8_core && gw.out.has_fp8();

        const int s_gproj = sb.alloc();
        if (overlap_q1_u_f8) {
            const int s_q1 = sb.alloc();
            add_mme_tr(pl, sb, mme.get("gdn_ab_bf16" + rtag), attn_in_addr, gw.ab.addr, ab_dst, s_hc1_mx, s_gproj);
            {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(attn_in_addr,   DType::BF16, H,   T_total),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                    t2d(A.u_f8,         DType::F8,   H,   T_total),
                    t2d(attn_s_a,       DType::F32,  64u, T_total),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T_total, 24u, s_hc1_mx, s_q1);
            }
            add_mme_tr(pl, sb, mme.get("gdn_qkvz_f8" + rtag), A.u_f8, gw.qkvz.w.addr, qkvz_dst, s_q1, s_gproj);
        } else {
            if (qkv_fp8) {
                add_mme_tr(pl, sb, mme.get("gdn_qkvz_f8" + rtag), A.u_f8, gw.qkvz.w.addr, qkvz_dst, s_hc1_mx, s_gproj);
            } else {
                add_mme_tr(pl, sb, mme.get("gdn_qkvz_bf16" + rtag), attn_in_addr, gw.qkvz.bf16.addr, qkvz_dst, s_hc1_mx, s_gproj);
            }
            add_mme_tr(pl, sb, mme.get("gdn_ab_bf16" + rtag), attn_in_addr, gw.ab.addr, ab_dst, -1, s_gproj);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(lw.attn_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, -1, s_gproj);
        }

        // Track 2 Decode V3: Single-Launch 24-TPC Multi-Slot Dual-Acc GDN Conv+Scan (zero ECB patching!)
        const uint32_t apply_sc = qkv_fp8 ? 1u : 0u;
        const int s_sc = sb.alloc();
        if (dec_v2->use_v3_gdn_batch && dec_v2->all_gdn_conv != 0ull && dec_v2->all_gdn_rec_bf16 != 0ull) {
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const uint64_t conv_out_a = is_spec ? SB.batch_tmp_gdn_conv     : dec_v2->all_gdn_conv;
            const uint64_t rec_out_a  = is_spec ? SB.batch_tmp_gdn_rec_bf16 : dec_v2->all_gdn_rec_bf16;
            const uint32_t out_dim_n  = is_spec ? B : dec_v2->max_slots;
            const bool use_v7_zw  = is_spec && dec_v2->use_v7_gdn_zwrite && !dec_v2->use_v5_gdn_wy;
            const bool use_wy     = is_spec && dec_v2->use_v5_gdn_wy && !use_v7_zw;
            if (use_lazy_gdn) {
                const uint32_t log_banks = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * dec_v2->max_slots * 2u;
                const uint64_t conv_save_dst = use_lazy_sram_qkvz ? SB.ver_qkvz[size_t(gdn_i)] : A.gdn_normed;
                if (dec_v2->use_v8_gdn_split) {
                    const uint64_t gb_pre_sram = A.rec_mid;  // 16 KiB F32 [64, T<=64], 100% dead during GDN!
                    const int s_gpre = sb.alloc();
                    const std::array<DirectTpcTensor, 13> gp_ts = {
                        t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T_total),
                        t2d(ab_dst,                   DType::BF16, Qwen4Dims::GDN_AB_DIM, T_total),
                        t3d(dec_v2->all_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                        t2d(gw.conv1d.addr,           DType::BF16, GDN_QKV_DIM, 4u),
                        t1d(gw.neg_exp_A.addr,        DType::F32,  GDN_HV),
                        t1d(gw.dt_bias.addr,          DType::F32,  GDN_HV),
                        t2d(attn_s_a,                 DType::F32,  64u, T_total),
                        t1d(gw.qkvz.s_int.addr,       DType::F32,  GDN_QKVZ_DIM),
                        t2d(conv_save_dst,            DType::BF16, GDN_QKV_DIM, T_total),
                        t2d(gb_pre_sram,              DType::F32,  64u, T_total),
                        t1d(A.mtp_pos_slots,          DType::I32,  16u),
                        t1d(A.mtp_pos_slots + 1408ull,DType::I32,  16u),
                        t4d(dec_v2->gdn_log_pool,     DType::F32,  64u, 41u, 16u, log_banks),
                    };
                    const std::array<uint32_t, 5> gp_srfs = {
                        T_slot, uint32_t(gdn_i), B, dec_v2->max_slots, 1u
                    };
                    add_tpc_tr(pl, sb, dec_v2->v8_gdn_pre_batch, gp_ts, gp_srfs, 96u, 24u, s_gproj, s_gpre);

                    const std::array<DirectTpcTensor, 8> gc_ts = {
                        t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T_total),
                        t2d(gb_pre_sram,              DType::F32,  64u, T_total),
                        t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                        t1d(gw.norm.addr,             DType::F32,  GDN_D),
                        t2d(A.gdn_normed_f8,          DType::F8,   GDN_Z_DIM, T_total),
                        t1d(A.mtp_pos_slots,          DType::I32,  16u),
                        t1d(A.mtp_pos_slots + 1408ull,DType::I32,  16u),
                        t4d(dec_v2->gdn_log_pool,     DType::F32,  64u, 41u, 16u, log_banks),
                    };
                    const std::array<uint32_t, 7> gc_srfs = {
                        f32_bits(kEps), T_slot, 1u, f32_bits(out_inv_s), uint32_t(gdn_i), B, dec_v2->max_slots
                    };
                    add_tpc_tr(pl, sb, dec_v2->v8_gdn_core_lazy, gc_ts, gc_srfs, B * 16u, 24u, s_gpre, s_sc);
                } else {
                const std::array<DirectTpcTensor, 15> gcs_ts = {
                    t2d(qkvz_dst,                 DType::BF16, GDN_QKVZ_DIM, T_total),
                    t2d(ab_dst,                   DType::BF16, Qwen4Dims::GDN_AB_DIM, T_total),
                    t3d(dec_v2->all_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                    t2d(gw.conv1d.addr,           DType::BF16, GDN_QKV_DIM, 4u),
                    t1d(gw.neg_exp_A.addr,        DType::F32,  GDN_HV),
                    t1d(gw.dt_bias.addr,          DType::F32,  GDN_HV),
                    t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                    t1d(gw.norm.addr,             DType::F32,  GDN_D),
                    t2d(attn_s_a,                 DType::F32,  64u, T_total),
                    t1d(gw.qkvz.s_int.addr,       DType::F32,  GDN_QKVZ_DIM),
                    t2d(conv_save_dst,            DType::BF16, GDN_QKV_DIM, T_total),
                    t2d(A.gdn_normed_f8,          DType::F8,   GDN_Z_DIM, T_total),
                    t1d(A.mtp_pos_slots,          DType::I32,  16u),
                    t1d(A.mtp_pos_slots + 1408ull,DType::I32,  16u),
                    t4d(dec_v2->gdn_log_pool,     DType::F32,  64u, 41u, 16u, log_banks),
                };
                const std::array<uint32_t, 7> gcs_srfs = {
                    f32_bits(kEps), T_slot, 1u, f32_bits(out_inv_s), uint32_t(gdn_i), B, dec_v2->max_slots
                };
                add_tpc_tr(pl, sb, dec_v2->v8_gdn_batch_wy_lazy, gcs_ts, gcs_srfs, B * 16u, 24u, s_gproj, s_sc);
                }
            } else {
            const bool zwrite_b   = use_v7_zw || use_wy;
            const uint32_t v3_flags   = apply_sc | (zwrite_b ? 0u : 2u /*write_state*/) | (is_spec ? 4u : 0u);
            const uint64_t gdn_isa    = use_v7_zw ? dec_v2->v7_gdn_batch_zwrite_bf16
                                                  : (use_wy ? dec_v2->v5_gdn_batch_wy : dec_v2->v3_gdn_batch_bf16);

            const std::array<DirectTpcTensor, 15> gcs_ts = {
                t2d(qkvz_dst,             DType::BF16, GDN_QKVZ_DIM, T_total),
                t2d(ab_dst,               DType::BF16, Qwen4Dims::GDN_AB_DIM, T_total),
                t3d(dec_v2->all_gdn_conv, DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                t3d(conv_out_a,           DType::BF16, GDN_QKV_DIM, conv_rows, out_dim_n),
                t2d(gw.conv1d.addr,       DType::BF16, GDN_QKV_DIM, 4u),
                t1d(gw.neg_exp_A.addr,    DType::F32,  GDN_HV),
                t1d(gw.dt_bias.addr,      DType::F32,  GDN_HV),
                t4d(dec_v2->all_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                t4d(rec_out_a,                DType::BF16, GDN_D, GDN_D, rec_heads, out_dim_n),
                t1d(gw.norm.addr,         DType::F32,  GDN_D),
                t2d(attn_s_a,             DType::F32,  64u, T_total),
                t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                t2d(A.gdn_normed,         DType::BF16, GDN_Z_DIM, T_total),
                t2d(A.gdn_normed_f8,      DType::F8,   GDN_Z_DIM, T_total),
                t1d(A.mtp_pos_slots,      DType::I32,  16u),
            };
            const std::array<uint32_t, 6> gcs_srfs = {
                f32_bits(kEps), T_slot, v3_flags, f32_bits(gdn_out_f8 ? out_inv_s : 0.0f), uint32_t(gdn_i), B
            };
            add_tpc_tr(pl, sb, gdn_isa, gcs_ts, gcs_srfs, B * 16u, 24u, s_gproj, s_sc);
            }
        } else {
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint32_t row_off = bi * T_slot;
                const uint64_t qkvz_b  = qkvz_dst        + uint64_t(row_off) * GDN_QKVZ_DIM * 2ull;
                const uint64_t ab_b    = ab_dst          + uint64_t(row_off) * Qwen4Dims::GDN_AB_DIM * 2ull;
                const uint64_t xs_b    = attn_s_a        + uint64_t(row_off) * 64ull * 4ull;
                const uint64_t out_bf  = A.gdn_normed    + uint64_t(row_off) * GDN_Z_DIM * 2ull;
                const uint64_t out_f8  = A.gdn_normed_f8 + uint64_t(row_off) * GDN_Z_DIM;
                const uint64_t cs_out  = is_spec
                    ? (SB.batch_tmp_gdn_conv + uint64_t(bi) * SB.batch_gdn_conv_stride + uint64_t(gdn_i) * kBatchGdnConvLayerBytes)
                    : dummy_hbm_addr;
                const uint64_t rs_out  = is_spec
                    ? (SB.batch_tmp_gdn_rec_bf16 + uint64_t(bi) * SB.batch_gdn_rec_stride + uint64_t(gdn_i) * kBatchGdnRecLayerBytes)
                    : dummy_hbm_addr;
                const int c_tag = btag_gdn_conv(gdn_i, bi);
                const int r_tag = btag_gdn_rec(gdn_i, bi);

                const std::array<DirectTpcTensor, 14> gcs_ts = {
                    t2d(qkvz_b,            DType::BF16, GDN_QKVZ_DIM, T_slot),
                    t2d(ab_b,              DType::BF16, Qwen4Dims::GDN_AB_DIM, T_slot),
                    t2d(dummy_hbm_addr,    DType::BF16, GDN_QKV_DIM,  3u),
                    t2d(cs_out,            DType::BF16, GDN_QKV_DIM,  3u),
                    t2d(gw.conv1d.addr,    DType::BF16, GDN_QKV_DIM,  4u),
                    t1d(gw.neg_exp_A.addr, DType::F32,  GDN_HV),
                    t1d(gw.dt_bias.addr,   DType::F32,  GDN_HV),
                    t3d(dummy_hbm_addr,    DType::BF16, GDN_D, GDN_D, GDN_HV),
                    t3d(rs_out,            DType::BF16, GDN_D, GDN_D, GDN_HV),
                    t1d(gw.norm.addr,      DType::F32,  GDN_D),
                    t2d(xs_b,              DType::F32,  64u, T_slot),
                    t1d(qkv_fp8 ? gw.qkvz.s_int.addr : A.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    t2d(out_bf,            DType::BF16, GDN_Z_DIM, T_slot),
                    t2d(out_f8,            DType::F8,   GDN_Z_DIM, T_slot),
                };
                const std::array<int, 14> gcs_tags = {
                    -1, -1, c_tag, is_spec ? -1 : c_tag, -1, -1, -1,
                    r_tag, is_spec ? -1 : r_tag, -1, -1, -1, -1, -1
                };
                const std::array<uint32_t, 5> gcs_srfs = {
                    f32_bits(kEps), T_slot, apply_sc, 1u /*write_state*/, f32_bits(gdn_out_f8 ? out_inv_s : 0.0f)
                };
                add_tpc_tr_tagged(pl, sb, dec_v2->gdn_conv_scan_bf16, gcs_ts, gcs_srfs,
                                  16u, 16u, (bi == 0u) ? s_gproj : -1, s_sc, gcs_tags, {});
            }
        }

        s_attn_out = sb.alloc();
        if (gdn_out_f8) {
            add_mme_tr(pl, sb, mme.get("gdn_out_f8" + rtag), A.gdn_normed_f8, gw.out.w.addr, A.block_out, s_sc, s_attn_out);
            attn_out_col_s = gw.out.s.addr;
            attn_out_fp8   = true;
        } else {
            add_mme_tr(pl, sb, mme.get("gdn_out_bf16" + rtag), A.gdn_normed, gw.out.bf16.addr, A.block_out, s_sc, s_attn_out);
        }
    } else if (qsa_split_phase == 2) {
        const auto& qw = lw.qsa;
        const bool qsa_o_f8 = eff_qsa_fp8 && use_fp8_core && qw.o.has_fp8();
        s_attn_out = sb.alloc();
        if (qsa_o_f8) {
            add_mme_tr(pl, sb, mme.get("qsa_o_f8" + rtag), A.attn_gated_f8, qw.o.w.addr, A.block_out, wait_in, s_attn_out);
            attn_out_col_s = qw.o.s.addr;
            attn_out_fp8   = true;
        } else {
            add_mme_tr(pl, sb, mme.get("qsa_o_bf16" + rtag), A.attn_gated, qw.o.bf16.addr, A.block_out, wait_in, s_attn_out);
        }
    } else {
        const auto& qw = lw.qsa;
        const int qi   = full_attn_idx(lid);
        const bool qsa_o_f8 = eff_qsa_fp8 && use_fp8_core && qw.o.has_fp8();
        const uint32_t slot_comp_cap = slot_kv_cap / QSA_IDX_RATIO;

        const int s_qkv = sb.alloc();
        if (overlap_q1_u_f8) {
            const int s_q1 = sb.alloc();
            add_mme_tr(pl, sb, mme.get("qsa_idx_qk_bf16" + rtag), attn_in_addr, qw.idx_qk.addr, A.idx_qk, s_hc1_mx, s_qkv);
            {
                const std::array<DirectTpcTensor, 4> ts_q = {
                    t2d(attn_in_addr,   DType::BF16, H,   T_total),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                    t2d(A.u_f8,         DType::F8,   H,   T_total),
                    t2d(A.u_s,          DType::F32,  64u, T_total),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T_total, 24u, s_hc1_mx, s_q1);
            }
            add_mme_tr(pl, sb, mme.get("qsa_qkvg_f8" + rtag), A.u_f8, qw.qkv.w.addr, A.qkvg, s_q1, s_qkv);
        } else {
            if (qkv_fp8) {
                add_mme_tr(pl, sb, mme.get("qsa_qkvg_f8" + rtag), A.u_f8, qw.qkv.w.addr, A.qkvg, s_hc1_mx, s_qkv);
            } else {
                add_mme_tr(pl, sb, mme.get("qsa_qkvg_bf16" + rtag), attn_in_addr, qw.qkv.bf16.addr, A.qkvg, s_hc1_mx, s_qkv);
            }
            add_mme_tr(pl, sb, mme.get("qsa_idx_qk_bf16" + rtag), attn_in_addr, qw.idx_qk.addr, A.idx_qk, -1, s_qkv);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(lw.attn_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, -1, s_qkv);
        }

        // Decode V6 D3b: Single-Launch 24-TPC Batched QSA Pre-Attention (10 launches/step vs 80-160!)
        const uint64_t q_grp_lane_bytes = uint64_t(T_slot) * QSA_HQ * QSA_D * 2ull;
        const uint64_t idx_q_lane_bytes = uint64_t(T_slot) * QSA_IDX_HQ * QSA_IDX_D * 2ull;
        const int s_pre = sb.alloc();
        const bool use_v6_qsa_pre = (dec_v2 != nullptr && dec_v2->use_v6_qsa_pre_batch &&
                                     kv_dt == DType::F8 &&
                                     dec_v2->kv_buddy_arena_addr != 0ull &&
                                     dec_v2->kv_buddy_arena_rows > 0u);
        if (use_v6_qsa_pre) {
            DirectTpcTensor t_qout{};
            t_qout.addr     = A.q_grp;
            t_qout.dtype    = DType::BF16;
            t_qout.dims     = 5u;
            t_qout.sizes[0] = QSA_D;
            t_qout.sizes[1] = QSA_GRP;
            t_qout.sizes[2] = T_slot;
            t_qout.sizes[3] = QSA_HKV;
            t_qout.sizes[4] = B;
            const std::array<DirectTpcTensor, 15> ts_pre = {
                t2d(A.qkvg,                      DType::BF16, QSA_QKV_G_DIM, T_total),
                t1d(qw.q_norm.addr,              DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,              DType::F32,  QSA_D),
                t2d(rope_addr,                   DType::F32,  QSA_ROPE_DIM,  rope_cap),
                t1d(A.positions,                 DType::I32,  T_total),
                t_qout,
                t2d(dec_v2->kv_buddy_arena_addr, DType::F8,   QSA_D,         dec_v2->kv_buddy_arena_rows),
                t2d(dec_v2->kv_buddy_arena_addr, DType::BF16, QSA_IDX_D,     dec_v2->kv_buddy_arena_rows),
                t2d(A.idx_qk,                    DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, T_total),
                t1d(qw.idx_q_norm.addr,          DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr,          DType::F32,  QSA_IDX_D),
                t3d(A.idx_q,                     DType::BF16, QSA_IDX_D, QSA_IDX_HQ, T_total),
                t2d(A.u_s,                       DType::F32,  64u, T_total),
                t1d(qkv_fp8 ? qw.qkv.s.addr : A.dummy_s, DType::F32, QSA_QKV_G_DIM),
                t2d(A.mtp_pos_slots + 1024ull,   DType::I32,  2u, 16u),
            };
            if (dec_v2->use_v8_qsa_pre) {
                const std::array<uint32_t, 5> srf_pre8 = {
                    f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u, T_slot, uint32_t(qi), B
                };
                add_tpc_tr(pl, sb, dec_v2->v8_qsa_pre_batch_f8kv, ts_pre, srf_pre8,
                           24u, 24u, s_qkv, s_pre);
            } else {
                const std::array<uint32_t, 4> srf_pre = {
                    f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u, T_slot, uint32_t(qi)
                };
                add_tpc_tr(pl, sb, dec_v2->v4_qsa_pre_batch_f8kv, ts_pre, srf_pre,
                           24u * T_total, 24u, s_qkv, s_pre);
            }
        } else {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint32_t row_off = bi * T_slot;
            const uint64_t qkvg_b  = A.qkvg      + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
            const uint64_t pos_b   = A.positions + uint64_t(row_off) * 4ull;
            const uint64_t qgrp_b  = A.q_grp     + uint64_t(bi) * q_grp_lane_bytes;
            const uint64_t iqk_b   = A.idx_qk    + uint64_t(row_off) * Qwen4Dims::QSA_IDX_QK_DIM * 2ull;
            const uint64_t iq_b    = A.idx_q     + uint64_t(bi) * idx_q_lane_bytes;
            const uint64_t us_b    = A.u_s       + uint64_t(row_off) * 64ull * 4ull;

            const std::array<DirectTpcTensor, 16> ts_pre = {
                t2d(qkvg_b,             DType::BF16, QSA_QKV_G_DIM, T_slot),
                t1d(qw.q_norm.addr,     DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,     DType::F32,  QSA_D),
                t2d(rope_addr,          DType::F32,  QSA_ROPE_DIM,  rope_cap),
                t1d(pos_b,              DType::I32,  T_slot),
                t4d(qgrp_b,             DType::BF16, QSA_D, QSA_GRP, T_slot, QSA_HKV),
                t3d(dummy_hbm_addr,     kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                t3d(dummy_hbm_addr,     kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                t2d(iqk_b,              DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, T_slot),
                t1d(qw.idx_q_norm.addr, DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr, DType::F32,  QSA_IDX_D),
                t3d(iq_b,               DType::BF16, QSA_IDX_D, QSA_IDX_HQ, T_slot),
                t2d(dummy_hbm_addr,     DType::BF16, QSA_IDX_D, slot_kv_cap),
                t2d(dummy_hbm_addr,     DType::BF16, QSA_IDX_D, slot_comp_cap),
                t2d(us_b,               DType::F32,  64u, T_slot),
                t1d(qkv_fp8 ? qw.qkv.s.addr : A.dummy_s, DType::F32, QSA_QKV_G_DIM),
            };
            const std::array<int, 16> pre_tags = {
                -1, -1, -1, -1, -1, -1,
                btag_qsa_k(qi, bi), btag_qsa_v(qi, bi),
                -1, -1, -1, -1,
                btag_qsa_raw_k(qi, bi), btag_qsa_comp_k(qi, bi),
                -1, -1
            };
            const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
            add_tpc_tr_tagged(pl, sb, kb.opt_dec_qsa_pre, ts_pre, srf_pre,
                              24u * T_slot, 24u, (bi == 0u) ? s_qkv : -1, s_pre, pre_tags, {});
        }
        }

        // Optional Per-Lane Sparse Indexer (`W=1024/2048/4096/8192` Batched Single-Wave OR ping-pong / 2-tile!)
        int s_pre_attn = s_pre;
        if (sparse_w > 0u) {
            if (!opt_idx || !opt_idx->available) {
                throw std::runtime_error("BatchDecodeChain: sparse_w > 0 requires opt_idx_bf16!");
            }
            const uint64_t dots_buf[2] = { A.idx_dots, A.idx_dots + 1024ull * 1024ull };
            const uint32_t R_idx = (T_slot == 6u && !opt_idx->mme_idx.has("idx_score_bf16_R6_W" + std::to_string(std::min(sparse_w, 16384u))))
                                       ? 8u : T_slot;
            if (sparse_w <= 16384u) {
                const std::string mn = "idx_score_bf16_R" + std::to_string(R_idx) + "_W" + std::to_string(sparse_w);
                const auto& m_idx = opt_idx->mme_idx.get(mn);
                const uint64_t lane_dots_bytes  = uint64_t(T_slot) * QSA_IDX_HQ * sparse_w * 2ull;
                const uint64_t total_dots_bytes = uint64_t(B) * lane_dots_bytes;
                const bool use_v7_idx = (dec_v2 != nullptr && dec_v2->use_v7_idx_batch &&
                                         R_idx == T_slot &&
                                         total_dots_bytes <= 2ull * 1024ull * 1024ull);
                if (use_v7_idx) {
                    // Decode V7 Batched Single-Wave Indexer: ALL B MMEs back-to-back into A.idx_dots -> ONE 24-TPC single_topk!
                    const int s_idx_mme = sb.alloc();
                    const int s_idx_all = sb.alloc();
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint64_t iq_b   = A.idx_q    + uint64_t(bi) * idx_q_lane_bytes;
                        const uint64_t dots_b = A.idx_dots + uint64_t(bi) * lane_dots_bytes;
                        const int w_sob = (bi == 0u) ? s_pre : -1;
                        pl.add_mme(m_idx, iq_b, dummy_hbm_addr, dots_b, 0,
                                   w_sob, sb.get(w_sob), s_idx_mme,
                                   {-1, btag_qsa_comp_k(qi, bi), -1, -1});
                        sb.add(s_idx_mme, m_idx.signal_count);
                    }
                    const std::array<DirectTpcTensor, 8> ts = {
                        t3d(A.idx_dots,  DType::BF16, sparse_w, QSA_IDX_HQ, T_total),
                        t1d(A.positions, DType::I32,  T_total),
                        t2d(A.dummy_s,   DType::F32,  QSA_IDX_HQ, T_total),
                        t1d(A.dummy_s,   DType::F32,  sparse_w),
                        t2d(A.blk_ids,   DType::I32,  QSA_IDX_BLOCKS, T_total),
                        t1d(A.sel_lens,  DType::I32,  T_total),
                        t2d(A.blk_mask,  DType::I32,  1u, T_total),
                        t1d(A.dummy_s,   DType::I32,  64u),
                    };
                    const std::array<uint32_t, 2> srfs = {f32_bits(kIdxScale), 2u};
                    add_tpc_tr(pl, sb, opt_idx->single_topk, ts, srfs, T_total, 24u, s_idx_mme, s_idx_all);
                    s_pre_attn = s_idx_all;
                } else {
                int buf_free[2] = { s_pre, s_pre };
                const int s_idx_all = sb.alloc();
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const int buf_i = int(bi & 1u);
                    const uint32_t row_off = bi * T_slot;
                    const uint64_t iq_b    = A.idx_q     + uint64_t(bi) * idx_q_lane_bytes;
                    const uint64_t pos_b   = A.positions + uint64_t(row_off) * 4ull;
                    const uint64_t blks_b  = A.blk_ids   + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                    const uint64_t slen_b  = A.sel_lens  + uint64_t(row_off) * 4ull;
                    const uint64_t bmsk_b  = A.blk_mask  + uint64_t(row_off) * 4ull;

                    const int s_md = sb.alloc();
                    pl.add_mme(m_idx, iq_b, dummy_hbm_addr, dots_buf[buf_i], 0,
                               buf_free[buf_i], sb.get(buf_free[buf_i]), s_md,
                               {-1, btag_qsa_comp_k(qi, bi), -1, -1});
                    sb.add(s_md, m_idx.signal_count);

                    const bool is_tail = (bi + 2u >= B);
                    const int s_sel = is_tail ? s_idx_all : sb.alloc();
                    const std::array<DirectTpcTensor, 8> ts = {
                        t3d(dots_buf[buf_i], DType::BF16, sparse_w, QSA_IDX_HQ, T_slot),
                        t1d(pos_b,           DType::I32,  T_slot),
                        t2d(A.dummy_s,       DType::F32,  QSA_IDX_HQ, T_slot),
                        t1d(A.dummy_s,       DType::F32,  sparse_w),
                        t2d(blks_b,          DType::I32,  QSA_IDX_BLOCKS, T_slot),
                        t1d(slen_b,          DType::I32,  T_slot),
                        t2d(bmsk_b,          DType::I32,  1u, T_slot),
                        t1d(A.dummy_s,       DType::I32,  64u),
                    };
                    const std::array<uint32_t, 2> srfs = {f32_bits(kIdxScale), 2u};
                    add_tpc_tr(pl, sb, opt_idx->single_topk, ts, srfs, T_slot, 24u, s_md, s_sel);
                    buf_free[buf_i] = s_sel;
                }
                s_pre_attn = s_idx_all;
                }
            } else {
                // 2-tile W=16384 (`64K..128K` ctx, N_cap = 32768 blocks!)
                constexpr uint32_t W_mt = 16384u;
                constexpr uint32_t N_cap = 32768u;
                const std::string mn = "idx_score_bf16_R" + std::to_string(R_idx) + "_W16384";
                const auto& m_idx = opt_idx->mme_idx.get(mn);
                int prev_lane_s = s_pre;
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint32_t row_off = bi * T_slot;
                    const uint64_t iq_b    = A.idx_q     + uint64_t(bi) * idx_q_lane_bytes;
                    const uint64_t pos_b   = A.positions + uint64_t(row_off) * 4ull;
                    const uint64_t blks_b  = A.blk_ids   + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                    const uint64_t slen_b  = A.sel_lens  + uint64_t(row_off) * 4ull;
                    const uint64_t bmsk_b  = A.blk_mask  + uint64_t(row_off) * 4ull;

                    const int s_rd_both = sb.alloc();
                    for (uint32_t tl = 0u; tl < 2u; ++tl) {
                        const int s_md = sb.alloc();
                        const int b_tag = (tl == 0u) ? btag_qsa_comp_k(qi, bi) : btag_qsa_comp_k_t1(qi, bi);
                        pl.add_mme(m_idx, iq_b, dummy_hbm_addr, dots_buf[tl], 0,
                                   prev_lane_s, sb.get(prev_lane_s), s_md,
                                   {-1, b_tag, -1, -1});
                        sb.add(s_md, m_idx.signal_count);

                        const std::array<DirectTpcTensor, 5> rts = {
                            t3d(dots_buf[tl], DType::BF16, W_mt, QSA_IDX_HQ, T_slot),
                            t1d(pos_b,        DType::I32,  T_slot),
                            t2d(A.dummy_s,    DType::F32,  QSA_IDX_HQ, T_slot),
                            t1d(A.dummy_s,    DType::F32,  W_mt),
                            t2d(A.idx_scores, DType::BF16, N_cap, T_slot),
                        };
                        const std::array<uint32_t, 3> rsr = {f32_bits(kIdxScale), tl * W_mt, 0u};
                        add_tpc_tr(pl, sb, opt_idx->reduce_u16, rts, rsr, T_slot * 32u, 24u, s_md, s_rd_both);
                    }
                    const int s_sel = sb.alloc();
                    const std::array<DirectTpcTensor, 5> tts = {
                        t2d(A.idx_scores, DType::BF16, N_cap, T_slot),
                        t1d(pos_b,        DType::I32,  T_slot),
                        t2d(blks_b,       DType::I32,  QSA_IDX_BLOCKS, T_slot),
                        t1d(slen_b,       DType::I32,  T_slot),
                        t2d(bmsk_b,       DType::I32,  1u, T_slot),
                    };
                    const std::array<uint32_t, 1> tsr = {2u};
                    add_tpc_tr(pl, sb, opt_idx->topk_u16, tts, tsr, T_slot, 24u, s_rd_both, s_sel);
                    prev_lane_s = s_sel;
                }
                s_pre_attn = prev_lane_s;
            }
        }

        // Decode V7 Split-Phase 1: Build B-lane Bitonic-4096 Unions in ONE 24-TPC launch and return!
        // Subsequent zero-patch chunk plans run 2-Bank Pipelined MME Union-Gather + Finalize, then Phase 2 runs O_proj..MoE!
        if (qsa_split_phase == 1) {
            const V7QsaUnionSram us = V7QsaUnionSram::make(A, B, T_slot, sparse_w, *dec_v2);
            const std::array<DirectTpcTensor, 5> ts_u = {
                t2d(A.positions, DType::I32, T_slot, B),
                t3d(A.blk_ids,   DType::I32, QSA_IDX_BLOCKS, T_slot, B),
                t2d(us.u_blks,   DType::I32, 4096u, B),
                t2d(us.u_mask,   DType::I32, 4096u, B),
                t2d(us.u_meta,   DType::I32, 64u,   B),
            };
            const std::array<uint32_t, 3> srf_u = {T_slot, 1u /*allow_sparse*/, us.k_tiles * 512u};
            add_tpc_tr(pl, sb, dec_v2->v7_qsa_union_batch, ts_u, srf_u,
                       B, std::min(24u, B), s_pre_attn, sig_final_sob);
            return sig_final_sob;
        }

        // Track 2 Decode V3 4-Lane 24-TPC Batched QSA Attention:
        //   - For `T_slot >= 2` OR short dense (`sparse_w == 0 && !dense_splitk`): 4-lane direct FlashGQA
        //     (2 launches for B=8, 0 Split-K scratch writes, 0 qsa_merge launches, 100% 24-TPC at T_slot=4,8!).
        //   - For `T_slot == 1` long dense / sparse (FP8 KV): 4-lane Split-K (`n_splits=3`, 24 items/launch!)
        //     followed by ONE single 24-TPC `qsa_merge` launch across all B lanes!
        const int s_att = sb.alloc();
        const uint64_t qsa_b4_isa = (kv_dt == DType::F8) ? dec_v2->v3_qsa_attn_b4_f8kv : dec_v2->v3_qsa_attn_b4;
        const bool use_v8_mme_qsa = (qsa_mme_tiles > 0u && dec_v2 != nullptr && dec_v2->use_v8_qsa_mme &&
                                     kv_dt == DType::F8 && sparse_w == 0u && !dense_splitk &&
                                     (T_slot == 2u || T_slot == 4u || T_slot == 6u || T_slot == 8u) &&
                                     dec_v2->kv_buddy_arena_addr != 0ull && dec_v2->kv_buddy_arena_rows > 0u &&
                                     dec_v2->mme_opt != nullptr);
        const bool use_v8_mt_qsa = !use_v8_mme_qsa && (dec_v2 != nullptr && dec_v2->use_v8_qsa_mt &&
                                    kv_dt == DType::F8 && sparse_w == 0u && !dense_splitk &&
                                    T_slot >= 2u && T_slot <= 8u && ((T_slot & 1u) == 0u) &&
                                    dec_v2->kv_buddy_arena_addr != 0ull && dec_v2->kv_buddy_arena_rows > 0u);
        const bool use_b4_direct = !use_v8_mme_qsa && !use_v8_mt_qsa && dec_v2->use_v3_qsa_b4 && (qsa_b4_isa != 0ull) &&
                                   ((T_slot >= 2u) || (sparse_w == 0u && !dense_splitk));
        const bool use_b4_split  = !use_v8_mme_qsa && !use_v8_mt_qsa && dec_v2->use_v3_qsa_b4 && (kv_dt == DType::F8) &&
                                   (dec_v2->v3_qsa_split_b4_f8kv != 0ull) && !use_b4_direct;
        if (use_v8_mme_qsa) {
            // Decode V8.14 Batched Dense MME-Backed QSA Attention (P=256 tiles, ZERO per-lane patching!):
            //   100%-dead SRAM banks during QSA:
            //     A.idx_dots   (2.00 MiB) -> K_sram [256, 256, G<=16] BF16
            //     A.rec_mid    (2.00 MiB) -> V_sram [256, 256, G<=16] BF16
            //     A.y_f32      (4.00 MiB) -> S_sram (1.0M) + P_sram (0.5M) + O_tile (1.0M) + O_acc (1.0M) = 3.50 MiB
            //     A.logits_raw (3.79 MiB) -> m_tile/l_tile/m_acc/l_acc [64, M*G<=1024] F32 = 4 x 256K = 1.00 MiB
            //                                (1 full 256B cache line per item -> ZERO cross-core L1D false sharing!)
            const uint64_t k_sram = A.idx_dots;
            const uint64_t v_sram = A.rec_mid;
            const uint64_t s_sram = A.y_f32;
            const uint64_t p_sram = A.y_f32 + 1024ull * 1024ull;
            const uint64_t o_tile = A.y_f32 + 1536ull * 1024ull;
            const uint64_t o_acc  = A.y_f32 + 2560ull * 1024ull;
            const uint64_t m_tile = A.logits_raw;
            const uint64_t l_tile = A.logits_raw + 256ull * 1024ull;
            const uint64_t m_acc  = A.logits_raw + 512ull * 1024ull;
            const uint64_t l_acc  = A.logits_raw + 768ull * 1024ull;
            const uint32_t M_q    = 8u * T_slot;
            int prev_qsa_s        = s_pre_attn;

            const uint32_t max_bc = []() -> uint32_t {
                const char* ev = std::getenv("QWEN4_DEC_V8_QSA_MME_MAX_BC");
                const int v = (ev && ev[0]) ? std::atoi(ev) : 8;
                return (v >= 8) ? 8u : ((v >= 4) ? 4u : ((v >= 2) ? 2u : 1u));
            }();
            for (uint32_t b0 = 0u; b0 < B; ) {
                uint32_t rem = std::min(B - b0, max_bc);
                uint32_t bc  = (rem >= 8u) ? 8u : ((rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u));
                const uint32_t G_c    = 2u * bc;
                const bool last_chunk = (b0 + bc == B);
                const std::string tag = "_b" + std::to_string(G_c) + "_M" + std::to_string(M_q) + "_P256";
                const auto& m_qk      = dec_v2->mme_opt->get("qsa_dense_qk" + tag);
                const auto& m_pv      = dec_v2->mme_opt->get("qsa_dense_pv" + tag);
                const uint64_t q_src  = A.q_grp + uint64_t(b0) * q_grp_lane_bytes;

                for (uint32_t ti = 0u; ti < qsa_mme_tiles; ++ti) {
                    const uint32_t t_base = ti * 256u;
                    const bool is_first   = (ti == 0u);
                    const bool is_last    = (ti + 1u == qsa_mme_tiles);
                    const bool dir_acc0   = (qsa_mme_tiles >= 2u && is_first);

                    const int s_g  = sb.alloc();
                    const int s_qk = sb.alloc();
                    const int s_sm = sb.alloc();
                    const int s_pv = sb.alloc();
                    {
                        const std::array<DirectTpcTensor, 5> ts_g = {
                            t2d(dec_v2->kv_buddy_arena_addr, DType::F8,   QSA_D, dec_v2->kv_buddy_arena_rows),
                            t2d(A.mtp_pos_slots + 1024ull,   DType::I32,  2u,    16u),
                            t1d(A.positions,                 DType::I32,  T_total),
                            t3d(k_sram,                      DType::BF16, QSA_D, 256u, G_c),
                            t3d(v_sram,                      DType::BF16, QSA_D, 256u, G_c),
                        };
                        const std::array<uint32_t, 5> srf_g = {b0, T_slot, uint32_t(qi), t_base, G_c};
                        add_tpc_tr(pl, sb, dec_v2->v8_qsa_mme_gather, ts_g, srf_g, G_c * 16u, 24u, prev_qsa_s, s_g);
                    }
                    add_mme_tr(pl, sb, m_qk, q_src, k_sram, s_sram, s_g, s_qk);
                    {
                        const std::array<DirectTpcTensor, 5> ts_sm = {
                            t3d(s_sram,                        DType::F32,  256u, M_q, G_c),
                            t1d(A.positions,                   DType::I32,  T_total),
                            t3d(p_sram,                        DType::BF16, 256u, M_q, G_c),
                            t2d(dir_acc0 ? m_acc : m_tile,     DType::F32,  64u,  M_q * G_c),
                            t2d(dir_acc0 ? l_acc : l_tile,     DType::F32,  64u,  M_q * G_c),
                        };
                        const std::array<uint32_t, 5> srf_sm = {f32_bits(kQsaScale), b0, T_slot, M_q, t_base};
                        add_tpc_tr(pl, sb, dec_v2->v8_qsa_mme_sm, ts_sm, srf_sm, G_c * M_q, 24u, s_qk, s_sm);
                    }
                    add_mme_tr(pl, sb, m_pv, p_sram, v_sram, dir_acc0 ? o_acc : o_tile, s_sm, s_pv);

                    if (dir_acc0) {
                        prev_qsa_s = s_pv;
                    } else {
                        const int s_fin = (last_chunk && is_last) ? s_att : sb.alloc();
                        const std::array<DirectTpcTensor, 9> ts_fn = {
                            t3d(o_tile,          DType::F32,  QSA_D, M_q, G_c),
                            t2d(m_tile,          DType::F32,  64u,   M_q * G_c),
                            t2d(l_tile,          DType::F32,  64u,   M_q * G_c),
                            t3d(o_acc,           DType::F32,  QSA_D, M_q, G_c),
                            t2d(m_acc,           DType::F32,  64u,   M_q * G_c),
                            t2d(l_acc,           DType::F32,  64u,   M_q * G_c),
                            t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, T_total),
                            t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, T_total),
                            t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, T_total),
                        };
                        const uint32_t fn_flags = (is_last ? 1u : 0u) | (is_first ? 2u : 0u) | 4u /*apply_gate*/;
                        const std::array<uint32_t, 5> srf_fn = {
                            b0, T_slot, M_q, fn_flags, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)
                        };
                        add_tpc_tr(pl, sb, dec_v2->v8_qsa_mme_fin, ts_fn, srf_fn, G_c * M_q, 24u, s_pv, s_fin);
                        prev_qsa_s = s_fin;
                    }
                }
                b0 += bc;
            }
        } else if (use_v8_mt_qsa) {
            DirectTpcTensor t_qin{};
            t_qin.addr = A.q_grp; t_qin.dtype = DType::BF16; t_qin.dims = 5u;
            t_qin.sizes[0] = QSA_D; t_qin.sizes[1] = QSA_GRP; t_qin.sizes[2] = T_slot;
            t_qin.sizes[3] = QSA_HKV; t_qin.sizes[4] = B;
            const std::array<DirectTpcTensor, 7> ts_mt = {
                t_qin,
                t2d(dec_v2->kv_buddy_arena_addr, DType::F8,   QSA_D, dec_v2->kv_buddy_arena_rows),
                t2d(A.mtp_pos_slots + 1024ull,   DType::I32,  2u,    16u),
                t2d(A.qkvg,                      DType::BF16, QSA_QKV_G_DIM, T_total),
                t1d(A.positions,                 DType::I32,  T_total),
                t2d(A.attn_gated,                DType::BF16, Qwen4Dims::QSA_Q_DIM, T_total),
                t2d(A.attn_gated_f8,             DType::F8,   Qwen4Dims::QSA_Q_DIM, T_total),
            };
            const std::array<uint32_t, 6> srf_mt = {
                f32_bits(kQsaScale), 2u /*apply_gate*/, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f),
                T_slot, B, uint32_t(qi)
            };
            const uint32_t mt_work = 4u * B;
            add_tpc_tr(pl, sb, dec_v2->v8_qsa_attn_mt_f8kv, ts_mt, srf_mt,
                       mt_work, std::min(24u, mt_work), s_pre_attn, s_att);
        } else if (use_b4_direct) {
            // 3-lane wave packing for T_slot=4 (B>=5) and T_slot=8 (B==6) eliminates 24-TPC tail waves:
            //   B=8 T=4: 3+3+2 = 3 waves (24+24+16) vs 4+4 = 4 waves (32->2w + 32->2w) -> -25% QSA time!
            //   B=16 T=4: 3*5+1 = 6 waves vs 4*4 = 8 waves -> -25% QSA time!
            const uint32_t lane_step = ((T_slot == 4u && B >= 5u) || (T_slot == 8u && B == 6u)) ? 3u : 4u;
            for (uint32_t bi0 = 0u; bi0 < B; bi0 += lane_step) {
                const uint32_t nl      = std::min(lane_step, B - bi0);
                const uint32_t row_off = bi0 * T_slot;
                const uint32_t nl_rows = nl * T_slot;
                const uint64_t qgrp_c  = A.q_grp         + uint64_t(bi0) * q_grp_lane_bytes;
                const uint64_t qkvg_c  = A.qkvg          + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
                const uint64_t pos_c   = A.positions     + uint64_t(row_off) * 4ull;
                const uint64_t blks_c  = A.blk_ids       + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t ag_c    = A.attn_gated    + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM * 2ull;
                const uint64_t ag_f8_c = A.attn_gated_f8 + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM;

                const std::array<DirectTpcTensor, 14> ts_att = {
                    t4d(qgrp_c,         DType::BF16, QSA_D, QSA_GRP, T_slot * QSA_HKV, nl),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t2d(qkvg_c,         DType::BF16, QSA_QKV_G_DIM, nl_rows),
                    t1d(pos_c,          DType::I32,  nl_rows),
                    t2d(blks_c,         DType::I32,  QSA_IDX_BLOCKS, nl_rows),
                    t2d(ag_c,           DType::BF16, Qwen4Dims::QSA_Q_DIM, nl_rows),
                    t2d(ag_f8_c,        DType::F8,   Qwen4Dims::QSA_Q_DIM, nl_rows),
                };
                auto ktag = [&](uint32_t j) -> int { return (j < nl) ? btag_qsa_k(qi, bi0 + j) : -1; };
                auto vtag = [&](uint32_t j) -> int { return (j < nl) ? btag_qsa_v(qi, bi0 + j) : -1; };
                const std::array<int, 14> att_tags = {
                    -1, ktag(0), vtag(0), ktag(1), vtag(1), ktag(2), vtag(2), ktag(3), vtag(3),
                    -1, -1, -1, -1, -1
                };
                const uint32_t b4_flags = ((sparse_w > 0u) ? 1u : 0u) | 2u /*apply_gate*/;
                const std::array<uint32_t, 5> srf_att = {
                    f32_bits(kQsaScale), b4_flags, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f), T_slot, nl
                };
                const uint32_t work = nl * 2u * T_slot;
                add_tpc_tr_tagged(pl, sb, qsa_b4_isa, ts_att, srf_att,
                                  work, std::min(24u, work), (bi0 == 0u) ? s_pre_attn : -1, s_att, att_tags, {});
            }
        } else if (use_b4_split) {
            const uint32_t n_splits   = (B <= 2u) ? 6u : ((B == 3u) ? 4u : 3u);
            const uint64_t rk_po_sz   = uint64_t(QSA_D) * QSA_GRP * n_splits * 4ull;
            const uint64_t rk_pml_sz  = uint64_t(QSA_GRP) * n_splits * 4ull;
            const uint64_t po_total   = align_up(uint64_t(2u * T_total) * rk_po_sz, 256ull);
            const uint64_t pml_total  = align_up(uint64_t(2u * T_total) * rk_pml_sz, 256ull);
            const bool use_sram_po    = (po_total + 2ull * pml_total <= 2ull * 1024ull * 1024ull);
            const uint64_t po_base    = use_sram_po ? A.idx_dots : SB.batch_qsa_part_o;
            const uint64_t pm_base    = use_sram_po ? (po_base + po_total) : SB.batch_qsa_part_ml;
            const uint64_t pl_base    = pm_base + pml_total;

            const int s_sp = sb.alloc();
            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                const uint32_t nl      = std::min(4u, B - bi0);
                const uint32_t row_off = bi0 * T_slot;
                const uint32_t nl_rows = nl * T_slot;
                const uint32_t rk_off  = 2u * row_off;
                const uint64_t qgrp_c  = A.q_grp     + uint64_t(bi0) * q_grp_lane_bytes;
                const uint64_t pos_c   = A.positions + uint64_t(row_off) * 4ull;
                const uint64_t blks_c  = A.blk_ids   + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t po_c    = po_base     + uint64_t(rk_off) * rk_po_sz;
                const uint64_t pm_c    = pm_base     + uint64_t(rk_off) * rk_pml_sz;
                const uint64_t pl_c    = pl_base     + uint64_t(rk_off) * rk_pml_sz;

                const std::array<DirectTpcTensor, 14> ts_sp = {
                    t4d(qgrp_c,         DType::BF16, QSA_D, QSA_GRP, T_slot * QSA_HKV, nl),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t1d(pos_c,          DType::I32,  nl_rows),
                    t2d(blks_c,         DType::I32,  QSA_IDX_BLOCKS, nl_rows),
                    t4d(po_c,           DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * nl_rows),
                    t3d(pm_c,           DType::F32,  QSA_GRP, n_splits, 2u * nl_rows),
                    t3d(pl_c,           DType::F32,  QSA_GRP, n_splits, 2u * nl_rows),
                };
                auto ktag = [&](uint32_t j) -> int { return (j < nl) ? btag_qsa_k(qi, bi0 + j) : -1; };
                auto vtag = [&](uint32_t j) -> int { return (j < nl) ? btag_qsa_v(qi, bi0 + j) : -1; };
                const std::array<int, 14> sp_tags = {
                    -1, ktag(0), vtag(0), ktag(1), vtag(1), ktag(2), vtag(2), ktag(3), vtag(3),
                    -1, -1, -1, -1, -1
                };
                const std::array<uint32_t, 5> srf_sp = {
                    f32_bits(kQsaScale), n_splits, (sparse_w > 0u) ? 1u : 0u, T_slot, nl
                };
                const uint32_t work = nl * 2u * T_slot * n_splits;
                add_tpc_tr_tagged(pl, sb, dec_v2->v3_qsa_split_b4_f8kv, ts_sp, srf_sp,
                                  work, std::min(24u, work), (bi0 == 0u) ? s_pre_attn : -1, s_sp, sp_tags, {});
            }
            // ONE single 24-TPC batched merge across ALL B lanes!
            const std::array<DirectTpcTensor, 6> ts_mg = {
                t4d(po_base,         DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * T_total),
                t3d(pm_base,         DType::F32,  QSA_GRP, n_splits, 2u * T_total),
                t3d(pl_base,         DType::F32,  QSA_GRP, n_splits, 2u * T_total),
                t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, T_total),
                t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, T_total),
                t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, T_total),
            };
            const std::array<uint32_t, 3> srf_mg = {n_splits, 1u, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)};
            add_tpc_tr(pl, sb, dec_v2->qsa_merge, ts_mg, srf_mg, 16u * T_total, 24u, s_sp, s_att);
        } else if (sparse_w == 0u && !dense_splitk && kb.opt_dec_qsa_attn_q8 != 0ull) {
            const uint32_t q8_work = 2u * T_slot;
            const uint32_t q8_tpcs = std::min(24u, q8_work);
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint32_t row_off = bi * T_slot;
                const uint64_t qgrp_b  = A.q_grp         + uint64_t(bi) * q_grp_lane_bytes;
                const uint64_t qkvg_b  = A.qkvg          + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
                const uint64_t pos_b   = A.positions     + uint64_t(row_off) * 4ull;
                const uint64_t blks_b  = A.blk_ids       + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t ag_b    = A.attn_gated    + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM * 2ull;
                const uint64_t ag_f8_b = A.attn_gated_f8 + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM;

                const std::array<DirectTpcTensor, 8> ts_att = {
                    t4d(qgrp_b,         DType::BF16, QSA_D, QSA_GRP, T_slot, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t2d(qkvg_b,         DType::BF16, QSA_QKV_G_DIM, T_slot),
                    t1d(pos_b,          DType::I32,  T_slot),
                    t2d(blks_b,         DType::I32,  QSA_IDX_BLOCKS, T_slot),
                    t2d(ag_b,           DType::BF16, Qwen4Dims::QSA_Q_DIM, T_slot),
                    t2d(ag_f8_b,        DType::F8,   Qwen4Dims::QSA_Q_DIM, T_slot),
                };
                const std::array<int, 8> att_tags = {-1, btag_qsa_k(qi, bi), btag_qsa_v(qi, bi), -1, -1, -1, -1, -1};
                const std::array<uint32_t, 3> srf_att = {
                    f32_bits(kQsaScale), 2u /*apply_gate, dense*/, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)
                };
                add_tpc_tr_tagged(pl, sb, kb.opt_dec_qsa_attn_q8, ts_att, srf_att,
                                  q8_work, q8_tpcs, (bi == 0u) ? s_pre_attn : -1, s_att, att_tags, {});
            }
        } else {
            const uint32_t n_splits  = splitk_qsa_splits_for_T(T_slot);
            const uint64_t po_bytes  = align_up(uint64_t(QSA_D) * QSA_GRP * n_splits * (2u * T_slot) * 4ull, 256ull);
            const uint64_t pml_bytes = align_up(uint64_t(QSA_GRP) * n_splits * (2u * T_slot) * 4ull, 256ull);
            const bool use_sram_po   = (uint64_t(B) * (po_bytes + 2ull * pml_bytes) <= 2ull * 1024ull * 1024ull);

            const int s_sp = sb.alloc();
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint32_t row_off = bi * T_slot;
                const uint64_t qgrp_b  = A.q_grp     + uint64_t(bi) * q_grp_lane_bytes;
                const uint64_t pos_b   = A.positions + uint64_t(row_off) * 4ull;
                const uint64_t blks_b  = A.blk_ids   + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t part_o  = use_sram_po
                    ? (A.idx_dots + uint64_t(bi) * (po_bytes + 2ull * pml_bytes))
                    : (SB.batch_qsa_part_o + uint64_t(bi) * (1024ull * 1024ull));
                const uint64_t part_m  = use_sram_po
                    ? (part_o + po_bytes)
                    : (SB.batch_qsa_part_ml + uint64_t(bi) * (64ull * 1024ull));
                const uint64_t part_l  = part_m + (use_sram_po ? pml_bytes : (32ull * 1024ull));

                const std::array<DirectTpcTensor, 8> ts_sp = {
                    t4d(qgrp_b,         DType::BF16, QSA_D, QSA_GRP, T_slot, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dt,       QSA_D, slot_kv_cap, QSA_HKV),
                    t1d(pos_b,          DType::I32,  T_slot),
                    t2d(blks_b,         DType::I32,  QSA_IDX_BLOCKS, T_slot),
                    t4d(part_o,         DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * T_slot),
                    t3d(part_m,         DType::F32,  QSA_GRP, n_splits, 2u * T_slot),
                    t3d(part_l,         DType::F32,  QSA_GRP, n_splits, 2u * T_slot),
                };
                const std::array<int, 8> sp_tags = {-1, btag_qsa_k(qi, bi), btag_qsa_v(qi, bi), -1, -1, -1, -1, -1};
                const std::array<uint32_t, 3> srf_sp = {f32_bits(kQsaScale), n_splits, (sparse_w > 0u) ? 1u : 0u};
                add_tpc_tr_tagged(pl, sb, kb.qsa_attn_dec_split, ts_sp, srf_sp,
                                  2u * T_slot * n_splits, 24u, (bi == 0u) ? s_pre_attn : -1, s_sp, sp_tags, {});
            }
            const uint32_t merge_work = 16u * T_slot;
            const uint32_t merge_tpcs = std::min(24u, merge_work);
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint32_t row_off = bi * T_slot;
                const uint64_t qkvg_b  = A.qkvg          + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
                const uint64_t ag_b    = A.attn_gated    + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM * 2ull;
                const uint64_t ag_f8_b = A.attn_gated_f8 + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM;
                const uint64_t part_o  = use_sram_po
                    ? (A.idx_dots + uint64_t(bi) * (po_bytes + 2ull * pml_bytes))
                    : (SB.batch_qsa_part_o + uint64_t(bi) * (1024ull * 1024ull));
                const uint64_t part_m  = use_sram_po
                    ? (part_o + po_bytes)
                    : (SB.batch_qsa_part_ml + uint64_t(bi) * (64ull * 1024ull));
                const uint64_t part_l  = part_m + (use_sram_po ? pml_bytes : (32ull * 1024ull));

                const std::array<DirectTpcTensor, 6> ts_mg = {
                    t4d(part_o,  DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * T_slot),
                    t3d(part_m,  DType::F32,  QSA_GRP, n_splits, 2u * T_slot),
                    t3d(part_l,  DType::F32,  QSA_GRP, n_splits, 2u * T_slot),
                    t2d(qkvg_b,  DType::BF16, QSA_QKV_G_DIM, T_slot),
                    t2d(ag_b,    DType::BF16, Qwen4Dims::QSA_Q_DIM, T_slot),
                    t2d(ag_f8_b, DType::F8,   Qwen4Dims::QSA_Q_DIM, T_slot),
                };
                const std::array<uint32_t, 3> srf_mg = {n_splits, 1u, f32_bits(qsa_o_f8 ? out_inv_s : 0.0f)};
                add_tpc_tr(pl, sb, dec_v2->qsa_merge, ts_mg, srf_mg,
                           merge_work, merge_tpcs, (bi == 0u) ? s_sp : -1, s_att);
            }
        }

        s_attn_out = sb.alloc();
        if (qsa_o_f8) {
            add_mme_tr(pl, sb, mme.get("qsa_o_f8" + rtag), A.attn_gated_f8, qw.o.w.addr, A.block_out, s_att, s_attn_out);
            attn_out_col_s = qw.o.s.addr;
            attn_out_fp8   = true;
        } else {
            add_mme_tr(pl, sb, mme.get("qsa_o_bf16" + rtag), A.attn_gated, qw.o.bf16.addr, A.block_out, s_att, s_attn_out);
        }
    }

    // ---- 3. Fused Attn HC Combine + MLP HC (shared across all T_total rows, 0 patching!) ----
    const bool early_v8_route = (hybrid_pcie_topk_va != 0ull && dec_v2 != nullptr &&
                                 dec_v2->use_v4_async_hybrid && dec_v2->v4_moe_route_pcie != 0ull &&
                                 dec_v2->use_v8_early_route);
    const bool overlap_hc2_inj = early_v8_route && !use_v7_hc2;
    const bool overlap_q_u_f8 = use_v2_hc && !use_v8_hmq && (!sh13_fp8 || early_v8_route);
    int s_hc2_mx = -1;
    {
        const int s_hc2_n = sb.alloc();
        if (hc2_dn_eff && use_par_norm) {
            const uint32_t fl = 1u | 4u | (attn_out_fp8 ? 8u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,         DType::BF16, H,      R_mme),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
                t1d(lw.mlp_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(attn_out_col_s,      DType::F32,  H),
                t2d(x_mid_sram,          DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 5> srfs = {f32_bits(kEps), f32_bits(attn_out_fp8 ? out_blk_s : 1.0f), fl,
                                                  f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
            add_tpc_tr(pl, sb, dec_v2->hc_comb_norm_par, ts, srfs, 4u * T_total, 24u, s_attn_out, s_hc2_n);
        } else {
            const bool bp = !hc2_dn_eff;
            const uint32_t fl = 1u | 2u | (hc2_dn_eff ? 4u : 0u) | (attn_out_fp8 ? 8u : 0u) | (bp ? 16u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(x_in_addr,           DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,         DType::BF16, H,      R_mme),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
                t1d(lw.mlp_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(attn_out_col_s,      DType::F32,  H),
                t2d(x_mid_sram,          DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(attn_out_fp8 ? out_blk_s : 1.0f), fl};
            add_tpc_tr(pl, sb, kb.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T_total) : T_total, 24u, s_attn_out, s_hc2_n);
        }

        if (use_v7_hc2) {
            const int s_hc2_hm = sb.alloc();
            emit_v7_hc_tpc(pl, sb, *dec_v2,
                           A.x_norm_f8, A.x_norm_s, A.x_norm,
                           lw.mlp_hc.down.w.addr, lw.mlp_hc.down.s.addr,
                           dec_v2->hc[size_t(40 + lid)].up_tpc, dec_v2->hc[size_t(40 + lid)].up_s_tpc,
                           A.hc_up, A.u_bf16, tile_amax_sram,
                           T_total, R_mme, s_hc2_n, s_hc2_hm);
            if (overlap_q_u_f8) {
                s_hc2_mx = s_hc2_hm;
            } else {
                s_hc2_mx = sb.alloc();
                const std::array<DirectTpcTensor, 4> ts = {
                    t2d(A.u_bf16,       DType::BF16, H,   T_total),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                    t2d(A.u_f8,         DType::F8,   H,   T_total),
                    t2d(A.u_s,          DType::F32,  64u, T_total),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T_total, 24u, s_hc2_hm, s_hc2_mx);
            }
        } else {
        const int s_hc2_dn = sb.alloc();
        const int s_hc2_up = sb.alloc();
        if (hc2_dn_eff) {
            add_mme_tr(pl, sb, mme.get("hc_down_f8" + rtag), A.x_norm_f8, lw.mlp_hc.down.w.addr, A.z_low, s_hc2_n, s_hc2_dn);
        } else {
            add_mme_tr(pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, lw.mlp_hc.down.bf16.addr, A.z_low, s_hc2_n, s_hc2_dn);
        }
        if (overlap_hc2_inj) {
            // Overlap HC2 `hc_inj_alpha` 100% behind `hc_down_f8` MME -> removes it from Mode 0..Mode 1 critical path!
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, s_hc2_n, s_hc2_up);
        }

        const int s_hc2_si = sb.alloc();
        if (use_v2_hc) {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,                                            DType::BF16, HC_LOWRANK, R_mme),
                t2d(hc2_dn_eff ? A.x_norm_s : A.dummy_s,                DType::F32,  64u,        R_mme),
                t1d(hc2_dn_eff ? lw.mlp_hc.down.s_int.addr : A.dummy_s, DType::F32,  HC_LOWRANK),
                t2d(A.z_low,                                            DType::BF16, HC_LOWRANK, R_mme),
                t2d(z_low_f8_sram,                                      DType::F8,   HC_LOWRANK, R_mme),
                t2d(z_low_s_sram,                                       DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (hc2_dn_eff ? 1u : 0u) | 2u | 4u};
            const uint64_t hcs_isa = (dec_v2 && dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
                ? dec_v2->v8_hc_silu_div4 : kb.hc_silu_div4;
            add_tpc_tr(pl, sb, hcs_isa, ts, srfs, T_total, 24u, s_hc2_dn, s_hc2_si);
        } else {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
                t1d(hc2_dn_eff ? lw.mlp_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc2_dn_eff ? 1u : 0u};
            const uint64_t hcs_isa = (dec_v2 && dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
                ? dec_v2->v8_hc_silu_div4 : kb.hc_silu_div4;
            add_tpc_tr(pl, sb, hcs_isa, ts, srfs, T_total, 24u, s_hc2_dn, s_hc2_si);
        }

        if (use_v2_hc) {
            add_mme_tr(pl, sb, mme.get("hc_up_f8" + rtag), z_low_f8_sram, dec_v2->hc[size_t(40 + lid)].up_mme, A.hc_up, s_hc2_si, s_hc2_up);
        } else {
            add_mme_tr(pl, sb, mme.get("hc_up_bf16" + rtag), A.z_low, lw.mlp_hc.up.bf16.addr, A.hc_up, s_hc2_si, s_hc2_up);
        }

        if (use_v8_hmq) {
            s_hc2_mx = sb.alloc();
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,                              DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,                             DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s_sram,                         DType::F32,  64u,    R_mme),
                t1d(dec_v2->hc[size_t(40 + lid)].up_sint, DType::F32,  HC_DIM),
                t2d(A.u_bf16,                             DType::BF16, H,      R_mme),
                t2d(A.u_f8,                               DType::F8,   H,      R_mme),
                t2d(A.u_s,                                DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u | 2u | (dec_v2->use_v8_hc_lut ? 8u : 0u)};
            add_tpc_tr(pl, sb, dec_v2->v8_hc_mix_quant_f8, ts, srfs, T_total, 24u, s_hc2_up, s_hc2_mx);
        } else if (use_v2_hc) {
            const int s_hc2_hm = sb.alloc();
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(A.hc_up,                              DType::BF16, HC_DIM, R_mme),
                    t2d(A.x_norm,                             DType::BF16, HC_DIM, R_mme),
                    t2d(z_low_s_sram,                         DType::F32,  64u,    R_mme),
                    t1d(dec_v2->hc[size_t(40 + lid)].up_sint, DType::F32,  HC_DIM),
                    t2d(A.u_bf16,                             DType::BF16, H,      R_mme),
                    t3d(tile_amax_sram,                       DType::F32,  64u, 16u, R_mme),
                };
                const std::array<uint32_t, 1> srfs = {1u};
                add_tpc_tr(pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T_total, 24u, s_hc2_up, s_hc2_hm);
            }
            if (overlap_q_u_f8) {
                s_hc2_mx = s_hc2_hm;
            } else {
                s_hc2_mx = sb.alloc();
                const std::array<DirectTpcTensor, 4> ts = {
                    t2d(A.u_bf16,       DType::BF16, H,   T_total),
                    t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                    t2d(A.u_f8,         DType::F8,   H,   T_total),
                    t2d(A.u_s,          DType::F32,  64u, T_total),
                };
                add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T_total, 24u, s_hc2_hm, s_hc2_mx);
            }
        } else {
            s_hc2_mx = sb.alloc();
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,   DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,  DType::BF16, HC_DIM, R_mme),
                t2d(A.dummy_s, DType::F32,  64u,    R_mme),
                t1d(A.dummy_s, DType::F32,  HC_DIM),
                t2d(A.u_bf16,  DType::BF16, H,      R_mme),
                t2d(A.u_f8,    DType::F8,   H,      R_mme),
                t2d(A.u_s,     DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {2u};
            add_tpc_tr(pl, sb, kb.opt_dec_hc_mix_quant, ts, srfs, T_total, 24u, s_hc2_up, s_hc2_mx);
        }
        }
    }

    // ---- 4. MoE Block (`T_total = 2..64`, `S <= 512`, Hybrid MME+TPC OR `moe_lpt_b64` + `w13_c8/w2_c8`) ----
    if (hybrid_pcie_topk_va != 0ull && dec_v2 != nullptr && dec_v2->use_v4_async_hybrid &&
        dec_v2->v4_moe_route_pcie != 0ull) {
        // Decode V4 Zero-Bubble Async Hybrid Pre-Phase:
        //   1) `router_bf16` -> IMMEDIATELY `v4_moe_route_pcie(Mode 0)` writes epoch-tagged `topk_ids` to
        //      double-buffered PCIe Host RAM `hybrid_pcie_topk_va + (lid & 1) * 4096` (~5 us after HC2!).
        //   2) CONCURRENTLY, GPU executes `sh_w13 + hc_inj_alpha + (quant_u_f8) + v4_moe_route_pcie(Mode 1 sh_swiglu)
        //      + sh_w2_bf16` (~30 us window!), 100% overlapping CPU routing + ECB patching + PDMA flush of `p_moe(lid)`!
        const int s_rt     = sb.alloc();
        const int s_m0     = overlap_q_u_f8 ? sb.alloc() : -1;
        const int s_qu     = (early_v8_route && overlap_q_u_f8 && sh13_fp8) ? sb.alloc() : -1;
        const int s_sh13   = sb.alloc();
        const int s_sh_act = sb.alloc();
        const uint64_t pcie_dst = hybrid_pcie_topk_va + uint64_t(lid & 1) * 4096ull;
        const uint64_t step_ep_sram = A.mtp_pos_slots + 768ull;

        // When `use_v8_hmq` is ON, `u_f8` and `u_s` are ALREADY ready on `s_hc2_mx`, so `router_bf16` + `sh_w13_f8`
        // fire BACK-TO-BACK on MME with ZERO stall while `Mode 0` fires immediately on `s_rt` concurrently with `sh_w13_f8`!
        const bool stall_sh13 = early_v8_route && !use_v8_hmq;
        add_mme_tr(pl, sb, mme.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_rt);
        if (!stall_sh13) {
            if (sh13_fp8) {
                add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_sh13);
            } else {
                add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_sh13);
            }
        }
        const std::array<DirectTpcTensor, 10> ts_rp = {
            t2d(A.router_logits,                             DType::F32,  MOE_E, T_total),
            t2d(A.u_bf16,                                    DType::BF16, H,     T_total),
            t1d(mo.sh_gate.addr,                             DType::F32,  H),
            t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,            DType::BF16, Qwen4Dims::MOE_SH_2I, T_total),
            t2d(sh13_fp8 ? A.u_s : A.dummy_s,                DType::F32,  64u,   T_total),
            t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s, DType::F32,  Qwen4Dims::MOE_SH_2I),
            t2d(pcie_dst,                                    DType::I32,  MOE_TOPK, T_total),
            t2d(A.topk_wts,                                  DType::F32,  MOE_TOPK, T_total),
            t2d(A.sh_act,                                    DType::BF16, MOE_SH_I, T_total),
            t1d(step_ep_sram,                                DType::I32,  64u),
        };
        {
            const std::array<uint32_t, 2> srf_m0 = {0u, uint32_t(lid)};
            add_tpc_tr(pl, sb, dec_v2->v4_moe_route_pcie, ts_rp, srf_m0, T_total, 24u, s_rt,
                       overlap_q_u_f8 ? s_m0 : s_sh13);
        }
        if (overlap_q_u_f8) {
            const std::array<DirectTpcTensor, 4> ts_q = {
                t2d(A.u_bf16,       DType::BF16, H,   T_total),
                t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                t2d(A.u_f8,         DType::F8,   H,   T_total),
                t2d(A.u_s,          DType::F32,  64u, T_total),
            };
            // Wait on `s_m0` (strictly causal after `s_rt` -> zero FENCE[3] credit stealing AND barriers all 24 TPCs even for T_total < 24!)
            add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T_total, 24u, s_m0, (s_qu >= 0) ? s_qu : s_sh13);
        }
        if (stall_sh13) {
            if (sh13_fp8) {
                add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw,
                           (s_qu >= 0) ? s_qu : s_rt, s_sh13);
            } else {
                add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, s_rt, s_sh13);
            }
        }
        if (!overlap_hc2_inj) {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, -1, s_sh13);
        }
        {
            const std::array<uint32_t, 2> srf_m1 = {1u | (sh13_fp8 ? 2u : 0u), uint32_t(lid)};
            add_tpc_tr(pl, sb, dec_v2->v4_moe_route_pcie, ts_rp, srf_m1, T_total, 24u, s_sh13, s_sh_act);
        }
        add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_sh_act, sig_final_sob);
        if (overlap_ple_kv) {
            const auto& pw = mw.layers[PLE_LAYER].ple;
            const uint64_t k_dst = is_spec ? SB.ver_ple_k : A.ple_k;
            const uint64_t v_dst = is_spec ? SB.ver_ple_v : A.ple_v;
            add_mme_tr(pl, sb, mme.get("ple_k_bf16" + rtag), A.e_ple, pw.key_proj.bf16.addr,   k_dst, -1, sig_final_sob);
            add_mme_tr(pl, sb, mme.get("ple_v_bf16" + rtag), A.e_ple, pw.value_proj.bf16.addr, v_dst, -1, sig_final_sob);
        }
        return sig_final_sob;
    }
    if (hybrid_pcie_topk_va != 0ull && dec_v2 != nullptr && dec_v2->v3_moe_route_sh != 0ull) {
        // Hybrid MoE Pre-Phase: run router + sh_w13 MMEs || hc_inj_alpha (+ overlap_q_u_f8),
        // then `v3_moe_route_sh` (writes `topk_ids` directly to PCIe Host RAM + `topk_wts` + `sh_act`), and finish plan!
        const int s_pre_rt = sb.alloc();
        add_mme_tr(pl, sb, mme.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_pre_rt);
        if (sh13_fp8) {
            add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_pre_rt);
        } else {
            add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_pre_rt);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, -1, -1);
        }
        if (overlap_q_u_f8) {
            const std::array<DirectTpcTensor, 4> ts_q = {
                t2d(A.u_bf16,       DType::BF16, H,   T_total),
                t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
                t2d(A.u_f8,         DType::F8,   H,   T_total),
                t2d(A.u_s,          DType::F32,  64u, T_total),
            };
            add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T_total, 24u, s_hc2_mx, s_pre_rt);
        }
        {
            const std::array<DirectTpcTensor, 9> ts_rs = {
                t2d(A.router_logits,                             DType::F32,  MOE_E, T_total),
                t2d(A.u_bf16,                                    DType::BF16, H,     T_total),
                t1d(mo.sh_gate.addr,                             DType::F32,  H),
                t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,            DType::BF16, Qwen4Dims::MOE_SH_2I, T_total),
                t2d(sh13_fp8 ? A.u_s : A.dummy_s,                DType::F32,  64u,   T_total),
                t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s, DType::F32,  Qwen4Dims::MOE_SH_2I),
                t2d(hybrid_pcie_topk_va,                         DType::I32,  MOE_TOPK, T_total),
                t2d(A.topk_wts,                                  DType::F32,  MOE_TOPK, T_total),
                t2d(A.sh_act,                                    DType::BF16, MOE_SH_I, T_total),
            };
            const std::array<uint32_t, 1> srf_rs = {1u | (sh13_fp8 ? 2u : 0u)};
            add_tpc_tr(pl, sb, dec_v2->v3_moe_route_sh, ts_rs, srf_rs, 2u * T_total, 24u, s_pre_rt, sig_final_sob);
        }
        return sig_final_sob;
    }

    const int s_g1     = sb.alloc();
    const int s_mrd    = sb.alloc();
    const int s_router = sb.alloc();
    const int s_rt_sh  = sb.alloc();
    const int s_lpt    = sb.alloc();

    add_mme_tr(pl, sb, mme.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_router);
    if (sh13_fp8) {
        add_mme_tr(pl, sb, mme.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_rt_sh);
    } else {
        add_mme_tr(pl, sb, mme.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_rt_sh);
    }
    {
        const std::array<DirectTpcTensor, 3> ts_inj = {
            t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
            t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
            t2d(A.alpha,            DType::F32,  64u,    R_mme),
        };
        const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
        add_tpc_tr(pl, sb, kb.hc_inj_alpha, ts_inj, srf_inj, T_total, 24u, -1, s_mrd);
    }
    if (overlap_q_u_f8) {
        const std::array<DirectTpcTensor, 4> ts_q = {
            t2d(A.u_bf16,       DType::BF16, H,   T_total),
            t3d(tile_amax_sram, DType::F32,  64u, 16u, T_total),
            t2d(A.u_f8,         DType::F8,   H,   T_total),
            t2d(A.u_s,          DType::F32,  64u, T_total),
        };
        add_tpc_tr(pl, sb, dec_v2->quant_u_f8, ts_q, {}, 8u * T_total, 24u, s_hc2_mx, s_rt_sh);
    }
    {
        const std::array<DirectTpcTensor, 7> ts_p1 = {
            t2d(A.router_logits, DType::F32,  MOE_E, T_total),
            t2d(A.u_bf16,        DType::BF16, H,     T_total),
            t1d(mo.sh_gate.addr, DType::F32,  H),
            t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T_total),
            t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T_total),
            t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T_total),
            t2d(A.sh_act,        DType::BF16, MOE_SH_I, T_total),
        };
        const std::array<uint32_t, 1> srf_p1 = {0u};
        add_tpc_tr(pl, sb, kb.opt_dec_moe_route_p1, ts_p1, srf_p1, T_total, 24u, s_router, s_rt_sh);
    }
    {
        const uint64_t lpt_isa = (T_total <= 8u && dec_v2->moe_route_lpt != 0ull)
                                     ? dec_v2->moe_route_lpt
                                     : dec_v2->moe_lpt_b64;
        const std::array<DirectTpcTensor, 10> ts_lpt = {
            t1d(A.topk_ids,                                  DType::I32,  S),
            t2d(A.u_bf16,                                    DType::BF16, H, T_total),
            t1d(mo.sh_gate.addr,                             DType::F32,  H),
            t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,            DType::BF16, Qwen4Dims::MOE_SH_2I, T_total),
            t2d(sh13_fp8 ? A.u_s : A.dummy_s,                DType::F32,  64u, T_total),
            t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s, DType::F32,  Qwen4Dims::MOE_SH_2I),
            t1d(A.slot_rank,                                 DType::I32,  S),
            t1d(A.src_rows,                                  DType::I32,  S),
            t1d(A.chunks,                                    DType::I32,  S + 1u),
            t2d(A.sh_act,                                    DType::BF16, MOE_SH_I, T_total),
        };
        const uint32_t mc_eff = (dec_v2->v2_moe_max_chunk > 0)
                                    ? uint32_t(dec_v2->v2_moe_max_chunk)
                                    : ((T_total > 32u) ? 4u : 3u);
        const std::array<uint32_t, 3> srf_lpt = {T_total, 1u | (sh13_fp8 ? 2u : 0u), mc_eff};
        add_tpc_tr(pl, sb, lpt_isa, ts_lpt, srf_lpt, 1u + T_total, 24u, s_rt_sh, s_lpt);
    }

    add_mme_tr(pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_lpt, s_mrd);
    if (overlap_ple_kv) {
        const auto& pw = mw.layers[PLE_LAYER].ple;
        const uint64_t k_dst = is_spec ? SB.ver_ple_k : A.ple_k;
        const uint64_t v_dst = is_spec ? SB.ver_ple_v : A.ple_v;
        add_mme_tr(pl, sb, mme.get("ple_k_bf16" + rtag), A.e_ple, pw.key_proj.bf16.addr,   k_dst, -1, s_ple_kv);
        add_mme_tr(pl, sb, mme.get("ple_v_bf16" + rtag), A.e_ple, pw.value_proj.bf16.addr, v_dst, -1, s_ple_kv);
    }

    {
        const std::array<DirectTpcTensor, 8> t_c8 = {
            t2d(A.u_f8,        DType::F8,  H, T_total),
            t1d(A.chunks,      DType::I32, S + 1u),
            t1d(A.src_rows,    DType::I32, S),
            t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
            t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
            t2d(A.u_s,         DType::F32, 64u, T_total),
            t2d(A.h_f8,        DType::F8,  MOE_I, S),
            t2d(A.h_s,         DType::F32, 64u, 2u * S),
        };
        const std::array<uint32_t, 1> srf_c8 = {24u};
        add_tpc_tr(pl, sb, dec_v2->moe_w13_c8, t_c8, srf_c8, 24u, 24u, s_lpt, s_g1);
    }
    {
        const std::array<DirectTpcTensor, 6> t_w2 = {
            t2d(A.h_f8,       DType::F8,  MOE_I, S),
            t1d(A.chunks,     DType::I32, S + 1u),
            t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
            t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
            t2d(A.h_s,        DType::F32, 64u, 2u * S),
            t2d(A.y_f32,      DType::F32, H, S),
        };
        const std::array<uint32_t, 1> srf_w2 = {24u};
        add_tpc_tr(pl, sb, dec_v2->moe_w2_c8, t_w2, srf_w2, 24u, 24u, s_g1, s_mrd);
    }

    // ---- 5. Mega-Fused Boundary: moe_combine + mlp_hc_combine (+ next layer's hc1_norm + fixed-scale FP8!) ----
    {
        const bool do_next = (next_hc1_norm_addr != 0ull);
        const bool do_q    = do_next && next_hc1_fp8;
        if (do_q && use_par_norm) {
            const std::array<DirectTpcTensor, 11> ts = {
                t2d(A.y_f32,            DType::F32,  H, S),
                t2d(A.slot_rank,        DType::I32,  MOE_TOPK, T_total),
                t2d(A.topk_wts,         DType::F32,  MOE_TOPK, T_total),
                t2d(A.sh_out,           DType::BF16, H, R_mme),
                t2d(x_mid_sram,         DType::BF16, HC_DIM, R_mme),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
                t1d(next_hc1_norm_addr, DType::F32,  HC_DIM),
                t2d(x_out_addr,         DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,        DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,         DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u | 2u | 4u,
                                                  f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
            const bool use_tok_comb = (T_total >= 16u && dec_v2->v7_moe_comb_norm_tok != 0ull);
            add_tpc_tr(pl, sb, use_tok_comb ? dec_v2->v7_moe_comb_norm_tok : dec_v2->moe_comb_norm_par,
                       ts, srfs, use_tok_comb ? T_total : (4u * T_total), 24u, s_mrd, sig_final_sob);
        } else {
            const bool bp     = !do_q;
            const uint32_t fl = 1u | (do_next ? 2u : 0u) | (do_q ? 4u : 0u) | (bp ? 8u : 0u);
            const std::array<DirectTpcTensor, 11> ts = {
                t2d(A.y_f32,     DType::F32,  H, S),
                t2d(A.slot_rank, DType::I32,  MOE_TOPK, T_total),
                t2d(A.topk_wts,  DType::F32,  MOE_TOPK, T_total),
                t2d(A.sh_out,    DType::BF16, H, T_total),
                t2d(x_mid_sram,  DType::BF16, HC_DIM, T_total),
                t2d(A.alpha,     DType::F32,  64u,    T_total),
                t1d(do_next ? next_hc1_norm_addr : A.dummy_s, DType::F32, HC_DIM),
                t2d(x_out_addr,  DType::BF16, HC_DIM, T_total),
                t2d(A.x_norm,    DType::BF16, HC_DIM, T_total),
                t2d(A.x_norm_f8, DType::F8,   HC_DIM, T_total),
                t2d(A.x_norm_s,  DType::F32,  64u,    T_total),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), fl};
            add_tpc_tr(pl, sb, kb.opt_dec_moe_comb_hc_norm, ts, srfs, bp ? (4u * T_total) : T_total, 24u, s_mrd, sig_final_sob);
        }
    }
    return sig_final_sob;
}

// =============================================================================
// Track 2 Decode V3: Batched Head Plan (Zero-Patch 24-TPC Top-64 V3)
// + Concurrent Hybrid MME (Hot) || TPC (Cold) Batched MoE Templates!
// =============================================================================

constexpr uint32_t kV3TkParts = 18u;

struct alignas(256) HybridMoeCtrl {
    int32_t slot_rank[512];      // offset     0 (2,048 B)
    int32_t cold_src_rows[512];  // offset  2048 (2,048 B)
    int32_t cold_chunks[576];    // offset  4096 (2,304 B)
    int32_t hot_hdr[128 * 8];    // offset  6400 (4,096 B)
    int32_t hot_toks[512];       // offset 10496 (2,048 B)
};
static_assert(sizeof(HybridMoeCtrl) == 12544u);

constexpr int kHtagShW2     = 1;
constexpr int kHtagW13ColdW = 2;
constexpr int kHtagW13ColdS = 3;
constexpr int kHtagW2ColdW  = 4;
constexpr int kHtagW2ColdS  = 5;
constexpr int kHtagS13Hot   = 6;
constexpr int kHtagS2Hot    = 7;
constexpr int kHtagXMid     = 8;
constexpr int kHtagNextNorm = 9;
constexpr int kHtagXOut     = 10;
inline constexpr int htag_hot_w13(uint32_t sl)    noexcept { return 100 + int(sl); }
inline constexpr int htag_hot_w2(uint32_t sl)     noexcept { return 300 + int(sl); }
inline constexpr int htag_hot_w2_hi(uint32_t sl)  noexcept { return 500 + int(sl); }

std::unique_ptr<DirectPlan> build_batch_head_plan(
    DirectRuntime& rt, const Qwen4ModelWeights& mw, const Qwen4KernelBank& kb, MmeCache& mme,
    const DecodeV2Bank* dec_v2, const DecodeSramLayout& A, const SpecRollbackBuffers& SB,
    uint64_t dummy_hbm, uint32_t B, uint32_t T_slot, uint32_t R_mme,
    bool chain_v2_hc, bool use_topk64, bool use_hbm_ecb)
{
    const uint32_t T_total = B * T_slot;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const auto& fhc = mw.final_hc;
    auto pl = std::make_unique<DirectPlan>(rt);
    if (!use_hbm_ecb) pl->set_host_code(true);
    SobBook sb;

    const bool use_fp8_lm = (dec_v2 != nullptr && dec_v2->use_fp8_lm_head && mw.lm_head.has_fp8() &&
                             mme.has("lm_head_full_f8" + rtag));
    int s_mx = -1;
    if (chain_v2_hc && dec_v2 != nullptr) {
        const uint64_t tile_amax = A.rec_mid + 256ull * 1024ull;
        const uint64_t z_low_f8  = A.rec_mid + 512ull * 1024ull;
        const uint64_t z_low_s   = A.rec_mid + 576ull * 1024ull;
        const auto& hc80  = dec_v2->hc[80];
        const bool fdn_f8 = dec_v2->use_v2_par_norm && (dec_v2->final_down_mme != 0ull);
        const bool use_v7_hc_head = fdn_f8 && dec_v2->use_v7_hc_tpc && T_total <= dec_v2->v7_hc_max_T &&
                                    (dec_v2->final_down_s != 0ull) && (hc80.up_tpc != 0ull);
        const bool use_v8_hmq_head = dec_v2->use_v8_hc_mix_quant && (dec_v2->v8_hc_mix_quant_f8 != 0ull) &&
                                     (T_total >= dec_v2->v8_hc_mix_min_T);
        int s_hm = -1;
        if (use_v7_hc_head) {
            s_hm = sb.alloc();
            emit_v7_hc_tpc(*pl, sb, *dec_v2,
                           A.x_norm_f8, A.x_norm_s, A.x_norm,
                           dec_v2->final_down_mme, dec_v2->final_down_s,
                           hc80.up_tpc, hc80.up_s_tpc,
                           A.hc_up, A.sample_bf16, tile_amax,
                           T_total, R_mme, -1, s_hm);
        } else {
        const int s_dn    = sb.alloc();
        if (fdn_f8) {
            add_mme_tr(*pl, sb, mme.get("hc_down_f8" + rtag), A.x_norm_f8, dec_v2->final_down_mme, A.z_low, -1, s_dn);
        } else {
            add_mme_tr(*pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, fhc.down.bf16.addr, A.z_low, -1, s_dn);
        }
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low, DType::BF16, HC_LOWRANK, R_mme),
                t2d(fdn_f8 ? A.x_norm_s : A.dummy_s, DType::F32, 64u, R_mme),
                t1d(fdn_f8 ? dec_v2->final_down_sint : A.dummy_s, DType::F32, HC_LOWRANK),
                t2d(A.z_low, DType::BF16, HC_LOWRANK, R_mme),
                t2d(z_low_f8, DType::F8,  HC_LOWRANK, R_mme),
                t2d(z_low_s,  DType::F32, 64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), (fdn_f8 ? 1u : 0u) | 2u | 4u};
            add_tpc_tr(*pl, sb, kb.hc_silu_div4, ts, srfs, T_total, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme.get("hc_up_f8" + rtag), z_low_f8, hc80.up_mme, A.hc_up, s_si, s_up);
        s_hm = sb.alloc();
        if (use_v8_hmq_head) {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s,       DType::F32,  64u,    R_mme),
                t1d(hc80.up_sint,  DType::F32,  HC_DIM),
                t2d(A.sample_bf16, DType::BF16, H,      R_mme),
                t2d(A.sample_f8,   DType::F8,   H,      R_mme),
                t2d(A.sample_s,    DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u | (use_fp8_lm ? (2u | 4u) : 0u) | (dec_v2->use_v8_hc_lut ? 8u : 0u)};
            add_tpc_tr(*pl, sb, dec_v2->v8_hc_mix_quant_f8, ts, srfs, T_total, 24u, s_up, s_hm);
        } else {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(z_low_s,       DType::F32,  64u,    R_mme),
                t1d(hc80.up_sint,  DType::F32,  HC_DIM),
                t2d(A.sample_bf16, DType::BF16, H,      R_mme),
                t3d(tile_amax,     DType::F32,  64u, 16u, R_mme),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            add_tpc_tr(*pl, sb, dec_v2->hc_mix_t8, ts, srfs, 16u * T_total, 24u, s_up, s_hm);
        }
        }
        if (use_fp8_lm && (use_v7_hc_head || !use_v8_hmq_head)) {
            s_mx = sb.alloc();
            const std::array<DirectTpcTensor, 4> ts = {
                t2d(A.sample_bf16, DType::BF16, H,   T_total),
                t3d(tile_amax,     DType::F32,  64u, 16u, T_total),
                t2d(A.sample_f8,   DType::F8,   H,   T_total),
                t2d(A.sample_s,    DType::F32,  64u, T_total),
            };
            add_tpc_tr(*pl, sb, dec_v2->quant_u_f8, ts, {}, 8u * T_total, 24u, s_hm, s_mx);
        } else {
            s_mx = s_hm;
        }
    } else {
        const int s_dn = sb.alloc();
        add_mme_tr(*pl, sb, mme.get("hc_down_bf16" + rtag), A.x_norm, fhc.down.bf16.addr, A.z_low, -1, s_dn);
        const int s_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
                t1d(A.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, kb.hc_silu_div4, ts, srfs, T_total, 24u, s_dn, s_si);
        }
        const int s_up = sb.alloc();
        add_mme_tr(*pl, sb, mme.get("hc_up_bf16" + rtag), A.z_low, fhc.up.bf16.addr, A.hc_up, s_si, s_up);
        s_mx = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,       DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,      DType::BF16, HC_DIM, R_mme),
                t2d(A.dummy_s,     DType::F32,  64u,    R_mme),
                t1d(A.dummy_s,     DType::F32,  HC_DIM),
                t2d(A.sample_bf16, DType::BF16, H,      R_mme),
                t2d(A.sample_f8,   DType::F8,   H,      R_mme),
                t2d(A.sample_s,    DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {use_fp8_lm ? 2u : 8u};
            add_tpc_tr(*pl, sb, kb.opt_dec_hc_mix_quant, ts, srfs, use_fp8_lm ? T_total : (16u * T_total), 24u, s_up, s_mx);
        }
    }

    // Decode V8: 4-Tile Full-SRAM Ping-Pong LM-Head + Pipelined Argmax / Exact Top-64!
    // Eliminates 31.8-63.6 MiB HBM `batch_logits_hbm` roundtrip AND overlaps 75% of argmax/Top-64 behind MME!
    constexpr uint32_t kLmTileV = 62080u;
    const uint64_t lm_tile_bytes = align_up(uint64_t(R_mme) * kLmTileV * 2ull, 256ull);
    const bool fit_4bank = (R_mme <= 8u)
        ? (4ull * lm_tile_bytes <= 8ull * uint64_t(V) * 2ull)
        : (A.e_ple + 4ull * lm_tile_bytes <= A.sample_bf16);
    const bool sram_tiles_fit = fit_4bank ||
        ((R_mme <= 16u) ? (2ull * lm_tile_bytes <= 8ull * uint64_t(V) * 2ull)
                        : (A.e_ple + 2ull * lm_tile_bytes <= A.sample_bf16));
    const bool use_tiled_lm = use_fp8_lm && (dec_v2 != nullptr) && dec_v2->use_v8_tiled_lm_head &&
                              sram_tiles_fit && mme.has("lm_head_t62080_f8" + rtag) &&
                              (!use_topk64 || (dec_v2->use_v4_topk64_batch && dec_v2->v8_topk64_batch != 0ull &&
                                               dec_v2->all_topk64_pen_bitset != 0ull && dec_v2->batch_topk64_out != 0ull));

    if (use_tiled_lm) {
        const bool use_4bank = fit_4bank;
        const uint64_t tile_base = (R_mme <= 8u) ? A.logits_raw
            : (use_4bank ? A.e_ple : ((R_mme <= 16u) ? A.logits_raw : A.e_ple));
        const uint64_t tile_buf[4] = {
            tile_base,
            tile_base + lm_tile_bytes,
            use_4bank ? (tile_base + 2ull * lm_tile_bytes) : tile_base,
            use_4bank ? (tile_base + 3ull * lm_tile_bytes) : (tile_base + lm_tile_bytes),
        };
        const auto& lm_desc = mme.get("lm_head_t62080_f8" + rtag);

        if (!use_topk64) {
            // Strictly monotonic SOB allocation for pipelined MME || Argmax
            const int s_mme0     = sb.alloc();
            const int s_mme1     = sb.alloc();
            const int s_tpc0     = sb.alloc();
            const int s_tpc1     = sb.alloc();
            const int s_mme2     = sb.alloc();
            const int s_mme3     = sb.alloc();
            const int s_tpc_last = sb.alloc();
            const int s_mme[4]   = {s_mme0, s_mme1, s_mme2, s_mme3};
            const int s_tpc[4]   = {
                use_4bank ? s_tpc_last : s_tpc0,
                use_4bank ? s_tpc_last : s_tpc1,
                s_tpc_last,
                s_tpc_last
            };
            auto emit_lm_mme = [&](uint32_t ti, int wait_sob) {
                const uint64_t w_addr = mw.lm_head.w.addr + uint64_t(ti) * kLmTileV * H;
                add_mme_tr(*pl, sb, lm_desc, A.sample_f8, w_addr, tile_buf[ti], wait_sob, s_mme[ti]);
            };
            constexpr uint32_t kTileParts = 6u;
            constexpr uint32_t kTotalParts = 24u;
            auto emit_arg_tile = [&](uint32_t ti) {
                const uint64_t s_addr = mw.lm_head.s_int.addr + uint64_t(ti) * kLmTileV * 4ull;
                const std::array<DirectTpcTensor, 7> ts_a1 = {
                    t2d(tile_buf[ti], DType::BF16, kLmTileV, T_total),
                    t2d(A.arg_pi,     DType::I32,  kTotalParts, T_total),
                    t2d(A.sample_s,   DType::F32,  64u, T_total),
                    t1d(s_addr,       DType::F32,  kLmTileV),
                    t2d(A.arg_pv,     DType::F32,  kTotalParts, T_total),
                    t2d(A.arg_pi,     DType::I32,  kTotalParts, T_total),
                    t2d(A.arg_fv,     DType::F32,  1u, T_total),
                };
                const std::array<uint32_t, 4> srf_a1 = {ti * kLmTileV, 4u, kTileParts, ti * kTileParts};
                add_tpc_tr(*pl, sb, kb.norm_scaled_argmax, ts_a1, srf_a1, T_total * kTileParts, 24u, s_mme[ti], s_tpc[ti]);
            };
            if (use_4bank) {
                emit_lm_mme(0u, s_mx);
                emit_lm_mme(1u, -1);
                emit_lm_mme(2u, -1);
                emit_lm_mme(3u, -1);
                emit_arg_tile(0u);
                emit_arg_tile(1u);
                emit_arg_tile(2u);
                emit_arg_tile(3u);
            } else {
                emit_lm_mme(0u, s_mx);
                emit_lm_mme(1u, -1);
                emit_arg_tile(0u);
                emit_arg_tile(1u);
                emit_lm_mme(2u, s_tpc[0]);
                emit_lm_mme(3u, s_tpc[1]);
                emit_arg_tile(2u);
                emit_arg_tile(3u);
            }
            {
                const uint64_t arg_fi_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                    ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFiOff) : A.arg_fi;
                const uint64_t arg_fv_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                    ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFvOff) : A.arg_fv;
                const std::array<DirectTpcTensor, 7> ts_a2 = {
                    t2d(A.arg_pv,  DType::F32, kTotalParts, T_total),
                    t2d(A.arg_pi,  DType::I32, kTotalParts, T_total),
                    t2d(A.dummy_s, DType::F32, 1u, T_total),
                    t1d(A.dummy_s, DType::F32, kTotalParts),
                    t2d(arg_fv_dst, DType::F32, 1u, T_total),
                    t2d(arg_fi_dst, DType::I32, 1u, T_total),
                    t2d(arg_fv_dst, DType::F32, 1u, T_total),
                };
                const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
                add_tpc_tr(*pl, sb, kb.norm_scaled_argmax, ts_a2, srf_a2, T_total, 24u, s_tpc_last, -1);
            }
        } else {
            // 100% Bit-Exact Full-SRAM 4-Tile Top-64 (zero 31.8 MiB HBM logits roundtrip!):
            //   - 4-bank (R <= 16): all 4 MME tiles back-to-back into SRAM -> 4 back-to-back 24-TPC tiles -> Stage 2
            //   - 2-bank (R == 32): tiles 0..1 MME -> tiles 0..1 TPC -> tiles 2..3 MME -> tiles 2..3 TPC -> Stage 2
            constexpr uint32_t kV4TkParts = 24u;
            constexpr uint32_t kTileParts = 6u;
            constexpr uint32_t kV4TkCap   = 128u;
            const uint64_t pv_sz   = align_up(uint64_t(kV4TkCap) * kV4TkParts * T_total * 4ull, 256ull);
            const uint64_t pi_sz   = pv_sz;
            const uint64_t p_vals  = (R_mme <= 8u || (!use_4bank && R_mme <= 16u)) ? A.idx_dots : A.logits_raw;
            const uint64_t p_ids   = p_vals + pv_sz;
            const uint64_t p_stats = p_ids  + pi_sz;

            const uint64_t out_vals  = dec_v2->batch_topk64_out;
            const uint64_t out_ids   = out_vals + uint64_t(T_total) * 256ull;
            const uint64_t out_stats = out_ids  + uint64_t(T_total) * 256ull;
            const uint64_t tk_meta   = A.mtp_pos_slots + 512ull;

            auto emit_tk_tile_w = [&](uint32_t ti, int w_sob, int s_out) {
                const uint64_t s_addr = mw.lm_head.s_int.addr + uint64_t(ti) * kLmTileV * 4ull;
                const std::array<DirectTpcTensor, 10> t1 = {
                    t2d(tile_buf[ti], DType::BF16, kLmTileV, T_total),
                    t2d(A.sample_s,   DType::F32,  64u, T_total),
                    t1d(s_addr,       DType::F32,  kLmTileV),
                    t2d(dec_v2->all_topk64_pen_bitset, DType::I32, 8192u, dec_v2->max_slots),
                    t3d(p_vals,  DType::I32, kV4TkCap, kV4TkParts, T_total),
                    t3d(p_ids,   DType::I32, kV4TkCap, kV4TkParts, T_total),
                    t3d(p_stats, DType::F32, 2u, kV4TkParts, T_total),
                    t1d(A.mtp_pos_slots, DType::I32, 16u),
                    t2d(tk_meta, DType::I32, 4u, 16u),
                    t1d(A.dummy_s, DType::I32, 64u),
                };
                const std::array<uint32_t, 4> srfs1 = {kTileParts, T_slot, 2u | 4u | (ti << 4), T_total};
                add_tpc_tr(*pl, sb, dec_v2->v8_topk64_batch, t1, srfs1, T_total * kTileParts, 24u, w_sob, s_out);
            };

            int s_tk_done = -1;
            if (use_4bank) {
                const int s_mme_all = sb.alloc();
                s_tk_done           = sb.alloc();
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    const uint64_t w_addr = mw.lm_head.w.addr + uint64_t(ti) * kLmTileV * H;
                    add_mme_tr(*pl, sb, lm_desc, A.sample_f8, w_addr, tile_buf[ti], (ti == 0u) ? s_mx : -1, s_mme_all);
                }
                for (uint32_t ti = 0u; ti < 4u; ++ti) {
                    emit_tk_tile_w(ti, (ti == 0u) ? s_mme_all : -1, s_tk_done);
                }
            } else {
                const int s_mme01 = sb.alloc();
                const int s_tk01  = sb.alloc();
                const int s_mme23 = sb.alloc();
                s_tk_done         = sb.alloc();
                for (uint32_t ti = 0u; ti < 2u; ++ti) {
                    const uint64_t w_addr = mw.lm_head.w.addr + uint64_t(ti) * kLmTileV * H;
                    add_mme_tr(*pl, sb, lm_desc, A.sample_f8, w_addr, tile_buf[ti], (ti == 0u) ? s_mx : -1, s_mme01);
                }
                emit_tk_tile_w(0u, s_mme01, s_tk01);
                emit_tk_tile_w(1u, -1,      s_tk01);
                for (uint32_t ti = 2u; ti < 4u; ++ti) {
                    const uint64_t w_addr = mw.lm_head.w.addr + uint64_t(ti) * kLmTileV * H;
                    add_mme_tr(*pl, sb, lm_desc, A.sample_f8, w_addr, tile_buf[ti], (ti == 2u) ? s_tk01 : -1, s_mme23);
                }
                emit_tk_tile_w(2u, s_mme23, s_tk_done);
                emit_tk_tile_w(3u, -1,      s_tk_done);
            }
            {
                const std::array<DirectTpcTensor, 10> t2 = {
                    t3d(p_vals,          DType::F32, kV4TkCap, kV4TkParts, T_total),
                    t3d(p_ids,           DType::I32, kV4TkCap, kV4TkParts, T_total),
                    t3d(p_stats,         DType::F32, 2u, kV4TkParts, T_total),
                    t1d(A.dummy_s,       DType::F32, 64u),
                    t2d(out_vals,        DType::F32, kGpuTopK64K, T_total),
                    t2d(out_ids,         DType::I32, kGpuTopK64K, T_total),
                    t2d(out_stats,       DType::F32, 2u, T_total),
                    t1d(A.mtp_pos_slots, DType::I32, 16u),
                    t2d(tk_meta,         DType::I32, 4u, 16u),
                    t1d(A.dummy_s,       DType::I32, 64u),
                };
                const std::array<uint32_t, 4> srfs2 = {kV4TkParts, T_slot, 1u, T_total};
                add_tpc_tr(*pl, sb, dec_v2->v8_topk64_batch, t2, srfs2, T_total, std::min(24u, T_total), s_tk_done, -1);
            }
        }
        pl->prepare();
        return pl;
    }

    const uint64_t logits_dst = (R_mme <= 8u) ? A.logits_raw : SB.batch_logits_hbm;
    const int s_lm = sb.alloc();
    if (use_fp8_lm) {
        add_mme_tr(*pl, sb, mme.get("lm_head_full_f8" + rtag), A.sample_f8, mw.lm_head.w.addr, logits_dst, s_mx, s_lm);
    } else {
        add_mme_tr(*pl, sb, mme.get("lm_head_full_bf16" + rtag), A.sample_bf16, mw.lm_head.bf16.addr, logits_dst, s_mx, s_lm);
    }

    if (!use_topk64) {
        const uint32_t n_parts = batch_argmax_nparts(T_total);
        const int s_a1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts_a1 = {
                t2d(logits_dst, DType::BF16, V, T_total),
                t2d(A.arg_pi,   DType::I32,  n_parts, T_total),
                t2d(use_fp8_lm ? A.sample_s : A.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T_total),
                t1d(use_fp8_lm ? mw.lm_head.s_int.addr : A.dummy_s, DType::F32, V),
                t2d(A.arg_pv,   DType::F32,  n_parts, T_total),
                t2d(A.arg_pi,   DType::I32,  n_parts, T_total),
                t2d(A.arg_fv,   DType::F32,  1u, T_total),
            };
            const std::array<uint32_t, 4> srf_a1 = {0u, use_fp8_lm ? 4u : 0u, n_parts, 0u};
            add_tpc_tr(*pl, sb, kb.norm_scaled_argmax, ts_a1, srf_a1, T_total * n_parts, 24u, s_lm, s_a1);
        }
        {
            const uint64_t arg_fi_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFiOff) : A.arg_fi;
            const uint64_t arg_fv_dst = (dec_v2 != nullptr && dec_v2->use_v8_pcie_arg_out)
                ? (dec_v2->pcie_va + DecodeV2Bank::kPcieArgFvOff) : A.arg_fv;
            const std::array<DirectTpcTensor, 7> ts_a2 = {
                t2d(A.arg_pv,  DType::F32, n_parts, T_total),
                t2d(A.arg_pi,  DType::I32, n_parts, T_total),
                t2d(A.dummy_s, DType::F32, 1u, T_total),
                t1d(A.dummy_s, DType::F32, n_parts),
                t2d(arg_fv_dst, DType::F32, 1u, T_total),
                t2d(arg_fi_dst, DType::I32, 1u, T_total),
                t2d(arg_fv_dst, DType::F32, 1u, T_total),
            };
            const std::array<uint32_t, 4> srf_a2 = {0u, 2u, 1u, 0u};
            add_tpc_tr(*pl, sb, kb.norm_scaled_argmax, ts_a2, srf_a2, T_total, 24u, s_a1, -1);
        }
    } else if (dec_v2 != nullptr && dec_v2->use_v4_topk64_batch &&
               dec_v2->v4_topk64_batch != 0ull && dec_v2->all_topk64_pen_bitset != 0ull &&
               dec_v2->batch_topk64_out != 0ull) {
        // Decode V4: 24-TPC Partition-Major 128-ColMax + SW_CNT_ONLY Zero-Patch Top-64 (`<= 1.51 MiB <= 2 MiB idx_dots`!)
        constexpr uint32_t kV4TkParts = 24u;
        constexpr uint32_t kV4TkCap   = 128u;
        const uint64_t pv_sz   = align_up(uint64_t(kV4TkCap) * kV4TkParts * T_total * 4ull, 256ull);
        const uint64_t pi_sz   = pv_sz;
        const uint64_t p_vals  = A.idx_dots;
        const uint64_t p_ids   = p_vals + pv_sz;
        const uint64_t p_stats = p_ids  + pi_sz;

        const uint64_t out_vals  = dec_v2->batch_topk64_out;
        const uint64_t out_ids   = out_vals + uint64_t(T_total) * 256ull;
        const uint64_t out_stats = out_ids  + uint64_t(T_total) * 256ull;
        const uint64_t tk_meta   = A.mtp_pos_slots + 512ull;

        const int s_tk1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> t1 = {
                t2d(logits_dst, DType::BF16, V, T_total),
                t2d(use_fp8_lm ? A.sample_s : A.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T_total),
                t1d(use_fp8_lm ? mw.lm_head.s_int.addr : A.dummy_s, DType::F32, V),
                t2d(dec_v2->all_topk64_pen_bitset, DType::I32, 8192u, dec_v2->max_slots),
                t3d(p_vals,  DType::I32, kV4TkCap, kV4TkParts, T_total),
                t3d(p_ids,   DType::I32, kV4TkCap, kV4TkParts, T_total),
                t3d(p_stats, DType::F32, 2u, kV4TkParts, T_total),
                t1d(A.mtp_pos_slots, DType::I32, 16u),
                t2d(tk_meta, DType::I32, 4u, 16u),
                t1d(A.dummy_s, DType::I32, 64u),
            };
            const std::array<uint32_t, 4> srfs1 = {
                kV4TkParts, T_slot, use_fp8_lm ? 2u : 0u, T_total
            };
            add_tpc_tr(*pl, sb, dec_v2->v4_topk64_batch, t1, srfs1, T_total * kV4TkParts, 24u, s_lm, s_tk1);
        }
        {
            const std::array<DirectTpcTensor, 10> t2 = {
                t3d(p_vals,          DType::F32, kV4TkCap, kV4TkParts, T_total),
                t3d(p_ids,           DType::I32, kV4TkCap, kV4TkParts, T_total),
                t3d(p_stats,         DType::F32, 2u, kV4TkParts, T_total),
                t1d(A.dummy_s,       DType::F32, 64u),
                t2d(out_vals,        DType::F32, kGpuTopK64K, T_total),
                t2d(out_ids,         DType::I32, kGpuTopK64K, T_total),
                t2d(out_stats,       DType::F32, 2u, T_total),
                t1d(A.mtp_pos_slots, DType::I32, 16u),
                t2d(tk_meta,         DType::I32, 4u, 16u),
                t1d(A.dummy_s,       DType::I32, 64u),
            };
            const std::array<uint32_t, 4> srfs2 = {kV4TkParts, T_slot, 1u, T_total};
            add_tpc_tr(*pl, sb, dec_v2->v4_topk64_batch, t2, srfs2, T_total, std::min(24u, T_total), s_tk1, -1);
        }
    } else if (dec_v2 != nullptr && dec_v2->use_v3_topk64_batch &&
               dec_v2->v3_topk64_batch != 0ull && dec_v2->all_topk64_pen_bitset != 0ull &&
               dec_v2->batch_topk64_out != 0ull) {
        // Track 2 Decode V3: Zero-Patch ONE-launch Stage 1 + ONE-launch 24-TPC Stage 2 -> contiguous HBM bundle!
        const uint64_t pv_sz   = align_up(uint64_t(kGpuTopK64K) * kV3TkParts * T_total * 4ull, 256ull);
        const uint64_t pi_sz   = pv_sz;
        const uint64_t p_vals  = A.idx_dots;
        const uint64_t p_ids   = p_vals + pv_sz;
        const uint64_t p_stats = p_ids  + pi_sz;

        const uint64_t out_vals  = dec_v2->batch_topk64_out;
        const uint64_t out_ids   = out_vals + uint64_t(T_total) * 256ull;
        const uint64_t out_stats = out_ids  + uint64_t(T_total) * 256ull;
        const uint64_t tk_meta   = A.mtp_pos_slots + 512ull;

        const int s_tk1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 9> t1 = {
                t2d(logits_dst, DType::BF16, V, T_total),
                t2d(use_fp8_lm ? A.sample_s : A.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T_total),
                t1d(use_fp8_lm ? mw.lm_head.s_int.addr : A.dummy_s, DType::F32, V),
                t2d(dec_v2->all_topk64_pen_bitset, DType::I32, 8192u, dec_v2->max_slots),
                t3d(p_vals,  DType::I32, kGpuTopK64K, kV3TkParts, T_total),
                t3d(p_ids,   DType::I32, kGpuTopK64K, kV3TkParts, T_total),
                t3d(p_stats, DType::F32, 2u, kV3TkParts, T_total),
                t1d(A.mtp_pos_slots, DType::I32, 16u),
                t2d(tk_meta, DType::I32, 4u, 16u),
            };
            const std::array<uint32_t, 4> srfs1 = {
                kV3TkParts, T_slot, use_fp8_lm ? 2u : 0u, B
            };
            add_tpc_tr(*pl, sb, dec_v2->v3_topk64_batch, t1, srfs1, T_total * kV3TkParts, 24u, s_lm, s_tk1);
        }
        {
            const std::array<DirectTpcTensor, 9> t2 = {
                t3d(p_vals,          DType::F32, kGpuTopK64K, kV3TkParts, T_total),
                t3d(p_ids,           DType::I32, kGpuTopK64K, kV3TkParts, T_total),
                t3d(p_stats,         DType::F32, 2u, kV3TkParts, T_total),
                t1d(A.dummy_s,       DType::F32, 64u),
                t2d(out_vals,        DType::F32, kGpuTopK64K, T_total),
                t2d(out_ids,         DType::I32, kGpuTopK64K, T_total),
                t2d(out_stats,       DType::F32, 2u, T_total),
                t1d(A.mtp_pos_slots, DType::I32, 16u),
                t2d(tk_meta,         DType::I32, 4u, 16u),
            };
            const std::array<uint32_t, 4> srfs2 = {kV3TkParts, T_slot, 1u, B};
            add_tpc_tr(*pl, sb, dec_v2->v3_topk64_batch, t2, srfs2, T_total, std::min(24u, T_total), s_tk1, -1);
        }
    } else {
        // Legacy per-lane Top-64 fallback
        const uint64_t pv_sz = align_up(kGpuTopK64PartValsBytes, 256ull);
        const uint64_t pi_sz = align_up(kGpuTopK64PartIdsBytes,  256ull);
        const uint64_t ps_sz = align_up(kGpuTopK64PartStatsBytes, 256ull);
        const uint64_t lane_tk_stride = pv_sz + pi_sz + ps_sz;
        const int s_tk1 = sb.alloc();

        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint32_t row_off = bi * T_slot;
            const uint64_t p_base  = A.idx_dots + uint64_t(bi) * lane_tk_stride;
            const uint64_t p_vals  = p_base;
            const uint64_t p_ids   = p_vals + pv_sz;
            const uint64_t p_stats = p_ids  + pi_sz;

            const std::array<DirectTpcTensor, 8> t1 = {
                t2d(logits_dst + uint64_t(row_off) * uint64_t(V) * 2ull, DType::BF16, V, T_slot),
                t2d(use_fp8_lm ? A.sample_s : A.dummy_s, DType::F32, use_fp8_lm ? 64u : 1u, T_total),
                t1d(use_fp8_lm ? mw.lm_head.s_int.addr : A.dummy_s, DType::F32, V),
                t1d(dummy_hbm, DType::I32, kGpuTopK64BitsetWords),
                t3d(p_vals,    DType::I32, kGpuTopK64K, kGpuTopK64Parts, T_slot),
                t3d(p_ids,     DType::I32, kGpuTopK64K, kGpuTopK64Parts, T_slot),
                t3d(p_stats,   DType::F32, 2u, kGpuTopK64Parts, T_slot),
                t1d(A.dummy_s, DType::F32, 64u),
            };
            const std::array<int, 8> t1_tags = {-1, -1, -1, btag_tk_bitset(bi), -1, -1, -1, -1};
            const uint32_t fl1 = kGpuTopK64Stage1 | (use_fp8_lm ? kGpuTopK64FoldDq : 0u);
            const std::array<uint32_t, 6> srfs1 = {
                0u, (kGpuTopK64Parts << 16) | (row_off & 0xFFu), fl1,
                f32_bits(0.0f), f32_bits(1.0f), f32_bits(1.0f),
            };
            const std::array<int, 6> s1_tags = {-1, -1, btag_tk_fl1(bi), btag_tk_pres(bi), btag_tk_rep(bi), btag_tk_irep(bi)};
            add_tpc_tr_tagged(*pl, sb, dec_v2->topk64_bf16, t1, srfs1,
                              T_slot * kGpuTopK64Parts, 24u, (bi == 0u) ? s_lm : -1, s_tk1, t1_tags, s1_tags);
        }
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint64_t p_base  = A.idx_dots + uint64_t(bi) * lane_tk_stride;
            const uint64_t p_vals  = p_base;
            const uint64_t p_ids   = p_vals + pv_sz;
            const uint64_t p_stats = p_ids  + pi_sz;

            const std::array<DirectTpcTensor, 8> t2 = {
                t3d(p_vals,    DType::F32, kGpuTopK64K, kGpuTopK64Parts, T_slot),
                t3d(p_ids,     DType::I32, kGpuTopK64K, kGpuTopK64Parts, T_slot),
                t3d(p_stats,   DType::F32, 2u, kGpuTopK64Parts, T_slot),
                t1d(A.dummy_s, DType::F32, 64u),
                t2d(dummy_hbm, DType::F32, kGpuTopK64K, T_slot),
                t2d(dummy_hbm, DType::I32, kGpuTopK64K, T_slot),
                t2d(dummy_hbm, DType::F32, 2u, T_slot),
                t1d(A.dummy_s, DType::F32, 64u),
            };
            const std::array<int, 8> t2_tags = {
                -1, -1, -1, -1, btag_tk_out_v(bi), btag_tk_out_i(bi), btag_tk_out_s(bi), -1
            };
            const std::array<uint32_t, 6> srfs2 = {
                kGpuTopK64Parts, 0u, kGpuTopK64Stage2, f32_bits(0.0f), f32_bits(1.0f), f32_bits(1.0f)
            };
            const std::array<int, 6> s2_tags = {-1, -1, btag_tk_fl2(bi), -1, -1, -1};
            add_tpc_tr_tagged(*pl, sb, dec_v2->topk64_bf16, t2, srfs2,
                              T_slot, T_slot, (bi == 0u) ? s_tk1 : -1, -1, t2_tags, s2_tags);
        }
    }

    pl->prepare();
    return pl;
}

void build_hybrid_moe_template(
    DecodeV2Bank::HybridMoeTemplate& out,
    DirectRuntime& rt, MmeCache& mme, MmeCache* mme_idx, const DecodeV2Bank& dec_v2,
    const DecodeSramLayout& A, uint64_t dummy_hbm,
    uint32_t T_total, uint32_t R_mme, uint32_t n_hot, uint32_t parity)
{
    out.n_hot = n_hot;
    out.slot_cap.fill(0u);
    out.slot_row_off.fill(0u);
    const bool exact_f32 = dec_v2.use_v7_exact_hybrid_moe && (dec_v2.v7_moe_hot_post_f32 != 0ull) &&
                           (mme_idx != nullptr) &&
                           mme_idx->has("moe_w13_f8_f32_m8") && mme_idx->has("moe_w2_f8_f32_k256_m8") &&
                           mme_idx->has("moe_w13_f8_f32_m16") && mme_idx->has("moe_w2_f8_f32_k256_m16") &&
                           mme_idx->has("moe_w13_f8_f32_m32") && mme_idx->has("moe_w2_f8_f32_k256_m32");
    out.exact_f32 = exact_f32;
    const bool has_m4 = exact_f32
        ? (mme_idx->has("moe_w13_f8_f32_m4") && mme_idx->has("moe_w2_f8_f32_k256_m4"))
        : (mme.has("moe_w13_f8_m4") && mme.has("moe_w2_f8_m4"));
    const bool hyb_pair = !exact_f32 && dec_v2.v8_hyb_pair && (dec_v2.mme_opt != nullptr);
    const bool has_m2 = hyb_pair &&
                        dec_v2.mme_opt->has("moe_w13_f8_m2_1eng") && dec_v2.mme_opt->has("moe_w2_f8_m2_1eng") &&
                        dec_v2.mme_opt->has("moe_w13_f8_m2")      && dec_v2.mme_opt->has("moe_w2_f8_m2");
    uint32_t total_rows = 0u;
    if (n_hot > 0u) {
        uint32_t n_m32 = 0u, n_m16 = 0u, n_m8 = 0u, n_m4 = 0u;
        if (T_total <= 8u && has_m4) {
            n_m8 = std::min(2u, n_hot);
            n_m4 = has_m2 ? std::min(6u, n_hot - n_m8) : (n_hot - n_m8);
        } else if (T_total <= 16u && has_m4) {
            n_m8 = std::min(4u, n_hot);
            n_m4 = has_m2 ? std::min(12u, n_hot - n_m8) : (n_hot - n_m8);
        } else if (T_total <= 32u) {
            n_m16 = std::min(4u, n_hot);
            n_m8  = has_m4 ? std::min(16u, n_hot - n_m16) : (n_hot - n_m16);
            n_m4  = has_m2 ? std::min(24u, n_hot - n_m16 - n_m8) : (n_hot - n_m16 - n_m8);
        } else if (T_total <= 48u) {
            n_m32 = std::min(2u, n_hot);
            n_m16 = std::min(8u, n_hot - n_m32);
            n_m8  = has_m4 ? std::min(24u, n_hot - n_m32 - n_m16) : (n_hot - n_m32 - n_m16);
            n_m4  = has_m2 ? std::min(28u, n_hot - n_m32 - n_m16 - n_m8) : (n_hot - n_m32 - n_m16 - n_m8);
        } else {
            n_m32 = std::min(2u, n_hot);
            n_m16 = std::min(12u, n_hot - n_m32);
            n_m8  = has_m4 ? std::min(26u, n_hot - n_m32 - n_m16) : (n_hot - n_m32 - n_m16);
            n_m4  = has_m2 ? std::min(36u, n_hot - n_m32 - n_m16 - n_m8) : (n_hot - n_m32 - n_m16 - n_m8);
        }
        for (uint32_t sl = 0u; sl < n_hot; ++sl) {
            uint16_t cap = 2u;
            if (sl < n_m32) cap = 32u;
            else if (sl < n_m32 + n_m16) cap = 16u;
            else if (sl < n_m32 + n_m16 + n_m8) cap = 8u;
            else if (sl < n_m32 + n_m16 + n_m8 + n_m4) cap = 4u;
            else cap = 2u;
            out.slot_cap[sl]     = cap;
            out.slot_row_off[sl] = uint16_t(total_rows);
            total_rows += cap;
        }
    }
    out.total_rows = total_rows;

    const uint32_t S       = T_total * MOE_TOPK;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const float hcd_inv_s  = dec_v2.v2_hcd_inv_s;
    const float hcd_q_sc   = 1.0f / hcd_inv_s;
    const bool inline_sh_w2 = !dec_v2.use_v4_async_hybrid;

    // Disjoint 100%-free SRAM banks during Phase-B MoE (L1..L39):
    const uint64_t x_pool   = A.qkvz;                          // <= 1.50 MiB (768 rows exact!)
    const uint64_t gu_buf   = A.idx_dots;                      // <= 1.50 MiB
    const uint64_t hq_buf   = A.idx_dots + 1536ull * 1024ull;  // <= 0.375 MiB <= 0.50 MiB
    const uint64_t out_buf  = A.logits_raw;                    // <= 3.00 MiB <= 3.79 MiB
    const uint64_t xs_pool  = A.rec_mid;                       // <= 0.19 MiB <= 0.25 MiB
    const uint64_t hs_buf   = A.rec_mid + 256ull * 1024ull;    // <= 0.19 MiB <= 0.25 MiB
    // Double-buffered s_ctrl: PCIe-mapped host RAM (zero PDMA!) when enabled, else SRAM +1536/+1552 KiB!
    const uint64_t s_ctrl   = (dec_v2.use_v8_hyb_pcie_ctrl && dec_v2.pcie_va != 0ull)
        ? (dec_v2.pcie_va + 8192ull + uint64_t(parity) * 16384ull)
        : (A.rec_mid + (parity ? 1552ull : 1536ull) * 1024ull);
    const uint64_t c_srk    = s_ctrl + offsetof(HybridMoeCtrl, slot_rank);
    const uint64_t c_srow   = s_ctrl + offsetof(HybridMoeCtrl, cold_src_rows);
    const uint64_t c_chks   = s_ctrl + offsetof(HybridMoeCtrl, cold_chunks);
    const uint64_t c_hhdr   = s_ctrl + offsetof(HybridMoeCtrl, hot_hdr);
    const uint64_t c_htoks  = s_ctrl + offsetof(HybridMoeCtrl, hot_toks);

    const bool hyb_zero_scatter = !exact_f32 && dec_v2.use_v8_hyb_zero_scatter &&
                                  (dec_v2.v8_hyb_comb_norm_tok != 0ull) && (n_hot > 0u);
    out.zero_scatter = hyb_zero_scatter;
    out.plan_start.reset();
    out.starter_na = 0u;

    auto pl = std::make_unique<DirectPlan>(rt);
    if (dec_v2.v8_hyb_host_code) pl->set_host_code(true);
    SobBook sb;
    const bool hyb_2bank = hyb_pair && dec_v2.use_v8_hyb_2bank && (n_hot >= 8u);
    const bool hyb_starter = hyb_2bank && hyb_zero_scatter && dec_v2.use_v8_hyb_starter &&
                             !dec_v2.v8_hyb_host_code && !inline_sh_w2 && (n_hot >= 12u);
    int s_done = -1;

    if (n_hot == 0u) {
        const int s_inv  = sb.alloc();
        const int s_cw13 = sb.alloc();
        s_done = sb.alloc();
        if (inline_sh_w2) {
            add_mme_tr(*pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, dummy_hbm, A.sh_out,
                       -1, s_done, {-1, kHtagShW2, -1, -1});
        }
        // Invalidate L1D on ALL 24 TPCs before cold_w13_c8 / cold_w2_c8 / moe_comb_norm_par read PDMA s_ctrl!
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.u_f8,  DType::F8,  H,   T_total),
                t2d(A.u_s,   DType::F32, 64u, T_total),
                t2d(c_hhdr,  DType::I32, 8u,  1u),
                t1d(c_htoks, DType::I32, 512u),
                t2d(x_pool,  DType::F8,  H,   1u),
                t2d(xs_pool, DType::F32, 64u, 1u),
            };
            const std::array<uint32_t, 1> srfs = {0u};
            add_tpc_tr(*pl, sb, dec_v2.v3_moe_hot_gather, ts, srfs, 24u, 24u, -1, s_inv);
        }
        {
            const std::array<DirectTpcTensor, 8> ts = {
                t2d(A.u_f8,    DType::F8,  H, T_total),
                t1d(c_chks,    DType::I32, S + 1u),
                t1d(c_srow,    DType::I32, S),
                t3d(dummy_hbm, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(dummy_hbm, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(A.u_s,     DType::F32, 64u, T_total),
                t2d(A.h_f8,    DType::F8,  MOE_I, S),
                t2d(A.h_s,     DType::F32, 64u, 2u * S),
            };
            const std::array<int, 8> tags = {-1, -1, -1, kHtagW13ColdW, kHtagW13ColdS, -1, -1, -1};
            const std::array<uint32_t, 1> srfs = {24u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w13_c8, ts, srfs, 24u, 24u, s_inv, s_cw13, tags, {});
        }
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.h_f8,    DType::F8,  MOE_I, S),
                t1d(c_chks,    DType::I32, S + 1u),
                t3d(dummy_hbm, DType::F8,  H, MOE_I, MOE_E),
                t2d(dummy_hbm, DType::F32, H, MOE_E),
                t2d(A.h_s,     DType::F32, 64u, 2u * S),
                t2d(A.y_f32,   DType::F32, H, S),
            };
            const std::array<int, 6> tags = {-1, -1, kHtagW2ColdW, kHtagW2ColdS, -1, -1};
            const std::array<uint32_t, 1> srfs = {24u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w2_c8, ts, srfs, 24u, 24u, s_cw13, s_done, tags, {});
        }
    } else {
        uint32_t mid = 0u;
        if (hyb_2bank) {
            // Find a clean pair boundary near n_hot/2 so Bank A [0..mid) and Bank B [mid..n_hot) never split a pair!
            uint32_t target = n_hot / 2u;
            uint32_t sl = 0u;
            while (sl < n_hot) {
                if (sl >= target) { mid = sl; break; }
                if (sl + 1u < n_hot && out.slot_cap[sl + 1u] == out.slot_cap[sl]) sl += 2u;
                else ++sl;
            }
            if (mid == 0u || mid >= n_hot) mid = n_hot / 2u;
        }
        const uint64_t gu_f32_buf = A.qkvg;                          // 5.92 MiB dead during Phase-B MoE!
        const uint64_t out_lo_f32 = A.logits_raw;                    // 8.35 MiB dead during Phase-B MoE!
        const uint64_t out_hi_f32 = A.qkvg;                          // disjoint in time from gu_f32_buf (after s_sw)!
        const uint64_t hs_b256    = A.rec_mid + 640ull  * 1024ull;   // 384 KiB (2*total_rows <= 1312 rows = 328 KiB)
        const uint64_t hq_lo_buf  = A.rec_mid + 1024ull * 1024ull;   // 192 KiB (total_rows <= 656 rows = 164 KiB)
        const uint64_t hq_hi_buf  = A.rec_mid + 1216ull * 1024ull;   // 192 KiB (total_rows <= 656 rows = 164 KiB)

        if (hyb_starter) {
            // Decode V8.12 Balanced Zero-Bubble Starter (MME W13(A) || TPC cold_w13 in Plan 1, 75% HBM-ECB in Plan 2!):
            //   - `plan_start` (`host_code=true`, 0 us PDMA!):
            //     Runs `Gather(ALL) -> [MME W13(0..st_na) || TPC cold_w13]` (~50 us, BOTH engines 100% busy!).
            //   - `plan` (`HBM ECB` + `pin_shadow()`):
            //     Flushed (~18 us) 100% HIDDEN behind `plan_start` (~50 us)!
            //     Runs `[MME W13(st_na..n_hot) || TPC SwiGLU(A)] -> [MME W2(A) || TPC SwiGLU(B)]
            //           -> [MME W2(B) || TPC cold_w2] -> v8_hyb_comb_norm_tok`!
            uint32_t st_target = (dec_v2.v8_hyb_starter_n > 0u) ? std::min(dec_v2.v8_hyb_starter_n, mid) : mid;
            uint32_t st_na = 0u;
            for (uint32_t sl = 0u; sl < n_hot; ) {
                if (sl >= st_target) { st_na = sl; break; }
                if (sl + 1u < n_hot && out.slot_cap[sl + 1u] == out.slot_cap[sl]) sl += 2u;
                else ++sl;
            }
            if (st_na < 4u || st_na >= n_hot) st_na = mid;
            out.starter_na = st_na;
            const uint32_t st_nb = n_hot - st_na;
            const uint64_t p_ctrl_base = dec_v2.pcie_va + 8192ull + uint64_t(parity) * 16384ull;
            const uint64_t p_chks      = p_ctrl_base + offsetof(HybridMoeCtrl, cold_chunks);
            const uint64_t p_srow      = p_ctrl_base + offsetof(HybridMoeCtrl, cold_src_rows);
            const uint64_t p_hhdr      = p_ctrl_base + offsetof(HybridMoeCtrl, hot_hdr);
            const uint64_t p_htoks     = p_ctrl_base + offsetof(HybridMoeCtrl, hot_toks);

            auto emit_gather_p = [&](DirectPlan& dp, SobBook& dsb, uint64_t hhdr_a, uint64_t htoks_a,
                                     uint32_t sl0, uint32_t cnt, int sig_s) {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(A.u_f8,  DType::F8,  H,   T_total),
                    t2d(A.u_s,   DType::F32, 64u, T_total),
                    t2d(hhdr_a + uint64_t(sl0) * 32ull, DType::I32, 8u, cnt),
                    t1d(htoks_a, DType::I32, 512u),
                    t2d(x_pool,  DType::F8,  H,   total_rows),
                    t2d(xs_pool, DType::F32, 64u, total_rows),
                };
                const std::array<uint32_t, 1> srfs = {cnt};
                add_tpc_tr(dp, dsb, dec_v2.v3_moe_hot_gather, ts, srfs, std::max(24u, cnt), 24u, -1, sig_s);
            };
            auto emit_w13_p = [&](DirectPlan& dp, SobBook& dsb, uint32_t sl0, uint32_t sl1, int wait_s, int sig_s) {
                for (uint32_t sl = sl0; sl < sl1; ) {
                    const uint32_t cap = out.slot_cap[sl];
                    const uint64_t r0 = out.slot_row_off[sl];
                    if ((sl + 1u < sl1) && (out.slot_cap[sl + 1u] == cap)) {
                        const uint64_t r1 = out.slot_row_off[sl + 1u];
                        const auto& mw13_1e = dec_v2.mme_opt->get("moe_w13_f8_m" + std::to_string(cap) + "_1eng");
                        add_mme_pair_tr(dp, dsb, mw13_1e,
                                        x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                                        x_pool + r1 * H, dummy_hbm, gu_buf + r1 * Qwen4Dims::MOE_2I * 2ull,
                                        (sl == sl0) ? wait_s : -1, sig_s,
                                        {-1, htag_hot_w13(sl), -1, -1}, {-1, htag_hot_w13(sl + 1u), -1, -1});
                        sl += 2u;
                    } else {
                        const auto& mw13 = (cap == 2u)
                            ? dec_v2.mme_opt->get("moe_w13_f8_m2")
                            : mme.get("moe_w13_f8_m" + std::to_string(cap));
                        add_mme_tr(dp, dsb, mw13,
                                   x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                                   (sl == sl0) ? wait_s : -1, sig_s,
                                   {-1, htag_hot_w13(sl), -1, -1});
                        ++sl;
                    }
                }
            };
            auto emit_sw_p = [&](DirectPlan& dp, SobBook& dsb, uint32_t sl0, uint32_t cnt, int wait_s, int sig_s) {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(c_hhdr + uint64_t(sl0) * 32ull, DType::I32, 8u, cnt),
                    t2d(gu_buf,    DType::BF16, Qwen4Dims::MOE_2I, total_rows),
                    t2d(xs_pool,   DType::F32,  64u, total_rows),
                    t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                    t2d(hq_buf,    DType::F8,   MOE_I, total_rows),
                    t2d(hs_buf,    DType::F32,  64u, total_rows),
                };
                const std::array<int, 6> tags = {-1, -1, -1, kHtagS13Hot, -1, -1};
                const std::array<uint32_t, 2> srfs = {cnt, 0u};
                add_tpc_tr_tagged(dp, dsb, dec_v2.v3_moe_hot_post, ts, srfs, std::max(24u, cnt), 24u, wait_s, sig_s, tags, {});
            };
            auto emit_w2_p = [&](DirectPlan& dp, SobBook& dsb, uint32_t sl0, uint32_t sl1, int wait_s, int sig_s) {
                for (uint32_t sl = sl0; sl < sl1; ) {
                    const uint32_t cap = out.slot_cap[sl];
                    const uint64_t r0 = out.slot_row_off[sl];
                    if ((sl + 1u < sl1) && (out.slot_cap[sl + 1u] == cap)) {
                        const uint64_t r1 = out.slot_row_off[sl + 1u];
                        const auto& mw2_1e = dec_v2.mme_opt->get("moe_w2_f8_m" + std::to_string(cap) + "_1eng");
                        add_mme_pair_tr(dp, dsb, mw2_1e,
                                        hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                                        hq_buf + r1 * MOE_I, dummy_hbm, out_buf + r1 * H * 2ull,
                                        (sl == sl0) ? wait_s : -1, sig_s,
                                        {-1, htag_hot_w2(sl), -1, -1}, {-1, htag_hot_w2(sl + 1u), -1, -1});
                        sl += 2u;
                    } else {
                        const auto& mw2 = (cap == 2u)
                            ? dec_v2.mme_opt->get("moe_w2_f8_m2")
                            : mme.get("moe_w2_f8_m" + std::to_string(cap));
                        add_mme_tr(dp, dsb, mw2,
                                   hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                                   (sl == sl0) ? wait_s : -1, sig_s,
                                   {-1, htag_hot_w2(sl), -1, -1});
                        ++sl;
                    }
                }
            };

            // Plan 1 (`host_code=true`, 0 PDMA): Gather(ALL) -> [MME W13(0..st_na) || TPC cold_w13] (~50 us!)
            auto pl_s = std::make_unique<DirectPlan>(rt);
            pl_s->set_host_code(true);
            SobBook sb_s;
            const int s_ga = sb_s.alloc();
            emit_gather_p(*pl_s, sb_s, p_hhdr, p_htoks, 0u, n_hot, s_ga);
            emit_w13_p(*pl_s, sb_s, 0u, st_na, s_ga, -1);
            {
                const std::array<DirectTpcTensor, 8> ts = {
                    t2d(A.u_f8,    DType::F8,  H, T_total),
                    t1d(p_chks,    DType::I32, S + 1u),
                    t1d(p_srow,    DType::I32, S),
                    t3d(dummy_hbm, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                    t2d(dummy_hbm, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                    t2d(A.u_s,     DType::F32, 64u, T_total),
                    t2d(A.h_f8,    DType::F8,  MOE_I, S),
                    t2d(A.h_s,     DType::F32, 64u, 2u * S),
                };
                const std::array<int, 8> tags = {-1, -1, -1, kHtagW13ColdW, kHtagW13ColdS, -1, -1, -1};
                const std::array<uint32_t, 1> srfs = {24u};
                add_tpc_tr_tagged(*pl_s, sb_s, dec_v2.moe_w13_c8, ts, srfs, 24u, 24u, s_ga, -1, tags, {});
            }
            pl_s->prepare();
            out.plan_start = std::move(pl_s);

            // Plan 2 (`HBM ECB + pin_shadow()`): [W13(B) || SwiGLU(A)] -> [W2(A) || SwiGLU(B)] -> [W2(B) || cold_w2] -> comb
            const int s_w13b = sb.alloc();
            const int s_sw_a = sb.alloc();
            const int s_sw_b = sb.alloc();
            s_done           = sb.alloc();
            emit_w13_p(*pl, sb, st_na, n_hot, -1, s_w13b);
            emit_sw_p(*pl, sb, 0u, st_na, -1, s_sw_a);
            emit_w2_p(*pl, sb, 0u, st_na, s_sw_a, s_done);
            emit_sw_p(*pl, sb, st_na, st_nb, s_w13b, s_sw_b);
            emit_w2_p(*pl, sb, st_na, n_hot, s_sw_b, s_done);
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(A.h_f8,    DType::F8,  MOE_I, S),
                    t1d(c_chks,    DType::I32, S + 1u),
                    t3d(dummy_hbm, DType::F8,  H, MOE_I, MOE_E),
                    t2d(dummy_hbm, DType::F32, H, MOE_E),
                    t2d(A.h_s,     DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,   DType::F32, H, S),
                };
                const std::array<int, 6> tags = {-1, -1, kHtagW2ColdW, kHtagW2ColdS, -1, -1};
                const std::array<uint32_t, 1> srfs = {24u};
                add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w2_c8, ts, srfs, 24u, 24u, -1, s_done, tags, {});
            }
        } else if (hyb_2bank) {
            // Decode V8.3: Strictly Monotonic 2-Bank Paired 1-Engine MME || TPC Overlapped Hot + Cold Hybrid MoE!
            // MME waits: s_gath_a < s_gath_b < s_sw_a < s_sw_b
            // TPC waits: -1 < s_w13_a < s_w13_b < (s_w2) < s_done
            const int s_gath_a = sb.alloc();
            const int s_gath_b = sb.alloc();
            const int s_w13_a  = sb.alloc();
            const int s_w13_b  = sb.alloc();
            const int s_sw_a   = sb.alloc();
            const int s_sw_b   = sb.alloc();
            const int s_w2     = hyb_zero_scatter ? -1 : sb.alloc();
            s_done             = sb.alloc();
            const int s_w2_sig = hyb_zero_scatter ? s_done : s_w2;
            const uint32_t na = mid, nb = n_hot - mid;
            if (inline_sh_w2) {
                add_mme_tr(*pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, dummy_hbm, A.sh_out,
                           -1, s_done, {-1, kHtagShW2, -1, -1});
            }

            auto emit_gather_range = [&](uint32_t sl0, uint32_t cnt, int sig_s) {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(A.u_f8,  DType::F8,  H,   T_total),
                    t2d(A.u_s,   DType::F32, 64u, T_total),
                    t2d(c_hhdr + uint64_t(sl0) * 32ull, DType::I32, 8u, cnt),
                    t1d(c_htoks, DType::I32, 512u),
                    t2d(x_pool,  DType::F8,  H,   total_rows),
                    t2d(xs_pool, DType::F32, 64u, total_rows),
                };
                const std::array<uint32_t, 1> srfs = {cnt};
                add_tpc_tr(*pl, sb, dec_v2.v3_moe_hot_gather, ts, srfs, std::max(24u, cnt), 24u, -1, sig_s);
            };
            auto emit_w13_range = [&](uint32_t sl0, uint32_t sl1, int wait_s, int sig_s) {
                for (uint32_t sl = sl0; sl < sl1; ) {
                    const uint32_t cap = out.slot_cap[sl];
                    const uint64_t r0 = out.slot_row_off[sl];
                    if ((sl + 1u < sl1) && (out.slot_cap[sl + 1u] == cap)) {
                        const uint64_t r1 = out.slot_row_off[sl + 1u];
                        const auto& mw13_1e = dec_v2.mme_opt->get("moe_w13_f8_m" + std::to_string(cap) + "_1eng");
                        add_mme_pair_tr(*pl, sb, mw13_1e,
                                        x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                                        x_pool + r1 * H, dummy_hbm, gu_buf + r1 * Qwen4Dims::MOE_2I * 2ull,
                                        (sl == sl0) ? wait_s : -1, sig_s,
                                        {-1, htag_hot_w13(sl), -1, -1}, {-1, htag_hot_w13(sl + 1u), -1, -1});
                        sl += 2u;
                    } else {
                        const auto& mw13 = (cap == 2u)
                            ? dec_v2.mme_opt->get("moe_w13_f8_m2")
                            : mme.get("moe_w13_f8_m" + std::to_string(cap));
                        add_mme_tr(*pl, sb, mw13,
                                   x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                                   (sl == sl0) ? wait_s : -1, sig_s,
                                   {-1, htag_hot_w13(sl), -1, -1});
                        ++sl;
                    }
                }
            };
            auto emit_sw_range = [&](uint32_t sl0, uint32_t cnt, int wait_s, int sig_s) {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(c_hhdr + uint64_t(sl0) * 32ull, DType::I32, 8u, cnt),
                    t2d(gu_buf,    DType::BF16, Qwen4Dims::MOE_2I, total_rows),
                    t2d(xs_pool,   DType::F32,  64u, total_rows),
                    t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                    t2d(hq_buf,    DType::F8,   MOE_I, total_rows),
                    t2d(hs_buf,    DType::F32,  64u, total_rows),
                };
                const std::array<int, 6> tags = {-1, -1, -1, kHtagS13Hot, -1, -1};
                const std::array<uint32_t, 2> srfs = {cnt, 0u};
                add_tpc_tr_tagged(*pl, sb, dec_v2.v3_moe_hot_post, ts, srfs, std::max(24u, cnt), 24u, wait_s, sig_s, tags, {});
            };
            auto emit_w2_range = [&](uint32_t sl0, uint32_t sl1, int wait_s, int sig_s) {
                for (uint32_t sl = sl0; sl < sl1; ) {
                    const uint32_t cap = out.slot_cap[sl];
                    const uint64_t r0 = out.slot_row_off[sl];
                    if ((sl + 1u < sl1) && (out.slot_cap[sl + 1u] == cap)) {
                        const uint64_t r1 = out.slot_row_off[sl + 1u];
                        const auto& mw2_1e = dec_v2.mme_opt->get("moe_w2_f8_m" + std::to_string(cap) + "_1eng");
                        add_mme_pair_tr(*pl, sb, mw2_1e,
                                        hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                                        hq_buf + r1 * MOE_I, dummy_hbm, out_buf + r1 * H * 2ull,
                                        (sl == sl0) ? wait_s : -1, sig_s,
                                        {-1, htag_hot_w2(sl), -1, -1}, {-1, htag_hot_w2(sl + 1u), -1, -1});
                        sl += 2u;
                    } else {
                        const auto& mw2 = (cap == 2u)
                            ? dec_v2.mme_opt->get("moe_w2_f8_m2")
                            : mme.get("moe_w2_f8_m" + std::to_string(cap));
                        add_mme_tr(*pl, sb, mw2,
                                   hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                                   (sl == sl0) ? wait_s : -1, sig_s,
                                   {-1, htag_hot_w2(sl), -1, -1});
                        ++sl;
                    }
                }
            };

            // 1. Gather Bank A (~2 us) -> releases MME W13(A) immediately!
            emit_gather_range(0u, na, s_gath_a);
            emit_w13_range(0u, mid, s_gath_a, s_w13_a);
            // 2. Gather Bank B -> releases MME W13(B) right behind W13(A)!
            emit_gather_range(mid, nb, s_gath_b);
            emit_w13_range(mid, n_hot, s_gath_b, s_w13_b);
            auto emit_cold_w13 = [&]() {
                const std::array<DirectTpcTensor, 8> ts = {
                    t2d(A.u_f8,    DType::F8,  H, T_total),
                    t1d(c_chks,    DType::I32, S + 1u),
                    t1d(c_srow,    DType::I32, S),
                    t3d(dummy_hbm, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                    t2d(dummy_hbm, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                    t2d(A.u_s,     DType::F32, 64u, T_total),
                    t2d(A.h_f8,    DType::F8,  MOE_I, S),
                    t2d(A.h_s,     DType::F32, 64u, 2u * S),
                };
                const std::array<int, 8> tags = {-1, -1, -1, kHtagW13ColdW, kHtagW13ColdS, -1, -1, -1};
                const std::array<uint32_t, 1> srfs = {24u};
                add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w13_c8, ts, srfs, 24u, 24u, -1, s_w13_b, tags, {});
            };
            if (dec_v2.use_v8_hyb_sw_first) {
                // SwiGLU(A) BEFORE cold_w13: unblocks MME W2(A) immediately on s_w13_a!
                emit_sw_range(0u, na, s_w13_a, s_sw_a);
                emit_w2_range(0u, mid, s_sw_a, s_w2_sig);
                emit_cold_w13();
            } else {
                emit_cold_w13();
                // 3. SwiGLU(A) overlaps behind MME W13(B) -> releases MME W2(A)!
                emit_sw_range(0u, na, s_w13_a, s_sw_a);
                emit_w2_range(0u, mid, s_sw_a, s_w2_sig);
            }
            // 4. SwiGLU(B) waits s_w13_b (globally barriers BOTH MME W13(B) AND all 24 TPCs of cold_w13_c8!)
            emit_sw_range(mid, nb, s_w13_b, s_sw_b);
            emit_w2_range(mid, n_hot, s_sw_b, s_w2_sig);
            // 5. Cold W2 overlaps 100% with MME W2(A+B)!
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(A.h_f8,    DType::F8,  MOE_I, S),
                    t1d(c_chks,    DType::I32, S + 1u),
                    t3d(dummy_hbm, DType::F8,  H, MOE_I, MOE_E),
                    t2d(dummy_hbm, DType::F32, H, MOE_E),
                    t2d(A.h_s,     DType::F32, 64u, 2u * S),
                    t2d(A.y_f32,   DType::F32, H, S),
                };
                const std::array<int, 6> tags = {-1, -1, kHtagW2ColdW, kHtagW2ColdS, -1, -1};
                const std::array<uint32_t, 1> srfs = {24u};
                add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w2_c8, ts, srfs, 24u, 24u, -1, s_done, tags, {});
            }
            // 6. Legacy Mode-1 scatter ONLY when zero-scatter is disabled!
            if (!hyb_zero_scatter) {
                const std::array<DirectTpcTensor, 6> ts = {
                    t2d(c_hhdr,    DType::I32,  8u, n_hot),
                    t2d(out_buf,   DType::BF16, H, total_rows),
                    t2d(hs_buf,    DType::F32,  64u, total_rows),
                    t2d(dummy_hbm, DType::F32,  H, MOE_E),
                    t2d(A.y_f32,   DType::F32,  H, S),
                    t1d(A.dummy_s, DType::F32,  64u),
                };
                const std::array<int, 6> tags = {-1, -1, -1, kHtagS2Hot, -1, -1};
                const std::array<uint32_t, 2> srfs = {n_hot, 1u};
                add_tpc_tr_tagged(*pl, sb, dec_v2.v3_moe_hot_post, ts, srfs, std::max(24u, n_hot), 24u, s_w2, s_done, tags, {});
            }
        } else {
        const int s_gath = sb.alloc();
        const int s_w13  = sb.alloc();
        const int s_sw   = sb.alloc();
        const int s_w2_s = hyb_zero_scatter ? -1 : sb.alloc();
        s_done           = sb.alloc();
        const int s_w2   = hyb_zero_scatter ? s_done : s_w2_s;
        if (inline_sh_w2) {
            add_mme_tr(*pl, sb, mme.get("sh_w2_bf16" + rtag), A.sh_act, dummy_hbm, A.sh_out,
                       -1, s_done, {-1, kHtagShW2, -1, -1});
        }
        const uint32_t hot_work = std::max(24u, n_hot);

        // TPC 0: Gather hot activations into x_pool / xs_pool + invalidate L1D on ALL 24 TPCs (~3 us)!
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.u_f8,  DType::F8,  H,   T_total),
                t2d(A.u_s,   DType::F32, 64u, T_total),
                t2d(c_hhdr,  DType::I32, 8u,  n_hot),
                t1d(c_htoks, DType::I32, 512u),
                t2d(x_pool,  DType::F8,  H,   total_rows),
                t2d(xs_pool, DType::F32, 64u, total_rows),
            };
            const std::array<uint32_t, 1> srfs = {n_hot};
            add_tpc_tr(*pl, sb, dec_v2.v3_moe_hot_gather, ts, srfs, hot_work, 24u, -1, s_gath);
        }

        for (uint32_t sl = 0u; sl < n_hot; ) {
            const uint32_t cap = out.slot_cap[sl];
            const uint64_t r0 = out.slot_row_off[sl];
            if (exact_f32) {
                const auto& mw13 = mme_idx->get("moe_w13_f8_f32_m" + std::to_string(cap));
                add_mme_tr(*pl, sb, mw13,
                           x_pool + r0 * H, dummy_hbm, gu_f32_buf + r0 * Qwen4Dims::MOE_2I * 4ull,
                           (sl == 0u) ? s_gath : -1, s_w13,
                           {-1, htag_hot_w13(sl), -1, -1});
                ++sl;
            } else if (hyb_pair && (sl + 1u < n_hot) && (out.slot_cap[sl + 1u] == cap)) {
                const uint64_t r1 = out.slot_row_off[sl + 1u];
                const auto& mw13_1e = dec_v2.mme_opt->get("moe_w13_f8_m" + std::to_string(cap) + "_1eng");
                add_mme_pair_tr(*pl, sb, mw13_1e,
                                x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                                x_pool + r1 * H, dummy_hbm, gu_buf + r1 * Qwen4Dims::MOE_2I * 2ull,
                                (sl == 0u) ? s_gath : -1, s_w13,
                                {-1, htag_hot_w13(sl), -1, -1}, {-1, htag_hot_w13(sl + 1u), -1, -1});
                sl += 2u;
            } else {
                const auto& mw13 = (cap == 2u)
                    ? dec_v2.mme_opt->get("moe_w13_f8_m2")
                    : mme.get("moe_w13_f8_m" + std::to_string(cap));
                add_mme_tr(*pl, sb, mw13,
                           x_pool + r0 * H, dummy_hbm, gu_buf + r0 * Qwen4Dims::MOE_2I * 2ull,
                           (sl == 0u) ? s_gath : -1, s_w13,
                           {-1, htag_hot_w13(sl), -1, -1});
                ++sl;
            }
        }

        // TPC 1: Cold experts w13_c8
        {
            const std::array<DirectTpcTensor, 8> ts = {
                t2d(A.u_f8,    DType::F8,  H, T_total),
                t1d(c_chks,    DType::I32, S + 1u),
                t1d(c_srow,    DType::I32, S),
                t3d(dummy_hbm, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(dummy_hbm, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(A.u_s,     DType::F32, 64u, T_total),
                t2d(A.h_f8,    DType::F8,  MOE_I, S),
                t2d(A.h_s,     DType::F32, 64u, 2u * S),
            };
            const std::array<int, 8> tags = {-1, -1, -1, kHtagW13ColdW, kHtagW13ColdS, -1, -1, -1};
            const std::array<uint32_t, 1> srfs = {24u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w13_c8, ts, srfs, 24u, 24u, -1, s_w13, tags, {});
        }

        // TPC 2: Hot SwiGLU + FP8 Quant (~4 us) -> releases MME w2!
        if (exact_f32) {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(c_hhdr,     DType::I32, 8u, n_hot),
                t2d(gu_f32_buf, DType::F32, Qwen4Dims::MOE_2I, total_rows),
                t2d(xs_pool,    DType::F32, 64u, total_rows),
                t2d(dummy_hbm,  DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(hq_lo_buf,  DType::F8,  256u, total_rows),
                t2d(hq_hi_buf,  DType::F8,  256u, total_rows),
                t2d(hs_b256,    DType::F32, 64u, 2u * total_rows),
            };
            const std::array<int, 7> tags = {-1, -1, -1, kHtagS13Hot, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {n_hot, 0u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v7_moe_hot_post_f32, ts, srfs, hot_work, 24u, s_w13, s_sw, tags, {});
        } else {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(c_hhdr,    DType::I32,  8u, n_hot),
                t2d(gu_buf,    DType::BF16, Qwen4Dims::MOE_2I, total_rows),
                t2d(xs_pool,   DType::F32,  64u, total_rows),
                t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                t2d(hq_buf,    DType::F8,   MOE_I, total_rows),
                t2d(hs_buf,    DType::F32,  64u, total_rows),
            };
            const std::array<int, 6> tags = {-1, -1, -1, kHtagS13Hot, -1, -1};
            const std::array<uint32_t, 2> srfs = {n_hot, 0u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v3_moe_hot_post, ts, srfs, hot_work, 24u, s_w13, s_sw, tags, {});
        }

        // MME w2: Hot expert w2
        for (uint32_t sl = 0u; sl < n_hot; ) {
            const uint32_t cap = out.slot_cap[sl];
            const uint64_t r0 = out.slot_row_off[sl];
            if (exact_f32) {
                const auto& mw2 = mme_idx->get("moe_w2_f8_f32_k256_m" + std::to_string(cap));
                add_mme_tr(*pl, sb, mw2,
                           hq_lo_buf + r0 * 256ull, dummy_hbm, out_lo_f32 + r0 * H * 4ull,
                           (sl == 0u) ? s_sw : -1, s_w2,
                           {-1, htag_hot_w2(sl), -1, -1});
                add_mme_tr(*pl, sb, mw2,
                           hq_hi_buf + r0 * 256ull, dummy_hbm, out_hi_f32 + r0 * H * 4ull,
                           -1, s_w2,
                           {-1, htag_hot_w2_hi(sl), -1, -1});
                ++sl;
            } else if (hyb_pair && (sl + 1u < n_hot) && (out.slot_cap[sl + 1u] == cap)) {
                const uint64_t r1 = out.slot_row_off[sl + 1u];
                const auto& mw2_1e = dec_v2.mme_opt->get("moe_w2_f8_m" + std::to_string(cap) + "_1eng");
                add_mme_pair_tr(*pl, sb, mw2_1e,
                                hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                                hq_buf + r1 * MOE_I, dummy_hbm, out_buf + r1 * H * 2ull,
                                (sl == 0u) ? s_sw : -1, s_w2,
                                {-1, htag_hot_w2(sl), -1, -1}, {-1, htag_hot_w2(sl + 1u), -1, -1});
                sl += 2u;
            } else {
                const auto& mw2 = (cap == 2u)
                    ? dec_v2.mme_opt->get("moe_w2_f8_m2")
                    : mme.get("moe_w2_f8_m" + std::to_string(cap));
                add_mme_tr(*pl, sb, mw2,
                           hq_buf + r0 * MOE_I, dummy_hbm, out_buf + r0 * H * 2ull,
                           (sl == 0u) ? s_sw : -1, s_w2,
                           {-1, htag_hot_w2(sl), -1, -1});
                ++sl;
            }
        }

        // TPC 3: Cold experts w2_c8
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.h_f8,    DType::F8,  MOE_I, S),
                t1d(c_chks,    DType::I32, S + 1u),
                t3d(dummy_hbm, DType::F8,  H, MOE_I, MOE_E),
                t2d(dummy_hbm, DType::F32, H, MOE_E),
                t2d(A.h_s,     DType::F32, 64u, 2u * S),
                t2d(A.y_f32,   DType::F32, H, S),
            };
            const std::array<int, 6> tags = {-1, -1, kHtagW2ColdW, kHtagW2ColdS, -1, -1};
            const std::array<uint32_t, 1> srfs = {24u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.moe_w2_c8, ts, srfs, 24u, 24u, -1, s_done, tags, {});
        }

        // TPC 4: Hot Descale + Direct Scatter (ONLY when exact_f32 or zero_scatter is OFF!)
        if (exact_f32) {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(c_hhdr,     DType::I32, 8u, n_hot),
                t2d(out_lo_f32, DType::F32, H, total_rows),
                t2d(out_hi_f32, DType::F32, H, total_rows),
                t2d(hs_b256,    DType::F32, 64u, 2u * total_rows),
                t2d(dummy_hbm,  DType::F32, H, MOE_E),
                t2d(A.y_f32,    DType::F32, H, S),
                t1d(A.dummy_s,  DType::F32, 64u),
            };
            const std::array<int, 7> tags = {-1, -1, -1, -1, kHtagS2Hot, -1, -1};
            const std::array<uint32_t, 2> srfs = {n_hot, 1u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v7_moe_hot_post_f32, ts, srfs, hot_work, 24u, s_w2, s_done, tags, {});
        } else if (!hyb_zero_scatter) {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(c_hhdr,    DType::I32,  8u, n_hot),
                t2d(out_buf,   DType::BF16, H, total_rows),
                t2d(hs_buf,    DType::F32,  64u, total_rows),
                t2d(dummy_hbm, DType::F32,  H, MOE_E),
                t2d(A.y_f32,   DType::F32,  H, S),
                t1d(A.dummy_s, DType::F32,  64u),
            };
            const std::array<int, 6> tags = {-1, -1, -1, kHtagS2Hot, -1, -1};
            const std::array<uint32_t, 2> srfs = {n_hot, 1u};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v3_moe_hot_post, ts, srfs, hot_work, 24u, s_w2, s_done, tags, {});
        }
        }
    }

    // TPC Final: Fused Zero-Scatter `v8_hyb_comb_norm_tok` (or legacy `v7_moe_comb_norm_tok`!)
    if (hyb_zero_scatter) {
        const std::array<DirectTpcTensor, 14> ts = {
            t2d(A.y_f32,     DType::F32,  H, S),
            t2d(out_buf,     DType::BF16, H, total_rows),
            t2d(c_srk,       DType::I32,  MOE_TOPK, T_total),
            t2d(A.topk_wts,  DType::F32,  MOE_TOPK, T_total),
            t2d(hs_buf,      DType::F32,  64u, total_rows),
            t2d(dummy_hbm,   DType::F32,  H, MOE_E),
            t2d(A.sh_out,    DType::BF16, H, R_mme),
            t2d(A.x_res_a,   DType::BF16, HC_DIM, R_mme),
            t2d(A.alpha,     DType::F32,  64u,    R_mme),
            t1d(dummy_hbm,   DType::F32,  HC_DIM),
            t2d(A.x_res_a,   DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,    DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm_f8, DType::F8,   HC_DIM, R_mme),
            t2d(A.x_norm_s,  DType::F32,  64u,    R_mme),
        };
        const std::array<int, 14> tags = {-1, -1, -1, -1, -1, kHtagS2Hot, -1, kHtagXMid, -1, kHtagNextNorm, kHtagXOut, -1, -1, -1};
        const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u | 2u | 4u, f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
        add_tpc_tr_tagged(*pl, sb, dec_v2.v8_hyb_comb_norm_tok, ts, srfs, T_total, 24u, s_done, -1, tags, {});
    } else {
        const std::array<DirectTpcTensor, 11> ts = {
            t2d(A.y_f32,     DType::F32,  H, S),
            t2d(c_srk,       DType::I32,  MOE_TOPK, T_total),
            t2d(A.topk_wts,  DType::F32,  MOE_TOPK, T_total),
            t2d(A.sh_out,    DType::BF16, H, R_mme),
            t2d(A.x_res_a,   DType::BF16, HC_DIM, R_mme),
            t2d(A.alpha,     DType::F32,  64u,    R_mme),
            t1d(dummy_hbm,   DType::F32,  HC_DIM),
            t2d(A.x_res_a,   DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm,    DType::BF16, HC_DIM, R_mme),
            t2d(A.x_norm_f8, DType::F8,   HC_DIM, R_mme),
            t2d(A.x_norm_s,  DType::F32,  64u,    R_mme),
        };
        const std::array<int, 11> tags = {-1, -1, -1, -1, kHtagXMid, -1, kHtagNextNorm, kHtagXOut, -1, -1, -1};
        const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u | 2u | 4u, f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
        const bool use_tok_comb = (T_total >= 16u && dec_v2.v7_moe_comb_norm_tok != 0ull);
        add_tpc_tr_tagged(*pl, sb, use_tok_comb ? dec_v2.v7_moe_comb_norm_tok : dec_v2.moe_comb_norm_par,
                          ts, srfs, use_tok_comb ? T_total : (4u * T_total), 24u, s_done, -1, tags, {});
    }

    pl->prepare();
    if (!dec_v2.v8_hyb_host_code) pl->pin_shadow();
    out.plan = std::move(pl);
}

// =============================================================================
// Decode V8: Paired 1-Engine 2-Bank MME || TPC Overlapped All-MME FP8 MoE!
//   - Zero slow TPC cold fallback (`w13_c8/w2_c8` completely eliminated!)
//   - Zero `hot_post(1)` scatter (`dn_out` written directly by MME W2 into SRAM `A.y_f32`!)
//   - Zero PDMA upload for `bin_meta` & `tok_slots` (PCIe-mapped host RAM!)
//   - 2-bank MME || TPC overlap (`W13(A)||gather(B) -> W13(B)||SwiGLU(A) -> W2(A)||SwiGLU(B) -> W2(B)`)!
// =============================================================================
constexpr int kV8TagW13S      = 0;
constexpr int kV8FinTagW2S    = 1;
constexpr int kV8FinTagXMid   = 2;
constexpr int kV8FinTagNextN  = 3;
constexpr int kV8FinTagXOut   = 4;
inline constexpr int v8tag_w13(uint32_t j) noexcept { return 10 + int(j) * 3 + 0; }
inline constexpr int v8tag_w2(uint32_t j)  noexcept { return 10 + int(j) * 3 + 1; }
inline constexpr int v8tag_dn(uint32_t j)  noexcept { return 10 + int(j) * 3 + 2; }

std::unique_ptr<DirectPlan> build_v8_moe_wave_plan(
    DirectRuntime& rt, MmeCache& mme, const DecodeV2Bank& dec_v2,
    const DecodeSramLayout& A, uint64_t dummy_hbm,
    uint32_t bk, uint32_t bi, uint32_t K_chunk, bool use_host_code, bool is_starter = false)
{
    const uint32_t cap         = DecodeV2Bank::V8AllMmePool::kCaps[bi];
    const uint32_t cap_shift   = bi + 3u;  // 3..6 for cap=8..64
    const uint32_t chunk_shift = bi;       // 0..3 for cap=8..64 (always 8 rows/item!)
    const std::string ms       = std::to_string(cap);
    const auto& p_w13_1eng     = dec_v2.mme_opt->get("moe_w13_f8_m" + ms + "_1eng");
    const auto& p_w2_1eng      = dec_v2.mme_opt->get("moe_w2_f8_m"  + ms + "_1eng");
    const auto& p_w13_2eng     = mme.get("moe_w13_f8_m" + ms);
    const auto& p_w2_2eng      = mme.get("moe_w2_f8_m"  + ms);

    const uint32_t Ka = (K_chunk >= 2u) ? ((K_chunk + 1u) / 2u) : 1u;
    const uint32_t Kb = K_chunk - Ka;
    const uint32_t rowsA = Ka * cap;
    const uint32_t rowsB = Kb * cap;

    // Decode V8: ALL 4 buckets bi=0..3 live in ON-CHIP SRAM `sram_ctrl[bk]` (eliminates 28-31 us/L PCIe hc_waves!)
    const uint64_t sram_ctrl = A.rec_mid + DecodeV2Bank::kV8SramCtrlBaseOff + uint64_t(bk) * DecodeV2Bank::kV8SramCtrlStride;
    const uint64_t bm_addr = is_starter
                           ? (dec_v2.pcie_va + DecodeV2Bank::kV8PcieBankBase[bk] + DecodeV2Bank::kV8PcieStarterOff)
                           : ((bi == 0u) ? (sram_ctrl + DecodeV2Bank::kV8CtrlBm0Off)
                            : (bi == 1u) ? (sram_ctrl + DecodeV2Bank::kV8CtrlBm1Off)
                            : (bi == 2u) ? (sram_ctrl + DecodeV2Bank::kV8CtrlBm2Off)
                                         : (sram_ctrl + DecodeV2Bank::kV8CtrlBm3Off));
    const uint32_t bm_cols = 2u + cap;

    // 100%-disjoint SRAM wave scratch:
    //   - x_gaA/B (<=2 MiB) + guA/B (<=2 MiB) inside A.y_f32 (4.00 MiB, up to 1024 rows/wave -> 1 wave @ B=8 K=3!)
    //   - dn_all (<=8.625 MiB = 2208 rows) inside [A.sample_bf16 .. A.x_norm_f8] (9.07 MiB dead SRAM during MoE!)
    //   - hs_all (640 KiB) + xs_gaA/B (256 KiB) + sram_ctrl[2] (64 KiB) inside A.rec_mid (960 KiB <= 2048 KiB!)
    const uint64_t x_gaA  = A.y_f32;
    const uint64_t x_gaB  = x_gaA + align_up(uint64_t(rowsA) * H, 256ull);
    const uint64_t guA    = A.y_f32 + 2ull * 1024ull * 1024ull;
    const uint64_t guB    = guA + align_up(uint64_t(rowsA) * Qwen4Dims::MOE_2I * 2ull, 256ull);
    const uint64_t hqA    = x_gaA;  // aliases x_gaA after W13(A) finishes!
    const uint64_t hqB    = x_gaB;  // aliases x_gaB after W13(B) finishes!
    const uint64_t hs_all = A.rec_mid;
    const uint64_t xs_gaA = A.rec_mid + 640ull * 1024ull;
    const uint64_t xs_gaB = xs_gaA + align_up(uint64_t(rowsA) * 64ull * 4ull, 256ull);
    const uint64_t dn_all = A.sample_bf16;

    auto pl = std::make_unique<DirectPlan>(rt);
    pl->set_host_code(use_host_code);
    SobBook sb;

    const bool pair_w13 = (dec_v2.v8_moe_mode != 2);
    const bool pair_w2  = (dec_v2.v8_moe_mode == 0);
    auto emit_w13 = [&](uint64_t xa, uint64_t gu, uint32_t joff, uint32_t cnt, int ws, int ss) {
        if (pair_w13) {
            const uint32_t np = cnt / 2u;
            for (uint32_t p = 0u; p < np; ++p) {
                const uint32_t l0 = 2u * p, l1 = l0 + 1u;
                const uint32_t j0 = joff + l0, j1 = joff + l1;
                add_mme_pair_tr(*pl, sb, p_w13_1eng,
                                xa + uint64_t(l0) * cap * H, dummy_hbm, gu + uint64_t(l0) * cap * Qwen4Dims::MOE_2I * 2ull,
                                xa + uint64_t(l1) * cap * H, dummy_hbm, gu + uint64_t(l1) * cap * Qwen4Dims::MOE_2I * 2ull,
                                (p == 0u) ? ws : -1, ss,
                                {-1, v8tag_w13(j0), -1, -1}, {-1, v8tag_w13(j1), -1, -1});
            }
            if (cnt & 1u) {
                const uint32_t l = cnt - 1u, j = joff + l;
                add_mme_tr(*pl, sb, p_w13_2eng,
                           xa + uint64_t(l) * cap * H, dummy_hbm, gu + uint64_t(l) * cap * Qwen4Dims::MOE_2I * 2ull,
                           (np == 0u) ? ws : -1, ss, {-1, v8tag_w13(j), -1, -1});
            }
        } else {
            for (uint32_t l = 0u; l < cnt; ++l) {
                const uint32_t j = joff + l;
                add_mme_tr(*pl, sb, p_w13_2eng,
                           xa + uint64_t(l) * cap * H, dummy_hbm, gu + uint64_t(l) * cap * Qwen4Dims::MOE_2I * 2ull,
                           (l == 0u) ? ws : -1, ss, {-1, v8tag_w13(j), -1, -1});
            }
        }
    };
    auto emit_w2 = [&](uint64_t hq, uint32_t joff, uint32_t cnt, int ws, int ss) {
        if (pair_w2) {
            const uint32_t np = cnt / 2u;
            for (uint32_t p = 0u; p < np; ++p) {
                const uint32_t l0 = 2u * p, l1 = l0 + 1u;
                const uint32_t j0 = joff + l0, j1 = joff + l1;
                add_mme_pair_tr(*pl, sb, p_w2_1eng,
                                hq + uint64_t(l0) * cap * MOE_I, dummy_hbm, dn_all,
                                hq + uint64_t(l1) * cap * MOE_I, dummy_hbm, dn_all,
                                (p == 0u) ? ws : -1, ss,
                                {-1, v8tag_w2(j0), v8tag_dn(j0), -1}, {-1, v8tag_w2(j1), v8tag_dn(j1), -1});
            }
            if (cnt & 1u) {
                const uint32_t l = cnt - 1u, j = joff + l;
                add_mme_tr(*pl, sb, p_w2_2eng,
                           hq + uint64_t(l) * cap * MOE_I, dummy_hbm, dn_all,
                           (np == 0u) ? ws : -1, ss, {-1, v8tag_w2(j), v8tag_dn(j), -1});
            }
        } else {
            for (uint32_t l = 0u; l < cnt; ++l) {
                const uint32_t j = joff + l;
                add_mme_tr(*pl, sb, p_w2_2eng,
                           hq + uint64_t(l) * cap * MOE_I, dummy_hbm, dn_all,
                           (l == 0u) ? ws : -1, ss, {-1, v8tag_w2(j), v8tag_dn(j), -1});
            }
        }
    };

    const int s_gaA  = sb.alloc();
    const int s_w13A = sb.alloc();
    const int s_swA  = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> tg = {
            t2d(A.u_f8,  DType::F8,  H,       64u),
            t2d(A.u_s,   DType::F32, 64u,     64u),
            t2d(bm_addr, DType::I32, bm_cols, 256u),
            t2d(x_gaA,   DType::F8,  H,       rowsA),
            t2d(xs_gaA,  DType::F32, 64u,     rowsA),
        };
        const std::array<uint32_t, 2> srf = {0u, cap_shift};
        const std::array<int, 2> stags = {0, -1};
        add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_gather, tg, srf, rowsA, 24u, -1, s_gaA, {}, stags);
    }

    if (Kb == 0u) {
        emit_w13(x_gaA, guA, 0u, Ka, s_gaA, s_w13A);
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(bm_addr,   DType::I32,  bm_cols,           256u),
                t2d(guA,       DType::BF16, Qwen4Dims::MOE_2I, rowsA),
                t2d(xs_gaA,    DType::F32,  64u,               rowsA),
                t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                t2d(hqA,       DType::F8,   MOE_I,             rowsA),
                t2d(hs_all,    DType::F32,  64u,               DecodeV2Bank::kV8MaxDnRows),
            };
            const std::array<int, 6> ttags = {-1, -1, -1, kV8TagW13S, -1, -1};
            const std::array<uint32_t, 4> srf = {0u, 0u, cap, chunk_shift};
            const std::array<int, 4> stags = {0, 1, -1, -1};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_swiglu_f8, ts, srf, Ka << chunk_shift, 24u, s_w13A, s_swA, ttags, stags);
        }
        emit_w2(hqA, 0u, Ka, s_swA, -1);
    } else {
        const int s_gaB  = sb.alloc();
        const int s_w13B = sb.alloc();
        const int s_swB  = sb.alloc();
        // TPC 1: gather(B) runs immediately after gather(A) while MME runs W13(A)!
        {
            const std::array<DirectTpcTensor, 5> tg = {
                t2d(A.u_f8,  DType::F8,  H,       64u),
                t2d(A.u_s,   DType::F32, 64u,     64u),
                t2d(bm_addr, DType::I32, bm_cols, 256u),
                t2d(x_gaB,   DType::F8,  H,       rowsB),
                t2d(xs_gaB,  DType::F32, 64u,     rowsB),
            };
            const std::array<uint32_t, 2> srf = {Ka, cap_shift};
            const std::array<int, 2> stags = {2, -1};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_gather, tg, srf, rowsB, 24u, -1, s_gaB, {}, stags);
        }
        // MME 0: W13(A) -> MME 1: W13(B) (overlapped with gather(B) and swiglu(A)!)
        emit_w13(x_gaA, guA, 0u, Ka, s_gaA, s_w13A);
        emit_w13(x_gaB, guB, Ka, Kb, s_gaB, s_w13B);
        // TPC 2: swiglu(A) (overlapped behind MME W13(B)!)
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(bm_addr,   DType::I32,  bm_cols,           256u),
                t2d(guA,       DType::BF16, Qwen4Dims::MOE_2I, rowsA),
                t2d(xs_gaA,    DType::F32,  64u,               rowsA),
                t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                t2d(hqA,       DType::F8,   MOE_I,             rowsA),
                t2d(hs_all,    DType::F32,  64u,               DecodeV2Bank::kV8MaxDnRows),
            };
            const std::array<int, 6> ttags = {-1, -1, -1, kV8TagW13S, -1, -1};
            const std::array<uint32_t, 4> srf = {0u, 0u, cap, chunk_shift};
            const std::array<int, 4> stags = {0, 1, -1, -1};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_swiglu_f8, ts, srf, Ka << chunk_shift, 24u, s_w13A, s_swA, ttags, stags);
        }
        // TPC 3: swiglu(B) (overlapped behind MME W2(A)!)
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(bm_addr,   DType::I32,  bm_cols,           256u),
                t2d(guB,       DType::BF16, Qwen4Dims::MOE_2I, rowsB),
                t2d(xs_gaB,    DType::F32,  64u,               rowsB),
                t2d(dummy_hbm, DType::F32,  Qwen4Dims::MOE_2I, MOE_E),
                t2d(hqB,       DType::F8,   MOE_I,             rowsB),
                t2d(hs_all,    DType::F32,  64u,               DecodeV2Bank::kV8MaxDnRows),
            };
            const std::array<int, 6> ttags = {-1, -1, -1, kV8TagW13S, -1, -1};
            const std::array<uint32_t, 4> srf = {Ka, rowsA, cap, chunk_shift};
            const std::array<int, 4> stags = {2, 3, -1, -1};
            add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_swiglu_f8, ts, srf, Kb << chunk_shift, 24u, s_w13B, s_swB, ttags, stags);
        }
        // MME 2: W2(A) -> MME 3: W2(B)
        emit_w2(hqA, 0u, Ka, s_swA, -1);
        emit_w2(hqB, Ka, Kb, s_swB, -1);
    }

    pl->prepare();
    if (!use_host_code) pl->pin_shadow();
    return pl;
}

std::unique_ptr<DirectPlan> build_v8_moe_fin_plan(
    DirectRuntime& rt, const DecodeV2Bank& dec_v2, const DecodeSramLayout& A, uint64_t dummy_hbm,
    uint32_t bk, uint32_t T_total, uint32_t R_mme, bool use_host_code)
{
    const float hcd_inv_s = dec_v2.v2_hcd_inv_s;
    const float hcd_q_sc  = 1.0f / hcd_inv_s;
    const uint64_t sram_ts = A.rec_mid + DecodeV2Bank::kV8SramCtrlBaseOff +
                             uint64_t(bk) * DecodeV2Bank::kV8SramCtrlStride + DecodeV2Bank::kV8CtrlTslotsOff;

    auto pl = std::make_unique<DirectPlan>(rt);
    pl->set_host_code(use_host_code);
    SobBook sb;
    const std::array<DirectTpcTensor, 13> ts = {
        t2d(A.sample_bf16, DType::BF16, H,        DecodeV2Bank::kV8MaxDnRows),
        t2d(sram_ts,       DType::I32,  MOE_TOPK, T_total),
        t2d(A.topk_wts,    DType::F32,  MOE_TOPK, T_total),
        t2d(A.rec_mid,     DType::F32,  64u,      DecodeV2Bank::kV8MaxDnRows),
        t2d(dummy_hbm,     DType::F32,  H,        MOE_E),
        t2d(A.sh_out,      DType::BF16, H,        R_mme),
        t2d(A.x_res_a,     DType::BF16, HC_DIM,   R_mme),
        t2d(A.alpha,       DType::F32,  64u,      R_mme),
        t1d(dummy_hbm,     DType::F32,  HC_DIM),
        t2d(A.x_res_a,     DType::BF16, HC_DIM,   R_mme),
        t2d(A.x_norm,      DType::BF16, HC_DIM,   R_mme),
        t2d(A.x_norm_f8,   DType::F8,   HC_DIM,   R_mme),
        t2d(A.x_norm_s,    DType::F32,  64u,      R_mme),
    };
    const std::array<int, 13> tags = {
        -1, -1, -1, -1, kV8FinTagW2S, -1, kV8FinTagXMid, -1, kV8FinTagNextN, kV8FinTagXOut, -1, -1, -1
    };
    const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u | 2u | 4u, f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
    add_tpc_tr_tagged(*pl, sb, dec_v2.v8_moe_comb_norm_tok, ts, srfs, T_total, 24u, -1, -1, tags, {});
    pl->prepare();
    if (!use_host_code) pl->pin_shadow();
    return pl;
}

}  // namespace

Qwen4ModelEngine::BatchDecodeChain& Qwen4ModelEngine::get_or_build_batch_decode_chain(
    uint32_t B, uint32_t T_slot, uint32_t R_mme,
    bool is_spec, uint32_t kv_cap, uint32_t sparse_w, bool dense_splitk)
{
    // Head plan is factored out to `dec_v2->hybrid_head_plans` (shared across greedy & Top-64!).
    const uint64_t key = (uint64_t(B) & 0xFFull) |
                         ((uint64_t(T_slot) & 0xFFull) << 8) |
                         ((uint64_t(R_mme) & 0xFFull) << 16) |
                         ((is_spec ? 1ull : 0ull) << 24) |
                         ((dense_splitk ? 1ull : 0ull) << 26) |
                         ((encode_sparse_w_tier(sparse_w) & 0x1Full) << 27) |
                         (uint64_t(kv_cap) << 32);
    if (auto it = batch_decode_chains_.find(key); it != batch_decode_chains_.end()) {
        return it->second;
    }

    auto* dec_v2      = get_decode_v2(rt_.get());
    auto* opt_idx_dec = get_opt_idx_decode(rt_.get());
    if (!dec_v2 || !dec_v2->active || dec_v2->gdn_conv_scan_bf16 == 0ull ||
        dec_v2->qsa_merge == 0ull || dec_v2->moe_w13_c8 == 0ull || dec_v2->moe_w2_c8 == 0ull ||
        (B * T_slot > 8u && dec_v2->moe_lpt_b64 == 0ull)) {
        throw std::runtime_error("get_or_build_batch_decode_chain: Decode V2 kernels not ready!");
    }

    const auto& mw         = resident_.weights;
    const uint32_t T_total = B * T_slot;
    const std::string rtag = "_R" + std::to_string(R_mme);
    const uint64_t dummy_hbm = any_valid_qsa_base_addr();

    const bool chain_v2_hc  = dec_v2->use_v2_hc_t8 && mme_.has("hc_down_f8" + rtag) && mme_.has("hc_up_f8" + rtag);
    const bool chain_par_f8 = chain_v2_hc && dec_v2->use_v2_par_norm;
    auto layer_hc1_fp8 = [&](int l) -> bool {
        return ((cfg_.use_fp8_hc_down && use_fp8_core_) || chain_par_f8) && mw.layers[size_t(l)].attn_hc.down.has_fp8();
    };

    BatchDecodeChain ch;
    ch.B          = B;
    ch.T_slot     = T_slot;
    ch.R_mme      = R_mme;
    ch.kv_cap     = kv_cap;
    ch.sparse_w   = sparse_w;
    ch.is_spec    = is_spec;
    ch.layer_plan_idx.fill(-1);
    ch.plans.reserve(32);
    ch.ptrs.reserve(56);

    const bool use_hbm_ecb = []() {
        const char* ev = std::getenv("QWEN4_BATCH_HBM_ECB");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();
    const bool v3_gdn_b = dec_v2->use_v3_gdn_batch && dec_v2->all_gdn_conv != 0ull && dec_v2->all_gdn_rec_bf16 != 0ull;
    const bool v3_ple_b = dec_v2->use_v3_ple_batch && dec_v2->all_ple_conv != 0ull;
    const bool use_shared_sparse_core = (sparse_w > 0u) && v3_gdn_b && v3_ple_b;
    ch.uses_shared_sparse_core = use_shared_sparse_core;

    auto build_l0_plan = [&]() -> std::unique_ptr<DirectPlan> {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (!use_hbm_ecb) pl->set_host_code(true);
        SobBook sb;

        const int s_emb = sb.alloc();
        {
            const uint32_t n_parts = (T_total <= 4u) ? 4u : ((T_total <= 12u) ? 2u : 1u);
            const std::array<DirectTpcTensor, 3> ts_emb = {
                t1d(dec_sram_.tok_ids_in, DType::I32,  R_mme),
                t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
            };
            const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
            add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, T_total * n_parts, 24u, -1, s_emb);
        }

        const int s_ple_kv = sb.alloc();
        const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
        (void)append_batch_layer(
            *pl, sb, s_emb, mw, kb_, mme_, opt_idx_dec, dec_v2, dec_sram_, spec_buf_,
            d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
            /*lid=*/0, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk,
            use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
            /*steady_state=*/false,
            /*x_in=*/dec_sram_.x_res_a, /*x_mid_sram=*/dec_sram_.x_res_b, /*x_out=*/l0_out,
            /*next_hc1_norm=*/0ull, /*next_hc1_fp8=*/false,
            /*sig_final=*/s_ple_kv, /*overlap_ple_kv=*/true, s_ple_kv, kv_dtype());

        // Batched 24-TPC PLE decode (zero ECB patching!) or legacy B x 12-TPC fallback
        const auto& pw = mw.layers[PLE_LAYER].ple;
        const uint64_t k_src = is_spec ? spec_buf_.ver_ple_k : dec_sram_.ple_k;
        const uint64_t v_src = is_spec ? spec_buf_.ver_ple_v : dec_sram_.ple_v;
        const int s_ple_done = is_spec ? -1 : sb.alloc();
        if (v3_ple_b) {
            const std::array<DirectTpcTensor, 12> ts_ple = {
                t2d(l0_out,                  DType::BF16, HC_DIM, T_total),
                t2d(k_src,                   DType::BF16, HC_DIM, T_total),
                t2d(v_src,                   DType::BF16, H,      T_total),
                t3d(dec_v2->all_ple_conv,    DType::BF16, HC_DIM, 9u, dec_v2->max_slots),
                t1d(pw.norm_key.addr,        DType::F32,  HC_DIM),
                t1d(pw.norm_query.addr,      DType::F32,  HC_DIM),
                t1d(pw.norm_conv.addr,       DType::F32,  HC_DIM),
                t2d(pw.conv1d.addr,          DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,       DType::BF16, HC_DIM, T_total),
                t3d(spec_buf_.batch_tmp_ple_conv, DType::BF16, HC_DIM, 9u, B),
                t1d(dec_sram_.mtp_pos_slots, DType::I32,  16u),
                t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32, 16u),
            };
            const std::array<uint32_t, 3> srfs_ple = {f32_bits(kEps), T_slot, 0u /*mode=forward*/};
            add_tpc_tr(*pl, sb, dec_v2->v3_ple_batch, ts_ple, srfs_ple, B * 12u, 24u, s_ple_kv, s_ple_done);
            if (!is_spec) {
                const std::array<uint32_t, 3> srfs_cp = {f32_bits(kEps), T_slot, 1u /*mode=copy*/};
                add_tpc_tr(*pl, sb, dec_v2->v3_ple_batch, ts_ple, srfs_cp, B * 9u, 24u, s_ple_done, -1);
            }
        } else {
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint32_t row_off = bi * T_slot;
                const uint64_t tmp_ple = spec_buf_.batch_tmp_ple_conv + uint64_t(bi) * spec_buf_.batch_ple_conv_stride;
                const std::array<DirectTpcTensor, 10> ts_ple = {
                    t2d(l0_out            + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                    t2d(k_src             + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                    t2d(v_src             + uint64_t(row_off) * H      * 2ull, DType::BF16, H,      T_slot),
                    t2d(dummy_hbm,                                             DType::BF16, HC_DIM, 9u),
                    t1d(pw.norm_key.addr,                                      DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,                                    DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,                                     DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,                                        DType::BF16, HC_DIM, 4u),
                    t2d(dec_sram_.x_res_a + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                    t2d(tmp_ple,                                               DType::BF16, HC_DIM, 9u),
                };
                const std::array<int, 10> ple_tags = {-1, -1, -1, btag_ple_conv(bi), -1, -1, -1, -1, -1, -1};
                const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), T_slot};
                add_tpc_tr_tagged(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple,
                                  12u, 12u, (bi == 0u) ? s_ple_kv : -1, s_ple_done, ple_tags, {});
            }
            if (!is_spec) {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint64_t tmp_ple = spec_buf_.batch_tmp_ple_conv + uint64_t(bi) * spec_buf_.batch_ple_conv_stride;
                    const std::array<DirectTpcTensor, 3> ts_cp = {
                        t2d(tmp_ple,           DType::BF16, HC_DIM, 9u),
                        t2d(dummy_hbm,         DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,    1u),
                    };
                    const std::array<int, 3> cp_tags = {-1, btag_ple_conv(bi), -1};
                    const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                    add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp,
                                      9u, 9u, (bi == 0u) ? s_ple_done : -1, -1, cp_tags, {});
                }
            }
        }
        pl->prepare();
        return pl;
    };

    auto build_range_plan = [&](int l_beg, int l_end, bool first_steady, int qsa_phase = 0) -> std::unique_ptr<DirectPlan> {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (!use_hbm_ecb) pl->set_host_code(true);
        SobBook sb;
        int prev_s = -1;
        for (int l = l_beg; l < l_end; ++l) {
            const bool is_last_in_plan = (l + 1 == l_end);
            const bool is_last_layer   = (l == int(NUM_LAYERS) - 1);
            const uint64_t xin  = (l & 1) ? dec_sram_.x_res_a : dec_sram_.x_res_b;
            const uint64_t xmid = (l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
            const uint64_t xout = (is_last_layer && is_spec) ? spec_buf_.ver_final_mh : xmid;

            const uint64_t next_norm = is_last_layer
                ? mw.final_hc.norm.addr
                : mw.layers[size_t(l + 1)].attn_hc.norm.addr;
            const bool next_fp8 = is_last_layer
                ? (chain_par_f8 && dec_v2->final_down_mme != 0ull)
                : layer_hc1_fp8(l + 1);
            const int sig_s = is_last_in_plan ? -1 : sb.alloc();

            prev_s = append_batch_layer(
                *pl, sb, prev_s, mw, kb_, mme_, opt_idx_dec, dec_v2, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
                l, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk,
                use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                /*steady_state=*/(l == l_beg) ? first_steady : true,
                xin, xmid, xout, next_norm, next_fp8, sig_s,
                /*overlap_ple_kv=*/false, -1, kv_dtype(), 0ull, qsa_phase);
        }
        pl->prepare();
        return pl;
    };

    auto emit_range = [&](int l_beg, int l_end, bool first_steady) {
        auto pl = build_range_plan(l_beg, l_end, first_steady, 0);
        const int plan_idx = int(ch.plans.size());
        for (int l = l_beg; l < l_end; ++l) ch.layer_plan_idx[size_t(l)] = plan_idx;
        ch.ptrs.push_back(pl.get());
        ch.plans.push_back(std::move(pl));
    };

    // Shared V7 QSA union chunk helper: compiles ONCE per `(B, T_slot, k_tiles)` across ALL sparse_w/kv_cap/is_spec!
    auto append_shared_v7_union = [&](std::vector<DirectPlan*>& dst_ptrs, int l, uint32_t sw) {
        const V7QsaUnionSram us = V7QsaUnionSram::make(dec_sram_, B, T_slot, sw, *dec_v2);
        const uint32_t ukey = ((B & 0xFFu) << 16) | ((T_slot & 0xFFu) << 8) | (us.k_tiles & 0xFFu);
        auto& uptr = dec_v2->v7_qsa_union_chunks[ukey];
        if (!uptr) {
            uptr = std::make_unique<DecodeV2Bank::V7UnionChunkSet>();
            for (int blk = 0; blk < 10; ++blk) {
                append_v7_qsa_union_chunk_plans(
                    (*uptr)[size_t(blk)], nullptr, *rt_, mw, mme_, *dec_v2, dec_sram_,
                    blk * 4 + 3, B, T_slot, sw, use_fp8_core_, cfg_.use_fp8_out_fused, use_hbm_ecb);
            }
        }
        for (const auto& p : (*uptr)[size_t(full_attn_idx(l))]) dst_ptrs.push_back(p.get());
    };

    if (sparse_w == 0u) {
        auto p0 = build_l0_plan();
        ch.layer_plan_idx[0] = int(ch.plans.size());
        ch.ptrs.push_back(p0.get());
        ch.plans.push_back(std::move(p0));
        for (int l = 1; l < int(NUM_LAYERS); l += 2) {
            const int l_end = std::min(l + 2, int(NUM_LAYERS));
            emit_range(l, l_end, /*first_steady=*/(l > 1));
        }
    } else if (use_shared_sparse_core) {
        // Share Plan 0 (L0+PLE), 19 GDN plans, and 10 V7 QSA Phase-2 plans across ALL sparse_w & kv_cap!
        const bool use_v7_union = can_use_v7_qsa_union_batch(dec_v2, mme_, kv_dtype(), B, T_slot, sparse_w);
        const uint64_t bcore_key = (uint64_t(B) & 0xFFull) |
                                   ((uint64_t(T_slot) & 0xFFull) << 8) |
                                   ((uint64_t(R_mme) & 0xFFull) << 16) |
                                   ((is_spec ? 1ull : 0ull) << 24);
        auto& bc_ptr = dec_v2->batch_sparse_cores[bcore_key];
        if (!bc_ptr) {
            auto bc = std::make_unique<DecodeV2Bank::BatchSparseCore>();
            bc->plan_l0 = build_l0_plan();
            bc->gdn_plans.reserve(19u);
            bc->gdn_plans.push_back(build_range_plan(1, 3, /*first_steady=*/false, 0));
            for (int blk = 1; blk < 10; ++blk) {
                const int lb = blk * 4;
                bc->gdn_plans.push_back(build_range_plan(lb,     lb + 2, /*first_steady=*/true, 0));
                bc->gdn_plans.push_back(build_range_plan(lb + 2, lb + 3, /*first_steady=*/true, 0));
            }
            bc_ptr = std::move(bc);
        }
        auto& bc = *bc_ptr;
        if (use_v7_union && !bc.qsa_p2_plans[0]) {
            for (int blk = 0; blk < 10; ++blk) {
                const int l_qsa = blk * 4 + 3;
                bc.qsa_p2_plans[size_t(blk)] = build_range_plan(l_qsa, l_qsa + 1, /*first_steady=*/true, /*qsa_phase=*/2);
            }
        }
        auto emit_shared_qsa = [&](int blk) {
            const int l = blk * 4 + 3;
            if (!use_v7_union) {
                auto pl = build_range_plan(l, l + 1, /*first_steady=*/true, 0);
                if (!pl->is_host_code()) pl->pin_shadow();
                ch.layer_plan_idx[size_t(l)] = int(ch.plans.size());
                ch.ptrs.push_back(pl.get());
                ch.plans.push_back(std::move(pl));
                return;
            }
            auto p1 = build_range_plan(l, l + 1, /*first_steady=*/true, /*qsa_phase=*/1);
            if (!p1->is_host_code()) p1->pin_shadow();
            ch.layer_plan_idx[size_t(l)] = int(ch.plans.size());
            ch.ptrs.push_back(p1.get());
            ch.plans.push_back(std::move(p1));
            append_shared_v7_union(ch.ptrs, l, sparse_w);
            ch.ptrs.push_back(bc.qsa_p2_plans[size_t(blk)].get());
        };
        ch.ptrs.push_back(bc.plan_l0.get());
        ch.ptrs.push_back(bc.gdn_plans[0].get());
        emit_shared_qsa(0);
        for (int blk = 1; blk < 10; ++blk) {
            ch.ptrs.push_back(bc.gdn_plans[size_t(2 * blk - 1)].get());
            ch.ptrs.push_back(bc.gdn_plans[size_t(2 * blk)].get());
            emit_shared_qsa(blk);
        }
    } else {
        auto p0 = build_l0_plan();
        ch.layer_plan_idx[0] = int(ch.plans.size());
        ch.ptrs.push_back(p0.get());
        ch.plans.push_back(std::move(p0));
        const bool use_v7_union = can_use_v7_qsa_union_batch(dec_v2, mme_, kv_dtype(), B, T_slot, sparse_w);
        auto emit_qsa_layer = [&](int l, bool first_steady) {
            if (!use_v7_union) {
                emit_range(l, l + 1, first_steady);
                return;
            }
            auto p1 = build_range_plan(l, l + 1, first_steady, /*qsa_phase=*/1);
            ch.layer_plan_idx[size_t(l)] = int(ch.plans.size());
            ch.ptrs.push_back(p1.get());
            ch.plans.push_back(std::move(p1));
            append_v7_qsa_union_chunk_plans(
                ch.plans, &ch.ptrs, *rt_, mw, mme_, *dec_v2, dec_sram_,
                l, B, T_slot, sparse_w, use_fp8_core_, cfg_.use_fp8_out_fused, use_hbm_ecb);
            auto p2 = build_range_plan(l, l + 1, true, /*qsa_phase=*/2);
            ch.ptrs.push_back(p2.get());
            ch.plans.push_back(std::move(p2));
        };
        emit_range(1, 3, /*first_steady=*/false);
        emit_qsa_layer(3, /*first_steady=*/true);
        for (int blk = 1; blk < 10; ++blk) {
            const int lb = blk * 4;
            emit_range(lb,     lb + 2, /*first_steady=*/true);
            emit_range(lb + 2, lb + 3, /*first_steady=*/true);
            emit_qsa_layer(lb + 3, /*first_steady=*/true);
        }
    }

    auto [ins, ok] = batch_decode_chains_.emplace(key, std::move(ch));
    return ins->second;
}

void Qwen4ModelEngine::decode_batch_step(std::span<const BatchDecodeSlotReq> reqs,
                                         std::vector<StepResult>& outs) {
    const size_t B_sz = reqs.size();
    outs.resize(B_sz);
    if (B_sz == 0) return;

    auto fallback_serial = [&]() {
        for (size_t i = 0; i < B_sz; ++i) {
            const auto& r = reqs[i];
            if (r.use_topk64 && has_gpu_topk64()) {
                decode_verify_step_topk64(r.slot_id, r.tokens, r.T, r.commit_all, r.capture_dflash_taps, r.sp, &outs[i]);
            } else {
                decode_verify_step(r.slot_id, r.tokens, r.T, r.commit_all, r.capture_dflash_taps, &outs[i],
                                   /*return_logits=*/false, nullptr);
            }
        }
    };

    const auto* dv2_entry = get_decode_v2(rt_.get());
    const bool allow_v8_b1 = (B_sz == 1u && dv2_entry != nullptr && dv2_entry->active &&
                              ((dv2_entry->use_v8_all_mme_moe && uint32_t(reqs[0].T) >= dv2_entry->v8_min_T) ||
                               (dv2_entry->use_v8_c1_hyb && uint32_t(reqs[0].T) >= dv2_entry->v8_c1_hyb_min_T)) &&
                              uint32_t(reqs[0].T) <= 8u &&
                              dv2_entry->use_v3_gdn_batch && dv2_entry->use_v3_ple_batch && use_fp8_core_);
    if ((B_sz == 1 && !allow_v8_b1) || B_sz > SpecRollbackBuffers::kMaxBatchLanes || !fast_decode_6c_active_ || !gdn_bf16_active_) {
        fallback_serial();
        return;
    }

    const uint32_t B          = uint32_t(B_sz);
    const uint32_t T_slot     = uint32_t(reqs[0].T);
    const bool commit_all     = reqs[0].commit_all;
    const bool use_topk64     = reqs[0].use_topk64 && has_gpu_topk64();
    if ((T_slot != 1u && T_slot != 2u && T_slot != 4u && T_slot != 6u && T_slot != 8u) ||
        (B * T_slot > SpecRollbackBuffers::kMaxSpecT)) {
        fallback_serial();
        return;
    }
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    ensure_sram_pins_valid(get_decode_v2(rt_.get()), slots_, gdn_bf16_active_);

    validate_slot(reqs[0].slot_id);
    const uint32_t kv_cap = slots_[size_t(reqs[0].slot_id)].kv_cap;
    uint32_t max_pos_all  = 0u;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r = reqs[bi];
        validate_slot(r.slot_id);
        const auto& st = slots_[size_t(r.slot_id)];
        if (uint32_t(r.T) != T_slot || r.commit_all != commit_all || (r.use_topk64 && has_gpu_topk64()) != use_topk64 ||
            st.kv_cap != kv_cap || st.kv_cap == 0u) {
            fallback_serial();
            return;
        }
        if (st.has_pending_spec) {
            throw std::logic_error("decode_batch_step called while slot " + std::to_string(r.slot_id) +
                                   " has an uncommitted speculative step!");
        }
        if (st.pos + T_slot > st.kv_cap) {
            throw std::runtime_error("decode_batch_step: KV capacity exceeded on slot " + std::to_string(r.slot_id));
        }
        for (uint32_t pj = 0u; pj < bi; ++pj) {
            if (reqs[pj].slot_id == r.slot_id) {
                throw std::invalid_argument("decode_batch_step: duplicate slot_id=" + std::to_string(r.slot_id));
            }
        }
        max_pos_all = std::max(max_pos_all, st.pos + T_slot - 1u);
    }

    // Select sparse indexer window across all lanes (W=2048/4096/8192/16384/32768; merging 1024->2048 saves a whole tier!)
    const uint32_t n_vis_max = (max_pos_all + 1u) / QSA_IDX_RATIO;
    uint32_t sparse_w = 0u;
    if (n_vis_max > QSA_IDX_BLOCKS) {
        if (n_vis_max <= 2048u)       sparse_w = 2048u;
        else if (n_vis_max <= 4096u)  sparse_w = 4096u;
        else if (n_vis_max <= 8192u)  sparse_w = 8192u;
        else if (n_vis_max <= 16384u) sparse_w = 16384u;
        else if (n_vis_max <= 32768u && B <= 8u) sparse_w = 32768u;
        else {
            fallback_serial();
            return;
        }
    }
    if (sparse_w > 0u) {
        const uint32_t comp_alloc = slots_[size_t(reqs[0].slot_id)].comp_cap_alloc;
        if (sparse_w > comp_alloc) {
            fallback_serial();
            return;
        }
    }

    const double t0 = now_us();
    const uint32_t T_total = B * T_slot;
    const uint32_t R_mme   = batch_mme_bucket(T_total);
    auto* dec_v2_cur = get_decode_v2(rt_.get());

    // 1. Ensure BF16 GDN mirror is synced for every slot in the batch
    for (uint32_t bi = 0u; bi < B; ++bi) {
        auto& st = slots_[size_t(reqs[bi].slot_id)];
        if (st.gdn_bf16_synced_pos != st.pos) {
            sync_gdn_f32_to_bf16(st);
        }
    }

    // 2. Host-RAM PLE gather across all B lanes + snapshot speculative state if !commit_all
    const double t_ple0 = now_us();
    std::array<int32_t, 64> pad_toks{};
    std::array<int32_t, 64> pad_pos{};
    std::array<int32_t, 16> slot_ids_arr{};
    std::array<int64_t, 64 * kPleNumHeads> all_ple_ids{};
    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r  = reqs[bi];
        auto&       st = slots_[size_t(r.slot_id)];
        slot_ids_arr[bi] = r.slot_id;
        if (!commit_all) {
            st.ple_ctx.snapshot();
            st.pending_tokens.assign(r.tokens, r.tokens + T_slot);
            st.pending_T        = T_slot;
            st.has_pending_spec = true;
            if (bi == 0u) {
                if (auto* dv2_t = get_decode_v2(rt_.get()); dv2_t) {
                    dv2_t->last_verify_captured_dflash_taps = r.capture_dflash_taps;
                }
            } else if (r.capture_dflash_taps) {
                if (auto* dv2_t = get_decode_v2(rt_.get()); dv2_t) {
                    dv2_t->last_verify_captured_dflash_taps = true;
                }
            }
        }
        const uint32_t row_off = bi * T_slot;
        ple_host_->compute_ngram_ids(r.tokens, int(T_slot), st.ple_ctx.ctx.data(),
                                     all_ple_ids.data() + size_t(row_off) * kPleNumHeads,
                                     st.ple_ctx.ctx.data());
        for (uint32_t t = 0u; t < T_slot; ++t) {
            pad_toks[row_off + t] = r.tokens[t];
            pad_pos[row_off + t]  = int32_t(st.pos + t);
        }
    }
    static const int kPleBatchThreads = []() {
        const char* ev = std::getenv("QWEN4_PLE_BATCH_THREADS");
        return (ev && ev[0]) ? std::atoi(ev) : 1;  // 1T avoids ~640 us thread-pool wakeup overhead for T<=64!
    }();
    if (R_mme > T_total) {
        for (uint32_t i = T_total; i < R_mme; ++i) {
            pad_toks[i] = pad_toks[T_total - 1u];
            pad_pos[i]  = -1;
        }
    }
    const bool v3_gdn_on = (dec_v2_cur != nullptr && dec_v2_cur->use_v3_gdn_batch &&
                            dec_v2_cur->all_gdn_conv != 0ull && dec_v2_cur->all_gdn_rec_bf16 != 0ull);
    const bool v3_ple_on = (dec_v2_cur != nullptr && dec_v2_cur->use_v3_ple_batch &&
                            dec_v2_cur->all_ple_conv != 0ull);
    const bool dense_splitk = (sparse_w > 0u) || (T_slot == 1u && max_pos_all >= 96u);
    const std::string rtag  = "_R" + std::to_string(R_mme);
    const bool chain_v2_hc  = (dec_v2_cur != nullptr && dec_v2_cur->active && dec_v2_cur->use_v2_hc_t8 &&
                               mme_.has("hc_down_f8" + rtag) && mme_.has("hc_up_f8" + rtag));
    const bool chain_par_f8 = chain_v2_hc && dec_v2_cur->use_v2_par_norm && (dec_v2_cur->final_down_mme != 0ull);
    const bool want_v8_all_mme = (dec_v2_cur != nullptr) &&
                                 (dec_v2_cur->use_v8_all_mme_moe ||
                                  (dec_v2_cur->v8_all_mme_auto && commit_all && T_total == 16u));
    const bool use_v8_all_mme = (dec_v2_cur != nullptr && want_v8_all_mme &&
                                 dec_v2_cur->pcie_va != 0ull && dec_v2_cur->pcie_raw != nullptr &&
                                 v3_gdn_on && v3_ple_on &&
                                 T_total >= dec_v2_cur->v8_min_T && T_total <= 64u &&
                                 chain_par_f8 && use_fp8_core_);
    const bool canonical_hyb_T = (T_total == 8u || T_total == 16u || T_total == 24u ||
                                  T_total == 32u || T_total == 48u || T_total == 64u);
    const bool use_hybrid   = use_v8_all_mme ||
                              (dec_v2_cur != nullptr && dec_v2_cur->use_v3_hybrid_moe &&
                               dec_v2_cur->pcie_va != 0ull && dec_v2_cur->pcie_raw != nullptr &&
                               canonical_hyb_T &&
                               (T_total >= dec_v2_cur->v3_hybrid_min_T ||
                                (B == 1u && dec_v2_cur->use_v8_c1_hyb && T_slot >= dec_v2_cur->v8_c1_hyb_min_T)) &&
                               T_total <= 64u &&
                               chain_par_f8 && use_fp8_core_ &&
                               mme_.has("moe_w13_f8_m8") && mme_.has("moe_w13_f8_m16") && mme_.has("moe_w13_f8_m32") &&
                               mme_.has("moe_w2_f8_m8")  && mme_.has("moe_w2_f8_m16")  && mme_.has("moe_w2_f8_m32"));
    const int prof_lvl = []() {
        const char* ev = std::getenv("QWEN4_BATCH_PROF");
        return (ev && ev[0]) ? std::atoi(ev) : 0;
    }();
    const bool use_l0_hyb = use_hybrid && !use_v8_all_mme && dec_v2_cur->use_v8_l0_hybrid &&
                            v3_gdn_on && v3_ple_on && dec_v2_cur->use_v4_async_hybrid &&
                            (dec_v2_cur->v4_moe_route_pcie != 0ull);
    const bool defer_ple_to_l0 = use_l0_hyb && (prof_lvl < 3);
    if (!defer_ple_to_l0) {
        ple_host_->gather_from_ids_bf16(all_ple_ids.data(), int(T_total), h_ple_scratch_.data(), kPleBatchThreads);
        if (R_mme > T_total) {
            std::memset(h_ple_scratch_.data() + size_t(T_total) * H, 0, size_t(R_mme - T_total) * H * 2ull);
        }
    }
    const double ple_us = now_us() - t_ple0;

    const double t_up0 = now_us();
    const bool v3_tk64_on = use_topk64 && (dec_v2_cur != nullptr && dec_v2_cur->use_v3_topk64_batch &&
                                           dec_v2_cur->v3_topk64_batch != 0ull &&
                                           dec_v2_cur->all_topk64_pen_bitset != 0ull &&
                                           dec_v2_cur->batch_topk64_out != 0ull);

    // 3. Single batched upload of tok_ids, positions, slot_ids, e_ple, tk_meta, step_epoch, AND dirty penalty bitsets!
    uint32_t v4_step_ep = 0u;
    if (dec_v2_cur != nullptr && dec_v2_cur->use_v4_async_hybrid) {
        v4_step_ep = (++dec_v2_cur->v4_step_epoch) & 0x3FFFFu;
        if (v4_step_ep == 0u) { v4_step_ep = 1u; dec_v2_cur->v4_step_epoch = 1u; }
    }
    std::array<uint32_t, 64> tk_meta_arr{};
    std::array<int32_t, 32>  lane_kv_meta_arr{};
    std::array<int32_t, 64>  v7_lane_kv_meta_arr{};
    const bool upload_kv_meta = (dec_v2_cur != nullptr && dec_v2_cur->use_v6_qsa_pre_batch &&
                                 fp8_kv_active_ && dynamic_kv_pool_ &&
                                 dec_v2_cur->kv_buddy_arena_addr != 0ull);
    const bool upload_v7_kv_meta = (dec_v2_cur != nullptr && dec_v2_cur->use_v7_qsa_union_batch &&
                                    fp8_kv_active_ && sparse_w > 0u &&
                                    dec_v2_cur->v7_kv_arena_addr != 0ull);
    if (upload_kv_meta) {
        const uint64_t arena0 = dec_v2_cur->kv_buddy_arena_addr;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto& st = slots_[size_t(reqs[bi].slot_id)];
            lane_kv_meta_arr[bi * 2u + 0u] = int32_t((st.qsa_k[0] - arena0) >> 8);
            lane_kv_meta_arr[bi * 2u + 1u] = int32_t(st.kv_cap);
        }
    }
    if (upload_v7_kv_meta) {
        const uint64_t arena0 = dec_v2_cur->v7_kv_arena_addr;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto& st = slots_[size_t(reqs[bi].slot_id)];
            v7_lane_kv_meta_arr[bi * 4u + 0u] = int32_t((st.qsa_k[0] - arena0) >> 8);
            v7_lane_kv_meta_arr[bi * 4u + 1u] = int32_t(st.kv_cap);
            v7_lane_kv_meta_arr[bi * 4u + 2u] = int32_t((st.qsa_k[1] - st.qsa_k[0]) >> 8);
            v7_lane_kv_meta_arr[bi * 4u + 3u] = int32_t((st.qsa_v[0] - st.qsa_k[0]) >> 8);
        }
    }
    const bool use_v8_lazy_step = !commit_all && (B >= 1u) &&
                                  (dec_v2_cur != nullptr && dec_v2_cur->use_v8_lazy_gdn &&
                                   dec_v2_cur->gdn_log_pool != 0ull &&
                                   dec_v2_cur->v8_gdn_batch_wy_lazy != 0ull &&
                                   use_fp8_core_ && (dec_v2_cur->v2_fp8_out_mode >= 1));
    if (B == 1u && dec_v2_cur != nullptr) {
        dec_v2_cur->last_c1_used_v8_lazy = use_v8_lazy_step;
    }
    if (!use_v8_lazy_step && dec_v2_cur != nullptr && dec_v2_cur->use_v8_lazy_gdn) {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            flush_pending_lazy_gdn_slot(dec_v2_cur, reqs[bi].slot_id);
        }
    }
    std::array<int32_t, 16> lazy_meta_arr{};
    if (use_v8_lazy_step) {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const size_t sid = size_t(reqs[bi].slot_id);
            lazy_meta_arr[bi] = (int32_t(dec_v2_cur->lazy_log_cur[sid] & 1u) << 8) |
                                int32_t(dec_v2_cur->lazy_pending_a[sid]);
        }
    }
    {
        std::vector<DirectRuntime::UploadSpan> ups;
        ups.reserve(14u + size_t(B) * 8u);
        ups.push_back({pad_toks.data(),       dec_sram_.tok_ids_in,    uint64_t(R_mme) * 4ull});
        ups.push_back({pad_pos.data(),        dec_sram_.positions,     uint64_t(R_mme) * 4ull});
        ups.push_back({slot_ids_arr.data(),   dec_sram_.mtp_pos_slots, 64ull});
        if (!defer_ple_to_l0) {
            ups.push_back({h_ple_scratch_.data(), dec_sram_.e_ple,         uint64_t(R_mme) * H * 2ull});
        }
        if (use_v8_lazy_step) {
            ups.push_back({lazy_meta_arr.data(), dec_sram_.mtp_pos_slots + 1408ull, 64ull});
        }
        if (upload_kv_meta) {
            ups.push_back({lane_kv_meta_arr.data(), dec_sram_.mtp_pos_slots + 1024ull, 128ull});
        }
        if (upload_v7_kv_meta) {
            ups.push_back({v7_lane_kv_meta_arr.data(), dec_sram_.mtp_pos_slots + 1152ull, 256ull});
        }
        if (v4_step_ep != 0u) {
            ups.push_back({&v4_step_ep, dec_sram_.mtp_pos_slots + 768ull, 4ull});
        }
        if (use_topk64) {
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& r = reqs[bi];
                const bool has_pen = (r.sp.presence_penalty != 0.0f) || (r.sp.repetition_penalty != 1.0f);
                const float inv_rep = (r.sp.repetition_penalty != 0.0f) ? (1.0f / r.sp.repetition_penalty) : 1.0f;
                tk_meta_arr[bi * 4u + 0u] = has_pen ? kGpuTopK64PenEnable : 0u;
                tk_meta_arr[bi * 4u + 1u] = f32_bits(r.sp.presence_penalty);
                tk_meta_arr[bi * 4u + 2u] = f32_bits(r.sp.repetition_penalty);
                tk_meta_arr[bi * 4u + 3u] = f32_bits(inv_rep);
                if (has_pen && dec_v2_cur != nullptr && size_t(r.slot_id) < dec_v2_cur->pen_shadows.size()) {
                    const auto& st = slots_[size_t(r.slot_id)];
                    auto& sh = dec_v2_cur->pen_shadows[size_t(r.slot_id)];
                    if (sh.full_dirty || sh.dirty_words.size() > 16u) {
                        ups.push_back({st.topk64_presence.data(), st.topk64_pen_bitset, kGpuTopK64BitsetBytes});
                        sh.dirty_words.clear();
                        sh.full_dirty = false;
                    } else if (!sh.dirty_words.empty()) {
                        const uint32_t* wptr = st.topk64_presence.data();
                        for (uint32_t w : sh.dirty_words) {
                            ups.push_back({&wptr[w], st.topk64_pen_bitset + uint64_t(w) * 4ull, 4ull});
                        }
                        sh.dirty_words.clear();
                    }
                }
            }
            if (v3_tk64_on) {
                ups.push_back({tk_meta_arr.data(), dec_sram_.mtp_pos_slots + 512ull, 256ull});
            }
        }
        rt_->upload_batch_sync(ups);
    }
    const double t_up1 = now_us();
    const double t_tk1 = t_up1;
    double t_pat1 = t_tk1;
    double t_run1 = t_tk1;

    if (use_hybrid) {
        const bool is_spec = !commit_all;
        const bool dense_splitk_eff = (T_slot == 1u) ? dense_splitk : (sparse_w > 0u);
        const bool share_core = v3_gdn_on && v3_ple_on;
        const auto& mw = resident_.weights;
        auto* opt_idx_dec = get_opt_idx_decode(rt_.get());
        const uint64_t dummy_hbm = any_valid_qsa_base_addr();
        const bool use_hbm_ecb = true;

        auto build_plan_l0 = [&]() -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const int s_emb = sb.alloc();
            {
                const uint32_t n_parts = (T_total <= 4u) ? 4u : ((T_total <= 12u) ? 2u : 1u);
                const std::array<DirectTpcTensor, 3> ts_emb = {
                    t1d(dec_sram_.tok_ids_in, DType::I32,  R_mme),
                    t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                    t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                };
                const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
                add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, T_total * n_parts, 24u, -1, s_emb);
            }
            const int s_ple_kv = sb.alloc();
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            (void)append_batch_layer(
                *pl, sb, s_emb, mw, kb_, mme_, opt_idx_dec, dec_v2_cur, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
                0, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk_eff,
                use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                false, dec_sram_.x_res_a, dec_sram_.x_res_b, l0_out,
                0ull, false, s_ple_kv, true, s_ple_kv, kv_dtype(), 0ull);
            const auto& pw = mw.layers[PLE_LAYER].ple;
            const uint64_t k_src = is_spec ? spec_buf_.ver_ple_k : dec_sram_.ple_k;
            const uint64_t v_src = is_spec ? spec_buf_.ver_ple_v : dec_sram_.ple_v;
            const int s_ple_done = is_spec ? -1 : sb.alloc();
            if (v3_ple_on) {
                const std::array<DirectTpcTensor, 12> ts_ple = {
                    t2d(l0_out,                       DType::BF16, HC_DIM, T_total),
                    t2d(k_src,                        DType::BF16, HC_DIM, T_total),
                    t2d(v_src,                        DType::BF16, H,      T_total),
                    t3d(dec_v2_cur->all_ple_conv,     DType::BF16, HC_DIM, 9u, dec_v2_cur->max_slots),
                    t1d(pw.norm_key.addr,             DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,           DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,            DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,               DType::BF16, HC_DIM, 4u),
                    t2d(dec_sram_.x_res_a,            DType::BF16, HC_DIM, T_total),
                    t3d(spec_buf_.batch_tmp_ple_conv, DType::BF16, HC_DIM, 9u, B),
                    t1d(dec_sram_.mtp_pos_slots,      DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32, 16u),
                };
                const std::array<uint32_t, 3> srfs_ple = {f32_bits(kEps), T_slot, 0u};
                add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_ple, B * 12u, 24u, s_ple_kv, s_ple_done);
                if (!is_spec) {
                    const std::array<uint32_t, 3> srfs_cp = {f32_bits(kEps), T_slot, 1u};
                    add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_cp, B * 9u, 24u, s_ple_done, -1);
                }
            } else {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint32_t row_off = bi * T_slot;
                    const uint64_t tmp_ple = spec_buf_.batch_tmp_ple_conv + uint64_t(bi) * spec_buf_.batch_ple_conv_stride;
                    const std::array<DirectTpcTensor, 10> ts_ple = {
                        t2d(l0_out            + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                        t2d(k_src             + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                        t2d(v_src             + uint64_t(row_off) * H      * 2ull, DType::BF16, H,      T_slot),
                        t2d(dummy_hbm,                                             DType::BF16, HC_DIM, 9u),
                        t1d(pw.norm_key.addr,                                      DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,                                    DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,                                     DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,                                        DType::BF16, HC_DIM, 4u),
                        t2d(dec_sram_.x_res_a + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, T_slot),
                        t2d(tmp_ple,                                               DType::BF16, HC_DIM, 9u),
                    };
                    const std::array<int, 10> ple_tags = {-1, -1, -1, btag_ple_conv(bi), -1, -1, -1, -1, -1, -1};
                    const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), T_slot};
                    add_tpc_tr_tagged(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple,
                                      12u, 12u, (bi == 0u) ? s_ple_kv : -1, s_ple_done, ple_tags, {});
                }
                if (!is_spec) {
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint64_t tmp_ple = spec_buf_.batch_tmp_ple_conv + uint64_t(bi) * spec_buf_.batch_ple_conv_stride;
                        const std::array<DirectTpcTensor, 3> ts_cp = {
                            t2d(tmp_ple, DType::BF16, HC_DIM, 9u), t2d(dummy_hbm, DType::BF16, HC_DIM, 9u),
                            t2d(dec_sram_.dummy_s, DType::F32, 64u, 1u),
                        };
                        const std::array<int, 3> cp_tags = {-1, btag_ple_conv(bi), -1};
                        const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                        add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp,
                                          9u, 9u, (bi == 0u) ? s_ple_done : -1, -1, cp_tags, {});
                    }
                }
            }
            pl->prepare();
            if (!v3_ple_on || !v3_gdn_on) pl->pin_shadow();
            return pl;
        };

        const bool use_v7_union_hyb = can_use_v7_qsa_union_batch(dec_v2_cur, mme_, kv_dtype(), B, T_slot, sparse_w);
        uint32_t qsa_mme_tiles = 0u;
        if (!use_v7_union_hyb && dec_v2_cur != nullptr && dec_v2_cur->use_v8_qsa_mme &&
            sparse_w == 0u && !dense_splitk_eff && fp8_kv_active_ && dynamic_kv_pool_ &&
            dec_v2_cur->kv_buddy_arena_addr != 0ull && dec_v2_cur->kv_buddy_arena_rows > 0u &&
            (T_slot == 2u || T_slot == 4u || T_slot == 6u || T_slot == 8u) && max_pos_all < 2048u) {
            uint32_t n_chunks = 0u;
            for (uint32_t rem = B; rem > 0u; ) {
                const uint32_t bc = (rem >= 8u) ? 8u : ((rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u));
                rem -= bc;
                ++n_chunks;
            }
            const uint32_t nt_raw = (max_pos_all + 256u) / 256u;
            const uint32_t nt = (nt_raw <= 2u) ? nt_raw : ((nt_raw <= 4u) ? 4u : 8u);
            if (n_chunks * nt <= 8u) qsa_mme_tiles = nt;
        }
        auto build_pre_layer = [&](int l, int qsa_phase = 0) -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const uint64_t xin  = (l & 1) ? dec_sram_.x_res_a : dec_sram_.x_res_b;
            const uint64_t xmid = (l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
            (void)append_batch_layer(
                *pl, sb, -1, mw, kb_, mme_, opt_idx_dec, dec_v2_cur, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
                l, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk_eff,
                use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                /*steady_state=*/(l > 1), xin, xmid, xmid, 0ull, false, -1,
                false, -1, kv_dtype(), dec_v2_cur->pcie_va, qsa_phase, qsa_mme_tiles);
            pl->prepare();
            if ((is_full_attn_layer(l) && qsa_phase != 2 && qsa_mme_tiles == 0u) || !v3_gdn_on) pl->pin_shadow();
            return pl;
        };

        auto build_plan_l0_v8_pre = [&]() -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const int s_emb = sb.alloc();
            {
                const uint32_t n_parts = (T_total <= 4u) ? 4u : ((T_total <= 12u) ? 2u : 1u);
                const std::array<DirectTpcTensor, 3> ts_emb = {
                    t1d(dec_sram_.tok_ids_in, DType::I32,  R_mme),
                    t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                    t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                };
                const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
                add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, T_total * n_parts, 24u, -1, s_emb);
            }
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            (void)append_batch_layer(
                *pl, sb, s_emb, mw, kb_, mme_, opt_idx_dec, dec_v2_cur, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
                0, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk_eff,
                use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                false, dec_sram_.x_res_a, dec_sram_.x_res_b, l0_out,
                0ull, false, -1, /*overlap_ple_kv=*/true, -1, kv_dtype(), dec_v2_cur->pcie_va);
            pl->prepare();
            return pl;
        };

        auto build_plan_l0_v8_fin = [&]() -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const float hcd_inv_s = dec_v2_cur->v2_hcd_inv_s;
            const float hcd_q_sc  = 1.0f / hcd_inv_s;
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            const uint64_t sram_ts0 = dec_sram_.rec_mid + DecodeV2Bank::kV8SramCtrlBaseOff + DecodeV2Bank::kV8CtrlTslotsOff;
            const int s_l0_comb = sb.alloc();
            {
                const std::array<DirectTpcTensor, 13> ts = {
                    t2d(dec_sram_.sample_bf16,           DType::BF16, H,        DecodeV2Bank::kV8MaxDnRows),
                    t2d(sram_ts0,                        DType::I32,  MOE_TOPK, T_total),
                    t2d(dec_sram_.topk_wts,              DType::F32,  MOE_TOPK, T_total),
                    t2d(dec_sram_.rec_mid,               DType::F32,  64u,      DecodeV2Bank::kV8MaxDnRows),
                    t2d(mw.layers[0].moe.w2_s.addr,      DType::F32,  H,        MOE_E),
                    t2d(dec_sram_.sh_out,                DType::BF16, H,        R_mme),
                    t2d(dec_sram_.x_res_b,               DType::BF16, HC_DIM,   R_mme),
                    t2d(dec_sram_.alpha,                 DType::F32,  64u,      R_mme),
                    t1d(mw.layers[1].attn_hc.norm.addr,  DType::F32,  HC_DIM),
                    t2d(l0_out,                          DType::BF16, HC_DIM,   R_mme),
                    t2d(dec_sram_.x_norm,                DType::BF16, HC_DIM,   R_mme),
                    t2d(dec_sram_.x_norm_f8,             DType::F8,   HC_DIM,   R_mme),
                    t2d(dec_sram_.x_norm_s,              DType::F32,  64u,      R_mme),
                };
                // flags = 1u (has_shared=1, do_next_norm=0 -> Layer 1 runs hc1_norm after PLE!)
                const std::array<uint32_t, 4> srfs = {f32_bits(kEps), 1u, f32_bits(hcd_inv_s), f32_bits(hcd_q_sc)};
                add_tpc_tr(*pl, sb, dec_v2_cur->v8_moe_comb_norm_tok, ts, srfs, T_total, 24u, -1, s_l0_comb);
            }
            const auto& pw = mw.layers[PLE_LAYER].ple;
            const uint64_t k_src = is_spec ? spec_buf_.ver_ple_k : dec_sram_.ple_k;
            const uint64_t v_src = is_spec ? spec_buf_.ver_ple_v : dec_sram_.ple_v;
            const int s_ple_done = is_spec ? -1 : sb.alloc();
            const std::array<DirectTpcTensor, 12> ts_ple = {
                t2d(l0_out,                           DType::BF16, HC_DIM, T_total),
                t2d(k_src,                            DType::BF16, HC_DIM, T_total),
                t2d(v_src,                            DType::BF16, H,      T_total),
                t3d(dec_v2_cur->all_ple_conv,         DType::BF16, HC_DIM, 9u, dec_v2_cur->max_slots),
                t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,                DType::BF16, HC_DIM, T_total),
                t3d(spec_buf_.batch_tmp_ple_conv,     DType::BF16, HC_DIM, 9u, B),
                t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
            };
            const std::array<uint32_t, 3> srfs_ple = {f32_bits(kEps), T_slot, 0u};
            add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_ple, B * 12u, 24u, s_l0_comb, s_ple_done);
            if (!is_spec) {
                const std::array<uint32_t, 3> srfs_cp = {f32_bits(kEps), T_slot, 1u};
                add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_cp, B * 9u, 24u, s_ple_done, -1);
            }
            pl->prepare();
            return pl;
        };

        auto build_plan_l0_hyb_pre = [&]() -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const int s_emb = sb.alloc();
            {
                const uint32_t n_parts = (T_total <= 4u) ? 4u : ((T_total <= 12u) ? 2u : 1u);
                const std::array<DirectTpcTensor, 3> ts_emb = {
                    t1d(dec_sram_.tok_ids_in, DType::I32,  R_mme),
                    t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                    t2d(dec_sram_.x_res_a,    DType::BF16, HC_DIM, R_mme),
                };
                const std::array<uint32_t, 2> srf_emb = {1u, n_parts};
                add_tpc_tr(*pl, sb, kb_.hc_embed_init, ts_emb, srf_emb, T_total * n_parts, 24u, -1, s_emb);
            }
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            // overlap_ple_kv = false -> NEVER reads dec_sram_.e_ple so CPU PLE gather+PDMA overlaps 100% behind L0!
            (void)append_batch_layer(
                *pl, sb, s_emb, mw, kb_, mme_, opt_idx_dec, dec_v2_cur, dec_sram_, spec_buf_,
                d_rope_.addr(), cfg_.kv_cap, dummy_hbm,
                0, B, T_slot, R_mme, is_spec, kv_cap, sparse_w, dense_splitk_eff,
                use_fp8_core_, cfg_.use_fp8_out_fused, cfg_.use_fp8_hc_down,
                false, dec_sram_.x_res_a, dec_sram_.x_res_b, l0_out,
                0ull, false, -1, /*overlap_ple_kv=*/false, -1, kv_dtype(), dec_v2_cur->pcie_va);
            pl->prepare();
            return pl;
        };

        auto build_plan_l0_hyb_ple = [&]() -> std::unique_ptr<DirectPlan> {
            auto pl = std::make_unique<DirectPlan>(*rt_);
            SobBook sb;
            const auto& pw = mw.layers[PLE_LAYER].ple;
            const uint64_t l0_out = is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b;
            const uint64_t k_src  = is_spec ? spec_buf_.ver_ple_k   : dec_sram_.ple_k;
            const uint64_t v_src  = is_spec ? spec_buf_.ver_ple_v   : dec_sram_.ple_v;
            const int s_ple_kv = sb.alloc();
            add_mme_tr(*pl, sb, mme_.get("ple_k_bf16" + rtag), dec_sram_.e_ple, pw.key_proj.bf16.addr,   k_src, -1, s_ple_kv);
            add_mme_tr(*pl, sb, mme_.get("ple_v_bf16" + rtag), dec_sram_.e_ple, pw.value_proj.bf16.addr, v_src, -1, s_ple_kv);
            const int s_ple_done = is_spec ? -1 : sb.alloc();
            const std::array<DirectTpcTensor, 12> ts_ple = {
                t2d(l0_out,                           DType::BF16, HC_DIM, T_total),
                t2d(k_src,                            DType::BF16, HC_DIM, T_total),
                t2d(v_src,                            DType::BF16, H,      T_total),
                t3d(dec_v2_cur->all_ple_conv,         DType::BF16, HC_DIM, 9u, dec_v2_cur->max_slots),
                t1d(pw.norm_key.addr,                 DType::F32,  HC_DIM),
                t1d(pw.norm_query.addr,               DType::F32,  HC_DIM),
                t1d(pw.norm_conv.addr,                DType::F32,  HC_DIM),
                t2d(pw.conv1d.addr,                   DType::BF16, HC_DIM, 4u),
                t2d(dec_sram_.x_res_a,                DType::BF16, HC_DIM, T_total),
                t3d(spec_buf_.batch_tmp_ple_conv,     DType::BF16, HC_DIM, 9u, B),
                t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
            };
            const std::array<uint32_t, 3> srfs_ple = {f32_bits(kEps), T_slot, 0u};
            add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_ple, B * 12u, 24u, s_ple_kv, s_ple_done);
            if (!is_spec) {
                const std::array<uint32_t, 3> srfs_cp = {f32_bits(kEps), T_slot, 1u};
                add_tpc_tr(*pl, sb, dec_v2_cur->v3_ple_batch, ts_ple, srfs_cp, B * 9u, 24u, s_ple_done, -1);
            }
            pl->prepare();
            return pl;
        };

        // 4A. Shared Slot-Independent Core (`plan_l0` + 29 GDN `pre_plans`), keyed ONLY by `(B, T_slot, R_mme, is_spec)`!
        DecodeV2Bank::HybridCoreGroup* core_ptr = nullptr;
        if (share_core) {
            const uint64_t core_key = (uint64_t(B) & 0xFFull) |
                                      ((uint64_t(T_slot) & 0xFFull) << 8) |
                                      ((uint64_t(R_mme) & 0xFFull) << 16) |
                                      ((is_spec ? 1ull : 0ull) << 24);
            auto& cp = dec_v2_cur->hybrid_core_groups[core_key];
            if (!cp) {
                auto cn = std::make_unique<DecodeV2Bank::HybridCoreGroup>();
                if (!use_v8_all_mme && !use_l0_hyb) cn->plan_l0 = build_plan_l0();
                for (int l = 1; l < int(NUM_LAYERS); ++l) {
                    if (!is_full_attn_layer(l)) cn->gdn_pre_plans[size_t(l)] = build_pre_layer(l);
                }
                cp = std::move(cn);
            }
            cp->last_use = ++dec_v2_cur->lru_clock;
            if (use_v8_all_mme && !cp->plan_l0_v8_pre) {
                cp->plan_l0_v8_pre = build_plan_l0_v8_pre();
                cp->plan_l0_v8_fin = build_plan_l0_v8_fin();
            } else if (use_l0_hyb && !cp->plan_l0_hyb_pre) {
                cp->plan_l0_hyb_pre = build_plan_l0_hyb_pre();
                cp->plan_l0_hyb_ple = build_plan_l0_hyb_ple();
            } else if (!use_v8_all_mme && !use_l0_hyb && !cp->plan_l0) {
                cp->plan_l0 = build_plan_l0();
            }
            core_ptr = cp.get();
        }

        // 4B. Shared Head Plan (1 plan per `(B, T_slot, R_mme, use_topk64)`, ZERO cloning across ways/kv_cap/sparse!)
        const uint64_t head_key = (uint64_t(B) & 0xFFull) |
                                  ((uint64_t(T_slot) & 0xFFull) << 8) |
                                  ((uint64_t(R_mme) & 0xFFull) << 16) |
                                  ((use_topk64 ? 1ull : 0ull) << 24);
        auto& hp_slot = dec_v2_cur->hybrid_head_plans[head_key];
        if (!hp_slot) {
            hp_slot = build_batch_head_plan(
                *rt_, mw, kb_, mme_, dec_v2_cur, dec_sram_, spec_buf_, dummy_hbm,
                B, T_slot, R_mme, chain_v2_hc, use_topk64, use_hbm_ecb);
        }
        DirectPlan* head_pl = hp_slot.get();

        // 4C. Bounded LRU QSA-Only Ways (ONLY 10 QSA plans/way! 2-way for B==8, 1-way for transient B!=8!)
        const uint64_t qsa_tier = (sparse_w == 0u && qsa_mme_tiles > 0u)
                                      ? (16ull + uint64_t(qsa_mme_tiles))
                                      : encode_sparse_w_tier(sparse_w);
        const uint64_t qsa_key = (uint64_t(B) & 0xFFull) |
                                 ((uint64_t(T_slot) & 0xFFull) << 8) |
                                 ((uint64_t(R_mme) & 0xFFull) << 16) |
                                 ((is_spec ? 1ull : 0ull) << 24) |
                                 ((dense_splitk_eff ? 1ull : 0ull) << 25) |
                                 ((qsa_tier & 0x1Full) << 26) |
                                 (uint64_t(kv_cap) << 32);
        auto& ways = dec_v2_cur->hybrid_qsa_ways[qsa_key];
        DecodeV2Bank::BatchHybridQsaWay* qway_ptr = nullptr;
        const uint64_t cur_arena = slots_hbm_arena_.addr();
        for (auto& w : ways) {
            if (!w->bound_valid || w->bound_arena != cur_arena) continue;
            bool match = true;
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& st = slots_[size_t(reqs[bi].slot_id)];
                if (w->bound_sids[bi] != reqs[bi].slot_id || w->bound_buddy[bi] != st.buddy_unit ||
                    w->bound_kv_caps[bi] != st.kv_cap) {
                    match = false;
                    break;
                }
            }
            if (match) { qway_ptr = w.get(); break; }
        }
        // 1-way LRU per `(B, T_slot, sparse_w, kv_cap)` avoids 2x QSA plan duplication (max_slots <= 8)!
        const size_t max_hyb_ways = 1u;
        if (qway_ptr == nullptr && ways.size() < max_hyb_ways) {
            auto qw_new = std::make_unique<DecodeV2Bank::BatchHybridQsaWay>();
            if (!share_core) {
                qw_new->legacy_plan_l0 = build_plan_l0();
                for (int l = 1; l < int(NUM_LAYERS); ++l) {
                    if (!is_full_attn_layer(l)) qw_new->legacy_gdn_plans[size_t(l)] = build_pre_layer(l);
                }
            }
            for (int l = 1; l < int(NUM_LAYERS); ++l) {
                if (is_full_attn_layer(l)) {
                    const size_t qi = size_t(full_attn_idx(l));
                    if (use_v7_union_hyb) {
                        qw_new->qsa_pre_plans[qi] = build_pre_layer(l, /*qsa_phase=*/1);
                        const V7QsaUnionSram us = V7QsaUnionSram::make(dec_sram_, B, T_slot, sparse_w, *dec_v2_cur);
                        const uint32_t ukey = ((B & 0xFFu) << 16) | ((T_slot & 0xFFu) << 8) | (us.k_tiles & 0xFFu);
                        auto& uptr = dec_v2_cur->v7_qsa_union_chunks[ukey];
                        if (!uptr) {
                            uptr = std::make_unique<DecodeV2Bank::V7UnionChunkSet>();
                            for (int blk = 0; blk < 10; ++blk) {
                                append_v7_qsa_union_chunk_plans(
                                    (*uptr)[size_t(blk)], nullptr, *rt_, mw, mme_, *dec_v2_cur, dec_sram_,
                                    blk * 4 + 3, B, T_slot, sparse_w, use_fp8_core_, cfg_.use_fp8_out_fused, use_hbm_ecb);
                            }
                        }
                        for (const auto& up : (*uptr)[qi]) qw_new->qsa_v7_tail_ptrs[qi].push_back(up.get());
                        if (share_core) {
                            if (!core_ptr->qsa_p2_plans[qi]) {
                                core_ptr->qsa_p2_plans[qi] = build_pre_layer(l, /*qsa_phase=*/2);
                            }
                            qw_new->qsa_v7_tail_ptrs[qi].push_back(core_ptr->qsa_p2_plans[qi].get());
                        } else {
                            auto p2 = build_pre_layer(l, /*qsa_phase=*/2);
                            qw_new->qsa_v7_tail_ptrs[qi].push_back(p2.get());
                            qw_new->qsa_v7_tail_plans[qi].push_back(std::move(p2));
                        }
                    } else {
                        qw_new->qsa_pre_plans[qi] = build_pre_layer(l, 0);
                    }
                }
            }
            qway_ptr = qw_new.get();
            ways.push_back(std::move(qw_new));
        } else if (qway_ptr == nullptr) {
            size_t best_w = 0u;
            for (size_t wi = 1u; wi < ways.size(); ++wi) {
                if (ways[wi]->last_use < ways[best_w]->last_use) best_w = wi;
            }
            qway_ptr = ways[best_w].get();
        }
        auto& qway = *qway_ptr;
        qway.last_use = ++dec_v2_cur->lru_clock;

        DirectPlan* plan_l0_ptr = share_core ? core_ptr->plan_l0.get() : qway.legacy_plan_l0.get();
        auto get_pre_plan = [&](int l) noexcept -> DirectPlan* {
            if (is_full_attn_layer(l)) return qway.qsa_pre_plans[size_t(full_attn_idx(l))].get();
            return share_core ? core_ptr->gdn_pre_plans[size_t(l)].get() : qway.legacy_gdn_plans[size_t(l)].get();
        };

        // Patch per-slot QSA KV pointers ONLY when slots change (0 ns on repeat decode rounds!)
        bool same_slots = qway.bound_valid && (qway.bound_arena == slots_hbm_arena_.addr());
        for (uint32_t bi = 0u; bi < B && same_slots; ++bi) {
            const auto& st = slots_[size_t(reqs[bi].slot_id)];
            if (qway.bound_sids[bi] != reqs[bi].slot_id || qway.bound_buddy[bi] != st.buddy_unit ||
                qway.bound_kv_caps[bi] != st.kv_cap) {
                same_slots = false;
            }
        }
        std::vector<DirectPlan*> dirty_pre;
        if (!same_slots) {
            dirty_pre.reserve(16u);
            if (!v3_ple_on) {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    plan_l0_ptr->patch_addr(btag_ple_conv(bi), slots_[size_t(reqs[bi].slot_id)].ple_conv);
                }
            }
            if (!v3_gdn_on) {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const auto& st = slots_[size_t(reqs[bi].slot_id)];
                    plan_l0_ptr->patch_addr(btag_gdn_conv(0, bi), st.gdn_conv[0]);
                    plan_l0_ptr->patch_addr(btag_gdn_rec(0, bi),  st.gdn_rec_bf16[0]);
                }
            }
            if (!v3_ple_on || !v3_gdn_on) dirty_pre.push_back(plan_l0_ptr);

            for (int l = 1; l < int(NUM_LAYERS); ++l) {
                DirectPlan& pl = *get_pre_plan(l);
                if (!is_full_attn_layer(l)) {
                    if (!v3_gdn_on) {
                        const int gi = gdn_layer_idx(l);
                        for (uint32_t bi = 0u; bi < B; ++bi) {
                            const auto& st = slots_[size_t(reqs[bi].slot_id)];
                            pl.patch_addr(btag_gdn_conv(gi, bi), st.gdn_conv[size_t(gi)]);
                            pl.patch_addr(btag_gdn_rec(gi, bi),  st.gdn_rec_bf16[size_t(gi)]);
                        }
                        dirty_pre.push_back(&pl);
                    }
                } else if (qsa_mme_tiles == 0u) {
                    const int qi = full_attn_idx(l);
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const auto& st = slots_[size_t(reqs[bi].slot_id)];
                        pl.patch_addr(btag_qsa_k(qi, bi),      st.qsa_k[size_t(qi)]);
                        pl.patch_addr(btag_qsa_v(qi, bi),      st.qsa_v[size_t(qi)]);
                        pl.patch_addr(btag_qsa_raw_k(qi, bi),  st.qsa_raw_k[size_t(qi)]);
                        pl.patch_addr(btag_qsa_comp_k(qi, bi), st.qsa_comp_k[size_t(qi)]);
                        if (sparse_w > 16384u) {
                            pl.patch_addr(btag_qsa_comp_k_t1(qi, bi),
                                          st.qsa_comp_k[size_t(qi)] + 16384ull * QSA_IDX_D * 2ull);
                        }
                    }
                    dirty_pre.push_back(&pl);
                }
            }
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& st = slots_[size_t(reqs[bi].slot_id)];
                qway.bound_sids[bi]    = reqs[bi].slot_id;
                qway.bound_buddy[bi]   = st.buddy_unit;
                qway.bound_kv_caps[bi] = st.kv_cap;
            }
            qway.bound_arena = slots_hbm_arena_.addr();
            qway.bound_valid = true;
        }
        if (use_topk64 && !v3_tk64_on) {
            DirectPlan& ph = *head_pl;
            const bool use_fp8_lm = (dec_v2_cur->use_fp8_lm_head && resident_.weights.lm_head.has_fp8() &&
                                     mme_.has("lm_head_full_f8" + rtag));
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& r  = reqs[bi];
                const auto& st = slots_[size_t(r.slot_id)];
                ph.patch_addr(btag_tk_bitset(bi), st.topk64_pen_bitset);
                ph.patch_addr(btag_tk_out_v(bi),  st.topk64_out_bundle + kGpuTopK64ValsOff);
                ph.patch_addr(btag_tk_out_i(bi),  st.topk64_out_bundle + kGpuTopK64IdsOff);
                ph.patch_addr(btag_tk_out_s(bi),  st.topk64_out_bundle + kGpuTopK64StatsOff);
                const bool has_pen = (r.sp.presence_penalty != 0.0f) || (r.sp.repetition_penalty != 1.0f);
                patch_gpu_topk64_penalties(ph, use_fp8_lm, has_pen, false,
                                           r.sp.presence_penalty, r.sp.repetition_penalty,
                                           btag_tk_fl1(bi), btag_tk_pres(bi), btag_tk_rep(bi),
                                           btag_tk_irep(bi), btag_tk_fl2(bi));
            }
            dirty_pre.push_back(&ph);
        }
        if (!dirty_pre.empty()) {
            __sync_synchronize();
            rt_->flush_patches(dirty_pre);
        }
        t_pat1 = now_us();

        const uint32_t S = T_total * MOE_TOPK;
        const bool use_v4_route = dec_v2_cur->use_v4_async_hybrid && (v4_step_ep != 0u);
        const bool async_hyb = use_v4_route && (prof_lvl < 3);

        // RAII async fence drain guard: if ANYTHING throws while GPU plans are in-flight,
        // wait all credits cleanly before unwinding so SCAL fence/ring never desyncs!
        uint64_t inflight_cr = 0ull;
        struct AsyncHybGuard {
            DirectRuntime* rt;
            uint64_t& cr;
            ~AsyncHybGuard() {
                if (cr > 0ull) {
                    try { rt->wait_async(cr); } catch (...) {}
                    cr = 0ull;
                }
            }
        } async_guard{rt_.get(), inflight_cr};

        if (use_v8_all_mme) {
            // =========================================================================
            // Decode V8.1: 40-Layer Wave-7/8 Zero-Bubble 2-Bank Paired 1-Engine All-MME FP8 MoE!
            //   - Compact 2-4 bucket scheme {8, 16, 32, 64} with 1024 rows/wave (1-2 waves/layer!)
            //   - Starter waves (bi=2,3: cap=32,64) use host_code + PCIe bm -> launch at 0.0 us!
            //   - Main waves (bi=0,1: cap=8,16) + fin use HBM-ECB + ON-CHIP SRAM bm/tok_slots ->
            //     flushed+uploaded in ONE single `flush_patches_and_upload` overlapped behind starter wave!
            // =========================================================================
            auto& vp = dec_v2_cur->v8_pool;
            const bool all_hc = dec_v2_cur->v8_all_host_code;
            auto bi_uses_hc = [all_hc](uint32_t /*bi*/) noexcept -> bool {
                return all_hc;  // ALL 4 buckets bi=0..3 use HBM-ECB + ON-CHIP SRAM sram_ctrl (0 PCIe hc_waves!)
            };
            const bool fin_uses_hc = all_hc;

            // Pre-warm common wave plans + steady fin plans BEFORE any submit_async!
            if (!vp.warmed) {
                for (uint32_t bk = 0u; bk < 2u; ++bk) {
                    for (uint32_t bi = 0u; bi < DecodeV2Bank::V8AllMmePool::kNumBkt; ++bi) {
                        const uint32_t kmax = DecodeV2Bank::V8AllMmePool::kWaveMax[bi];
                        const bool hc = bi_uses_hc(bi);
                        vp.rem_waves[bk][bi].resize(kmax);
                        if (!vp.full_waves[bk][bi][0]) {
                            vp.full_waves[bk][bi][0] = build_v8_moe_wave_plan(
                                *rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi, kmax, hc);
                        }
                        const uint32_t pre_rem = (bi == 0u) ? 48u : ((bi == 1u) ? 24u : (kmax - 1u));
                        for (uint32_t r = 1u; r <= std::min<uint32_t>(kmax - 1u, pre_rem); ++r) {
                            if (!vp.rem_waves[bk][bi][r]) {
                                vp.rem_waves[bk][bi][r] = build_v8_moe_wave_plan(
                                    *rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi, r, hc);
                            }
                        }
                    }
                }
                vp.warmed = true;
            }
            const uint32_t fin_key = ((T_total & 0xFFu) << 8) | (R_mme & 0xFFu);
            auto& fin_pair = vp.fin_steady[fin_key];
            if (!fin_pair[0]) {
                fin_pair[0] = build_v8_moe_fin_plan(*rt_, *dec_v2_cur, dec_sram_, dummy_hbm, 0u, T_total, R_mme, fin_uses_hc);
                fin_pair[1] = build_v8_moe_fin_plan(*rt_, *dec_v2_cur, dec_sram_, dummy_hbm, 1u, T_total, R_mme, fin_uses_hc);
            }

            uint64_t total_sub = 0ull, total_reaped = 0ull;
            uint64_t bank_done_seq[2] = {0ull, 0ull};
            auto drain_all_inflight = [&]() {
                if (inflight_cr > 0ull) {
                    rt_->wait_async(inflight_cr);
                    total_reaped += inflight_cr;
                    inflight_cr = 0ull;
                }
            };
            auto get_v8_full = [&](uint32_t bk, uint32_t bi, uint32_t inst) -> DirectPlan* {
                auto& p = vp.full_waves[bk][bi][inst];
                if (!p) {
                    drain_all_inflight();
                    p = build_v8_moe_wave_plan(*rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi,
                                               DecodeV2Bank::V8AllMmePool::kWaveMax[bi], bi_uses_hc(bi));
                }
                return p.get();
            };
            auto get_v8_rem = [&](uint32_t bk, uint32_t bi, uint32_t rem) -> DirectPlan* {
                auto& p = vp.rem_waves[bk][bi][rem];
                if (!p) {
                    drain_all_inflight();
                    p = build_v8_moe_wave_plan(*rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi, rem, bi_uses_hc(bi));
                }
                return p.get();
            };
            auto get_v8_starter = [&](uint32_t bk, uint32_t bi, uint32_t cnt) -> DirectPlan* {
                auto& p = vp.starter_waves[bk][bi][cnt];
                if (!p) {
                    drain_all_inflight();
                    p = build_v8_moe_wave_plan(*rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi, cnt,
                                               /*use_host_code=*/true, /*is_starter=*/true);
                }
                return p.get();
            };
            if (dec_v2_cur->v8_starter_k > 0u) {
                for (uint32_t bk = 0u; bk < 2u; ++bk) {
                    for (uint32_t bi = 0u; bi < 2u; ++bi) {
                        for (uint32_t k = 1u; k <= dec_v2_cur->v8_starter_k; ++k) {
                            if (!vp.starter_waves[bk][bi][k]) {
                                vp.starter_waves[bk][bi][k] = build_v8_moe_wave_plan(
                                    *rt_, mme_, *dec_v2_cur, dec_sram_, dummy_hbm, bk, bi, k,
                                    /*use_host_code=*/true, /*is_starter=*/true);
                            }
                        }
                    }
                }
            }

            double p3_l0_us = 0.0, p3_gdn_pre_us = 0.0, p3_qsa_pre_us = 0.0, p3_moe_us = 0.0, p3_head_us = 0.0;
            double p3_hc_us = 0.0, p3_hbm_us = 0.0, p3_fin_us = 0.0;
            double sum_spin_us = 0.0, sum_cpu_us = 0.0, sum_flush_us = 0.0, sum_gpu_us = 0.0;
            uint32_t sum_nact = 0u, sum_nwaves = 0u, sum_pad_rows = 0u;

            // Kick off Layer 0 pre (embed + L0 GDN + HC2 + early router + sh_w13/w2 + ple_k/v)!
            if (async_hyb) {
                const uint64_t cr = core_ptr->plan_l0_v8_pre->submit_async(/*chain_next=*/true);
                inflight_cr += cr;
                total_sub   += cr;
            } else if (prof_lvl >= 3) {
                const double t = now_us();
                (void)core_ptr->plan_l0_v8_pre->run();
                p3_l0_us += now_us() - t;
            } else {
                (void)core_ptr->plan_l0_v8_pre->run();
            }

            uint32_t raw_eids[512];
            uint32_t exp_cnt[256];
            int32_t* exp_bm_tok[256];
            int32_t  exp_base_row[256];
            uint32_t exp_cur_pos[256];
            alignas(64) uint8_t h_ctrl_buf[2][DecodeV2Bank::kV8SramCtrlStride];
            std::array<std::vector<uint32_t>, DecodeV2Bank::V8AllMmePool::kNumBkt> bkt_eids;
            for (auto& v : bkt_eids) v.reserve(256u);
            std::vector<DirectPlan*> hc_waves, hbm_waves, hbm_flush;
            hc_waves.reserve(8u);
            hbm_waves.reserve(8u);
            hbm_flush.reserve(10u);
            auto* pcie_u8 = static_cast<uint8_t*>(dec_v2_cur->pcie_raw);

            for (int l = 0; l < int(NUM_LAYERS); ++l) {
                const uint32_t bk = uint32_t(l & 1);
                const double ts0 = (prof_lvl >= 2) ? now_us() : 0.0;

                // 1. Poll double-buffered PCIe Host RAM for epoch-tagged topk_ids of layer l
                const uint32_t want_tag = ((v4_step_ep << 6) | uint32_t(l & 63)) & 0x00FFFFFFu;
                const volatile uint32_t* pcie_buf = reinterpret_cast<const volatile uint32_t*>(
                    pcie_u8 + size_t(bk) * 4096u);
                while (true) {
                    if ((pcie_buf[S - 1u] >> 8) != want_tag) { __builtin_ia32_pause(); continue; }
                    bool all_ready = true;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const uint32_t w = pcie_buf[s];
                        if ((w >> 8) != want_tag) { all_ready = false; break; }
                        raw_eids[s] = w & 255u;
                    }
                    if (all_ready) break;
                    __builtin_ia32_pause();
                }

                // Guarantee bank bk from layer l - 2 is retired before overwriting sram_ctrl[bk] / PCIe bm[bk] / ECB[bk]!
                if (bank_done_seq[bk] > total_reaped) {
                    const uint64_t d = bank_done_seq[bk] - total_reaped;
                    rt_->wait_async(d);
                    total_reaped += d;
                    inflight_cr  -= d;
                }

                const double tc0 = (prof_lvl >= 2) ? now_us() : 0.0;

                // 2. O(S) histogram + Wave-8 compact bucket assignment:
                //    T <= 8:  1 bucket {8}
                //    T <= 32: 2 buckets {8, 32} (starter bi=2 + 1 HBM-ECB wave bi=0!)
                //    T <= 64: {8, 16, 32, 64}   (starter bi=2,3 + HBM-ECB bi=0,1!)
                std::memset(exp_cnt, 0, sizeof(exp_cnt));
                for (uint32_t s = 0u; s < S; ++s) ++exp_cnt[raw_eids[s]];
                for (auto& v : bkt_eids) v.clear();
                uint32_t n_act_l = 0u;
                const bool t32_2b = (T_total <= 32u);
                for (uint32_t e = 0u; e < 256u; ++e) {
                    const uint32_t c = exp_cnt[e];
                    if (c == 0u) continue;
                    ++n_act_l;
                    uint32_t bi = 0u;
                    if (t32_2b) {
                        bi = (c <= 8u) ? 0u : 2u;
                    } else {
                        bi = (c <= 8u) ? 0u : ((c <= 16u) ? 1u : ((c <= 32u) ? 2u : 3u));
                    }
                    bkt_eids[bi].push_back(e);
                }

                // 3. Peel a guaranteed zero-PDMA starter wave (host_code + PCIe bm) whenever !all_hc && async_hyb!
                //    This launches ~16 experts IMMEDIATELY so 100% of CPU patching + PDMA flush (~35 us) hides behind GPU!
                uint32_t st_bi = 0u;
                uint32_t st_cnt = 0u;
                std::array<uint32_t, DecodeV2Bank::V8AllMmePool::kMaxStarter> st_eids{};
                if (!all_hc && async_hyb && dec_v2_cur->v8_starter_k > 0u) {
                    const uint32_t cur_hc = uint32_t(bkt_eids[2].size() + bkt_eids[3].size());
                    const uint32_t want_st = (n_act_l >= 32u) ? dec_v2_cur->v8_starter_k
                                           : ((n_act_l >= 16u) ? std::min<uint32_t>(8u, dec_v2_cur->v8_starter_k) : 0u);
                    if (cur_hc < want_st) {
                        const uint32_t need = want_st - cur_hc;
                        st_bi = (bkt_eids[1].size() >= 4u) ? 1u : 0u;
                        auto& src_v = bkt_eids[st_bi];
                        if (src_v.size() > need + 2u) {
                            st_cnt = need;
                            const size_t base_i = src_v.size() - st_cnt;
                            for (uint32_t i = 0u; i < st_cnt; ++i) st_eids[i] = src_v[base_i + i];
                            src_v.resize(base_i);
                        }
                    }
                }

                // 4. Fill hybrid bin_meta (starter + bi=2,3 -> PCIe; bi=0,1 -> staging h_ctrl_buf[bk] for SRAM!) + tok_slots!
                uint32_t row_off = 0u;
                std::array<uint32_t, DecodeV2Bank::V8AllMmePool::kNumBkt> bkt_row0{};
                uint32_t st_row0 = 0u;
                const uint64_t bk_base = DecodeV2Bank::kV8PcieBankBase[bk];
                uint8_t* ctrl_u8 = h_ctrl_buf[bk];
                if (st_cnt > 0u) {
                    st_row0 = row_off;
                    const uint32_t cap = DecodeV2Bank::V8AllMmePool::kCaps[st_bi];
                    const uint32_t stride = 2u + cap;
                    auto* h_bm = reinterpret_cast<int32_t*>(pcie_u8 + bk_base + DecodeV2Bank::kV8PcieStarterOff);
                    for (uint32_t i = 0u; i < st_cnt; ++i) {
                        const uint32_t e = st_eids[i];
                        int32_t* rowp = h_bm + size_t(i) * stride;
                        rowp[0] = int32_t(e);
                        rowp[1] = int32_t(exp_cnt[e]);
                        exp_bm_tok[e]   = rowp + 2;
                        exp_base_row[e] = int32_t(row_off + i * cap);
                        exp_cur_pos[e]  = 0u;
                    }
                    row_off += st_cnt * cap;
                }
                for (uint32_t bi = 0u; bi < DecodeV2Bank::V8AllMmePool::kNumBkt; ++bi) {
                    const uint32_t nb = uint32_t(bkt_eids[bi].size());
                    if (nb == 0u) continue;
                    bkt_row0[bi] = row_off;
                    const uint32_t cap = DecodeV2Bank::V8AllMmePool::kCaps[bi];
                    const uint32_t stride = 2u + cap;
                    int32_t* h_bm = (bi == 0u) ? reinterpret_cast<int32_t*>(ctrl_u8 + DecodeV2Bank::kV8CtrlBm0Off)
                                  : (bi == 1u) ? reinterpret_cast<int32_t*>(ctrl_u8 + DecodeV2Bank::kV8CtrlBm1Off)
                                  : (bi == 2u) ? reinterpret_cast<int32_t*>(ctrl_u8 + DecodeV2Bank::kV8CtrlBm2Off)
                                               : reinterpret_cast<int32_t*>(ctrl_u8 + DecodeV2Bank::kV8CtrlBm3Off);
                    for (uint32_t i = 0u; i < nb; ++i) {
                        const uint32_t e = bkt_eids[bi][i];
                        int32_t* rowp = h_bm + size_t(i) * stride;
                        rowp[0] = int32_t(e);
                        rowp[1] = int32_t(exp_cnt[e]);
                        exp_bm_tok[e]   = rowp + 2;
                        exp_base_row[e] = int32_t(row_off + i * cap);
                        exp_cur_pos[e]  = 0u;
                    }
                    row_off += nb * cap;
                }
                if (row_off > DecodeV2Bank::kV8MaxDnRows) {
                    throw std::runtime_error("decode_batch_step(V8): dn_all SRAM overflow rows=" + std::to_string(row_off));
                }
                auto* h_ts = reinterpret_cast<int32_t*>(ctrl_u8 + DecodeV2Bank::kV8CtrlTslotsOff);
                for (uint32_t s = 0u; s < S; ++s) {
                    const uint32_t e = raw_eids[s];
                    const uint32_t p = exp_cur_pos[e]++;
                    exp_bm_tok[e][p] = int32_t(s >> 3);  // token row in 0..T_total-1
                    h_ts[s]          = ((exp_base_row[e] + int32_t(p)) << 8) | int32_t(e);
                }

                // 5. Patch starter waves FIRST and launch IMMEDIATELY (hides BOTH HBM-ECB patching AND PDMA flush!)
                const auto& mo = mw.layers[size_t(l)].moe;
                const uint64_t dn_base = dec_sram_.sample_bf16;
                auto collect_bkt = [&](uint32_t bi, std::vector<DirectPlan*>& dst) {
                    const uint32_t nb = uint32_t(bkt_eids[bi].size());
                    if (nb == 0u) return;
                    const uint32_t cap  = DecodeV2Bank::V8AllMmePool::kCaps[bi];
                    const uint32_t kmax = DecodeV2Bank::V8AllMmePool::kWaveMax[bi];
                    const uint32_t r0bi = bkt_row0[bi];
                    auto patch_wave = [&](DirectPlan* wpl, uint32_t bin_off, uint32_t cnt) {
                        wpl->patch_addr(kV8TagW13S, mo.w13_s.addr);
                        wpl->patch_srf(0, bin_off);
                        wpl->patch_srf(1, r0bi + bin_off * cap);
                        if (cnt >= 2u) {
                            const uint32_t Ka = (cnt + 1u) / 2u;
                            wpl->patch_srf(2, bin_off + Ka);
                            wpl->patch_srf(3, r0bi + (bin_off + Ka) * cap);
                        }
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const uint32_t i = bin_off + j;
                            const uint32_t e = bkt_eids[bi][i];
                            const uint32_t bin_r0 = r0bi + i * cap;
                            wpl->patch_addr(v8tag_w13(j), mo.w13_w.addr + uint64_t(e) * 2048ull * 1024ull);
                            wpl->patch_addr(v8tag_w2(j),  mo.w2_w.addr  + uint64_t(e) * 512ull  * 2048ull);
                            wpl->patch_addr(v8tag_dn(j),  dn_base       + uint64_t(bin_r0) * H * 2ull);
                        }
                        dst.push_back(wpl);
                    };
                    uint32_t bin_off = 0u, full_i = 0u;
                    while (nb - bin_off >= kmax) {
                        patch_wave(get_v8_full(bk, bi, full_i++), bin_off, kmax);
                        bin_off += kmax;
                    }
                    if (bin_off < nb) {
                        patch_wave(get_v8_rem(bk, bi, nb - bin_off), bin_off, nb - bin_off);
                    }
                };

                hc_waves.clear();
                hbm_waves.clear();
                // 5a. Patch & IMMEDIATELY submit starter waves (bi=3,2 + peeled starter)!
                for (int bi = int(DecodeV2Bank::V8AllMmePool::kNumBkt) - 1; bi >= 0; --bi) {
                    if (bkt_eids[size_t(bi)].empty()) continue;
                    if (bi_uses_hc(uint32_t(bi))) collect_bkt(uint32_t(bi), hc_waves);
                }
                if (st_cnt > 0u) {
                    DirectPlan* spl = get_v8_starter(bk, st_bi, st_cnt);
                    const uint32_t cap = DecodeV2Bank::V8AllMmePool::kCaps[st_bi];
                    spl->patch_addr(kV8TagW13S, mo.w13_s.addr);
                    spl->patch_srf(0, 0u);
                    spl->patch_srf(1, st_row0);
                    if (st_cnt >= 2u) {
                        const uint32_t Ka = (st_cnt + 1u) / 2u;
                        spl->patch_srf(2, Ka);
                        spl->patch_srf(3, st_row0 + Ka * cap);
                    }
                    for (uint32_t j = 0u; j < st_cnt; ++j) {
                        const uint32_t e = st_eids[j];
                        const uint32_t bin_r0 = st_row0 + j * cap;
                        spl->patch_addr(v8tag_w13(j), mo.w13_w.addr + uint64_t(e) * 2048ull * 1024ull);
                        spl->patch_addr(v8tag_w2(j),  mo.w2_w.addr  + uint64_t(e) * 512ull  * 2048ull);
                        spl->patch_addr(v8tag_dn(j),  dn_base       + uint64_t(bin_r0) * H * 2ull);
                    }
                    hc_waves.push_back(spl);
                }
                if (async_hyb && !hc_waves.empty()) {
                    std::atomic_thread_fence(std::memory_order_release);
                    for (DirectPlan* wpl : hc_waves) {
                        const uint64_t cr = wpl->submit_async(/*chain_next=*/true);
                        inflight_cr += cr; total_sub += cr;
                    }
                }

                // 5b. WHILE GPU CRUSHES STARTER WAVES: patch HBM-ECB main waves (bi=1,0) + fin_pl!
                for (int bi = int(DecodeV2Bank::V8AllMmePool::kNumBkt) - 1; bi >= 0; --bi) {
                    if (bkt_eids[size_t(bi)].empty()) continue;
                    if (!bi_uses_hc(uint32_t(bi))) collect_bkt(uint32_t(bi), hbm_waves);
                }

                const bool is_last_layer = (l == int(NUM_LAYERS) - 1);
                DirectPlan* fin_pl = nullptr;
                if (l == 0) {
                    fin_pl = core_ptr->plan_l0_v8_fin.get();
                } else {
                    fin_pl = fin_pair[bk].get();
                    const uint64_t xmid = (l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a;
                    const uint64_t xout = (is_last_layer && is_spec) ? spec_buf_.ver_final_mh : xmid;
                    uint64_t next_norm = is_last_layer
                        ? mw.final_hc.norm.addr
                        : mw.layers[size_t(l + 1)].attn_hc.norm.addr;
                    if (dec_v2_cur->use_v6_sram_pin) {
                        auto pit = dec_v2_cur->sram_pin_map.find(next_norm);
                        if (pit != dec_v2_cur->sram_pin_map.end()) next_norm = pit->second;
                    }
                    fin_pl->patch_addr(kV8FinTagW2S,   mo.w2_s.addr);
                    fin_pl->patch_addr(kV8FinTagXMid,  xmid);
                    fin_pl->patch_addr(kV8FinTagNextN, next_norm);
                    fin_pl->patch_addr(kV8FinTagXOut,  xout);
                }

                // Exact contiguous control-block bytes to upload into SRAM [tok_slots | bm0 | bm1 | bm2 | bm3]
                const uint32_t nb0 = uint32_t(bkt_eids[0].size());
                const uint32_t nb1 = uint32_t(bkt_eids[1].size());
                const uint32_t nb2 = uint32_t(bkt_eids[2].size());
                const uint32_t nb3 = uint32_t(bkt_eids[3].size());
                const size_t ctrl_bytes = (nb3 > 0u)
                    ? size_t(DecodeV2Bank::kV8CtrlBm3Off + uint64_t(nb3) * 66ull * 4ull)
                    : ((nb2 > 0u) ? size_t(DecodeV2Bank::kV8CtrlBm2Off + uint64_t(nb2) * 34ull * 4ull)
                    : ((nb1 > 0u) ? size_t(DecodeV2Bank::kV8CtrlBm1Off + uint64_t(nb1) * 18ull * 4ull)
                    : ((nb0 > 0u) ? size_t(DecodeV2Bank::kV8CtrlBm0Off + uint64_t(nb0) * 10ull * 4ull)
                                  : size_t(S) * 4u)));
                const uint64_t sram_ctrl_dst = dec_sram_.rec_mid + DecodeV2Bank::kV8SramCtrlBaseOff +
                                               uint64_t(bk) * DecodeV2Bank::kV8SramCtrlStride;

                const double tf0 = (prof_lvl >= 2) ? now_us() : 0.0;

                // 5c. Overlapped PDMA flush of HBM-ECB main waves + fin_pl + sram_ctrl[bk], then submit!
                DirectPlan* next_pl = is_last_layer ? head_pl : get_pre_plan(l + 1);
                const auto* next_qsa_tail = (!is_last_layer && is_full_attn_layer(l + 1))
                    ? &qway.qsa_v7_tail_ptrs[size_t(full_attn_idx(l + 1))]
                    : nullptr;

                hbm_flush = hbm_waves;
                if (l > 0 && !fin_uses_hc) hbm_flush.push_back(fin_pl);

                if (async_hyb) {
                    rt_->flush_patches_and_upload(hbm_flush, sram_ctrl_dst, ctrl_u8, ctrl_bytes);
                    const double tg0 = (prof_lvl >= 2) ? now_us() : 0.0;
                    for (DirectPlan* wpl : hbm_waves) {
                        const uint64_t cr = wpl->submit_async(/*chain_next=*/true);
                        inflight_cr += cr; total_sub += cr;
                    }
                    if (!is_last_layer) {
                        const uint64_t cr_f = fin_pl->submit_async(/*chain_next=*/true);
                        inflight_cr += cr_f; total_sub += cr_f;
                        bank_done_seq[bk] = total_sub;

                        const uint64_t cr_n = next_pl->submit_async(/*chain_next=*/true);
                        inflight_cr += cr_n; total_sub += cr_n;
                        if (next_qsa_tail != nullptr) {
                            for (const auto& tp : *next_qsa_tail) {
                                const uint64_t cr_t = tp->submit_async(/*chain_next=*/true);
                                inflight_cr += cr_t; total_sub += cr_t;
                            }
                        }
                    } else {
                        const std::array<DirectPlan*, 2> fin_ch = {fin_pl, next_pl};
                        (void)rt_->run_chain(fin_ch, inflight_cr);
                        total_reaped += inflight_cr;
                        inflight_cr = 0ull;
                    }
                    if (prof_lvl >= 2) {
                        const double tg1 = now_us();
                        sum_spin_us  += (tc0 - ts0);
                        sum_cpu_us   += (tf0 - tc0);
                        sum_flush_us += (tg0 - tf0);
                        sum_gpu_us   += (tg1 - tg0);
                    }
                } else {
                    rt_->flush_patches_and_upload(hbm_flush, sram_ctrl_dst, ctrl_u8, ctrl_bytes);
                    const double tg0 = (prof_lvl >= 2) ? now_us() : 0.0;
                    double t = now_us();
                    for (DirectPlan* wpl : hc_waves)  (void)wpl->run();
                    const double t_hc = now_us();
                    for (DirectPlan* wpl : hbm_waves) (void)wpl->run();
                    const double t_hb = now_us();
                    (void)fin_pl->run();
                    const double t_fn = now_us();
                    if (l == 0) p3_l0_us += (t_fn - t);
                    else {
                        p3_moe_us += (t_fn - t);
                        p3_hc_us  += (t_hc - t);
                        p3_hbm_us += (t_hb - t_hc);
                        p3_fin_us += (t_fn - t_hb);
                    }
                    t = now_us();
                    (void)next_pl->run();
                    if (next_qsa_tail != nullptr) {
                        for (const auto& tp : *next_qsa_tail) (void)tp->run();
                    }
                    const double dt = now_us() - t;
                    if (is_last_layer) p3_head_us += dt;
                    else if (is_full_attn_layer(l + 1)) p3_qsa_pre_us += dt;
                    else p3_gdn_pre_us += dt;
                    if (prof_lvl >= 2) {
                        sum_spin_us  += (tc0 - ts0);
                        sum_cpu_us   += (tf0 - tc0);
                        sum_flush_us += (tg0 - tf0);
                        sum_gpu_us   += (now_us() - tg0);
                    }
                }
                sum_nact     += n_act_l;
                sum_nwaves   += uint32_t(hc_waves.size() + hbm_waves.size());
                sum_pad_rows += row_off;
            }
            t_run1 = now_us();
            if (prof_lvl >= 3) {
                std::printf("  [V8-ALLMME-SPLIT B=%u T=%u] L0+PLE=%.2fms | 29xGDN_pre=%.2fms (%.0fus/L) | 10xQSA_pre=%.2fms (%.0fus/L) | 39xMoE=%.2fms (%.0fus/L: hc=%.0f hbm=%.0f fin=%.0f) | Head=%.2fms | flush=%.2fms cpu=%.2fms | avg_act=%.1f waves=%.1f pad=%.0f\n",
                            B, T_slot, p3_l0_us * 1e-3, p3_gdn_pre_us * 1e-3, p3_gdn_pre_us / 29.0,
                            p3_qsa_pre_us * 1e-3, p3_qsa_pre_us / 10.0, p3_moe_us * 1e-3, p3_moe_us / 39.0,
                            p3_hc_us / 39.0, p3_hbm_us / 39.0, p3_fin_us / 39.0,
                            p3_head_us * 1e-3, sum_flush_us * 1e-3, sum_cpu_us * 1e-3,
                            double(sum_nact) / 40.0, double(sum_nwaves) / 40.0, double(sum_pad_rows) / 40.0);
            } else if (prof_lvl >= 2) {
                std::printf("  [V8-ALLMME-PROF] 40L spin=%.0f cpu=%.0f(avg=%.1f) flush=%.0f(avg=%.1f) sub/gpu=%.0f | avg_act=%.1f waves=%.1f pad=%.0f | tot_run=%.0f us | hc=%d\n",
                            sum_spin_us, sum_cpu_us, sum_cpu_us / 40.0, sum_flush_us, sum_flush_us / 40.0,
                            sum_gpu_us, double(sum_nact) / 40.0, double(sum_nwaves) / 40.0,
                            double(sum_pad_rows) / 40.0, t_run1 - t_pat1, int(all_hc));
            }
        } else {
        const bool use_cost  = dec_v2_cur->use_v4_hyb_cost && !dec_v2_cur->v3_hybrid_mme_ratio_set;
        const double mme_ratio = dec_v2_cur->v3_hybrid_mme_ratio;
        const double mme_us_base = (dec_v2_cur->v8_hyb_pair && !dec_v2_cur->v4_hyb_mme_us_set)
            ? ((T_total <= 32u) ? 0.95 : 1.25)
            : dec_v2_cur->v4_hyb_mme_us;
        MmeCache* hyb_mme_idx = (opt_idx_dec != nullptr && opt_idx_dec->available) ? &opt_idx_dec->mme_idx : nullptr;
        const bool hyb_exact_f32 = dec_v2_cur->use_v7_exact_hybrid_moe && (dec_v2_cur->v7_moe_hot_post_f32 != 0ull) &&
                                   (hyb_mme_idx != nullptr) &&
                                   hyb_mme_idx->has("moe_w13_f8_f32_m8") && hyb_mme_idx->has("moe_w2_f8_f32_k256_m8");
        const bool has_m4 = hyb_exact_f32
            ? (hyb_mme_idx->has("moe_w13_f8_f32_m4") && hyb_mme_idx->has("moe_w2_f8_f32_k256_m4"))
            : (mme_.has("moe_w13_f8_m4") && mme_.has("moe_w2_f8_m4"));

        const bool has_m2 = !hyb_exact_f32 && dec_v2_cur->v8_hyb_pair && (dec_v2_cur->mme_opt != nullptr) &&
                            dec_v2_cur->mme_opt->has("moe_w13_f8_m2_1eng") && dec_v2_cur->mme_opt->has("moe_w2_f8_m2_1eng") &&
                            dec_v2_cur->mme_opt->has("moe_w13_f8_m2")      && dec_v2_cur->mme_opt->has("moe_w2_f8_m2");

        // Pre-warm step-8 double-buffered `hybrid_moe_pool` buckets BEFORE ANY `submit_async`!
        // Canonical T_total + step-8 cuts lifetime SCAL host_shared meta_slabs by ~20x (zero OOM across C=1..16!).
        const uint32_t max_hot_cap = dec_v2_cur->v8_hyb_pair
            ? ((T_total <= 8u) ? 32u : ((T_total <= 16u) ? 64u : ((T_total <= 32u) ? 104u : ((T_total <= 48u) ? 112u : 128u))))
            : ((T_total <= 8u) ? 24u : ((T_total <= 16u) ? 32u : ((T_total <= 32u) ? 56u : ((T_total <= 48u) ? 64u : 72u))));
        auto get_or_warm_pool = [&](uint32_t parity) -> std::array<DecodeV2Bank::HybridMoeTemplate, DecodeV2Bank::kHybBuckets>& {
            const uint32_t shape_key = ((T_total & 0xFFu) << 8) | (R_mme & 0xFFu);
            const uint32_t pool_key  = (parity << 16) | shape_key;
            auto pit = dec_v2_cur->hybrid_moe_pool.find(pool_key);
            if (pit == dec_v2_cur->hybrid_moe_pool.end()) {
                pit = dec_v2_cur->hybrid_moe_pool.emplace(
                    pool_key, std::array<DecodeV2Bank::HybridMoeTemplate, DecodeV2Bank::kHybBuckets>{}).first;
            }
            dec_v2_cur->hybrid_moe_last_use[shape_key] = ++dec_v2_cur->lru_clock;
            for (uint32_t nh = 0u; nh <= max_hot_cap; nh += 8u) {
                auto& tmpl = pit->second[size_t(nh / 4u)];
                if (!tmpl.plan) {
                    build_hybrid_moe_template(tmpl, *rt_, mme_, hyb_mme_idx, *dec_v2_cur, dec_sram_, dummy_hbm,
                                              T_total, R_mme, nh, parity);
                }
            }
            return pit->second;
        };
        auto& pool0 = get_or_warm_pool(0u);
        auto& pool1 = get_or_warm_pool(1u);

        double p3_l0_us = 0.0, p3_gdn_pre_us = 0.0, p3_qsa_pre_us = 0.0, p3_moe_us = 0.0, p3_head_us = 0.0;
        const int l_start = use_l0_hyb ? 0 : 1;
        // Kick off L0 (either Hybrid V8.2 L0 pre-plan w/ overlapped PLE gather+upload, OR legacy L0+PLE+L1_pre!)
        if (use_l0_hyb) {
            if (async_hyb) {
                inflight_cr += core_ptr->plan_l0_hyb_pre->submit_async(/*chain_next=*/true);
                if (defer_ple_to_l0) {
                    ple_host_->gather_from_ids_bf16(all_ple_ids.data(), int(T_total), h_ple_scratch_.data(), kPleBatchThreads);
                    if (R_mme > T_total) {
                        std::memset(h_ple_scratch_.data() + size_t(T_total) * H, 0, size_t(R_mme - T_total) * H * 2ull);
                    }
                    rt_->upload_sync(h_ple_scratch_.data(), dec_sram_.e_ple, uint64_t(R_mme) * H * 2ull);
                }
            } else if (prof_lvl >= 3) {
                double t = now_us();
                (void)core_ptr->plan_l0_hyb_pre->run();
                p3_l0_us += now_us() - t;
            } else {
                (void)core_ptr->plan_l0_hyb_pre->run();
            }
        } else if (async_hyb) {
            inflight_cr += plan_l0_ptr->submit_async(/*chain_next=*/true);
            inflight_cr += get_pre_plan(1)->submit_async(/*chain_next=*/true);
        } else if (prof_lvl >= 3) {
            double t = now_us();
            (void)plan_l0_ptr->run();
            p3_l0_us = now_us() - t;
            t = now_us();
            (void)get_pre_plan(1)->run();
            p3_gdn_pre_us += now_us() - t;
        } else {
            const std::array<DirectPlan*, 2> init_ch = {plan_l0_ptr, get_pre_plan(1)};
            (void)rt_->run_chain(init_ch);
        }

        // Silicon-calibrated 2-phase (`w13` + `w2`) 24-TPC cold chunk costs (us) for count `c` (D1 SW_L0CS + zero-SLM c=3!)
        const int cold_mc = (dec_v2_cur->v2_moe_max_chunk > 0) ? dec_v2_cur->v2_moe_max_chunk : 4;
        auto tpc_w13_us = [cold_mc](int c) noexcept -> double {
            if (c <= 0) return 0.0;
            if (cold_mc >= 4) {
                const int n4 = c >> 2, r = c & 3;
                return double(n4) * 2.15 + ((r == 3) ? 1.66 : ((r == 2) ? 1.15 : ((r == 1) ? 0.98 : 0.0)));
            }
            const int n3 = c / 3, r = c - n3 * 3;
            return double(n3) * 1.66 + ((r == 2) ? 1.15 : ((r == 1) ? 0.98 : 0.0));
        };
        auto tpc_w2_us = [cold_mc](int c) noexcept -> double {
            if (c <= 0) return 0.0;
            if (cold_mc >= 4) {
                const int n4 = c >> 2, r = c & 3;
                return double(n4) * 1.12 + ((r == 3) ? 0.87 : ((r == 2) ? 0.62 : ((r == 1) ? 0.56 : 0.0)));
            }
            const int n3 = c / 3, r = c - n3 * 3;
            return double(n3) * 0.87 + ((r == 2) ? 0.62 : ((r == 1) ? 0.56 : 0.0));
        };
        auto slot_cap_for = [&](int sl, int n_hot_cand) noexcept -> int {
            int n32 = 0, n16 = 0, n8 = 0, n4 = 0;
            if (T_total <= 8u && has_m4) {
                n8 = std::min(2, n_hot_cand);
                n4 = has_m2 ? std::min(6, n_hot_cand - n8) : (n_hot_cand - n8);
            } else if (T_total <= 16u && has_m4) {
                n8 = std::min(4, n_hot_cand);
                n4 = has_m2 ? std::min(12, n_hot_cand - n8) : (n_hot_cand - n8);
            } else if (T_total <= 32u) {
                n16 = std::min(4, n_hot_cand);
                n8  = has_m4 ? std::min(16, n_hot_cand - n16) : (n_hot_cand - n16);
                n4  = has_m2 ? std::min(24, n_hot_cand - n16 - n8) : (n_hot_cand - n16 - n8);
            } else if (T_total <= 48u) {
                n32 = std::min(2, n_hot_cand);
                n16 = std::min(8, n_hot_cand - n32);
                n8  = has_m4 ? std::min(24, n_hot_cand - n32 - n16) : (n_hot_cand - n32 - n16);
                n4  = has_m2 ? std::min(28, n_hot_cand - n32 - n16 - n8) : (n_hot_cand - n32 - n16 - n8);
            } else {
                n32 = std::min(2, n_hot_cand);
                n16 = std::min(12, n_hot_cand - n32);
                n8  = has_m4 ? std::min(26, n_hot_cand - n32 - n16) : (n_hot_cand - n32 - n16);
                n4  = has_m2 ? std::min(36, n_hot_cand - n32 - n16 - n8) : (n_hot_cand - n32 - n16 - n8);
            }
            if (sl < n32) return 32;
            if (sl < n32 + n16) return 16;
            if (sl < n32 + n16 + n8) return 8;
            if (sl < n32 + n16 + n8 + n4) return 4;
            return 2;
        };

        int slot_cap_tab[DecodeV2Bank::kMaxHybHot];
        for (int sl = 0; sl < int(DecodeV2Bank::kMaxHybHot); ++sl) {
            slot_cap_tab[sl] = slot_cap_for(sl, int(DecodeV2Bank::kMaxHybHot));
        }

        const bool hyb_pcie_ctrl = dec_v2_cur->use_v8_hyb_pcie_ctrl && (dec_v2_cur->pcie_raw != nullptr);
        const bool hyb_host_code = dec_v2_cur->v8_hyb_host_code;
        alignas(256) HybridMoeCtrl stack_ctrl;
        double sum_spin_us = 0.0, sum_cpu_us = 0.0, sum_flush_us = 0.0, sum_gpu_us = 0.0;
        uint32_t sum_nhot = 0u, sum_ncold = 0u;
        uint32_t raw_eids[512];

        for (int l = l_start; l < int(NUM_LAYERS); ++l) {
            const uint32_t parity = uint32_t(l & 1);
            const bool write_pcie_ctrl = hyb_pcie_ctrl || dec_v2_cur->use_v8_hyb_starter;
            HybridMoeCtrl& ctrl = write_pcie_ctrl
                ? *reinterpret_cast<HybridMoeCtrl*>(static_cast<uint8_t*>(dec_v2_cur->pcie_raw) + 8192u + size_t(parity) * 16384u)
                : stack_ctrl;
            const double ts0 = (prof_lvl >= 2) ? now_us() : 0.0;
            if (use_v4_route) {
                // Lock-free spin until ALL S words of double-buffered PCIe Host RAM carry `want_tag`!
                const uint32_t want_tag = ((v4_step_ep << 6) | uint32_t(l & 63)) & 0x00FFFFFFu;
                const volatile uint32_t* pcie_buf = reinterpret_cast<const volatile uint32_t*>(
                    static_cast<const uint8_t*>(dec_v2_cur->pcie_raw) + size_t(parity) * 4096u);
                while (true) {
                    if ((pcie_buf[S - 1u] >> 8) != want_tag) { __builtin_ia32_pause(); continue; }
                    bool all_ready = true;
                    for (uint32_t s = 0u; s < S; ++s) {
                        const uint32_t w = pcie_buf[s];
                        if ((w >> 8) != want_tag) { all_ready = false; break; }
                        raw_eids[s] = w & 255u;
                    }
                    if (all_ready) break;
                    __builtin_ia32_pause();
                }
            } else {
                const int32_t* pcie_tids = static_cast<const int32_t*>(dec_v2_cur->pcie_raw);
                for (uint32_t s = 0u; s < S; ++s) raw_eids[s] = uint32_t(pcie_tids[s]) & 255u;
            }
            const double tc0 = (prof_lvl >= 2) ? now_us() : 0.0;
            // 1. O(S) histogram + bucket sort descending by count
            int cnt[256];
            int head[256];
            int nxt[512];
            int act[256];
            std::memset(cnt, 0, sizeof(cnt));
            int n_act = 0;
            for (int s = int(S) - 1; s >= 0; --s) {
                const int e = int(raw_eids[s]);
                const int prev = cnt[e];
                if (prev == 0) {
                    act[n_act++] = e;
                    nxt[s] = -1;
                } else {
                    nxt[s] = head[e];
                }
                head[e] = s;
                cnt[e] = prev + 1;
            }
            int b_head[65];
            int b_next[256];
            std::memset(b_head, -1, sizeof(b_head));
            int n_ge3 = 0;
            int max_c = 0;
            for (int i = 0; i < n_act; ++i) {
                const int e = act[i];
                const int c = std::min(cnt[e], 64);
                if (c >= 3) ++n_ge3;
                if (c > max_c) max_c = c;
                b_next[e] = b_head[c];
                b_head[c] = e;
            }
            int ordered[256];
            int n_ord = 0;
            for (int c = max_c; c >= 1; --c) {
                for (int e = b_head[c]; e >= 0; e = b_next[e]) {
                    ordered[n_ord++] = e;
                }
            }

            // 2. Exact 2-Phase Per-Layer Silicon Cost-Model `N_hot` (models separate `s_w13` + `s_done` barriers!)
            int N_hot = 0;
            if (use_cost) {
                double w13_all = 0.0, w2_all = 0.0;
                for (int i = 0; i < n_act; ++i) {
                    const int c = cnt[ordered[i]];
                    w13_all += tpc_w13_us(c);
                    w2_all  += tpc_w2_us(c);
                }
                const double mme_w13_unit = mme_us_base * 0.53;
                const double mme_w2_unit  = mme_us_base * 0.47;
                double best_obj = (w13_all + 12.0) + (w2_all + 12.0);
                int best_nh = 0;
                const int max_cand = std::min(int(max_hot_cap), (n_act / 8) * 8);
                double w13_saved = 0.0, w2_saved = 0.0;
                for (int nh = 8; nh <= max_cand; nh += 8) {
                    for (int sl = nh - 8; sl < nh; ++sl) {
                        const int c = cnt[ordered[sl]];
                        const int cap = slot_cap_tab[sl];
                        const int rem = (c > cap) ? (c - cap) : 0;
                        w13_saved += (tpc_w13_us(c) - tpc_w13_us(rem));
                        w2_saved  += (tpc_w2_us(c)  - tpc_w2_us(rem));
                    }
                    const double t13_rem = (w13_all - w13_saved) + ((nh < n_act) ? 12.0 : 0.0);
                    const double t2_rem  = (w2_all  - w2_saved)  + ((nh < n_act) ? 12.0 : 0.0);
                    const double m13_t   = double(nh) * mme_w13_unit;
                    const double m2_t    = double(nh) * mme_w2_unit;
                    const double obj = std::max(m13_t, t13_rem) + std::max(m2_t, t2_rem) + 8.0 + 0.05 * double(nh);
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_nh  = nh;
                    }
                    if (m13_t > t13_rem + 14.0 && m2_t > t2_rem + 14.0) break;
                }
                N_hot = (n_act < 8) ? 0 : best_nh;
            } else if (mme_ratio >= 0.0) {
                const int want_hot = (mme_ratio == 0.0)
                                         ? n_ge3
                                         : int(std::lround(double(n_act) * mme_ratio));
                N_hot = ((want_hot + 4) / 8) * 8;
                if (N_hot > int(max_hot_cap)) N_hot = int(max_hot_cap);
                while (N_hot > n_act) N_hot -= 8;
                if (n_act < 8 || N_hot < 0) N_hot = 0;
            }

            auto& pool_arr = (parity == 0u) ? pool0 : pool1;
            const size_t tidx = size_t(N_hot / 4);
            auto& tmpl = pool_arr[tidx];
            if (!tmpl.plan) {
                build_hybrid_moe_template(tmpl, *rt_, mme_, hyb_mme_idx, *dec_v2_cur, dec_sram_, dummy_hbm,
                                          T_total, R_mme, uint32_t(N_hot), parity);
            }
            DirectPlan* p_start = tmpl.plan_start.get();
            DirectPlan* p_moe   = tmpl.plan.get();
            const int st_na     = (p_start != nullptr) ? int(tmpl.starter_na) : 0;
            const auto& mo      = mw.layers[size_t(l)].moe;

            // 3. Pack Hot MME slots [0 .. N_hot-1] + Patch Starter (if 2-plan Wave 7 starter is active!)
            int y_pos = 0;
            int hot_tok_pos = 0;
            int cold_rem_e[256];
            int n_cold_e = 0;
            for (int sl = 0; sl < N_hot; ++sl) {
                const int e   = ordered[sl];
                const int cap = int(tmpl.slot_cap[size_t(sl)]);
                const int take = std::min(cnt[e], cap);
                const int ro   = int(tmpl.slot_row_off[size_t(sl)]);
                int* hh = &ctrl.hot_hdr[sl * 8];
                hh[0] = e;
                hh[1] = take;
                hh[2] = cap;
                hh[3] = ro;
                hh[4] = hot_tok_pos;
                hh[5] = y_pos;
                hh[6] = 0;
                hh[7] = 0;
                int cur = head[e];
                for (int j = 0; j < take; ++j) {
                    ctrl.hot_toks[hot_tok_pos++] = cur >> 3;
                    if (tmpl.zero_scatter) {
                        ctrl.slot_rank[cur] = ~(((ro + j) << 8) | e);
                    } else {
                        ctrl.slot_rank[cur] = y_pos++;
                    }
                    cur = nxt[cur];
                }
                head[e] = cur;
                cnt[e] -= take;
                if (cnt[e] > 0) cold_rem_e[n_cold_e++] = e;
                DirectPlan* p_w13_dst = (p_start != nullptr && sl < st_na) ? p_start : p_moe;
                p_w13_dst->patch_addr(htag_hot_w13(uint32_t(sl)), mo.w13_w.addr + uint64_t(e) * 2048ull * 1024ull);
                p_moe->patch_addr(htag_hot_w2(uint32_t(sl)),  mo.w2_w.addr  + uint64_t(e) * 512ull  * 2048ull);
                if (tmpl.exact_f32) {
                    p_moe->patch_addr(htag_hot_w2_hi(uint32_t(sl)),
                                      mo.w2_w.addr + uint64_t(e) * 512ull * 2048ull + 256ull * 2048ull);
                }
            }
            for (int i = N_hot; i < n_act; ++i) {
                cold_rem_e[n_cold_e++] = ordered[i];
            }

            // 4. Pack Cold TPC chunks [y_pos .. S-1] in LPT descending chunk size (cold_mc..1)
            int n_chunks = 0;
            for (int sz = cold_mc; sz >= 1; --sz) {
                for (int i = 0; i < n_cold_e; ++i) {
                    const int e = cold_rem_e[i];
                    int rem = cnt[e];
                    if (rem < sz) continue;
                    int cur = head[e];
                    while (rem >= sz) {
                        const int begin = y_pos;
                        for (int r = 0; r < sz; ++r) {
                            ctrl.slot_rank[cur] = y_pos;
                            ctrl.cold_src_rows[y_pos] = cur >> 3;
                            ++y_pos;
                            cur = nxt[cur];
                        }
                        ctrl.cold_chunks[1 + n_chunks++] = (sz << 24) | (begin << 8) | e;
                        rem -= sz;
                    }
                    head[e] = cur;
                    cnt[e]  = rem;
                }
            }
            ctrl.cold_chunks[0] = n_chunks;

            // 4b. V8.12 Balanced Starter: fire Plan 1 (`host_code`, 0 PDMA: Gather + [W13(A) || cold_w13]) NOW!
            //     Runs ~50 us on BOTH MME and 24 TPCs while CPU patches & flushes HBM-ECB Plan 2 (`p_moe`)!
            if (p_start != nullptr) {
                p_start->patch_addr(kHtagW13ColdW, mo.w13_w.addr);
                p_start->patch_addr(kHtagW13ColdS, mo.w13_s.addr);
                __builtin_ia32_sfence();
                if (async_hyb) {
                    inflight_cr += p_start->submit_async(/*chain_next=*/true);
                }
            } else {
                p_moe->patch_addr(kHtagW13ColdW, mo.w13_w.addr);
                p_moe->patch_addr(kHtagW13ColdS, mo.w13_s.addr);
            }

            // 5. Patch per-layer shared pointers on `p_moe`
            const bool is_last_layer = (l == int(NUM_LAYERS) - 1);
            const uint64_t xmid = (l == 0) ? dec_sram_.x_res_b : ((l & 1) ? dec_sram_.x_res_b : dec_sram_.x_res_a);
            const uint64_t xout = (l == 0)
                ? (is_spec ? spec_buf_.ver_ple_xin : dec_sram_.x_res_b)
                : ((is_last_layer && is_spec) ? spec_buf_.ver_final_mh : xmid);
            const uint64_t next_norm = is_last_layer
                ? mw.final_hc.norm.addr
                : mw.layers[size_t(l + 1)].attn_hc.norm.addr;
            if (!dec_v2_cur->use_v4_async_hybrid) {
                p_moe->patch_addr(kHtagShW2, mo.sh_w2.bf16.addr);
            }
            p_moe->patch_addr(kHtagW2ColdW,  mo.w2_w.addr);
            p_moe->patch_addr(kHtagW2ColdS,  mo.w2_s.addr);
            if (N_hot > 0) {
                p_moe->patch_addr(kHtagS13Hot, mo.w13_s.addr);
                p_moe->patch_addr(kHtagS2Hot,  mo.w2_s.addr);
            }
            p_moe->patch_addr(kHtagXMid,     xmid);
            p_moe->patch_addr(kHtagNextNorm, next_norm);
            p_moe->patch_addr(kHtagXOut,     xout);

            const double tf0 = (prof_lvl >= 2) ? now_us() : 0.0;
            const std::array<DirectPlan*, 1> fpl = {p_moe};
            if (hyb_pcie_ctrl) {
                __builtin_ia32_sfence();
                if (!hyb_host_code) {
                    rt_->flush_patches(fpl);
                }
            } else {
                const uint64_t s_ctrl_l = dec_sram_.rec_mid + (parity ? 1552ull : 1536ull) * 1024ull;
                const size_t ctrl_bytes = (N_hot > 0) ? sizeof(HybridMoeCtrl) : offsetof(HybridMoeCtrl, hot_hdr);
                if (hyb_host_code) {
                    rt_->upload_sync(&ctrl, s_ctrl_l, ctrl_bytes);
                } else {
                    rt_->flush_patches_and_upload(fpl, s_ctrl_l, &ctrl, ctrl_bytes);
                }
            }

            const double tg0 = (prof_lvl >= 2) ? now_us() : 0.0;
            DirectPlan* next_pl = is_last_layer ? head_pl : get_pre_plan(l + 1);
            const auto* next_qsa_tail = (!is_last_layer && is_full_attn_layer(l + 1))
                ? &qway.qsa_v7_tail_ptrs[size_t(full_attn_idx(l + 1))]
                : nullptr;
            if (async_hyb) {
                if (!is_last_layer) {
                    inflight_cr += p_moe->submit_async(/*chain_next=*/true);
                    if (l == 0) {
                        inflight_cr += core_ptr->plan_l0_hyb_ple->submit_async(/*chain_next=*/true);
                    }
                    inflight_cr += next_pl->submit_async(/*chain_next=*/true);
                    if (next_qsa_tail != nullptr) {
                        for (const auto& tp : *next_qsa_tail) {
                            inflight_cr += tp->submit_async(/*chain_next=*/true);
                        }
                    }
                    if (inflight_cr >= 10ull) {
                        const uint64_t drain = inflight_cr - 6ull;
                        rt_->wait_async(drain);
                        inflight_cr -= drain;
                    }
                } else {
                    const std::array<DirectPlan*, 2> fin_ch = {p_moe, next_pl};
                    (void)rt_->run_chain(fin_ch, inflight_cr);
                    inflight_cr = 0ull;
                }
            } else if (prof_lvl >= 3) {
                double t = now_us();
                if (p_start != nullptr) (void)p_start->run();
                (void)p_moe->run();
                if (l == 0) {
                    p3_l0_us += now_us() - t;
                    t = now_us();
                    (void)core_ptr->plan_l0_hyb_ple->run();
                    p3_l0_us += now_us() - t;
                } else {
                    p3_moe_us += now_us() - t;
                }
                t = now_us();
                (void)next_pl->run();
                if (next_qsa_tail != nullptr) {
                    for (const auto& tp : *next_qsa_tail) (void)tp->run();
                }
                const double dt = now_us() - t;
                if (is_last_layer) p3_head_us += dt;
                else if (is_full_attn_layer(l + 1)) p3_qsa_pre_us += dt;
                else p3_gdn_pre_us += dt;
            } else {
                std::vector<DirectPlan*> step_ch;
                step_ch.reserve(4u + (next_qsa_tail ? next_qsa_tail->size() : 0u));
                if (p_start != nullptr) step_ch.push_back(p_start);
                step_ch.push_back(p_moe);
                if (l == 0) step_ch.push_back(core_ptr->plan_l0_hyb_ple.get());
                step_ch.push_back(next_pl);
                if (next_qsa_tail != nullptr) {
                    for (DirectPlan* tp : *next_qsa_tail) step_ch.push_back(tp);
                }
                (void)rt_->run_chain(step_ch);
            }

            if (prof_lvl >= 2) {
                const double tg1 = now_us();
                sum_spin_us  += (tc0 - ts0);
                sum_cpu_us   += (tf0 - tc0);
                sum_flush_us += (tg0 - tf0);
                sum_gpu_us   += (tg1 - tg0);
                sum_nhot     += uint32_t(N_hot);
                sum_ncold    += uint32_t(n_chunks);
            }
        }
        t_run1 = now_us();
        if (prof_lvl >= 3) {
            std::printf("  [HYBRID-SPLIT B=%u T=%u] L0+PLE=%.2fms | 29xGDN_pre=%.2fms (%.0fus/L) | 10xQSA_pre=%.2fms (%.0fus/L) | 39xMoE=%.2fms (%.0fus/L) | Head=%.2fms | flush=%.2fms cpu=%.2fms | avg_hot=%.1f cold=%.1f | plans=%zu used=%.1fMiB\n",
                        B, T_slot, p3_l0_us * 1e-3, p3_gdn_pre_us * 1e-3, p3_gdn_pre_us / 29.0,
                        p3_qsa_pre_us * 1e-3, p3_qsa_pre_us / 10.0, p3_moe_us * 1e-3, p3_moe_us / 39.0,
                        p3_head_us * 1e-3, sum_flush_us * 1e-3, sum_cpu_us * 1e-3,
                        double(sum_nhot) / 39.0, double(sum_ncold) / 39.0,
                        rt_->hbm_pool_plans(), double(rt_->hbm_pool_used_bytes()) / (1024.0 * 1024.0));
        } else if (prof_lvl >= 2) {
            std::printf("  [HYBRID-PROF] 39L spin=%.0f cpu=%.0f(avg=%.1f) flush=%.0f(avg=%.1f) sub/gpu=%.0f | avg_hot=%.1f avg_cold_ch=%.1f | tot_run=%.0f us | plans=%zu used=%.1fMiB\n",
                        sum_spin_us, sum_cpu_us, sum_cpu_us / 39.0, sum_flush_us, sum_flush_us / 39.0,
                        sum_gpu_us, double(sum_nhot) / 39.0, double(sum_ncold) / 39.0, t_run1 - t_pat1,
                        rt_->hbm_pool_plans(), double(rt_->hbm_pool_used_bytes()) / (1024.0 * 1024.0));
        }
        } // end else (!use_v8_all_mme)
    } else {
        auto& ch = get_or_build_batch_decode_chain(B, T_slot, R_mme, !commit_all, kv_cap, sparse_w, dense_splitk);
        // Shared Head Plan (`hybrid_head_plans`) so greedy & Top-64 NEVER duplicate the 40-layer backbone!
        const uint64_t head_key = (uint64_t(B) & 0xFFull) |
                                  ((uint64_t(T_slot) & 0xFFull) << 8) |
                                  ((uint64_t(R_mme) & 0xFFull) << 16) |
                                  ((use_topk64 ? 1ull : 0ull) << 24);
        auto& hp_slot = dec_v2_cur->hybrid_head_plans[head_key];
        if (!hp_slot) {
            const bool use_hbm_ecb_h = []() {
                const char* ev = std::getenv("QWEN4_BATCH_HBM_ECB");
                return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
            }();
            hp_slot = build_batch_head_plan(
                *rt_, resident_.weights, kb_, mme_, dec_v2_cur, dec_sram_, spec_buf_,
                any_valid_qsa_base_addr(), B, T_slot, R_mme, chain_v2_hc, use_topk64, use_hbm_ecb_h);
        }
        DirectPlan* head_pl = hp_slot.get();

        struct BoundKey {
            bool valid = false;
            const DirectRuntime* rt_ptr = nullptr;
            uint64_t arena_addr = 0;
            std::array<int, 16> sids{};
            std::array<int, 16> buddy_units{};
            std::array<uint32_t, 16> kv_caps{};
        };
        static std::unordered_map<const BatchDecodeChain*, BoundKey> s_bound;
        auto& bk = s_bound[&ch];
        bool same_slots = bk.valid && (bk.rt_ptr == rt_.get()) && (bk.arena_addr == slots_hbm_arena_.addr());
        for (uint32_t bi = 0u; bi < B && same_slots; ++bi) {
            const auto& st = slots_[size_t(reqs[bi].slot_id)];
            if (bk.sids[bi] != reqs[bi].slot_id || bk.buddy_units[bi] != st.buddy_unit || bk.kv_caps[bi] != st.kv_cap) {
                same_slots = false;
            }
        }
        std::vector<DirectPlan*> dirty_bdec;
        if (!same_slots) {
            std::vector<uint8_t> touched(ch.plans.size(), 0u);
            if (!v3_ple_on && !ch.uses_shared_sparse_core) {
                DirectPlan& p0 = *ch.plans[0];
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const auto& st = slots_[size_t(reqs[bi].slot_id)];
                    p0.patch_addr(btag_ple_conv(bi), st.ple_conv);
                }
                touched[0] = 1u;
            }
            for (int l = 0; l < int(NUM_LAYERS); ++l) {
                const int p_idx = ch.layer_plan_idx[size_t(l)];
                if (p_idx < 0) continue;
                DirectPlan& pl = *ch.plans[size_t(p_idx)];
                if (!is_full_attn_layer(l)) {
                    if (!v3_gdn_on) {
                        const int gi = gdn_layer_idx(l);
                        for (uint32_t bi = 0u; bi < B; ++bi) {
                            const auto& st = slots_[size_t(reqs[bi].slot_id)];
                            pl.patch_addr(btag_gdn_conv(gi, bi), st.gdn_conv[size_t(gi)]);
                            pl.patch_addr(btag_gdn_rec(gi, bi),  st.gdn_rec_bf16[size_t(gi)]);
                        }
                        touched[size_t(p_idx)] = 1u;
                    }
                } else {
                    const int qi = full_attn_idx(l);
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const auto& st = slots_[size_t(reqs[bi].slot_id)];
                        pl.patch_addr(btag_qsa_k(qi, bi),      st.qsa_k[size_t(qi)]);
                        pl.patch_addr(btag_qsa_v(qi, bi),      st.qsa_v[size_t(qi)]);
                        pl.patch_addr(btag_qsa_raw_k(qi, bi),  st.qsa_raw_k[size_t(qi)]);
                        pl.patch_addr(btag_qsa_comp_k(qi, bi), st.qsa_comp_k[size_t(qi)]);
                        if (sparse_w > 16384u) {
                            pl.patch_addr(btag_qsa_comp_k_t1(qi, bi),
                                          st.qsa_comp_k[size_t(qi)] + 16384ull * QSA_IDX_D * 2ull);
                        }
                    }
                    touched[size_t(p_idx)] = 1u;
                }
            }
            for (size_t i = 0u; i < ch.plans.size(); ++i) {
                if (touched[i]) dirty_bdec.push_back(ch.plans[i].get());
            }
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& st = slots_[size_t(reqs[bi].slot_id)];
                bk.sids[bi] = reqs[bi].slot_id;
                bk.buddy_units[bi] = st.buddy_unit;
                bk.kv_caps[bi] = st.kv_cap;
            }
            bk.rt_ptr = rt_.get();
            bk.arena_addr = slots_hbm_arena_.addr();
            bk.valid = true;
        }
        if (use_topk64 && !v3_tk64_on) {
            DirectPlan& ph = *head_pl;
            const bool use_fp8_lm = (dec_v2_cur != nullptr && dec_v2_cur->active && dec_v2_cur->use_fp8_lm_head &&
                                     resident_.weights.lm_head.has_fp8() && mme_.has("lm_head_full_f8" + rtag));
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& r  = reqs[bi];
                const auto& st = slots_[size_t(r.slot_id)];
                ph.patch_addr(btag_tk_bitset(bi), st.topk64_pen_bitset);
                ph.patch_addr(btag_tk_out_v(bi),  st.topk64_out_bundle + kGpuTopK64ValsOff);
                ph.patch_addr(btag_tk_out_i(bi),  st.topk64_out_bundle + kGpuTopK64IdsOff);
                ph.patch_addr(btag_tk_out_s(bi),  st.topk64_out_bundle + kGpuTopK64StatsOff);
                const bool has_pen = (r.sp.presence_penalty != 0.0f) || (r.sp.repetition_penalty != 1.0f);
                patch_gpu_topk64_penalties(ph, use_fp8_lm, has_pen, /*compute_lse=*/false,
                                           r.sp.presence_penalty, r.sp.repetition_penalty,
                                           btag_tk_fl1(bi), btag_tk_pres(bi), btag_tk_rep(bi),
                                           btag_tk_irep(bi), btag_tk_fl2(bi));
            }
            dirty_bdec.push_back(head_pl);
        }
        if (!dirty_bdec.empty()) {
            __sync_synchronize();
            rt_->flush_patches(dirty_bdec);
        }
        t_pat1 = now_us();

        std::vector<DirectPlan*> run_ptrs;
        run_ptrs.reserve(ch.ptrs.size() + 1u);
        run_ptrs.insert(run_ptrs.end(), ch.ptrs.begin(), ch.ptrs.end());
        run_ptrs.push_back(head_pl);

        if (prof_lvl >= 2) {
            double p0_us = 0, gdn2_sum = 0, mix_sum = 0, head_us = 0;
            int n_gdn2 = 0, n_mix = 0;
            for (size_t pi = 0; pi < run_ptrs.size(); ++pi) {
                const double tp0 = now_us();
                (void)run_ptrs[pi]->run();
                const double dt = now_us() - tp0;
                if (pi == 0) p0_us = dt;
                else if (pi + 1 == run_ptrs.size()) head_us = dt;
                else {
                    mix_sum += dt; ++n_mix;
                }
            }
            std::printf("  [PLAN-PROF] ple_cpu=%.0f up=%.0f tk_sync=%.0f pat=%.0f | P0(L0+PLE)=%.0f | GDN2(%dx)=%.0f | Body(%dx)=%.0f | Head=%.0f | sum_plans=%.0f us\n",
                        ple_us, t_up1 - t_up0, t_tk1 - t_up1, t_pat1 - t_tk1,
                        p0_us, n_gdn2, gdn2_sum, n_mix, mix_sum,
                        head_us, p0_us + gdn2_sum + mix_sum + head_us);
        } else {
            (void)rt_->run_chain(run_ptrs);
        }
        t_run1 = now_us();
    }

    if (use_v8_lazy_step) {
        // Rank-`pa` updates from the previous round were fused in-flight into `all_gdn_rec_bf16`!
        for (uint32_t bi = 0u; bi < B; ++bi) {
            dec_v2_cur->lazy_pending_a[size_t(reqs[bi].slot_id)] = 0u;
        }
    }

    if (commit_all) {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            auto& st = slots_[size_t(reqs[bi].slot_id)];
            st.pos += T_slot;
            st.gdn_bf16_synced_pos = st.pos;
            record_decode_slot_pos(dec_v2_cur, reqs[bi].slot_id, st.pos);
            st.ple_ctx.commit();
        }
    }

    // 6. Zero-DMA PCIe read (or batched download fallback) of results for all B lanes!
    if (!use_topk64) {
        std::array<int32_t, 64> all_ids{};
        std::array<float, 64>   all_vals{};
        if (dec_v2_cur != nullptr && dec_v2_cur->use_v8_pcie_arg_out && dec_v2_cur->pcie_raw != nullptr) {
            std::memcpy(all_ids.data(),
                        static_cast<const uint8_t*>(dec_v2_cur->pcie_raw) + DecodeV2Bank::kPcieArgFiOff,
                        uint64_t(T_total) * 4ull);
            std::memcpy(all_vals.data(),
                        static_cast<const uint8_t*>(dec_v2_cur->pcie_raw) + DecodeV2Bank::kPcieArgFvOff,
                        uint64_t(T_total) * 4ull);
        } else {
            const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                {dec_sram_.arg_fi, all_ids.data(),  uint64_t(T_total) * 4ull},
                {dec_sram_.arg_fv, all_vals.data(), uint64_t(T_total) * 4ull},
            }};
            rt_->download_batch_sync(dls);
        }
        const double total_us = now_us() - t0;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            auto& o = outs[bi];
            o.T = int(T_slot);
            o.topk64_valid = false;
            o.argmax_ids.assign(all_ids.begin() + bi * T_slot, all_ids.begin() + (bi + 1u) * T_slot);
            o.max_logits.assign(all_vals.begin() + bi * T_slot, all_vals.begin() + (bi + 1u) * T_slot);
            o.logits_bf16.clear();
            o.ple_cpu_us = ple_us;
            o.elapsed_us = total_us;
        }
    } else if (v3_tk64_on) {
        alignas(64) uint8_t pkt[64u * 520u];
        const size_t dl_bytes = size_t(T_total) * 520u;
        rt_->download_sync(dec_v2_cur->batch_topk64_out, pkt, dl_bytes);
        const double total_us = now_us() - t0;
        const auto* vp = reinterpret_cast<const float*>(pkt);
        const auto* ip = reinterpret_cast<const int32_t*>(pkt + size_t(T_total) * 256u);
        const auto* sp = reinterpret_cast<const float*>(pkt + size_t(T_total) * 512u);
        for (uint32_t bi = 0u; bi < B; ++bi) {
            GpuTopK64Result tk{};
            tk.T = std::min(T_slot, kGpuTopK64MaxT);
            for (uint32_t r = 0u; r < tk.T; ++r) {
                const size_t gr = size_t(bi * T_slot + r);
                std::memcpy(tk.vals[r].data(), vp + gr * kGpuTopK64K, kGpuTopK64K * sizeof(float));
                std::memcpy(tk.ids[r].data(),  ip + gr * kGpuTopK64K, kGpuTopK64K * sizeof(int32_t));
                tk.max_logit[r] = sp[gr * 2u + 0u];
                tk.logsumexp[r] = sp[gr * 2u + 1u];
            }
            auto& o = outs[bi];
            o.T = int(T_slot);
            o.topk64_valid = true;
            o.topk64 = tk;
            o.argmax_ids.resize(T_slot);
            o.max_logits.resize(T_slot);
            o.logits_bf16.clear();
            for (uint32_t r = 0u; r < T_slot; ++r) {
                o.argmax_ids[r] = tk.ids[r][0];
                o.max_logits[r] = tk.vals[r][0];
            }
            o.ple_cpu_us = ple_us;
            o.elapsed_us = total_us;
        }
    } else {
        std::vector<uint8_t> pkts(size_t(B) * kGpuTopK64BundleBytes);
        std::vector<DirectRuntime::DownloadSpan> dls(B);
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto& st = slots_[size_t(reqs[bi].slot_id)];
            dls[bi] = {st.topk64_out_bundle, pkts.data() + size_t(bi) * kGpuTopK64BundleBytes, kGpuTopK64BundleBytes};
        }
        rt_->download_batch_sync(dls);
        const double total_us = now_us() - t0;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto tk = GpuTopK64Result::unpack(pkts.data() + size_t(bi) * kGpuTopK64BundleBytes, T_slot);
            auto& o = outs[bi];
            o.T = int(T_slot);
            o.topk64_valid = true;
            o.topk64 = tk;
            o.argmax_ids.resize(T_slot);
            o.max_logits.resize(T_slot);
            o.logits_bf16.clear();
            for (uint32_t r = 0u; r < T_slot; ++r) {
                o.argmax_ids[r] = tk.ids[r][0];
                o.max_logits[r] = tk.vals[r][0];
            }
            o.ple_cpu_us = ple_us;
            o.elapsed_us = total_us;
        }
    }
    if (prof_lvl >= 1) {
        const double dl_us = now_us() - t_run1;
        std::printf("  [STEP-PROF] ple=%.0f up=%.0f tk_sync=%.0f pat=%.0f run=%.0f dl=%.0f tot=%.0f us\n",
                    ple_us, t_up1 - t_up0, t_tk1 - t_up1, t_pat1 - t_tk1, t_run1 - t_pat1, dl_us, now_us() - t0);
    }
}

double Qwen4ModelEngine::commit_speculative_batch(std::span<const int> slot_ids,
                                                  std::span<const int> accepted_counts,
                                                  int T_verified) {
    const size_t B = slot_ids.size();
    if (B == 0) return 0.0;
    if (B != accepted_counts.size()) {
        throw std::invalid_argument("commit_speculative_batch: slot_ids/accepted_counts size mismatch");
    }
    if (B == 1) {
        return commit_speculative(slot_ids[0], accepted_counts[0], T_verified);
    }
    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    ensure_sram_pins_valid(get_decode_v2(rt_.get()), slots_, gdn_bf16_active_);
    if (B > SpecRollbackBuffers::kMaxBatchLanes || T_verified < 1 || T_verified > 8) {
        throw std::invalid_argument("commit_speculative_batch: unsupported B or T_verified");
    }
    for (size_t bi = 0; bi < B; ++bi) {
        validate_slot(slot_ids[bi]);
        const auto& st = slots_[size_t(slot_ids[bi])];
        if (!st.has_pending_spec || int(st.pending_T) != T_verified ||
            accepted_counts[bi] < 1 || accepted_counts[bi] > T_verified) {
            throw std::invalid_argument("commit_speculative_batch: invalid state/accepted_count on slot " +
                                        std::to_string(slot_ids[bi]));
        }
    }

    auto* dec_v2 = get_decode_v2(rt_.get());
    if (!fast_decode_6c_active_ || !gdn_bf16_active_ || !dec_v2 || !dec_v2->active ||
        dec_v2->gdn_conv_commit_bf16 == 0ull || kb_.opt_dec_gdn_commit_bf16 == 0ull) {
        throw std::runtime_error("commit_speculative_batch: Decode V2 BF16 commit kernels required!");
    }

    const double t0 = now_us();
    const bool use_v3_commit = (dec_v2->use_v3_gdn_batch && dec_v2->v3_gdn_commit_batch_bf16 != 0ull &&
                                dec_v2->use_v3_ple_batch && dec_v2->v3_ple_batch != 0ull &&
                                dec_v2->all_gdn_conv != 0ull && dec_v2->all_gdn_rec_bf16 != 0ull &&
                                dec_v2->all_ple_conv != 0ull);
    const bool can_overlap_batch = use_v3_commit &&
                                   dflash2_ != nullptr &&
                                   dflash2_->batch_ready() &&
                                   dec_v2->use_v6_overlap_commit &&
                                   dec_v2->last_verify_captured_dflash_taps;
    dec_v2->last_verify_captured_dflash_taps = false;
    if (use_v3_commit) {
        // Track 2 Decode V3: ONE single HBM-ECB 24-TPC DirectPlan for ALL B lanes (full + partial, ZERO ECB patching!)
        std::array<int32_t, 16> sids_u{};
        std::array<int32_t, 16> accs_u{};
        for (size_t bi = 0; bi < B; ++bi) {
            sids_u[bi] = slot_ids[bi];
            accs_u[bi] = accepted_counts[bi];
        }
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {sids_u.data(), dec_sram_.mtp_pos_slots,          64ull},
            {accs_u.data(), dec_sram_.mtp_pos_slots + 256ull, 64ull},
        }};
        rt_->upload_batch_sync(ups);

        const bool use_v8_lazy_b = dec_v2->use_v8_lazy_gdn && (dec_v2->gdn_log_pool != 0ull) &&
                                   (dec_v2->v8_gdn_conv_commit != 0ull) && use_fp8_core_ &&
                                   (dec_v2->v2_fp8_out_mode >= 1);
        const bool use_v7_zw_b = !use_v8_lazy_b && dec_v2->use_v7_gdn_zwrite && !dec_v2->use_v5_gdn_wy;
        const uint64_t v3_tag  = use_v8_lazy_b ? 4ull : (use_v7_zw_b ? 3ull : 2ull);
        const uint64_t v3_key  = (v3_tag << 24) | (uint64_t(T_verified) << 8) | uint64_t(B);
        auto emit_v3_batch = [this, dec_v2, B, T_verified, use_v7_zw_b, use_v8_lazy_b](DirectPlan& pl, int free_sob) {
            SobBook sb;
            sb.cur = free_sob;
            const uint32_t T_total   = uint32_t(B) * uint32_t(T_verified);
            const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
            const uint32_t rec_heads = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * GDN_HV;
            const auto& pw = resident_.weights.layers[PLE_LAYER].ple;

            const int s_ple = sb.alloc();
            {
                const std::array<DirectTpcTensor, 12> ts_ple = {
                    t2d(spec_buf_.ver_ple_xin,        DType::BF16, HC_DIM, T_total),
                    t2d(spec_buf_.ver_ple_k,          DType::BF16, HC_DIM, T_total),
                    t2d(spec_buf_.ver_ple_v,          DType::BF16, H,      T_total),
                    t3d(dec_v2->all_ple_conv,         DType::BF16, HC_DIM, 9u, dec_v2->max_slots),
                    t1d(pw.norm_key.addr,             DType::F32,  HC_DIM),
                    t1d(pw.norm_query.addr,           DType::F32,  HC_DIM),
                    t1d(pw.norm_conv.addr,            DType::F32,  HC_DIM),
                    t2d(pw.conv1d.addr,               DType::BF16, HC_DIM, 4u),
                    t2d(spec_buf_.ver_ple_out,        DType::BF16, HC_DIM, T_total),
                    t3d(spec_buf_.batch_tmp_ple_conv, DType::BF16, HC_DIM, 9u, uint32_t(B)),
                    t1d(dec_sram_.mtp_pos_slots,      DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32, 16u),
                };
                const std::array<uint32_t, 3> srfs_rep = {f32_bits(kEps), uint32_t(T_verified), 2u /*mode=commit replay*/};
                add_tpc_tr(pl, sb, dec_v2->v3_ple_batch, ts_ple, srfs_rep, uint32_t(B) * 12u, 24u, -1, s_ple);
                const std::array<uint32_t, 3> srfs_cp  = {f32_bits(kEps), uint32_t(T_verified), 1u /*mode=copy tmp->live*/};
                add_tpc_tr(pl, sb, dec_v2->v3_ple_batch, ts_ple, srfs_cp,  uint32_t(B) * 9u,  24u, s_ple, -1);
            }
            if (use_v8_lazy_b) {
                // Decode V8 Lazy Rank-a Commit: conv-state ONLY (~25 us total, ZERO 480 MiB rec_state traffic!)
                const bool sram_qkvz_on = dec_v2->use_v8_lazy_sram_qkvz;
                for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                    const int lid = (gi / 3) * 4 + (gi % 3);
                    const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                    const bool do_sc = qkvz_fp8 && !sram_qkvz_on;
                    const std::array<DirectTpcTensor, 6> ts_cc = {
                        t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, sram_qkvz_on ? GDN_QKV_DIM : GDN_QKVZ_DIM, T_total),
                        t3d(dec_v2->all_gdn_conv,             DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                        t2d(do_sc ? spec_buf_.ver_attn_s[size_t(gi)] : dec_sram_.dummy_s, DType::F32, 64u, T_total),
                        t1d(do_sc ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                        t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                        t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                    };
                    const std::array<uint32_t, 4> srfs_cc = {
                        uint32_t(T_verified), do_sc ? 1u : 0u, uint32_t(gi), uint32_t(B)
                    };
                    add_tpc_tr(pl, sb, dec_v2->v8_gdn_conv_commit, ts_cc, srfs_cc, uint32_t(B) * 16u, 24u, -1, -1);
                }
            } else {
            const uint32_t force_rep_bit = use_v7_zw_b ? 2u : 0u;
            const uint64_t gdn_cmt_isa = dec_v2->use_v5_gdn_wy
                ? dec_v2->v5_gdn_commit_batch_wy
                : ((use_v7_zw_b || dec_v2->use_v4_gdn_commit)
                    ? dec_v2->v4_gdn_commit_batch_bf16
                    : dec_v2->v3_gdn_commit_batch_bf16);
            for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                const int lid = (gi / 3) * 4 + (gi % 3);
                const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                const std::array<DirectTpcTensor, 13> ts_gc = {
                    t2d(spec_buf_.ver_qkvz[size_t(gi)],   DType::BF16, GDN_QKVZ_DIM, T_total),
                    t2d(spec_buf_.ver_ab[size_t(gi)],     DType::BF16, Qwen4Dims::GDN_AB_DIM, T_total),
                    t3d(dec_v2->all_gdn_conv,             DType::BF16, GDN_QKV_DIM, conv_rows, dec_v2->max_slots),
                    t3d(spec_buf_.batch_tmp_gdn_conv,     DType::BF16, GDN_QKV_DIM, conv_rows, uint32_t(B)),
                    t2d(gw.conv1d.addr,                   DType::BF16, GDN_QKV_DIM, 4u),
                    t1d(gw.neg_exp_A.addr,                DType::F32,  GDN_HV),
                    t1d(gw.dt_bias.addr,                  DType::F32,  GDN_HV),
                    t4d(dec_v2->all_gdn_rec_bf16,         DType::BF16, GDN_D, GDN_D, rec_heads, dec_v2->max_slots),
                    t4d(spec_buf_.batch_tmp_gdn_rec_bf16, DType::BF16, GDN_D, GDN_D, rec_heads, uint32_t(B)),
                    t2d(spec_buf_.ver_attn_s[size_t(gi)], DType::F32,  64u, T_total),
                    t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s, DType::F32, GDN_QKVZ_DIM),
                    t1d(dec_sram_.mtp_pos_slots,          DType::I32,  16u),
                    t1d(dec_sram_.mtp_pos_slots + 256ull, DType::I32,  16u),
                };
                const uint32_t rot_off = (uint32_t(gi) * 7u) % (uint32_t(B) * 16u);
                const std::array<uint32_t, 5> srfs_gc = {
                    uint32_t(T_verified), (qkvz_fp8 ? 1u : 0u) | force_rep_bit, uint32_t(gi), rot_off, uint32_t(B)
                };
                add_tpc_tr(pl, sb, gdn_cmt_isa, ts_gc, srfs_gc, uint32_t(B) * 16u, 24u, -1, -1);
            }
            }
        };

        auto run_sync_v3 = [this, v3_key, emit_v3_batch]() {
            auto it = batch_commit_plans_.find(v3_key);
            if (it == batch_commit_plans_.end()) {
                auto pl = std::make_unique<DirectPlan>(*rt_);
                emit_v3_batch(*pl, 0);
                pl->prepare();
                it = batch_commit_plans_.emplace(v3_key, std::move(pl)).first;
            }
            (void)it->second->run();
        };

        if (can_overlap_batch) {
            // Decode V6/V7/V8: Overlap B=2..16 TPC-only Commit behind DFlash2 Batched MME LM-head!
            const uint64_t cmt_ov_tag = use_v8_lazy_b ? 6ull : (use_v7_zw_b ? 5ull : (dec_v2->use_v5_gdn_wy ? 4ull : 3ull));
            const uint64_t cmt_ov_key = (cmt_ov_tag << 32) | v3_key;
            dflash2_->attach_deferred_commit(cmt_ov_key, uint32_t(B), std::move(emit_v3_batch), std::move(run_sync_v3));
        } else {
            run_sync_v3();
        }
        if (use_v8_lazy_b) {
            for (size_t bi = 0; bi < B; ++bi) {
                const size_t sid = size_t(slot_ids[bi]);
                dec_v2->lazy_log_cur[sid]   ^= 1u;
                dec_v2->lazy_pending_a[sid]  = uint32_t(accepted_counts[bi]);
            }
        }
    } else {
    const uint64_t dummy_hbm = any_valid_qsa_base_addr();
    std::vector<DirectPlan*> commit_ptrs;
    commit_ptrs.reserve(B);

    for (size_t bi = 0; bi < B; ++bi) {
        const auto& st = slots_[size_t(slot_ids[bi])];
        const int a = accepted_counts[bi];
        const uint64_t tmp_ple = spec_buf_.batch_tmp_ple_conv + uint64_t(bi) * spec_buf_.batch_ple_conv_stride;

        if (a == T_verified) {
            // FAST PATH (100% full acceptance on lane bi): 24-TPC pure HBM burst copy of all 30 rec + 30 conv + PLE!
            const uint64_t fc_key = (1ull << 16) | uint64_t(bi);
            auto it = batch_commit_plans_.find(fc_key);
            if (it == batch_commit_plans_.end()) {
                auto pl = std::make_unique<DirectPlan>(*rt_);
                pl->set_host_code(true);
                SobBook sb;
                const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                const uint64_t src_rec  = spec_buf_.batch_tmp_gdn_rec_bf16 + uint64_t(bi) * spec_buf_.batch_gdn_rec_stride;
                const uint64_t src_conv = spec_buf_.batch_tmp_gdn_conv     + uint64_t(bi) * spec_buf_.batch_gdn_conv_stride;
                {
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(src_rec,           DType::BF16, 8192u, 1920u),
                        t2d(dummy_hbm,         DType::BF16, 8192u, 1920u),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,   1u),
                    };
                    const std::array<int, 3> tags = {-1, ctag_fc_rec_dst(), -1};
                    add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, 1920u, 24u, -1, -1, tags, {});
                }
                {
                    const uint32_t conv_rows = uint32_t(Qwen4Dims::NUM_GDN_LAYERS) * 3u;
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(src_conv,          DType::BF16, GDN_QKV_DIM, conv_rows),
                        t2d(dummy_hbm,         DType::BF16, GDN_QKV_DIM, conv_rows),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,         1u),
                    };
                    const std::array<int, 3> tags = {-1, ctag_fc_conv_dst(), -1};
                    add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, conv_rows, 24u, -1, -1, tags, {});
                }
                {
                    const std::array<DirectTpcTensor, 3> ts = {
                        t2d(tmp_ple,           DType::BF16, HC_DIM, 9u),
                        t2d(dummy_hbm,         DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,    1u),
                    };
                    const std::array<int, 3> tags = {-1, ctag_fc_ple_dst(), -1};
                    add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts, srf_cp, 9u, 9u, -1, -1, tags, {});
                }
                pl->prepare();
                it = batch_commit_plans_.emplace(fc_key, std::move(pl)).first;
            }
            DirectPlan& pl = *it->second;
            pl.patch_addr(ctag_fc_rec_dst(),  st.gdn_rec_bf16[0]);
            pl.patch_addr(ctag_fc_conv_dst(), st.gdn_conv[0]);
            pl.patch_addr(ctag_fc_ple_dst(),  st.ple_conv);
            commit_ptrs.push_back(&pl);
        } else {
            // PARTIAL-ACCEPTANCE EXACT COMMIT on lane bi: 1-plan PLE + 30x rotating-core GDN commit (patched `a`!)
            const uint64_t pc_key = (uint64_t(T_verified) << 8) | uint64_t(bi);
            auto it = batch_commit_plans_.find(pc_key);
            if (it == batch_commit_plans_.end()) {
                auto pl = std::make_unique<DirectPlan>(*rt_);
                pl->set_host_code(true);
                SobBook sb;
                const uint32_t row_off = uint32_t(bi) * uint32_t(T_verified);
                const auto& pw = resident_.weights.layers[PLE_LAYER].ple;

                const int s_ple = sb.alloc();
                {
                    const std::array<DirectTpcTensor, 10> ts_ple = {
                        t2d(spec_buf_.ver_ple_xin + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ple_k   + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ple_v   + uint64_t(row_off) * H      * 2ull, DType::BF16, H,      uint32_t(T_verified)),
                        t2d(dummy_hbm,                                                 DType::BF16, HC_DIM, 9u),
                        t1d(pw.norm_key.addr,                                          DType::F32,  HC_DIM),
                        t1d(pw.norm_query.addr,                                        DType::F32,  HC_DIM),
                        t1d(pw.norm_conv.addr,                                         DType::F32,  HC_DIM),
                        t2d(pw.conv1d.addr,                                            DType::BF16, HC_DIM, 4u),
                        t2d(spec_buf_.ver_ple_out + uint64_t(row_off) * HC_DIM * 2ull, DType::BF16, HC_DIM, uint32_t(T_verified)),
                        t2d(tmp_ple,                                                   DType::BF16, HC_DIM, 9u),
                    };
                    const std::array<int, 10> t_tags = {-1, -1, -1, ctag_ple_conv_in(), -1, -1, -1, -1, -1, -1};
                    const std::array<uint32_t, 2> srfs_ple = {f32_bits(kEps), 1u};
                    const std::array<int, 2> s_tags = {-1, ctag_ple_srf_a()};
                    add_tpc_tr_tagged(*pl, sb, kb_.ple_decode, ts_ple, srfs_ple, 12u, 12u, -1, s_ple, t_tags, s_tags);
                }
                {
                    const std::array<DirectTpcTensor, 3> ts_cp = {
                        t2d(tmp_ple,           DType::BF16, HC_DIM, 9u),
                        t2d(dummy_hbm,         DType::BF16, HC_DIM, 9u),
                        t2d(dec_sram_.dummy_s, DType::F32,  64u,    1u),
                    };
                    const std::array<int, 3> t_tags = {-1, ctag_ple_conv_out(), -1};
                    const std::array<uint32_t, 2> srf_cp = {0u, 1u};
                    add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_gdn_commit_bf16, ts_cp, srf_cp, 9u, 9u, s_ple, -1, t_tags, {});
                }
                for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                    const int lid = (gi / 3) * 4 + (gi % 3);
                    const auto& gw = resident_.weights.layers[size_t(lid)].gdn;
                    const bool qkvz_fp8 = use_fp8_core_ && gw.qkvz.has_fp8();
                    const std::array<DirectTpcTensor, 11> ts_gc = {
                        t2d(spec_buf_.ver_qkvz[size_t(gi)]   + uint64_t(row_off) * GDN_QKVZ_DIM * 2ull, DType::BF16, GDN_QKVZ_DIM, uint32_t(T_verified)),
                        t2d(spec_buf_.ver_ab[size_t(gi)]     + uint64_t(row_off) * Qwen4Dims::GDN_AB_DIM * 2ull, DType::BF16, Qwen4Dims::GDN_AB_DIM, uint32_t(T_verified)),
                        t2d(dummy_hbm,                                                                  DType::BF16, GDN_QKV_DIM, 3u),
                        t2d(dummy_hbm,                                                                  DType::BF16, GDN_QKV_DIM, 3u),
                        t2d(gw.conv1d.addr,                                                             DType::BF16, GDN_QKV_DIM, 4u),
                        t1d(gw.neg_exp_A.addr,                                                          DType::F32,  GDN_HV),
                        t1d(gw.dt_bias.addr,                                                            DType::F32,  GDN_HV),
                        t3d(dummy_hbm,                                                                  DType::BF16, GDN_D, GDN_D, GDN_HV),
                        t3d(dummy_hbm,                                                                  DType::BF16, GDN_D, GDN_D, GDN_HV),
                        t2d(spec_buf_.ver_attn_s[size_t(gi)] + uint64_t(row_off) * 64ull * 4ull,        DType::F32,  64u, uint32_t(T_verified)),
                        t1d(qkvz_fp8 ? gw.qkvz.s_int.addr : dec_sram_.dummy_s,                          DType::F32,  GDN_QKVZ_DIM),
                    };
                    const std::array<int, 11> t_tags = {
                        -1, -1, ctag_gdn_conv(gi), ctag_gdn_conv(gi), -1, -1, -1,
                        ctag_gdn_rec(gi), ctag_gdn_rec(gi), -1, -1
                    };
                    const std::array<uint32_t, 3> srfs_gc = {1u, qkvz_fp8 ? 1u : 0u, uint32_t((gi % 3) * 8)};
                    const std::array<int, 3> s_tags = {ctag_gdn_srf_a(), -1, -1};
                    add_tpc_tr_tagged(*pl, sb, dec_v2->gdn_conv_commit_bf16, ts_gc, srfs_gc,
                                      24u, 24u, -1, -1, t_tags, s_tags);
                }
                pl->prepare();
                it = batch_commit_plans_.emplace(pc_key, std::move(pl)).first;
            }
            DirectPlan& pl = *it->second;
            pl.patch_addr(ctag_ple_conv_in(),  st.ple_conv);
            pl.patch_addr(ctag_ple_conv_out(), st.ple_conv);
            pl.patch_srf(ctag_ple_srf_a(),     uint32_t(a));
            pl.patch_srf(ctag_gdn_srf_a(),     uint32_t(a));
            for (int gi = 0; gi < int(Qwen4Dims::NUM_GDN_LAYERS); ++gi) {
                pl.patch_addr(ctag_gdn_conv(gi), st.gdn_conv[size_t(gi)]);
                pl.patch_addr(ctag_gdn_rec(gi),  st.gdn_rec_bf16[size_t(gi)]);
            }
            commit_ptrs.push_back(&pl);
        }
    }

    __sync_synchronize();
    rt_->flush_patches(commit_ptrs);
    (void)rt_->run_chain(commit_ptrs);
    }

    // Finalize Host PLE context + QSA pos + clear pending speculative flags for all B slots!
    for (size_t bi = 0; bi < B; ++bi) {
        auto& st = slots_[size_t(slot_ids[bi])];
        const int a = accepted_counts[bi];
        if (a == T_verified) {
            st.ple_ctx.commit();
        } else {
            st.ple_ctx.rollback();
            std::array<int64_t, 8 * kPleNumHeads> dummy_ids{};
            ple_host_->compute_ngram_ids(st.pending_tokens.data(), a,
                                         st.ple_ctx.ctx.data(), dummy_ids.data(), st.ple_ctx.ctx.data());
            st.ple_ctx.commit();
        }
        st.pos += uint32_t(a);
        st.gdn_bf16_synced_pos = st.pos;
        record_decode_slot_pos(get_decode_v2(rt_.get()), slot_ids[bi], st.pos);
        st.has_pending_spec    = false;
        st.pending_T           = 0u;
        st.pending_tokens.clear();
    }
    return now_us() - t0;
}


double Qwen4ModelEngine::mtp_update_and_draft_batch(std::span<const BatchMtpLaneReq> reqs,
                                                    int T_slot_in,
                                                    int K_draft,
                                                    std::vector<std::array<int32_t, 7>>& out_draft_ids) {
    const size_t B_sz = reqs.size();
    out_draft_ids.assign(B_sz, std::array<int32_t, 7>{});
    if (B_sz == 0u) return 0.0;
    if (!cfg_.allocate_mtp_kv) {
        throw std::logic_error("mtp_update_and_draft_batch: MTP KV cache not allocated (cfg.allocate_mtp_kv == false)");
    }
    if (K_draft < 1 || K_draft > 5) {
        throw std::invalid_argument("mtp_update_and_draft_batch: invalid K_draft=" + std::to_string(K_draft));
    }

    const double t0 = now_us();
    auto fallback_serial = [&]() -> double {
        for (size_t bi = 0u; bi < B_sz; ++bi) {
            const auto& r = reqs[bi];
            const int k_use = r.skip_draft ? 1 : K_draft;
            const uint64_t mh_addr = spec_buf_.ver_final_mh + uint64_t(r.lane_row_off) * HC_DIM * 2ull;
            (void)mtp_prefill_and_draft(r.slot_id, r.shifted_tokens.data(), r.n_accepted,
                                        k_use, out_draft_ids[bi].data(), mh_addr);
        }
        return now_us() - t0;
    };

    if (B_sz == 1u || B_sz > SpecRollbackBuffers::kMaxBatchLanes || !fast_decode_6c_active_) {
        return fallback_serial();
    }

    const uint32_t B      = uint32_t(B_sz);
    const uint32_t T_slot = uint32_t(T_slot_in);
    if ((T_slot != 2u && T_slot != 4u && T_slot != 6u) || (B * T_slot > SpecRollbackBuffers::kMaxSpecT)) {
        return fallback_serial();
    }

    auto* dec_v2  = get_decode_v2(rt_.get());
    auto* opt_idx = get_opt_idx_decode(rt_.get());
    if (!dec_v2 || !dec_v2->active || dec_v2->v8_mtp_batch_ops == 0ull ||
        dec_v2->moe_lpt_b64 == 0ull || dec_v2->moe_w13_c8 == 0ull || dec_v2->moe_w2_c8 == 0ull ||
        !dec_v2->use_v3_qsa_b4) {
        return fallback_serial();
    }
    const uint64_t qsa_b4_isa = (kv_dtype() == DType::F8) ? dec_v2->v3_qsa_attn_b4_f8kv : dec_v2->v3_qsa_attn_b4;
    if (qsa_b4_isa == 0ull) {
        return fallback_serial();
    }

    const uint32_t mtp_kv_cap         = cfg_.kv_cap;
    const uint32_t mtp_comp_cap       = mtp_kv_cap / QSA_IDX_RATIO;
    const uint64_t mtp_comp_align     = (mtp_comp_cap > 8192u) ? 16384ull : ((mtp_comp_cap > 4096u) ? 8192ull : 4096ull);
    const uint32_t mtp_comp_cap_alloc = static_cast<uint32_t>(align_up(mtp_comp_cap, mtp_comp_align));

    uint32_t max_mtp_pos = 0u;
    bool all_skip_draft  = true;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r = reqs[bi];
        validate_slot(r.slot_id);
        if (r.n_accepted < 1 || uint32_t(r.n_accepted) > T_slot || r.lane_row_off != int(bi * T_slot)) {
            return fallback_serial();
        }
        for (uint32_t pj = 0u; pj < bi; ++pj) {
            if (reqs[pj].slot_id == r.slot_id) return fallback_serial();
        }
        const auto& st = slots_[size_t(r.slot_id)];
        const uint32_t end_p = st.mtp_kv_pos + uint32_t(r.n_accepted) + uint32_t(r.skip_draft ? 0 : (K_draft - 1));
        if (end_p >= mtp_kv_cap) return fallback_serial();
        max_mtp_pos = std::max(max_mtp_pos, end_p);
        if (!r.skip_draft) all_skip_draft = false;
    }

    const uint32_t n_vis_max = (max_mtp_pos + 1u) / QSA_IDX_RATIO;
    uint32_t sparse_w = 0u;
    if (n_vis_max > QSA_IDX_BLOCKS) {
        if (n_vis_max <= 1024u)       sparse_w = 1024u;
        else if (n_vis_max <= 2048u)  sparse_w = 2048u;
        else if (n_vis_max <= 4096u)  sparse_w = 4096u;
        else if (n_vis_max <= 8192u)  sparse_w = 8192u;
        else if (n_vis_max <= 16384u) sparse_w = 16384u;
        else if (n_vis_max <= 32768u && B <= 8u) sparse_w = 32768u;
        else return fallback_serial();
    }
    if (sparse_w > 0u && (!opt_idx || !opt_idx->available || sparse_w > mtp_comp_cap_alloc)) {
        return fallback_serial();
    }

    if (dflash2_ && dflash2_->has_deferred_commit()) dflash2_->flush_deferred_commit();
    if (pending_mtp_commit_.active) flush_pending_mtp_commit();
    // MTP only touches `slot.mtp_*` (QSA+MoE), never GDN state — do NOT flush lazy GDN!
    ensure_sram_pins_valid(dec_v2, slots_, gdn_bf16_active_);

    const auto& mw         = resident_.weights;
    const auto& mtp        = mw.mtp;
    const auto& lw         = mtp.layer;
    const auto& qw         = lw.qsa;
    const auto& mo         = lw.moe;
    const auto& A          = dec_sram_;
    const bool  lm_fp8     = cfg_.mtp_fp8_lm_head && mw.lm_head.has_fp8();
    const int   mtp_slices = dec_v2->mtp_vocab_slices;
    const uint32_t T0_tot  = B * T_slot;
    const uint32_t R0_mme  = batch_mme_bucket(T0_tot);
    const uint32_t R_b     = batch_mme_bucket(B);
    const int n_chain_steps = all_skip_draft ? 1 : K_draft;

    // 1. Pack Step 0 tokens/positions + row_idx + Steps 1..K-1 positions into ONE `upload_batch_sync`!
    std::array<int32_t, 64> step0_toks{};
    std::array<int32_t, 64> step0_pos{};
    std::array<int32_t, 16> row_idx{};
    std::array<std::array<int32_t, 16>, 5> stepk_pos{};
    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r  = reqs[bi];
        const auto& st = slots_[size_t(r.slot_id)];
        const uint32_t ci = uint32_t(r.n_accepted);
        row_idx[bi] = int32_t(bi * T_slot + ci - 1u);
        for (uint32_t j = 0u; j < T_slot; ++j) {
            const uint32_t row = bi * T_slot + j;
            step0_toks[row] = (j < ci) ? r.shifted_tokens[j] : r.shifted_tokens[ci - 1u];
            step0_pos[row]  = (j < ci) ? int32_t(st.mtp_kv_pos + j) : -1;
        }
        for (int k = 1; k < n_chain_steps; ++k) {
            stepk_pos[size_t(k)][bi] = r.skip_draft ? -1 : int32_t(st.mtp_kv_pos + ci + uint32_t(k - 1));
        }
    }
    for (uint32_t t = T0_tot; t < R0_mme; ++t) {
        step0_toks[t] = step0_toks[T0_tot - 1u];
        step0_pos[t]  = -1;
    }
    for (int k = 1; k < n_chain_steps; ++k) {
        for (uint32_t bi = B; bi < R_b; ++bi) stepk_pos[size_t(k)][bi] = -1;
    }

    const uint64_t row_idx_addr = A.mtp_draft_toks + 5ull * 256ull;
    std::vector<DirectRuntime::UploadSpan> ups;
    ups.reserve(size_t(n_chain_steps) + 3u);
    ups.push_back({step0_toks.data(), A.tok_ids_in,    uint64_t(T0_tot) * 4ull});
    ups.push_back({step0_pos.data(),  A.mtp_pos_slots, uint64_t(R0_mme) * 4ull});
    ups.push_back({row_idx.data(),    row_idx_addr,    uint64_t(B) * 4ull});
    for (int k = 1; k < n_chain_steps; ++k) {
        ups.push_back({stepk_pos[size_t(k)].data(), A.mtp_pos_slots + uint64_t(k) * 256ull, uint64_t(R_b) * 4ull});
    }
    rt_->upload_batch_sync(ups);

    // Per-lane MTP KV patch tags (disjoint, patched only when `bound_sids` changes!)
    auto mtag_k       = [](uint32_t bi) noexcept -> int { return 1  + int(bi); };
    auto mtag_v       = [](uint32_t bi) noexcept -> int { return 17 + int(bi); };
    auto mtag_raw     = [](uint32_t bi) noexcept -> int { return 33 + int(bi); };
    auto mtag_comp    = [](uint32_t bi) noexcept -> int { return 49 + int(bi); };
    auto mtag_comp_t1 = [](uint32_t bi) noexcept -> int { return 65 + int(bi); };

    const uint64_t dummy_hbm_addr = slots_[size_t(reqs[0].slot_id)].mtp_k;
    const bool hc1_dn_fp8 = cfg_.use_fp8_hc_down && use_fp8_core_ && lw.attn_hc.down.has_fp8();
    const bool hc2_dn_fp8 = cfg_.use_fp8_hc_down && use_fp8_core_ && lw.mlp_hc.down.has_fp8();
    const bool qkv_fp8    = use_fp8_core_ && qw.qkv.has_fp8();
    const bool qsa_o_f8   = cfg_.use_fp8_out_fused && use_fp8_core_ && qw.o.has_fp8();
    const bool sh13_bf16  = mo.sh_w13.has_bf16();
    const bool sh13_fp8   = !sh13_bf16 && mo.sh_w13.has_fp8();
    const uint64_t hcs_isa = (dec_v2->use_v8_hc_lut && dec_v2->v8_hc_silu_div4 != 0ull)
        ? dec_v2->v8_hc_silu_div4 : kb_.hc_silu_div4;

    auto get_or_build_step_plan = [&](int step_k) -> DecodeV2Bank::CachedBatchMtpPlan& {
        const bool is_step0    = (step_k == 0);
        const uint32_t T_step  = is_step0 ? T_slot : 1u;
        const uint32_t T_tot   = B * T_step;
        const uint32_t R_mme   = batch_mme_bucket(T_tot);
        const uint32_t S       = T_tot * MOE_TOPK;
        const std::string rtag = "_R" + std::to_string(R_mme);
        const std::string rtag_b = "_R" + std::to_string(R_b);

        const uint64_t pkey = (uint64_t(B) & 0x1Full) |
                              ((uint64_t(T_step) & 0xFu) << 5) |
                              ((uint64_t(step_k) & 0x7u) << 9) |
                              ((encode_sparse_w_tier(sparse_w) & 0x1Full) << 12) |
                              ((uint64_t(mtp_slices) & 0x7u) << 17) |
                              ((lm_fp8 ? 1ull : 0ull) << 20);
        auto it = dec_v2->batch_mtp_plans.find(pkey);
        if (it != dec_v2->batch_mtp_plans.end()) {
            return it->second;
        }

        const uint64_t pos_addr     = A.mtp_pos_slots + uint64_t(step_k) * 256ull;
        const uint64_t tok_in_addr  = is_step0 ? A.tok_ids_in : (A.mtp_draft_toks + uint64_t(step_k - 1) * 256ull);
        const uint64_t tok_out_addr = A.mtp_draft_toks + uint64_t(step_k) * 256ull;
        const uint64_t h_in_addr    = is_step0 ? spec_buf_.ver_final_mh : A.mtp_h_in;

        auto pl = std::make_unique<DirectPlan>(*rt_);
        SobBook sb;

        // 0. Batched GPU Embed Gather + zero `attn_gated[r]` for `pos < 0` padding rows!
        const int s_emb = sb.alloc();
        {
            const uint32_t np = (T_tot <= 4u) ? 4u : ((T_tot <= 12u) ? 2u : 1u);
            const std::array<DirectTpcTensor, 7> ts_emb = {
                t1d(tok_in_addr,          DType::I32,  T_tot),
                t2d(mw.embed_tokens.addr, DType::BF16, H, V),
                t1d(pos_addr,             DType::I32,  T_tot),
                t2d(A.dummy_s,            DType::BF16, HC_DIM, 1u),
                t2d(A.dummy_s,            DType::BF16, HC_DIM, 1u),
                t2d(A.mtp_e_init,         DType::BF16, H, T_tot),
                t2d(A.attn_gated,         DType::BF16, Qwen4Dims::QSA_Q_DIM, T_tot),
            };
            const std::array<uint32_t, 3> srf_emb = {0u /*op=embed*/, 1u | 2u /*clamp_oob + zero_pad*/, np};
            add_tpc_tr(*pl, sb, dec_v2->v8_mtp_batch_ops, ts_emb, srf_emb, T_tot * np, 24u, -1, s_emb);
        }

        // 1. MTP pre_norm (grouped=1) -> fc_emb + fc_hid -> add_bcast -> x_res_a
        const int s_pn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts_pn = {
                t2d(A.mtp_e_init,             DType::BF16, H,      T_tot),
                t2d(h_in_addr,                DType::BF16, HC_DIM, T_tot),
                t1d(mtp.pre_fc_norm_emb.addr, DType::F32,  H),
                t1d(mtp.pre_fc_norm_hid.addr, DType::F32,  HC_DIM),
                t2d(A.mtp_e_norm,             DType::BF16, H,      T_tot),
                t2d(A.mtp_h_norm,             DType::BF16, HC_DIM, T_tot),
            };
            const std::array<uint32_t, 3> srf_pn = {1u, f32_bits(kEps), 24u};
            add_tpc_tr(*pl, sb, kb_.mtp_pre_norm, ts_pn, srf_pn, 24u, 24u, s_emb, s_pn);
        }
        const int s_fc = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_bf16" + rtag),    A.mtp_e_norm, mtp.fc_emb.addr, A.mtp_e_proj, s_pn, s_fc);
        add_mme_tr(*pl, sb, mme_.get("mtp_fc_4x_bf16" + rtag), A.mtp_h_norm, mtp.fc_hid.addr, A.mtp_h_proj, -1,   s_fc);
        const int s_ab = sb.alloc();
        {
            const std::array<DirectTpcTensor, 3> ts_ab = {
                t2d(A.mtp_e_proj, DType::BF16, H,      T_tot),
                t2d(A.mtp_h_proj, DType::BF16, HC_DIM, T_tot),
                t2d(A.x_res_a,    DType::BF16, HC_DIM, T_tot),
            };
            const std::array<uint32_t, 1> srf_ab = {24u};
            add_tpc_tr(*pl, sb, kb_.mtp_add_bcast, ts_ab, srf_ab, 24u, 24u, s_fc, s_ab);
        }

        // 2. mtp.L0 attn_hc
        const int s_hc1_n = sb.alloc();
        {
            const bool bp = !hc1_dn_fp8;
            const uint32_t fl = 2u | (hc1_dn_fp8 ? 4u : 0u) | (bp ? 16u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(A.x_res_a,            DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,          DType::BF16, H,      R_mme),
                t2d(A.alpha,              DType::F32,  64u,    R_mme),
                t1d(lw.attn_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(A.dummy_s,            DType::F32,  H),
                t2d(A.x_res_a,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,             DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,          DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,           DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(1.0f), fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T_tot) : T_tot, 24u, s_ab, s_hc1_n);
        }
        const int s_hc1_dn = sb.alloc();
        const int s_hc1_up = sb.alloc();
        if (hc1_dn_fp8) {
            add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), A.x_norm_f8, lw.attn_hc.down.w.addr, A.z_low, s_hc1_n, s_hc1_dn);
        } else {
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), A.x_norm, lw.attn_hc.down.bf16.addr, A.z_low, s_hc1_n, s_hc1_dn);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(lw.attn_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(*pl, sb, kb_.hc_inj_alpha, ts_inj, srf_inj, T_tot, 24u, s_hc1_n, s_hc1_up);
        }
        const int s_hc1_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
                t1d(hc1_dn_fp8 ? lw.attn_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc1_dn_fp8 ? 1u : 0u};
            add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, T_tot, 24u, s_hc1_dn, s_hc1_si);
        }
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), A.z_low, lw.attn_hc.up.bf16.addr, A.hc_up, s_hc1_si, s_hc1_up);
        const int s_hc1_mx = sb.alloc();
        {
            const bool tp = !qkv_fp8;
            const uint32_t fl = (qkv_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,   DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,  DType::BF16, HC_DIM, R_mme),
                t2d(A.dummy_s, DType::F32,  64u,    R_mme),
                t1d(A.dummy_s, DType::F32,  HC_DIM),
                t2d(A.u_bf16,  DType::BF16, H,      R_mme),
                t2d(A.u_f8,    DType::F8,   H,      R_mme),
                t2d(A.u_s,     DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * T_tot) : T_tot, 24u, s_hc1_up, s_hc1_mx);
        }

        // 3. mtp.L0 Batched QSA (per-lane patched `opt_dec_qsa_pre` + optional sparse indexer + 4-lane QSA attn!)
        const int s_qkv = sb.alloc();
        if (qkv_fp8) {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_f8" + rtag), A.u_f8, qw.qkv.w.addr, A.qkvg, s_hc1_mx, s_qkv);
        } else {
            add_mme_tr(*pl, sb, mme_.get("qsa_qkvg_bf16" + rtag), A.u_bf16, qw.qkv.bf16.addr, A.qkvg, s_hc1_mx, s_qkv);
        }
        add_mme_tr(*pl, sb, mme_.get("qsa_idx_qk_bf16" + rtag), A.u_bf16, qw.idx_qk.addr, A.idx_qk, -1, s_qkv);

        const uint64_t q_grp_lane_bytes = uint64_t(T_step) * QSA_HQ * QSA_D * 2ull;
        const uint64_t idx_q_lane_bytes = uint64_t(T_step) * QSA_IDX_HQ * QSA_IDX_D * 2ull;
        const int s_pre = sb.alloc();
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint32_t row_off = bi * T_step;
            const uint64_t qkvg_b  = A.qkvg   + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
            const uint64_t pos_b   = pos_addr + uint64_t(row_off) * 4ull;
            const uint64_t qgrp_b  = A.q_grp  + uint64_t(bi) * q_grp_lane_bytes;
            const uint64_t iqk_b   = A.idx_qk + uint64_t(row_off) * Qwen4Dims::QSA_IDX_QK_DIM * 2ull;
            const uint64_t iq_b    = A.idx_q  + uint64_t(bi) * idx_q_lane_bytes;
            const uint64_t us_b    = A.u_s    + uint64_t(row_off) * 64ull * 4ull;

            const std::array<DirectTpcTensor, 16> ts_pre = {
                t2d(qkvg_b,             DType::BF16, QSA_QKV_G_DIM, T_step),
                t1d(qw.q_norm.addr,     DType::F32,  QSA_D),
                t1d(qw.k_norm.addr,     DType::F32,  QSA_D),
                t2d(d_rope_.addr(),     DType::F32,  QSA_ROPE_DIM,  cfg_.kv_cap),
                t1d(pos_b,              DType::I32,  T_step),
                t4d(qgrp_b,             DType::BF16, QSA_D, QSA_GRP, T_step, QSA_HKV),
                t3d(dummy_hbm_addr,     kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t3d(dummy_hbm_addr,     kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                t2d(iqk_b,              DType::BF16, Qwen4Dims::QSA_IDX_QK_DIM, T_step),
                t1d(qw.idx_q_norm.addr, DType::F32,  QSA_IDX_D),
                t1d(qw.idx_k_norm.addr, DType::F32,  QSA_IDX_D),
                t3d(iq_b,               DType::BF16, QSA_IDX_D, QSA_IDX_HQ, T_step),
                t2d(dummy_hbm_addr,     DType::BF16, QSA_IDX_D, mtp_kv_cap),
                t2d(dummy_hbm_addr,     DType::BF16, QSA_IDX_D, mtp_comp_cap),
                t2d(us_b,               DType::F32,  64u, T_step),
                t1d(qkv_fp8 ? qw.qkv.s.addr : A.dummy_s, DType::F32, QSA_QKV_G_DIM),
            };
            const std::array<int, 16> pre_tags = {
                -1, -1, -1, -1, -1, -1,
                mtag_k(bi), mtag_v(bi),
                -1, -1, -1, -1,
                mtag_raw(bi), mtag_comp(bi),
                -1, -1
            };
            const std::array<uint32_t, 2> srf_pre = {f32_bits(kEps), 1u | (qkv_fp8 ? 2u : 0u) | 4u};
            add_tpc_tr_tagged(*pl, sb, kb_.opt_dec_qsa_pre, ts_pre, srf_pre,
                              24u * T_step, 24u, (bi == 0u) ? s_qkv : -1, s_pre, pre_tags, {});
        }

        int s_pre_attn = s_pre;
        if (sparse_w > 0u) {
            const uint64_t dots_buf[2] = { A.idx_dots, A.idx_dots + 1024ull * 1024ull };
            const uint32_t R_idx = (T_step == 6u && !opt_idx->mme_idx.has("idx_score_bf16_R6_W" + std::to_string(std::min(sparse_w, 16384u))))
                                       ? 8u : T_step;
            if (sparse_w <= 16384u) {
                const std::string mn = "idx_score_bf16_R" + std::to_string(R_idx) + "_W" + std::to_string(sparse_w);
                const auto& m_idx = opt_idx->mme_idx.get(mn);
                const uint64_t lane_dots_bytes  = uint64_t(T_step) * QSA_IDX_HQ * sparse_w * 2ull;
                const uint64_t total_dots_bytes = uint64_t(B) * lane_dots_bytes;
                const bool use_v7_idx = (dec_v2->use_v7_idx_batch && R_idx == T_step &&
                                         total_dots_bytes <= 2ull * 1024ull * 1024ull);
                if (use_v7_idx) {
                    const int s_idx_mme = sb.alloc();
                    const int s_idx_all = sb.alloc();
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint64_t iq_b   = A.idx_q    + uint64_t(bi) * idx_q_lane_bytes;
                        const uint64_t dots_b = A.idx_dots + uint64_t(bi) * lane_dots_bytes;
                        const int w_sob = (bi == 0u) ? s_pre : -1;
                        pl->add_mme(m_idx, iq_b, dummy_hbm_addr, dots_b, 0,
                                    w_sob, sb.get(w_sob), s_idx_mme,
                                    {-1, mtag_comp(bi), -1, -1});
                        sb.add(s_idx_mme, m_idx.signal_count);
                    }
                    const std::array<DirectTpcTensor, 8> ts = {
                        t3d(A.idx_dots, DType::BF16, sparse_w, QSA_IDX_HQ, T_tot),
                        t1d(pos_addr,   DType::I32,  T_tot),
                        t2d(A.dummy_s,  DType::F32,  QSA_IDX_HQ, T_tot),
                        t1d(A.dummy_s,  DType::F32,  sparse_w),
                        t2d(A.blk_ids,  DType::I32,  QSA_IDX_BLOCKS, T_tot),
                        t1d(A.sel_lens, DType::I32,  T_tot),
                        t2d(A.blk_mask, DType::I32,  1u, T_tot),
                        t1d(A.dummy_s,  DType::I32,  64u),
                    };
                    const std::array<uint32_t, 2> srfs = {f32_bits(kIdxScale), 2u};
                    add_tpc_tr(*pl, sb, opt_idx->single_topk, ts, srfs, T_tot, 24u, s_idx_mme, s_idx_all);
                    s_pre_attn = s_idx_all;
                } else {
                    int buf_free[2] = { s_pre, s_pre };
                    const int s_idx_all = sb.alloc();
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const int buf_i = int(bi & 1u);
                        const uint32_t row_off = bi * T_step;
                        const uint64_t iq_b    = A.idx_q    + uint64_t(bi) * idx_q_lane_bytes;
                        const uint64_t pos_b   = pos_addr   + uint64_t(row_off) * 4ull;
                        const uint64_t blks_b  = A.blk_ids  + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                        const uint64_t slen_b  = A.sel_lens + uint64_t(row_off) * 4ull;
                        const uint64_t bmsk_b  = A.blk_mask + uint64_t(row_off) * 4ull;

                        const int s_md = sb.alloc();
                        pl->add_mme(m_idx, iq_b, dummy_hbm_addr, dots_buf[buf_i], 0,
                                    buf_free[buf_i], sb.get(buf_free[buf_i]), s_md,
                                    {-1, mtag_comp(bi), -1, -1});
                        sb.add(s_md, m_idx.signal_count);

                        const bool is_tail = (bi + 2u >= B);
                        const int s_sel = is_tail ? s_idx_all : sb.alloc();
                        const std::array<DirectTpcTensor, 8> ts = {
                            t3d(dots_buf[buf_i], DType::BF16, sparse_w, QSA_IDX_HQ, T_step),
                            t1d(pos_b,           DType::I32,  T_step),
                            t2d(A.dummy_s,       DType::F32,  QSA_IDX_HQ, T_step),
                            t1d(A.dummy_s,       DType::F32,  sparse_w),
                            t2d(blks_b,          DType::I32,  QSA_IDX_BLOCKS, T_step),
                            t1d(slen_b,          DType::I32,  T_step),
                            t2d(bmsk_b,          DType::I32,  1u, T_step),
                            t1d(A.dummy_s,       DType::I32,  64u),
                        };
                        const std::array<uint32_t, 2> srfs = {f32_bits(kIdxScale), 2u};
                        add_tpc_tr(*pl, sb, opt_idx->single_topk, ts, srfs, T_step, 24u, s_md, s_sel);
                        buf_free[buf_i] = s_sel;
                    }
                    s_pre_attn = s_idx_all;
                }
            } else {
                constexpr uint32_t W_mt  = 16384u;
                constexpr uint32_t N_cap = 32768u;
                const std::string mn = "idx_score_bf16_R" + std::to_string(R_idx) + "_W16384";
                const auto& m_idx = opt_idx->mme_idx.get(mn);
                int prev_lane_s = s_pre;
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint32_t row_off = bi * T_step;
                    const uint64_t iq_b    = A.idx_q    + uint64_t(bi) * idx_q_lane_bytes;
                    const uint64_t pos_b   = pos_addr   + uint64_t(row_off) * 4ull;
                    const uint64_t blks_b  = A.blk_ids  + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                    const uint64_t slen_b  = A.sel_lens + uint64_t(row_off) * 4ull;
                    const uint64_t bmsk_b  = A.blk_mask + uint64_t(row_off) * 4ull;

                    const int s_rd_both = sb.alloc();
                    for (uint32_t tl = 0u; tl < 2u; ++tl) {
                        const int s_md = sb.alloc();
                        const int b_tag = (tl == 0u) ? mtag_comp(bi) : mtag_comp_t1(bi);
                        pl->add_mme(m_idx, iq_b, dummy_hbm_addr, dots_buf[tl], 0,
                                    prev_lane_s, sb.get(prev_lane_s), s_md,
                                    {-1, b_tag, -1, -1});
                        sb.add(s_md, m_idx.signal_count);

                        const std::array<DirectTpcTensor, 5> rts = {
                            t3d(dots_buf[tl], DType::BF16, W_mt, QSA_IDX_HQ, T_step),
                            t1d(pos_b,        DType::I32,  T_step),
                            t2d(A.dummy_s,    DType::F32,  QSA_IDX_HQ, T_step),
                            t1d(A.dummy_s,    DType::F32,  W_mt),
                            t2d(A.idx_scores, DType::BF16, N_cap, T_step),
                        };
                        const std::array<uint32_t, 3> rsr = {f32_bits(kIdxScale), tl * W_mt, 0u};
                        add_tpc_tr(*pl, sb, opt_idx->reduce_u16, rts, rsr, T_step * 32u, 24u, s_md, s_rd_both);
                    }
                    const int s_sel = sb.alloc();
                    const std::array<DirectTpcTensor, 5> tts = {
                        t2d(A.idx_scores, DType::BF16, N_cap, T_step),
                        t1d(pos_b,        DType::I32,  T_step),
                        t2d(blks_b,       DType::I32,  QSA_IDX_BLOCKS, T_step),
                        t1d(slen_b,       DType::I32,  T_step),
                        t2d(bmsk_b,       DType::I32,  1u, T_step),
                    };
                    const std::array<uint32_t, 1> tsr = {2u};
                    add_tpc_tr(*pl, sb, opt_idx->topk_u16, tts, tsr, T_step, 24u, s_rd_both, s_sel);
                    prev_lane_s = s_sel;
                }
                s_pre_attn = prev_lane_s;
            }
        }

        const int s_att = sb.alloc();
        const bool use_b4_split = (T_step == 1u && sparse_w > 0u && kv_dtype() == DType::F8 &&
                                   dec_v2->v3_qsa_split_b4_f8kv != 0ull && dec_v2->qsa_merge != 0ull && B <= 8u);
        if (use_b4_split) {
            const uint32_t n_splits  = (B <= 2u) ? 6u : ((B == 3u) ? 4u : 3u);
            const uint64_t rk_po_sz  = uint64_t(QSA_D) * QSA_GRP * n_splits * 4ull;
            const uint64_t rk_pml_sz = uint64_t(QSA_GRP) * n_splits * 4ull;
            const uint64_t po_total  = align_up(uint64_t(2u * T_tot) * rk_po_sz, 256ull);
            const uint64_t pml_total = align_up(uint64_t(2u * T_tot) * rk_pml_sz, 256ull);
            const uint64_t po_base   = A.idx_dots;
            const uint64_t pm_base   = po_base + po_total;
            const uint64_t pl_base   = pm_base + pml_total;

            const int s_sp = sb.alloc();
            for (uint32_t bi0 = 0u; bi0 < B; bi0 += 4u) {
                const uint32_t nl      = std::min(4u, B - bi0);
                const uint32_t row_off = bi0 * T_step;
                const uint32_t nl_rows = nl * T_step;
                const uint32_t rk_off  = 2u * row_off;
                const uint64_t qgrp_c  = A.q_grp    + uint64_t(bi0) * q_grp_lane_bytes;
                const uint64_t pos_c   = pos_addr   + uint64_t(row_off) * 4ull;
                const uint64_t blks_c  = A.blk_ids  + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t po_c    = po_base    + uint64_t(rk_off) * rk_po_sz;
                const uint64_t pm_c    = pm_base    + uint64_t(rk_off) * rk_pml_sz;
                const uint64_t pl_c    = pl_base    + uint64_t(rk_off) * rk_pml_sz;

                const std::array<DirectTpcTensor, 14> ts_sp = {
                    t4d(qgrp_c,         DType::BF16, QSA_D, QSA_GRP, T_step * QSA_HKV, nl),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t1d(pos_c,          DType::I32,  nl_rows),
                    t2d(blks_c,         DType::I32,  QSA_IDX_BLOCKS, nl_rows),
                    t4d(po_c,           DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * nl_rows),
                    t3d(pm_c,           DType::F32,  QSA_GRP, n_splits, 2u * nl_rows),
                    t3d(pl_c,           DType::F32,  QSA_GRP, n_splits, 2u * nl_rows),
                };
                auto kt = [&](uint32_t j) -> int { return (j < nl) ? mtag_k(bi0 + j) : -1; };
                auto vt = [&](uint32_t j) -> int { return (j < nl) ? mtag_v(bi0 + j) : -1; };
                const std::array<int, 14> sp_tags = {
                    -1, kt(0), vt(0), kt(1), vt(1), kt(2), vt(2), kt(3), vt(3),
                    -1, -1, -1, -1, -1
                };
                const std::array<uint32_t, 5> srf_sp = {
                    f32_bits(kQsaScale), n_splits, (sparse_w > 0u) ? 1u : 0u, T_step, nl
                };
                const uint32_t work = nl * 2u * T_step * n_splits;
                add_tpc_tr_tagged(*pl, sb, dec_v2->v3_qsa_split_b4_f8kv, ts_sp, srf_sp,
                                  work, std::min(24u, work), (bi0 == 0u) ? s_pre_attn : -1, s_sp, sp_tags, {});
            }
            const std::array<DirectTpcTensor, 6> ts_mg = {
                t4d(po_base,         DType::F32,  QSA_D, QSA_GRP, n_splits, 2u * T_tot),
                t3d(pm_base,         DType::F32,  QSA_GRP, n_splits, 2u * T_tot),
                t3d(pl_base,         DType::F32,  QSA_GRP, n_splits, 2u * T_tot),
                t2d(A.qkvg,          DType::BF16, QSA_QKV_G_DIM, T_tot),
                t2d(A.attn_gated,    DType::BF16, Qwen4Dims::QSA_Q_DIM, T_tot),
                t2d(A.attn_gated_f8, DType::F8,   Qwen4Dims::QSA_Q_DIM, T_tot),
            };
            const std::array<uint32_t, 3> srf_mg = {n_splits, 1u, f32_bits(qsa_o_f8 ? 16.0f : 0.0f)};
            add_tpc_tr(*pl, sb, dec_v2->qsa_merge, ts_mg, srf_mg, 16u * T_tot, 24u, s_sp, s_att);
        } else {
            const uint32_t lane_step = (T_step == 4u && B >= 5u) ? 3u : 4u;
            for (uint32_t bi0 = 0u; bi0 < B; bi0 += lane_step) {
                const uint32_t nl      = std::min(lane_step, B - bi0);
                const uint32_t row_off = bi0 * T_step;
                const uint32_t nl_rows = nl * T_step;
                const uint64_t qgrp_c  = A.q_grp         + uint64_t(bi0) * q_grp_lane_bytes;
                const uint64_t qkvg_c  = A.qkvg          + uint64_t(row_off) * QSA_QKV_G_DIM * 2ull;
                const uint64_t pos_c   = pos_addr        + uint64_t(row_off) * 4ull;
                const uint64_t blks_c  = A.blk_ids       + uint64_t(row_off) * QSA_IDX_BLOCKS * 4ull;
                const uint64_t ag_c    = A.attn_gated    + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM * 2ull;
                const uint64_t ag_f8_c = A.attn_gated_f8 + uint64_t(row_off) * Qwen4Dims::QSA_Q_DIM;

                const std::array<DirectTpcTensor, 14> ts_att = {
                    t4d(qgrp_c,         DType::BF16, QSA_D, QSA_GRP, T_step * QSA_HKV, nl),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t3d(dummy_hbm_addr, kv_dtype(),  QSA_D, mtp_kv_cap, QSA_HKV),
                    t2d(qkvg_c,         DType::BF16, QSA_QKV_G_DIM, nl_rows),
                    t1d(pos_c,          DType::I32,  nl_rows),
                    t2d(blks_c,         DType::I32,  QSA_IDX_BLOCKS, nl_rows),
                    t2d(ag_c,           DType::BF16, Qwen4Dims::QSA_Q_DIM, nl_rows),
                    t2d(ag_f8_c,        DType::F8,   Qwen4Dims::QSA_Q_DIM, nl_rows),
                };
                auto kt = [&](uint32_t j) -> int { return (j < nl) ? mtag_k(bi0 + j) : -1; };
                auto vt = [&](uint32_t j) -> int { return (j < nl) ? mtag_v(bi0 + j) : -1; };
                const std::array<int, 14> att_tags = {
                    -1, kt(0), vt(0), kt(1), vt(1), kt(2), vt(2), kt(3), vt(3),
                    -1, -1, -1, -1, -1
                };
                const uint32_t b4_flags = ((sparse_w > 0u) ? 1u : 0u) | 2u /*apply_gate*/;
                const std::array<uint32_t, 5> srf_att = {
                    f32_bits(kQsaScale), b4_flags, f32_bits(qsa_o_f8 ? 16.0f : 0.0f), T_step, nl
                };
                const uint32_t work = nl * 2u * T_step;
                add_tpc_tr_tagged(*pl, sb, qsa_b4_isa, ts_att, srf_att,
                                  work, std::min(24u, work), (bi0 == 0u) ? s_pre_attn : -1, s_att, att_tags, {});
            }
        }

        const int s_qo = sb.alloc();
        if (qsa_o_f8) {
            add_mme_tr(*pl, sb, mme_.get("qsa_o_f8" + rtag), A.attn_gated_f8, qw.o.w.addr, A.block_out, s_att, s_qo);
        } else {
            add_mme_tr(*pl, sb, mme_.get("qsa_o_bf16" + rtag), A.attn_gated, qw.o.bf16.addr, A.block_out, s_att, s_qo);
        }

        // 4. mtp.L0 mlp_hc + Decode-V2/V8 Batched MoE (`moe_lpt_b64` + V8 LUT `moe_w13_c8` + `moe_w2_c8`)
        const int s_hc2_n = sb.alloc();
        {
            const bool bp = !hc2_dn_fp8;
            const uint32_t fl = 1u | 2u | (hc2_dn_fp8 ? 4u : 0u) | (qsa_o_f8 ? 8u : 0u) | (bp ? 16u : 0u);
            const std::array<DirectTpcTensor, 9> ts = {
                t2d(A.x_res_a,           DType::BF16, HC_DIM, R_mme),
                t2d(A.block_out,         DType::BF16, H,      R_mme),
                t2d(A.alpha,             DType::F32,  64u,    R_mme),
                t1d(lw.mlp_hc.norm.addr, DType::F32,  HC_DIM),
                t1d(qsa_o_f8 ? qw.o.s.addr : A.dummy_s, DType::F32, H),
                t2d(A.x_res_b,           DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,            DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm_f8,         DType::F8,   HC_DIM, R_mme),
                t2d(A.x_norm_s,          DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(kEps), f32_bits(qsa_o_f8 ? 0.0625f : 1.0f), fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_comb_norm, ts, srfs, bp ? (4u * T_tot) : T_tot, 24u, s_qo, s_hc2_n);
        }
        const int s_hc2_dn = sb.alloc();
        const int s_hc2_up = sb.alloc();
        if (hc2_dn_fp8) {
            add_mme_tr(*pl, sb, mme_.get("hc_down_f8" + rtag), A.x_norm_f8, lw.mlp_hc.down.w.addr, A.z_low, s_hc2_n, s_hc2_dn);
        } else {
            add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag), A.x_norm, lw.mlp_hc.down.bf16.addr, A.z_low, s_hc2_n, s_hc2_dn);
        }
        {
            const std::array<DirectTpcTensor, 3> ts_inj = {
                t2d(A.x_norm,           DType::BF16, HC_DIM, R_mme),
                t2d(lw.mlp_hc.inj.addr, DType::BF16, HC_DIM, 4u),
                t2d(A.alpha,            DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 2> srf_inj = {f32_bits(0.25f), f32_bits(2.0f)};
            add_tpc_tr(*pl, sb, kb_.hc_inj_alpha, ts_inj, srf_inj, T_tot, 24u, s_hc2_n, s_hc2_up);
        }
        const int s_hc2_si = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.x_norm_s, DType::F32,  64u,        R_mme),
                t1d(hc2_dn_fp8 ? lw.mlp_hc.down.s_int.addr : A.dummy_s, DType::F32, HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_mme),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_mme),
                t2d(A.dummy_s,  DType::F32,  64u,        R_mme),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), hc2_dn_fp8 ? 1u : 0u};
            add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, T_tot, 24u, s_hc2_dn, s_hc2_si);
        }
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag), A.z_low, lw.mlp_hc.up.bf16.addr, A.hc_up, s_hc2_si, s_hc2_up);
        const int s_hc2_mx = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,   DType::BF16, HC_DIM, R_mme),
                t2d(A.x_norm,  DType::BF16, HC_DIM, R_mme),
                t2d(A.dummy_s, DType::F32,  64u,    R_mme),
                t1d(A.dummy_s, DType::F32,  HC_DIM),
                t2d(A.u_bf16,  DType::BF16, H,      R_mme),
                t2d(A.u_f8,    DType::F8,   H,      R_mme),
                t2d(A.u_s,     DType::F32,  64u,    R_mme),
            };
            const std::array<uint32_t, 1> srfs = {2u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, T_tot, 24u, s_hc2_up, s_hc2_mx);
        }

        const int s_router = sb.alloc();
        const int s_rt_sh  = sb.alloc();
        const int s_lpt    = sb.alloc();
        const int s_g1     = sb.alloc();
        const int s_mrd    = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("router_bf16" + rtag), A.u_bf16, mo.router.addr, A.router_logits, s_hc2_mx, s_router);
        if (sh13_fp8) {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_f8" + rtag), A.u_f8, mo.sh_w13.w.addr, A.sh_gu_raw, -1, s_rt_sh);
        } else {
            add_mme_tr(*pl, sb, mme_.get("sh_w13_bf16" + rtag), A.u_bf16, mo.sh_w13.bf16.addr, A.sh_gu, -1, s_rt_sh);
        }
        {
            const std::array<DirectTpcTensor, 7> ts_p1 = {
                t2d(A.router_logits, DType::F32,  MOE_E, T_tot),
                t2d(A.u_bf16,        DType::BF16, H,     T_tot),
                t1d(mo.sh_gate.addr, DType::F32,  H),
                t2d(A.sh_gu,         DType::BF16, Qwen4Dims::MOE_SH_2I, T_tot),
                t2d(A.topk_ids,      DType::I32,  MOE_TOPK, T_tot),
                t2d(A.topk_wts,      DType::F32,  MOE_TOPK, T_tot),
                t2d(A.sh_act,        DType::BF16, MOE_SH_I, T_tot),
            };
            const std::array<uint32_t, 1> srf_p1 = {0u};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_route_p1, ts_p1, srf_p1, T_tot, 24u, s_router, s_rt_sh);
        }
        {
            const uint64_t lpt_isa = (T_tot <= 8u && dec_v2->moe_route_lpt != 0ull)
                                         ? dec_v2->moe_route_lpt
                                         : dec_v2->moe_lpt_b64;
            const std::array<DirectTpcTensor, 10> ts_lpt = {
                t1d(A.topk_ids,                                  DType::I32,  S),
                t2d(A.u_bf16,                                    DType::BF16, H, T_tot),
                t1d(mo.sh_gate.addr,                             DType::F32,  H),
                t2d(sh13_fp8 ? A.sh_gu_raw : A.sh_gu,            DType::BF16, Qwen4Dims::MOE_SH_2I, T_tot),
                t2d(sh13_fp8 ? A.u_s : A.dummy_s,                DType::F32,  64u, T_tot),
                t1d(sh13_fp8 ? mo.sh_w13.s_int.addr : A.dummy_s, DType::F32,  Qwen4Dims::MOE_SH_2I),
                t1d(A.slot_rank,                                 DType::I32,  S),
                t1d(A.src_rows,                                  DType::I32,  S),
                t1d(A.chunks,                                    DType::I32,  S + 1u),
                t2d(A.sh_act,                                    DType::BF16, MOE_SH_I, T_tot),
            };
            const uint32_t mc_eff = (dec_v2->v2_moe_max_chunk > 0)
                                        ? uint32_t(dec_v2->v2_moe_max_chunk)
                                        : ((T_tot > 32u) ? 4u : 3u);
            const std::array<uint32_t, 3> srf_lpt = {T_tot, 1u | (sh13_fp8 ? 2u : 0u), mc_eff};
            add_tpc_tr(*pl, sb, lpt_isa, ts_lpt, srf_lpt, 1u + T_tot, 24u, s_rt_sh, s_lpt);
        }
        add_mme_tr(*pl, sb, mme_.get("sh_w2_bf16" + rtag), A.sh_act, mo.sh_w2.bf16.addr, A.sh_out, s_lpt, s_mrd);
        {
            const std::array<DirectTpcTensor, 8> t_c8 = {
                t2d(A.u_f8,        DType::F8,  H, T_tot),
                t1d(A.chunks,      DType::I32, S + 1u),
                t1d(A.src_rows,    DType::I32, S),
                t3d(mo.w13_w.addr, DType::F8,  Qwen4Dims::MOE_2I, H, MOE_E),
                t2d(mo.w13_s.addr, DType::F32, Qwen4Dims::MOE_2I, MOE_E),
                t2d(A.u_s,         DType::F32, 64u, T_tot),
                t2d(A.h_f8,        DType::F8,  MOE_I, S),
                t2d(A.h_s,         DType::F32, 64u, 2u * S),
            };
            const std::array<uint32_t, 1> srf_c8 = {24u};
            add_tpc_tr(*pl, sb, dec_v2->moe_w13_c8, t_c8, srf_c8, 24u, 24u, s_lpt, s_g1);
        }
        {
            const std::array<DirectTpcTensor, 6> t_w2 = {
                t2d(A.h_f8,       DType::F8,  MOE_I, S),
                t1d(A.chunks,     DType::I32, S + 1u),
                t3d(mo.w2_w.addr, DType::F8,  H, MOE_I, MOE_E),
                t2d(mo.w2_s.addr, DType::F32, H, MOE_E),
                t2d(A.h_s,        DType::F32, 64u, 2u * S),
                t2d(A.y_f32,      DType::F32, H, S),
            };
            const std::array<uint32_t, 1> srf_w2 = {24u};
            add_tpc_tr(*pl, sb, dec_v2->moe_w2_c8, t_w2, srf_w2, 24u, 24u, s_g1, s_mrd);
        }

        // 5. Mega-Fused Boundary: moe_combine + mlp_hc_fin + mtp.final_hc.norm!
        const uint64_t mh_out_addr = is_step0 ? A.x_res_b : A.mtp_h_in;
        const int s_fn = sb.alloc();
        {
            const uint32_t fl = 1u | 2u | 8u /*4x branch-parallel*/;
            const std::array<DirectTpcTensor, 11> ts = {
                t2d(A.y_f32,               DType::F32,  H, S),
                t2d(A.slot_rank,           DType::I32,  MOE_TOPK, T_tot),
                t2d(A.topk_wts,            DType::F32,  MOE_TOPK, T_tot),
                t2d(A.sh_out,              DType::BF16, H, T_tot),
                t2d(A.x_res_b,             DType::BF16, HC_DIM, T_tot),
                t2d(A.alpha,               DType::F32,  64u,    T_tot),
                t1d(mtp.final_hc.norm.addr,DType::F32,  HC_DIM),
                t2d(mh_out_addr,           DType::BF16, HC_DIM, T_tot),
                t2d(A.x_norm,              DType::BF16, HC_DIM, T_tot),
                t2d(A.x_norm_f8,           DType::F8,   HC_DIM, T_tot),
                t2d(A.x_norm_s,            DType::F32,  64u,    T_tot),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(kEps), fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_moe_comb_hc_norm, ts, srfs, 4u * T_tot, 24u, s_mrd, s_fn);
        }

        // 5.5 (Step 0 ONLY): Gather each lane's last valid row `row_idx[bi]` into disjoint `mtp_h_in` + `mtp_h_norm`!
        int fhc_wait = s_fn;
        uint64_t fhc_xn = A.x_norm;
        if (is_step0) {
            const int s_gath = sb.alloc();
            const uint32_t g_np = (B <= 3u) ? 8u : ((B <= 6u) ? 4u : ((B <= 12u) ? 2u : 1u));
            const std::array<DirectTpcTensor, 7> ts_g = {
                t1d(row_idx_addr, DType::I32,  B),
                t2d(A.dummy_s,    DType::BF16, H, 1u),
                t1d(A.dummy_s,    DType::I32,  1u),
                t2d(A.x_res_b,    DType::BF16, HC_DIM, T_tot),
                t2d(A.x_norm,     DType::BF16, HC_DIM, T_tot),
                t2d(A.mtp_h_in,   DType::BF16, HC_DIM, B),
                t2d(A.mtp_h_norm, DType::BF16, HC_DIM, B),
            };
            const std::array<uint32_t, 3> srf_g = {1u /*op=last-row gather*/, 0u, g_np};
            add_tpc_tr(*pl, sb, dec_v2->v8_mtp_batch_ops, ts_g, srf_g, B * g_np, 24u, s_fn, s_gath);
            fhc_wait = s_gath;
            fhc_xn   = A.mtp_h_norm;
        }

        // 6. Batched `mtp.final_hc` (`R = R_b`) + Pipelined Vocab-Sliced FP8 LM Head + Batched Argmax!
        const int s_fdn = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_down_bf16" + rtag_b), fhc_xn, mtp.final_hc.down.bf16.addr, A.z_low, fhc_wait, s_fdn);
        const int s_fsi = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> ts = {
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_b),
                t2d(A.dummy_s,  DType::F32,  64u,        R_b),
                t1d(A.dummy_s,  DType::F32,  HC_LOWRANK),
                t2d(A.z_low,    DType::BF16, HC_LOWRANK, R_b),
                t2d(A.dummy_f8, DType::F8,   HC_LOWRANK, R_b),
                t2d(A.dummy_s,  DType::F32,  64u,        R_b),
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(0.25f), 0u};
            add_tpc_tr(*pl, sb, hcs_isa, ts, srfs, B, 24u, s_fdn, s_fsi);
        }
        const int s_fup = sb.alloc();
        add_mme_tr(*pl, sb, mme_.get("hc_up_bf16" + rtag_b), A.z_low, mtp.final_hc.up.bf16.addr, A.hc_up, s_fsi, s_fup);
        const int s_fmx = sb.alloc();
        {
            const bool tp = !lm_fp8;
            const uint32_t fl = (lm_fp8 ? 2u : 0u) | (tp ? 8u : 0u);
            const std::array<DirectTpcTensor, 7> ts = {
                t2d(A.hc_up,        DType::BF16, HC_DIM, R_b),
                t2d(fhc_xn,         DType::BF16, HC_DIM, R_b),
                t2d(A.dummy_s,      DType::F32,  64u,    R_b),
                t1d(A.dummy_s,      DType::F32,  HC_DIM),
                t2d(A.sample_bf16,  DType::BF16, H,      R_b),
                t2d(A.sample_f8,    DType::F8,   H,      R_b),
                t2d(A.sample_s,     DType::F32,  64u,    R_b),
            };
            const std::array<uint32_t, 1> srfs = {fl};
            add_tpc_tr(*pl, sb, kb_.opt_dec_hc_mix_quant, ts, srfs, tp ? (16u * B) : B, 24u, s_fup, s_fmx);
        }

        emit_mtp_lm_head_argmax(
            *pl, sb, mw, kb_, mme_, A,
            /*T_out=*/B, /*R_out=*/R_b, lm_fp8, mtp_slices,
            tok_out_addr, s_fmx, -1);

        pl->prepare();
        pl->pin_shadow();
        DecodeV2Bank::CachedBatchMtpPlan entry{};
        entry.plan = std::move(pl);
        auto [ins, ok] = dec_v2->batch_mtp_plans.emplace(pkey, std::move(entry));
        return ins->second;
    };

    // 2. Patch per-lane MTP KV pointers ONLY when `bound_sids` changes, then chain Steps 0..K-1!
    std::vector<DirectPlan*> chain;
    std::vector<DirectPlan*> dirty_plans;
    chain.reserve(size_t(n_chain_steps));
    dirty_plans.reserve(size_t(n_chain_steps));
    for (int k = 0; k < n_chain_steps; ++k) {
        auto& entry = get_or_build_step_plan(k);
        bool match = entry.bound_valid;
        for (uint32_t bi = 0u; match && bi < B; ++bi) {
            if (entry.bound_sids[bi] != reqs[bi].slot_id) match = false;
        }
        if (!match) {
            DirectPlan& pl = *entry.plan;
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const auto& st = slots_[size_t(reqs[bi].slot_id)];
                pl.patch_addr(mtag_k(bi),    st.mtp_k);
                pl.patch_addr(mtag_v(bi),    st.mtp_v);
                pl.patch_addr(mtag_raw(bi),  st.mtp_raw_k);
                pl.patch_addr(mtag_comp(bi), st.mtp_comp_k);
                if (sparse_w > 16384u) {
                    pl.patch_addr(mtag_comp_t1(bi), st.mtp_comp_k + 16384ull * QSA_IDX_D * 2ull);
                }
                entry.bound_sids[bi] = reqs[bi].slot_id;
            }
            entry.bound_valid = true;
            dirty_plans.push_back(entry.plan.get());
        }
        chain.push_back(entry.plan.get());
    }
    if (!dirty_plans.empty()) {
        __sync_synchronize();
        rt_->flush_patches(dirty_plans);
    }

    if (chain.size() == 1u) {
        (void)chain[0]->run();
    } else {
        (void)rt_->run_chain(chain);
    }

    // 3. Advance each lane's committed MTP KV position by `n_accepted`!
    for (uint32_t bi = 0u; bi < B; ++bi) {
        slots_[size_t(reqs[bi].slot_id)].mtp_kv_pos += uint32_t(reqs[bi].n_accepted);
    }

    // 4. Download ALL `K_draft x B` draft tokens in ONE batch!
    if (!all_skip_draft) {
        std::array<std::array<int32_t, 16>, 5> raw_drafts{};
        std::vector<DirectRuntime::DownloadSpan> dls;
        dls.reserve(size_t(n_chain_steps));
        for (int k = 0; k < n_chain_steps; ++k) {
            dls.push_back({A.mtp_draft_toks + uint64_t(k) * 256ull, raw_drafts[size_t(k)].data(), uint64_t(B) * 4ull});
        }
        rt_->download_batch_sync(dls);
        for (uint32_t bi = 0u; bi < B; ++bi) {
            for (int k = 0; k < n_chain_steps; ++k) {
                out_draft_ids[bi][size_t(k)] = raw_drafts[size_t(k)][bi];
            }
        }
    }
    return now_us() - t0;
}

size_t Qwen4ModelEngine::hbm_pool_plans() const noexcept {
    return rt_ ? rt_->hbm_pool_plans() : 0u;
}

size_t Qwen4ModelEngine::hbm_pool_used_bytes() const noexcept {
    return rt_ ? rt_->hbm_pool_used_bytes() : 0u;
}

std::string Qwen4ModelEngine::plan_cache_summary() const {
    size_t dec_n = 0u, bdec_n = 0u, rb_n = 0u;
    for (const auto& kv : decode_chains_) dec_n += kv.second.plans.size();
    for (const auto& kv : fast6c_shared_nonqsa_) {
        const auto& sc = *kv.second;
        if (sc.plan_l0) ++dec_n;
        for (const auto& p : sc.gdn_blocks) if (p) ++dec_n;
        if (sc.plan_head) ++dec_n;
    }
    for (const auto& kv : batch_decode_chains_) bdec_n += kv.second.plans.size();
    for (const auto& kv : rollback_chains_) rb_n += kv.second.plans.size();

    size_t hyb_core = 0u, hyb_head = 0u, hyb_qsa = 0u, hyb_moe = 0u, v8p = 0u, bmtp = 0u, lazy_fl = 0u, dftap = 0u;
    if (const auto* dv2 = get_decode_v2(rt_.get())) {
        for (const auto& kv : dv2->hybrid_core_groups) {
            const auto& g = *kv.second;
            if (g.plan_l0) ++hyb_core;
            if (g.plan_l0_v8_pre) ++hyb_core;
            if (g.plan_l0_v8_fin) ++hyb_core;
            if (g.plan_l0_hyb_pre) ++hyb_core;
            if (g.plan_l0_hyb_ple) ++hyb_core;
            for (const auto& p : g.gdn_pre_plans) if (p) ++hyb_core;
            for (const auto& p : g.qsa_p2_plans) if (p) ++hyb_core;
        }
        for (const auto& kv : dv2->batch_sparse_cores) {
            const auto& bc = *kv.second;
            if (bc.plan_l0) ++bdec_n;
            bdec_n += bc.gdn_plans.size();
            for (const auto& p : bc.qsa_p2_plans) if (p) ++bdec_n;
        }
        for (const auto& kv : dv2->v7_qsa_union_chunks) {
            for (const auto& v : *kv.second) hyb_qsa += v.size();
        }
        hyb_head = dv2->hybrid_head_plans.size();
        for (const auto& kv : dv2->hybrid_qsa_ways) {
            for (const auto& w : kv.second) {
                for (const auto& p : w->qsa_pre_plans) if (p) ++hyb_qsa;
                for (const auto& v : w->qsa_v7_tail_plans) hyb_qsa += v.size();
                if (w->legacy_plan_l0) ++hyb_qsa;
                for (const auto& p : w->legacy_gdn_plans) if (p) ++hyb_qsa;
            }
        }
        for (const auto& kv : dv2->hybrid_moe_pool) {
            for (const auto& t : kv.second) {
                if (t.plan_start) ++hyb_moe;
                if (t.plan) ++hyb_moe;
            }
        }
        for (const auto& b : dv2->v8_pool.full_waves) for (const auto& bi : b) for (const auto& p : bi) if (p) ++v8p;
        for (const auto& b : dv2->v8_pool.rem_waves) for (const auto& bi : b) for (const auto& p : bi) if (p) ++v8p;
        for (const auto& b : dv2->v8_pool.starter_waves) for (const auto& bi : b) for (const auto& p : bi) if (p) ++v8p;
        for (const auto& kv : dv2->v8_pool.fin_steady) for (const auto& p : kv.second) if (p) ++v8p;
        bmtp = dv2->batch_mtp_plans.size();
        lazy_fl = dv2->lazy_flush_plans.size();
        dftap = dv2->df_tap_plans.size();
    }

    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "TOTAL_HBM_PLANS=%zu (%.1f MiB) | DEC{c1=%zu(%zu) bdec=%zu(%zu) bcmt=%zu rb=%zu(%zu) "
                  "mtp_fast=%zu mtp_t1=%zu mtp_kvpf=%zu tk64=%zu f32bf16=%zu} | "
                  "DV2{core=%zu head=%zu qsa=%zu moe=%zu v8p=%zu bmtp=%zu lazy=%zu dftap=%zu} | ",
                  hbm_pool_plans(), double(hbm_pool_used_bytes()) / (1024.0 * 1024.0),
                  dec_n, decode_chains_.size(), bdec_n, batch_decode_chains_.size(),
                  batch_commit_plans_.size(), rb_n, rollback_chains_.size(),
                  mtp_fast_plans_.size(), mtp_t1_plans_.size(), mtp_kv_pf_plans_.size(),
                  head_topk64_plans_.size(), gdn_f32_to_bf16_plans_.size(),
                  hyb_core, hyb_head, hyb_qsa, hyb_moe, v8p, bmtp, lazy_fl, dftap);
    return std::string(buf) + prefill_plan_cache_summary();
}


}  // namespace qwen4_direct
